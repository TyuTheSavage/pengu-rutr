use std::collections::{HashMap, HashSet};

use crate::gfx10::effects::Effects;
use crate::gfx10::{Fields, Instruction, NULL, Operand};

use super::cfg::Cfg;
use super::indexed_abi::{CELL_FIRST, CELL_LIMIT, CELL_SLOT};
use super::lower::LoweringCtx;
use super::ops::*;
use super::{ShaderOptions, ShaderStage};

type Place = (usize, u8);

#[derive(Default)]
pub(super) struct Cells {
    uses: HashMap<usize, Place>,
    loads: HashMap<usize, u8>,
    held: HashMap<Place, [u32; 3]>,
}

#[derive(Clone, Copy)]
pub(super) struct Cell {
    slot: u32,
    at: u32,
}

fn elements(inst: &Instruction, wave64: bool) -> Option<u8> {
    let name = inst.name()?;
    match inst.fields(wave64) {
        Fields::Buffer {
            rsrc: Operand::Scalar { code, .. },
            soffset: Operand::Scalar { code: NULL, .. } | Operand::Const(128),
            offset: 0, offen: false, idxen: true, format: None, lds: false, tfe: false, ..
        } if name.starts_with("buffer_load_format_") || name.starts_with("buffer_store_format_") => Some(code),
        _ => None,
    }
}

fn step(state: &mut [Option<(Place, u8)>; 106], inst: &Instruction, wave64: bool, tables: &HashSet<usize>) {
    let name = inst.name().unwrap_or("");
    if name.is_empty() || name.starts_with("s_movreld_") {
        return state.fill(None);
    }
    let fields = inst.fields(wave64);
    let mut found = Vec::new();
    match &fields {
        Fields::Sop { dst: Some(Operand::Scalar { code, .. }), src, .. } if matches!(name, "s_mov_b32" | "s_mov_b64") => {
            if let Some(Operand::Scalar { code: from, .. }) = src.first() {
                let words = if name == "s_mov_b64" { 2 } else { 1 };
                found.extend((0..words).map(|k| (usize::from(*code) + k, state.get(usize::from(*from) + k).copied().flatten())));
            }
        }
        Fields::Smem { data: Some(Operand::Scalar { code, dwords }), .. } if tables.contains(&inst.offset) => {
            found.extend((0..*dwords).map(|k| (usize::from(*code + k), Some(((inst.offset, k / 8), k % 8)))));
        }
        _ => {}
    }
    for reg in Effects::of(inst, &fields, wave64).sgpr.write.regs().filter(|&reg| reg < 106) {
        state[reg] = None;
    }
    for word in state.iter_mut() {
        if word.is_some_and(|((load, _), _)| load == inst.offset) {
            *word = None;
        }
    }
    for (reg, word) in found {
        if let Some(held) = state.get_mut(reg) {
            *held = word;
        }
    }
}

pub(super) fn find(cfg: &Cfg, opts: &ShaderOptions, tables: &HashSet<usize>) -> Cells {
    let mut out = Cells::default();
    let fetches = !matches!(opts.stage, ShaderStage::Compute | ShaderStage::Pixel);
    if tables.is_empty() || fetches || cfg.blocks.is_empty() {
        return out;
    }
    let ins = cfg.scalar_inputs([None; 106], None, |state, inst| step(state, inst, opts.wave64, tables), |a, b| if a == b { a } else { None });
    for (block, state) in cfg.blocks.iter().zip(ins) {
        let Some(mut state) = state else { continue };
        for inst in &block.insts {
            if let Some(rsrc) = elements(inst, opts.wave64)
                && let Some(words) = state.get(usize::from(rsrc)..usize::from(rsrc) + 4)
                && let Some((place, 0)) = words[0]
                && (1..4).all(|k| words[usize::from(k)] == Some((place, k)))
            {
                out.uses.insert(inst.offset, place);
                *out.loads.entry(place.0).or_default() |= 1 << place.1;
            }
            step(&mut state, inst, opts.wave64, tables);
        }
    }
    out
}

impl LoweringCtx<'_> {
    pub(super) fn cells_of(&self, load: usize) -> u8 {
        if self.coherent || !self.title_space() || self.harness.is_some() { 0 } else { self.cells.loads.get(&load).copied().unwrap_or(0) }
    }

    pub(super) fn hold_cell(&mut self, load: usize, view: u8, words: [u32; 3]) {
        let word = self.b.ty_u32();
        let held = match self.cells.held.get(&(load, view)) {
            Some(&held) => held,
            None => {
                let held = words.map(|_| self.b.local_var(word));
                self.cells.held.insert((load, view), held);
                held
            }
        };
        for (var, value) in held.into_iter().zip(words) {
            self.b.store(var, value);
        }
    }

    pub(super) fn cell(&mut self, inst: &Instruction, index: u32) -> Option<Cell> {
        let held = self.cells.uses.get(&inst.offset).and_then(|place| self.cells.held.get(place)).copied()?;
        let word = self.b.ty_u32();
        let flag = self.b.ty_bool();
        let [slot, first, limit] = held.map(|var| self.b.load(word, var));
        let inside = self.b.emit_res(OP_U_LESS_THAN, flag, &[index, limit]);
        let inside = if inst.name().is_some_and(|name| name.starts_with("buffer_store_")) {
            let active = self.exec_active();
            self.b.emit_res(OP_LOGICAL_AND, flag, &[active, inside])
        } else {
            inside
        };
        let at = self.b.emit_res(OP_I_ADD, word, &[first, index]);
        let nowhere = self.b.const_u32(u32::MAX);
        Some(Cell { slot, at: self.b.select(word, inside, at, nowhere) })
    }

    pub(super) fn cell_load(&mut self, cell: Cell, comps: usize, sampled: bool) -> [u32; 4] {
        let word = self.b.ty_u32();
        let vector = self.b.ty_uvec4();
        let float = self.b.ty_f32();
        let floats = self.b.ty_vec(float, 4);
        let handle = self.b.cell_handle(cell.slot, !sampled);
        let texel = self.b.emit_res(if sampled { OP_IMAGE_FETCH } else { OP_IMAGE_READ }, floats, &[handle, cell.at]);
        let texel = self.b.bitcast(vector, texel);
        let zero = self.b.const_u32(0);
        std::array::from_fn(|c| if c < comps { self.b.composite_extract(word, texel, c as u32) } else { zero })
    }

    pub(super) fn cell_store(&mut self, cell: Cell, values: [u32; 4]) {
        let float = self.b.ty_f32();
        let floats = self.b.ty_vec(float, 4);
        let values = values.map(|value| self.b.bitcast(float, value));
        let texel = self.b.composite_construct(floats, &values);
        let handle = self.b.cell_handle(cell.slot, true);
        self.b.emit(OP_IMAGE_WRITE, &[handle, cell.at, texel]);
    }
}

const _: () = assert!(CELL_SLOT == 4 && CELL_FIRST == 5 && CELL_LIMIT == 6);

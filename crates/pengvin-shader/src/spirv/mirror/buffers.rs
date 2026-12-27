use std::collections::{BTreeSet, HashMap, HashSet};

use smallvec::SmallVec;

use super::{Cfg, FOREIGN, Program, SGPRS, Slot, State, TEXTURE_SLOT, lane, scalar, vector_written};
use crate::gfx10::{Fields, ImageOp, Instruction, Operand, effects};
use crate::spirv::builder::Builder;
use crate::spirv::cfg::Terminator;
use crate::spirv::lower::LoweringCtx;
use crate::spirv::nvk::At;
use crate::spirv::ops::*;

const VIEW_WORDS: u32 = 4;
const MODES: u32 = 3;
const STRIDE_FIELD: u32 = 0x000e_0010;
const NULL: u8 = 125;
const HEADER_KIND_SHIFT: u32 = 27;
const HEADER_KIND: u32 = 5 << 1;
const FORMAT: [u32; 2] = [12, 7];
const THREE_WORDS: [u32; 2] = [72, 3];

#[derive(Default)]
pub(in crate::spirv) struct Buffers {
    pub views: HashMap<usize, SmallVec<[u8; 2]>>,
    pub loose: HashMap<usize, SmallVec<[u8; 2]>>,
    pub unsure: HashSet<usize>,
    pub fetches: HashSet<usize>,
}

struct Access {
    offset: usize,
    from: SmallVec<[u32; 2]>,
}

#[derive(Default)]
struct Uses {
    direct: Vec<Access>,
    views: BTreeSet<u32>,
    bases: BTreeSet<u32>,
    others: BTreeSet<u32>,
}

fn is_zero(op: &Operand) -> bool {
    matches!(op, Operand::Const(128) | Operand::Literal(0))
}

#[derive(Clone)]
struct Zeros {
    sgprs: [bool; SGPRS],
    lanes: BTreeSet<(u8, u8)>,
}

impl Zeros {
    fn get(&self, op: &Operand, word: usize) -> bool {
        match scalar(op) {
            Some((code, _)) => self.sgprs.get(code + word).copied().unwrap_or(false),
            None => is_zero(op),
        }
    }

    fn put(&mut self, at: usize, zero: bool) {
        if let Some(reg) = self.sgprs.get_mut(at) {
            *reg = zero;
        }
    }

    fn step(&mut self, inst: &Instruction, wave64: bool) {
        let name = inst.name().unwrap_or("");
        let fields = inst.fields(wave64);
        if name.is_empty() || name.starts_with("s_movrel") {
            self.sgprs.fill(false);
            return;
        }
        match (&fields, name) {
            (Fields::Sop { dst: Some(dst), src, .. }, "s_mov_b32" | "s_mov_b64" | "s_cselect_b32" | "s_cselect_b64") => {
                if let Some((dst, dwords)) = scalar(dst) {
                    let zero = [0, 1].map(|k| src.iter().all(|src| self.get(src, k)));
                    for (k, zero) in zero.into_iter().enumerate().take(usize::from(dwords)) {
                        self.put(dst + k, zero);
                    }
                }
            }
            (Fields::Valu(v), "v_writelane_b32") => {
                if let (Some(Operand::Vector { reg, .. }), Some(value)) = (v.dst, v.src.first()) {
                    let zero = self.get(value, 0);
                    match v.src.get(1).and_then(lane) {
                        Some(at) if zero => {
                            self.lanes.insert((reg, at));
                        }
                        Some(at) => {
                            self.lanes.remove(&(reg, at));
                        }
                        None if !zero => self.lanes.retain(|&(held, _)| held != reg),
                        None => {}
                    }
                }
            }
            (Fields::Valu(v), "v_readlane_b32") => {
                if let (Some(dst), Some(Operand::Vector { reg, .. })) = (&v.dst, v.src.first())
                    && let Some((dst, _)) = scalar(dst)
                {
                    let zero = v.src.get(1).and_then(lane).is_some_and(|at| self.lanes.contains(&(*reg, at)));
                    self.put(dst, zero);
                }
            }
            _ => {
                for reg in effects::operands(&fields, name).write.regs() {
                    self.put(reg, false);
                }
                if let Some((reg, dwords)) = vector_written(name, &fields) {
                    self.lanes.retain(|&(held, _)| held < reg || held - reg >= dwords);
                }
            }
        }
    }

    fn meet(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (mine, &theirs) in self.sgprs.iter_mut().zip(&other.sgprs) {
            changed |= *mine && !theirs;
            *mine &= theirs;
        }
        let held = self.lanes.len();
        self.lanes.retain(|lane| other.lanes.contains(lane));
        changed || self.lanes.len() != held
    }
}

fn low_pointer_loads(cfg: &Cfg, wave64: bool) -> HashSet<usize> {
    let entries = cfg.propagate(
        Zeros { sgprs: [false; SGPRS], lanes: BTreeSet::new() },
        |zeros, block| {
            if matches!(block.term, Terminator::Call { .. } | Terminator::IndirectJump { .. }) {
                zeros.sgprs.fill(false);
                zeros.lanes.clear();
                return;
            }
            for inst in &block.insts {
                zeros.step(inst, wave64);
            }
        },
        |old, new| old.meet(new),
    );
    let mut low = HashSet::new();
    for (block, entry) in cfg.blocks.iter().zip(entries) {
        let Some(mut zeros) = entry else { continue };
        for inst in &block.insts {
            if inst.name().is_some_and(|name| name.starts_with("s_load_dword"))
                && let Fields::Smem { base, .. } = inst.fields(wave64)
                && scalar(&base).is_some_and(|(code, _)| zeros.sgprs.get(code + 1) == Some(&true))
            {
                low.insert(inst.offset);
            }
            zeros.step(inst, wave64);
        }
    }
    low
}

impl Uses {
    fn gather(&mut self, program: &Program<'_>, state: &State, inst: &Instruction) {
        let name = inst.name().unwrap_or("");
        let fields = inst.fields(program.wave64);
        let rsrc = match &fields {
            Fields::Buffer { rsrc: Operand::Scalar { code, .. }, .. } => Some(*code),
            Fields::Smem { base: Operand::Scalar { code, .. }, .. } if name.starts_with("s_buffer_") => Some(*code),
            Fields::Image { op, rsrc: Operand::Scalar { code, .. }, sampler, .. } if !name.starts_with("image_bvh") => {
                let (from, _) = program.descriptors(state, *code, 4);
                self.others.extend(from);
                if let Some(Operand::Scalar { code, .. }) = sampler
                    && matches!(op, ImageOp::Sample(_))
                {
                    let (from, _) = program.descriptors(state, *code, 4);
                    self.others.extend(from);
                }
                None
            }
            Fields::Sop { src, .. } if name == "s_bfe_u32" => {
                if let [Operand::Scalar { code, .. }, Operand::Literal(STRIDE_FIELD)] = src.as_slice()
                    && let Some(&held) = state.sgprs.get(usize::from(*code))
                {
                    let words = program.pool.set(held).iter();
                    self.views.extend(words.filter(|&&at| at != FOREIGN && at & 15 != 0).map(|at| at - 1));
                }
                None
            }
            _ => None,
        };
        let Some(code) = rsrc else { return };
        let (from, _) = program.descriptors(state, code, 4);
        self.views.extend(&from);
        if let Some(&base) = state.sgprs.get(usize::from(code)) {
            self.bases.extend(program.pool.set(base).iter().filter(|&&at| at != FOREIGN));
        }
        let Fields::Buffer { offen, offset, soffset, format, lds, tfe, .. } = &fields else { return };
        let still = !offen && *offset == 0 && matches!(soffset, Operand::Const(128) | Operand::Scalar { code: NULL, .. });
        let whole = name.starts_with("buffer_store_format_") && !name.contains("_d16_hi")
            || name.starts_with("buffer_load_format_") && !name.contains("_d16_");
        if whole && still && format.is_none() && !lds && !tfe {
            self.direct.push(Access { offset: inst.offset, from });
        }
    }
}

pub(in crate::spirv) fn plan(cfg: &Cfg, wave64: bool, tagged: &HashSet<usize>) -> Buffers {
    let mut plan = Buffers::default();
    let low = low_pointer_loads(cfg, wave64);
    let mut program = Program::new(cfg, wave64);
    let entries = program.at_entry();
    let mut uses = Uses::default();
    for (block, entry) in cfg.blocks.iter().zip(entries) {
        let Some(mut state) = entry else { continue };
        for inst in &block.insts {
            uses.gather(&program, &state, inst);
            program.step(&mut state, inst);
        }
    }
    let placed = |at: u32| (&program.loads[(at >> 4) as usize], at & 15);
    let far = uses.bases.iter().filter(|&&at| !low.contains(&placed(at).0.offset));
    let views: BTreeSet<u32> = uses.views.iter().chain(far).copied().collect();
    for &at in views.difference(&uses.others) {
        let (load, start) = placed(at);
        if start + VIEW_WORDS > u32::from(load.dwords) {
            continue;
        }
        let slot = low.contains(&load.offset) && load.first.is_some_and(|first| (first + start).is_multiple_of(TEXTURE_SLOT));
        let held = if slot { &mut plan.views } else { &mut plan.loose };
        held.entry(load.offset).or_default().push(start as u8);
    }
    for (number, load) in (0u32..).zip(&program.loads) {
        let other = uses.others.range(number << 4..(number + 1) << 4).next().is_some();
        let first_half = load.first.is_some_and(|first| first + u32::from(load.dwords) <= VIEW_WORDS);
        let known = plan.views.contains_key(&load.offset) || plan.loose.contains_key(&load.offset);
        if low.contains(&load.offset) && first_half && !other && !known {
            plan.unsure.insert(load.offset);
        }
    }
    let in_heap = |at: &u32| {
        let (load, start) = placed(*at);
        plan.views.get(&load.offset).is_some_and(|starts| starts.contains(&(start as u8)))
    };
    plan.fetches = uses
        .direct
        .iter()
        .filter(|access| tagged.contains(&access.offset) && access.from.iter().all(in_heap))
        .map(|access| access.offset)
        .collect();
    plan
}

impl Builder {
    fn heap_texels(&mut self, storage: bool, write: bool) -> u32 {
        self.add_capability(match (storage, write) {
            (true, _) => CAP_IMAGE_BUFFER,
            (false, _) => CAP_SAMPLED_BUFFER,
        });
        if storage {
            self.add_capability(if write { CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT } else { CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT });
        }
        let element = self.ty_u32();
        self.ty_image(element, IMG_DIM_BUFFER, 0, 0, 0, if storage { 2 } else { 1 }, 0)
    }
}

pub(in crate::spirv) struct Pointer<'a> {
    pub site: usize,
    pub base: &'a Operand,
    pub start: u32,
    pub address: u32,
    pub offset: i32,
    pub soffset: &'a Operand,
    pub subtracted_from: Option<u32>,
    pub plain: bool,
}

impl LoweringCtx<'_> {
    pub(in crate::spirv) fn holds_only_views(&self, site: usize, dwords: u8) -> bool {
        self.mirror_buffers.views.get(&site).is_some_and(|views| views.len() == usize::from(dwords.div_ceil(TEXTURE_SLOT as u8)))
    }

    pub(in crate::spirv) fn place_views(&mut self, pointer: &Pointer<'_>, words: &mut [u32]) {
        let wide = self.b.ty_u64();
        let word = self.b.ty_u32();
        for start in self.mirror_buffers.views.get(&pointer.site).cloned().unwrap_or_default() {
            let first = usize::from(start);
            let bytes = 4 * (i32::from(start) + VIEW_WORDS as i32);
            let delta = self.b.const_u64(bytes as u64);
            let address = self.b.emit_res(OP_I_ADD, wide, &[pointer.address, delta]);
            let guarded = if pointer.plain {
                self.guarded_pointer_words(pointer.site, pointer.base, [pointer.start, address], pointer.offset + bytes, pointer.soffset, VIEW_WORDS as u8, true)
            } else {
                None
            };
            let read = guarded.unwrap_or_else(|| self.direct_scalar_words(address, VIEW_WORDS as usize, pointer.subtracted_from));
            words[first..first + VIEW_WORDS as usize].copy_from_slice(&read);
        }
        for start in self.mirror_buffers.loose.get(&pointer.site).cloned().unwrap_or_default() {
            let first = usize::from(start);
            let headed = self.is_header(words[first + MODES as usize]);
            let delta = self.b.const_u64(4 * u64::from(u32::from(start) + VIEW_WORDS));
            let address = self.b.emit_res(OP_I_ADD, wide, &[pointer.address, delta]);
            let view = self.load_words(address, VIEW_WORDS as usize, true);
            for (held, view) in words[first..].iter_mut().zip(view) {
                *held = self.b.select(word, headed, view, *held);
            }
        }
        if !self.mirror_buffers.unsure.contains(&pointer.site) {
            return;
        }
        let slot = self.b.const_u64(!u64::from(4 * TEXTURE_SLOT - 1));
        let slot = self.b.emit_res(OP_BITWISE_AND, wide, &[pointer.address, slot]);
        let modes = self.b.const_u64(u64::from(4 * MODES));
        let modes = self.b.emit_res(OP_I_ADD, wide, &[slot, modes]);
        let modes = self.load_words(modes, 1, true)[0];
        let headed = self.is_header(modes);
        let delta = self.b.const_u64(u64::from(4 * VIEW_WORDS));
        let address = self.b.emit_res(OP_I_ADD, wide, &[pointer.address, delta]);
        let views = self.load_words(address, words.len(), true);
        for (held, view) in words.iter_mut().zip(views) {
            *held = self.b.select(word, headed, view, *held);
        }
    }

    fn is_header(&mut self, modes: u32) -> u32 {
        let word = self.b.ty_u32();
        let flag = self.b.ty_bool();
        let shift = self.b.const_u32(HEADER_KIND_SHIFT);
        let kind = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, word, &[modes, shift]);
        let typed = self.b.const_u32(HEADER_KIND);
        self.b.emit_res(OP_I_EQUAL, flag, &[kind, typed])
    }

    fn texel_view(&mut self, slot: Slot, storage: bool, write: bool) -> u32 {
        let ty = self.b.heap_texels(storage, write);
        let image = self.b.nvk_heap_image(ty, slot.index);
        if slot.divergent {
            self.b.decorate(image, DEC_NON_UNIFORM, &[]);
        }
        image
    }

    pub(in crate::spirv) fn fetch_view(&mut self, slot: Slot, at: u32, immutable: bool) -> [u32; 4] {
        let word = self.b.ty_u32();
        let texel = self.b.ty_uvec4();
        let image = self.texel_view(slot, !immutable, false);
        let op = if immutable { OP_IMAGE_FETCH } else { OP_IMAGE_READ };
        let value = self.b.emit_res(op, texel, &[image, at]);
        std::array::from_fn(|c| self.b.composite_extract(word, value, c as u32))
    }

    pub(in crate::spirv) fn store_view(&mut self, slot: Slot, view: [u32; 4], at: u32, values: &[u32]) {
        let word = self.b.ty_u32();
        let texel = self.b.ty_uvec4();
        let active = self.exec_active();
        let nowhere = self.b.const_u32(u32::MAX);
        let place = self.b.select(word, active, at, nowhere);
        let image = self.texel_view(slot, true, true);
        let zero = self.b.const_u32(0);
        let whole: [u32; 4] = std::array::from_fn(|c| values.get(c).copied().unwrap_or(zero));
        let value = self.b.composite_construct(texel, &whole);
        self.b.emit(OP_IMAGE_WRITE, &[image, place, value]);
        self.store_three_words(view, at, active, whole);
    }

    fn store_three_words(&mut self, [low, high, records, modes]: [u32; 4], at: u32, active: u32, values: [u32; 4]) {
        let word = self.b.ty_u32();
        let flag = self.b.ty_bool();
        let [from, bits, first, formats] = [FORMAT[0], FORMAT[1], THREE_WORDS[0], THREE_WORDS[1]].map(|v| self.b.const_u32(v));
        let format = self.b.emit_res(OP_BITFIELD_U_EXTRACT, word, &[modes, from, bits]);
        let format = self.b.emit_res(OP_I_SUB, word, &[format, first]);
        let three = self.b.emit_res(OP_U_LESS_THAN, flag, &[format, formats]);
        let end = self.open_if(three);
        let low_bits = self.b.const_u32(0xffff);
        let high = self.b.emit_res(OP_BITWISE_AND, word, &[high, low_bits]);
        let base = self.pack_u64(low, high);
        let inside = self.b.emit_res(OP_U_LESS_THAN, flag, &[at, records]);
        let live = self.b.emit_res(OP_LOGICAL_AND, flag, &[active, inside]);
        let step = self.b.const_u32(12);
        let offset = self.b.emit_res(OP_I_MUL, word, &[at, step]);
        let coherent = self.coherent;
        for (imm, value) in [0, 4, 8].into_iter().zip(values) {
            self.nvk_write(At { base, offset, imm, live, modulus: 4, residue: 0 }, &[value], 4, coherent);
        }
        self.close_if(end);
    }
}

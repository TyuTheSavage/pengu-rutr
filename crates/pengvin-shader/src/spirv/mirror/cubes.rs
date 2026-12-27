use std::collections::HashMap;

use super::coordinates;
use crate::gfx10::{Fields, ImageOp, Instruction, Operand, Valu, effects};
use crate::spirv::cfg::{Cfg, Terminator};
use crate::spirv::image::flatten_addr_vgprs;

const UNKNOWN: u32 = 0;
const ENTRY: u32 = 1;
const ONE_AND_A_HALF: u32 = 0x3fc0_0000;

#[derive(Default)]
pub(in crate::spirv) struct Cubes {
    pub faces: HashMap<usize, u16>,
    pub images: HashMap<usize, u16>,
}

#[derive(Clone, PartialEq)]
struct State {
    vgprs: [u32; 256],
    sgprs: [u32; 128],
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    Value(u32),
    Constant(u32),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Face,
    Across,
    Down,
    Major,
    Reciprocal,
    Coordinate,
}

#[derive(Clone, Copy)]
struct Node {
    kind: Kind,
    src: [Source; 3],
    signs: (u8, u8),
    exec: u32,
    offset: usize,
}

fn plain(v: &Valu) -> bool {
    !v.clamp && v.omod == 0 && v.opsel == 0 && v.sdwa.is_none() && v.dpp.is_none()
}

impl State {
    fn source(&self, op: &Operand) -> Source {
        match *op {
            Operand::Vector { reg, .. } => Source::Value(self.vgprs[usize::from(reg)]),
            Operand::Scalar { code, .. } => Source::Value(self.sgprs[usize::from(code) & 127]),
            Operand::Literal(v) => Source::Constant(v),
            Operand::Const(c) => Source::Constant(crate::gfx10::inline(c, 32).map_or(c.into(), |v| v as u32)),
            _ => Source::Value(UNKNOWN),
        }
    }

    fn step(&mut self, inst: &Instruction, site: u32, wave64: bool) {
        let name = inst.name().unwrap_or("");
        if name.is_empty() || name.contains("movrel") {
            self.vgprs.fill(UNKNOWN);
            self.sgprs.fill(UNKNOWN);
            return;
        }
        let fields = inst.fields(wave64);
        let effects = effects::Effects::of(inst, &fields, wave64);
        for reg in effects.sgpr.write.regs().filter(|&reg| reg < 128) {
            self.sgprs[reg] = site << 8 | reg as u32;
        }
        for reg in effects.vgpr.write.regs() {
            self.vgprs[usize::from(reg)] = site << 8 | u32::from(reg);
        }
    }

    fn node(&self, inst: &Instruction, wave64: bool) -> Option<(u8, Node)> {
        let kind = match inst.name()? {
            "v_cubeid_f32" => Kind::Face,
            "v_cubesc_f32" => Kind::Across,
            "v_cubetc_f32" => Kind::Down,
            "v_cubema_f32" => Kind::Major,
            "v_rcp_f32" => Kind::Reciprocal,
            "v_fma_f32" | "v_fmaak_f32" | "v_mad_f32" | "v_madak_f32" => Kind::Coordinate,
            _ => return None,
        };
        let Fields::Valu(v) = inst.fields(wave64) else { return None };
        let Some(Operand::Vector { reg, .. }) = v.dst else { return None };
        if !plain(&v) {
            return None;
        }
        let mut src = [Source::Constant(0); 3];
        for (to, from) in src.iter_mut().zip(&v.src) {
            *to = self.source(from);
        }
        if src.contains(&Source::Value(UNKNOWN)) {
            return None;
        }
        Some((reg, Node { kind, src, signs: (v.neg, v.abs), exec: self.sgprs[126], offset: inst.offset }))
    }
}

fn direction(nodes: &HashMap<u32, Node>, at: [u32; 3]) -> Option<usize> {
    let find = |source: Source, kind: Kind| match source {
        Source::Value(value) => nodes.get(&value).filter(|node| node.kind == kind),
        Source::Constant(_) => None,
    };
    let face = find(Source::Value(at[2]), Kind::Face)?;
    let of_face = |node: &Node| node.src == face.src && node.signs == face.signs && node.exec == face.exec;
    for (value, kind) in [(at[0], Kind::Across), (at[1], Kind::Down)] {
        let sum = find(Source::Value(value), Kind::Coordinate)?;
        if sum.signs != (0, 0) || sum.src[2] != Source::Constant(ONE_AND_A_HALF) || sum.exec != face.exec {
            return None;
        }
        let (part, scale) = match (find(sum.src[0], kind), find(sum.src[1], kind)) {
            (Some(part), _) => (part, sum.src[1]),
            (_, Some(part)) => (part, sum.src[0]),
            _ => return None,
        };
        let scale = find(scale, Kind::Reciprocal)?;
        let major = find(scale.src[0], Kind::Major)?;
        if !of_face(part) || !of_face(major) || scale.signs != (0, 1) || scale.exec != face.exec {
            return None;
        }
    }
    Some(face.offset)
}

pub(super) fn find(cfg: &Cfg, wave64: bool) -> Cubes {
    let mut cubes = Cubes::default();
    let sampled = |inst: &Instruction| matches!(inst.fields(wave64), Fields::Image { op: ImageOp::Sample(_), dim: 3, .. });
    if !cfg.blocks.iter().flat_map(|b| &b.insts).any(|inst| inst.name() == Some("v_cubeid_f32"))
        || !cfg.blocks.iter().flat_map(|b| &b.insts).any(sampled)
    {
        return cubes;
    }
    let mut first = Vec::with_capacity(cfg.blocks.len());
    let mut sites = 1;
    for block in &cfg.blocks {
        first.push(sites);
        sites += block.insts.len() as u32 + 1;
    }
    if sites >= 1 << 24 {
        return cubes;
    }
    let number: HashMap<usize, u32> = cfg.blocks.iter().map(|b| b.id).zip(first).collect();
    let entry = State { vgprs: std::array::from_fn(|reg| ENTRY << 8 | reg as u32), sgprs: std::array::from_fn(|reg| (ENTRY << 8 | reg as u32) + (1 << 31)) };
    let inputs = cfg.propagate(
        entry,
        |state, block| {
            let mut site = number[&block.id];
            for inst in &block.insts {
                site += 1;
                state.step(inst, site, wave64);
            }
            if matches!(block.term, Terminator::Call { .. } | Terminator::IndirectJump { .. }) {
                state.vgprs.fill(UNKNOWN);
                state.sgprs.fill(UNKNOWN);
            }
            for reg in block.term.scalars(wave64).1.regs.regs().filter(|&reg| reg < 128) {
                state.sgprs[reg] = UNKNOWN;
            }
        },
        |old, new| {
            let mut changed = false;
            for (a, b) in old.vgprs.iter_mut().zip(&new.vgprs).chain(old.sgprs.iter_mut().zip(&new.sgprs)) {
                if *a != *b && *a != UNKNOWN {
                    *a = UNKNOWN;
                    changed = true;
                }
            }
            changed
        },
    );
    let mut nodes = HashMap::new();
    let mut asked = Vec::new();
    for (block, entry) in cfg.blocks.iter().zip(inputs) {
        let Some(mut state) = entry else { continue };
        let mut site = number[&block.id];
        for inst in &block.insts {
            site += 1;
            if let Fields::Image { op, addr, dim: 3, a16: false, .. } = &inst.fields(wave64)
                && let Some(skip) = coordinates(*op, 3)
            {
                let regs: Vec<u8> = flatten_addr_vgprs(addr).skip(skip).take(3).collect();
                if let [x, y, z] = regs[..] {
                    asked.push((inst.offset, [x, y, z].map(|reg| state.vgprs[usize::from(reg)])));
                }
            }
            let node = state.node(inst, wave64);
            state.step(inst, site, wave64);
            if let Some((reg, node)) = node {
                nodes.insert(state.vgprs[usize::from(reg)], node);
            }
        }
    }
    for (offset, at) in asked {
        if let Some(face) = direction(&nodes, at) {
            let next = cubes.faces.len() as u16;
            let group = *cubes.faces.entry(face).or_insert(next);
            cubes.images.insert(offset, group);
        }
    }
    cubes
}

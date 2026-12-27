use std::collections::{BTreeMap, HashSet};

use super::cfg::{Cfg, Terminator};
use super::execflow::{ALL, ExecState, LIVE};
use super::psin::Masks;
use crate::gfx10::effects::{self, Sgprs, Vgprs};
use crate::gfx10::{Fields, ImageOp, Operand};

const M0: u8 = 124;

#[derive(Clone, PartialEq, Eq, Default)]
struct Exact {
    v: BTreeMap<u32, Vgprs>,
    s: Sgprs,
}

struct Place<'a> {
    masks: Option<&'a Masks>,
    exec: u32,
    whole: bool,
    wave64: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Reads {
    Exactly,
    AsResult,
    Loosely,
}

pub(super) fn approximated(name: &str) -> bool {
    name == "v_log_f32"
}

fn rounds(name: &str) -> bool {
    ["v_floor_f", "v_ceil_f", "v_trunc_f", "v_rndne_f", "v_fract_f", "v_frexp_exp", "v_cvt_rpi", "v_cvt_flr"].iter().any(|p| name.starts_with(p))
        || ["v_cvt_i32_f", "v_cvt_u32_f", "v_cvt_i16_f", "v_cvt_u16_f"].iter().any(|p| name.starts_with(p))
}

fn scatters(name: &str) -> bool {
    ["v_mul_lo", "v_mul_hi", "v_mul_u", "v_mul_i", "v_mad_u", "v_mad_i", "v_movrel"].iter().any(|p| name.starts_with(p))
}

fn compares_exactly(name: &str) -> Option<bool> {
    let test = name.strip_prefix("v_cmpx_").or_else(|| name.strip_prefix("v_cmp_"))?;
    let (cond, ty) = test.rsplit_once('_')?;
    Some(!ty.starts_with('f') || matches!(cond, "eq" | "neq" | "lg" | "nlg" | "class"))
}

fn reads(fields: &Fields, name: &str) -> Reads {
    match fields {
        Fields::Valu(_) => match compares_exactly(name) {
            Some(true) => Reads::Exactly,
            Some(false) => Reads::Loosely,
            None if name.starts_with("v_exp_") => Reads::Loosely,
            None if rounds(name) || scatters(name) => Reads::Exactly,
            None => Reads::AsResult,
        },
        Fields::Sop { .. } if name.starts_with("s_cmp") || name.starts_with("s_bitcmp") => Reads::Exactly,
        Fields::Sop { dst: Some(Operand::Scalar { code: M0, .. }), .. } => Reads::Exactly,
        Fields::Sop { .. } => Reads::AsResult,
        Fields::Smem { .. } => Reads::Exactly,
        _ => Reads::Loosely,
    }
}

fn address(fields: &Fields) -> Vec<Operand> {
    match fields {
        Fields::Ds { addr, .. } => addr.iter().copied().collect(),
        Fields::Buffer { addr, soffset, .. } => vec![*addr, *soffset],
        Fields::Flat { addr, saddr, .. } => addr.iter().chain(saddr).copied().collect(),
        Fields::Image { op: ImageOp::Load { .. } | ImageOp::Store { .. } | ImageOp::Atomic, addr, .. } => addr.clone(),
        _ => Vec::new(),
    }
}

impl Exact {
    fn join(&mut self, other: &Self) -> bool {
        let mut grew = false;
        for (&exec, &set) in &other.v {
            let mine = self.v.entry(exec).or_insert(Vgprs::NONE);
            grew |= mine.union_with(set);
        }
        let s = self.s.or(other.s);
        grew |= s != self.s;
        self.s = s;
        grew
    }

    fn add(&mut self, exec: u32, set: Vgprs) {
        if set != Vgprs::NONE {
            self.v.entry(exec).or_insert(Vgprs::NONE).union_with(set);
        }
    }

    fn need(&mut self, op: &Operand, exec: u32) {
        match *op {
            Operand::Vector { reg, dwords } => {
                let mut set = Vgprs::NONE;
                (0..usize::from(dwords.max(1))).for_each(|k| set.add(usize::from(reg) + k));
                self.add(exec, set);
            }
            Operand::Scalar { code, dwords } => (0..usize::from(dwords.max(1))).for_each(|k| self.s.add(usize::from(code) + k)),
            _ => {}
        }
    }

    fn step_back(&mut self, fields: &Fields, name: &str, at: &Place, shared: &mut bool) -> bool {
        let (v, s) = (effects::vgprs(fields, name), effects::sgprs(fields, name, at.wave64));
        let wanted = self.v.values().any(|set| if v.relative { *set != Vgprs::NONE } else { set.overlaps(v.write) })
            || self.s.overlaps(s.write.minus(Sgprs::EXEC));
        let store = matches!(fields, Fields::Ds { data, .. } if !data.is_empty());
        if matches!(fields, Fields::Ds { dst: Some(_), .. }) && wanted {
            *shared = true;
        }
        if !v.relative {
            self.v.retain(|&exec, set| {
                if at.whole || at.masks.is_some_and(|m| m.covers(at.exec, exec)) {
                    *set = set.minus(v.def);
                }
                *set != Vgprs::NONE
            });
        }
        self.s = self.s.minus(s.def);
        let taken = match reads(fields, name) {
            Reads::Exactly => true,
            Reads::AsResult => wanted,
            Reads::Loosely => store && *shared,
        };
        if taken {
            self.add(at.exec, if v.relative { Vgprs::ALL } else { v.read });
            self.s = self.s.or(s.read.minus(Sgprs::EXEC));
        }
        address(fields).iter().for_each(|op| self.need(op, at.exec));
        wanted
    }
}

pub(super) fn offsets(cfg: &Cfg, exec_in: &[ExecState], wave64: bool, pixel: bool) -> HashSet<usize> {
    let all = || cfg.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name().is_some_and(approximated)).map(|i| i.offset);
    let mut found = HashSet::new();
    if all().next().is_none() {
        return found;
    }
    if cfg.uses_dynamic_vgprs || cfg.blocks.iter().any(|b| matches!(b.term, Terminator::IndirectJump { .. } | Terminator::Call { .. })) {
        return all().collect();
    }
    let n = cfg.blocks.len();
    let whole: Vec<Vec<bool>> = (0..n)
        .map(|b| {
            let mut state = exec_in.get(b).cloned();
            cfg.blocks[b]
                .insts
                .iter()
                .map(|inst| {
                    let whole = !cfg.modifies_exec || state.as_ref().is_some_and(|s| s.exec == ALL || pixel && s.exec == LIVE);
                    if let Some(s) = state.as_mut() {
                        s.step(inst, wave64, pixel);
                    }
                    whole
                })
                .collect()
        })
        .collect();
    let masks = Masks::of(cfg, wave64);
    let mut entry = vec![Exact::default(); n];
    let mut shared = false;
    loop {
        let before = shared;
        let mut moved = false;
        for b in (0..n).rev() {
            let mut state = Exact::default();
            for next in cfg.successors(b).into_iter().filter(|&t| t < n) {
                state.join(&entry[next]);
            }
            for (i, inst) in cfg.blocks[b].insts.iter().enumerate().rev() {
                let Some(name) = inst.name() else { continue };
                let place = Place { masks: masks.as_ref(), exec: masks.as_ref().map_or(0, |m| m.at(b, i)), whole: whole[b][i], wave64 };
                if state.step_back(&inst.fields(wave64), name, &place, &mut shared) && approximated(name) {
                    found.insert(inst.offset);
                }
            }
            moved |= entry[b].join(&state);
        }
        if !moved && shared == before {
            return found;
        }
    }
}

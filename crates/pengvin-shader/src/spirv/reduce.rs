//! Whole-wave reductions as DPP butterflies: `v_cndmask(IDENTITY)` holds off lanes at the identity, DPP steps and `v_permlanex16` reduce, `v_readlane` reads the result (wave64 folds one half into the other first: the low half, or the high half in the masked DPP8 form).
//! Under Vulkan lanes a pixel wave never launched are not invocations (shuffles from them are undefined), so the butterfly result is replaced by a subgroup reduction of the masked value.

use std::collections::HashMap;

use crate::gfx10::effects;
use crate::gfx10::{Fields, Instruction, Operand};

use super::SpirvError;
use super::lower::LoweringCtx;
use super::ops::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Combine {
    UMin,
    UMax,
    SMin,
    SMax,
    Or,
    And,
    Xor,
    Add,
}

impl Combine {
    fn of(name: &str) -> Option<Self> {
        Some(match name {
            "v_min_u32" => Self::UMin,
            "v_max_u32" => Self::UMax,
            "v_min_i32" => Self::SMin,
            "v_max_i32" => Self::SMax,
            "v_or_b32" => Self::Or,
            "v_and_b32" => Self::And,
            "v_xor_b32" => Self::Xor,
            "v_add_nc_u32" | "v_add_u32" => Self::Add,
            _ => return None,
        })
    }

    pub(crate) fn identity(self) -> u32 {
        match self {
            Self::UMin | Self::And => u32::MAX,
            Self::UMax | Self::Or | Self::Xor | Self::Add => 0,
            Self::SMin => i32::MAX as u32,
            Self::SMax => i32::MIN as u32,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Act {
    Capture { slot: usize, reg: u8, op: Combine },
    Settle { slot: usize, reg: u8, tmp: u8 },
    Fold { slot: usize, op: Combine, high: bool },
    Read { slot: usize, high: bool },
}

fn literal(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c @ 128..=192) => Some(u32::from(c - 128)),
        Operand::Const(c @ 193..=208) => Some(0u32.wrapping_sub(u32::from(c - 192))),
        Operand::Literal(x) => Some(x),
        _ => None,
    }
}

fn vreg(op: &Operand) -> Option<u8> {
    match *op {
        Operand::Vector { reg, dwords: 1 } => Some(reg),
        _ => None,
    }
}

fn covers(op: &Operand, reg: u8) -> bool {
    matches!(*op, Operand::Vector { reg: r, dwords } if (u16::from(r)..u16::from(r) + u16::from(dwords)).contains(&u16::from(reg)))
}

fn writes_vgpr(fields: &Fields, name: &str, reg: u8) -> bool {
    effects::vgprs(fields, name).write.has(usize::from(reg))
}

fn writes_exec(fields: &Fields, name: &str) -> bool {
    let written = effects::sgprs(fields, name, true).write;
    written.has(126)
        || written.has(127)
        || name.starts_with("s_cbranch_exec")
        || name.starts_with("s_setpc")
        || name.starts_with("s_swappc")
}

fn writes_sgpr(fields: &Fields, name: &str, code: u8, dwords: u8) -> bool {
    let written = effects::sgprs(fields, name, true).write;
    (code..code.saturating_add(dwords)).any(|c| c >= 128 || written.has(usize::from(c)))
}

struct Inst<'a> {
    name: &'a str,
    fields: Fields,
}

fn next_use(insts: &[Inst], from: usize, reg: u8, also: Option<u8>) -> Option<usize> {
    for (k, inst) in insts.iter().enumerate().skip(from + 1) {
        let touches = |r: u8| match &inst.fields {
            Fields::Valu(v) => {
                v.src.iter().any(|s| covers(s, r)) || writes_vgpr(&inst.fields, inst.name, r)
            }
            _ => writes_vgpr(&inst.fields, inst.name, r),
        };
        if touches(reg) {
            return Some(k);
        }
        if also.is_some_and(touches) || writes_exec(&inst.fields, inst.name) {
            return None;
        }
        if !matches!(
            inst.fields,
            Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. } | Fields::Valu(_)
        ) {
            return None;
        }
    }
    None
}

fn dpp_step(inst: &Inst, reg: u8, op: Combine, ctrl: u16) -> bool {
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    Combine::of(inst.name) == Some(op)
        && v.dst.as_ref().and_then(vreg) == Some(reg)
        && v.src.len() == 2
        && v.src.iter().all(|s| vreg(s) == Some(reg))
        && v.neg == 0
        && v.abs == 0
        && !v.clamp
        && v.sdwa.is_none()
        && matches!(v.dpp, Some(crate::gfx10::Dpp::Row { ctrl: c, row_mask: 0xf, bank_mask: 0xf, fi: true, .. }) if c == ctrl)
}

const LANES_STEPS: [u32; 3] = [0x00de_54c1, 0x0093_6012, 0x0000_0924];

fn dpp8_step(inst: &Inst, reg: u8, op: Combine, sel: u32) -> bool {
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    Combine::of(inst.name) == Some(op)
        && v.dst.as_ref().and_then(vreg) == Some(reg)
        && v.src.len() == 2
        && v.src.iter().all(|s| vreg(s) == Some(reg))
        && v.neg == 0
        && v.abs == 0
        && !v.clamp
        && v.sdwa.is_none()
        && matches!(v.dpp, Some(crate::gfx10::Dpp::Lanes { sel: s, .. }) if s == sel)
}

/// The DPP8 butterfly's last step, `op reg, reg, reg row_mirror` writing every lane: lane `i` takes lane `15 - i` of its row.
/// FI and BOUND_CTRL are not looked at: with every lane on no source lane is off, and row_mirror never leaves the row.
fn row_mirror_step(inst: &Inst, reg: u8, op: Combine) -> bool {
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    Combine::of(inst.name) == Some(op)
        && v.dst.as_ref().and_then(vreg) == Some(reg)
        && v.src.len() == 2
        && v.src.iter().all(|s| vreg(s) == Some(reg))
        && v.neg == 0
        && v.abs == 0
        && !v.clamp
        && v.sdwa.is_none()
        && matches!(
            v.dpp,
            Some(crate::gfx10::Dpp::Row {
                ctrl: 0x140,
                row_mask: 0xf,
                bank_mask: 0xf,
                ..
            })
        )
}

/// The mask a masked reduction holds its lanes under: `s_and_b32` (wave32) or `s_and_b64` (wave64) of the saved exec with another mask, into a register apart from the saved one.
fn and_with_saved(inst: &Inst, saved: u8, dwords: u8) -> Option<u8> {
    if inst.name != if dwords == 2 { "s_and_b64" } else { "s_and_b32" } {
        return None;
    }
    let Fields::Sop {
        dst: Some(Operand::Scalar { code, dwords: d }),
        src,
        ..
    } = &inst.fields
    else {
        return None;
    };
    let from_saved = |op: &Operand| *op == (Operand::Scalar { code: saved, dwords });
    let apart = code.abs_diff(saved) >= dwords;
    (*d == dwords && src.len() == 2 && src.iter().any(from_saved) && apart).then_some(*code)
}

fn plain(v: &crate::gfx10::Valu) -> bool {
    v.neg == 0 && v.abs == 0 && !v.clamp && v.omod == 0 && v.sdwa.is_none() && v.dpp.is_none()
}

pub(crate) fn plan(block: &[Instruction], wave64: bool) -> HashMap<usize, Act> {
    let mut acts = HashMap::new();
    if !block.iter().any(|i| i.name() == Some("v_permlanex16_b32")) {
        return acts;
    }
    let insts: Vec<Inst> = block
        .iter()
        .map(|i| Inst {
            name: i.name().unwrap_or(""),
            fields: i.fields(wave64),
        })
        .collect();
    let mut slot = 0usize;
    for (at, inst) in insts.iter().enumerate() {
        let saveexec = if wave64 {
            "s_or_saveexec_b64"
        } else {
            "s_or_saveexec_b32"
        };
        if inst.name != saveexec {
            continue;
        }
        let Fields::Sop {
            dst:
                Some(Operand::Scalar {
                    code: saved,
                    dwords,
                }),
            src,
            ..
        } = &inst.fields
        else {
            continue;
        };
        if src.first().and_then(literal) != Some(u32::MAX) || *dwords != if wave64 { 2 } else { 1 }
        {
            continue;
        }
        let (saved, dwords) = (*saved, *dwords);
        let mut found = None;
        let mut derived: Option<u8> = None;
        let mut from_derived = None;
        for (k, i) in insts.iter().enumerate().skip(at + 1) {
            if writes_exec(&i.fields, i.name) || writes_sgpr(&i.fields, i.name, saved, dwords) {
                break;
            }
            if let Some(m) = and_with_saved(i, saved, dwords) {
                derived = Some(m);
                continue;
            }
            if derived.is_some_and(|m| writes_sgpr(&i.fields, i.name, m, dwords)) {
                derived = None;
            }
            if i.name != "v_cndmask_b32" {
                continue;
            }
            let Fields::Valu(v) = &i.fields else { break };
            if v.src.len() != 3 || !plain(v) {
                continue;
            }
            if v.src[2]
                == (Operand::Scalar {
                    code: saved,
                    dwords,
                })
            {
                found = Some((k, false));
                break;
            }
            if from_derived.is_none()
                && derived.is_some_and(|m| v.src[2] == (Operand::Scalar { code: m, dwords }))
            {
                from_derived = Some((k, true));
            }
        }
        let Some((mask_at, masked)) = found.or(from_derived) else {
            continue;
        };
        let Fields::Valu(v) = &insts[mask_at].fields else {
            continue;
        };
        let (Some(reg), Some(ident)) = (v.dst.as_ref().and_then(vreg), literal(&v.src[0])) else {
            continue;
        };
        if vreg(&v.src[1]).is_none() {
            continue;
        }
        let Some(first) = next_use(&insts, mask_at, reg, None) else {
            continue;
        };
        let Some(op) = Combine::of(insts[first].name) else {
            continue;
        };
        if op.identity() != ident {
            continue;
        }
        let mut at_step = mask_at;
        let mut ok = true;
        if masked {
            for step in 0..4 {
                let next = next_use(&insts, at_step, reg, None);
                let fits = next.is_some_and(|k| match LANES_STEPS.get(step) {
                    Some(&sel) => dpp8_step(&insts[k], reg, op, sel),
                    None => row_mirror_step(&insts[k], reg, op),
                });
                match next {
                    Some(k) if fits => at_step = k,
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
        } else {
            for ctrl in [0xb1u16, 0x4e, 0x141, 0x140] {
                match next_use(&insts, at_step, reg, None) {
                    Some(k) if dpp_step(&insts[k], reg, op, ctrl) => at_step = k,
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
        }
        if !ok {
            continue;
        }
        let Some(perm) = next_use(&insts, at_step, reg, None) else {
            continue;
        };
        let Fields::Valu(pv) = &insts[perm].fields else {
            continue;
        };
        let Some(tmp) = pv.dst.as_ref().and_then(vreg) else {
            continue;
        };
        if insts[perm].name != "v_permlanex16_b32"
            || tmp == reg
            || pv.src.len() < 3
            || vreg(&pv.src[0]) != Some(reg)
            || literal(&pv.src[1]) != Some(0)
            || literal(&pv.src[2]) != Some(0)
            || pv.opsel != 0
        {
            continue;
        }
        let Some(join) = next_use(&insts, perm, reg, Some(tmp)) else {
            continue;
        };
        let Fields::Valu(jv) = &insts[join].fields else {
            continue;
        };
        let pair = (jv.src.first().and_then(vreg), jv.src.get(1).and_then(vreg));
        if Combine::of(insts[join].name) != Some(op)
            || jv.dst.as_ref().and_then(vreg) != Some(reg)
            || jv.src.len() != 2
            || !plain(jv)
            || !(pair == (Some(reg), Some(tmp)) || pair == (Some(tmp), Some(reg)))
        {
            continue;
        }
        let mut end = join;
        let mut steps = vec![
            (mask_at, Act::Capture { slot, reg, op }),
            (join, Act::Settle { slot, reg, tmp }),
        ];
        if wave64 {
            let Some(read) = next_use(&insts, join, reg, None) else {
                continue;
            };
            let Fields::Valu(rv) = &insts[read].fields else {
                continue;
            };
            let Some(Operand::Scalar {
                code: sa,
                dwords: 1,
            }) = rv.dst
            else {
                continue;
            };
            let half = super::execflow::const_lane(&rv.src[1], true);
            if insts[read].name != "v_readlane_b32"
                || vreg(&rv.src[0]) != Some(reg)
                || !matches!(half, Some(0 | 32))
            {
                continue;
            }
            let high = half == Some(32);
            let Some(fold) = next_use(&insts, read, reg, None) else {
                continue;
            };
            let Fields::Valu(fv) = &insts[fold].fields else {
                continue;
            };
            if Combine::of(insts[fold].name) != Some(op)
                || fv.dst.as_ref().and_then(vreg) != Some(reg)
                || fv.src.len() != 2
                || !plain(fv)
                || fv.src[0]
                    != (Operand::Scalar {
                        code: sa,
                        dwords: 1,
                    })
                || vreg(&fv.src[1]) != Some(reg)
                || insts[read + 1..fold]
                    .iter()
                    .any(|i| writes_sgpr(&i.fields, i.name, sa, 1))
            {
                continue;
            }
            steps.push((read, Act::Read { slot, high }));
            steps.push((fold, Act::Fold { slot, op, high }));
            end = fold;
        }
        for (k, i) in insts.iter().enumerate().skip(end + 1) {
            if writes_vgpr(&i.fields, i.name, reg) {
                break;
            }
            let Fields::Valu(rv) = &i.fields else {
                continue;
            };
            if i.name == "v_readlane_b32"
                && vreg(&rv.src[0]) == Some(reg)
                && let Some(lane) = super::execflow::const_lane(&rv.src[1], wave64)
            {
                steps.push((
                    k,
                    Act::Read {
                        slot,
                        high: wave64 && lane >= 32,
                    },
                ));
            } else if i.name == "v_readfirstlane_b32"
                && !wave64
                && rv.src.first().and_then(vreg) == Some(reg)
            {
                steps.push((k, Act::Read { slot, high: false }));
            }
        }
        if steps.iter().any(|(k, _)| acts.contains_key(k)) {
            continue;
        }
        acts.extend(steps);
        slot += 1;
    }
    acts
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Reduction {
    rows: [u32; 4],
    lo: u32,
    hi: u32,
}

impl LoweringCtx<'_> {
    fn reduce_combine(&mut self, op: Combine, a: u32, b: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        match op {
            Combine::UMin => self.b.glsl(u32_ty, GLSL_U_MIN, &[a, b]),
            Combine::UMax => self.b.glsl(u32_ty, GLSL_U_MAX, &[a, b]),
            Combine::SMin => self.b.glsl(u32_ty, GLSL_S_MIN, &[a, b]),
            Combine::SMax => self.b.glsl(u32_ty, GLSL_S_MAX, &[a, b]),
            Combine::Or => self.b.emit_res(OP_BITWISE_OR, u32_ty, &[a, b]),
            Combine::And => self.b.emit_res(OP_BITWISE_AND, u32_ty, &[a, b]),
            Combine::Xor => self.b.emit_res(OP_BITWISE_XOR, u32_ty, &[a, b]),
            Combine::Add => self.b.emit_res(OP_I_ADD, u32_ty, &[a, b]),
        }
    }

    fn reduce_row(&mut self) -> u32 {
        let u32_ty = self.b.ty_u32();
        let lane = self.subgroup_local_id();
        let c4 = self.b.const_u32(4);
        self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[lane, c4])
    }

    fn reduce_over_row(&mut self, op: Combine, value: u32, row: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let mine = self.reduce_row();
        let k = self.b.const_u32(row);
        let inside = self.b.emit_res(OP_I_EQUAL, bool_ty, &[mine, k]);
        let ident = self.b.const_u32(op.identity());
        let value = self.b.select(u32_ty, inside, value, ident);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_ARITHMETIC);
        let scope = self.b.const_u32(SCOPE_SUBGROUP);
        let opcode = match op {
            Combine::Add => OP_GROUP_NON_UNIFORM_I_ADD,
            Combine::SMin => OP_GROUP_NON_UNIFORM_S_MIN,
            Combine::UMin => OP_GROUP_NON_UNIFORM_U_MIN,
            Combine::SMax => OP_GROUP_NON_UNIFORM_S_MAX,
            Combine::UMax => OP_GROUP_NON_UNIFORM_U_MAX,
            Combine::And => OP_GROUP_NON_UNIFORM_BITWISE_AND,
            Combine::Or => OP_GROUP_NON_UNIFORM_BITWISE_OR,
            Combine::Xor => OP_GROUP_NON_UNIFORM_BITWISE_XOR,
        };
        self.b
            .emit_res(opcode, u32_ty, &[scope, GROUP_OPERATION_REDUCE, value])
    }

    fn reduce_pick(&mut self, values: &[u32], index: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let mut out = values[0];
        for (k, &v) in values.iter().enumerate().skip(1) {
            let c = self.b.const_u32(k as u32);
            let hit = self.b.emit_res(OP_I_EQUAL, bool_ty, &[index, c]);
            out = self.b.select(u32_ty, hit, v, out);
        }
        out
    }

    fn folded_reduction(&mut self, inst: &Instruction, act: Act) -> Result<(), SpirvError> {
        let mut done = Ok(());
        let whole = matches!(act, Act::Settle { .. });
        self.each_half(|ctx| {
            if done.is_ok() {
                done = if whole { ctx.lower_with_reductions(inst, Some(act)) } else { ctx.lower_inst(inst) };
            }
        });
        done?;
        let word = self.b.ty_u32();
        match act {
            Act::Capture { slot, reg, op } => {
                let zero = self.b.const_u32(0);
                let values: [u32; 4] = std::array::from_fn(|row| {
                    self.set_half(Some(row as u8 / 2));
                    let masked = self.read_vgpr(reg);
                    self.reduce_over_row(op, masked, row as u32)
                });
                self.set_half(None);
                let lower = self.reduce_combine(op, values[0], values[1]);
                let upper = self.reduce_combine(op, values[2], values[3]);
                let mut keep = |value: u32| {
                    let var = self.b.local_var_init(word, zero);
                    self.b.store(var, value);
                    var
                };
                let rows = values.map(&mut keep);
                let (lo, hi) = (keep(lower), keep(upper));
                self.reductions.insert(slot, Reduction { rows, lo, hi });
            }
            Act::Fold { slot, op, high } => {
                let Some(r) = self.reductions.get(&slot).copied() else { return Ok(()) };
                let [lo, hi] = [r.lo, r.hi].map(|var| self.b.load(word, var));
                let read = if high { hi } else { lo };
                for (var, value) in [(r.lo, lo), (r.hi, hi)] {
                    let folded = self.reduce_combine(op, read, value);
                    self.b.store(var, folded);
                }
            }
            Act::Settle { .. } | Act::Read { .. } => {}
        }
        Ok(())
    }

    pub(crate) fn lower_with_reductions(
        &mut self,
        inst: &Instruction,
        act: Option<Act>,
    ) -> Result<(), SpirvError> {
        let Some(act) = act else {
            return self.lower_inst(inst);
        };
        if self.w64.folded && self.outside_halves() && !matches!(act, Act::Read { .. }) {
            return self.folded_reduction(inst, act);
        }
        // The reduction's own code, around the instruction and after it, is charged to the instruction.
        let _tally = super::op_tally::structure(inst.name().unwrap_or(super::op_tally::OUTSIDE), "reduction");
        let u32_ty = self.b.ty_u32();
        let slot = match act {
            Act::Capture { slot, .. }
            | Act::Settle { slot, .. }
            | Act::Fold { slot, .. }
            | Act::Read { slot, .. } => slot,
        };
        let live = self.reductions.get(&slot).copied();
        let n_rows = if self.wave64 { 4 } else { 2 };
        match act {
            Act::Capture { reg, op, .. } => {
                self.lower_inst(inst)?;
                let masked = self.read_vgpr(reg);
                let zero = self.b.const_u32(0);
                let mut rows = [0u32; 4];
                let mut values = Vec::new();
                for (k, row) in rows.iter_mut().enumerate().take(n_rows) {
                    let v = self.reduce_over_row(op, masked, k as u32);
                    values.push(v);
                    *row = self.b.local_var_init(u32_ty, zero);
                    self.b.store(*row, v);
                }
                let mut lo_v = self.reduce_combine(op, values[0], values[1]);
                let mut hi_v = if self.wave64 {
                    self.reduce_combine(op, values[2], values[3])
                } else {
                    lo_v
                };
                if self.w64.active() && !self.w64_local_half {
                    let own = self.reduce_combine(op, lo_v, hi_v);
                    let ident = self.b.const_u32(op.identity());
                    (lo_v, hi_v) = self.w64_exchange_halves(own, ident);
                }
                let lo = self.b.local_var_init(u32_ty, zero);
                let hi = self.b.local_var_init(u32_ty, zero);
                self.b.store(lo, lo_v);
                self.b.store(hi, hi_v);
                self.reductions.insert(slot, Reduction { rows, lo, hi });
                Ok(())
            }
            Act::Settle { reg, tmp, .. } => {
                self.lower_inst(inst)?;
                let Some(r) = live else { return Ok(()) };
                let rows: Vec<u32> = r.rows[..n_rows]
                    .iter()
                    .map(|&v| self.b.load(u32_ty, v))
                    .collect();
                let row = self.reduce_row();
                let one = self.b.const_u32(1);
                let other = self.b.emit_res(OP_BITWISE_XOR, u32_ty, &[row, one]);
                let across = self.reduce_pick(&rows, other);
                self.write_vgpr_raw(tmp, across);
                let lo = self.b.load(u32_ty, r.lo);
                let value = if self.wave64 {
                    let hi = self.b.load(u32_ty, r.hi);
                    let c1 = self.b.const_u32(1);
                    let half = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[row, c1]);
                    self.reduce_pick(&[lo, hi], half)
                } else {
                    lo
                };
                self.write_vgpr_raw(reg, value);
                Ok(())
            }
            Act::Fold { op, high, .. } => {
                self.lower_inst(inst)?;
                let Some(r) = live else { return Ok(()) };
                let lo = self.b.load(u32_ty, r.lo);
                let hi = self.b.load(u32_ty, r.hi);
                let read = if high { hi } else { lo };
                let new_lo = self.reduce_combine(op, read, lo);
                let new_hi = self.reduce_combine(op, read, hi);
                self.b.store(r.lo, new_lo);
                self.b.store(r.hi, new_hi);
                Ok(())
            }
            Act::Read { high, .. } => {
                let (Some(r), Fields::Valu(v)) = (live, inst.fields(self.wave64)) else {
                    return self.lower_inst(inst);
                };
                let Some(Operand::Scalar { code, .. }) = v.dst else {
                    return self.lower_inst(inst);
                };
                self.at = inst.offset as u32;
                let value = self.b.load(u32_ty, if high { r.hi } else { r.lo });
                self.write_sgpr(code, value);
                Ok(())
            }
        }
    }
}

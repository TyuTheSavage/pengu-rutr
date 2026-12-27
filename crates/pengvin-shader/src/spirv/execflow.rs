use crate::spirv::cfg::Cond;
use crate::gfx10::effects::{self, Sgprs, Spaces, Vgprs};
use crate::gfx10::{Fields, Instruction, Operand};

use super::cfg::{Cfg, Terminator};

pub(crate) const UNKNOWN: u8 = 0;
pub(crate) const LIVE: u8 = 1;
pub(crate) const ALL: u8 = 2;
pub(super) const ENTRY: u8 = 3;

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct ExecState {
    pub exec: u8,
    sgpr: [u8; 128],
    nonempty_masks: u128,
    single_masks: u128,
}

impl ExecState {
    const EXEC: u128 = 1 << 126;

    pub(crate) fn exec_nonempty(&self) -> bool {
        self.nonempty_masks & Self::EXEC != 0
    }

    pub(crate) fn exec_at_most_one(&self) -> bool {
        self.single_masks & Self::EXEC != 0
    }

    pub(super) fn meet(&mut self, other: &Self) -> bool {
        let mut changed = self.nonempty_masks & !other.nonempty_masks != 0;
        self.nonempty_masks &= other.nonempty_masks;
        changed |= self.single_masks & !other.single_masks != 0;
        self.single_masks &= other.single_masks;
        let mut join = |a: &mut u8, b: u8| {
            let v = if *a == b { b } else { UNKNOWN };
            if v != *a {
                *a = v;
                changed = true;
            }
        };
        join(&mut self.exec, other.exec);
        for (a, &b) in self.sgpr.iter_mut().zip(&other.sgpr) {
            join(a, b);
        }
        changed
    }

    fn value(&self, op: &Operand, lanes: u8) -> u8 {
        match *op {
            Operand::Scalar { code: 126, .. } => self.exec,
            Operand::Const(193) => ALL,
            Operand::Literal(u32::MAX) if lanes == 1 => ALL,
            Operand::Scalar { code, .. } if usize::from(code) + usize::from(lanes) <= 106 => {
                let v = self.sgpr[usize::from(code)];
                if (1..lanes).all(|k| self.sgpr[usize::from(code + k)] == v) {
                    v
                } else {
                    UNKNOWN
                }
            }
            _ => UNKNOWN,
        }
    }

    fn forget(&mut self, written: Sgprs, wave64: bool) {
        let killed = written.0 | if wave64 { written.0 >> 1 } else { 0 };
        self.nonempty_masks &= !killed;
        self.single_masks &= !killed;
        for reg in written.regs() {
            self.sgpr[reg] = UNKNOWN;
        }
    }

    pub(crate) fn step(&mut self, inst: &Instruction, wave64: bool, pixel: bool) {
        let name = inst.name().unwrap_or("");
        let fields = inst.fields(wave64);
        let lanes = if wave64 { 2u8 } else { 1 };
        let written = effects::sgprs(&fields, name, wave64).write;
        let exec_written = effects::exec(inst, &fields, name, wave64).write;
        let suffix = if wave64 { "_b64" } else { "_b32" };
        let base = name.strip_suffix(suffix);
        let mut new_exec = UNKNOWN;
        let mut new_dst: Option<(u8, u8)> = None;
        let mut nonempty = 0;
        let mut single = 0;
        if name.starts_with("s_movrel") || name.starts_with("s_set_gpr_idx") {
            self.nonempty_masks = 0;
            self.single_masks = 0;
        }
        if let Fields::Sop {
            dst: Some(Operand::Scalar { code: dst, .. }),
            src,
            ..
        } = &fields
        {
            let dst = *dst;
            if wave64 {
                let one = |o: &Operand| matches!(o, Operand::Scalar { code: c @ 0..=104, dwords: 2 }
                    if self.single_masks & (1u128 << *c) != 0);
                match base {
                    Some("s_lshl") if dst <= 104 && matches!(src.first(), Some(Operand::Const(129) | Operand::Literal(1))) => {
                        single = 1u128 << dst;
                    }
                    Some("s_and_saveexec") if dst <= 104 && src.first().is_some_and(one) => single = Self::EXEC,
                    Some("s_and") if dst == 126 && src.iter().any(one) => single = Self::EXEC,
                    _ => {}
                }
            }
            let copies_mask = match (base, src.first()) {
                (Some("s_mov"), Some(Operand::Scalar { code, dwords })) => {
                    (dst == 126 || dst + lanes <= 106)
                        && *dwords == lanes
                        && self.nonempty_masks & (1u128 << *code) != 0
                }
                (Some(op), _) if op.ends_with("_saveexec") => dst + lanes <= 106 && self.exec_nonempty(),
                _ => false,
            };
            if copies_mask {
                nonempty = 1u128 << dst;
            }
            if base == Some("s_or_saveexec") && self.exec_nonempty() {
                nonempty |= Self::EXEC;
            }
            let v = |i: usize| src.get(i).map_or(UNKNOWN, |o| self.value(o, lanes));
            let result = match base {
                Some("s_mov") => Some(v(0)),
                Some("s_wqm") => Some(match v(0) {
                    ALL => ALL,
                    LIVE if pixel => ALL,
                    LIVE => LIVE,
                    _ => UNKNOWN,
                }),
                Some("s_or") => Some(match (v(0), v(1)) {
                    (ALL, _) | (_, ALL) => ALL,
                    (LIVE, LIVE) => LIVE,
                    _ => UNKNOWN,
                }),
                Some("s_and") => Some(match (v(0), v(1)) {
                    (ALL, x) | (x, ALL) => x,
                    (LIVE, LIVE) => LIVE,
                    _ => UNKNOWN,
                }),
                Some("s_and_saveexec") => {
                    new_exec = match (self.exec, v(0)) {
                        (ALL, x) | (x, ALL) => x,
                        (LIVE, LIVE) => LIVE,
                        _ => UNKNOWN,
                    };
                    Some(self.exec)
                }
                Some("s_or_saveexec") => {
                    new_exec = match (self.exec, v(0)) {
                        (ALL, _) | (_, ALL) => ALL,
                        (LIVE, LIVE) => LIVE,
                        _ => UNKNOWN,
                    };
                    Some(self.exec)
                }
                _ => None,
            };
            if let Some(r) = result {
                if dst == 126 {
                    new_exec = r;
                } else {
                    new_dst = Some((dst, r));
                }
            }
            if new_exec == ALL {
                nonempty |= Self::EXEC;
            }
            if let Some((d, ALL)) = new_dst
                && usize::from(d) + usize::from(lanes) <= 106
            {
                nonempty |= 1u128 << d;
            }
        }
        self.forget(written, wave64);
        if let Some((dst, r)) = new_dst
            && usize::from(dst) + usize::from(lanes) <= 106
        {
            for k in 0..lanes {
                self.sgpr[usize::from(dst + k)] = r;
            }
        }
        if exec_written {
            self.exec = new_exec;
            self.nonempty_masks &= !Self::EXEC;
            self.single_masks &= !Self::EXEC;
        }
        self.nonempty_masks |= nonempty;
        self.single_masks |= single;
    }
}

fn nonempty_successor(block: &super::cfg::BasicBlock, wave64: bool) -> Option<usize> {
    if let Some((active, _)) = block.term.exec_edges() {
        return Some(active);
    }
    let Terminator::Branch { cond_op: Cond::Op(op @ ("s_cbranch_scc0" | "s_cbranch_scc1")), taken, not_taken } = block.term else {
        return None;
    };
    let name = block.insts.last()?.name()?.strip_suffix(if wave64 { "_b64" } else { "_b32" })?;
    (taken != not_taken && (name.ends_with("_wrexec") || name.ends_with("_saveexec")))
        .then_some(if op == "s_cbranch_scc1" { taken } else { not_taken })
}

pub(crate) fn analyze(
    cfg: &Cfg,
    wave64: bool,
    pixel: bool,
    counted: bool,
    rq: &super::rayquery::Plan,
) -> Vec<ExecState> {
    analyze_with_masks(cfg, wave64, pixel, counted, rq, false)
}

pub(crate) fn analyze_with_masks(
    cfg: &Cfg,
    wave64: bool,
    pixel: bool,
    counted: bool,
    rq: &super::rayquery::Plan,
    track_masks: bool,
) -> Vec<ExecState> {
    let n = cfg.blocks.len();
    let rq_sgpr_written: Vec<u128> = if rq.is_active() {
        (0..n).map(|bi| rq.scalar_writes(bi, wave64)).collect()
    } else {
        Vec::new()
    };
    let track_masks = track_masks && !rq.is_active() && !cfg.blocks.iter().any(|block| {
        matches!(block.term, Terminator::Call { .. } | Terminator::IndirectJump { .. })
    });
    let entry = ExecState {
        exec: if pixel || counted { LIVE } else { ALL },
        sgpr: [UNKNOWN; 128],
        single_masks: 0,
        nonempty_masks: if track_masks && !pixel && !counted { ExecState::EXEC } else { 0 },
    };
    let returns = cfg.returns();
    let mut flow = crate::gfx10::blocks::Forward::new(n, entry, |_, old, new| old.meet(new));
    while let Some((b, mut st)) = flow.next() {
        if let Some(&mask) = rq_sgpr_written.get(b) {
            st.forget(Sgprs(mask), wave64);
        }
        for inst in &cfg.blocks[b].insts {
            st.step(inst, wave64, pixel);
        }
        let nonempty = if track_masks { nonempty_successor(&cfg.blocks[b], wave64) } else { None };
        if !track_masks {
            st.single_masks = 0;
        }
        let term = &cfg.blocks[b].term;
        st.forget(term.scalars(wave64).1.regs, wave64);
        let masks = st.nonempty_masks;
        for s in term.outgoing(&returns) {
            st.nonempty_masks = if nonempty == Some(s) { masks | ExecState::EXEC } else { masks };
            flow.send(s, &st);
        }
    }
    flow.inputs.into_iter()
        .map(|s| {
            s.unwrap_or(ExecState {
                exec: UNKNOWN,
                sgpr: [UNKNOWN; 128],
                single_masks: 0,
                nonempty_masks: 0,
            })
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Lane,
    Scalar,
    Breaker,
}

pub(super) fn preserves_pixel_coverage(cfg: &Cfg, entry: &[ExecState], wave64: bool) -> bool {
    if !super::grid_reads_only(cfg, wave64) {
        return false;
    }
    cfg.blocks.iter().all(|block| {
        if matches!(block.term, Terminator::Call { .. } | Terminator::IndirectJump { .. })
            || block.insts.iter().any(|i| {
                i.name().is_none_or(|n| n.starts_with("s_movrel") || n.starts_with("s_set_gpr_idx"))
            })
        {
            return false;
        }
        let end = matches!(block.term, Terminator::End);
        if !block.insts.iter().any(|i| i.encoding == crate::gfx10::Encoding::Exp) {
            return !end;
        }
        let mut state = entry[block.id].clone();
        let mut finished = false;
        for inst in &block.insts {
            if finished {
                return false;
            }
            if let Fields::Exp { target, done, .. } = inst.fields(wave64) {
                if target > 7 || !matches!(state.exec, LIVE | ALL) {
                    return false;
                }
                finished = done;
            }
            state.step(inst, wave64, true);
        }
        finished == end
    })
}

pub(crate) fn derives_from_quads(cfg: &Cfg) -> bool {
    cfg.blocks.iter().flat_map(|b| &b.insts).any(|inst| {
        inst.encoding == crate::gfx10::Encoding::Mimg
            && inst.name().is_some_and(|name| {
                let op = crate::gfx10::ImageOp::decode(name);
                !op.gather() && op.implicit_lod()
            })
    })
}

fn class_of(inst: &Instruction, fields: &Fields, name: &str, quads: bool) -> Class {
    use crate::gfx10::Encoding as E;
    let fence = effects::fence(name);
    let lanes = effects::lanes(inst, fields, name, true);
    if fence.mode || effects::exec(inst, fields, name, true).write || quads && lanes.quad {
        return Class::Breaker;
    }
    match inst.encoding {
        E::Sop1 | E::Sop2 | E::Sopc | E::Sopk => {
            if name.starts_with("s_movrel") || name.starts_with("s_set_gpr_idx") {
                Class::Breaker
            } else {
                Class::Scalar
            }
        }
        E::Sopp => {
            if fence.barrier || fence.message {
                Class::Breaker
            } else {
                Class::Scalar
            }
        }
        E::Smem => {
            if effects::memory(inst, fields, name).write.any() || fence.cache {
                Class::Breaker
            } else {
                Class::Scalar
            }
        }
        E::Exp => Class::Breaker,
        E::Ds => {
            if fence.barrier {
                Class::Breaker
            } else if lanes.cross {
                Class::Scalar
            } else {
                Class::Lane
            }
        }
        E::Vop1 | E::Vop2 | E::Vopc | E::Vop3 | E::Vop3p => {
            if !matches!(fields, Fields::Valu(_)) {
                return Class::Breaker;
            }
            let cross = lanes.cross;
            let scalar_dst = (0..126).any(|c| effects::operands(fields, name).write.has(c));
            let ballot = name.starts_with("v_cmp_")
                || name.contains("_co_")
                || name.starts_with("v_div_scale")
                || name.starts_with("v_mad_u64_u32")
                || name.starts_with("v_mad_i64_i32");
            if cross || (scalar_dst && !ballot) {
                Class::Scalar
            } else {
                Class::Lane
            }
        }
        _ => Class::Lane,
    }
}

pub(crate) fn empty_on_zero(insts: &[Instruction], wave64: bool, quads: bool) -> bool {
    insts.iter().all(|inst| {
        let name = inst.name().unwrap_or("");
        if matches!(name, "s_clause" | "s_waitcnt" | "s_nop") {
            return true;
        }
        let fields = inst.fields(wave64);
        if class_of(inst, &fields, name, quads) != Class::Lane {
            return false;
        }
        match fields {
            Fields::Valu(v) => {
                matches!(v.dst, Some(Operand::Vector { .. }))
                    && v.carry.is_none()
                    && !name.contains("_co_")
                    && !name.starts_with("v_div_scale_")
                    && !name.starts_with("v_mad_i64_")
                    && !name.starts_with("v_mad_u64_")
            }
            Fields::Flat { .. } | Fields::Buffer { .. } | Fields::Image { .. } => true,
            _ => false,
        }
    })
}

fn reads_scc_like(fields: &Fields) -> bool {
    let Fields::Valu(v) = fields else {
        return false;
    };
    v.src.iter().any(|o| matches!(o, Operand::Const(251..=254)))
}

fn writes_memory(inst: &Instruction, fields: &Fields, name: &str) -> bool {
    effects::memory(inst, fields, name).write.has(Spaces::GLOBAL.or(Spaces::SCRATCH))
}

pub(crate) struct RegionPlan {
    pub end: usize,
    pub hoisted: Vec<usize>,
    pub region: Vec<usize>,
}

fn is_lds_region_breaker(inst: &Instruction, fields: &Fields, name: &str) -> bool {
    effects::memory(inst, fields, name).touches(Spaces::LDS.or(Spaces::GDS))
}

pub(crate) fn plan_region(
    insts: &[Instruction],
    start: usize,
    wave64: bool,
    quads: bool,
    break_on_lds: bool,
    break_on_scalar_vcmp: bool,
    defer_region_ballots: bool,
) -> Option<RegionPlan> {
    let mut r_read = Sgprs::NONE;
    let mut r_write = Sgprs::NONE;
    let mut masks = Sgprs::NONE;
    let mut r_scc = false;
    let mut r_stores = false;
    let mut rv_read = Vgprs::NONE;
    let mut rv_write = Vgprs::NONE;
    let mut region: Vec<usize> = Vec::new();
    let mut hoisted: Vec<usize> = Vec::new();
    for (j, inst) in insts.iter().enumerate().skip(start) {
        let name = inst.name().unwrap_or("");
        let fields = inst.fields(wave64);
        match class_of(inst, &fields, name, quads) {
            Class::Breaker => break,
            Class::Lane => {
                if (break_on_lds && is_lds_region_breaker(inst, &fields, name))
                    || (break_on_scalar_vcmp
                        && (super::wave64::is_scalar_uniform_vcmp(&fields, name)
                            || matches!(name, "ds_append" | "ds_consume")))
                {
                    break;
                }
                let sgpr = effects::sgprs(&fields, name, wave64);
                if defer_region_ballots {
                    let lanes = effects::lanes(inst, &fields, name, wave64);
                    let read = if lanes.mask.is_some_and(|base| masks.has(base.into())) {
                        sgpr.read.minus(lanes.mask_only)
                    } else {
                        sgpr.read
                    };
                    if read.overlaps(r_write) {
                        break;
                    }
                    let dst = super::wave64::non_exec_ballot_dst(&fields, name);
                    masks = masks.update_masks(sgpr.write, dst, wave64);
                }
                r_read = r_read.or(sgpr.read);
                r_write = r_write.or(sgpr.write);
                let v = effects::vgprs(&fields, name);
                rv_read = rv_read.or(v.read);
                rv_write = rv_write.or(v.write);
                r_scc |= reads_scc_like(&fields);
                r_stores |= writes_memory(inst, &fields, name);
                region.push(j);
            }
            Class::Scalar => {
                if region.is_empty() {
                    break;
                }
                let s = effects::sgprs(&fields, name, wave64);
                let v = effects::vgprs(&fields, name);
                let clash = s.write.overlaps(r_read.or(r_write)) || s.read.overlaps(r_write);
                let vclash = v.write.overlaps(rv_read.or(rv_write)) || v.read.overlaps(rv_write);
                let m0 = s.write.has(124);
                let smem_after_store = inst.encoding == crate::gfx10::Encoding::Smem && r_stores;
                let scc = r_scc && inst.encoding != crate::gfx10::Encoding::Sopp;
                if clash || vclash || m0 || smem_after_store || scc {
                    break;
                }
                hoisted.push(j);
            }
        }
    }
    let last = *region.last()?;
    hoisted.retain(|&h| h < last);
    Some(RegionPlan {
        end: last + 1,
        hoisted,
        region,
    })
}

fn pure_scalar_alu(name: &str) -> bool {
    const PREFIXES: [&str; 30] = [
        "s_mov_", "s_movk_", "s_bfm_", "s_and_b", "s_or_b", "s_xor_b", "s_andn2_b", "s_orn2_b",
        "s_andn1_b", "s_orn1_b", "s_nand_b", "s_nor_b", "s_xnor_b", "s_not_b", "s_lshl_b",
        "s_lshl1_", "s_lshl2_", "s_lshl3_", "s_lshl4_", "s_lshr_b", "s_ashr_i", "s_bfe_",
        "s_add_u32", "s_sub_u32", "s_add_i32", "s_sub_i32", "s_mul_i32", "s_pack_", "s_brev_",
        "s_sext_",
    ];
    PREFIXES.iter().any(|p| name.starts_with(p))
        || matches!(name, "s_min_u32" | "s_min_i32" | "s_max_u32" | "s_max_i32" | "s_abs_i32")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Sampler {
    Inline,
    Fixed([u32; 4]),
}

#[derive(Clone)]
struct Constants<const N: usize> {
    built: Sgprs,
    words: [Option<u32>; N],
}

impl<const N: usize> Constants<N> {
    fn join(&mut self, other: &Self) -> bool {
        let built = Sgprs(self.built.0 & other.built.0);
        let mut changed = self.built != built;
        self.built = built;
        for (a, &b) in self.words.iter_mut().zip(&other.words) {
            if a.is_some() && *a != b {
                *a = None;
                changed = true;
            }
        }
        changed
    }

    fn value(&self, op: Operand, bits: u32) -> Option<u64> {
        match op {
            Operand::Const(c) => crate::gfx10::inline(c, bits),
            Operand::Literal(v) => Some(u64::from(v)),
            Operand::Scalar { code, .. } => {
                let lo = usize::from(code);
                let word = |r: usize| self.words.get(r).copied().flatten().map(u64::from);
                Some(if bits == 64 { word(lo)? | word(lo + 1)? << 32 } else { word(lo)? })
            }
            _ => None,
        }
    }

    fn compute(&self, name: &str, src: &[Operand], imm: Option<u16>) -> Option<u64> {
        use crate::gfx10::samplers::Op;
        let read = |i: usize, bits| self.value(*src.get(i)?, bits);
        let a = || Some(read(0, 32)? as u32);
        let b = || Some(read(1, 32)? as u32);
        let binary = |op: Op| Some(op.apply(&[a()?, b()?]));
        let word = match name {
            "s_mov_b64" => return read(0, 64),
            "s_not_b64" => return Some(!read(0, 64)?),
            "s_and_b64" => return Some(read(0, 64)? & read(1, 64)?),
            "s_or_b64" => return Some(read(0, 64)? | read(1, 64)?),
            "s_xor_b64" => return Some(read(0, 64)? ^ read(1, 64)?),
            "s_bfm_b64" => return Some(((1u64 << (a()? & 63)) - 1) << (b()? & 63)),
            "s_mov_b32" => a()?,
            "s_movk_i32" => imm? as i16 as u32,
            "s_not_b32" => !a()?,
            "s_brev_b32" => a()?.reverse_bits(),
            "s_sext_i32_i8" => a()? as i8 as u32,
            "s_sext_i32_i16" => a()? as i16 as u32,
            "s_abs_i32" => (a()? as i32).wrapping_abs() as u32,
            "s_and_b32" => binary(Op::And)?,
            "s_or_b32" => binary(Op::Or)?,
            "s_xor_b32" => binary(Op::Xor)?,
            "s_andn2_b32" => binary(Op::AndN2)?,
            "s_orn2_b32" => binary(Op::OrN2)?,
            "s_nand_b32" => binary(Op::Nand)?,
            "s_nor_b32" => binary(Op::Nor)?,
            "s_xnor_b32" => binary(Op::Xnor)?,
            "s_lshl_b32" => binary(Op::Lsl)?,
            "s_lshr_b32" => binary(Op::Lsr)?,
            "s_ashr_i32" => binary(Op::Asr)?,
            "s_add_u32" | "s_add_i32" => binary(Op::Add)?,
            "s_sub_u32" | "s_sub_i32" => binary(Op::Sub)?,
            "s_mul_i32" => binary(Op::Mul)?,
            "s_bfm_b32" => binary(Op::Bfm)?,
            "s_pack_ll_b32_b16" => binary(Op::PackLl)?,
            "s_pack_lh_b32_b16" => binary(Op::PackLh)?,
            "s_pack_hh_b32_b16" => binary(Op::PackHh)?,
            _ => return None,
        };
        Some(u64::from(word))
    }

    fn step(&mut self, inst: &Instruction, wave64: bool) -> Option<Sampler> {
        let name = inst.name().unwrap_or("");
        let fields = inst.fields(wave64);
        if let Fields::Image { sampler: Some(Operand::Scalar { code, .. }), .. } = fields {
            let first = usize::from(code);
            let range = first..first + 4;
            if !range.clone().all(|r| self.built.has(r)) {
                return None;
            }
            return Some(match self.words.get(range) {
                Some(&[Some(a), Some(b), Some(c), Some(d)]) => Sampler::Fixed([a, b, c, d]),
                _ => Sampler::Inline,
            });
        }
        let regs = effects::sgprs(&fields, name, wave64);
        let tracked = if N == 0 { Sgprs::ALLOCATABLE } else { Sgprs::ALLOCATABLE.or(Sgprs::VCC) };
        let written = Sgprs(regs.write.0 & tracked.0);
        if !written.any() {
            return None;
        }
        let mut value = None;
        let mut built = self.built.minus(written);
        if let Fields::Sop { dst: Some(Operand::Scalar { code, .. }), src, imm } = &fields
            && pure_scalar_alu(name) && !name.contains("exec")
            && !regs.read.minus(self.built).any()
            && src.iter().all(|op| matches!(op, Operand::Scalar { .. } | Operand::Const(0..=250) | Operand::Literal(_)))
        {
            built = built.or(written);
            if N != 0 && let Some(v) = self.compute(name, src, *imm) {
                value = Some((usize::from(*code), v));
            }
        }
        self.built = built;
        if N != 0 {
            for reg in written.regs() {
                self.words[reg] = value.map(|(base, v)| (v >> ((reg - base) * 32)) as u32);
            }
        }
        None
    }
}

pub(super) fn samplers<const N: usize>(cfg: &Cfg, wave64: bool) -> std::collections::HashMap<usize, Sampler> {
    const { assert!(N == 0 || N == 108) }
    let initial = Constants { built: Sgprs::NONE, words: [None; N] };
    let inputs = cfg.propagate(initial, |state, block| {
        for inst in &block.insts {
            state.step(inst, wave64);
        }
        let written = block.term.scalars(wave64).1.regs;
        state.built = state.built.minus(written);
        for reg in written.regs() {
            if let Some(word) = state.words.get_mut(reg) {
                *word = None;
            }
        }
    }, Constants::join);
    let mut samplers = std::collections::HashMap::new();
    for (block, entry) in cfg.blocks.iter().zip(inputs) {
        let Some(mut state) = entry else { continue };
        for inst in &block.insts {
            if let Some(sampler) = state.step(inst, wave64) {
                samplers.insert(inst.offset, sampler);
            }
        }
    }
    samplers
}

#[derive(Clone, Copy)]
pub(crate) struct LaneReg {
    pub pure: bool,
}

pub(crate) fn const_lane(o: &Operand, wave64: bool) -> Option<u8> {
    let mask = if wave64 { 63 } else { 31 };
    let v = match *o {
        Operand::Const(c @ 128..=192) => u32::from(c - 128),
        Operand::Const(c @ 193..=208) => 0u32.wrapping_sub(u32::from(c - 192)),
        Operand::Literal(x) => x,
        _ => return None,
    };
    Some((v & mask) as u8)
}

pub(crate) fn lane_regs(cfg: &Cfg, wave64: bool) -> std::collections::HashMap<u8, LaneReg> {
    let mut regs: std::collections::HashMap<u8, LaneReg> = std::collections::HashMap::new();
    let insts = || cfg.blocks.iter().flat_map(|b| b.insts.iter());
    for inst in insts() {
        if inst.name() != Some("v_writelane_b32") {
            continue;
        }
        if let Fields::Valu(v) = inst.fields(wave64)
            && let Some(Operand::Vector { reg, .. }) = v.dst
            && const_lane(&v.src[1], wave64).is_some()
        {
            regs.insert(reg, LaneReg { pure: true });
        }
    }
    if regs.is_empty() {
        return regs;
    }
    for inst in insts() {
        let name = inst.name().unwrap_or("");
        let fields = inst.fields(wave64);
        let lane_op = match (&fields, name) {
            (Fields::Valu(v), "v_writelane_b32") => match v.dst {
                Some(Operand::Vector { reg, .. }) => Some((reg, const_lane(&v.src[1], wave64).is_some())),
                _ => None,
            },
            (Fields::Valu(v), "v_readlane_b32") => match v.src[0] {
                Operand::Vector { reg, .. } => Some((reg, const_lane(&v.src[1], wave64).is_some())),
                _ => None,
            },
            _ => None,
        };
        if let Some((reg, constant)) = lane_op {
            if !constant && let Some(r) = regs.get_mut(&reg) {
                r.pure = false;
            }
            continue;
        }
        let v = effects::vgprs(&fields, name);
        for reg in v.read.or(v.write).regs() {
            if let Some(r) = regs.get_mut(&reg) {
                r.pure = false;
            }
        }
    }
    regs
}

pub(super) fn saved_lane_reads(
    cfg: &Cfg,
    regs: &std::collections::HashMap<u8, LaneReg>,
) -> std::collections::HashSet<usize> {
    let mut reads = std::collections::HashSet::new();
    let mut mixed = Vgprs::NONE;
    for (&reg, usage) in regs {
        if !usage.pure {
            mixed.insert(reg);
        }
    }
    if mixed == Vgprs::NONE || cfg.uses_dynamic_vgprs || cfg.blocks.iter().any(|b| {
        matches!(b.term, Terminator::Call { .. } | Terminator::IndirectJump { .. })
    }) {
        return reads;
    }
    let mut index = [0; 256];
    let mut slots = 0;
    for reg in mixed.regs() {
        index[usize::from(reg)] = slots;
        slots += 1;
    }
    let step = |values: &mut [u32], inst: &Instruction| {
        let name = inst.name().unwrap_or("");
        let fields = inst.fields(false);
        if let Fields::Valu(v) = &fields
            && name == "v_writelane_b32"
            && let Some(Operand::Vector { reg, .. }) = v.dst
            && mixed.contains(reg)
            && let Some(lane) = const_lane(&v.src[1], false)
            && matches!(v.src[0], Operand::Scalar { .. } | Operand::Const(_) | Operand::Literal(_))
        {
            values[index[usize::from(reg)]] |= 1 << lane;
        } else {
            for reg in effects::vgprs(&fields, name).write.and(mixed).regs() {
                values[index[usize::from(reg)]] = 0;
            }
        }
    };
    let inputs = cfg.propagate(vec![0; slots], |values, block| {
        for inst in &block.insts {
            step(values, inst);
        }
    }, |old, new| {
        let mut changed = false;
        for (a, b) in old.iter_mut().zip(new) {
            changed |= *a & !*b != 0;
            *a &= *b;
        }
        changed
    });
    for (block, input) in cfg.blocks.iter().zip(inputs) {
        let Some(mut values) = input else { continue };
        for inst in &block.insts {
            if inst.name() == Some("v_readlane_b32")
                && let Fields::Valu(v) = inst.fields(false)
                && let Operand::Vector { reg, .. } = v.src[0]
                && mixed.contains(reg)
                && let Some(lane) = const_lane(&v.src[1], false)
                && values[index[usize::from(reg)]] & (1 << lane) != 0
            {
                reads.insert(inst.offset);
            }
            step(&mut values, inst);
        }
    }
    reads
}

pub(crate) fn region_reads(cfg: &Cfg, wave64: bool, pixel: bool, quads: bool, counted: bool) -> Vec<(usize, String, usize, String, u8)> {
    let mut found = Vec::new();
    if !cfg.modifies_exec {
        return found;
    }
    let states = analyze(cfg, wave64, pixel, counted, &super::rayquery::Plan::default());
    for blk in &cfg.blocks {
        let mut state = states.get(blk.id).cloned();
        let insts = &blk.insts;
        let mut i = 0;
        while i < insts.len() {
            let all = state.as_ref().is_some_and(|s| s.exec == ALL);
            let plan = if all { None } else { plan_region(insts, i, wave64, quads, false, false, false) };
            let Some(plan) = plan else {
                if let Some(s) = state.as_mut() {
                    s.step(&insts[i], wave64, pixel);
                }
                i += 1;
                continue;
            };
            let mut writer: [Option<usize>; 128] = [None; 128];
            for &r in &plan.region {
                let inst = &insts[r];
                let name = inst.name().unwrap_or("");
                let fields = inst.fields(wave64);
                let ops = effects::operands(&fields, name);
                for c in ops.read.regs().take_while(|&c| c < 126) {
                    if let Some(w) = writer[c] {
                        found.push((insts[w].offset, insts[w].name().unwrap_or("").to_owned(), inst.offset, name.to_owned(), c as u8));
                    }
                }
                for c in ops.write.regs() {
                    writer[c] = Some(r);
                }
            }
            if let Some(s) = state.as_mut() {
                for inst in &insts[i..plan.end] {
                    s.step(inst, wave64, pixel);
                }
            }
            i = plan.end;
        }
    }
    found
}

/// `s_andn2_wrexec sR, sR` right after `s_and_saveexec sR, _` (the DXC loop-exit `exec &= ~mask`): it only narrows EXEC.
fn is_saveexec_andn2_narrow(insts: &[Instruction], ii: usize, wave64: bool) -> bool {
    if ii == 0 {
        return false;
    }
    let suffix = if wave64 { "_b64" } else { "_b32" };
    let cur = &insts[ii];
    let prev = &insts[ii - 1];
    let Some(cur_name) = cur.name().and_then(|n| n.strip_suffix(suffix)) else {
        return false;
    };
    let Some(prev_name) = prev.name().and_then(|n| n.strip_suffix(suffix)) else {
        return false;
    };
    if cur_name != "s_andn2_wrexec" || prev_name != "s_and_saveexec" {
        return false;
    }
    let (
        Fields::Sop { dst: Some(Operand::Scalar { code: c_dst, .. }), src: c_src, .. },
        Fields::Sop { dst: Some(Operand::Scalar { code: p_dst, .. }), .. },
    ) = (cur.fields(wave64), prev.fields(wave64))
    else {
        return false;
    };
    c_dst == p_dst && matches!(c_src.first(), Some(Operand::Scalar { code, .. }) if *code == c_dst)
}

/// What one instruction does to the live vector registers, whatever is live after it.
#[derive(Clone, Copy)]
struct VgprEffect {
    /// Relative register moves: everything is live before it.
    full: bool,
    reads: Vgprs,
    cross_reads: Vgprs,
    kills: Vgprs,
}

fn vgpr_effect(fields: &Fields, name: &str, quads: bool) -> VgprEffect {
    let v = effects::vgprs(fields, name);
    let (reads, kills) = v.live(true);
    VgprEffect {
        full: v.relative,
        reads,
        cross_reads: if quads { v.cross.or(v.quad) } else { v.cross },
        kills,
    }
}

/// Steps the live sets back over one instruction; returns the registers it kills.
fn apply_vgpr_effect(
    effect: &VgprEffect,
    live_curr: &mut Vgprs,
    live_after_widen: &mut Vgprs,
    live_cross: &mut Vgprs,
    kill_widen: bool,
    kill_cross: bool,
) -> Vgprs {
    if effect.full {
        *live_curr = Vgprs::ALL;
        *live_after_widen = Vgprs::ALL;
        *live_cross = Vgprs::ALL;
        return Vgprs::default();
    }
    let VgprEffect { reads, cross_reads, kills, .. } = *effect;
    for i in 0..4 {
        live_curr.0[i] &= !kills.0[i];
        if kill_widen {
            live_after_widen.0[i] &= !kills.0[i];
        }
        if kill_cross {
            live_cross.0[i] &= !kills.0[i];
        }
        live_curr.0[i] |= reads.0[i];
        live_cross.0[i] |= cross_reads.0[i];
    }
    kills
}

/// Returns true when every `EXEC` mask reachable in `cfg` is provably a subset of the entry
/// `LIVE` mask (no lane outside initial `LIVE` can ever become active in `EXEC`).
fn exec_stays_within_live(cfg: &Cfg, wave64: bool, rq: &super::rayquery::Plan) -> bool {
    let lanes = if wave64 { 2usize } else { 1 };
    let suffix = if wave64 { "_b64" } else { "_b32" };
    let returns = cfg.returns();
    let mut flow = crate::gfx10::blocks::Forward::new(cfg.blocks.len(), Sgprs::NONE, |_, old, next| {
        let before = *old;
        old.0 &= next.0;
        *old != before
    });
    while let Some((b, mut saved)) = flow.next() {
        if rq.is_active() {
            saved = saved.minus(Sgprs(rq.scalar_writes(b, wave64)));
        }
        for inst in &cfg.blocks[b].insts {
            let name = inst.name().unwrap_or("");
            let fields = inst.fields(wave64);
            let written = effects::sgprs(&fields, name, wave64).write;
            let mut contained = name.starts_with("v_cmpx_");
            let mut keep = Sgprs::NONE;
            if let Fields::Sop { dst: Some(Operand::Scalar { code, .. }), src, .. } = &fields {
                let subset = |i: usize| match src.get(i) {
                    Some(Operand::Scalar { code: 126, .. } | Operand::Const(128) | Operand::Literal(0)) => true,
                    Some(Operand::Scalar { code: c, .. }) if usize::from(*c) + lanes <= 106 => {
                        !Sgprs::pair(*c, wave64).minus(saved).any()
                    }
                    _ => false,
                };
                let (value, new_exec) = match name.strip_suffix(suffix) {
                    Some("s_mov" | "s_andn2") => (subset(0), None),
                    Some("s_and") => (subset(0) || subset(1), None),
                    Some("s_or") => (subset(0) && subset(1), None),
                    Some("s_and_saveexec" | "s_andn1_saveexec") => (true, Some(true)),
                    Some("s_andn2_wrexec" | "s_or_saveexec") => (true, Some(subset(0))),
                    _ => (false, None),
                };
                contained = new_exec.unwrap_or(*code == 126 && value);
                if usize::from(*code) + lanes <= 106 && value {
                    keep = Sgprs::pair(*code, wave64);
                }
            }
            if !contained && effects::exec(inst, &fields, name, wave64).write {
                return false;
            }
            if name.starts_with("s_movrel") || name.starts_with("s_set_gpr_idx") {
                saved = Sgprs::NONE;
            }
            saved = saved.minus(written).or(keep);
        }
        let term = &cfg.blocks[b].term;
        saved = saved.minus(term.scalars(wave64).1.regs);
        for next in term.outgoing(&returns) {
            flow.send(next, &saved);
        }
    }
    true
}

/// An instruction's part in [`vgpr_live_in`]'s walk, worked out once: the walk goes over a block
/// again each time a successor's sets grow, and decoding and naming each instruction anew on every
/// pass was most of the walk's time.
struct LiveStep {
    fields: Fields,
    /// The scalar registers it writes, a bit each.
    written: u128,
    narrow: bool,
    widens: bool,
    effect: VgprEffect,
}

pub(crate) fn vgpr_live_in(
    cfg: &Cfg,
    exec_in: &[ExecState],
    wave64: bool,
    pixel: bool,
    rq: &super::rayquery::Plan,
) -> Vec<Vgprs> {
    let n = cfg.blocks.len();
    if cfg.uses_dynamic_vgprs
        || cfg.blocks.iter().any(|b| {
            matches!(
                b.term,
                super::cfg::Terminator::Call { .. } | super::cfg::Terminator::IndirectJump { .. }
            )
        })
    {
        return vec![Vgprs::ALL; n];
    }
    let quads = pixel && derives_from_quads(cfg);
    let lanes = if wave64 { 2usize } else { 1 };
    let suffix = if wave64 { "_b64" } else { "_b32" };

    const MAX_SAVED: usize = 106;
    let mut exec_regs: Vec<u8> = Vec::new();
    let mut reg_to_slot: [Option<usize>; 106] = [None; 106];
    let mut add_slot = |code: u8| {
        if usize::from(code) + lanes <= 106
            && reg_to_slot[usize::from(code)].is_none()
            && exec_regs.len() < MAX_SAVED
        {
            let idx = exec_regs.len();
            exec_regs.push(code);
            reg_to_slot[usize::from(code)] = Some(idx);
        }
    };
    for blk in &cfg.blocks {
        for inst in &blk.insts {
            let Some(base) = inst.name().and_then(|nm| nm.strip_suffix(suffix)) else {
                continue;
            };
            if let Fields::Sop { dst, src, .. } = inst.fields(wave64) {
                match base {
                    "s_mov" => {
                        if matches!(dst, Some(Operand::Scalar { code: 126, .. })) {
                            if let Some(Operand::Scalar { code, .. }) = src.first() {
                                add_slot(*code);
                            }
                        } else if matches!(src.first(), Some(Operand::Scalar { code: 126, .. }))
                            && let Some(Operand::Scalar { code, .. }) = dst {
                                add_slot(code);
                            }
                    }
                    "s_and_saveexec" | "s_andn1_saveexec" | "s_andn2_wrexec" | "s_or_saveexec" => {
                        if let Some(Operand::Scalar { code, .. }) = dst {
                            add_slot(code);
                        }
                        if base == "s_or_saveexec"
                            && let Some(Operand::Scalar { code, .. }) = src.first()
                        {
                            add_slot(*code);
                        }
                    }
                    "s_andn2" => {
                        if matches!(dst, Some(Operand::Scalar { code: 126, .. }))
                            && let Some(Operand::Scalar { code, .. }) = src.first()
                            && *code != 126
                        {
                            add_slot(*code);
                        }
                    }
                    "s_and"
                        if matches!(dst, Some(Operand::Scalar { code: 126, .. }))
                            && src.len() >= 2
                            && !matches!(src[0], Operand::Scalar { code: 126, .. })
                            && !matches!(src[1], Operand::Scalar { code: 126, .. }) =>
                    {
                        if let Operand::Scalar { code, .. } = src[0] {
                            add_slot(code);
                        }
                        if let Operand::Scalar { code, .. } = src[1] {
                            add_slot(code);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    let mut extra_regs: Vec<u8> = Vec::new();
    for blk in &cfg.blocks {
        for inst in &blk.insts {
            if inst.name().and_then(|nm| nm.strip_suffix(suffix)) == Some("s_mov")
                && let Fields::Sop {
                    dst: Some(Operand::Scalar { code: d, .. }),
                    src,
                    ..
                } = inst.fields(wave64)
                    && reg_to_slot.get(usize::from(d)).copied().flatten().is_some()
                        && let Some(Operand::Scalar { code: s, .. }) = src.first() {
                            extra_regs.push(*s);
                        }
        }
    }
    for code in extra_regs {
        if usize::from(code) + lanes <= 106
            && reg_to_slot[usize::from(code)].is_none()
            && exec_regs.len() < MAX_SAVED
        {
            let idx = exec_regs.len();
            exec_regs.push(code);
            reg_to_slot[usize::from(code)] = Some(idx);
        }
    }
    let saved_registers = exec_regs.iter().fold(0u128, |mask, &reg| mask | 1u128 << reg);
    let k_saved = exec_regs.len();

    let stays_in_live = !pixel
        && cfg.modifies_exec
        && exec_in.first().is_some_and(|e| e.exec == LIVE)
        && exec_stays_within_live(cfg, wave64, rq);

    // Per-instruction kill flags: `(kill_widen, kill_cross)`.
    let mut inst_kills: Vec<Vec<(bool, bool)>> = Vec::with_capacity(n);
    for (bi, blk) in cfg.blocks.iter().enumerate() {
        let mut st = if !cfg.modifies_exec {
            None
        } else {
            exec_in.get(bi).cloned()
        };
        let mut flags = Vec::with_capacity(blk.insts.len());
        for inst in &blk.insts {
            let (kw, kc) = match &st {
                None => (!pixel, !pixel),
                Some(s) => (s.exec == ALL || (stays_in_live && s.exec == LIVE), s.exec == ALL),
            };
            flags.push((kw, kc));
            if let Some(s) = st.as_mut() {
                s.step(inst, wave64, pixel);
            }
        }
        inst_kills.push(flags);
    }

    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for bi in 0..n {
        for s in cfg.successors(bi) {
            preds[s].push(bi);
        }
    }

    let mut in_curr = vec![Vgprs::default(); n];
    let mut in_widen = vec![Vgprs::default(); n];
    let mut in_cross = vec![Vgprs::default(); n];
    let mut in_saved: Vec<Vec<Vgprs>> = vec![vec![Vgprs::default(); k_saved]; n];
    let mut work: Vec<usize> = (0..n).collect();
    let mut in_work = vec![true; n];
    let mut cur_saved = vec![Vgprs::default(); k_saved];

    let steps: Vec<Vec<LiveStep>> = cfg
        .blocks
        .iter()
        .map(|blk| {
            blk.insts
                .iter()
                .enumerate()
                .map(|(ii, inst)| {
                    let name = inst.name().unwrap_or("");
                    let fields = inst.fields(wave64);
                    LiveStep {
                        written: effects::sgprs(&fields, name, wave64).write.0,
                        narrow: is_saveexec_andn2_narrow(&blk.insts, ii, wave64),
                        widens: effects::exec(inst, &fields, name, wave64).widens(),
                        effect: vgpr_effect(&fields, name, quads),
                        fields,
                    }
                })
                .collect()
        })
        .collect();

    let rq_blocks: Vec<(Vgprs, u128)> = if rq.is_active() {
        (0..n)
            .map(|bi| {
                (rq.vector_inputs(bi, wave64), rq.scalar_writes(bi, wave64))
            })
            .collect()
    } else {
        Vec::new()
    };

    while let Some(bi) = work.pop() {
        in_work[bi] = false;
        let mut cur = Vgprs::default();
        let mut wid = Vgprs::default();
        let mut crs = Vgprs::default();
        for s in &mut cur_saved {
            *s = Vgprs::default();
        }
        for s in cfg.successors(bi) {
            cur.union_with(in_curr[s]);
            wid.union_with(in_widen[s]);
            crs.union_with(in_cross[s]);
            for slot in 0..k_saved {
                cur_saved[slot].union_with(in_saved[s][slot]);
            }
        }
        let blk = &cfg.blocks[bi];
        for (ii, inst) in blk.insts.iter().enumerate().rev() {
            let step = &steps[bi][ii];
            let fields = &step.fields;
            let base = inst.name().and_then(|nm| nm.strip_suffix(suffix));

            let mut handled_exec = false;
            let mut handled_slot: Option<usize> = None;

            if step.narrow {
                if let Fields::Sop { dst: Some(Operand::Scalar { code, .. }), .. } = fields
                    && let Some(slot) = reg_to_slot.get(usize::from(*code)).copied().flatten() {
                        cur.union_with(cur_saved[slot]);
                        cur_saved[slot] = Vgprs::default();
                        handled_slot = Some(slot);
                    }
                handled_exec = true;
            } else if let Fields::Sop { dst, src, .. } = fields {
                match base {
                    Some("s_mov") => {
                        if matches!(dst, Some(Operand::Scalar { code: 126, .. })) {
                            if let Some(Operand::Scalar { code, .. }) = src.first()
                                && let Some(slot) = reg_to_slot.get(usize::from(*code)).copied().flatten() {
                                    cur_saved[slot].union_with(cur);
                                    cur = Vgprs::default();
                                    handled_exec = true;
                                }
                        } else if let (
                            Some(Operand::Scalar { code: d, .. }),
                            Some(Operand::Scalar { code: s, .. }),
                        ) = (dst, src.first())
                            && let Some(d_slot) = reg_to_slot.get(usize::from(*d)).copied().flatten() {
                                if *s == 126 {
                                    cur.union_with(cur_saved[d_slot]);
                                    cur_saved[d_slot] = Vgprs::default();
                                    handled_slot = Some(d_slot);
                                } else if let Some(s_slot) =
                                    reg_to_slot.get(usize::from(*s)).copied().flatten()
                                {
                                    if d_slot != s_slot {
                                        let moved = cur_saved[d_slot];
                                        cur_saved[d_slot] = Vgprs::default();
                                        cur_saved[s_slot].union_with(moved);
                                    }
                                    handled_slot = Some(d_slot);
                                }
                            }
                    }
                    Some("s_and_saveexec" | "s_andn1_saveexec") => {
                        if let Some(Operand::Scalar { code: d, .. }) = dst
                            && let Some(slot) = reg_to_slot.get(usize::from(*d)).copied().flatten() {
                                cur.union_with(cur_saved[slot]);
                                cur_saved[slot] = Vgprs::default();
                                handled_slot = Some(slot);
                            }
                        handled_exec = true;
                    }
                    Some("s_or_saveexec") => {
                        let live_after = cur;
                        if let Some(Operand::Scalar { code: d, .. }) = dst
                            && let Some(slot) = reg_to_slot.get(usize::from(*d)).copied().flatten() {
                                cur.union_with(cur_saved[slot]);
                                cur_saved[slot] = Vgprs::default();
                                handled_slot = Some(slot);
                            }
                        if let Some(Operand::Scalar { code: s, .. }) = src.first()
                            && let Some(s_slot) = reg_to_slot.get(usize::from(*s)).copied().flatten()
                        {
                            cur_saved[s_slot].union_with(live_after);
                            handled_exec = true;
                        } else {
                            wid.union_with(live_after);
                            handled_exec = true;
                        }
                    }
                    Some("s_andn2") => {
                        if matches!(dst, Some(Operand::Scalar { code: 126, .. }))
                            && let Some(Operand::Scalar { code, .. }) = src.first()
                            && *code != 126
                            && let Some(slot) = reg_to_slot.get(usize::from(*code)).copied().flatten()
                        {
                            cur_saved[slot].union_with(cur);
                            cur = Vgprs::default();
                            handled_exec = true;
                        } else if let Some(Operand::Scalar { code: d, .. }) = dst
                            && let Some(slot) = reg_to_slot.get(usize::from(*d)).copied().flatten()
                                && matches!(src.first(), Some(Operand::Scalar { code, .. }) if code == d) {
                                    handled_slot = Some(slot);
                                }
                    }
                    Some("s_and") => {
                        if matches!(dst, Some(Operand::Scalar { code: 126, .. }))
                            && src.len() >= 2
                            && !matches!(src[0], Operand::Scalar { code: 126, .. })
                            && !matches!(src[1], Operand::Scalar { code: 126, .. })
                        {
                            let s0 = match src[0] {
                                Operand::Scalar { code, .. } => reg_to_slot.get(usize::from(code)).copied().flatten(),
                                _ => None,
                            };
                            let s1 = match src[1] {
                                Operand::Scalar { code, .. } => reg_to_slot.get(usize::from(code)).copied().flatten(),
                                _ => None,
                            };
                            if let Some(slot) = s0.or(s1) {
                                cur_saved[slot].union_with(cur);
                                cur = Vgprs::default();
                                handled_exec = true;
                            }
                        } else if let Some(Operand::Scalar { code: d, .. }) = dst
                            && let Some(slot) = reg_to_slot.get(usize::from(*d)).copied().flatten()
                                && src.len() >= 2
                                    && (matches!(src[0], Operand::Scalar { code, .. } if code == *d)
                                        || matches!(src[1], Operand::Scalar { code, .. } if code == *d))
                                {
                                    handled_slot = Some(slot);
                                }
                    }
                    Some("s_andn2_wrexec") => {
                        if let Some(Operand::Scalar { code: d, .. }) = dst
                            && matches!(src.first(), Some(Operand::Scalar { code, .. }) if code == d)
                                && let Some(slot) = reg_to_slot.get(usize::from(*d)).copied().flatten() {
                                    cur_saved[slot].union_with(cur);
                                    cur = Vgprs::default();
                                    handled_exec = true;
                                    handled_slot = Some(slot);
                                }
                    }
                    _ => {}
                }
            }

            if !handled_exec && step.widens {
                wid.union_with(cur);
            }
            let mut overwritten = step.written;
            if wave64 {
                overwritten |= overwritten >> 1;
            }
            overwritten &= saved_registers;
            while overwritten != 0 {
                let reg = overwritten.trailing_zeros() as usize;
                overwritten &= overwritten - 1;
                let slot = reg_to_slot[reg].unwrap();
                if Some(slot) != handled_slot {
                    wid.union_with(cur_saved[slot]);
                    cur_saved[slot] = Vgprs::default();
                }
            }

            let (kill_widen, kill_cross) = inst_kills[bi][ii];
            let kills = apply_vgpr_effect(&step.effect, &mut cur, &mut wid, &mut crs, kill_widen, kill_cross);
            if kill_widen && kills != Vgprs::default() {
                for saved in &mut cur_saved {
                    for i in 0..4 {
                        saved.0[i] &= !kills.0[i];
                    }
                }
            }
        }
        // Lifted ray queries replace `blk.insts` at `by_header`, and merge snapshots run at
        // block entry before `blk.insts` (`lower_block_body`), reading inputs unconditionally.
        if let Some(&(rq_reads, rq_sgpr_written)) = rq_blocks.get(bi) {
            if rq_sgpr_written != 0 {
                for slot in 0..k_saved {
                    let r = usize::from(exec_regs[slot]);
                    if (0..lanes).any(|k| rq_sgpr_written >> (r + k) & 1 != 0) {
                        wid.union_with(cur_saved[slot]);
                        cur_saved[slot] = Vgprs::default();
                    }
                }
            }
            cur.union_with(rq_reads);
            wid.union_with(rq_reads);
        }
        let mut changed = in_curr[bi].union_with(cur)
            | in_widen[bi].union_with(wid)
            | in_cross[bi].union_with(crs);
        for slot in 0..k_saved {
            if in_saved[bi][slot].union_with(cur_saved[slot]) {
                changed = true;
            }
        }
        if changed {
            for &p in &preds[bi] {
                if !in_work[p] {
                    in_work[p] = true;
                    work.push(p);
                }
            }
        }
    }

    (0..n)
        .map(|bi| {
            let mut total = in_curr[bi].or(in_widen[bi]).or(in_cross[bi]);
            for &saved in &in_saved[bi][..k_saved] {
                total.union_with(saved);
            }
            total
        })
        .collect()
}

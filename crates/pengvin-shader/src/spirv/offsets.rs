use std::collections::HashMap;

use crate::gfx10::effects::Effects;
use crate::gfx10::{Fields, Instruction, NULL, Operand, Valu};

use super::cfg::{Cfg, Terminator};
use super::lower::inline_const;

const EXEC: u8 = 126;
const SCC: u8 = 253;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Offset {
    pub step: u32,
    pub rem: u32,
    pub max: u32,
    record: u32,
    at: u32,
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn widened(max: u32) -> u32 {
    [0xff, 0xffff, 0x00ff_ffff, 0x7fff_ffff].into_iter().find(|&m| max <= m).unwrap_or(u32::MAX)
}

fn low_bit(value: u32) -> u32 {
    if value == 0 { 1 << 31 } else { 1 << value.trailing_zeros() }
}

impl Offset {
    pub(super) const ANY: Self = Self::new(1, 0, u32::MAX);

    const fn new(step: u32, rem: u32, max: u32) -> Self {
        Self { step, rem, max, record: step, at: rem }
    }

    pub(super) fn exact(value: u32) -> Self {
        Self::new(0, value, value)
    }

    fn below(max: u32) -> Self {
        Self { max, ..Self::ANY }
    }

    fn wrapping(step: u64, rem: u64, max: u64) -> Self {
        let low = 1 << step.trailing_zeros().min(31);
        let whole = u32::try_from(step).unwrap_or(low);
        let (step, max) = match u32::try_from(max) {
            Ok(max) => (whole, max),
            Err(_) => (low, u32::MAX),
        };
        Self::new(step, (rem % u64::from(step)) as u32, max).in_steps(whole, rem)
    }

    fn in_steps(self, record: u32, at: u64) -> Self {
        if record == 0 { self } else { Self { record, at: (at % u64::from(record)) as u32, ..self } }
    }

    pub(super) fn in_record(self, size: u32) -> Option<u32> {
        self.record.is_multiple_of(size).then_some(self.at % size)
    }

    pub(super) fn residue(self, modulus: u32) -> Option<u32> {
        self.step.is_multiple_of(modulus).then_some(self.rem % modulus)
    }

    pub(super) fn constant(self) -> Option<u32> {
        (self.step == 0).then_some(self.rem)
    }

    pub(super) fn align(self) -> u32 {
        low_bit(self.step).min(low_bit(self.rem))
    }

    pub(super) fn scaled(self, by: u32) -> Self {
        self.mul(Self::exact(by))
    }

    pub(super) fn dwords(self) -> Self {
        if self.align() >= 4 { self } else { self.and(Self::exact(!3)) }
    }

    fn meet(self, other: Self) -> Self {
        if self == other {
            return self;
        }
        let step = gcd(gcd(self.step, other.step), self.rem.abs_diff(other.rem));
        let max = if other.max > self.max { widened(other.max) } else { self.max };
        let record = gcd(gcd(self.record, other.record), self.at.abs_diff(other.at));
        Self::new(step, if step == 0 { self.rem } else { self.rem % step }, max).in_steps(record, u64::from(self.at))
    }

    pub(super) fn add(self, other: Self) -> Self {
        if let (Some(a), Some(b)) = (self.constant(), other.constant()) {
            return Self::exact(a.wrapping_add(b));
        }
        Self::wrapping(
            u64::from(gcd(self.step, other.step)),
            u64::from(self.rem) + u64::from(other.rem),
            u64::from(self.max) + u64::from(other.max),
        )
        .in_steps(gcd(self.record, other.record), u64::from(self.at) + u64::from(other.at))
    }

    fn sub(self, other: Self) -> Self {
        if let (Some(a), Some(b)) = (self.constant(), other.constant()) {
            return Self::exact(a.wrapping_sub(b));
        }
        let step = low_bit(gcd(self.step, other.step));
        Self::new(step, self.rem.wrapping_sub(other.rem) % step, u32::MAX)
    }

    pub(super) fn mul(self, other: Self) -> Self {
        let (value, by) = match (self.constant(), other.constant()) {
            (Some(a), Some(b)) => return Self::exact(a.wrapping_mul(b)),
            (_, Some(k)) => (self, k),
            (Some(k), _) => (other, k),
            _ => {
                let step = u64::from(self.align()) * u64::from(other.align());
                return Self::wrapping(step, 0, u64::from(self.max) * u64::from(other.max));
            }
        };
        if by == 0 {
            return Self::exact(0);
        }
        let by = u64::from(by);
        let scaled = Self::wrapping(u64::from(value.step) * by, u64::from(value.rem) * by, u64::from(value.max) * by);
        match u32::try_from(u64::from(value.record) * by) {
            Ok(record) => scaled.in_steps(record, u64::from(value.at) * by),
            Err(_) => scaled,
        }
    }

    fn shl(self, by: Self) -> Self {
        match by.constant() {
            Some(k) => self.mul(Self::exact(1 << (k & 31))),
            None => Self::new(self.align(), 0, u32::MAX),
        }
    }

    fn shr(self, by: Self) -> Self {
        let Some(k) = by.constant().map(|k| k & 31) else {
            return Self::below(self.max);
        };
        if let Some(value) = self.constant() {
            return Self::exact(value >> k);
        }
        let unit = 1u32 << k;
        if self.step.is_multiple_of(unit) && self.rem.is_multiple_of(unit) {
            return Self::new(self.step / unit, self.rem / unit, self.max / unit);
        }
        Self::below(self.max >> k)
    }

    fn and(self, other: Self) -> Self {
        let (value, mask) = match (self.constant(), other.constant()) {
            (Some(a), Some(b)) => return Self::exact(a & b),
            (_, Some(k)) => (self, k),
            (Some(k), _) => (other, k),
            _ => {
                let step = self.align().max(other.align());
                return Self::new(step, 0, self.max.min(other.max));
            }
        };
        if mask == 0 {
            return Self::exact(0);
        }
        if mask & mask.wrapping_add(1) == 0 && value.max <= mask {
            return value;
        }
        let low = low_bit(mask);
        if mask == low.wrapping_neg() && value.step.is_multiple_of(low) {
            return Self::new(value.step, value.rem - value.rem % low, value.max);
        }
        Self::new(value.align().max(low), 0, value.max.min(mask))
    }

    fn or(self, other: Self) -> Self {
        if let (Some(a), Some(b)) = (self.constant(), other.constant()) {
            return Self::exact(a | b);
        }
        if other.max < self.align() || self.max < other.align() {
            return self.add(other);
        }
        let both = self.max | other.max;
        let max = u32::MAX.checked_shr(both.leading_zeros()).unwrap_or(0);
        Self::new(self.align().min(other.align()), 0, max)
    }

    fn min(self, other: Self) -> Self {
        Self { max: self.max.min(other.max), ..self.meet(other) }
    }

    fn low_bits(self, bits: u32) -> Self {
        self.and(Self::exact(((1u64 << bits) - 1) as u32))
    }
}

const WITHIN: u8 = 1;
const WHOLE: u8 = 2;

#[derive(Clone)]
struct State {
    scalar: [Offset; 106],
    held: [Offset; 256],
    lanes: [Offset; 256],
    masks: [u8; 128],
    whole: bool,
}

impl State {
    const UNKNOWN: Self = Self {
        scalar: [Offset::ANY; 106],
        held: [Offset::ANY; 256],
        lanes: [Offset::ANY; 256],
        masks: [0; 128],
        whole: true,
    };

    fn read(&self, op: &Operand) -> Offset {
        match *op {
            Operand::Scalar { code: NULL, .. } => Offset::exact(0),
            Operand::Scalar { code: SCC, .. } => Offset::below(1),
            Operand::Scalar { code, dwords: 1 } => {
                self.scalar.get(usize::from(code)).copied().unwrap_or(Offset::ANY)
            }
            Operand::Vector { reg, dwords: 1 } => self.lanes[usize::from(reg)],
            Operand::Const(c) => inline_const(c).map_or(Offset::ANY, Offset::exact),
            Operand::Literal(v) => Offset::exact(v),
            _ => Offset::ANY,
        }
    }

    fn write(&mut self, reg: usize, value: Offset) {
        self.lanes[reg] = value;
        self.held[reg] = if self.whole { value } else { self.held[reg].meet(value) };
    }

    fn mask(&self, op: &Operand) -> u8 {
        match *op {
            Operand::Scalar { code: EXEC, .. } => WITHIN | if self.whole { WHOLE } else { 0 },
            Operand::Scalar { code, .. } => self.masks.get(usize::from(code)).copied().unwrap_or(0),
            Operand::Const(128) => WITHIN,
            _ => 0,
        }
    }

    fn combined(&self, base: &str, src: &[Operand]) -> u8 {
        let of = |i: usize| src.get(i).map_or(0, |op| self.mask(op));
        let (a, b) = (of(0), of(1));
        match base {
            "s_mov" => a,
            "s_and" => (a | b) & WITHIN | a & b & WHOLE,
            "s_andn2" => a & WITHIN,
            "s_or" => a & b & WITHIN | if a & b & WITHIN != 0 { (a | b) & WHOLE } else { 0 },
            "s_xor" => a & b & WITHIN,
            "s_cselect" => a & b,
            _ => 0,
        }
    }

    fn step(&mut self, inst: &Instruction, wave64: bool) {
        let fields = inst.fields(wave64);
        let name = inst.name().unwrap_or("");
        let effects = Effects::of(inst, &fields, wave64);
        if name.is_empty() || effects.vgpr.relative || name.starts_with("s_movreld_") {
            *self = Self::UNKNOWN;
            return;
        }
        let value = match &fields {
            Fields::Sop { dst: Some(Operand::Scalar { dwords: 1, .. }), src, imm } => {
                let args: Vec<_> = src.iter().map(|op| self.read(op)).collect();
                scalar(name, &args, *imm)
            }
            Fields::Valu(v) if v.dpp.is_none() && !v.clamp && v.neg == 0 && v.abs == 0 && v.omod == 0 => {
                self.vector(name, v)
            }
            Fields::Buffer { .. } | Fields::Ds { .. } => narrow(name),
            _ => None,
        };
        let pair = match &fields {
            Fields::Sop { src, .. } if name == "s_mov_b64" => match src.first() {
                Some(&Operand::Scalar { code, dwords: 2 }) if usize::from(code) + 1 < 106 => {
                    Some([self.scalar[usize::from(code)], self.scalar[usize::from(code) + 1]])
                }
                Some(&Operand::Const(128)) => Some([Offset::exact(0); 2]),
                _ => None,
            },
            _ => None,
        };
        let suffix = if wave64 { "_b64" } else { "_b32" };
        let mask = match &fields {
            Fields::Sop { dst: Some(Operand::Scalar { code, .. }), src, .. } => name.strip_suffix(suffix).map(|base| {
                if base.ends_with("_saveexec") {
                    (*code, self.mask(&Operand::Scalar { code: EXEC, dwords: 1 }))
                } else {
                    (*code, self.combined(base, src))
                }
            }),
            Fields::Valu(Valu { dst: Some(Operand::Scalar { code, .. }), .. }) if name.starts_with("v_cmp_") => {
                Some((*code, WITHIN))
            }
            _ => None,
        };
        let widened = effects.exec.write && !effects.exec.narrows;
        let restored = match (&fields, mask) {
            (Fields::Sop { src, .. }, _) if name.starts_with("s_or_saveexec_") => {
                let exec = Operand::Scalar { code: EXEC, dwords: 1 };
                src.first().map_or(0, |&saved| self.combined("s_or", &[saved, exec]))
            }
            (_, Some((EXEC, bits))) => bits,
            _ => 0,
        };
        let quads = name.starts_with("s_wqm_") && matches!(&fields,
            Fields::Sop { dst: Some(Operand::Scalar { code: EXEC, .. }), src, .. }
                if matches!(src.first(), Some(Operand::Scalar { code: EXEC, .. })));
        for reg in effects.sgpr.write.regs() {
            if reg < 106 {
                self.scalar[reg] = Offset::ANY;
            }
            self.masks[reg] = 0;
            if wave64 {
                self.masks[reg.saturating_sub(1)] = 0;
            }
        }
        for reg in (0..256).filter(|&r| effects.vgpr.write.has(r)) {
            self.write(reg, Offset::ANY);
        }
        let dst = match &fields {
            Fields::Sop { dst, .. } => *dst,
            Fields::Valu(v) => v.dst,
            Fields::Buffer { data, .. } => *data,
            Fields::Ds { dst, .. } => *dst,
            _ => None,
        };
        match (dst, value, pair) {
            (Some(Operand::Scalar { code, dwords: 1 }), Some(value), _) if usize::from(code) < 106 => {
                self.scalar[usize::from(code)] = value;
            }
            (Some(Operand::Vector { reg, dwords: 1 }), Some(value), _) => self.write(usize::from(reg), value),
            (Some(Operand::Scalar { code, .. }), _, Some(values)) if usize::from(code) + 1 < 106 => {
                self.scalar[usize::from(code)..usize::from(code) + 2].copy_from_slice(&values);
            }
            _ => {}
        }
        if let Some((code, bits)) = mask
            && code < EXEC
        {
            self.masks[usize::from(code)] = bits;
        }
        if widened && restored & WITHIN != 0 {
            self.lanes = self.held;
            self.whole = restored & WHOLE != 0;
        } else if widened {
            self.lanes = [Offset::ANY; 256];
            self.held = [Offset::ANY; 256];
            self.masks = if quads && self.whole { self.masks.map(|bits| bits & WITHIN) } else { [0; 128] };
            self.whole = true;
        } else if effects.exec.write {
            self.whole = false;
        }
    }

    fn vector(&self, name: &str, v: &Valu) -> Option<Offset> {
        if v.sdwa.is_some_and(|s| s.dst_sel != 6) {
            return None;
        }
        if name == "v_mad_u32_u16" {
            let half = |i: usize| {
                let Some(op) = v.src.get(i) else { return Offset::ANY };
                let value = self.read(op);
                if v.opsel >> i & 1 != 0 { value.shr(Offset::exact(16)) } else { value.low_bits(16) }
            };
            return Some(half(0).mul(half(1)).add(v.src.get(2).map_or(Offset::ANY, |op| self.read(op))));
        }
        if v.opsel != 0 {
            return None;
        }
        let args: Vec<_> = v.src.iter().enumerate().map(|(i, op)| {
            let value = self.read(op);
            let Some(sdwa) = v.sdwa.filter(|_| i < 2) else { return value };
            if sdwa.sext >> i & 1 != 0 {
                return Offset::ANY;
            }
            match sdwa.src_sel[i] {
                0 => value.low_bits(8),
                1..=3 => Offset::below(0xff),
                4 => value.low_bits(16),
                5 => Offset::below(0xffff),
                6 => value,
                _ => Offset::ANY,
            }
        }).collect();
        let a = |i: usize| args.get(i).copied().unwrap_or(Offset::ANY);
        Some(match name {
            "v_mov_b32" | "v_readfirstlane_b32" => a(0),
            "v_add_nc_u32" | "v_add_nc_i32" | "v_add_co_u32" => a(0).add(a(1)),
            "v_sub_nc_u32" | "v_sub_nc_i32" | "v_sub_co_u32" => a(0).sub(a(1)),
            "v_subrev_nc_u32" | "v_subrev_co_u32" => a(1).sub(a(0)),
            "v_add3_u32" => a(0).add(a(1)).add(a(2)),
            "v_lshl_add_u32" => a(0).shl(a(1)).add(a(2)),
            "v_add_lshl_u32" => a(0).add(a(1)).shl(a(2)),
            "v_lshl_or_b32" => a(0).shl(a(1)).or(a(2)),
            "v_lshlrev_b32" => a(1).shl(a(0)),
            "v_lshrrev_b32" => a(1).shr(a(0)),
            "v_and_b32" => a(0).and(a(1)),
            "v_or_b32" => a(0).or(a(1)),
            "v_or3_b32" => a(0).or(a(1)).or(a(2)),
            "v_and_or_b32" => a(0).and(a(1)).or(a(2)),
            "v_mul_lo_u32" | "v_mul_lo_i32" => a(0).mul(a(1)),
            "v_mul_u32_u24" => a(0).low_bits(24).mul(a(1).low_bits(24)),
            "v_mad_u32_u24" => a(0).low_bits(24).mul(a(1).low_bits(24)).add(a(2)),
            "v_bfe_u32" => match (a(1).constant(), a(2).constant()) {
                (Some(at), Some(width)) => a(0).shr(Offset::exact(at & 31)).low_bits(width & 31),
                (None, Some(width)) => Offset::below(((1u64 << (width & 31)) - 1) as u32),
                _ => Offset::ANY,
            },
            "v_cndmask_b32" => a(0).meet(a(1)),
            "v_min_u32" => a(0).min(a(1)),
            "v_max_u32" => a(0).meet(a(1)),
            "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => Offset::below(32).add(a(1)),
            _ => return None,
        })
    }

    fn join(&mut self, other: &Self) -> bool {
        let mut changed = false;
        let pairs = self.scalar.iter_mut().zip(&other.scalar)
            .chain(self.held.iter_mut().zip(&other.held))
            .chain(self.lanes.iter_mut().zip(&other.lanes));
        for (a, &b) in pairs {
            let value = a.meet(b);
            changed |= *a != value;
            *a = value;
        }
        for (a, &b) in self.masks.iter_mut().zip(&other.masks) {
            changed |= *a & !b != 0;
            *a &= b;
        }
        changed |= self.whole && !other.whole;
        self.whole &= other.whole;
        changed
    }
}

fn narrow(name: &str) -> Option<Offset> {
    match name {
        "buffer_load_ubyte" | "ds_read_u8" => Some(Offset::below(0xff)),
        "buffer_load_ushort" | "ds_read_u16" => Some(Offset::below(0xffff)),
        _ => None,
    }
}

fn scalar(name: &str, args: &[Offset], imm: Option<u16>) -> Option<Offset> {
    let a = |i: usize| args.get(i).copied().unwrap_or(Offset::ANY);
    let wide = Offset::exact(i32::from(imm.unwrap_or(0) as i16) as u32);
    Some(match name {
        "s_mov_b32" => a(0),
        "s_movk_i32" => wide,
        "s_add_u32" | "s_add_i32" => a(0).add(a(1)),
        "s_sub_u32" | "s_sub_i32" => a(0).sub(a(1)),
        "s_mul_i32" => a(0).mul(a(1)),
        "s_lshl_b32" => a(0).shl(a(1)),
        "s_lshr_b32" => a(0).shr(a(1)),
        "s_and_b32" => a(0).and(a(1)),
        "s_or_b32" => a(0).or(a(1)),
        "s_min_u32" => a(0).min(a(1)),
        "s_pack_ll_b32_b16" => a(0).low_bits(16).or(a(1).low_bits(16).shl(Offset::exact(16))),
        "s_pack_lh_b32_b16" => a(0).low_bits(16).or(a(1).shr(Offset::exact(16)).shl(Offset::exact(16))),
        "s_pack_hh_b32_b16" => a(0).shr(Offset::exact(16)).or(a(1).shr(Offset::exact(16)).shl(Offset::exact(16))),
        "s_max_u32" | "s_cselect_b32" => a(0).meet(a(1)),
        "s_lshl1_add_u32" => a(0).shl(Offset::exact(1)).add(a(1)),
        "s_lshl2_add_u32" => a(0).shl(Offset::exact(2)).add(a(1)),
        "s_lshl3_add_u32" => a(0).shl(Offset::exact(3)).add(a(1)),
        "s_lshl4_add_u32" => a(0).shl(Offset::exact(4)).add(a(1)),
        "s_bfe_u32" => {
            let field = a(1).constant()?;
            a(0).shr(Offset::exact(field & 31)).low_bits((field >> 16 & 0x7f).min(32))
        }
        _ => return None,
    })
}

#[derive(Clone, Copy)]
pub(super) struct Address {
    pub offset: Offset,
    pub index: Offset,
    pub scalar: Offset,
}

impl Address {
    pub(super) const ANY: Self = Self { offset: Offset::ANY, index: Offset::ANY, scalar: Offset::ANY };
}

fn wanted(inst: &Instruction) -> bool {
    inst.name().is_some_and(|n| {
        n.starts_with("buffer_") || n.starts_with("tbuffer_") || n.starts_with("ds_") || n.starts_with("s_buffer_")
            || n.starts_with("s_load_")
    })
}

pub(super) fn analyze(cfg: &Cfg, wave64: bool) -> HashMap<usize, Address> {
    let mut out = HashMap::new();
    if !cfg.blocks.iter().any(|b| b.insts.iter().any(wanted)) {
        return out;
    }
    let ins = cfg.propagate(Box::new(State::UNKNOWN), |state, block| {
        for inst in &block.insts {
            state.step(inst, wave64);
        }
        if matches!(block.term, Terminator::Call { .. } | Terminator::IndirectJump { .. }) {
            **state = State::UNKNOWN;
        }
    }, |old, new| old.join(new));
    for (block, state) in cfg.blocks.iter().zip(ins) {
        let Some(mut state) = state else { continue };
        for inst in &block.insts {
            if wanted(inst) {
                let lane = |k: u8, reg: u8| state.lanes[usize::from(reg.saturating_add(k))];
                let found = match inst.fields(wave64) {
                    Fields::Buffer { addr: Operand::Vector { reg, .. }, soffset, offen, idxen, .. } => Address {
                        offset: if offen { lane(u8::from(idxen), reg) } else { Offset::exact(0) },
                        index: if idxen { lane(0, reg) } else { Offset::exact(0) },
                        scalar: state.read(&soffset),
                    },
                    Fields::Smem { soffset, .. } => Address { scalar: state.read(&soffset), ..Address::ANY },
                    Fields::Ds { addr: Some(Operand::Vector { reg, .. }), .. } => {
                        Address { offset: lane(0, reg), ..Address::ANY }
                    }
                    _ => Address::ANY,
                };
                out.insert(inst.offset, found);
            }
            state.step(inst, wave64);
        }
    }
    out
}

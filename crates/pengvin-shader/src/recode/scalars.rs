use super::images::{restore_scc, save_scc};
use super::live::Free;
use super::*;

pub(crate) const BFE: u16 = 39;
pub(crate) const AND: u16 = 14;
pub(crate) const AND64: u16 = 15;
pub(crate) const OR: u16 = 16;
pub(crate) const XOR: u16 = 18;
pub(crate) const XOR64: u16 = 19;
pub(crate) const ANDN: u16 = 20;
pub(crate) const LSHL: u16 = 30;
pub(crate) const LSHR: u16 = 32;
pub(crate) const BFM: u16 = 36;
pub(crate) const BFM64: u16 = 37;
pub(crate) const MUL: u16 = 38;
pub(crate) const SELECT: u16 = 10;
pub(crate) const SELECT64: u16 = 11;
pub(crate) const ADD: u16 = 0;
pub(crate) const SUB: u16 = 1;
pub(crate) const ADDI: u16 = 2;
pub(crate) const SUBI: u16 = 3;
pub(crate) const NOT: u16 = 7;
pub(crate) const REVERSE: u16 = 11;
pub(crate) const PACK_LL: u16 = 50;

pub(crate) fn is_move(x: &Inst) -> bool {
    x.format == Format::Sop1 && (x.named("s_mov_b32") || x.named("s_mov_b64"))
}

pub(crate) fn is_select(x: &Inst) -> bool {
    x.is(Format::Sop2, SELECT) || x.is(Format::Sop2, SELECT64)
}

pub(crate) fn lane_masks(x: &Inst) -> bool {
    let named = match x.code {
        Code::Console(c) => match x.format {
            Format::Sop2 => matches!(c, 15 | 17 | 19 | 21 | 23 | 25 | 27 | 29),
            Format::Sop1 => matches!(c, 8 | 10),
            _ => false,
        },
        Code::Card(_) => false,
    };
    let exec = |a: &Arg| a.sgpr() == Some(EXEC);
    named || x.format == Format::Sop2 && x.args.iter().any(exec) || x.format == Format::Sop1 && x.defs.iter().any(exec)
}

pub(crate) fn code_addresses(program: &mut Program<'_>) -> Result<(), Refused> {
    if !program.code_data {
        return Ok(());
    }
    let lives = live::entries(&program.blocks, live::back);
    for b in 0..program.blocks.len() {
        let insts = std::mem::take(&mut program.blocks[b].insts);
        let after = live::after(&insts, live::exits(&program.blocks, &lives, b), live::back);
        let mut out = Vec::with_capacity(insts.len());
        for (i, mut x) in insts.into_iter().enumerate() {
            if x.format != Format::CodeAddress {
                out.push(x);
                continue;
            }
            let at = x.at;
            let mut busy = after[i + 1];
            x.defs[0].sgprs().for_each(|r| busy.put(r));
            let kept = if busy.has(SCC) {
                let none = || Refused::At { at, what: "no scalar register is free".into() };
                Some(Free::new(&busy, &live::Set::default(), SGPRS).one().ok_or_else(none)?)
            } else {
                None
            };
            x.defs.push(s(SCC, 1));
            out.extend(kept.map(|r| save_scc(r).at(at)));
            out.push(x);
            out.extend(kept.map(|r| restore_scc(r).at(at)));
        }
        program.blocks[b].insts = out;
    }
    program.mark_taken();
    Ok(())
}

pub(crate) fn unswap(program: &mut Program<'_>) {
    let taken = program.taken;
    let one = (0..SGPRS).rev().find(|&r| !taken.has(r));
    let two = (0..SGPRS - 1).rev().find(|&r| r % 2 == 0 && !taken.has(r) && !taken.has(r + 1));
    let overlap = |a: &Arg, b: &Arg| a.sgprs().any(|r| b.sgprs().contains(&r));
    let xor = |x: &Inst| x.is(Format::Sop2, XOR) || x.is(Format::Sop2, XOR64);
    let mut swapped = 0;
    let mut used = live::Set::default();
    for block in &mut program.blocks {
        let mut i = 0;
        while i < block.insts.len() {
            let x = &block.insts[i];
            i += 1;
            if !xor(x) {
                continue;
            }
            let a = x.defs[0];
            let b = if x.args[0] == a {
                x.args[1]
            } else if x.args[1] == a {
                x.args[0]
            } else {
                continue;
            };
            if b.sgpr().is_none() || overlap(&a, &b) {
                continue;
            }
            let wide = x.is(Format::Sop2, XOR64);
            let pair = |z: &Inst, d: &Arg| xor(z) && z.defs[0] == *d && (z.args[..2] == [a, b] || z.args[..2] == [b, a]);
            let touches = |z: &Inst| z.defs.iter().chain(&z.args).any(|o| overlap(o, &a) || overlap(o, &b));
            let find = |from: usize, d: &Arg| {
                let (at, z) = block.insts.iter().enumerate().skip(from).find(|(_, z)| touches(z))?;
                pair(z, d).then_some(at)
            };
            let Some(second) = find(i, &b) else { continue };
            let Some(third) = find(second + 1, &a) else { continue };
            let Some(t) = (if wide { two } else { one }) else { continue };
            let scc = s(SCC, 1);
            if block.insts[i..third].iter().any(|z| z.args.contains(&scc)) {
                continue;
            }
            let after = block.insts[third + 1..].iter().find(|z| z.args.contains(&scc) || z.defs.contains(&scc));
            if after.is_none_or(|z| z.args.contains(&scc)) && (after.is_some() || block.next.len() > 1) {
                continue;
            }
            let t = s(t, a.dwords());
            t.sgprs().for_each(|r| used.put(r));
            let at = block.insts[third].at;
            let new = [mov(t, a).at(at), mov(a, b).at(at), mov(b, t).at(at)];
            block.insts.splice(third..=third, new);
            block.insts.remove(second);
            block.insts.remove(i - 1);
            swapped += 1;
        }
    }
    program.taken.join(&used);
    if swapped > 0 {
        *program.notes.entry("registers swapped through exclusive or").or_default() += swapped;
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) struct Bits {
    pub zero: u32,
    pub one: u32,
}

impl Bits {
    pub(crate) const UNKNOWN: Self = Self { zero: 0, one: 0 };

    pub(crate) fn exact(x: u32) -> Self {
        Self { zero: !x, one: x }
    }

    pub(crate) fn value(self) -> Option<u32> {
        (self.zero | self.one == u32::MAX).then_some(self.one)
    }

    pub(crate) fn meet(self, other: Self) -> Self {
        Self { zero: self.zero & other.zero, one: self.one & other.one }
    }

    pub(crate) fn clear(self, mask: u32) -> bool {
        self.zero & mask == mask
    }

    fn low(self) -> u32 {
        self.zero.trailing_ones()
    }

    fn multiple(low: u32) -> Self {
        Self { zero: if low >= 32 { u32::MAX } else { (1 << low) - 1 }, one: 0 }
    }
}

pub(crate) fn evaluate(x: &Inst, get: impl Fn(&Arg, u16) -> Bits, word: u16) -> Bits {
    let arg = |i: usize| x.args.get(i).map_or(Bits::UNKNOWN, |a| get(a, word));
    let first = |i: usize| x.args.get(i).map_or(Bits::UNKNOWN, |a| get(a, 0));
    if is_move(x) {
        return arg(0);
    }
    let Code::Console(code) = x.code else { return Bits::UNKNOWN };
    match (x.format, code) {
        (Format::Sop2, SELECT | SELECT64) => arg(0).meet(arg(1)),
        (Format::Sop2, AND | AND64) => {
            let (a, b) = (arg(0), arg(1));
            Bits { zero: a.zero | b.zero, one: a.one & b.one }
        }
        (Format::Sop2, OR | 17) => {
            let (a, b) = (arg(0), arg(1));
            Bits { zero: a.zero & b.zero, one: a.one | b.one }
        }
        (Format::Sop2, XOR) => {
            let (a, b) = (arg(0), arg(1));
            Bits { zero: a.zero & b.zero | a.one & b.one, one: a.one & b.zero | a.zero & b.one }
        }
        (Format::Sop2, 20) => {
            let (a, b) = (arg(0), arg(1));
            Bits { zero: a.zero | b.one, one: a.one & b.zero }
        }
        (Format::Sop2, LSHL) => match arg(1).value() {
            Some(n) => {
                let (a, n) = (arg(0), n & 31);
                Bits { zero: a.zero << n | ((1u64 << n) - 1) as u32, one: a.one << n }
            }
            None => Bits::multiple(arg(0).low()),
        },
        (Format::Sop2, LSHR) => match arg(1).value() {
            Some(n) => {
                let (a, n) = (arg(0), n & 31);
                Bits { zero: a.zero >> n | !(u32::MAX >> n), one: a.one >> n }
            }
            None => Bits::UNKNOWN,
        },
        (Format::Sop2, BFM) => match (first(0).value(), first(1).value()) {
            (Some(n), Some(o)) => Bits::exact(((1u32 << (n & 31)) - 1) << (o & 31)),
            _ => Bits::UNKNOWN,
        },
        (Format::Sop2, BFM64) => match (first(0).value(), first(1).value()) {
            (Some(n), Some(o)) => Bits::exact(((((1u64 << (n & 63)) - 1) << (o & 63)) >> (32 * word)) as u32),
            _ => Bits::UNKNOWN,
        },
        (Format::Sop2, BFE) => match first(1).value() {
            Some(f) => {
                let (at, n) = (f & 31, f >> 16 & 127);
                let mask = if n >= 32 { u32::MAX } else { (1 << n) - 1 };
                let a = first(0);
                Bits { zero: a.zero >> at & mask | !mask, one: a.one >> at & mask }
            }
            None => Bits::UNKNOWN,
        },
        (Format::Sop2, MUL) => match (first(0).value(), first(1).value()) {
            (Some(a), Some(b)) => Bits::exact(a.wrapping_mul(b)),
            _ => Bits::multiple(first(0).low() + first(1).low()),
        },
        (Format::Sop2, ADD | SUB | ADDI | SUBI) => match (first(0).value(), first(1).value(), code) {
            (Some(a), Some(b), ADD | ADDI) => Bits::exact(a.wrapping_add(b)),
            (Some(a), Some(b), _) => Bits::exact(a.wrapping_sub(b)),
            _ => Bits::multiple(first(0).low().min(first(1).low())),
        },
        (Format::Sop1, NOT) => {
            let a = first(0);
            Bits { zero: a.one, one: a.zero }
        }
        (Format::Sop1, REVERSE) => {
            let a = first(0);
            Bits { zero: a.zero.reverse_bits(), one: a.one.reverse_bits() }
        }
        _ => Bits::UNKNOWN,
    }
}

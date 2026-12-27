use super::graph::Graph;
use super::ir::*;
use super::pass::needed;

const NOTHING: V = V(u32::MAX);
const WHOLE_MOST: i64 = 1 << 24;
const DEEP: u32 = 8;
pub(super) const SIGN: u32 = 0x8000_0000;

#[derive(Clone, Copy)]
struct Whole {
    v: V,
    part: u32,
    lo: i64,
    hi: i64,
}

impl Whole {
    fn fits(self) -> Option<Self> {
        (self.lo >= -WHOLE_MOST && self.hi <= WHOLE_MOST && self.part <= 20).then_some(self)
    }
}

impl Func {
    fn signed_reach(&self, v: V, depth: u32) -> Option<(i64, i64)> {
        if let Some(bits) = self.constant(v) {
            let x = i64::from(bits as i32);
            return Some((x, x));
        }
        let most = self.most(v, DEEP);
        if most <= i32::MAX as u32 {
            return Some((0, i64::from(most)));
        }
        if depth == 0 {
            return None;
        }
        let of = self.args(v);
        let at = |k: usize| self.signed_reach(of[k], depth - 1);
        let (lo, hi) = match self.op(v) {
            Op::IAdd => {
                let (a, b) = (at(0)?, at(1)?);
                (a.0 + b.0, a.1 + b.1)
            }
            Op::ISub => {
                let (a, b) = (at(0)?, at(1)?);
                (a.0 - b.1, a.1 - b.0)
            }
            Op::IMul => {
                let (a, b) = (at(0)?, at(1)?);
                let all = [a.0 * b.0, a.0 * b.1, a.1 * b.0, a.1 * b.1];
                (*all.iter().min()?, *all.iter().max()?)
            }
            Op::Shl => {
                let (a, n) = (at(0)?, self.constant(of[1]).filter(|&n| n < 32)?);
                (a.0 << n, a.1 << n)
            }
            Op::SMin => match (at(0), at(1)) {
                (Some(a), Some(b)) => (a.0.min(b.0), a.1.min(b.1)),
                (Some(a), None) | (None, Some(a)) => (i64::from(i32::MIN), a.1),
                _ => return None,
            },
            Op::SMax => match (at(0), at(1)) {
                (Some(a), Some(b)) => (a.0.max(b.0), a.1.max(b.1)),
                (Some(a), None) | (None, Some(a)) => (a.0, i64::from(i32::MAX)),
                _ => return None,
            },
            Op::SBits => {
                let n = self.constant(of[2]).filter(|n| (1..32).contains(n))?;
                (-(1 << (n - 1)), (1 << (n - 1)) - 1)
            }
            Op::Select => {
                let (a, b) = (at(1)?, at(2)?);
                (a.0.min(b.0), a.1.max(b.1))
            }
            _ => return None,
        };
        (lo >= i64::from(i32::MIN) && hi <= i64::from(i32::MAX)).then_some((lo, hi))
    }

    fn whole(&mut self, v: V, depth: u32) -> Option<Whole> {
        if let Some(bits) = self.constant(v) {
            let x = f32::from_bits(bits);
            if !x.is_finite() || x.abs() > WHOLE_MOST as f32 {
                return None;
            }
            let part = (0..=20).find(|&n| (f64::from(x) * f64::from(1u32 << n)).fract() == 0.0)?;
            let n = (f64::from(x) * f64::from(1u32 << part)) as i64;
            return Whole { v: self.word(n as i32 as u32), part, lo: n, hi: n }.fits();
        }
        if depth == 0 || self.ty(v) != Ty::F32 {
            return None;
        }
        let of = Args::from_slice(self.args(v));
        match self.op(v) {
            Op::UToF => {
                let most = i64::from(self.most(of[0], DEEP));
                Whole { v: of[0], part: 0, lo: 0, hi: most }.fits()
            }
            Op::SToF => {
                let (lo, hi) = self.signed_reach(of[0], DEEP)?;
                Whole { v: of[0], part: 0, lo, hi }.fits()
            }
            Op::FNeg => {
                let a = self.whole(of[0], depth - 1)?;
                let zero = self.word(0);
                Whole { v: self.u(Op::ISub, &[zero, a.v]), part: a.part, lo: -a.hi, hi: -a.lo }.fits()
            }
            Op::FAdd => {
                let (a, b) = (self.whole(of[0], depth - 1)?, self.whole(of[1], depth - 1)?);
                self.whole_sum(a, b)
            }
            Op::FMul => {
                let (a, b) = (self.whole(of[0], depth - 1)?, self.whole(of[1], depth - 1)?);
                self.whole_product(a, b)
            }
            Op::Fma => {
                let (a, b) = (self.whole(of[0], depth - 1)?, self.whole(of[1], depth - 1)?);
                let c = self.whole(of[2], depth - 1)?;
                let ab = self.whole_product(a, b)?;
                self.whole_sum(ab, c)
            }
            Op::Floor | Op::Trunc => {
                let a = self.whole(of[0], depth - 1)?;
                if a.part != 0 && self.op(v) == Op::Trunc && a.lo < 0 {
                    return None;
                }
                Some(self.whole_floor(a))
            }
            Op::Ceil | Op::Round => self.whole(of[0], depth - 1).filter(|a| a.part == 0),
            _ => None,
        }
    }

    fn whole_floor(&mut self, a: Whole) -> Whole {
        if a.part == 0 {
            return a;
        }
        let n = self.word(a.part);
        let v = self.u(if a.lo >= 0 { Op::Shr } else { Op::Sar }, &[a.v, n]);
        Whole { v, part: 0, lo: a.lo >> a.part, hi: a.hi >> a.part }
    }

    fn whole_scaled(&mut self, a: Whole, part: u32) -> V {
        let n = self.word(part - a.part);
        self.u(Op::Shl, &[a.v, n])
    }

    fn whole_sum(&mut self, a: Whole, b: Whole) -> Option<Whole> {
        let part = a.part.max(b.part);
        let (up, down) = (part - a.part, part - b.part);
        let sum = Whole { v: a.v, part, lo: (a.lo << up) + (b.lo << down), hi: (a.hi << up) + (b.hi << down) }.fits()?;
        let (x, y) = (self.whole_scaled(a, part), self.whole_scaled(b, part));
        Some(Whole { v: self.u(Op::IAdd, &[x, y]), ..sum })
    }

    fn whole_product(&mut self, a: Whole, b: Whole) -> Option<Whole> {
        let (k, a) = match (self.constant(a.v), self.constant(b.v)) {
            (Some(k), _) => (i64::from(k as i32), Whole { part: a.part + b.part, ..b }),
            (_, Some(k)) => (i64::from(k as i32), Whole { part: a.part + b.part, ..a }),
            _ => return None,
        };
        if k <= 0 {
            return None;
        }
        if !k.unsigned_abs().is_power_of_two() {
            let scaled = Whole { lo: a.lo * k, hi: a.hi * k, ..a }.fits()?;
            let n = self.word(k as u32);
            return Some(Whole { v: self.u(Op::IMul, &[a.v, n]), ..scaled });
        }
        let twos = k.trailing_zeros().min(a.part);
        let (part, up) = (a.part - twos, k.trailing_zeros() - twos);
        let scaled = Whole { v: a.v, part, lo: a.lo << up, hi: a.hi << up }.fits()?;
        let n = self.word(up);
        Some(Whole { v: self.u(Op::Shl, &[a.v, n]), ..scaled })
    }

    pub(super) fn whole_word(&mut self, x: V, signed: bool) -> Option<V> {
        if self.constant(x).is_some() {
            return None;
        }
        let was = std::mem::replace(&mut self.exact, false);
        let whole = self.whole(x, DEEP);
        let made = whole.and_then(|a| {
            if a.part != 0 && a.lo < 0 {
                return None;
            }
            let a = self.whole_floor(a);
            if signed || a.lo >= 0 {
                return Some(a.v);
            }
            let zero = self.word(0);
            Some(self.u(Op::SMax, &[a.v, zero]))
        });
        self.exact = was;
        made
    }

    fn never_minus_zero(&self, v: V, depth: u32) -> bool {
        if let Some(bits) = self.constant(v) {
            return bits != SIGN;
        }
        let of = self.args(v);
        let at = |k: usize| depth != 0 && self.never_minus_zero(of[k], depth - 1);
        match self.op(v) {
            Op::UToF | Op::SToF | Op::FAbs => true,
            Op::FAdd => at(0) || at(1),
            Op::Fma => at(2),
            Op::Select => at(1) && at(2),
            _ => false,
        }
    }

    fn beside_zero(&self, c: V) -> Option<(V, bool)> {
        let Op::FCmp(cmp, _) = self.op(c) else { return None };
        let of = self.args(c);
        let (y, cmp) = if self.is(of[1], 0) || self.is(of[1], SIGN) {
            (of[0], cmp)
        } else if self.is(of[0], 0) || self.is(of[0], SIGN) {
            (of[1], cmp.swapped())
        } else {
            return None;
        };
        let up = match cmp {
            Cmp::Ge => true,
            Cmp::Lt => false,
            _ => return None,
        };
        (self.ty(y) == Ty::F32 && self.never_minus_zero(y, 3)).then_some((y, up))
    }

    pub(super) fn turned_by_sign(&mut self, c: V, a: V, b: V) -> Option<V> {
        let opposite = match (self.constant(a), self.constant(b)) {
            (Some(x), Some(y)) => x ^ y == SIGN,
            _ => self.op(a) == Op::FNeg && self.args(a)[0] == b || self.op(b) == Op::FNeg && self.args(b)[0] == a,
        };
        if !opposite {
            return None;
        }
        let (y, up) = self.beside_zero(c)?;
        let when_up = if up { a } else { b };
        let turned = self.constant(a).is_none() && self.op(when_up) == Op::FNeg;
        let plain = if turned { self.args(when_up)[0] } else { when_up };
        let (word, y) = (self.cast(plain, Ty::U32), self.cast(y, Ty::U32));
        let sign = self.word(SIGN);
        let y = if turned { self.u(Op::Not, &[y]) } else { y };
        let flip = self.u(Op::And, &[y, sign]);
        let word = self.u(Op::Xor, &[word, flip]);
        Some(self.cast(word, Ty::F32))
    }

    pub(super) fn masked_product(&mut self, a: V, b: V) -> Option<V> {
        if self.exact {
            return None;
        }
        for (x, by) in [(a, b), (b, a)] {
            if self.op(by) != Op::Select || self.constant(x).is_some() {
                continue;
            }
            let of = Args::from_slice(self.args(by));
            let (one, zero) = (1.0f32.to_bits(), 0);
            if self.is(of[1], one) && self.is(of[2], zero) {
                return Some(self.select(of[0], x, of[2]));
            }
            if self.is(of[1], zero) && self.is(of[2], one) {
                return Some(self.select(of[0], of[1], x));
            }
        }
        None
    }

    pub(super) fn field_product(&mut self, a: V, b: V) -> Option<[V; 2]> {
        let (field, k) = if self.op(a) == Op::UToF { (a, b) } else { (b, a) };
        if self.op(field) != Op::UToF {
            return None;
        }
        let scale = f32::from_bits(self.constant(k)?);
        let bits = self.args(field)[0];
        let of = Args::from_slice(self.args(bits));
        let (at, n) = match self.op(bits) {
            Op::UBits => (self.constant(of[1])?, self.constant(of[2])?),
            Op::Shr => {
                let at = self.constant(of[1])?;
                (at, 32u32.checked_sub(at)?)
            }
            _ => return None,
        };
        if at == 0 || n == 0 || at + n > 32 || n > 24 || n == 8 && at % 8 == 0 || n == 16 && at == 16 {
            return None;
        }
        let less = scale / (1u64 << at) as f32;
        if !less.is_normal() || less.abs() < 1e-30 {
            return None;
        }
        let mask = self.word((u32::MAX >> (32 - n)) << at);
        let kept = self.u(Op::And, &[of[0], mask]);
        Some([self.f(Op::UToF, &[kept]), self.float(less)])
    }
}

fn uses(f: &Func) -> Vec<u32> {
    let g = Graph::of(f);
    let live = needed(f, &g.order);
    let mut count = vec![0; f.insts.len()];
    for (inst, _) in f.insts.iter().zip(&live).filter(|(_, live)| **live) {
        for a in inst.args.iter().chain(&inst.guard) {
            count[a.0 as usize] += 1;
        }
    }
    for &b in &g.order {
        if let End::If(c, ..) = f.blocks[b as usize].end {
            count[c.0 as usize] += 1;
        }
    }
    count
}

pub(super) fn fuse_sums(f: &mut Func) -> usize {
    let uses = uses(f);
    let mut made = 0;
    for k in 0..f.insts.len() {
        let inst = &f.insts[k];
        if uses[k] == 0 || inst.op != Op::FAdd || inst.ty != Ty::F32 || inst.exact {
            continue;
        }
        let of = inst.args.clone();
        let fused = [(of[0], of[1]), (of[1], of[0])].into_iter().find_map(|(x, rest)| {
            let turned = f.op(x) == Op::FNeg && uses[x.0 as usize] == 1;
            let product = if turned { f.args(x)[0] } else { x };
            let inst = &f.insts[product.0 as usize];
            if inst.op != Op::FMul || inst.exact || inst.home != NOWHERE || uses[product.0 as usize] != 1 {
                return None;
            }
            let (a, b) = (inst.args[0], inst.args[1]);
            let fixed = [a, b, rest].iter().filter(|&&v| f.constant(v).is_some_and(|bits| bits != 0)).count();
            (fixed < 2).then_some((a, b, rest, turned))
        });
        let Some((a, b, rest, turned)) = fused else { continue };
        let a = if turned { f.f(Op::FNeg, &[a]) } else { a };
        f.insts[k].op = Op::Fma;
        f.insts[k].args = Args::from_slice(&[a, b, rest]);
        made += 1;
    }
    made
}

fn up_to_top(bits: u32) -> u32 {
    if bits == 0 { 0 } else { u32::MAX >> bits.leading_zeros() }
}

fn read_through(f: &Func, inst: &Inst, k: usize, read: u32) -> u32 {
    let fixed = |k: usize| inst.args.get(k).and_then(|&a| f.constant(a));
    match inst.op {
        Op::Phi | Op::Not => read,
        Op::Select if k != 0 => read,
        Op::Xor => read,
        Op::And => fixed(1 - k).map_or(read, |mask| read & mask),
        Op::Or => fixed(1 - k).map_or(read, |mask| read & !mask),
        Op::IAdd | Op::ISub | Op::IMul => up_to_top(read),
        Op::Shl if k == 0 => fixed(1).filter(|&n| n < 32).map_or(u32::MAX, |n| read >> n),
        Op::Shr if k == 0 => fixed(1).filter(|&n| n < 32).map_or(u32::MAX, |n| read << n),
        Op::UBits if k == 0 => match (fixed(1), fixed(2)) {
            (Some(at), Some(n)) if n < 32 && at + n <= 32 => (read & ((1 << n) - 1)) << at,
            _ => u32::MAX,
        },
        Op::Insert(at, n) if n < 32 => {
            let field = (1u32 << n) - 1;
            if k == 0 { read & !(field << at) } else { read >> at & field }
        }
        _ => u32::MAX,
    }
}

fn bits_read(f: &Func) -> Vec<u32> {
    let g = Graph::of(f);
    let live = needed(f, &g.order);
    let mut read = vec![0u32; f.insts.len()];
    let mut work: Vec<V> = Vec::new();
    let mut whole = |v: V, read: &mut Vec<u32>, work: &mut Vec<V>| {
        if std::mem::replace(&mut read[v.0 as usize], u32::MAX) != u32::MAX {
            work.push(v);
        }
    };
    for (k, inst) in f.insts.iter().enumerate().filter(|&(k, _)| live[k]) {
        if inst.ty != Ty::U32 || inst.home != NOWHERE && inst.op != Op::Phi || inst.op.writes() {
            whole(V(k as u32), &mut read, &mut work);
        }
        if let Some(guard) = inst.guard {
            whole(guard, &mut read, &mut work);
        }
    }
    for &b in &g.order {
        if let End::If(c, ..) = f.blocks[b as usize].end {
            whole(c, &mut read, &mut work);
        }
    }
    while let Some(v) = work.pop() {
        let inst = &f.insts[v.0 as usize];
        let own = read[v.0 as usize];
        for (k, &a) in inst.args.iter().enumerate().filter(|(_, a)| **a != NOTHING) {
            let more = if inst.ty == Ty::U32 && f.ty(a) == Ty::U32 { read_through(f, inst, k, own) } else { u32::MAX };
            let held = &mut read[a.0 as usize];
            if more & !*held != 0 {
                *held |= more;
                work.push(a);
            }
        }
    }
    read
}

pub(super) fn drop_unread_bits(f: &mut Func) -> usize {
    let read = bits_read(f);
    let mut to: Vec<V> = (0..f.insts.len() as u32).map(V).collect();
    let mut made = 0;
    for k in 0..f.insts.len() {
        let inst = &f.insts[k];
        if read[k] == 0 || inst.ty != Ty::U32 || inst.home != NOWHERE {
            continue;
        }
        let of = inst.args.clone();
        match inst.op {
            Op::And => {
                let Some(mask) = f.constant(of[1]) else { continue };
                if f.constant(of[0]).is_none() && read[k] & !mask & !f.zeros(of[0], DEEP) == 0 {
                    to[k] = to[of[0].0 as usize];
                    made += 1;
                }
            }
            Op::UBits => {
                let (Some(at), Some(n)) = (f.constant(of[1]), f.constant(of[2])) else { continue };
                if at != 0 && at < 32 && n < 32 && read[k] >> n == 0 {
                    f.insts[k].op = Op::Shr;
                    f.insts[k].args = Args::from_slice(&of[..2]);
                    made += 1;
                }
            }
            _ => {}
        }
    }
    if made == 0 {
        return 0;
    }
    for inst in &mut f.insts {
        for a in &mut inst.args {
            if *a != NOTHING {
                *a = to[a.0 as usize];
            }
        }
    }
    made
}

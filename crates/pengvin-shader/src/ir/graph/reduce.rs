use super::num::float;
use super::tidy::Tidy;
use super::*;

fn low_mask(k: u64) -> Option<u8> {
    (k != 0 && k & k.wrapping_add(1) == 0).then(|| k.trailing_ones() as u8)
}

fn opposite(op: Op) -> Option<Op> {
    Some(match op {
        Op::Eq => Op::Ne,
        Op::Ne => Op::Eq,
        Op::LtU => Op::GeU,
        Op::GeU => Op::LtU,
        Op::LtS => Op::GeS,
        Op::GeS => Op::LtS,
        _ => return None,
    })
}

impl Tidy<'_> {
    fn is<const N: usize>(&self, v: Val, op: Op) -> Option<[Val; N]> {
        let i = self.g.def(v);
        if i.op != op {
            return None;
        }
        self.g.operands(v).try_into().ok()
    }

    fn c(&self, v: Val) -> Option<u64> {
        self.g.value(v)
    }

    fn b(&self, v: Val) -> Bits {
        self.facts.bits[v as usize]
    }

    fn n(&self, v: Val) -> Num {
        self.facts.nums[v as usize]
    }

    fn clean(&self, v: Val) -> bool {
        let n = self.n(v);
        let op = self.g.op(v);
        !n.tiny && (!n.nan || op.float_result() && !matches!(op, Op::FNeg | Op::FAbs | Op::F2F))
    }

    fn not(&mut self, v: Val) -> Val {
        self.new(Op::Not, self.g.bits(v), &[v])
    }

    pub(super) fn reduce(&mut self, op: Op, bits: u8, a: &mut [Val], flags: u8, _: u32) -> Option<Val> {
        let from = self.g.bits(a[0]);
        let mut consts = [0; 4];
        if a.iter().enumerate().all(|(k, &v)| self.c(v).map(|c| consts[k] = c).is_some())
            && let Some(v) = fold::of(op, bits, from, &consts[..a.len()])
        {
            return Some(self.k(bits, v));
        }
        if op.commutes() && self.c(a[0]).is_some() {
            a.swap(0, 1);
        }
        let plain = self.simplify(op, bits, from, a, flags);
        if plain.is_none() && matches!(op, Op::Add | Op::And | Op::Or | Op::Xor) {
            return self.regroup(op, bits, a[0], a[1]);
        }
        plain
    }

    fn regroup(&mut self, op: Op, bits: u8, x: Val, y: Val) -> Option<Val> {
        let split = |t: &Self, v: Val| {
            let [p, q] = t.is(v, op)?;
            match (t.even(p), t.even(q)) {
                (true, false) => Some((p, q)),
                (false, true) if t.c(q).is_none() => Some((q, p)),
                _ => None,
            }
        };
        let evens = [self.even(x), self.even(y)];
        if evens[0] && evens[1] || self.c(y).is_some() {
            return None;
        }
        let (one, two) = (split(self, x), split(self, y));
        let (shared, own) = match (one, two, evens) {
            (Some((u, d)), _, [_, true]) => (self.new(op, bits, &[u, y]), d),
            (_, Some((u, d)), [true, _]) => (self.new(op, bits, &[u, x]), d),
            (Some((u, d)), Some((v, e)), _) => (self.new(op, bits, &[u, v]), self.new(op, bits, &[d, e])),
            _ => return None,
        };
        Some(self.new(op, bits, &[shared, own]))
    }

    fn simplify(&mut self, op: Op, bits: u8, from: u8, a: &mut [Val], flags: u8) -> Option<Val> {
        match op {
            Op::Copy => Some(a[0]),
            Op::Add => self.add(bits, a[0], a[1]),
            Op::Sub => self.sub(bits, a[0], a[1]),
            Op::Neg => {
                if let Some([x]) = self.is(a[0], Op::Neg) {
                    return Some(x);
                }
                self.is(a[0], Op::Sub).map(|[x, y]| self.new(Op::Sub, bits, &[y, x]))
            }
            Op::Mul => self.mul(bits, a[0], a[1]),
            Op::MulHiU => (u128::from(self.b(a[0]).hi) * u128::from(self.b(a[1]).hi) >> bits == 0).then(|| self.k(bits, 0)),
            Op::MulHiS => {
                let same = self.b(a[0]).negative(bits) == Some(false) && self.b(a[1]).negative(bits) == Some(false);
                same.then(|| self.new(Op::MulHiU, bits, a))
            }
            Op::DivU | Op::ModU => {
                let k = self.c(a[1]).filter(|k| k.is_power_of_two())?;
                Some(if op == Op::DivU {
                    let n = self.k(32, k.trailing_zeros().into());
                    self.new(Op::Shr, bits, &[a[0], n])
                } else {
                    let m = self.k(bits, k - 1);
                    self.new(Op::And, bits, &[a[0], m])
                })
            }
            Op::Not => self.invert(bits, a[0]),
            Op::And => self.and(bits, a[0], a[1]),
            Op::Or => self.or(bits, a[0], a[1]),
            Op::Xor => self.xor(bits, a[0], a[1]),
            Op::Shl => self.shl(bits, a[0], a[1]),
            Op::Shr => self.shr(bits, a[0], a[1]),
            Op::Sar => {
                if self.c(a[1]).is_some_and(|n| n & u64::from(bits - 1) == 0) {
                    return Some(a[0]);
                }
                (self.b(a[0]).negative(bits) == Some(false)).then(|| self.new(Op::Shr, bits, a))
            }
            Op::MinU | Op::MaxU => {
                if a[0] == a[1] {
                    return Some(a[0]);
                }
                let min = op == Op::MinU;
                if let Some(first) = bits::less(self.b(a[0]), self.b(a[1])) {
                    return Some(a[usize::from(first != min)]);
                }
                if self.b(a[0]).hi <= self.b(a[1]).lo {
                    return Some(a[usize::from(!min)]);
                }
                if let (Some([x, k]), Some(m)) = (self.is(a[0], op), self.c(a[1]))
                    && let Some(k) = self.c(k)
                {
                    let k = self.k(bits, if min { k.min(m) } else { k.max(m) });
                    return Some(self.new(op, bits, &[x, k]));
                }
                self.halve(op, bits, a)
            }
            Op::MinS | Op::MaxS => {
                if a[0] == a[1] {
                    return Some(a[0]);
                }
                let min = op == Op::MinS;
                if let Some(first) = bits::less_signed(self.b(a[0]), self.b(a[1]), bits) {
                    return Some(a[usize::from(first != min)]);
                }
                let sign = [self.b(a[0]).negative(bits), self.b(a[1]).negative(bits)];
                (sign[0].is_some() && sign[0] == sign[1]).then(|| self.new(if min { Op::MinU } else { Op::MaxU }, bits, a))
            }
            Op::AbsS => (self.b(a[0]).negative(bits) == Some(false)).then_some(a[0]),
            Op::BfeU => self.extract(bits, a),
            Op::BfeS => {
                let (at, n) = (self.c(a[1])? as u32 & (u32::from(bits) - 1), self.c(a[2])? as u32);
                if at == 0 && n >= bits.into() {
                    return Some(a[0]);
                }
                if at + n >= bits.into() {
                    return Some(self.new(Op::Sar, bits, &a[..2]));
                }
                let top = 1u64 << (at + n - 1);
                (n > 0 && self.b(a[0]).zero & top != 0).then(|| self.new(Op::BfeU, bits, a))
            }
            Op::Bfi => {
                let (at, n) = (self.c(a[2])? as u32 & (u32::from(bits) - 1), self.c(a[3])? as u32);
                if n == 0 {
                    return Some(a[0]);
                }
                (at == 0 && n >= bits.into()).then_some(a[1])
            }
            Op::Rev => self.is(a[0], Op::Rev).map(|[x]| x),
            Op::Low => self.low(bits, a[0]),
            Op::High => self.high(bits, a[0]),
            Op::Pack => {
                if let (Some([x]), Some([y])) = (self.is(a[0], Op::Low), self.is(a[1], Op::High))
                    && x == y
                    && self.g.bits(x) == bits
                {
                    return Some(x);
                }
                if self.c(a[1]) == Some(0) {
                    return Some(self.new(Op::Zext, bits, &a[..1]));
                }
                None
            }
            Op::Zext | Op::Sext => {
                if let Some([x]) = self.is(a[0], op) {
                    return Some(self.new(op, bits, &[x]));
                }
                if op == Op::Sext {
                    if let Some([x]) = self.is(a[0], Op::Zext) {
                        return Some(self.new(Op::Zext, bits, &[x]));
                    }
                    return (self.b(a[0]).negative(from) == Some(false)).then(|| self.new(Op::Zext, bits, a));
                }
                if let Some([x]) = self.is(a[0], Op::Low)
                    && self.g.bits(x) == bits
                    && bits <= 32
                {
                    let m = self.k(bits, mask(from));
                    return Some(self.new(Op::And, bits, &[x, m]));
                }
                None
            }
            Op::Eq | Op::Ne => self.equal(op, from, a[0], a[1]),
            Op::LtU | Op::GeU | Op::LtS | Op::GeS => self.order(op, from, a[0], a[1]),
            Op::Select => self.select(bits, a[0], a[1], a[2]),
            Op::AlignByte => {
                let n = self.c(a[2])? & 3;
                (n == 0).then_some(a[1])
            }
            _ => self.real(op, bits, from, a, flags),
        }
    }

    fn halve(&mut self, op: Op, bits: u8, a: &[Val]) -> Option<Val> {
        if bits != 64 || a.iter().any(|&v| self.b(v).hi > u64::from(u32::MAX)) {
            return None;
        }
        let low: Vec<Val> = a.iter().map(|&v| self.new(Op::Low, 32, &[v])).collect();
        let v = self.new(op, 32, &low);
        Some(self.new(Op::Zext, 64, &[v]))
    }

    fn add(&mut self, bits: u8, x: Val, y: Val) -> Option<Val> {
        if let Some(k) = self.c(y) {
            if k == 0 {
                return Some(x);
            }
            if let Some([p, q]) = self.is(x, Op::Add)
                && let Some(j) = self.c(q)
            {
                let k = self.k(bits, k.wrapping_add(j));
                return Some(self.new(Op::Add, bits, &[p, k]));
            }
            if let Some([p, q]) = self.is(x, Op::Sub)
                && let Some(j) = self.c(p)
            {
                let k = self.k(bits, k.wrapping_add(j));
                return Some(self.new(Op::Sub, bits, &[k, q]));
            }
            if k == 1
                && let Some([p]) = self.is(x, Op::Not)
            {
                return Some(self.new(Op::Neg, bits, &[p]));
            }
        }
        for (x, y) in [(x, y), (y, x)] {
            if let Some([p]) = self.is(y, Op::Neg) {
                return Some(self.new(Op::Sub, bits, &[x, p]));
            }
            if let Some([p, q]) = self.is(x, Op::Sub) {
                if q == y {
                    return Some(p);
                }
                if self.c(p) == Some(0) {
                    return Some(self.new(Op::Sub, bits, &[y, q]));
                }
            }
            if self.c(y).is_none()
                && let Some([p, q]) = self.is(x, Op::Add)
                && self.c(q).is_some()
            {
                let sum = self.new(Op::Add, bits, &[p, y]);
                return Some(self.new(Op::Add, bits, &[sum, q]));
            }
        }
        if bits == 64 {
            let (a, b) = (self.b(x), self.b(y));
            if a.hi.checked_add(b.hi).is_some_and(|s| s <= u64::from(u32::MAX)) {
                return self.halve(Op::Add, bits, &[x, y]);
            }
            for (x, y) in [(x, y), (y, x)] {
                if let Some([s]) = self.is(y, Op::Zext)
                    && let Some([p, q]) = self.is(s, Op::Add)
                    && self.b(x).hi > u64::from(u32::MAX)
                    && self.b(p).hi + self.b(q).hi <= u64::from(u32::MAX)
                    && (self.c(q).is_some() || self.even(x) && self.even(p) != self.even(q))
                {
                    let (p, q) = if self.c(q).is_none() && self.even(q) { (q, p) } else { (p, q) };
                    let (p, q) = (self.new(Op::Zext, bits, &[p]), self.new(Op::Zext, bits, &[q]));
                    let sum = self.new(Op::Add, bits, &[x, p]);
                    return Some(self.new(Op::Add, bits, &[sum, q]));
                }
            }
        }
        None
    }

    fn sub(&mut self, bits: u8, x: Val, y: Val) -> Option<Val> {
        if x == y {
            return Some(self.k(bits, 0));
        }
        if let Some(k) = self.c(y) {
            let k = self.k(bits, k.wrapping_neg());
            return Some(self.new(Op::Add, bits, &[x, k]));
        }
        if self.c(x) == Some(0) {
            return Some(self.new(Op::Neg, bits, &[y]));
        }
        if self.c(x) == Some(mask(bits)) {
            return Some(self.not(y));
        }
        if let Some([p]) = self.is(y, Op::Neg) {
            return Some(self.new(Op::Add, bits, &[x, p]));
        }
        if let Some([p, q]) = self.is(y, Op::Sub)
            && p == x
        {
            return Some(q);
        }
        if let Some([p, q]) = self.is(x, Op::Add) {
            if p == y {
                return Some(q);
            }
            if q == y {
                return Some(p);
            }
            if self.c(q).is_some() {
                let d = self.new(Op::Sub, bits, &[p, y]);
                return Some(self.new(Op::Add, bits, &[d, q]));
            }
        }
        if let Some([p, q]) = self.is(y, Op::Add) {
            if p == x {
                return Some(self.new(Op::Neg, bits, &[q]));
            }
            if let Some(k) = self.c(q) {
                let k = self.k(bits, k.wrapping_neg());
                let d = self.new(Op::Sub, bits, &[x, p]);
                return Some(self.new(Op::Add, bits, &[d, k]));
            }
        }
        if bits == 64 && self.b(x).lo >= self.b(y).hi {
            return self.halve(Op::Sub, bits, &[x, y]);
        }
        None
    }

    fn mul(&mut self, bits: u8, x: Val, y: Val) -> Option<Val> {
        if let Some(k) = self.c(y) {
            if k == 0 {
                return Some(y);
            }
            if k == 1 {
                return Some(x);
            }
            if k == mask(bits) {
                return Some(self.new(Op::Neg, bits, &[x]));
            }
            if k.is_power_of_two() {
                let n = self.k(32, k.trailing_zeros().into());
                return Some(self.new(Op::Shl, bits, &[x, n]));
            }
            if let Some([p, q]) = self.is(x, Op::Mul)
                && let Some(j) = self.c(q)
            {
                let k = self.k(bits, k.wrapping_mul(j));
                return Some(self.new(Op::Mul, bits, &[p, k]));
            }
            if let Some([p, q]) = self.is(x, Op::Shl)
                && let Some(n) = self.c(q)
            {
                let k = self.k(bits, k << (n & u64::from(bits - 1)));
                return Some(self.new(Op::Mul, bits, &[p, k]));
            }
        }
        if self.b(x).hi <= 1 && bits > 1 {
            let zero = self.k(bits, 0);
            let on = self.new(Op::Ne, 1, &[x, zero]);
            return Some(self.new(Op::Select, bits, &[on, y, zero]));
        }
        if self.b(y).hi <= 1 && bits > 1 {
            return self.mul(bits, y, x);
        }
        if bits == 64 && self.b(x).hi <= u64::from(u32::MAX) && self.b(y).hi <= u64::from(u32::MAX) {
            let (p, q) = (self.new(Op::Low, 32, &[x]), self.new(Op::Low, 32, &[y]));
            let low = self.new(Op::Mul, 32, &[p, q]);
            let high = self.new(Op::MulHiU, 32, &[p, q]);
            return Some(self.new(Op::Pack, 64, &[low, high]));
        }
        None
    }

    fn invert(&mut self, bits: u8, x: Val) -> Option<Val> {
        if let Some([p]) = self.is(x, Op::Not) {
            return Some(p);
        }
        if bits == 1 {
            if let Some(op) = opposite(self.g.op(x)) {
                let a = self.g.operands(x).to_vec();
                return Some(self.new(op, 1, &a));
            }
            for (op, other) in [(Op::And, Op::Or), (Op::Or, Op::And)] {
                if let Some([p, q]) = self.is(x, op)
                    && (self.is::<1>(p, Op::Not).is_some() || self.is::<1>(q, Op::Not).is_some())
                {
                    let (p, q) = (self.not(p), self.not(q));
                    return Some(self.new(other, 1, &[p, q]));
                }
            }
        }
        if bits == 64 {
            return self.halves(Op::Not, &[x]);
        }
        None
    }

    fn halves(&mut self, op: Op, a: &[Val]) -> Option<Val> {
        let low: Vec<Val> = a.iter().map(|&v| self.new(Op::Low, 32, &[v])).collect();
        let high: Vec<Val> = a.iter().map(|&v| self.new(Op::High, 32, &[v])).collect();
        let (l, h) = (self.new(op, 32, &low), self.new(op, 32, &high));
        Some(self.new(Op::Pack, 64, &[l, h]))
    }

    fn contrary(&self, x: Val, y: Val) -> bool {
        if self.is::<1>(x, Op::Not) == Some([y]) || self.is::<1>(y, Op::Not) == Some([x]) {
            return true;
        }
        self.g.bits(x) == 1 && opposite(self.g.op(x)) == Some(self.g.op(y)) && self.g.operands(x) == self.g.operands(y)
    }

    fn and(&mut self, bits: u8, x: Val, y: Val) -> Option<Val> {
        if x == y {
            return Some(x);
        }
        let (a, b) = (self.b(x), self.b(y));
        if !a.zero & !b.one & mask(bits) == 0 {
            return Some(x);
        }
        if !b.zero & !a.one & mask(bits) == 0 {
            return Some(y);
        }
        if self.contrary(x, y) {
            return Some(self.k(bits, 0));
        }
        for (x, y) in [(x, y), (y, x)] {
            if let Some([p, q]) = self.is(x, Op::And) {
                if p == y || q == y {
                    return Some(x);
                }
                if self.contrary(p, y) || self.contrary(q, y) {
                    return Some(self.k(bits, 0));
                }
            }
            if let Some([p, q]) = self.is(x, Op::Or) {
                if p == y || q == y {
                    return Some(y);
                }
                if self.contrary(p, y) {
                    return Some(self.new(Op::And, bits, &[q, y]));
                }
                if self.contrary(q, y) {
                    return Some(self.new(Op::And, bits, &[p, y]));
                }
            }
        }
        if let Some(k) = self.c(y) {
            if let Some([p, q]) = self.is(x, Op::And)
                && let Some(j) = self.c(q)
            {
                let k = self.k(bits, j & k);
                return Some(self.new(Op::And, bits, &[p, k]));
            }
            if let Some([p, q]) = self.is(x, Op::Shr)
                && let (Some(at), Some(n)) = (self.c(q), low_mask(k))
                && bits == 32
            {
                let n = self.k(32, n.into());
                let at = self.k(32, at);
                return Some(self.new(Op::BfeU, bits, &[p, at, n]));
            }
            if let Some([p, q]) = self.is(x, Op::Or)
                && let Some(j) = self.c(q)
                && j & k == 0
            {
                return Some(self.new(Op::And, bits, &[p, y]));
            }
        }
        if bits == 64 {
            return self.halves(Op::And, &[x, y]);
        }
        if bits == 1
            && let Some(v) = self.both(x, y)
        {
            return Some(v);
        }
        None
    }

    fn both(&mut self, x: Val, y: Val) -> Option<Val> {
        for (x, y) in [(x, y), (y, x)] {
            let &[p, q] = self.g.operands(x) else { continue };
            let &[r, s] = self.g.operands(y) else { continue };
            if p != r || self.c(q).is_none() || self.c(s).is_none() {
                continue;
            }
            let (j, k) = (self.c(q).unwrap(), self.c(s).unwrap());
            match (self.g.op(x), self.g.op(y)) {
                (Op::Eq, Op::Eq) if j != k => return Some(self.k(1, 0)),
                (Op::Eq, Op::Ne) => return Some(if j == k { self.k(1, 0) } else { x }),
                (Op::Eq, Op::LtU) => return Some(if j < k { x } else { self.k(1, 0) }),
                (Op::Eq, Op::GeU) => return Some(if j >= k { x } else { self.k(1, 0) }),
                (Op::LtU, Op::LtU) => return Some(if j <= k { x } else { y }),
                (Op::GeU, Op::GeU) => return Some(if j >= k { x } else { y }),
                (Op::LtU, Op::GeU) if j <= k => return Some(self.k(1, 0)),
                (Op::LtU, Op::Ne) if k >= j => return Some(x),
                (Op::GeU, Op::Ne) if k < j => return Some(x),
                _ => {}
            }
        }
        None
    }

    fn or(&mut self, bits: u8, x: Val, y: Val) -> Option<Val> {
        if x == y {
            return Some(x);
        }
        let (a, b) = (self.b(x), self.b(y));
        if !b.zero & !a.one & mask(bits) == 0 {
            return Some(x);
        }
        if !a.zero & !b.one & mask(bits) == 0 {
            return Some(y);
        }
        if self.contrary(x, y) {
            return Some(self.k(bits, mask(bits)));
        }
        for (x, y) in [(x, y), (y, x)] {
            if let Some([p, q]) = self.is(x, Op::Or) {
                if p == y || q == y {
                    return Some(x);
                }
                if self.contrary(p, y) || self.contrary(q, y) {
                    return Some(self.k(bits, mask(bits)));
                }
            }
            if let Some([p, q]) = self.is(x, Op::And) {
                if p == y || q == y {
                    return Some(y);
                }
                if self.contrary(p, y) {
                    return Some(self.new(Op::Or, bits, &[q, y]));
                }
                if self.contrary(q, y) {
                    return Some(self.new(Op::Or, bits, &[p, y]));
                }
            }
        }
        if let (Some([p, q]), Some([r, s])) = (self.is(x, Op::And), self.is(y, Op::And)) {
            for (p, q) in [(p, q), (q, p)] {
                for (r, s) in [(r, s), (s, r)] {
                    if p == r {
                        let either = self.new(Op::Or, bits, &[q, s]);
                        return Some(self.new(Op::And, bits, &[p, either]));
                    }
                }
            }
        }
        if let (Some(k), Some([p, q])) = (self.c(y), self.is(x, Op::Or))
            && let Some(j) = self.c(q)
        {
            let k = self.k(bits, j | k);
            return Some(self.new(Op::Or, bits, &[p, k]));
        }
        if bits == 64 {
            return self.halves(Op::Or, &[x, y]);
        }
        if bits == 1 {
            let (p, q) = (opposite(self.g.op(x)), opposite(self.g.op(y)));
            if let (Some(p), Some(q)) = (p, q)
                && let (&[a, j], &[c, k]) = (self.g.operands(x), self.g.operands(y))
                && a == c
                && self.c(j).is_some()
                && self.c(k).is_some()
            {
                let (p, q) = (self.new(p, 1, &[a, j]), self.new(q, 1, &[c, k]));
                if let Some(v) = self.both(p, q) {
                    return Some(self.not(v));
                }
            }
        }
        None
    }

    fn xor(&mut self, bits: u8, x: Val, y: Val) -> Option<Val> {
        if x == y {
            return Some(self.k(bits, 0));
        }
        if let Some(k) = self.c(y) {
            if k == 0 {
                return Some(x);
            }
            if k == mask(bits) {
                return Some(self.not(x));
            }
            if let Some([p, q]) = self.is(x, Op::Xor)
                && let Some(j) = self.c(q)
            {
                let k = self.k(bits, j ^ k);
                return Some(self.new(Op::Xor, bits, &[p, k]));
            }
        }
        if let (Some([p]), Some([q])) = (self.is(x, Op::Not), self.is(y, Op::Not)) {
            return Some(self.new(Op::Xor, bits, &[p, q]));
        }
        if bits == 64 {
            return self.halves(Op::Xor, &[x, y]);
        }
        None
    }

    fn shl(&mut self, bits: u8, x: Val, y: Val) -> Option<Val> {
        let n = self.c(y)? & u64::from(bits - 1);
        if n == 0 {
            return Some(x);
        }
        if let Some([p, q]) = self.is(x, Op::Shl)
            && let Some(m) = self.c(q)
        {
            let m = m & u64::from(bits - 1);
            if n + m >= bits.into() {
                return Some(self.k(bits, 0));
            }
            let k = self.k(32, n + m);
            return Some(self.new(Op::Shl, bits, &[p, k]));
        }
        if let Some([p, q]) = self.is(x, Op::Shr)
            && self.c(q).is_some_and(|m| m & u64::from(bits - 1) == n)
        {
            let k = self.k(bits, mask(bits) << n);
            return Some(self.new(Op::And, bits, &[p, k]));
        }
        if let Some([p, q]) = self.is(x, Op::Mul)
            && let Some(k) = self.c(q)
        {
            let k = self.k(bits, k << n);
            return Some(self.new(Op::Mul, bits, &[p, k]));
        }
        if bits == 64 {
            if n >= 32 {
                let low = self.new(Op::Low, 32, &[x]);
                let k = self.k(32, n - 32);
                let (zero, high) = (self.k(32, 0), self.new(Op::Shl, 32, &[low, k]));
                return Some(self.new(Op::Pack, 64, &[zero, high]));
            }
            if self.b(x).hi <= u64::from(u32::MAX) >> n {
                let low = self.new(Op::Low, 32, &[x]);
                let low = self.new(Op::Shl, 32, &[low, y]);
                return Some(self.new(Op::Zext, 64, &[low]));
            }
        }
        None
    }

    fn shr(&mut self, bits: u8, x: Val, y: Val) -> Option<Val> {
        let n = self.c(y)? & u64::from(bits - 1);
        if n == 0 {
            return Some(x);
        }
        if let Some([p, q]) = self.is(x, Op::Shr)
            && let Some(m) = self.c(q)
        {
            let m = m & u64::from(bits - 1);
            if n + m >= bits.into() {
                return Some(self.k(bits, 0));
            }
            let k = self.k(32, n + m);
            return Some(self.new(Op::Shr, bits, &[p, k]));
        }
        if let Some([p, q]) = self.is(x, Op::Shl)
            && self.c(q).is_some_and(|m| m & u64::from(bits - 1) == n)
        {
            let k = self.k(bits, mask(bits) >> n);
            return Some(self.new(Op::And, bits, &[p, k]));
        }
        if let Some([p, q]) = self.is(x, Op::And)
            && let Some(k) = self.c(q)
            && bits < 64
        {
            let rest = k >> n;
            if rest == mask(bits) >> n {
                return Some(self.new(Op::Shr, bits, &[p, y]));
            }
            if low_mask(rest).is_some() {
                let m = self.k(32, rest.trailing_ones().into());
                let at = self.k(32, n);
                return Some(self.new(Op::BfeU, bits, &[p, at, m]));
            }
        }
        if let Some([p, o, w]) = self.is(x, Op::BfeU)
            && let (Some(o), Some(w)) = (self.c(o), self.c(w))
            && w > n
            && o + w <= bits.into()
        {
            let (o, w) = (self.k(32, o + n), self.k(32, w - n));
            return Some(self.new(Op::BfeU, bits, &[p, o, w]));
        }
        if bits == 64 {
            let high = self.new(Op::High, 32, &[x]);
            if n >= 32 {
                let k = self.k(32, n - 32);
                let v = self.new(Op::Shr, 32, &[high, k]);
                return Some(self.new(Op::Zext, 64, &[v]));
            }
            if self.c(high) == Some(0) {
                let low = self.new(Op::Low, 32, &[x]);
                let low = self.new(Op::Shr, 32, &[low, y]);
                return Some(self.new(Op::Zext, 64, &[low]));
            }
        }
        None
    }

    fn extract(&mut self, bits: u8, a: &[Val]) -> Option<Val> {
        let wide = u32::from(bits);
        let n = self.c(a[2]).map(|n| n.min(wide.into()) as u32);
        if n == Some(0) {
            return Some(self.k(bits, 0));
        }
        let at = self.c(a[1]).map(|n| n as u32 & (wide - 1))?;
        let n = n?;
        let b = self.b(a[0]);
        if at + n >= wide || b.hi >> at <= mask(n as u8) {
            let k = self.k(32, at.into());
            return Some(self.new(Op::Shr, bits, &[a[0], k]));
        }
        if at == 0 {
            let m = self.k(bits, mask(n as u8));
            return Some(self.new(Op::And, bits, &[a[0], m]));
        }
        if let Some([p, q]) = self.is(a[0], Op::And)
            && let Some(k) = self.c(q)
            && k >> at & mask(n as u8) == mask(n as u8)
        {
            return Some(self.new(Op::BfeU, bits, &[p, a[1], a[2]]));
        }
        if let Some([p, q]) = self.is(a[0], Op::Or)
            && let Some(k) = self.c(q)
            && k >> at & mask(n as u8) == 0
        {
            return Some(self.new(Op::BfeU, bits, &[p, a[1], a[2]]));
        }
        if let Some([p, q]) = self.is(a[0], Op::Shr)
            && let Some(m) = self.c(q)
            && m as u32 + at + n <= wide
        {
            let k = self.k(32, m + u64::from(at));
            return Some(self.new(Op::BfeU, bits, &[p, k, a[2]]));
        }
        if let Some([p, o, w]) = self.is(a[0], Op::BfeU)
            && let (Some(o), Some(w)) = (self.c(o), self.c(w))
            && u64::from(at + n) <= w
        {
            let k = self.k(32, o + u64::from(at));
            return Some(self.new(Op::BfeU, bits, &[p, k, a[2]]));
        }
        None
    }

    fn low(&mut self, bits: u8, x: Val) -> Option<Val> {
        let from = self.g.bits(x);
        if let Some([p, _]) = self.is(x, Op::Pack)
            && from == 2 * bits
        {
            return Some(p);
        }
        for op in [Op::Zext, Op::Sext] {
            if let Some([p]) = self.is(x, op) {
                let width = self.g.bits(p);
                return Some(if width == bits {
                    p
                } else if width < bits {
                    self.new(op, bits, &[p])
                } else {
                    self.new(Op::Low, bits, &[p])
                });
            }
        }
        if let Some([p]) = self.is(x, Op::Low) {
            return Some(self.new(Op::Low, bits, &[p]));
        }
        if from == 64 && bits == 32 {
            let op = self.g.op(x);
            match op {
                Op::Add | Op::Sub | Op::Mul | Op::And | Op::Or | Op::Xor | Op::Not | Op::Neg => {
                    let a = self.g.operands(x).to_vec();
                    let a: Vec<Val> = a.iter().map(|&v| self.new(Op::Low, 32, &[v])).collect();
                    return Some(self.new(op, 32, &a));
                }
                Op::Shl => {
                    let [p, n] = self.is(x, op)?;
                    if self.c(n)? < 32 {
                        let p = self.new(Op::Low, 32, &[p]);
                        return Some(self.new(op, 32, &[p, n]));
                    }
                }
                Op::Select => {
                    let [c, p, q] = self.is(x, op)?;
                    let (p, q) = (self.new(Op::Low, 32, &[p]), self.new(Op::Low, 32, &[q]));
                    return Some(self.new(op, 32, &[c, p, q]));
                }
                _ => {}
            }
        }
        None
    }

    fn high(&mut self, bits: u8, x: Val) -> Option<Val> {
        if let Some([_, q]) = self.is(x, Op::Pack) {
            return Some(q);
        }
        if let Some([p]) = self.is(x, Op::Zext)
            && self.g.bits(p) <= bits
        {
            return Some(self.k(bits, 0));
        }
        if self.g.bits(x) == 64 {
            match self.g.op(x) {
                op @ (Op::And | Op::Or | Op::Xor | Op::Not) => {
                    let a = self.g.operands(x).to_vec();
                    let a: Vec<Val> = a.iter().map(|&v| self.new(Op::High, 32, &[v])).collect();
                    return Some(self.new(op, 32, &a));
                }
                Op::Select => {
                    let [c, p, q] = self.is(x, Op::Select)?;
                    let (p, q) = (self.new(Op::High, 32, &[p]), self.new(Op::High, 32, &[q]));
                    return Some(self.new(Op::Select, 32, &[c, p, q]));
                }
                _ => {}
            }
        }
        None
    }

    fn equal(&mut self, op: Op, from: u8, x: Val, y: Val) -> Option<Val> {
        if x == y {
            return Some(self.k(1, u64::from(op == Op::Eq)));
        }
        if from == 1 {
            let v = self.new(Op::Xor, 1, &[x, y]);
            return Some(if op == Op::Eq { self.not(v) } else { v });
        }
        if let Some(k) = self.c(y) {
            if k == 1 && self.b(x).hi == 1 {
                let zero = self.k(from, 0);
                return Some(self.new(if op == Op::Eq { Op::Ne } else { Op::Eq }, 1, &[x, zero]));
            }
            if let Some([c, p, q]) = self.is(x, Op::Select) {
                let (l, r) = (self.c(p), self.c(q));
                if l.is_some() || r.is_some() {
                    let (p, q) = (self.new(op, 1, &[p, y]), self.new(op, 1, &[q, y]));
                    if self.c(p).is_some() || self.c(q).is_some() {
                        return Some(self.new(Op::Select, 1, &[c, p, q]));
                    }
                }
            }
            if let Some([p, q]) = self.is(x, Op::Add)
                && let Some(j) = self.c(q)
            {
                let k = self.k(from, k.wrapping_sub(j));
                return Some(self.new(op, 1, &[p, k]));
            }
            if let Some([p, q]) = self.is(x, Op::Xor)
                && let Some(j) = self.c(q)
            {
                let k = self.k(from, j ^ k);
                return Some(self.new(op, 1, &[p, k]));
            }
            if k == 0
                && let Some([p, q]) = self.is(x, Op::Sub).or_else(|| self.is(x, Op::Xor))
            {
                return Some(self.new(op, 1, &[p, q]));
            }
            if let Some([p, q]) = self.is(x, Op::And)
                && let Some(j) = self.c(q)
                && j == k
                && k.is_power_of_two()
            {
                let v = self.new(Op::And, from, &[p, q]);
                let zero = self.k(from, 0);
                return Some(self.new(if op == Op::Eq { Op::Ne } else { Op::Eq }, 1, &[v, zero]));
            }
            if let Some([p, o, w]) = self.is(x, Op::BfeU)
                && let (Some(o), Some(w)) = (self.c(o), self.c(w))
                && k <= mask(w as u8)
                && o + w <= from.into()
            {
                let m = self.k(from, mask(w as u8) << o);
                let v = self.new(Op::And, from, &[p, m]);
                let k = self.k(from, k << o);
                return Some(self.new(op, 1, &[v, k]));
            }
            if let Some([p, n]) = self.is(x, Op::Shl)
                && let Some(n) = self.c(n)
                && k & mask(n as u8) == 0
                && self.b(p).hi <= mask(from) >> n
            {
                let k = self.k(from, k >> n);
                return Some(self.new(op, 1, &[p, k]));
            }
        }
        self.half_compare(op, from, x, y)
    }

    fn half_compare(&mut self, op: Op, from: u8, x: Val, y: Val) -> Option<Val> {
        if from == 64 {
            let highs = [x, y].map(|v| self.new(Op::High, 32, &[v]));
            let lows = [x, y].map(|v| self.new(Op::Low, 32, &[v]));
            if highs[0] == highs[1] {
                return Some(self.new(op, 1, &lows));
            }
            if matches!(op, Op::Eq | Op::Ne) {
                let (h, l) = (self.new(op, 1, &highs), self.new(op, 1, &lows));
                return Some(self.new(if op == Op::Eq { Op::And } else { Op::Or }, 1, &[h, l]));
            }
            if matches!(op, Op::LtU | Op::GeU) {
                if self.c(lows[1]) == Some(0) {
                    return Some(self.new(op, 1, &highs));
                }
                if let Some(false) = bits::equal(self.b(highs[0]), self.b(highs[1])) {
                    return Some(self.new(op, 1, &highs));
                }
                if let Some(low) = bits::less(self.b(lows[0]), self.b(lows[1])) {
                    let strict = low == (op == Op::GeU);
                    let _ = strict;
                    let v = match (op, low) {
                        (Op::LtU, false) => self.new(Op::LtU, 1, &highs),
                        (Op::GeU, true) => self.new(Op::LtU, 1, &[highs[1], highs[0]]),
                        (Op::LtU, true) => self.new(Op::GeU, 1, &[highs[1], highs[0]]),
                        _ => self.new(Op::GeU, 1, &highs),
                    };
                    return Some(v);
                }
            }
        }
        if (from == 16 || from == 8)
            && let (Some([p]), true) = (self.is(x, Op::Low), self.c(y).is_some())
            && self.g.bits(p) == 32
            && matches!(op, Op::Eq | Op::Ne)
        {
            let m = self.k(32, mask(from));
            let v = self.new(Op::And, 32, &[p, m]);
            let k = self.c(y).unwrap();
            let k = self.k(32, k);
            return Some(self.new(op, 1, &[v, k]));
        }
        None
    }

    fn order(&mut self, op: Op, from: u8, x: Val, y: Val) -> Option<Val> {
        let less = matches!(op, Op::LtU | Op::LtS);
        if x == y {
            return Some(self.k(1, u64::from(!less)));
        }
        if matches!(op, Op::LtS | Op::GeS) {
            let sign = [self.b(x).negative(from), self.b(y).negative(from)];
            if sign[0].is_some() && sign[0] == sign[1] {
                return Some(self.new(if less { Op::LtU } else { Op::GeU }, 1, &[x, y]));
            }
            return None;
        }
        let zero = self.k(from, 0);
        if self.c(y) == Some(1) {
            return Some(self.new(if less { Op::Eq } else { Op::Ne }, 1, &[x, zero]));
        }
        if x == zero {
            return Some(self.new(if less { Op::Ne } else { Op::Eq }, 1, &[y, zero]));
        }
        if let Some(k) = self.c(y)
            && self.b(x).lo.checked_add(1) == Some(k)
        {
            let edge = self.k(from, k - 1);
            return Some(self.new(if less { Op::Eq } else { Op::Ne }, 1, &[x, edge]));
        }
        if let Some(k) = self.c(y)
            && k == self.b(x).hi
        {
            return Some(self.new(if less { Op::Ne } else { Op::Eq }, 1, &[x, y]));
        }
        if let Some(k) = self.c(x)
            && k < mask(from)
        {
            let next = self.k(from, k + 1);
            return Some(self.new(if less { Op::GeU } else { Op::LtU }, 1, &[y, next]));
        }
        if let (Some([p, q]), Some(k)) = (self.is(x, Op::Add), self.c(y))
            && let Some(j) = self.c(q)
            && k >= j
            && self.b(p).hi <= mask(from) - j
        {
            let k = self.k(from, k - j);
            return Some(self.new(op, 1, &[p, k]));
        }
        if let (Some([p, n]), Some(k)) = (self.is(x, Op::Shl), self.c(y))
            && let Some(n) = self.c(n)
            && self.b(p).hi <= mask(from) >> n
        {
            let up = k.div_ceil(1 << n);
            let k = self.k(from, up);
            return Some(self.new(op, 1, &[p, k]));
        }
        if let (Some([p, n]), Some(k)) = (self.is(x, Op::Shr), self.c(y))
            && let Some(n) = self.c(n)
            && k <= mask(from) >> n
        {
            let k = self.k(from, k << n);
            return Some(self.new(op, 1, &[p, k]));
        }
        self.half_compare(op, from, x, y)
    }

    fn select(&mut self, bits: u8, c: Val, x: Val, y: Val) -> Option<Val> {
        if x == y || self.g.op(y) == Op::Undef {
            return Some(x);
        }
        if self.g.op(x) == Op::Undef {
            return Some(y);
        }
        if let Some([p]) = self.is(c, Op::Not) {
            return Some(self.new(Op::Select, bits, &[p, y, x]));
        }
        if let Some([d, p, _]) = self.is(x, Op::Select)
            && d == c
        {
            return Some(self.new(Op::Select, bits, &[c, p, y]));
        }
        if let Some([d, _, q]) = self.is(y, Op::Select)
            && d == c
        {
            return Some(self.new(Op::Select, bits, &[c, x, q]));
        }
        if let Some([d, p, q]) = self.is(y, Op::Select) {
            if p == x {
                let either = self.new(Op::Or, 1, &[c, d]);
                return Some(self.new(Op::Select, bits, &[either, x, q]));
            }
            if q == x {
                let other = self.not(c);
                let both = self.new(Op::And, 1, &[other, d]);
                return Some(self.new(Op::Select, bits, &[both, p, x]));
            }
        }
        if let Some([d, p, q]) = self.is(x, Op::Select) {
            if q == y {
                let both = self.new(Op::And, 1, &[c, d]);
                return Some(self.new(Op::Select, bits, &[both, p, y]));
            }
            if p == y {
                let other = self.not(d);
                let both = self.new(Op::And, 1, &[c, other]);
                return Some(self.new(Op::Select, bits, &[both, q, y]));
            }
        }
        if bits == 1 {
            let v = match (self.c(x), self.c(y)) {
                (Some(1), _) => self.new(Op::Or, 1, &[c, y]),
                (Some(_), _) => {
                    let other = self.not(c);
                    self.new(Op::And, 1, &[other, y])
                }
                (_, Some(0)) => self.new(Op::And, 1, &[c, x]),
                (_, Some(_)) => {
                    let other = self.not(c);
                    self.new(Op::Or, 1, &[other, x])
                }
                _ if x == c => self.new(Op::Or, 1, &[c, y]),
                _ if y == c => self.new(Op::And, 1, &[c, x]),
                _ => return None,
            };
            return Some(v);
        }
        if let (Op::Eq | Op::Ne, &[p, q]) = (self.g.op(c), self.g.operands(c))
            && let (Some(_), true) = (self.c(q), self.g.bits(p) == bits)
        {
            let (same, other) = if self.g.op(c) == Op::Eq { (x, y) } else { (y, x) };
            if same == q && other == p || same == p && other == q {
                return Some(other);
            }
        }
        if bits == 64 {
            return self.pick_halves(c, x, y);
        }
        None
    }

    fn pick_halves(&mut self, c: Val, x: Val, y: Val) -> Option<Val> {
        let low = [x, y].map(|v| self.new(Op::Low, 32, &[v]));
        let high = [x, y].map(|v| self.new(Op::High, 32, &[v]));
        let l = self.new(Op::Select, 32, &[c, low[0], low[1]]);
        let h = self.new(Op::Select, 32, &[c, high[0], high[1]]);
        Some(self.new(Op::Pack, 64, &[l, h]))
    }

    fn real(&mut self, op: Op, bits: u8, from: u8, a: &[Val], flags: u8) -> Option<Val> {
        let sign = 1u64 << (bits - 1);
        let k = |t: &Self, v: Val| t.c(v).map(|c| float(c, from));
        match op {
            Op::FNeg => {
                if let Some([x]) = self.is(a[0], Op::FNeg) {
                    return Some(x);
                }
                None
            }
            Op::FAbs => {
                if let Some([x]) = self.is(a[0], Op::FNeg) {
                    return Some(self.new(Op::FAbs, bits, &[x]));
                }
                if self.g.op(a[0]) == Op::FAbs {
                    return Some(a[0]);
                }
                (self.b(a[0]).zero & sign != 0).then_some(a[0])
            }
            Op::FAdd | Op::FSub => {
                if let Some([x]) = self.is(a[1], Op::FNeg) {
                    return Some(self.with(if op == Op::FAdd { Op::FSub } else { Op::FAdd }, bits, &[a[0], x], flags, 0));
                }
                if op == Op::FAdd
                    && let Some([x]) = self.is(a[0], Op::FNeg)
                {
                    return Some(self.with(Op::FSub, bits, &[a[1], x], flags, 0));
                }
                let zero = self.c(a[1])?;
                if zero & !sign != 0 || !self.clean(a[0]) || bits != 32 {
                    return None;
                }
                let neutral = (zero == sign) == (op == Op::FAdd);
                (neutral || !self.n(a[0]).minus).then_some(a[0])
            }
            Op::FMul => {
                let v = k(self, a[1])?;
                if v == 1. && self.clean(a[0]) && bits == 32 {
                    return Some(a[0]);
                }
                if v == -1. && self.clean(a[0]) && !self.n(a[0]).nan && bits == 32 {
                    return Some(self.new(Op::FNeg, bits, &a[..1]));
                }
                None
            }
            Op::Fma => {
                for (x, y) in [(a[0], a[1]), (a[1], a[0])] {
                    if k(self, y) == Some(1.) {
                        return Some(self.with(Op::FAdd, bits, &[x, a[2]], flags, 0));
                    }
                    if k(self, y) == Some(-1.) {
                        return Some(self.with(Op::FSub, bits, &[a[2], x], flags, 0));
                    }
                }
                if self.c(a[2]) == Some(sign) {
                    return Some(self.with(Op::FMul, bits, &a[..2], flags, 0));
                }
                if let (Some([x]), Some([y])) = (self.is(a[0], Op::FNeg), self.is(a[1], Op::FNeg)) {
                    return Some(self.with(Op::Fma, bits, &[x, y, a[2]], flags, 0));
                }
                None
            }
            Op::FMin | Op::FMax => self.bound(op, bits, a[0], a[1], flags),
            Op::FEq | Op::FNe | Op::FLt | Op::FGe => self.float_compare(op, from, a[0], a[1]),
            Op::Floor | Op::Ceil | Op::Trunc | Op::Round => (self.n(a[0]).whole && self.clean(a[0]) && bits == 32).then_some(a[0]),
            Op::S2F => (self.b(a[0]).negative(from) == Some(false)).then(|| self.with(Op::U2F, bits, a, flags, 0)),
            Op::F2S => (self.n(a[0]).lo >= 0. && self.n(a[0]).hi < 2f64.powi(i32::from(bits) - 1)).then(|| self.new(Op::F2U, bits, a)),
            _ => None,
        }
    }

    fn bound(&mut self, op: Op, bits: u8, x: Val, y: Val, flags: u8) -> Option<Val> {
        if bits != 32 {
            return None;
        }
        if x == y {
            return self.clean(x).then_some(x);
        }
        let min = op == Op::FMin;
        for (x, y) in [(x, y), (y, x)] {
            let (p, q) = (self.n(x), self.n(y));
            let wins = if min { p.hi <= q.lo } else { p.lo >= q.hi };
            let tie = if min { p.hi == q.lo } else { p.lo == q.hi };
            let signs = tie && p.zero() && (p.minus || q.minus || self.c(y).is_none() && self.c(x).is_none());
            if wins && !p.nan && self.clean(x) && !signs {
                return Some(x);
            }
        }
        if let (Some(k), Some([p, q])) = (self.c(y), self.is(x, op))
            && let Some(j) = self.c(q)
            && let Some(both) = fold::of(op, 32, 32, &[j, k])
        {
            let both = self.k(32, both);
            return Some(self.with(op, bits, &[p, both], flags, 0));
        }
        if self.c(y).is_some()
            && let Some([p, q]) = self.is(x, op)
            && q == y
        {
            return Some(self.with(op, bits, &[p, q], flags, 0));
        }
        None
    }

    fn float_compare(&mut self, op: Op, from: u8, x: Val, y: Val) -> Option<Val> {
        if let Some(v) = know::compare(op, self.n(x), self.n(y), &[x, y]) {
            return Some(self.k(1, v.into()));
        }
        if x == y {
            for inner in [Op::FNeg, Op::FAbs] {
                if let Some([p]) = self.is(x, inner) {
                    return Some(self.new(op, 1, &[p, p]));
                }
            }
            return None;
        }
        if let (Some([p]), Some([q])) = (self.is(x, Op::FNeg), self.is(y, Op::FNeg)) {
            return Some(match op {
                Op::FLt | Op::FGe => self.new(op, 1, &[q, p]),
                _ => self.new(op, 1, &[p, q]),
            });
        }
        let sign = 1u64 << (from - 1);
        for (x, y, first) in [(x, y, true), (y, x, false)] {
            if let (Some([p]), Some(k)) = (self.is(x, Op::FNeg), self.c(y)) {
                let k = self.k(from, k ^ sign);
                return Some(match op {
                    Op::FLt | Op::FGe if first => self.new(op, 1, &[k, p]),
                    Op::FLt | Op::FGe => self.new(op, 1, &[p, k]),
                    _ => self.new(op, 1, &[p, k]),
                });
            }
        }
        None
    }
}

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Bits {
    pub(super) zero: u64,
    pub(super) one: u64,
    pub(super) lo: u64,
    pub(super) hi: u64,
}

fn below(v: u64) -> u64 {
    if v == 0 { 0 } else { u64::MAX >> v.leading_zeros() }
}

impl Bits {
    pub(super) fn any(bits: u8) -> Self {
        Self { zero: !mask(bits), one: 0, lo: 0, hi: mask(bits) }
    }

    pub(super) fn exact(v: u64) -> Self {
        Self { zero: !v, one: v, lo: v, hi: v }
    }

    pub(super) fn between(lo: u64, hi: u64) -> Self {
        Self { zero: 0, one: 0, lo, hi }.settle()
    }

    pub(super) fn known(zero: u64, one: u64) -> Self {
        Self { zero, one, lo: 0, hi: u64::MAX }.settle()
    }

    fn settle(mut self) -> Self {
        for _ in 0..2 {
            self.lo = self.lo.max(self.one);
            self.hi = self.hi.min(!self.zero);
            if self.lo > self.hi {
                self.lo = self.one;
                self.hi = !self.zero;
                return self;
            }
            let same = !below(self.lo ^ self.hi);
            self.one |= self.lo & same;
            self.zero |= !self.lo & same;
        }
        self
    }

    pub(super) fn constant(self) -> Option<u64> {
        (self.lo == self.hi).then_some(self.lo)
    }

    pub(super) fn join(self, o: Self) -> Self {
        Self { zero: self.zero & o.zero, one: self.one & o.one, lo: self.lo.min(o.lo), hi: self.hi.max(o.hi) }
    }

    pub(super) fn meet(self, o: Self) -> Self {
        let both = Self { zero: self.zero | o.zero, one: self.one | o.one, lo: self.lo.max(o.lo), hi: self.hi.min(o.hi) };
        if both.zero & both.one != 0 || both.lo > both.hi { self } else { both.settle() }
    }

    pub(super) fn negative(self, bits: u8) -> Option<bool> {
        let sign = 1 << (bits - 1);
        if self.zero & sign != 0 {
            Some(false)
        } else if self.one & sign != 0 {
            Some(true)
        } else {
            None
        }
    }

    pub(super) fn aligned(self) -> u32 {
        self.zero.trailing_ones()
    }

    fn cut(self, bits: u8) -> Self {
        let m = mask(bits);
        if self.hi <= m { Self { zero: self.zero | !m, ..self }.settle() } else { Self::known(self.zero | !m, self.one & m) }
    }

    fn add(self, o: Self, bits: u8, carry: u64) -> Self {
        let m = mask(bits);
        let most = (!self.zero & m).wrapping_add(!o.zero & m).wrapping_add(carry);
        let least = self.one.wrapping_add(o.one).wrapping_add(carry);
        let sure = !(most ^ self.zero ^ o.zero) | (least ^ self.one ^ o.one);
        let known = (self.zero | self.one) & (o.zero | o.one) & sure & m;
        let mut out = Self::known(known & !least | !m, known & least);
        if let (Some(lo), Some(hi)) = (self.lo.checked_add(o.lo), self.hi.checked_add(o.hi))
            && hi <= m
            && carry == 0
        {
            out = out.meet(Self::between(lo, hi));
        }
        out
    }

    fn shl(self, n: u32, bits: u8) -> Self {
        let m = mask(bits);
        let low = (1u64 << n) - 1;
        let out = Self::known(self.zero << n | low | !m, self.one << n & m);
        if self.hi <= m >> n { out.meet(Self::between(self.lo << n, self.hi << n)) } else { out }
    }

    fn shr(self, n: u32) -> Self {
        Self { zero: self.zero >> n | !(u64::MAX >> n), one: self.one >> n, lo: self.lo >> n, hi: self.hi >> n }.settle()
    }

    fn sext(self, from: u8, to: u8) -> Self {
        let high = mask(to) & !mask(from);
        match self.negative(from) {
            Some(false) => self,
            Some(true) => Self::known(self.zero & !high, self.one | high),
            None => Self::known(self.zero & mask(from - 1) | !mask(to), self.one),
        }
    }

    fn sar(self, n: u32, bits: u8) -> Self {
        match self.negative(bits) {
            Some(false) => self.shr(n),
            Some(true) => {
                let fill = mask(bits) & !(mask(bits) >> n);
                Self::known(self.zero >> n & !fill | !mask(bits), self.one >> n | fill)
            }
            None => {
                let keep = mask(bits) >> n >> 1;
                Self::known(self.zero >> n & keep | !mask(bits), self.one >> n & keep)
            }
        }
    }
}

pub(super) fn less(a: Bits, b: Bits) -> Option<bool> {
    if a.hi < b.lo {
        Some(true)
    } else if a.lo >= b.hi {
        Some(false)
    } else {
        None
    }
}

fn signed(a: Bits, bits: u8) -> (i64, i64) {
    match a.negative(bits) {
        Some(_) => (sext(a.lo, bits), sext(a.hi, bits)),
        None => (sext(1 << (bits - 1), bits), sext(mask(bits - 1), bits)),
    }
}

pub(super) fn less_signed(a: Bits, b: Bits, bits: u8) -> Option<bool> {
    let ((al, ah), (bl, bh)) = (signed(a, bits), signed(b, bits));
    if ah < bl {
        Some(true)
    } else if al >= bh {
        Some(false)
    } else {
        None
    }
}

pub(super) fn equal(a: Bits, b: Bits) -> Option<bool> {
    if a.hi < b.lo || b.hi < a.lo || a.zero & b.one != 0 || a.one & b.zero != 0 {
        Some(false)
    } else if a.lo == a.hi && b.lo == b.hi {
        Some(true)
    } else {
        None
    }
}

fn truth(v: Option<bool>) -> Bits {
    v.map_or(Bits::any(1), |v| Bits::exact(v.into()))
}

pub(super) fn of(op: Op, bits: u8, from: u8, a: &[Bits]) -> Bits {
    let any = Bits::any(bits);
    let fixed = |k: usize, wide: u8| a.get(k).and_then(|b| b.constant()).map(|n| n as u32 & (u32::from(wide) - 1));
    match op {
        Op::Copy => a[0],
        Op::And => Bits { zero: a[0].zero | a[1].zero, one: a[0].one & a[1].one, lo: 0, hi: a[0].hi.min(a[1].hi) }.settle(),
        Op::Or => Bits { zero: a[0].zero & a[1].zero, one: a[0].one | a[1].one, lo: a[0].lo.max(a[1].lo), hi: u64::MAX }.settle(),
        Op::Xor => Bits::known(a[0].zero & a[1].zero | a[0].one & a[1].one, a[0].zero & a[1].one | a[0].one & a[1].zero),
        Op::Not => {
            let m = mask(bits);
            Bits { zero: a[0].one | !m, one: a[0].zero & m, lo: m - a[0].hi.min(m), hi: m - a[0].lo }.settle()
        }
        Op::Add => a[0].add(a[1], bits, 0),
        Op::Sub => {
            let other = of(Op::Not, bits, bits, &a[1..2]);
            let out = a[0].add(other, bits, 1);
            if a[0].lo >= a[1].hi { out.meet(Bits::between(a[0].lo - a[1].hi, a[0].hi - a[1].lo)) } else { out }
        }
        Op::Neg => of(Op::Sub, bits, bits, &[Bits::exact(0), a[0]]),
        Op::Mul => {
            let low = (a[0].aligned() + a[1].aligned()).min(63);
            let out = Bits::known((1 << low) - 1 | !mask(bits), 0);
            match a[0].hi.checked_mul(a[1].hi) {
                Some(hi) if hi <= mask(bits) => out.meet(Bits::between(a[0].lo * a[1].lo, hi)),
                _ => out,
            }
        }
        Op::MulHiU => {
            let hi = (u128::from(a[0].hi) * u128::from(a[1].hi)) >> bits;
            let lo = (u128::from(a[0].lo) * u128::from(a[1].lo)) >> bits;
            Bits::between(lo as u64, hi as u64).cut(bits)
        }
        Op::DivU => match (a[0].hi.checked_div(a[1].lo), a[0].lo.checked_div(a[1].hi)) {
            (Some(hi), Some(lo)) => Bits::between(lo, hi).cut(bits),
            _ => any,
        },
        Op::ModU if a[1].lo > 0 => Bits::between(0, a[0].hi.min(a[1].hi - 1)).cut(bits),
        Op::Shl => match fixed(1, bits) {
            Some(n) => a[0].shl(n, bits),
            None => Bits::known((1 << a[0].aligned().min(63)) - 1 | !mask(bits), 0),
        },
        Op::Shr => match fixed(1, bits) {
            Some(n) => a[0].shr(n),
            None => Bits::between(0, a[0].hi).cut(bits),
        },
        Op::Sar => match fixed(1, bits) {
            Some(n) => a[0].sar(n, bits),
            None if a[0].negative(bits) == Some(false) => Bits::between(0, a[0].hi).cut(bits),
            None => any,
        },
        Op::MinU => {
            let both = a[0].join(a[1]);
            Bits { lo: a[0].lo.min(a[1].lo), hi: a[0].hi.min(a[1].hi), ..both }.settle()
        }
        Op::MaxU => {
            let both = a[0].join(a[1]);
            Bits { lo: a[0].lo.max(a[1].lo), hi: a[0].hi.max(a[1].hi), ..both }.settle()
        }
        Op::MinS | Op::MaxS => {
            let both = a[0].join(a[1]);
            match (a[0].negative(bits), a[1].negative(bits)) {
                (Some(x), Some(y)) if x == y => of(if op == Op::MinS { Op::MinU } else { Op::MaxU }, bits, bits, a),
                (Some(x), Some(_)) => a[usize::from(x == (op == Op::MaxS))],
                (Some(false), None) | (None, Some(false)) if op == Op::MaxS => {
                    let floor = if a[0].negative(bits) == Some(false) { a[0].lo } else { a[1].lo };
                    Bits::between(floor, mask(bits - 1)).cut(bits)
                }
                _ => both,
            }
        }
        Op::AbsS if a[0].negative(bits) == Some(false) => a[0],
        Op::BfeU | Op::BfeS => match (fixed(1, bits), a[2].constant()) {
            (Some(at), Some(n)) => {
                let n = (n as u32).min(u32::from(bits) - at) as u8;
                if n == 0 {
                    return Bits::exact(0);
                }
                let shifted = a[0].shr(at);
                let part = if shifted.hi <= mask(n) { shifted } else { Bits::known(shifted.zero | !mask(n), shifted.one & mask(n)) };
                if op == Op::BfeU { part } else { part.sext(n, bits) }
            }
            (_, n) if op == Op::BfeU => {
                let wide = n.unwrap_or(a[2].hi).min(bits.into()) as u8;
                Bits::between(0, a[0].hi.min(mask(wide))).cut(bits)
            }
            _ => any,
        },
        Op::Bfi => match (fixed(2, bits), a[3].constant()) {
            (Some(at), Some(n)) => {
                let m = (mask((n as u32).min(u32::from(bits) - at) as u8)) << at & mask(bits);
                let part = a[1].shl(at, bits);
                Bits::known(a[0].zero & !m | part.zero & m, a[0].one & !m | part.one & m)
            }
            _ => any,
        },
        Op::Rev => Bits::known(a[0].zero.reverse_bits() >> (64 - bits) | !mask(bits), a[0].one.reverse_bits() >> (64 - bits)),
        Op::Count => Bits::between(a[0].one.count_ones().into(), (!a[0].zero).count_ones().into()),
        Op::Lsb | Op::MsbU => {
            if a[0].lo > 0 {
                let top = 63 - a[0].hi.leading_zeros();
                let low = if op == Op::Lsb { 0 } else { 63 - a[0].lo.leading_zeros() };
                Bits::between(low.into(), top.into())
            } else {
                any
            }
        }
        Op::Low => a[0].cut(bits),
        Op::High => a[0].shr(bits.into()),
        Op::Pack => {
            let n = u32::from(bits) / 2;
            let m = mask(bits / 2);
            Bits {
                zero: a[0].zero & m | a[1].zero << n,
                one: a[0].one | a[1].one << n,
                lo: a[1].lo << n | a[0].lo,
                hi: a[1].hi << n | a[0].hi,
            }
            .settle()
        }
        Op::Zext => a[0],
        Op::Sext => a[0].sext(from, bits),
        Op::Eq => truth(equal(a[0], a[1])),
        Op::Ne => truth(equal(a[0], a[1]).map(|v| !v)),
        Op::LtU => truth(less(a[0], a[1])),
        Op::GeU => truth(less(a[0], a[1]).map(|v| !v)),
        Op::LtS => truth(less_signed(a[0], a[1], from)),
        Op::GeS => truth(less_signed(a[0], a[1], from).map(|v| !v)),
        Op::Select => match a[0].constant() {
            Some(1) => a[1],
            Some(_) => a[2],
            None => a[1].join(a[2]),
        },
        Op::HalfRtz | Op::TypedHalf => Bits::between(0, 0xffff),
        Op::FAbs => Bits::known(1 << (bits - 1) | !mask(bits), 0),
        _ => any,
    }
}

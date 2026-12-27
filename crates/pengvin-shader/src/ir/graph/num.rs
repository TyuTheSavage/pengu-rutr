use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Num {
    pub(super) lo: f64,
    pub(super) hi: f64,
    pub(super) nan: bool,
    pub(super) minus: bool,
    pub(super) tiny: bool,
    pub(super) whole: bool,
}

pub(super) const ANY: Num = Num { lo: f64::NEG_INFINITY, hi: f64::INFINITY, nan: true, minus: true, tiny: true, whole: false };
const REAL: Num = Num { tiny: false, ..ANY };

pub(super) fn float(v: u64, bits: u8) -> f64 {
    match bits {
        16 => half(v as u16),
        32 => f32::from_bits(v as u32).into(),
        _ => f64::from_bits(v),
    }
}

pub(super) fn half(h: u16) -> f64 {
    let (e, m) = (i32::from(h >> 10 & 31), f64::from(h & 0x3ff));
    let v = match e {
        0 => m * 2f64.powi(-24),
        31 if m == 0. => f64::INFINITY,
        31 => f64::NAN,
        _ => (1024. + m) * 2f64.powi(e - 25),
    };
    if h & 0x8000 != 0 { -v } else { v }
}

fn least(bits: u8) -> f64 {
    match bits {
        16 => 2f64.powi(-14),
        32 => f32::MIN_POSITIVE.into(),
        _ => f64::MIN_POSITIVE,
    }
}

fn round(v: f64, bits: u8, up: bool) -> f64 {
    match bits {
        32 => {
            let r = v as f32;
            let r = if r.is_infinite() && v.is_finite() { r } else if up && f64::from(r) < v { r.next_up() } else if !up && f64::from(r) > v { r.next_down() } else { r };
            if r != 0. && r.abs() < f32::MIN_POSITIVE { if up && r > 0. { f32::MIN_POSITIVE.into() } else if !up && r < 0. { (-f32::MIN_POSITIVE).into() } else { 0. } } else { r.into() }
        }
        16 => {
            if v == 0. || v.is_infinite() {
                return v;
            }
            if v.abs() > 65504. {
                return if v > 0. { if up { f64::INFINITY } else { 65504. } } else if up { -65504. } else { f64::NEG_INFINITY };
            }
            let e = v.abs().log2().floor().max(-14.);
            let step = 2f64.powf(e - 10.);
            if up { (v / step).ceil() * step } else { (v / step).floor() * step }
        }
        _ => if up { v.next_up() } else { v.next_down() },
    }
}

impl Num {
    pub(super) fn exact(v: u64, bits: u8) -> Self {
        let f = float(v, bits);
        let nan = f.is_nan();
        let tiny = f != 0. && f.abs() < least(bits);
        if nan {
            return Self { lo: 0., hi: 0., nan, minus: false, tiny: false, whole: false };
        }
        Self { lo: f, hi: f, nan, minus: f == 0. && f.is_sign_negative(), tiny, whole: f == f.trunc() }
    }

    fn between(lo: f64, hi: f64) -> Self {
        Self { lo, hi, nan: false, minus: false, tiny: false, whole: false }
    }

    pub(super) fn join(self, o: Self) -> Self {
        Self {
            lo: self.lo.min(o.lo),
            hi: self.hi.max(o.hi),
            nan: self.nan || o.nan,
            minus: self.minus || o.minus,
            tiny: self.tiny || o.tiny,
            whole: self.whole && o.whole,
        }
    }

    pub(super) fn zero(self) -> bool {
        self.lo <= 0. && self.hi >= 0.
    }

    pub(super) fn endless(self) -> bool {
        self.lo == f64::NEG_INFINITY || self.hi == f64::INFINITY
    }

    fn out(self, bits: u8) -> Self {
        let (lo, hi) = (round(self.lo, bits, false), round(self.hi, bits, true));
        Self { lo, hi, minus: self.minus || self.lo < 0. && hi >= 0., tiny: bits != 32, ..self }
    }
}

fn corners(a: Num, b: Num, f: impl Fn(f64, f64) -> f64) -> (f64, f64) {
    let all = [f(a.lo, b.lo), f(a.lo, b.hi), f(a.hi, b.lo), f(a.hi, b.hi)].map(|v| if v.is_nan() { 0. } else { v });
    (all.iter().copied().fold(f64::INFINITY, f64::min), all.iter().copied().fold(f64::NEG_INFINITY, f64::max))
}

fn product(a: Num, b: Num) -> Num {
    let (lo, hi) = corners(a, b, |x, y| x * y);
    let nan = a.nan || b.nan || a.zero() && b.endless() || b.zero() && a.endless();
    let negative = a.lo < 0. || a.minus || b.lo < 0. || b.minus;
    Num { lo, hi, nan, minus: negative, tiny: false, whole: a.whole && b.whole }
}

fn sum(a: Num, b: Num) -> Num {
    let nan = a.nan || b.nan || a.lo == f64::NEG_INFINITY && b.hi == f64::INFINITY || a.hi == f64::INFINITY && b.lo == f64::NEG_INFINITY;
    let (lo, hi) = (a.lo + b.lo, a.hi + b.hi);
    Num {
        lo: if lo.is_nan() { f64::NEG_INFINITY } else { lo },
        hi: if hi.is_nan() { f64::INFINITY } else { hi },
        nan,
        minus: a.minus && b.minus,
        tiny: false,
        whole: a.whole && b.whole,
    }
}

fn negate(a: Num) -> Num {
    Num { lo: -a.hi, hi: -a.lo, minus: a.zero(), ..a }
}

fn flush(a: Num) -> Num {
    let small = f64::from(f32::MIN_POSITIVE);
    Num { lo: if a.lo > 0. && a.lo < small { 0. } else { a.lo }, hi: if a.hi < 0. && a.hi > -small { 0. } else { a.hi }, minus: a.minus || a.lo < 0. && a.tiny, ..a }
}

pub(super) fn of(op: Op, bits: u8, a: &[Num], ints: &[Bits], from: u8) -> Num {
    let real = Num { tiny: bits != 32, ..REAL };
    let mut held = [ANY; 3];
    let a = if from == 32 && op.float_args() && a.len() <= 3 {
        for (k, &v) in a.iter().enumerate() {
            held[k] = if matches!(op, Op::FNeg | Op::FAbs) { v } else { flush(v) };
        }
        &held[..a.len()]
    } else {
        a
    };
    match op {
        Op::FAdd => sum(a[0], a[1]).out(bits),
        Op::FSub => sum(a[0], negate(a[1])).out(bits),
        Op::FMul => product(a[0], a[1]).out(bits),
        Op::Fma => sum(product(a[0], a[1]), a[2]).out(bits),
        Op::FDiv if !a[1].zero() => {
            let (lo, hi) = corners(a[0], a[1], |x, y| x / y);
            let nan = a[0].nan || a[1].nan || a[0].endless() && a[1].endless();
            Num { lo, hi, nan, minus: true, tiny: false, whole: false }.out(bits)
        }
        Op::FNeg => negate(a[0]),
        Op::FAbs => {
            let (l, h) = (a[0].lo.abs(), a[0].hi.abs());
            Num { lo: if a[0].zero() { 0. } else { l.min(h) }, hi: l.max(h), minus: false, ..a[0] }
        }
        Op::FMin | Op::FMax => {
            let (x, y) = (a[0], a[1]);
            let pick = |p: f64, q: f64| if op == Op::FMin { p.min(q) } else { p.max(q) };
            let mut out = Num {
                lo: pick(x.lo, y.lo),
                hi: pick(x.hi, y.hi),
                nan: x.nan && y.nan,
                minus: x.minus || y.minus,
                tiny: bits != 32 && (x.tiny || y.tiny),
                whole: x.whole && y.whole,
            };
            if x.nan {
                (out.lo, out.hi) = (out.lo.min(y.lo), out.hi.max(y.hi));
            }
            if y.nan {
                (out.lo, out.hi) = (out.lo.min(x.lo), out.hi.max(x.hi));
            }
            out
        }
        Op::Floor | Op::Ceil | Op::Trunc | Op::Round => {
            let f = |v: f64| match op {
                Op::Floor => v.floor(),
                Op::Ceil => v.ceil(),
                Op::Trunc => v.trunc(),
                _ => v.round_ties_even(),
            };
            Num { lo: f(a[0].lo), hi: f(a[0].hi), minus: a[0].minus || a[0].lo < 0. && op != Op::Floor, tiny: false, whole: true, ..a[0] }
        }
        Op::Fract => Num { nan: a[0].nan || a[0].endless(), minus: a[0].minus, tiny: bits != 32, ..Num::between(0., 1.) },
        Op::Sqrt => {
            if a[0].lo >= 0. {
                Num { nan: a[0].nan, minus: a[0].minus, lo: 0., hi: if a[0].hi <= 1. { 1. + 1e-6 } else { f64::INFINITY }, tiny: bits != 32, whole: false }
            } else {
                Num { lo: 0., ..real }
            }
        }
        Op::Rsq => Num { nan: a[0].nan || a[0].lo < 0., minus: false, lo: if a[0].minus || a[0].lo < 0. { f64::NEG_INFINITY } else { 0. }, ..real },
        Op::Exp2 => Num { nan: a[0].nan, minus: false, lo: 0., ..real },
        Op::Sin | Op::Cos | Op::SinTurns | Op::CosTurns => Num { nan: a[0].nan || a[0].endless(), lo: -1.001, hi: 1.001, minus: true, tiny: bits != 32, whole: false },
        Op::U2F => {
            let i = ints[0];
            Num { whole: true, ..Num::between(i.lo as f64, i.hi as f64) }.out(bits)
        }
        Op::S2F => {
            let (lo, hi) = match ints[0].negative(from) {
                Some(_) => (sext(ints[0].lo, from), sext(ints[0].hi, from)),
                None => (sext(1 << (from - 1), from), sext(mask(from - 1), from)),
            };
            Num { minus: false, ..Num { whole: true, ..Num::between(lo as f64, hi as f64) }.out(bits) }
        }
        Op::F2F if bits == 32 && from == 16 => Num { tiny: false, ..a[0] },
        Op::UnpackUnorm => Num::between(0., 1.),
        Op::UnpackSnorm => Num { minus: false, ..Num::between(-1., 1.) },
        Op::Select => a[1].join(a[2]),
        Op::Copy => a[0],
        op if op.float_result() => real,
        _ => ANY,
    }
}

pub(super) fn seen(v: Num, b: Bits, bits: u8) -> Num {
    if !matches!(bits, 16 | 32 | 64) {
        return v;
    }
    if let Some(k) = b.constant() {
        return Num::exact(k, bits);
    }
    let sign = 1u64 << (bits - 1);
    let mut out = v;
    if b.zero & sign != 0 {
        out.lo = out.lo.max(0.);
        out.minus = false;
        let top = float(b.hi, bits);
        if !top.is_nan() {
            out.hi = out.hi.min(top);
            out.nan = false;
        }
    }
    if out.lo > out.hi { v } else { out }
}

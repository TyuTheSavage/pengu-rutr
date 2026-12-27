use super::num::{float, half};
use super::*;

fn flush(v: f32) -> f32 {
    if v.is_subnormal() { 0f32.copysign(v) } else { v }
}

fn single(v: u64) -> f32 {
    flush(f32::from_bits(v as u32))
}

fn done(v: f32) -> Option<u64> {
    (!v.is_nan()).then(|| flush(v).to_bits().into())
}

pub(super) fn to_half(v: f64) -> Option<u64> {
    let sign = if v.is_sign_negative() { 0x8000 } else { 0 };
    let a = v.abs();
    if a.is_nan() {
        return None;
    }
    if a.is_infinite() {
        return Some(sign | 0x7c00);
    }
    let e = ((a.to_bits() >> 52) as i32 - 1023).max(-14);
    if e > 15 {
        return None;
    }
    let units = a * 2f64.powi(10 - e);
    (units == units.trunc()).then(|| sign | (i64::from(e + 15) * 1024 + units as i64 - 1024).max(0) as u64)
}

pub(super) fn half_toward_zero(bits: u32, typed: bool) -> u32 {
    let magnitude = bits & 0x7fff_ffff;
    let sign = bits >> 16 & 0x8000;
    if magnitude > 0x7f80_0000 {
        let payload = bits >> 13 & 0x3ff;
        return sign | if typed { payload.max(1) | 0x7c00 } else { payload | 0x7e00 };
    }
    if magnitude == 0x7f80_0000 {
        return sign | 0x7c00;
    }
    let e = (magnitude >> 23) as i32 - 127;
    let m = magnitude & 0x7f_ffff | 0x80_0000;
    sign | match e {
        16.. => 0x7bff,
        -14..=15 => ((e + 15) as u32) << 10 | (m & 0x7f_ffff) >> 13,
        -25..=-15 => m >> (-e - 1),
        _ => 0,
    }
}

pub(super) fn of(op: Op, bits: u8, from: u8, a: &[u64]) -> Option<u64> {
    let m = mask(bits);
    let s = |k: usize| sext(a[k], from);
    let n = |k: usize| a[k] as u32 & (u32::from(bits) - 1);
    let f = |k: usize| single(a[k]);
    let single_only = |v: Option<u64>| if bits == 32 && from == 32 { v } else { None };
    let v = match op {
        Op::Copy | Op::Zext => a[0],
        Op::Add => a[0].wrapping_add(a[1]),
        Op::Sub => a[0].wrapping_sub(a[1]),
        Op::Mul => a[0].wrapping_mul(a[1]),
        Op::MulHiU => ((u128::from(a[0]) * u128::from(a[1])) >> bits) as u64,
        Op::MulHiS => ((i128::from(s(0)) * i128::from(s(1))) >> bits) as u64,
        Op::DivU => a[0].checked_div(a[1])?,
        Op::ModU => a[0].checked_rem(a[1])?,
        Op::Neg => a[0].wrapping_neg(),
        Op::Not => !a[0],
        Op::And => a[0] & a[1],
        Op::Or => a[0] | a[1],
        Op::Xor => a[0] ^ a[1],
        Op::Shl => a[0] << n(1),
        Op::Shr => a[0] >> n(1),
        Op::Sar => (s(0) >> n(1)) as u64,
        Op::MinU => a[0].min(a[1]),
        Op::MaxU => a[0].max(a[1]),
        Op::MinS => s(0).min(s(1)) as u64,
        Op::MaxS => s(0).max(s(1)) as u64,
        Op::AbsS => s(0).wrapping_abs() as u64,
        Op::BfeU | Op::BfeS => {
            let (at, n) = (n(1), (a[2] as u32).min(u32::from(bits) - n(1)) as u8);
            let part = a[0] >> at & mask(n);
            if n == 0 { 0 } else if op == Op::BfeS { sext(part, n) as u64 } else { part }
        }
        Op::Bfi => {
            let at = n(2);
            let keep = mask((a[3] as u32).min(u32::from(bits) - at) as u8) << at;
            a[0] & !keep | a[1] << at & keep
        }
        Op::Rev => a[0].reverse_bits() >> (64 - bits),
        Op::Count => a[0].count_ones().into(),
        Op::Lsb => if a[0] == 0 { u64::MAX } else { a[0].trailing_zeros().into() },
        Op::MsbU => if a[0] == 0 { u64::MAX } else { (63 - a[0].leading_zeros()).into() },
        Op::MsbS => {
            let v = if s(0) < 0 { !s(0) } else { s(0) };
            if v == 0 { u64::MAX } else { (63 - v.leading_zeros()).into() }
        }
        Op::Low => a[0],
        Op::High => a[0] >> bits,
        Op::Pack => a[0] | a[1] << (bits / 2),
        Op::Sext => s(0) as u64,
        Op::Eq => (a[0] == a[1]).into(),
        Op::Ne => (a[0] != a[1]).into(),
        Op::LtU => (a[0] < a[1]).into(),
        Op::GeU => (a[0] >= a[1]).into(),
        Op::LtS => (s(0) < s(1)).into(),
        Op::GeS => (s(0) >= s(1)).into(),
        Op::Select => if a[0] != 0 { a[1] } else { a[2] },
        Op::AlignByte => (a[0] << 32 | a[1]) >> (8 * (a[2] & 3)),
        Op::HalfRtz | Op::TypedHalf => half_toward_zero(a[0] as u32, op == Op::TypedHalf).into(),
        Op::FNeg => a[0] ^ 1 << (bits - 1),
        Op::FAbs => a[0] & mask(bits - 1),
        Op::FEq | Op::FNe | Op::FLt | Op::FGe => {
            let read = |k: usize| if from == 32 { f64::from(f(k)) } else { float(a[k], from) };
            let (x, y) = (read(0), read(1));
            u64::from(match op {
                Op::FEq => x == y,
                Op::FNe => x != y,
                Op::FLt => x < y,
                _ => x >= y,
            })
        }
        Op::FAdd => single_only(done(f(0) + f(1)))?,
        Op::FSub => single_only(done(f(0) - f(1)))?,
        Op::FMul => single_only(done(f(0) * f(1)))?,
        Op::Fma => single_only(done(f(0).mul_add(f(1), f(2))))?,
        Op::FDiv => {
            let q = f(0) / f(1);
            if f64::from(q) * f64::from(f(1)) != f64::from(f(0)) {
                return None;
            }
            single_only(done(q))?
        }
        Op::FMin | Op::FMax => {
            let (x, y) = (f(0), f(1));
            if x == y || x.is_nan() && y.is_nan() {
                return None;
            }
            single_only(done(if op == Op::FMin { x.min(y) } else { x.max(y) }))?
        }
        Op::Floor => single_only(done(f(0).floor()))?,
        Op::Ceil => single_only(done(f(0).ceil()))?,
        Op::Trunc => single_only(done(f(0).trunc()))?,
        Op::Round => single_only(done(f(0).round_ties_even()))?,
        Op::Fract if f(0) >= 0. => single_only(done(f(0) - f(0).floor()))?,
        Op::U2F if bits == 32 => (a[0] as f32).to_bits().into(),
        Op::S2F if bits == 32 => (s(0) as f32).to_bits().into(),
        Op::F2U if from == 32 && f(0) > -1. && f64::from(f(0)) < 2f64.powi(bits.into()) => f(0) as u64,
        Op::F2S if from == 32 && f64::from(f(0)).abs() < 2f64.powi(i32::from(bits) - 1) => f(0) as i64 as u64,
        Op::F2F if from == 16 && bits == 32 => done(half(a[0] as u16) as f32)?,
        Op::F2F if from == 32 && bits == 16 => to_half(f(0).into())?,
        Op::F2F if from == 32 && bits == 64 && !f(0).is_nan() => f64::from(f(0)).to_bits(),
        _ => return None,
    };
    Some(v & m)
}

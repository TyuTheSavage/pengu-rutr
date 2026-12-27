use super::collectives::counted;
use super::ir::*;

#[derive(Clone, Copy)]
struct Interval {
    begin: V,
    end: V,
}

fn stable(f: &Func, v: V, budget: &mut u32) -> bool {
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    let op = f.op(v);
    super::warp::shared(op)
        || super::warp::integer(op) && f.args(v).iter().all(|&a| stable(f, a, budget))
}

fn cut(f: &mut Func, base: V, limit: V, inclusive: bool, signed: bool) -> V {
    let [zero, one, last, size] = [0, 1, 63, 64].map(|n| f.word(n));
    let mut x = limit;
    if inclusive {
        let high = f.u(Op::IAdd, &[base, last]);
        if signed {
            let neg = f.word(u32::MAX);
            x = f.u(Op::SMax, &[x, neg]);
            x = f.u(Op::SMin, &[x, high]);
        } else {
            x = f.u(Op::UMin, &[x, high]);
        }
        x = f.u(Op::IAdd, &[x, one]);
    } else if signed {
        x = f.u(Op::SMax, &[x, zero]);
    }
    if base != zero {
        x = f.u(Op::UMax, &[x, base]);
        x = f.u(Op::ISub, &[x, base]);
    }
    f.u(Op::UMin, &[x, size])
}

fn below(f: &mut Func, limit: V, half: u8) -> V {
    let first = 32 * u32::from(half);
    if let Some(n) = f.constant(limit) {
        let count = n.saturating_sub(first).min(32);
        return f.word(((1u64 << count) - 1) as u32);
    }
    let [base, end, zero, one, last, all] = [first, first + 32, 0, 1, 31, u32::MAX].map(|n| f.word(n));
    let place = f.u(Op::And, &[limit, last]);
    let bit = f.u(Op::Shl, &[one, place]);
    let word = f.u(Op::ISub, &[bit, one]);
    let past = f.b(Op::UCmp(Cmp::Ge), &[limit, end]);
    let word = f.select(past, all, word);
    if half == 0 {
        word
    } else {
        let before = f.b(Op::UCmp(Cmp::Le), &[limit, base]);
        f.select(before, zero, word)
    }
}

impl Interval {
    fn of(f: &mut Func, on: V, depth: u32) -> Option<Self> {
        if depth == 0 {
            return None;
        }
        let (zero, size) = (f.word(0), f.word(64));
        let op = f.op(on);
        if let Op::UCmp(c) | Op::SCmp(c) = op {
            let (a, b) = (f.args(on)[0], f.args(on)[1]);
            for (index, c, limit) in [(a, c, b), (b, c.swapped(), a)] {
                let base = match f.op(index) {
                    Op::Input(Input::LaneInWave) => zero,
                    Op::Input(Input::Index) => {
                        let wave = f.u(Op::Input(Input::WaveInGroup), &[]);
                        let shift = f.word(6);
                        f.u(Op::Shl, &[wave, shift])
                    }
                    _ => continue,
                };
                if !stable(f, limit, &mut 20) {
                    continue;
                }
                let signed = matches!(op, Op::SCmp(_));
                let n = cut(f, base, limit, matches!(c, Cmp::Le | Cmp::Gt), signed);
                return Some(match c {
                    Cmp::Lt | Cmp::Le => Self { begin: zero, end: n },
                    Cmp::Ge | Cmp::Gt => Self { begin: n, end: size },
                    Cmp::Eq => Self { begin: n, end: cut(f, base, limit, true, signed) },
                    Cmp::Ne => return None,
                });
            }
        }
        if op == Op::BAnd {
            let (a, b) = (f.args(on)[0], f.args(on)[1]);
            let a = Self::of(f, a, depth - 1)?;
            let b = Self::of(f, b, depth - 1)?;
            let begin = f.u(Op::UMax, &[a.begin, b.begin]);
            let end = f.u(Op::UMin, &[a.end, b.end]);
            let begin = f.u(Op::UMin, &[begin, end]);
            return Some(Self { begin, end });
        }
        stable(f, on, &mut 20).then(|| Self { begin: zero, end: f.select(on, size, zero) })
    }
}

pub(super) fn fold(f: &mut Func, v: V) -> Option<V> {
    if !f.paired || f.insts[v.0 as usize].guard.is_some() {
        return None;
    }
    let op = f.op(v);
    let a = f.args(v)[0];
    if matches!(op, Op::Reduce(Reduce::Add | Reduce::Xor)) && f.ty(a) == Ty::U32 && stable(f, a, &mut 20) {
        if op == Op::Reduce(Reduce::Xor) {
            return Some(f.word(0));
        }
        let six = f.word(6);
        return Some(f.u(Op::Shl, &[a, six]));
    }
    let on = match op {
        Op::Reduce(kind) => counted(f, kind, a)?,
        Op::MaskWord(_) | Op::AnyLane | Op::Prefix => a,
        _ => return None,
    };
    let Interval { begin, end } = Interval::of(f, on, 4)?;
    Some(match op {
        Op::Reduce(Reduce::Add) => f.u(Op::ISub, &[end, begin]),
        Op::Reduce(Reduce::UMin) => {
            let none = f.word(u32::MAX);
            let empty = f.b(Op::UCmp(Cmp::Eq), &[begin, end]);
            f.select(empty, none, begin)
        }
        Op::MaskWord(half) => {
            let lo = below(f, begin, half);
            let hi = below(f, end, half);
            f.u(Op::Xor, &[lo, hi])
        }
        Op::AnyLane => f.b(Op::UCmp(Cmp::Ne), &[begin, end]),
        Op::Prefix => {
            let lane = f.u(Op::Input(Input::LaneInWave), &[]);
            let lane = f.u(Op::UMin, &[lane, end]);
            let lane = f.u(Op::UMax, &[lane, begin]);
            f.u(Op::ISub, &[lane, begin])
        }
        _ => return None,
    })
}

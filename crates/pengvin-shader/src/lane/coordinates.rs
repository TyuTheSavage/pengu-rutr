use crate::lane::maps::HashMap;

use super::flow::swap_values;
use super::ir::*;
use crate::spirv::{ShaderOptions, flat_local_size};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Bit {
    Zero,
    One,
    Index(u8),
    Source(V, u8),
    Unknown,
}

use Bit::*;

type Bits = [Bit; 32];

pub(super) struct Grid {
    size: [u32; 3],
    width: u8,
    wave: u8,
}

impl Grid {
    pub fn new(opts: &ShaderOptions) -> Self {
        let size = opts.workgroup_size.map(|n| n.max(1));
        let threads = flat_local_size(opts).unwrap_or_else(|| size.iter().product());
        Self { size, width: (32 - (threads - 1).leading_zeros()) as u8, wave: if opts.wave64 { 6 } else { 5 } }
    }

    fn field(&self, input: Input) -> Option<(u8, u8)> {
        let (first, len) = match input {
            Input::Index => (0, self.width),
            Input::LaneInWave => (0, self.wave),
            Input::WaveInGroup => (self.wave, self.width),
            Input::LocalId(k) => {
                let k = usize::from(k);
                let size = self.size[k];
                if size == 1 {
                    return Some((0, 0));
                }
                let stride: u32 = self.size[..k].iter().product();
                if !stride.is_power_of_two() || k < 2 && !size.is_power_of_two() {
                    return None;
                }
                (stride.trailing_zeros() as u8, if k == 2 { self.width } else { size.trailing_zeros() as u8 })
            }
            _ => return None,
        };
        Some((first, len.min(self.width.saturating_sub(first))))
    }

    pub fn lane_bits(&self, input: Input) -> Option<(u8, u32)> {
        let (first, len) = self.field(input)?;
        (first + len <= self.wave).then_some((first, (1 << len) - 1))
    }

    pub fn at_lane(&self, f: &mut Func, input: Input, lane: u32) -> Option<V> {
        let (first, len) = self.field(input)?;
        let part = f.word((lane & ((1 << self.wave) - 1)) >> first & ((1 << len) - 1));
        if first + len <= self.wave {
            return Some(part);
        }
        let wave = f.u(Op::Input(Input::WaveInGroup), &[]);
        let start = first.saturating_sub(self.wave);
        let n = len - self.wave.saturating_sub(first);
        let high = extract(f, wave, start, n);
        let by = f.word(u32::from(self.wave.saturating_sub(first)));
        let high = f.u(Op::Shl, &[high, by]);
        Some(f.u(Op::Or, &[high, part]))
    }

    fn rebuild(&self, f: &mut Func, bits: &Bits) -> Option<V> {
        if bits.iter().all(|b| matches!(b, Zero | One)) {
            let value = bits.iter().rev().fold(0u32, |n, &b| n << 1 | u32::from(b == One));
            return Some(f.word(value));
        }
        let n = bits.iter().rposition(|&b| b != Zero)? + 1;
        let n = n as u8;
        let (base, start) = match bits[0] {
            Index(i) if (1..n).all(|k| bits[k as usize] == Index(i + k)) => {
                if i >= self.wave {
                    let wave = f.u(Op::Input(Input::WaveInGroup), &[]);
                    if i == self.wave && i + n == self.width {
                        return Some(wave);
                    }
                    (wave, i - self.wave)
                } else if i == 0 && n == self.width {
                    return Some(f.u(Op::Input(Input::Index), &[]));
                } else if i == 0 && n == self.wave {
                    return Some(f.u(Op::Input(Input::LaneInWave), &[]));
                } else {
                    (f.u(Op::Input(Input::Index), &[]), i)
                }
            }
            Source(v, i) if (1..n).all(|k| bits[k as usize] == Source(v, i + k)) => (v, i),
            _ => return None,
        };
        Some(extract(f, base, start, n))
    }
}

fn extract(f: &mut Func, v: V, start: u8, len: u8) -> V {
    if len == 32 {
        return v;
    }
    let (at, n) = (f.word(start.into()), f.word(len.into()));
    f.u(Op::UBits, &[v, at, n])
}

fn join(op: Op, a: Bit, b: Bit) -> Bit {
    match (op, a, b) {
        (Op::And, Zero, _) | (Op::And, _, Zero) => Zero,
        (Op::Or, One, _) | (Op::Or, _, One) => One,
        (Op::And, One, x) | (Op::And, x, One) => x,
        (Op::Or | Op::Xor | Op::IAdd, Zero, x) | (Op::Or | Op::Xor | Op::IAdd, x, Zero) => x,
        (Op::And | Op::Or, x, y) if x == y => x,
        _ => Unknown,
    }
}

fn source(f: &Func, v: V) -> Bits {
    if let Some(n) = f.constant(v) {
        return std::array::from_fn(|k| if n >> k & 1 != 0 { One } else { Zero });
    }
    if matches!(f.op(v), Op::Shl | Op::IMul) && let Some(by) = f.constant(f.args(v)[1]) {
        let shift = match f.op(v) {
            Op::Shl if by < 32 => Some(by),
            Op::IMul if by.is_power_of_two() => Some(by.trailing_zeros()),
            _ => None,
        };
        if let Some(shift) = shift {
            let original = f.args(v)[0];
            return std::array::from_fn(|k| if k < shift as usize { Zero } else { Source(original, k as u8 - shift as u8) });
        }
    }
    let zeros = f.zeros(v, 3);
    std::array::from_fn(|k| if zeros >> k & 1 != 0 { Zero } else { Source(v, k as u8) })
}

fn layout(f: &Func, grid: &Grid, known: &HashMap<V, Bits>, v: V) -> Option<Bits> {
    let op = f.op(v);
    if let Op::Input(input) = op {
        let (first, len) = grid.field(input)?;
        return Some(std::array::from_fn(|k| if k < len as usize { Index(first + k as u8) } else { Zero }));
    }
    let args = f.args(v);
    let number = |i: usize| f.constant(args[i]);
    let get = |i: usize| known.get(&args[i]).copied().unwrap_or_else(|| source(f, args[i]));
    let mut out = [Zero; 32];
    match op {
        Op::Shl | Op::Shr | Op::UBits if known.contains_key(&args[0]) => {
            let i = number(1)? as usize;
            if i >= 32 {
                return None;
            }
            let a = get(0);
            if op == Op::Shl {
                out[i..].copy_from_slice(&a[..32 - i]);
            } else {
                let n = if op == Op::UBits { number(2)? as usize } else { 32 - i };
                if n > 32 - i {
                    return None;
                }
                out[..n].copy_from_slice(&a[i..i + n]);
            }
        }
        Op::Insert(i, n) if args.iter().any(|a| known.contains_key(a)) => {
            let (i, n) = (i as usize, n as usize);
            if i + n > 32 {
                return None;
            }
            out = get(0);
            out[i..i + n].copy_from_slice(&get(1)[..n]);
        }
        Op::And | Op::Or | Op::Xor | Op::IAdd if args.iter().any(|a| known.contains_key(a)) => {
            let (a, b) = (get(0), get(1));
            for k in 0..32 {
                if op == Op::IAdd && a[k] != Zero && b[k] != Zero {
                    out[k..].fill(Unknown);
                    break;
                }
                out[k] = join(op, a[k], b[k]);
            }
        }
        _ => return None,
    }
    out.iter().any(|&bit| bit != Unknown).then_some(out)
}

fn bound(f: &Func, known: &HashMap<V, Bits>, v: V) -> Option<(u32, u32)> {
    if let Some(k) = f.constant(v) {
        return Some((k, k));
    }
    let bits = known.get(&v)?;
    Some(bits.iter().rev().fold((0, 0), |(lo, hi), &b| (lo << 1 | u32::from(b == One), hi << 1 | u32::from(b != Zero))))
}

fn compare(f: &Func, known: &HashMap<V, Bits>, c: Cmp, args: &[V]) -> Option<bool> {
    let (a, b) = bound(f, known, args[0])?;
    let (x, y) = bound(f, known, args[1])?;
    if b < x || y < a || a == b && x == y {
        return Some(c.holds(a, x));
    }
    let result = c.holds(a, y);
    (!matches!(c, Cmp::Eq | Cmp::Ne) && result == c.holds(b, x)).then_some(result)
}

pub(super) fn recover(f: &mut Func, grid: &Grid) -> usize {
    let mut known = HashMap::default();
    let mut swaps = HashMap::default();
    for i in 0..f.insts.len() {
        let v = V(i as u32);
        if let Op::UCmp(c) = f.op(v) {
            if let Some(on) = compare(f, &known, c, f.args(v)) {
                swaps.insert(v, f.yes(on));
            }
            continue;
        }
        if f.ty(v) != Ty::U32 {
            continue;
        }
        let Some(bits) = layout(f, grid, &known, v) else { continue };
        if !matches!(f.op(v), Op::Input(Input::LaneInWave | Input::Index))
            && let Some(to) = grid.rebuild(f, &bits)
            && to != v
        {
            swaps.insert(v, to);
        }
        known.insert(v, bits);
    }
    swap_values(f, &swaps);
    swaps.len()
}

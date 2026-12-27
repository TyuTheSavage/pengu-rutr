use crate::lane::maps::HashMap;

use super::collectives::counted;
use super::coordinates::Grid;
use super::flow::swap_values;
use super::graph::Graph;
use super::ir::*;
use super::meet;
use super::pass::{Among, evenness};

pub(super) fn shared(op: Op) -> bool {
    matches!(op,
        Op::Const(_) | Op::Push(_) | Op::Literal(_)
        | Op::Input(Input::GroupId(_) | Input::GroupCount(_) | Input::WaveInGroup)
    )
}

pub(super) fn integer(op: Op) -> bool {
    matches!(op,
        Op::PushAt | Op::And | Op::Or | Op::Xor | Op::Not | Op::IAdd | Op::IMul | Op::ISub
        | Op::UMin | Op::UMax | Op::Shl | Op::Shr | Op::UBits | Op::Insert(..) | Op::BitCount
        | Op::LowBit | Op::UCmp(_) | Op::SCmp(_) | Op::Select | Op::BNot | Op::BAnd | Op::BOr | Op::BXor
    )
}

struct Wave<'a> {
    grid: &'a Grid,
    lanes: u32,
    all: u64,
    masks: HashMap<V, Option<u64>>,
}

impl Wave<'_> {
    fn mask(&mut self, f: &Func, v: V, depth: u32) -> Option<u64> {
        if let Some(&known) = self.masks.get(&v) {
            return known;
        }
        if depth == 0 {
            return None;
        }
        let result = self.predicate(f, v, depth - 1);
        self.masks.insert(v, result);
        result
    }

    fn predicate(&mut self, f: &Func, v: V, depth: u32) -> Option<u64> {
        let a = f.args(v);
        Some(match f.op(v) {
            Op::Const(0) => 0,
            Op::Const(_) => self.all,
            Op::LaneBit => {
                let low = u64::from(f.constant(a[0])?);
                let high = if a.len() == 2 { u64::from(f.constant(a[1])?) } else { low };
                (low | high << 32) & self.all
            }
            Op::BNot => self.mask(f, a[0], depth)? ^ self.all,
            Op::BAnd => self.mask(f, a[0], depth)? & self.mask(f, a[1], depth)?,
            Op::BOr => self.mask(f, a[0], depth)? | self.mask(f, a[1], depth)?,
            Op::BXor => self.mask(f, a[0], depth)? ^ self.mask(f, a[1], depth)?,
            Op::UCmp(c) => {
                let (x, c, n) = if let Some(n) = f.constant(a[1]) { (a[0], c, n) } else { (a[1], c.swapped(), f.constant(a[0])?) };
                let Op::Input(input) = f.op(x) else { return None };
                let (first, bits) = self.grid.lane_bits(input)?;
                (0..self.lanes).fold(0, |set, i| set | u64::from(c.holds(i >> first & bits, n)) << i)
            }
            _ => return None,
        })
    }

    fn project(&self, f: &mut Func, v: V, lane: u32, cost: &mut usize) -> Option<V> {
        let (op, ty) = (f.op(v), f.ty(v));
        if shared(op) {
            return Some(v);
        }
        if let Op::Input(input) = op {
            return self.grid.at_lane(f, input, lane);
        }
        if *cost == 0 || !integer(op) || !matches!(ty, Ty::U32 | Ty::Bool) {
            return None;
        }
        *cost -= 1;
        let mut args = Args::from_slice(f.args(v));
        if op == Op::Select {
            let c = self.project(f, args[0], lane, cost)?;
            if let Some(on) = f.constant(c) {
                return self.project(f, args[if on == 0 { 2 } else { 1 }], lane, cost);
            }
            let x = self.project(f, args[1], lane, cost)?;
            let y = self.project(f, args[2], lane, cost)?;
            return Some(f.select(c, x, y));
        }
        for a in &mut args {
            *a = self.project(f, *a, lane, cost)?;
        }
        Some(f.pure(op, ty, &args))
    }

    fn fold(&mut self, f: &mut Func, v: V) -> Option<V> {
        let op = f.op(v);
        let guard = f.insts[v.0 as usize].guard;
        if op != Op::First && guard.is_some() {
            return None;
        }
        let a = f.args(v)[0];
        let lane = f.op(a) == Op::Input(Input::LaneInWave);
        match op {
            Op::ReadLane | Op::First => {
                let index = if op == Op::First {
                    match guard {
                        None => 0,
                        Some(on) => self.mask(f, on, 10)?.trailing_zeros(),
                    }
                } else {
                    let from = f.args(v)[1];
                    if lane {
                        let mask = f.word(self.lanes - 1);
                        return Some(f.u(Op::And, &[from, mask]));
                    }
                    f.constant(from)? & (self.lanes - 1)
                };
                if index >= self.lanes {
                    return None;
                }
                let mut cost = if f.paired { 12 } else { 3 };
                let value = self.project(f, a, index, &mut cost)?;
                (f.ty(value) == f.ty(v)).then_some(value)
            }
            Op::LaneXor(by) if lane => {
                let by = f.word(by.into());
                Some(f.u(Op::Xor, &[a, by]))
            }
            Op::AnyLane => Some(f.yes(self.mask(f, a, 10)? != 0)),
            Op::MaskWord(k) => {
                let mask = self.mask(f, a, 10)?;
                Some(f.word((mask >> (32 * k)) as u32))
            }
            Op::Prefix => {
                let mask = self.mask(f, a, 10)?;
                if mask == 0 {
                    return Some(f.word(0));
                }
                let start = mask.trailing_zeros();
                let end = 64 - mask.leading_zeros();
                if end - start != mask.count_ones() {
                    return None;
                }
                let mut n = f.u(Op::Input(Input::LaneInWave), &[]);
                if end < self.lanes {
                    let end = f.word(end);
                    n = f.u(Op::UMin, &[n, end]);
                }
                if start != 0 {
                    let start = f.word(start);
                    n = f.u(Op::UMax, &[n, start]);
                    n = f.u(Op::ISub, &[n, start]);
                }
                Some(n)
            }
            Op::Reduce(Reduce::UMin) if lane => Some(f.word(0)),
            Op::Reduce(Reduce::Add) if f.ty(a) == Ty::U32 && f.constant(a).is_some() => {
                Some(f.word(f.constant(a)?.wrapping_mul(self.lanes)))
            }
            Op::Reduce(kind) => {
                let on = counted(f, kind, a)?;
                let mask = self.mask(f, on, 10)?;
                let count = match kind {
                    Reduce::Add => mask.count_ones(),
                    Reduce::UMin if mask == 0 => u32::MAX,
                    Reduce::UMin => mask.trailing_zeros(),
                    _ => return None,
                };
                Some(f.word(count))
            }
            _ => None,
        }
    }
}

pub(super) fn recover(f: &mut Func, grid: &Grid) -> usize {
    let asks = |op| matches!(op, Op::First | Op::ReadLane | Op::LaneXor(_) | Op::MaskWord(_) | Op::AnyLane | Op::Prefix | Op::Reduce(_));
    if !f.insts.iter().any(|inst| asks(inst.op)) {
        return 0;
    }
    let g = Graph::of(f);
    let (lanes, all) = if f.paired { (64, u64::MAX) } else { (32, u32::MAX.into()) };
    let mut wave = Wave { grid, lanes, all, masks: HashMap::default() };
    let mut swaps = HashMap::default();
    for &b in &g.order {
        for k in 0..f.blocks[b as usize].body.len() {
            let v = f.blocks[b as usize].body[k];
            if asks(f.op(v)) && let Some(to) = wave.fold(f, v).or_else(|| super::interval::fold(f, v)) {
                swaps.insert(v, to);
            }
        }
    }
    if swaps.is_empty() {
        return 0;
    }
    let dark = meet::partial(f, &g, &evenness(f, Among::Wave, true));
    swaps.retain(|v, _| !dark[f.insts[v.0 as usize].home as usize]);
    swap_values(f, &swaps);
    swaps.len()
}

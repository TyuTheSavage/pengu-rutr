use std::collections::BTreeMap;
use crate::lane::maps::HashMap;

use super::flow::swap_values;
use super::graph::Graph;
use super::ir::*;
use super::pass::needed;
use crate::spirv::ShaderOptions;

pub(super) const BOUND_CHECKS: u32 = 9;
const FEWEST: usize = 3;
const NOTHING: V = V(u32::MAX);

pub(super) fn after(f: &mut Func, bytes: V, offset: V) -> V {
    let used = f.u(Op::UMin, &[bytes, offset]);
    f.u(Op::ISub, &[bytes, used])
}

fn check(f: &Func, v: V) -> Option<(V, V, u32)> {
    let (offset, limit) = match f.op(v) {
        Op::UCmp(Cmp::Lt) => (f.args(v)[0], f.args(v)[1]),
        Op::UCmp(Cmp::Gt) => (f.args(v)[1], f.args(v)[0]),
        _ => return None,
    };
    let (top, last) = match f.op(limit) {
        Op::ISub => (f.args(limit)[0], f.constant(f.args(limit)[1])?),
        Op::IAdd => (f.args(limit)[0], f.constant(f.args(limit)[1])?.wrapping_neg()),
        _ => return None,
    };
    if f.op(top) != Op::UMax || f.constant(offset).is_some() {
        return None;
    }
    let &[bytes, least] = f.args(top) else { return None };
    f.is(least, last).then_some((offset, bytes, last))
}

fn reaches(f: &mut Func, offset: V, last: u32) -> Option<V> {
    let by = f.word(last);
    if f.zeros(offset, 8) & last == last {
        return Some(f.u(Op::Or, &[offset, by]));
    }
    let fits = f.most(offset, 8).checked_add(last).is_some();
    fits.then(|| f.u(Op::IAdd, &[offset, by]))
}

fn alone(f: &mut Func) -> usize {
    let live = needed(f, &Graph::of(f).order);
    let mut uses = vec![0u32; f.insts.len()];
    for (inst, _) in f.insts.iter().zip(&live).filter(|(_, live)| **live) {
        for &a in inst.args.iter().chain(&inst.guard).filter(|a| **a != NOTHING) {
            uses[a.0 as usize] += 1;
        }
    }
    let once = |v: V| uses[v.0 as usize] == 1;
    let mut swaps = HashMap::default();
    for (k, _) in live.iter().enumerate().filter(|&(_, &live)| live) {
        let v = V(k as u32);
        let place = if let Some((offset, bytes, last)) = check(f, v) {
            let limit = f.args(v)[usize::from(f.args(v)[0] == offset)];
            (once(limit) && !f.uniform(bytes)).then_some((offset, bytes, last))
        } else {
            let of = f.args(v);
            let (last, room) = match f.op(v) {
                Op::UCmp(Cmp::Lt) => (of[0], of[1]),
                Op::UCmp(Cmp::Gt) => (of[1], of[0]),
                _ => continue,
            };
            let Some(last) = f.constant(last).filter(|_| f.op(room) == Op::ISub && once(room)) else { continue };
            let (bytes, used) = (f.args(room)[0], f.args(room)[1]);
            match (f.op(used), f.args(used)) {
                (Op::UMin, &[a, b]) if a == bytes => Some((b, bytes, last)),
                (Op::UMin, &[a, b]) if b == bytes => Some((a, bytes, last)),
                _ => None,
            }
        };
        let Some((offset, bytes, last)) = place.filter(|&(offset, ..)| f.constant(offset).is_none()) else { continue };
        if let Some(end) = reaches(f, offset, last) {
            swaps.insert(v, f.b(Op::UCmp(Cmp::Lt), &[end, bytes]));
        }
    }
    swap_values(f, &swaps);
    swaps.len()
}

pub(super) fn share(f: &mut Func, opts: &ShaderOptions) -> usize {
    let shared = share_rooms(f, opts);
    if shared != 0 {
        *f = super::pass::clean(std::mem::take(f));
    }
    if opts.target.nvidia_sm == 0 || !opts.target.tunes(BOUND_CHECKS) {
        return shared;
    }
    shared + alone(f)
}

fn share_rooms(f: &mut Func, opts: &ShaderOptions) -> usize {
    if !opts.target.nvk_ir || !opts.target.tunes(BOUND_CHECKS) {
        return 0;
    }
    let live = needed(f, &Graph::of(f).order);
    let mut places: BTreeMap<(V, V), Vec<(V, u32)>> = BTreeMap::new();
    for (k, _) in live.iter().enumerate().filter(|&(_, &live)| live) {
        let v = V(k as u32);
        if let Some((offset, bytes, last)) = check(f, v) {
            places.entry((offset, bytes)).or_default().push((v, last));
        }
    }
    let mut swaps = HashMap::default();
    for ((offset, bytes), checks) in places {
        if checks.len() < FEWEST {
            continue;
        }
        let room = after(f, bytes, offset);
        for (old, last) in checks {
            let last = f.word(last);
            swaps.insert(old, f.b(Op::UCmp(Cmp::Lt), &[last, room]));
        }
    }
    if swaps.is_empty() {
        return 0;
    }
    swap_values(f, &swaps);
    swaps.len()
}

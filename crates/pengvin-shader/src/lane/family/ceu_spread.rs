use crate::lane::maps::HashMap;

use super::super::flow::{split, swap_values};
use super::super::ir::*;
use super::super::meet::ahead;
use super::super::{Refused, refuse};
use super::ceu_copy::escapes;
use super::corpo_slots::shared;
use super::corpo_ways::Ways;
use super::{Idiom, Seen, Site, Turns, group};
use crate::spirv::{ShaderOptions, ShaderStage};

const LEAST_TURNS: u32 = 4;
const WARP: u32 = 32;

pub(super) struct Spread;

fn most_threads(opts: &ShaderOptions) -> u32 {
    if opts.target.nvidia_sm >= 89 { 256 } else { 128 }
}

struct Plan {
    size: [u32; 3],
    turns: u32,
    by: u32,
    before: At,
    header: At,
    test: At,
    out: At,
    past: bool,
    counters: Vec<(V, V, u32)>,
    stores: Vec<V>,
    wait: V,
}

fn gathers(op: Op) -> bool {
    matches!(
        op,
        Op::SharedAtomic(
            Atomic::Add | Atomic::Sub | Atomic::And | Atomic::Or | Atomic::Xor | Atomic::UMin | Atomic::UMax | Atomic::SMin | Atomic::SMax
        )
    )
}

fn alone(op: Op) -> bool {
    match op {
        Op::Sample(how) => how.gather.is_some() || !matches!(how.lod, Lod::Implicit | Lod::Bias),
        Op::QueryLod(_) => false,
        op => !op.lanes(),
    }
}

fn textures(seen: &Seen, l: &Turns) -> Option<bool> {
    let f = seen.f;
    let mut read = false;
    for &b in &l.blocks {
        for &v in f.blocks[b as usize].body.iter().filter(|v| seen.live[v.0 as usize]) {
            let op = f.op(v);
            if !alone(op) || op == Op::LoadShared || op.writes() && (!gathers(op) || seen.used(v)) {
                return None;
            }
            read |= matches!(op, Op::Sample(_) | Op::Fetch { .. } | Op::ImageRead { .. });
        }
    }
    Some(read)
}

fn plan(seen: &Seen, l: &Turns) -> Option<Plan> {
    let f = seen.f;
    let size = group(f, seen.opts);
    let threads: u32 = size.iter().product();
    let count = l.count.as_ref()?;
    let turns = count.turns.filter(|n| n.is_power_of_two() && *n >= LEAST_TURNS)?;
    let by = (most_threads(seen.opts) / threads.max(1)).min(turns);
    let (before, &[(test, out)]) = (l.before?, &l.exits[..]) else { return None };
    if by < 2 || threads < WARP || l.depth != 1 || size.iter().any(|n| !n.is_power_of_two()) || !by.is_power_of_two() {
        return None;
    }
    let mut counters = Vec::new();
    for &phi in f.blocks[l.header as usize].phis.iter().filter(|p| seen.live[p.0 as usize]) {
        let counter = l.counter(phi)?;
        counters.push((phi, counter.start, counter.step));
    }
    if textures(seen, l) != Some(true) || escapes(seen, l) {
        return None;
    }
    let ways = Ways::of(seen);
    let spot = |v: V| ways.spot(v);
    let waits: Vec<V> = seen.body().map(|(_, v)| v).filter(|&v| matches!(f.op(v), Op::Barrier | Op::Abreast)).collect();
    let after: Vec<V> = waits.iter().copied().filter(|&w| seen.graph.dominates(l.header, spot(w).0) && !l.has(spot(w).0)).collect();
    let &[wait] = &after[..] else { return None };
    let last = spot(wait);
    if !ways.follows(0, last.0) {
        return None;
    }
    let first = waits.iter().copied().filter(|&w| w != wait && seen.graph.dominates(spot(w).0, l.header)).next_back().map(spot);
    let passed = first.map(|w| ahead(f, w.0));
    let early = |(b, k): (At, usize)| match (first, &passed) {
        (Some(w), Some(passed)) => b == w.0 && k < w.1 || b != w.0 && !passed.contains(&b),
        _ => false,
    };
    let late = |(b, k): (At, usize)| b == last.0 && k > last.1 || b != last.0 && seen.graph.dominates(last.0, b);
    let mut stores = Vec::new();
    for (b, v) in seen.body().filter(|&(b, _)| !l.has(b)) {
        let op = f.op(v);
        if !alone(op) {
            return None;
        }
        if late((b, spot(v).1)) || waits.contains(&v) {
            continue;
        }
        if op == Op::StoreShared && early(spot(v)) {
            stores.push(v);
        } else if shared(op) || op.writes() {
            return None;
        }
    }
    Some(Plan { size, turns, by, before, header: l.header, test, out, past: count.past, counters, stores, wait })
}

impl Idiom for Spread {
    fn name(&self) -> &'static str {
        "a tile walked by more lanes in fewer turns"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        let gathers = |op: Op| gathers(op) || matches!(op, Op::Barrier | Op::Abreast);
        if seen.opts.stage != ShaderStage::Compute || f.paired || f.joined != 0 || seen.body().filter(|&(_, v)| gathers(f.op(v))).count() < 2 {
            return Vec::new();
        }
        let l = seen.loops().iter().find(|l| plan(seen, l).is_some());
        l.map(|l| Site { entry: l.header, ..Site::default() }).into_iter().collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, opts: &ShaderOptions) -> Result<(), Refused> {
        let plan = {
            let seen = Seen::of(f, opts);
            seen.loops().iter().find(|l| l.header == site.entry).and_then(|l| plan(&seen, l))
        };
        let Some(plan) = plan else { return refuse("a tile no longer walked in turns") };
        let threads: u32 = plan.size.iter().product();
        let lanes = if opts.wave64 { 2 * WARP } else { WARP };
        let inputs: Vec<(V, Input)> = (0..f.insts.len() as u32)
            .filter_map(|k| if let Op::Input(input) = f.op(V(k)) { Some((V(k), input)) } else { None })
            .collect();
        let index = f.u(Op::Input(Input::Index), &[]);
        let (most, high) = (f.word(threads - 1), f.word(threads.trailing_zeros()));
        let own = f.u(Op::And, &[index, most]);
        let mut map = HashMap::from_iter([(index, own)]);
        for (v, input) in inputs {
            let (from, mask) = match input {
                Input::LocalId(k) => {
                    let below: u32 = plan.size[..usize::from(k)].iter().product();
                    (below.trailing_zeros(), plan.size[usize::from(k)] - 1)
                }
                Input::LaneInWave => (0, lanes - 1),
                Input::WaveInGroup => (lanes.trailing_zeros(), threads.div_ceil(lanes) - 1),
                _ => continue,
            };
            let (from, mask) = (f.word(from), f.word(mask));
            let part = f.u(Op::Shr, &[own, from]);
            map.insert(v, f.u(Op::And, &[part, mask]));
        }
        swap_values(f, &map);
        let (zero, one) = (f.word(0), f.word(1));
        let copy = f.u(Op::Shr, &[index, high]);
        let first = f.b(Op::UCmp(Cmp::Eq), &[copy, zero]);
        for &v in &plan.stores {
            let guard = f.insts[v.0 as usize].guard.map_or(first, |on| f.and(on, first));
            f.only_where(v, Some(guard));
        }
        let each = plan.turns / plan.by;
        let (each, shift) = (f.word(each), f.word(each.trailing_zeros()));
        let turn = f.phi(plan.header, Ty::U32);
        let next = f.u(Op::IAdd, &[turn, one]);
        let args = f.blocks[plan.header as usize].preds.iter().map(|&p| if p == plan.before { zero } else { next }).collect();
        f.insts[turn.0 as usize].args = args;
        let nth = f.u(Op::Shl, &[copy, shift]);
        let nth = f.u(Op::IAdd, &[nth, turn]);
        let mut turned = HashMap::default();
        for &(phi, start, step) in &plan.counters {
            let step = f.word(step);
            let gone = f.u(Op::IMul, &[nth, step]);
            turned.insert(phi, f.u(Op::IAdd, &[start, gone]));
        }
        swap_values(f, &turned);
        let End::If(_, yes, no) = f.blocks[plan.test as usize].end else { return refuse("a walk that no longer ends") };
        let at = if plan.past { next } else { turn };
        let stays = f.b(Op::UCmp(Cmp::Lt), &[at, each]);
        let on = if yes == plan.out { f.not(stays) } else { stays };
        f.blocks[plan.test as usize].end = End::If(on, yes, no);
        let home = f.insts[plan.wait.0 as usize].home;
        let Some(k) = f.blocks[home as usize].body.iter().position(|&v| v == plan.wait) else { return refuse("a wait that is gone") };
        let rest = split(f, home, k + 1);
        f.blocks[rest as usize].apart = f.blocks[home as usize].apart.take();
        let stop = f.block();
        f.end(stop, End::Stop);
        f.end(home, End::If(first, rest, stop));
        f.size = Some([threads * plan.by, 1, 1]);
        Ok(())
    }
}

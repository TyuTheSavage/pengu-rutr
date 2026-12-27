use crate::lane::maps::{HashMap, HashSet};

use super::super::flow::{split, swap_values};
use super::super::graph::Graph;
use super::super::ir::*;
use super::super::{Refused, refuse};
use super::ceu_copy::copied;
use super::ceu_lanes::Lanes;
use super::corpo_slots::shared;
use super::corpo_ways::Ways;
use super::luz_late::beside;
use super::{Idiom, Seen, Site, group};
use crate::spirv::{ShaderOptions, ShaderStage};

const WARP: u32 = 32;
const MOST_BODY: usize = 160;

pub(super) struct Fold;

fn stop(op: Op) -> bool {
    matches!(op, Op::Barrier | Op::Abreast)
}

fn moves(op: Op) -> bool {
    let turns = matches!(
        op,
        Op::RayStart { .. } | Op::RayStep { .. } | Op::RayTake { .. } | Op::RayGet { .. } | Op::Leave | Op::Demote | Op::Meet
    );
    !beside(op) && !turns && !matches!(op, Op::SharedAtomic(_))
}

fn crosses(seen: &Seen, ways: &Ways) -> Option<bool> {
    let f = seen.f;
    let mut lanes = Lanes::of(seen, ways)?;
    let (mut writers, mut readers): (HashMap<u32, HashSet<u32>>, Vec<(u32, u32)>) = (HashMap::default(), Vec::new());
    for (_, v) in seen.body().filter(|&(_, v)| shared(f.op(v))) {
        let (on, row) = (lanes.at(v), lanes.row(f.args(v)[0]));
        for (k, (&on, told)) in on.iter().zip(row.iter()).enumerate().filter(|(_, (on, _))| **on) {
            let (Some(at), k) = ((*told).filter(|_| on), k as u32) else { return None };
            if f.op(v) == Op::LoadShared {
                readers.push((at, k));
            } else {
                writers.entry(at).or_default().insert(k);
            }
        }
    }
    let far = |&(at, k): &(u32, u32)| writers.get(&at).is_some_and(|own| own.iter().any(|&by| by / WARP != k / WARP));
    Some(readers.iter().any(far))
}

fn waits(seen: &Seen) -> Option<Vec<V>> {
    let f = seen.f;
    let threads = group(f, seen.opts);
    let small = threads.iter().product::<u32>() == 2 * WARP && threads.iter().all(|n| n.is_power_of_two());
    if seen.opts.stage != ShaderStage::Compute || !small || f.paired || !seen.loops().is_empty() || f.joined != 0 {
        return None;
    }
    let body: Vec<V> = seen.body().map(|(_, v)| v).collect();
    let bits = |k: usize| f.insts[k].op == Op::LaneBit && !f.insts[k].args.iter().all(|&a| f.constant(a).is_some());
    if body.len() > MOST_BODY || !body.iter().all(|&v| moves(f.op(v))) || (0..f.insts.len()).any(|k| seen.live[k] && bits(k)) {
        return None;
    }
    let ways = Ways::of(seen);
    let list: Vec<V> = body.into_iter().filter(|&v| stop(f.op(v))).collect();
    let whole = list.iter().all(|&w| ways.follows(0, ways.spot(w).0));
    (!list.is_empty() && whole && crosses(seen, &ways) == Some(true)).then_some(list)
}

fn seated(f: &mut Func, input: Input, own: V, high: bool, size: [u32; 3], wide: bool) -> Option<V> {
    let mut field = |from: u32, count: u32| {
        let (from, mask) = (f.word(from), f.word(count - 1));
        let part = f.u(Op::Shr, &[own, from]);
        f.u(Op::And, &[part, mask])
    };
    Some(match input {
        Input::Index => own,
        Input::LocalId(k) => {
            let below: u32 = size[..usize::from(k)].iter().product();
            field(below.trailing_zeros(), size[usize::from(k)])
        }
        Input::LaneInWave if wide => own,
        Input::LaneInWave => field(0, WARP),
        Input::WaveInGroup => f.word(u32::from(high && !wide)),
        Input::Upper => f.yes(high && wide),
        _ => return None,
    })
}

impl Idiom for Fold {
    fn name(&self) -> &'static str {
        "a group of two warps done by one"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        waits(seen).map(|values| Site { values, ..Site::default() }).into_iter().collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, opts: &ShaderOptions) -> Result<(), Refused> {
        let (size, wide) = (group(f, opts), opts.wave64);
        let index = f.u(Op::Input(Input::Index), &[]);
        let half = f.word(WARP);
        let far = f.u(Op::Or, &[index, half]);
        let (mut low, mut high) = (HashMap::default(), HashMap::from_iter([(index, far)]));
        for k in 0..f.insts.len() as u32 {
            let v = V(k);
            match f.op(v) {
                Op::Input(input) if input != Input::Index => {
                    if let Some(own) = seated(f, input, index, false, size, wide) {
                        low.insert(v, own);
                    }
                    if let Some(own) = seated(f, input, far, true, size, wide) {
                        high.insert(v, own);
                    }
                }
                Op::LaneBit => {
                    let of = Args::from_slice(f.args(v));
                    let (one, zero) = (f.word(1), f.word(0));
                    let mut told = |word: V| {
                        let bit = f.u(Op::Shr, &[word, index]);
                        let bit = f.u(Op::And, &[bit, one]);
                        f.b(Op::UCmp(Cmp::Ne), &[bit, zero])
                    };
                    let (first, second) = (told(of[0]), told(of[of.len() - 1]));
                    low.insert(v, first);
                    high.insert(v, second);
                }
                _ => {}
            }
        }
        let mut starts = vec![0];
        for &wait in &site.values {
            let home = f.insts[wait.0 as usize].home;
            let Some(k) = f.blocks[home as usize].body.iter().position(|&v| v == wait) else { return refuse("a wait that is gone") };
            let rest = split(f, home, k);
            f.blocks[rest as usize].apart = f.blocks[home as usize].apart;
            f.end(home, End::Jump(rest));
            starts.push(rest);
        }
        let last = f.block();
        let g = Graph::of(f);
        for &b in &g.order {
            if f.blocks[b as usize].end == End::Stop {
                f.end(b, End::Jump(last));
            }
        }
        f.end(last, End::Stop);
        starts.push(last);
        for step in starts.windows(2) {
            let (from, to) = (step[0], step[1]);
            let mut inside = HashSet::default();
            let mut stack = vec![from];
            while let Some(b) = stack.pop() {
                if b != to && inside.insert(b) {
                    stack.extend(successors(f.blocks[b as usize].end));
                }
            }
            let order: Vec<At> = Graph::of(f).order.into_iter().filter(|b| inside.contains(b)).collect();
            if order.first() != Some(&from) || !f.blocks[from as usize].phis.is_empty() || !f.blocks[to as usize].phis.is_empty() {
                return refuse("a step of the group entered in two places");
            }
            let leave = HashMap::from_iter([(to, to)]);
            let made = copied(f, &order, &leave, &[], high, |f, v, _| stop(f.op(v)).then_some(v))?;
            let again = made.blocks[&from];
            let own: Vec<At> = f.blocks[to as usize].preds.iter().copied().filter(|p| inside.contains(p)).collect();
            f.blocks[to as usize].preds.retain(|p| !inside.contains(p));
            for p in own {
                f.end(p, End::Jump(again));
            }
            high = made.values;
        }
        swap_values(f, &low);
        f.paired = false;
        f.size = Some([WARP, 1, 1]);
        Ok(())
    }
}

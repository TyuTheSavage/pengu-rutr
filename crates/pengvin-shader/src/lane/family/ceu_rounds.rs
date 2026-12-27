use crate::lane::maps::{HashMap, HashSet};

use super::super::flow::drop_pred;
use super::super::ir::*;
use super::super::pass::{Among, Facts};
use super::super::{Refused, refuse};
use super::ceu_copy::{copied, escapes};
use super::corpo_ways::Ways;
use super::luz_scans::instead;
use super::{Idiom, Seen, Site, Turns, straight};
use crate::spirv::{ShaderOptions, ShaderStage};

const DEEP: u32 = 32;

pub(super) struct Rounds;

struct Plan {
    header: At,
    latch: At,
    test: At,
    out: At,
    blocks: Vec<At>,
    rest: V,
    elections: Vec<V>,
}

struct Round<'s, 'a> {
    seen: &'s Seen<'a>,
    l: &'s Turns,
    first: V,
    key: V,
    rest: V,
    latch: usize,
    still: bool,
    same: bool,
    edges: HashSet<(At, At)>,
}

fn matching(atomic: Atomic) -> Option<Reduce> {
    Some(match atomic {
        Atomic::Add => Reduce::Add,
        Atomic::And => Reduce::And,
        Atomic::Or => Reduce::Or,
        Atomic::Xor => Reduce::Xor,
        Atomic::UMin => Reduce::UMin,
        Atomic::UMax => Reduce::UMax,
        Atomic::SMin => Reduce::SMin,
        Atomic::SMax => Reduce::SMax,
        _ => return None,
    })
}

fn masked(f: &Func, v: V) -> V {
    if f.op(v) == Op::And && f.is(f.args(v)[1], 31) { f.args(v)[0] } else { v }
}

fn lane(f: &Func, v: V) -> bool {
    let own = masked(f, v);
    f.op(own) == Op::Input(Input::LaneInWave) || own != v && f.op(own) == Op::Input(Input::Index)
}

fn elected(f: &Func, c: V) -> Option<V> {
    let of = f.args(c);
    let least = match f.op(c) {
        Op::LaneBit if of.len() == 1 && f.op(of[0]) == Op::Shl && f.is(f.args(of[0])[0], 1) => masked(f, f.args(of[0])[1]),
        Op::UCmp(Cmp::Eq) if lane(f, of[0]) => of[1],
        Op::UCmp(Cmp::Eq) if lane(f, of[1]) => of[0],
        _ => return None,
    };
    (f.op(least) == Op::Reduce(Reduce::UMin) && lane(f, f.args(least)[0])).then_some(least)
}

fn alike(f: &Func, c: V, first: V, key: V) -> Option<bool> {
    let of = f.args(c);
    let pair = of.len() == 2 && (of[0] == first && of[1] == key || of[0] == key && of[1] == first);
    match f.op(c) {
        Op::UCmp(Cmp::Eq) | Op::SCmp(Cmp::Eq) if pair => Some(true),
        Op::UCmp(Cmp::Ne) | Op::SCmp(Cmp::Ne) if pair => Some(false),
        _ => None,
    }
}

impl Round<'_, '_> {
    fn told(&self, v: V, depth: u32) -> Option<bool> {
        let f = self.seen.f;
        if let Some(bits) = f.constant(v) {
            return Some(bits != 0);
        }
        if let Some(same) = alike(f, v, self.first, self.key) {
            return Some(same == self.same);
        }
        if depth == 0 || f.ty(v) != Ty::Bool {
            return None;
        }
        let of = f.args(v);
        let next = |k: usize| self.told(of[k], depth - 1);
        match f.op(v) {
            Op::BNot => next(0).map(|on| !on),
            Op::BAnd => match (next(0), next(1)) {
                (Some(false), _) | (_, Some(false)) => Some(false),
                (Some(true), Some(true)) => Some(true),
                _ => None,
            },
            Op::BOr => match (next(0), next(1)) {
                (Some(true), _) | (_, Some(true)) => Some(true),
                (Some(false), Some(false)) => Some(false),
                _ => None,
            },
            Op::Phi => {
                let home = f.insts[v.0 as usize].home;
                if home == self.l.header {
                    return (of[self.latch] == self.rest).then_some(self.still);
                }
                if !self.l.has(home) {
                    return None;
                }
                let mut held = None;
                for (&p, &a) in f.blocks[home as usize].preds.iter().zip(of) {
                    if !self.edges.contains(&(p, home)) || f.undefined(a) {
                        continue;
                    }
                    let own = self.told(a, depth - 1)?;
                    if held.is_some_and(|held| held != own) {
                        return None;
                    }
                    held = Some(own);
                }
                held
            }
            _ => None,
        }
    }

    fn ends(mut self) -> Option<bool> {
        let f = self.seen.f;
        for &b in &self.l.blocks {
            if b != self.l.header && !f.blocks[b as usize].preds.iter().any(|&p| self.edges.contains(&(p, b))) {
                continue;
            }
            let ways = match f.blocks[b as usize].end {
                End::If(c, yes, no) => match self.told(c, DEEP) {
                    Some(on) => vec![if on { yes } else { no }],
                    None => vec![yes, no],
                },
                end => successors(end).to_vec(),
            };
            self.edges.extend(ways.into_iter().map(|to| (b, to)));
        }
        self.told(self.rest, DEEP)
    }
}

fn level(seen: &Seen, l: &Turns, first: V, v: V, depth: u32) -> bool {
    let f = seen.f;
    if v == first || f.constant(v).is_some() || l.holds(seen, v) && seen.even(v, Among::Wave) {
        return true;
    }
    let inst = &f.insts[v.0 as usize];
    let loose = inst.home == NOWHERE || inst.op.fixed_read() && inst.guard.is_none();
    depth != 0 && loose && !inst.args.is_empty() && inst.args.iter().all(|&a| level(seen, l, first, a, depth - 1))
}

fn plan(seen: &Seen, l: &Turns) -> Option<Plan> {
    let f = seen.f;
    let (&[(test, out)], &[latch], before) = (&l.exits[..], &l.latches[..], l.before?) else { return None };
    let End::If(c, yes, no) = f.blocks[test as usize].end else { return None };
    let (any, on) = straight(f, c);
    let back = if yes == out { no } else { yes };
    let empty = |b: At| f.blocks[b as usize].body.iter().all(|v| !seen.live[v.0 as usize]) && f.blocks[b as usize].preds == [test];
    if f.op(any) != Op::AnyLane || (yes == back) != on || back != l.header && !(back == latch && empty(back)) || escapes(seen, l) {
        return None;
    }
    let rest = f.args(any)[0];
    let header = &f.blocks[l.header as usize];
    let from = |b: At| header.preds.iter().position(|&p| p == b);
    let (entry, back) = (from(before)?, from(latch)?);
    let live: Vec<V> = header.phis.iter().copied().filter(|p| seen.live[p.0 as usize]).collect();
    if header.preds.len() != 2 || live.is_empty() || !live.iter().all(|&p| f.args(p)[back] == rest) {
        return None;
    }
    if !live.iter().any(|&p| f.is(f.args(p)[entry], 1)) || !live.iter().all(|&p| f.is(f.args(p)[entry], 1) || f.undefined(f.args(p)[entry])) {
        return None;
    }
    let body: Vec<V> = l.blocks.iter().flat_map(|&b| f.blocks[b as usize].body.iter().copied()).filter(|v| seen.live[v.0 as usize]).collect();
    let firsts: Vec<V> = body.iter().copied().filter(|&v| f.op(v) == Op::First).collect();
    let &[first] = &firsts[..] else { return None };
    let key = f.args(first)[0];
    if !l.holds(seen, key) {
        return None;
    }
    let ended = |still: bool, same: bool| {
        let round = Round { seen, l, first, key, rest, latch: back, still, same, edges: HashSet::default() };
        round.ends()
    };
    if ended(true, true) != Some(false) || ended(true, false) != Some(true) || ended(false, true) != Some(false) || ended(false, false) != Some(false) {
        return None;
    }
    let ways = Ways::of(seen);
    let among = |facts: &Facts| facts.iter().any(|(&c, &on)| alike(f, c, first, key) == Some(on));
    let asks: Facts = ways.at(first);
    if !asks.iter().all(|(&c, &on)| f.op(c) == Op::Phi && on && live.contains(&c) || level(seen, l, first, c, DEEP) && l.holds(seen, c)) {
        return None;
    }
    let mut elections: Vec<V> = Vec::new();
    let mut summed = false;
    for &v in &body {
        let inst = &f.insts[v.0 as usize];
        match inst.op {
            Op::First | Op::Reduce(_) => {}
            Op::AnyLane if v == any => {}
            op if op.fixed_read() => {}
            Op::BufferAtomic(kind) => {
                let sum = f.args(v)[2];
                let facts = ways.at(v);
                if seen.used(v) || matching(kind).map(Op::Reduce) != Some(f.op(sum)) || !among(&facts) {
                    return None;
                }
                let own = ways.at(sum);
                if !among(&own) || !own.iter().all(|(c, on)| facts.get(c) == Some(on)) {
                    return None;
                }
                let mut spoken = false;
                for (&c, &on) in facts.iter().filter(|(c, _)| !own.contains_key(*c)) {
                    if let Some(least) = elected(f, c).filter(|_| on) {
                        if ways.at(least) != own {
                            return None;
                        }
                        spoken = true;
                        elections.push(c);
                    } else if !level(seen, l, first, c, DEEP) {
                        return None;
                    }
                }
                if !spoken || !f.args(v)[..2].iter().all(|&a| level(seen, l, first, a, DEEP)) {
                    return None;
                }
                summed = true;
            }
            _ => return None,
        }
    }
    let known: HashSet<V> = elections.iter().copied().collect();
    let sums: HashSet<V> = body.iter().copied().filter(|&v| matches!(f.op(v), Op::Reduce(_))).collect();
    let loose = sums.iter().any(|&r| {
        seen.uses(r).values.iter().any(|&u| !matches!(f.op(u), Op::BufferAtomic(_)) && !leads(seen, u, &known)) || !seen.uses(r).ends.is_empty()
    });
    elections.sort_unstable();
    elections.dedup();
    (summed && !loose).then(|| Plan { header: l.header, latch, test, out, blocks: l.blocks.clone(), rest, elections })
}

fn leads(seen: &Seen, v: V, to: &HashSet<V>) -> bool {
    if to.contains(&v) {
        return true;
    }
    let uses = seen.uses(v);
    seen.f.insts[v.0 as usize].home == NOWHERE && uses.ends.is_empty() && !uses.values.is_empty() && uses.values.iter().all(|&u| leads(seen, u, to))
}

impl Idiom for Rounds {
    fn name(&self) -> &'static str {
        "lanes sorted into classes for one round only"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        let sorts = seen.opts.stage == ShaderStage::Compute && !f.paired && seen.body().any(|(_, v)| f.op(v) == Op::First);
        if !sorts {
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
        let Some(plan) = plan else { return refuse("classes no longer taken in rounds") };
        let mut values = HashMap::default();
        for p in f.blocks[plan.header as usize].phis.clone() {
            values.insert(p, plan.rest);
        }
        for &c in &plan.elections {
            let yes = f.yes(true);
            values.insert(c, yes);
        }
        let Some(k) = f.blocks[plan.out as usize].preds.iter().position(|&p| p == plan.test) else { return refuse("rounds left another way") };
        let leave = HashMap::from_iter([(plan.header, plan.out), (plan.out, plan.out)]);
        let known = f.blocks[plan.out as usize].preds.len();
        let made = copied(f, &plan.blocks, &leave, &[], values, |f, v, args| {
            matches!(f.op(v), Op::First | Op::Reduce(_) | Op::AnyLane).then(|| args[0])
        })?;
        let more = f.blocks[plan.out as usize].preds.len() - known;
        for p in f.blocks[plan.out as usize].phis.clone() {
            let own = f.args(p)[k];
            f.insts[p.0 as usize].args.extend(std::iter::repeat_n(own, more));
        }
        let entry = made.blocks[&plan.header];
        instead(f, plan.latch, plan.header, entry);
        drop_pred(f, plan.header, plan.latch);
        f.blocks[entry as usize].preds.push(plan.latch);
        Ok(())
    }
}

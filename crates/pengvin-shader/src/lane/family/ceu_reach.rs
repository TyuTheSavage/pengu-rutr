use crate::lane::maps::{HashMap, HashSet};

use super::super::ir::*;
use super::super::pass::Among;
use super::ceu_lanes::Lanes;
use super::corpo_slots::shared;
use super::{Seen, Sum, Turns, straight};

const UNKNOWN: u32 = u32::MAX;

pub(super) struct Reach<'l, 's, 'a> {
    pub lanes: &'l mut Lanes<'s, 'a>,
    known: HashMap<V, u32>,
    open: HashSet<V>,
}

struct Test {
    past: bool,
    cmp: Cmp,
    limit: V,
}

pub(super) fn words(f: &Func, at: V) -> Sum {
    let at = if f.op(at) == Op::UMin && f.constant(f.args(at)[1]).is_some() { f.args(at)[0] } else { at };
    if f.op(at) == Op::Shr && f.is(f.args(at)[1], 2) {
        let sum = Sum::of(f, f.args(at)[0]);
        if sum.fixed.is_multiple_of(4) && sum.terms.iter().all(|term| term.1.is_multiple_of(4)) {
            return Sum { terms: sum.terms.iter().map(|&(v, by)| (v, by / 4)).collect(), fixed: sum.fixed / 4 };
        }
    }
    Sum::of(f, at)
}

fn tests(seen: &Seen, l: &Turns, phi: V, step: u32) -> Vec<Test> {
    let f = seen.f;
    let mut out = Vec::new();
    for &(test, _) in &l.exits {
        let End::If(c, yes, no) = f.blocks[test as usize].end else { continue };
        let (c, on) = straight(f, c);
        let (Op::UCmp(cmp) | Op::SCmp(cmp)) = f.op(c) else { continue };
        if !l.once(seen, test) || l.has(yes) == l.has(no) {
            continue;
        }
        let cmp = if l.has(if on { yes } else { no }) { cmp } else { cmp.inverse() };
        let of = f.args(c);
        for (moving, limit, cmp) in [(of[0], of[1], cmp), (of[1], of[0], cmp.swapped())] {
            let sum = Sum::of(f, moving);
            let past = sum.fixed == step;
            if sum.only() == Some((phi, 1)) && (past || sum.fixed == 0) && l.holds(seen, limit) {
                out.push(Test { past, cmp, limit });
            }
        }
    }
    out
}

impl<'l, 's, 'a> Reach<'l, 's, 'a> {
    pub fn of(lanes: &'l mut Lanes<'s, 'a>) -> Self {
        Self { lanes, known: HashMap::default(), open: HashSet::default() }
    }

    pub fn most(&mut self, v: V) -> u32 {
        if let Some(&most) = self.known.get(&v) {
            return most;
        }
        if !self.open.insert(v) {
            return UNKNOWN;
        }
        let most = self.found(v);
        self.open.remove(&v);
        if most != UNKNOWN || self.open.is_empty() {
            self.known.insert(v, most);
        }
        most
    }

    fn found(&mut self, v: V) -> u32 {
        let f = self.lanes.seen.f;
        if let Some(bits) = f.constant(v) {
            return bits;
        }
        let row = self.lanes.row(v);
        if row.iter().all(Option::is_some) {
            return row.iter().flatten().copied().max().unwrap_or(UNKNOWN);
        }
        let of = f.args(v);
        let own = match f.op(v) {
            Op::Phi => self.turning(v),
            Op::LoadShared => self.counted(v),
            Op::And | Op::UMin => self.most(of[0]).min(self.most(of[1])),
            Op::Or | Op::Xor => match self.most(of[0]) | self.most(of[1]) {
                0 => 0,
                all => UNKNOWN >> all.leading_zeros(),
            },
            Op::Shr => self.most(of[0]) >> f.constant(of[1]).map_or(0, |n| n & 31),
            Op::Shl => match f.constant(of[1]) {
                Some(n) if n < 32 => self.most(of[0]).checked_mul(1 << n).unwrap_or(UNKNOWN),
                _ => UNKNOWN,
            },
            Op::IAdd => self.most(of[0]).checked_add(self.most(of[1])).unwrap_or(UNKNOWN),
            Op::IMul => self.most(of[0]).checked_mul(self.most(of[1])).unwrap_or(UNKNOWN),
            Op::UMax => self.most(of[0]).max(self.most(of[1])),
            Op::Select => self.most(of[1]).max(self.most(of[2])),
            Op::Reduce(Reduce::Add) => self.most(of[0]).checked_mul(self.lanes.seen.lanes()).unwrap_or(UNKNOWN),
            Op::Reduce(Reduce::UMax | Reduce::UMin) | Op::First | Op::ReadLane => self.most(of[0]),
            _ => UNKNOWN,
        };
        own.min(f.most(v, 4))
    }

    fn turning(&mut self, phi: V) -> u32 {
        let seen = self.lanes.seen;
        let f = seen.f;
        let home = f.insts[phi.0 as usize].home;
        let Some(l) = seen.loops().iter().find(|l| l.header == home) else {
            let args = Args::from_slice(f.args(phi));
            return args.into_iter().map(|a| self.most(a)).max().unwrap_or(UNKNOWN);
        };
        if let Some(counter) = l.counter(phi) {
            let (start, step) = (self.most(counter.start), counter.step);
            return self.last(l, phi, counter.start, start, step);
        }
        self.gathered(l, phi)
    }

    fn last(&mut self, l: &Turns, phi: V, start: V, first: u32, step: u32) -> u32 {
        let seen = self.lanes.seen;
        let half = i32::MAX as u32;
        if first > half || step == 0 || step > half {
            return UNKNOWN;
        }
        let mut most = UNKNOWN;
        for test in tests(seen, l, phi, step) {
            let end = match test.cmp {
                Cmp::Lt => self.most(test.limit).saturating_sub(1),
                Cmp::Le => self.most(test.limit),
                Cmp::Ne if test.past && step == 1 && seen.f.is(start, 0) && self.never_zero(l, test.limit) => {
                    let limit = if l.exits.len() == 1 { self.ending(test.limit) } else { self.most(test.limit) };
                    limit.saturating_sub(1)
                }
                _ => continue,
            };
            let end = if test.past { end } else { end.saturating_add(step) };
            let mut end = end.max(first);
            if seen.f.constant(start).is_some() {
                end = first + (end - first) / step * step;
            }
            if end.checked_add(step).is_some_and(|far| far <= half) {
                most = most.min(end);
            }
        }
        most
    }

    fn never_zero(&mut self, l: &Turns, limit: V) -> bool {
        let f = self.lanes.seen.f;
        let Some(before) = l.before else { return false };
        f.constant(limit).is_some_and(|k| k != 0)
            || self.lanes.ways.known(before).iter().any(|(&c, &on)| {
                let told = match f.op(c) {
                    Op::UCmp(Cmp::Ne) => on,
                    Op::UCmp(Cmp::Eq) => !on,
                    _ => false,
                };
                told && f.args(c)[0] == limit && f.is(f.args(c)[1], 0)
            })
    }

    fn ending(&mut self, limit: V) -> u32 {
        let f = self.lanes.seen.f;
        let of = f.args(limit);
        match f.op(limit) {
            Op::Select => self.ending(of[1]).max(self.ending(of[2])),
            Op::IAdd if f.constant(of[1]).is_some_and(|k| k > i32::MAX as u32) => self.most(of[0]),
            _ => self.most(limit),
        }
    }

    pub fn turns(&mut self, l: &Turns) -> u32 {
        let counters = l.counters.clone();
        let mut fewest = UNKNOWN;
        for counter in counters {
            let start = self.most(counter.start);
            let last = self.last(l, counter.phi, counter.start, start, counter.step);
            if last != UNKNOWN {
                fewest = fewest.min(last / counter.step + 1);
            }
        }
        fewest
    }

    fn gathered(&mut self, l: &Turns, phi: V) -> u32 {
        let seen = self.lanes.seen;
        let f = seen.f;
        let preds = &f.blocks[l.header as usize].preds;
        let (mut first, mut more) = (0, 0);
        for (&from, &a) in preds.iter().zip(f.args(phi)) {
            if l.has(from) {
                match added(f, l, phi, a, 16) {
                    Some(by) => more = more.max(by),
                    None => return UNKNOWN,
                }
            } else if seen.graph.reached(from) {
                first = first.max(self.most(a));
            }
        }
        if more == 0 {
            return first;
        }
        let turns = self.turns(l);
        (turns - 1).checked_mul(more).and_then(|all| all.checked_add(first)).unwrap_or(UNKNOWN)
    }

    fn counted(&mut self, load: V) -> u32 {
        let seen = self.lanes.seen;
        let f = seen.f;
        let place = words(f, f.args(load)[0]);
        if !place.terms.is_empty() {
            return UNKNOWN;
        }
        let writes: Vec<(At, V)> = seen.body().filter(|&(_, v)| shared(f.op(v)) && f.op(v) != Op::LoadShared).collect();
        let (mut held, mut more, mut set) = (0u32, 0u32, false);
        for (b, w) in writes {
            let Some((lo, hi)) = self.span(w) else { return UNKNOWN };
            if place.fixed < lo || hi < place.fixed {
                continue;
            }
            if lo != hi {
                return UNKNOWN;
            }
            let value = self.most(f.args(w)[1]);
            set |= f.op(w) == Op::StoreShared;
            match f.op(w) {
                Op::StoreShared | Op::SharedAtomic(Atomic::UMax | Atomic::UMin) => held = held.max(value),
                Op::SharedAtomic(Atomic::Add) if !seen.loops().iter().any(|l| l.has(b)) => {
                    let threads = self.lanes.threads;
                    let count = if self.elected(w) { threads.div_ceil(seen.lanes()) } else { threads };
                    match value.checked_mul(count).and_then(|all| all.checked_add(more)) {
                        Some(all) => more = all,
                        None => return UNKNOWN,
                    }
                }
                _ => return UNKNOWN,
            }
        }
        held.checked_add(more).filter(|_| set).unwrap_or(UNKNOWN)
    }

    fn elected(&mut self, v: V) -> bool {
        let seen = self.lanes.seen;
        let f = seen.f;
        self.lanes.ways.at(v).iter().any(|(&c, &on)| {
            let &[word, ..] = f.args(c) else { return false };
            on && f.op(c) == Op::LaneBit
                && f.args(c).get(1).is_none_or(|&rest| f.is(rest, 0))
                && f.op(word) == Op::Shl
                && f.is(f.args(word)[0], 1)
                && seen.even(f.args(word)[1], Among::Wave)
        })
    }

    pub fn span(&mut self, by: V) -> Option<(u32, u32)> {
        let f = self.lanes.seen.f;
        let sum = words(f, f.args(by)[0]);
        let on = self.lanes.at(by);
        let mut own = vec![sum.fixed; on.len()];
        let (mut wide, mut most) = (Vec::new(), 0u32);
        for &(v, times) in &sum.terms {
            match self.lanes.told(v, &on) {
                Some(row) => {
                    for (all, told) in own.iter_mut().zip(&row) {
                        *all = all.wrapping_add(told.unwrap_or(0).wrapping_mul(times));
                    }
                }
                None => wide.push((v, times)),
            }
        }
        for (v, times) in wide {
            most = most.checked_add(self.most(v).checked_mul(times)?)?;
        }
        let some = || own.iter().zip(&on).filter(|&(_, &on)| on).map(|(&all, _)| all);
        let (lo, hi) = (some().min()?, some().max()?);
        Some((lo, hi.checked_add(most)?))
    }
}

fn added(f: &Func, l: &Turns, phi: V, v: V, depth: u32) -> Option<u32> {
    if v == phi {
        return Some(0);
    }
    if depth == 0 {
        return None;
    }
    let of = f.args(v);
    let inst = &f.insts[v.0 as usize];
    match inst.op {
        Op::IAdd => {
            let by = f.constant(of[1]).filter(|&k| k <= i32::MAX as u32)?;
            added(f, l, phi, of[0], depth - 1)?.checked_add(by)
        }
        Op::Select => Some(added(f, l, phi, of[1], depth - 1)?.max(added(f, l, phi, of[2], depth - 1)?)),
        Op::Phi if l.has(inst.home) && inst.home != l.header => {
            of.iter().try_fold(0, |most: u32, &a| Some(most.max(added(f, l, phi, a, depth - 1)?)))
        }
        _ => None,
    }
}

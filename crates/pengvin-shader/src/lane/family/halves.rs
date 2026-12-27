use std::collections::BTreeSet;
use crate::lane::maps::{HashMap, HashSet};

use super::super::flow::swap_values;
use super::super::ir::*;
use super::super::pass::{Among, Facts, learn};
use super::super::{Refused, collectives, meet, refuse};
use super::corpo_ways::{fails, holds};
use super::idle::idles;
use super::{Does, Idiom, Place, Seen, Site, Sum};
use crate::spirv::{ShaderOptions, ShaderStage};

const MOST_VOTES: usize = 160;
const MOST_PASSES: usize = 6;

pub(super) struct Halves;
pub(super) struct Alone;

pub(super) fn asks(op: Op) -> bool {
    matches!(op, Op::AnyLane | Op::MaskWord(_) | Op::First | Op::ReadLane | Op::Reduce(_) | Op::Prefix)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Keep {
    pub on: Option<V>,
    pub scene: At,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Ask {
    Vote(V),
    Count(Keep),
    Lead(Keep),
    Rank(Keep),
    Taken(Keep),
    Union,
}

fn scenes(seen: &Seen) -> Vec<At> {
    let (f, g) = (seen.f, &seen.graph);
    let mut out: Vec<At> = (0..f.blocks.len() as At).collect();
    let split = |b: At| matches!(f.blocks[b as usize].end, End::If(c, yes, no) if yes != no && !seen.even(c, Among::Wave));
    let past = |start: At, to: At| {
        let mut from = start;
        while from != to {
            if from as usize >= f.blocks.len() {
                return false;
            }
            from = seen.after(from);
        }
        let around = |h: At| seen.loops().iter().any(|l| l.header == h && l.has(start) && l.has(to));
        let mut stack = vec![start];
        let mut known = HashSet::default();
        while let Some(x) = stack.pop() {
            if x == to || !known.insert(x) {
                continue;
            }
            for next in successors(f.blocks[x as usize].end) {
                if g.dominates(next, x) && around(next) {
                    return false;
                }
                stack.push(next);
            }
        }
        true
    };
    let level = |b: At, top: At| {
        if split(top) {
            return false;
        }
        let mut stack = f.blocks[b as usize].preds.clone();
        let mut known = HashSet::default();
        while let Some(x) = stack.pop() {
            if !g.reached(x) || !known.insert(x) || x == top {
                continue;
            }
            if split(x) {
                return false;
            }
            stack.extend(f.blocks[x as usize].preds.iter().copied());
        }
        true
    };
    for &b in g.order.iter().skip(1) {
        let top = g.idom[b as usize];
        if seen.loops().iter().any(|l| l.header == b) {
            continue;
        }
        let left = seen.loops().iter().filter(|l| l.has(top) && !l.has(b)).min_by_key(|l| l.depth);
        match left {
            Some(l) => {
                if let Some(before) = l.before
                    && past(l.header, b)
                {
                    out[b as usize] = out[before as usize];
                }
            }
            None if past(top, b) || level(b, top) => out[b as usize] = out[top as usize],
            None => {}
        }
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Share {
    by: Option<V>,
    times: u32,
}

fn share(seen: &Seen, v: V, on: V) -> Option<Share> {
    if v == on {
        return Some(Share { by: None, times: 1 });
    }
    let f = seen.f;
    let of = f.args(v);
    match f.op(v) {
        Op::Shl => {
            let part = share(seen, of[0], on)?;
            let n = f.constant(of[1]).filter(|&n| n < 32)?;
            Some(Share { times: part.times.checked_mul(1 << n)?, ..part })
        }
        Op::IMul => [(of[0], of[1]), (of[1], of[0])].into_iter().find_map(|(x, k)| {
            let part = share(seen, x, on)?;
            match f.constant(k) {
                Some(k) => Some(Share { times: part.times.checked_mul(k)?, ..part }),
                None if part.by.is_none() && seen.even(k, Among::Wave) => Some(Share { by: Some(k), ..part }),
                None => None,
            }
        }),
        _ => None,
    }
}

pub(super) struct Proof<'s, 'a> {
    pub seen: &'s Seen<'a>,
    pub asked: HashMap<V, Ask>,
    pub whole: bool,
}

impl Proof<'_, '_> {
    fn lead(&self, v: V) -> Option<Keep> {
        if let Some(&Ask::Lead(keep)) = self.asked.get(&v) { Some(keep) } else { None }
    }

    fn rank(&self, v: V) -> Option<Keep> {
        if let Some(&Ask::Rank(keep)) = self.asked.get(&v) { Some(keep) } else { None }
    }

    fn elects(&self, c: V) -> Option<Keep> {
        let f = self.seen.f;
        let of = f.args(c);
        let lane = |v: V| f.op(v) == Op::Input(Input::LaneInWave);
        match f.op(c) {
            Op::UCmp(Cmp::Eq) if lane(of[0]) => self.lead(of[1]),
            Op::UCmp(Cmp::Eq) if lane(of[1]) => self.lead(of[0]),
            Op::UCmp(Cmp::Eq) if f.is(of[1], 0) => self.rank(of[0]),
            Op::LaneBit if of.len() == 2 => {
                if f.op(of[0]) != Op::Low64 || f.op(of[1]) != Op::High64 || f.args(of[0]) != f.args(of[1]) {
                    return None;
                }
                let bit = f.args(of[0])[0];
                if f.op(bit) != Op::Shl64 {
                    return None;
                }
                let &[one, n] = f.args(bit) else { return None };
                if f.op(one) != Op::Join64 || !f.is(f.args(one)[0], 1) || !f.is(f.args(one)[1], 0) {
                    return None;
                }
                let n = if f.op(n) == Op::And && f.is(f.args(n)[1], 63) { f.args(n)[0] } else { n };
                self.lead(n)
            }
            _ => None,
        }
    }

    fn parts(&self, c: V) -> Vec<V> {
        let f = self.seen.f;
        let mut out = Vec::new();
        let mut stack = vec![c];
        while let Some(c) = stack.pop() {
            if f.op(c) == Op::BAnd { stack.extend(f.args(c).iter().copied()) } else { out.push(c) }
        }
        out
    }

    pub fn sole(&self, c: V) -> Option<Keep> {
        let f = self.seen.f;
        let parts = self.parts(c);
        let keep = parts.iter().find_map(|&part| self.elects(part))?;
        let own = keep.on.map_or_else(Vec::new, |on| self.parts(on));
        let fair = |&part: &V| self.elects(part) == Some(keep) || own.contains(&part) || self.seen.even(part, Among::Wave);
        let ranked = parts.iter().any(|&part| self.elects(part).is_some() && (f.op(part) == Op::LaneBit || self.rank(f.args(part)[0]).is_some()));
        let sure = !ranked || own.iter().all(|part| parts.contains(part));
        (parts.iter().all(fair) && sure).then_some(keep)
    }

    pub fn origin(&self, v: V, keep: Keep, depth: u32) -> Option<V> {
        let f = self.seen.f;
        let of = f.args(v);
        if depth == 0 {
            return None;
        }
        match f.op(v) {
            op if adds(op) => Some(v),
            Op::Bits => self.origin(of[0], keep, depth - 1),
            Op::Select => {
                let taken = self.sole(of[0]) == Some(keep) || self.seen.even(of[0], Among::Wave) && f.is(of[2], 0);
                if taken { self.origin(of[1], keep, depth - 1) } else { None }
            }
            Op::Phi => {
                let home = f.insts[v.0 as usize].home;
                let top = self.seen.graph.idom[home as usize];
                let End::If(c, yes, no) = f.blocks[top as usize].end else { return None };
                let (c, on) = super::straight(f, c);
                if self.sole(c) != Some(keep) || self.seen.after(top) != home {
                    return None;
                }
                let start = if on { yes } else { no };
                let mut found = None;
                for (&p, &a) in f.blocks[home as usize].preds.iter().zip(of) {
                    if p != top && self.seen.graph.dominates(start, p) {
                        let from = self.origin(a, keep, depth - 1)?;
                        if found.is_some_and(|held| held != from) {
                            return None;
                        }
                        found = Some(from);
                    }
                }
                found
            }
            _ => None,
        }
    }

    fn slotted(&self, first: V, keep: Keep, part: Share) -> bool {
        let f = self.seen.f;
        let mut stack = vec![first];
        let mut known = HashSet::default();
        while let Some(v) = stack.pop() {
            if !known.insert(v) {
                continue;
            }
            let uses = self.seen.uses(v);
            if !uses.ends.is_empty() {
                return false;
            }
            for &u in &uses.values {
                match f.op(u) {
                    Op::IAdd if self.placed(u, first, keep, part) => {}
                    Op::Bits | Op::IAdd | Op::Shl => stack.push(u),
                    _ => return false,
                }
            }
        }
        true
    }

    fn placed(&self, sum: V, first: V, keep: Keep, part: Share) -> bool {
        let f = self.seen.f;
        let sum = Sum::of(f, sum);
        let own = sum.terms.iter().find(|term| bare(f, term.0) == first).map(|term| term.1);
        let Some(scale) = own else { return false };
        sum.terms.iter().any(|&(v, by)| {
            self.ranks(v, keep).is_some_and(|rank| {
                share(self.seen, v, rank)
                    .is_some_and(|own| own.by == part.by && own.times.wrapping_mul(by) == part.times.wrapping_mul(scale))
            })
        })
    }

    fn ranks(&self, v: V, keep: Keep) -> Option<V> {
        if self.rank(v) == Some(keep) {
            return Some(v);
        }
        match self.seen.f.op(v) {
            Op::IMul | Op::Shl => self.seen.f.args(v).iter().find_map(|&a| self.ranks(a, keep)),
            _ => None,
        }
    }

    fn rank_is_placed(&self, rank: V, keep: Keep) -> bool {
        let f = self.seen.f;
        let mut stack = vec![rank];
        let mut known = HashSet::default();
        while let Some(v) = stack.pop() {
            if !known.insert(v) {
                continue;
            }
            let uses = self.seen.uses(v);
            if !uses.ends.is_empty() {
                return false;
            }
            for &u in &uses.values {
                match f.op(u) {
                    Op::UCmp(Cmp::Eq) if v == rank && self.elects(u) == Some(keep) => {
                        if !self.election(u, keep) {
                            return false;
                        }
                    }
                    Op::IAdd if self.summed(u, keep) => {}
                    Op::IAdd | Op::IMul | Op::Shl => stack.push(u),
                    _ => return false,
                }
            }
        }
        true
    }

    fn summed(&self, v: V, keep: Keep) -> bool {
        let f = self.seen.f;
        Sum::of(f, v).terms.iter().any(|&(term, _)| {
            let first = bare(f, term);
            self.asked.get(&first) == Some(&Ask::Taken(keep))
                && self.based(first, keep).is_some_and(|part| self.placed(v, first, keep, part))
        })
    }

    fn based(&self, first: V, keep: Keep) -> Option<Share> {
        let from = self.origin(self.seen.f.args(first)[0], keep, 8)?;
        let home = self.seen.f.insts[from.0 as usize].home;
        if self.guarded(from, home, keep) { self.grows(from, keep) } else { None }
    }

    fn grows(&self, atomic: V, keep: Keep) -> Option<Share> {
        let touch = self.seen.touches().iter().find(|touch| touch.by == atomic)?;
        let count = self.counted(touch.values[0], keep)?;
        share(self.seen, touch.values[0], count)
    }

    fn counted(&self, v: V, keep: Keep) -> Option<V> {
        if self.asked.get(&v) == Some(&Ask::Count(keep)) {
            return Some(v);
        }
        match self.seen.f.op(v) {
            Op::IMul | Op::Shl => self.seen.f.args(v).iter().find_map(|&a| self.counted(a, keep)),
            _ => None,
        }
    }

    pub fn lands_evenly(&self, place: &Place, inside: Option<V>) -> bool {
        let even = |v: V| self.seen.even(v, Among::Wave);
        inside.is_none_or(even)
            && match place {
                Place::Buffer { base, index, .. } => even(*base) && index.is_none_or(even),
                Place::Shared { at } => even(*at),
                Place::Cell { cell, at } => even(*cell) && even(*at),
                Place::Image { image, at, .. } => even(*image) && at.iter().all(|&a| even(a)),
            }
    }

    fn effect(&self, v: V, keep: Keep) -> bool {
        let seen = self.seen;
        let f = seen.f;
        let Some(touch) = seen.touches().iter().find(|touch| touch.by == v) else { return f.op(v) == Op::Fence };
        if !self.lands_evenly(&touch.place, touch.inside) {
            return false;
        }
        let even = || touch.values.iter().all(|&a| seen.even(a, Among::Wave));
        match touch.does {
            Does::Read => true,
            Does::Atomic(Atomic::Add | Atomic::Sub) => self.grows(v, keep).is_some() || f.is(touch.values[0], 0),
            Does::Atomic(Atomic::And | Atomic::Or | Atomic::UMin | Atomic::UMax | Atomic::SMin | Atomic::SMax) => {
                !seen.used(v) && even()
            }
            Does::Atomic(_) => false,
            Does::Write => even(),
        }
    }

    fn election(&self, elect: V, keep: Keep) -> bool {
        let seen = self.seen;
        let f = seen.f;
        let mut stack = vec![(elect, true)];
        let mut known = HashSet::default();
        while let Some((v, on)) = stack.pop() {
            if !known.insert((v, on)) {
                continue;
            }
            let uses = seen.uses(v);
            for &b in &uses.ends {
                let End::If(_, yes, no) = f.blocks[b as usize].end else { return false };
                let (go, other) = if on { (yes, no) } else { (no, yes) };
                let c = super::straight(f, v).0;
                if self.sole(c) != Some(keep) || !self.elected_region(b, go, other, keep) {
                    return false;
                }
            }
            for &u in &uses.values {
                let inst = &f.insts[u.0 as usize];
                if inst.guard == Some(v) {
                    if !on || inst.args.contains(&v) || self.sole(v) != Some(keep) || !self.effect(u, keep) || !self.passed(u) {
                        return false;
                    }
                    continue;
                }
                match inst.op {
                    Op::BAnd if on => stack.push((u, true)),
                    Op::BNot => stack.push((u, !on)),
                    Op::Select if inst.args[0] == v && on && self.sole(v) == Some(keep) => {
                        if !self.passed(u) {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
        }
        true
    }

    fn elected_region(&self, b: At, go: At, other: At, keep: Keep) -> bool {
        let seen = self.seen;
        let f = seen.f;
        let join = seen.after(b);
        if other != join {
            return false;
        }
        let mut stack = vec![go];
        let mut inside = HashSet::default();
        while let Some(x) = stack.pop() {
            if x == join || !inside.insert(x) {
                continue;
            }
            if x == b || x as usize >= f.blocks.len() {
                return false;
            }
            stack.extend(successors(f.blocks[x as usize].end));
        }
        for &x in &inside {
            for &v in f.blocks[x as usize].body.iter().filter(|v| seen.live[v.0 as usize]) {
                let inst = &f.insts[v.0 as usize];
                if inst.op.lanes() || inst.guard.is_some_and(|guard| !seen.even(guard, Among::Wave)) {
                    return false;
                }
                if inst.op.writes() && !self.effect(v, keep) {
                    return false;
                }
            }
            if let End::If(c, ..) = f.blocks[x as usize].end
                && !seen.even(c, Among::Wave)
            {
                return false;
            }
        }
        join as usize >= f.blocks.len()
            || f.blocks[join as usize].phis.iter().filter(|p| seen.live[p.0 as usize]).all(|&p| self.passed(p))
    }

    fn passed(&self, v: V) -> bool {
        let seen = self.seen;
        let f = seen.f;
        let mut stack = vec![v];
        let mut known = HashSet::default();
        while let Some(v) = stack.pop() {
            if !known.insert(v) {
                continue;
            }
            let uses = seen.uses(v);
            if !uses.ends.is_empty() {
                return false;
            }
            for &u in &uses.values {
                let inst = &f.insts[u.0 as usize];
                if inst.guard == Some(v) {
                    return false;
                }
                match inst.op {
                    Op::Bits | Op::Phi => stack.push(u),
                    Op::Select if inst.args[0] != v => stack.push(u),
                    Op::First | Op::ReadLane if inst.args[0] == v && matches!(self.asked.get(&u), Some(Ask::Taken(_))) => {}
                    _ => return false,
                }
            }
        }
        true
    }

    fn voted(&self, vote: V, on: V) -> bool {
        let seen = self.seen;
        let f = seen.f;
        let mut stack = vec![(vote, true, Vec::<(V, bool)>::new())];
        let mut steps = 0;
        while let Some((v, truth, beside)) = stack.pop() {
            steps += 1;
            if steps > 64 {
                return false;
            }
            let uses = seen.uses(v);
            for &b in &uses.ends {
                let End::If(_, yes, no) = f.blocks[b as usize].end else { return false };
                let (go, skip) = if truth { (yes, no) } else { (no, yes) };
                let mut facts = Facts::default();
                learn(f, &mut facts, on, false);
                for &(c, held) in &beside {
                    learn(f, &mut facts, c, held);
                }
                if !idles(seen, b, go, skip, &facts, on, self.whole) {
                    return false;
                }
            }
            for &u in &uses.values {
                let inst = &f.insts[u.0 as usize];
                if inst.guard == Some(v) {
                    return false;
                }
                let mut next = beside.clone();
                match inst.op {
                    Op::Phi => {
                        let Some(ways) = self.arrived(u, v, on, &beside) else { return false };
                        stack.extend(ways.into_iter().map(|beside| (u, truth, beside)));
                    }
                    Op::BNot => stack.push((u, !truth, next)),
                    Op::BAnd | Op::BOr => {
                        let other = if inst.args[0] == v { inst.args[1] } else { inst.args[0] };
                        if !seen.even(other, Among::Wave) {
                            return false;
                        }
                        next.push((other, inst.op == Op::BAnd));
                        stack.push((u, truth, next));
                    }
                    _ => return false,
                }
            }
        }
        true
    }

    fn arrived(&self, phi: V, v: V, on: V, beside: &[(V, bool)]) -> Option<Vec<Vec<(V, bool)>>> {
        let seen = self.seen;
        let f = seen.f;
        let home = f.insts[phi.0 as usize].home;
        if seen.loops().iter().any(|l| l.header == home) {
            return None;
        }
        let mut facts = Facts::default();
        learn(f, &mut facts, on, false);
        for &(c, held) in beside {
            learn(f, &mut facts, c, held);
        }
        let ways = (0..f.args(phi).len()).filter(|&k| f.args(phi)[k] == v).map(|k| {
            let others = f.blocks[home as usize].phis.iter().copied().filter(|&p| p != phi && f.ty(p) == Ty::Bool);
            let told = others.filter_map(|p| {
                let a = f.args(p)[k];
                if holds(f, &facts, a) {
                    Some((p, true))
                } else {
                    fails(f, &facts, a).then_some((p, false))
                }
            });
            beside.iter().copied().chain(told).collect()
        });
        Some(ways.collect())
    }

    fn united(&self, v: V, told: &mut BTreeSet<At>) -> bool {
        let f = self.seen.f;
        let mut stack = vec![v];
        let mut known = HashSet::default();
        let mut tops = Vec::new();
        while let Some(x) = stack.pop() {
            if !known.insert(x) {
                continue;
            }
            let uses = self.seen.uses(x);
            if !uses.ends.is_empty() {
                return false;
            }
            for &u in &uses.values {
                let inst = &f.insts[u.0 as usize];
                if inst.guard == Some(x) {
                    return false;
                }
                match inst.op {
                    Op::Bits => stack.push(u),
                    Op::Select if inst.args[0] == x && inst.args[1..].iter().all(|&a| f.constant(a).is_some()) => stack.push(u),
                    _ => match self.spoken(u, v) {
                        Some(top) => tops.push(top),
                        None => return false,
                    },
                }
            }
        }
        told.extend(tops);
        true
    }

    fn spoken(&self, atomic: V, of: V) -> Option<At> {
        let seen = self.seen;
        let f = seen.f;
        let touch = seen.touches().iter().find(|touch| touch.by == atomic)?;
        let Does::Atomic(kind) = touch.does else { return None };
        let value = bare(f, touch.values[0]);
        let joins = if value == of {
            matches!(
                (f.op(of), kind),
                (Op::Reduce(Reduce::Or), Atomic::Or)
                    | (Op::Reduce(Reduce::And), Atomic::And)
                    | (Op::Reduce(Reduce::UMin), Atomic::UMin)
                    | (Op::Reduce(Reduce::UMax), Atomic::UMax)
                    | (Op::Reduce(Reduce::SMin), Atomic::SMin)
                    | (Op::Reduce(Reduce::SMax), Atomic::SMax)
            )
        } else {
            let (on, a, b) = picked(f, value)?;
            let (yes, no) = (f.constant(a)?, f.constant(b)?);
            on == of
                && f.op(of) == Op::AnyLane
                && match kind {
                    Atomic::Or => no & !yes == 0,
                    Atomic::And => yes & !no == 0,
                    Atomic::UMax => yes >= no,
                    Atomic::UMin => yes <= no,
                    Atomic::SMax => yes as i32 >= no as i32,
                    Atomic::SMin => yes as i32 <= no as i32,
                    _ => false,
                }
        };
        let home = touch.home;
        let top = seen.graph.idom[home as usize];
        let End::If(c, yes, no) = f.blocks[top as usize].end else { return None };
        let (c, on) = super::straight(f, c);
        let join = seen.after(top);
        let block = &f.blocks[home as usize];
        let live = |v: &&V| seen.live[v.0 as usize];
        let alone = yes != no
            && (if on { yes } else { no }) == home
            && block.preds == [top]
            && block.end == End::Jump(join)
            && block.body.iter().filter(live).eq([&atomic])
            && (join as usize) < f.blocks.len()
            && !f.blocks[join as usize].phis.iter().any(|v| seen.live[v.0 as usize]);
        let sure = joins
            && alone
            && first_lane(f, c)
            && !seen.used(atomic)
            && f.insts[atomic.0 as usize].guard.is_none()
            && f.insts[of.0 as usize].guard.is_none()
            && self.lands_evenly(&touch.place, touch.inside)
            && !seen.partial(top)
            && !seen.partial(f.insts[of.0 as usize].home)
            && seen.threads().is_multiple_of(64);
        sure.then_some(top)
    }

    fn count(&self, v: V, keep: Keep) -> bool {
        let f = self.seen.f;
        let mut stack = vec![v];
        let mut known = HashSet::default();
        while let Some(x) = stack.pop() {
            if !known.insert(x) {
                continue;
            }
            let uses = self.seen.uses(x);
            if !uses.ends.is_empty() {
                return false;
            }
            for &u in &uses.values {
                let inst = &f.insts[u.0 as usize];
                match inst.op {
                    Op::UCmp(Cmp::Ne) if x == v && f.is(inst.args[1], 0) => {
                        if !keep.on.is_none_or(|on| self.voted(u, on)) {
                            return false;
                        }
                    }
                    Op::UCmp(Cmp::Eq) if x == v && f.is(inst.args[1], 0) => {
                        if !keep.on.is_none_or(|on| self.denied(u, on)) {
                            return false;
                        }
                    }
                    Op::IMul | Op::Shl if share(self.seen, u, v).is_some() => stack.push(u),
                    op if adds(op) => {
                        let Some(touch) = self.seen.touches().iter().find(|touch| touch.by == u) else { return false };
                        let once = inst.args.iter().filter(|&&a| a == x).count() == 1;
                        if touch.values[0] != x || !once || !self.guarded(u, touch.home, keep) {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
        }
        true
    }

    fn denied(&self, c: V, on: V) -> bool {
        let f = self.seen.f;
        let uses = self.seen.uses(c);
        uses.values.is_empty()
            && uses.ends.iter().all(|&b| {
                let End::If(_, yes, no) = f.blocks[b as usize].end else { return false };
                let mut facts = Facts::default();
                learn(f, &mut facts, on, false);
                idles(self.seen, b, no, yes, &facts, on, self.whole)
            })
    }

    pub fn guarded(&self, v: V, home: At, keep: Keep) -> bool {
        let seen = self.seen;
        let f = seen.f;
        if f.insts[v.0 as usize].guard.is_some_and(|guard| self.sole(guard) == Some(keep)) {
            return true;
        }
        let mut b = home;
        while b != 0 {
            let top = seen.graph.idom[b as usize];
            if let End::If(c, yes, no) = f.blocks[top as usize].end {
                let (c, on) = super::straight(f, c);
                let start = if on { yes } else { no };
                if self.sole(c) == Some(keep) && f.blocks[start as usize].preds == [top] && seen.graph.dominates(start, home) {
                    return true;
                }
            }
            b = top;
        }
        false
    }

    fn leads(&self, v: V, keep: Keep) -> bool {
        let f = self.seen.f;
        let mut stack = vec![v];
        let mut known = HashSet::default();
        while let Some(x) = stack.pop() {
            if !known.insert(x) {
                continue;
            }
            let uses = self.seen.uses(x);
            if !uses.ends.is_empty() {
                return false;
            }
            for &u in &uses.values {
                let inst = &f.insts[u.0 as usize];
                match inst.op {
                    Op::UCmp(Cmp::Eq) | Op::LaneBit if self.elects(u) == Some(keep) => {
                        if !self.election(u, keep) {
                            return false;
                        }
                    }
                    Op::And if f.is(inst.args[1], 63) => stack.push(u),
                    Op::Shl64 | Op::Low64 | Op::High64 => stack.push(u),
                    Op::ReadLane if inst.args[1] == x && inst.args[0] != x && self.asked.get(&u) == Some(&Ask::Taken(keep)) => {}
                    _ => return false,
                }
            }
        }
        true
    }

    fn holds(&self) -> Option<Vec<At>> {
        let mut told = BTreeSet::new();
        let sure = self.asked.iter().all(|(&v, &ask)| match ask {
            Ask::Vote(on) => self.voted(v, on) || self.united(v, &mut told),
            Ask::Union => self.united(v, &mut told),
            Ask::Count(keep) => self.count(v, keep),
            Ask::Lead(keep) => self.leads(v, keep),
            Ask::Rank(keep) => self.rank_is_placed(v, keep),
            Ask::Taken(keep) => self.based(v, keep).is_some_and(|part| self.slotted(v, keep, part)),
        });
        sure.then(|| told.into_iter().collect())
    }
}

fn first_lane(f: &Func, c: V) -> bool {
    let of = f.args(c);
    match f.op(c) {
        Op::UCmp(Cmp::Eq) => f.op(of[0]) == Op::Input(Input::LaneInWave) && f.is(of[1], 0),
        Op::LaneBit => of.len() == 2 && f.is(of[0], 1) && f.is(of[1], 0),
        _ => false,
    }
}

fn adds(op: Op) -> bool {
    matches!(
        op,
        Op::BufferAtomic(Atomic::Add | Atomic::Sub)
            | Op::SharedAtomic(Atomic::Add | Atomic::Sub)
            | Op::ImageAtomic { op: Atomic::Add | Atomic::Sub, .. }
    )
}

fn bare(f: &Func, mut v: V) -> V {
    while f.op(v) == Op::Bits {
        v = f.args(v)[0];
    }
    v
}

fn picked(f: &Func, v: V) -> Option<(V, V, V)> {
    if f.op(v) != Op::Select || f.ty(v) != Ty::U32 {
        return None;
    }
    let of = f.args(v);
    Some((of[0], of[1], of[2]))
}

fn asked(seen: &Seen) -> Option<HashMap<V, Ask>> {
    let f = seen.f;
    if !seen.body().any(|(_, v)| asks(f.op(v))) {
        return None;
    }
    let scene = scenes(seen);
    let mut all = HashMap::default();
    let mut taken = Vec::new();
    for (b, v) in seen.body() {
        let op = f.op(v);
        if !asks(op) {
            continue;
        }
        let keep = |on: Option<V>| Keep { on: on.filter(|&on| !f.is(on, 1)), scene: scene[b as usize] };
        let of = f.args(v)[0];
        let lane = |v: V| f.op(v) == Op::Input(Input::LaneInWave);
        let ask = match op {
            Op::AnyLane => Ask::Vote(of),
            Op::Prefix => Ask::Rank(keep(Some(of))),
            Op::First => Ask::Taken(keep(f.insts[v.0 as usize].guard)),
            Op::ReadLane => {
                taken.push(v);
                continue;
            }
            Op::Reduce(Reduce::Add) if f.is(of, 1) && f.ty(of) == Ty::U32 => Ask::Count(keep(None)),
            Op::Reduce(Reduce::UMin) if lane(of) => Ask::Lead(keep(None)),
            Op::Reduce(kind) => match (kind, picked(f, of)) {
                (Reduce::Add, Some((on, a, b))) if f.is(a, 1) && f.is(b, 0) => Ask::Count(keep(Some(on))),
                (Reduce::UMin, Some((on, a, b))) if lane(a) && f.is(b, u32::MAX) => Ask::Lead(keep(Some(on))),
                (Reduce::And | Reduce::Or | Reduce::UMin | Reduce::UMax | Reduce::SMin | Reduce::SMax, _) => Ask::Union,
                _ => return None,
            },
            _ => return None,
        };
        all.insert(v, ask);
    }
    for v in taken {
        let Some(&Ask::Lead(keep)) = all.get(&f.args(v)[1]) else { return None };
        all.insert(v, Ask::Taken(keep));
    }
    Some(all)
}

impl Idiom for Halves {
    fn name(&self) -> &'static str {
        "a wide wave in two independent warps"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        if !seen.f.paired || seen.opts.stage != ShaderStage::Compute {
            return Vec::new();
        }
        let Some(asked) = asked(seen) else { return Vec::new() };
        let proof = Proof { seen, asked, whole: true };
        proof.holds().map(|words| Site { words, ..Site::default() }).into_iter().collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, opts: &ShaderOptions) -> Result<(), Refused> {
        for &b in &site.words {
            let End::If(c, yes, no) = f.blocks[b as usize].end else { return refuse("a wave nobody speaks for") };
            let on = super::straight(f, c).1;
            let lane = f.u(Op::Input(Input::LaneInWave), &[]);
            let (last, zero) = (f.word(31), f.word(0));
            let lane = f.u(Op::And, &[lane, last]);
            let own = f.b(Op::UCmp(Cmp::Eq), &[lane, zero]);
            let c = if on { own } else { f.not(own) };
            f.blocks[b as usize].end = End::If(c, yes, no);
        }
        f.paired = false;
        if !meet::abreast(f, opts) {
            return refuse("halves of a wave that share memory where only some lanes go");
        }
        share_ballots(f);
        Ok(())
    }
}

fn answered(f: &Func, opts: &ShaderOptions) -> Vec<V> {
    let seen = Seen::of(f, opts);
    let votes: Vec<V> = seen
        .body()
        .map(|(_, v)| v)
        .filter(|&v| f.op(v) == Op::AnyLane && f.insts[v.0 as usize].guard.is_none())
        .collect();
    if votes.len() > MOST_VOTES {
        return Vec::new();
    }
    let proof = Proof { seen: &seen, asked: HashMap::default(), whole: false };
    votes.into_iter().filter(|&v| seen.used(v) && proof.voted(v, f.args(v)[0])).collect()
}

impl Idiom for Alone {
    fn name(&self) -> &'static str {
        "a vote each lane answers alone"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        if seen.opts.stage != ShaderStage::Compute || !seen.body().any(|(_, v)| seen.f.op(v) == Op::AnyLane) {
            return Vec::new();
        }
        let mut f = seen.f.clone();
        let mut values = Vec::new();
        for _ in 0..MOST_PASSES {
            let more = answered(&f, seen.opts);
            if more.is_empty() {
                break;
            }
            answer(&mut f, &more);
            values.extend(more);
        }
        if values.is_empty() { Vec::new() } else { vec![Site { values, ..Site::default() }] }
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        answer(f, &site.values);
        Ok(())
    }
}

fn answer(f: &mut Func, votes: &[V]) {
    for &v in votes {
        let own = f.args(v)[0];
        swap_values(f, &HashMap::from_iter([(v, own)]));
    }
}

#[derive(Clone, Copy)]
enum Tell {
    Any,
    Count,
    Lead,
    Rank,
}

fn tells(f: &Func, v: V) -> Option<(V, Tell)> {
    let inst = &f.insts[v.0 as usize];
    if inst.guard.is_some() {
        return None;
    }
    let of = inst.args.first().copied()?;
    match inst.op {
        Op::AnyLane => Some((of, Tell::Any)),
        Op::Prefix => Some((of, Tell::Rank)),
        Op::Reduce(kind @ (Reduce::Add | Reduce::UMin)) => {
            let (on, a, b) = picked(f, of)?;
            match kind {
                Reduce::Add if f.is(a, 1) && f.is(b, 0) => Some((on, Tell::Count)),
                Reduce::UMin if f.op(a) == Op::Input(Input::LaneInWave) && f.is(b, u32::MAX) => Some((on, Tell::Lead)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn share_ballots(f: &mut Func) {
    let mut swaps: HashMap<V, V> = HashMap::default();
    for b in 0..f.blocks.len() as At {
        let told: Vec<(usize, V, V, Tell)> = f.blocks[b as usize]
            .body
            .iter()
            .enumerate()
            .filter_map(|(k, &v)| tells(f, v).map(|(on, tell)| (k, v, on, tell)))
            .collect();
        let mut words: HashMap<V, V> = HashMap::default();
        let mut spots: Vec<(usize, V)> = Vec::new();
        for &(k, v, on, tell) in &told {
            if told.iter().filter(|other| other.2 == on).count() < 2 {
                continue;
            }
            let word = match words.get(&on) {
                Some(&word) => word,
                None => {
                    let word = f.raw(Op::HalfMask, Ty::U32, Args::from_slice(&[on]), b);
                    words.insert(on, word);
                    spots.push((k, word));
                    word
                }
            };
            let zero = f.word(0);
            let to = match tell {
                Tell::Any => f.b(Op::UCmp(Cmp::Ne), &[word, zero]),
                Tell::Count => f.u(Op::BitCount, &[word]),
                Tell::Rank => collectives::prefix(f, word),
                Tell::Lead => {
                    let (lane, half, none) = (f.u(Op::Input(Input::LaneInWave), &[]), f.word(32), f.word(u32::MAX));
                    let half = f.u(Op::And, &[lane, half]);
                    let low = f.u(Op::LowBit, &[word]);
                    let low = f.u(Op::Or, &[low, half]);
                    let some = f.b(Op::UCmp(Cmp::Ne), &[word, zero]);
                    f.select(some, low, none)
                }
            };
            swaps.insert(v, to);
        }
        for (k, word) in spots.into_iter().rev() {
            f.blocks[b as usize].body.insert(k, word);
        }
    }
    swap_values(f, &swaps);
}

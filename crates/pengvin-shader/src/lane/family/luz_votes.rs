use std::collections::BTreeSet;
use crate::lane::maps::{HashMap, HashSet};

use super::super::graph::NONE;
use super::super::ir::*;
use super::super::pass::{Facts, learn};
use super::super::{Refused, refuse};
use super::{Idiom, Seen, Site};
use crate::spirv::{ShaderOptions, ShaderStage};

const DEEP: u32 = 256;
const MOST_STEPS: usize = 6_000_000;
const NOW: usize = 0;
const LATER: usize = 1;

pub(super) struct Votes;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Val {
    Same(V),
    Bit(bool),
    Lost,
}

struct Vote {
    at: At,
    word: V,
    own: V,
    goes: At,
    join: At,
    out: At,
    region: Vec<At>,
}

#[derive(Default)]
struct Pass {
    own: Vec<bool>,
    leans: Vec<bool>,
    state: HashMap<V, Val>,
    memo: HashMap<V, Val>,
    reached: BTreeSet<At>,
    edges: HashSet<(At, At)>,
}

struct Skim<'a, 'b> {
    seen: &'a Seen<'b>,
    vote: &'a Vote,
    facts: Facts,
    passes: [Pass; 2],
    steps: &'a mut usize,
}

fn vote_of(f: &Func, c: V) -> (V, bool) {
    if f.op(c) == Op::BNot { (f.args(c)[0], false) } else { (c, true) }
}

fn way_out(seen: &Seen, from: At, first: At, join: At) -> Option<At> {
    let (mut last, mut at) = (from, first);
    while at != join {
        let block = &seen.f.blocks[at as usize];
        let idle = block.phis.is_empty() && block.preds.len() == 1 && block.body.iter().all(|v| !seen.live[v.0 as usize]);
        let End::Jump(next) = block.end else { return None };
        if !idle || next == at {
            return None;
        }
        (last, at) = (at, next);
    }
    Some(last)
}

fn region(f: &Func, first: At, join: At) -> Vec<At> {
    let mut stack = vec![first];
    let mut held = HashSet::default();
    let mut out = Vec::new();
    while let Some(b) = stack.pop() {
        if b != join && held.insert(b) {
            out.push(b);
            stack.extend(successors(f.blocks[b as usize].end));
        }
    }
    out
}

fn vote_at(seen: &Seen, at: At) -> Option<Vote> {
    let f = seen.f;
    let End::If(c, yes, no) = f.blocks[at as usize].end else { return None };
    let (word, on) = vote_of(f, c);
    if yes == no || f.op(word) != Op::AnyLane || f.insts[word.0 as usize].guard.is_some() {
        return None;
    }
    let own = f.args(word)[0];
    let (goes, skips) = if on { (yes, no) } else { (no, yes) };
    let join = seen.after(at);
    if f.constant(own).is_some() || join == NONE || join as usize >= f.blocks.len() || goes == join {
        return None;
    }
    let out = way_out(seen, at, skips, join)?;
    Some(Vote { at, word, own, goes, join, out, region: region(f, goes, join) })
}

fn ends_only(seen: &Seen, v: V, given: &HashSet<At>) -> bool {
    let turned = |c: V| seen.uses(c).ends.iter().all(|b| given.contains(b));
    turned(v) && seen.uses(v).values.iter().all(|&u| seen.f.op(u) == Op::BNot && seen.uses(u).values.is_empty() && turned(u))
}

fn quiet(seen: &Seen, vote: &Vote, given: &HashSet<At>) -> bool {
    vote.region.iter().all(|&b| {
        let body = &seen.f.blocks[b as usize].body;
        body.iter().filter(|v| seen.live[v.0 as usize]).all(|&v| match seen.f.op(v) {
            Op::AnyLane => ends_only(seen, v, given),
            Op::Barrier | Op::Fence | Op::Meet | Op::Abreast | Op::LoadShared | Op::StoreShared | Op::SharedAtomic(_) => false,
            Op::QueryLod(_) => false,
            Op::Sample(how) => !matches!(how.lod, Lod::Implicit | Lod::Bias),
            op => !op.lanes(),
        })
    })
}

impl Pass {
    fn of(f: &Func, own: Vec<bool>) -> Self {
        let mut leans = vec![false; f.insts.len()];
        let mut again = true;
        while again {
            again = false;
            for (k, inst) in f.insts.iter().enumerate() {
                let on = match inst.home {
                    NOWHERE => inst.args.iter().any(|a| leans[a.0 as usize]),
                    home => own[home as usize],
                };
                if on && !leans[k] {
                    leans[k] = true;
                    again = true;
                }
            }
        }
        Self { own, leans, ..Self::default() }
    }

    fn learn(&mut self, phi: V, value: Val) -> bool {
        let next = match self.state.get(&phi) {
            Some(&old) if old == value || old == Val::Lost => return false,
            Some(_) => {
                self.memo.clear();
                Val::Lost
            }
            None => value,
        };
        self.state.insert(phi, next);
        true
    }
}

impl<'a, 'b> Skim<'a, 'b> {
    fn of(seen: &'a Seen<'b>, vote: &'a Vote, steps: &'a mut usize) -> Self {
        let f = seen.f;
        let mut later = vec![false; f.blocks.len()];
        for &b in &vote.region {
            later[b as usize] = true;
        }
        let now: Vec<bool> = (0..later.len()).map(|b| later[b] && !seen.graph.dominates(b as At, vote.at)).collect();
        let mut facts = Facts::default();
        learn(f, &mut facts, vote.own, false);
        Self { seen, vote, facts, passes: [Pass::of(f, now), Pass::of(f, later)], steps }
    }

    fn told(&self, v: V) -> Val {
        self.facts.get(&v).map_or(Val::Same(v), |&on| Val::Bit(on))
    }

    fn look(&mut self, pass: usize, v: V, depth: u32) -> Option<Val> {
        let f = self.seen.f;
        if let Some(bits) = f.constant(v) {
            return Some(if f.ty(v) == Ty::Bool { Val::Bit(bits != 0) } else { Val::Same(v) });
        }
        if pass == LATER && !self.passes[LATER].leans[v.0 as usize] {
            return self.look(NOW, v, depth);
        }
        if let Some(&known) = self.passes[pass].memo.get(&v) {
            return Some(known);
        }
        *self.steps += 1;
        if depth == 0 || *self.steps > MOST_STEPS {
            return Some(Val::Lost);
        }
        let inst = &f.insts[v.0 as usize];
        let own = inst.home != NOWHERE && self.passes[pass].own[inst.home as usize];
        if own && inst.op == Op::Phi {
            return self.passes[pass].state.get(&v).copied();
        }
        let found = if inst.home == NOWHERE {
            self.free(pass, v, depth - 1)?
        } else if !own {
            self.told(v)
        } else if pass == LATER && inst.guard.is_none() && (inst.op.pure() || inst.op.fixed_read()) {
            self.plain(pass, v, depth - 1)?
        } else {
            Val::Lost
        };
        self.passes[pass].memo.insert(v, found);
        Some(found)
    }

    fn free(&mut self, pass: usize, v: V, depth: u32) -> Option<Val> {
        let f = self.seen.f;
        if pass == NOW
            && let Some(&on) = self.facts.get(&v)
        {
            return Some(Val::Bit(on));
        }
        let args = Args::from_slice(f.args(v));
        match f.op(v) {
            Op::BNot => {
                if let Val::Bit(on) = self.look(pass, args[0], depth)? {
                    return Some(Val::Bit(!on));
                }
            }
            op @ (Op::BAnd | Op::BOr) => {
                let (stop, open) = (Val::Bit(op == Op::BOr), Val::Bit(op == Op::BAnd));
                let a = self.look(pass, args[0], depth);
                let b = self.look(pass, args[1], depth);
                if a == Some(stop) || b == Some(stop) {
                    return Some(stop);
                }
                let (a, b) = (a?, b?);
                if a == open || a == b && a != Val::Lost {
                    return Some(b);
                }
                if b == open {
                    return Some(a);
                }
            }
            Op::Select => {
                if let Val::Bit(on) = self.look(pass, args[0], depth)? {
                    return self.look(pass, args[if on { 1 } else { 2 }], depth);
                }
                let a = self.look(pass, args[1], depth)?;
                let b = self.look(pass, args[2], depth)?;
                if a == b && a != Val::Lost {
                    return Some(a);
                }
            }
            _ => {}
        }
        self.plain(pass, v, depth)
    }

    fn plain(&mut self, pass: usize, v: V, depth: u32) -> Option<Val> {
        let f = self.seen.f;
        if pass == NOW && !self.passes[NOW].leans[v.0 as usize] {
            return Some(self.told(v));
        }
        let mut same = true;
        for &a in f.args(v) {
            let here = self.look(pass, a, depth)?;
            let kept = if pass == NOW {
                here == Val::Same(a) || f.constant(a).is_some()
            } else {
                self.look(NOW, a, depth) == Some(here)
            };
            same &= kept && here != Val::Lost;
        }
        if !same {
            return Some(Val::Lost);
        }
        if pass == NOW { Some(Val::Same(v)) } else { self.look(NOW, v, depth) }
    }

    fn off(&mut self, pass: usize, v: V) -> bool {
        self.look(pass, v, DEEP) == Some(Val::Bit(false))
    }

    fn arrive(&mut self, pass: usize, from: At, to: At) -> bool {
        let seen = self.seen;
        let block = &seen.f.blocks[to as usize];
        let Some(k) = block.preds.iter().position(|&p| p == from) else { return false };
        let into = if self.passes[pass].own[to as usize] { pass } else { LATER };
        let mut moved = self.passes[into].reached.insert(to);
        for &phi in block.phis.iter().filter(|p| seen.live[p.0 as usize]) {
            if let Some(value) = self.look(pass, seen.f.args(phi)[k], DEEP) {
                moved |= self.passes[into].learn(phi, value);
            }
        }
        moved
    }

    fn walk(&mut self, pass: usize) {
        let seen = self.seen;
        let mut again = true;
        while again && *self.steps <= MOST_STEPS {
            again = false;
            for &b in &seen.graph.order {
                if !self.passes[pass].reached.contains(&b) {
                    continue;
                }
                let end = seen.f.blocks[b as usize].end;
                let mut ways = successors(end);
                if let End::If(c, yes, no) = end {
                    match self.look(pass, c, DEEP) {
                        None => continue,
                        Some(Val::Bit(on)) => ways.retain(|to| *to == if on { yes } else { no }),
                        Some(_) => {}
                    }
                }
                for to in ways {
                    again |= self.passes[pass].edges.insert((b, to));
                    if to != self.vote.join {
                        again |= self.arrive(pass, b, to);
                    }
                }
            }
        }
    }

    fn harmless(&mut self, pass: usize) -> bool {
        let seen = self.seen;
        let blocks: Vec<At> = self.passes[pass].reached.iter().copied().collect();
        for b in blocks {
            let block = &seen.f.blocks[b as usize];
            if let End::If(c, ..) = block.end
                && self.look(pass, c, DEEP).is_none()
            {
                return false;
            }
            for &v in block.body.iter().filter(|v| seen.live[v.0 as usize]) {
                let inst = &seen.f.insts[v.0 as usize];
                if !inst.op.writes() && !inst.op.lanes() {
                    continue;
                }
                let shut = inst.guard.is_some_and(|guard| self.off(pass, guard))
                    || matches!(inst.op, Op::AnyLane | Op::Leave | Op::Demote) && self.off(pass, inst.args[0]);
                if !shut {
                    return false;
                }
            }
        }
        true
    }

    fn agrees(&mut self, pass: usize, there: V, here: V) -> bool {
        match self.look(pass, there, DEEP) {
            None | Some(Val::Lost) => false,
            Some(Val::Same(v)) if self.seen.f.undefined(v) => true,
            held => held == self.look(NOW, here, DEEP),
        }
    }

    fn joins(&mut self, pass: usize) -> bool {
        let seen = self.seen;
        let join = self.vote.join;
        let block = &seen.f.blocks[join as usize];
        let Some(own) = block.preds.iter().position(|&p| p == self.vote.out) else { return false };
        for (k, &p) in block.preds.iter().enumerate() {
            if !self.passes[pass].edges.contains(&(p, join)) {
                continue;
            }
            for &phi in block.phis.iter().filter(|p| seen.live[p.0 as usize]) {
                let args = seen.f.args(phi);
                if !self.agrees(pass, args[k], args[own]) {
                    return false;
                }
            }
        }
        true
    }

    fn outlives(&mut self) -> bool {
        let seen = self.seen;
        let f = seen.f;
        let mut asked = BTreeSet::new();
        for &b in seen.graph.order.iter().filter(|&&b| !self.passes[LATER].own[b as usize]) {
            let block = &f.blocks[b as usize];
            for &v in block.body.iter().filter(|v| seen.live[v.0 as usize]) {
                let inst = &f.insts[v.0 as usize];
                asked.extend(inst.args.iter().chain(&inst.guard).copied());
            }
            if let End::If(c, ..) = block.end {
                asked.insert(c);
            }
            for &phi in block.phis.iter().filter(|p| seen.live[p.0 as usize]) {
                for (&p, &a) in block.preds.iter().zip(f.args(phi)) {
                    if !self.passes[LATER].own[p as usize] {
                        asked.insert(a);
                    }
                }
            }
        }
        asked.retain(|a| self.passes[LATER].leans[a.0 as usize]);
        asked.into_iter().all(|a| self.agrees(LATER, a, a))
    }

    fn proves(mut self) -> bool {
        let (at, goes, own) = (self.vote.at, self.vote.goes, self.vote.own);
        self.arrive(NOW, at, goes);
        self.walk(NOW);
        let turns = !self.passes[LATER].reached.is_empty();
        if turns {
            self.walk(LATER);
        }
        *self.steps <= MOST_STEPS
            && self.harmless(NOW)
            && self.joins(NOW)
            && (!turns
                || (!self.passes[LATER].reached.contains(&at) || self.off(LATER, own))
                    && self.harmless(LATER)
                    && self.joins(LATER)
                    && self.outlives())
            && *self.steps <= MOST_STEPS
    }
}

impl Idiom for Votes {
    fn name(&self) -> &'static str {
        "votes that only skip"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        if !matches!(seen.opts.stage, ShaderStage::Compute | ShaderStage::Pixel) {
            return Vec::new();
        }
        let mut votes: Vec<Vote> = seen.graph.order.iter().filter_map(|&b| vote_at(seen, b)).collect();
        let all: HashSet<At> = votes.iter().map(|v| v.at).collect();
        votes.retain(|vote| quiet(seen, vote, &all));
        let mut steps = 0;
        votes.retain(|vote| Skim::of(seen, vote, &mut steps).proves());
        loop {
            let given: HashSet<At> = votes.iter().map(|v| v.at).collect();
            let known = votes.len();
            votes.retain(|vote| quiet(seen, vote, &given));
            if votes.len() == known {
                break;
            }
        }
        votes.into_iter().map(|v| Site { entry: v.at, exit: v.join, values: vec![v.word, v.own], words: Vec::new() }).collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let End::If(c, yes, no) = f.blocks[site.entry as usize].end else { return refuse("a vote that is gone") };
        let (word, on) = vote_of(f, c);
        if f.op(word) != Op::AnyLane {
            return refuse("a vote that is gone");
        }
        let own = f.args(word)[0];
        let c = if on { own } else { f.not(own) };
        f.blocks[site.entry as usize].end = End::If(c, yes, no);
        Ok(())
    }
}

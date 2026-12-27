use std::collections::BTreeMap;
use crate::lane::maps::HashMap;

use super::super::flow::swap_values;
use super::super::ir::*;
use super::super::{Refused, refuse};
use super::corpo_slots::shared;
use super::corpo_ways::{Ways, holds};
use super::loops::reaches;
use super::straight;
use super::{Idiom, Seen, Site, threads};
use crate::spirv::{ShaderOptions, ShaderStage};

const MOST_WORDS: u32 = 8192;

pub(super) struct Sums;

fn bare(f: &Func, mut v: V) -> V {
    while f.op(v) == Op::Bits {
        v = f.args(v)[0];
    }
    v
}

pub(super) fn parts(f: &Func, c: V) -> Vec<V> {
    let mut out = Vec::new();
    let mut stack = vec![c];
    while let Some(c) = stack.pop() {
        if f.op(c) == Op::BAnd { stack.extend(f.args(c).iter().copied()) } else { out.push(c) }
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Elect {
    pub on: Option<V>,
    pub by: V,
}

fn lead(f: &Func, v: V) -> Option<Elect> {
    let lane = |v: V| f.op(v) == Op::Input(Input::LaneInWave);
    if f.op(v) != Op::Reduce(Reduce::UMin) || f.insts[v.0 as usize].guard.is_some() {
        return None;
    }
    let of = f.args(v)[0];
    if lane(of) {
        return Some(Elect { on: None, by: v });
    }
    let &[on, a, b] = f.args(of) else { return None };
    (f.op(of) == Op::Select && lane(a) && f.is(b, u32::MAX)).then_some(Elect { on: Some(on), by: v })
}

pub(super) fn elects(f: &Func, c: V) -> Option<Elect> {
    let of = f.args(c);
    let lane = |v: V| f.op(v) == Op::Input(Input::LaneInWave);
    match f.op(c) {
        Op::UCmp(Cmp::Eq) if lane(of[0]) => lead(f, of[1]),
        Op::UCmp(Cmp::Eq) if lane(of[1]) => lead(f, of[0]),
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
            lead(f, if f.op(n) == Op::And && f.is(f.args(n)[1], 63) { f.args(n)[0] } else { n })
        }
        _ => None,
    }
}

pub(super) fn granted(f: &Func, c: V, elect: Elect) -> bool {
    let own = elect.on.map_or_else(Vec::new, |on| parts(f, on));
    parts(f, c).into_iter().all(|part| {
        elects(f, part) == Some(elect)
            || own.contains(&part)
            || f.op(part) == Op::AnyLane && f.insts[part.0 as usize].guard.is_none() && granted(f, f.args(part)[0], elect)
    })
}

struct Look<'s, 'a> {
    seen: &'s Seen<'a>,
    ways: &'s Ways<'s>,
}

impl Look<'_, '_> {
    fn later(&self, a: V, b: V) -> bool {
        let ((x, i), (y, k)) = (self.ways.spot(a), self.ways.spot(b));
        x == y && k > i || reaches(self.seen.f, x, y, NOWHERE)
    }

    fn level(&self, a: At, b: At) -> bool {
        self.seen.loops().iter().all(|l| l.has(a) == l.has(b))
    }

    fn led(&self, from: At, to: At, mut takes: impl FnMut(V, bool) -> bool) -> bool {
        let (f, g) = (self.seen.f, &self.seen.graph);
        let mut b = to;
        while b != from {
            if b == 0 || !self.level(from, b) {
                return false;
            }
            let top = g.idom[b as usize];
            if !g.dominates(from, top) {
                return false;
            }
            if !self.ways.follows(top, b) {
                let End::If(c, yes, no) = f.blocks[top as usize].end else { return false };
                if yes == no || f.blocks[b as usize].preds != [top] || !takes(c, yes == b) {
                    return false;
                }
            }
            b = top;
        }
        true
    }

    fn together(&self, a: V, b: V) -> bool {
        let (x, y) = (self.ways.spot(a).0, self.ways.spot(b).0);
        self.ways.beside(x, y) || self.ways.beside(y, x)
    }

    fn empty_without(&self, x: V, on: V) -> bool {
        let f = self.seen.f;
        let x = bare(f, x);
        if f.is(x, 0) {
            return true;
        }
        let of = f.args(x);
        match f.op(x) {
            Op::Select => {
                let own = parts(f, of[0]);
                f.is(of[2], 0) && parts(f, on).iter().all(|part| own.contains(part))
            }
            Op::Phi => {
                let home = f.insts[x.0 as usize].home;
                let head = self.seen.loops().iter().any(|l| l.header == home);
                !head
                    && f.blocks[home as usize].preds.iter().zip(of).all(|(&p, &a)| {
                        self.level(p, home) && (f.is(bare(f, a), 0) || holds(f, self.ways.known(p), on))
                    })
            }
            _ => false,
        }
    }

    fn added(&self, atomic: V) -> Option<V> {
        let f = self.seen.f;
        let total = bare(f, f.args(atomic)[1]);
        let plain = f.op(total) == Op::Reduce(Reduce::Add)
            && f.ty(total) == Ty::U32
            && f.insts[total.0 as usize].guard.is_none()
            && !self.seen.used(atomic);
        if !plain {
            return None;
        }
        let facts = self.ways.at(atomic);
        let mut told: Vec<V> = facts.iter().filter(|fact| *fact.1).map(|fact| *fact.0).collect();
        told.sort_unstable_by_key(|c| c.0);
        let (from, to) = (self.ways.spot(total).0, self.ways.spot(atomic).0);
        let guard = f.insts[atomic.0 as usize].guard;
        let sure = |elect: Elect| {
            self.together(elect.by, total)
                && guard.is_none_or(|guard| granted(f, guard, elect))
                && self.led(from, to, |c, on| {
                    let (c, held) = straight(f, c);
                    held == on && granted(f, c, elect)
                })
                && elect.on.is_none_or(|on| self.empty_without(f.args(total)[0], on))
        };
        told.into_iter().filter_map(|c| elects(f, c)).any(sure).then_some(total)
    }

    fn begun(&self, store: V, load: V) -> bool {
        let f = self.seen.f;
        let facts = self.ways.at(load);
        let home = self.ways.spot(store).0;
        let told = |c: V, on: bool| {
            let (c, held) = straight(f, c);
            let on = held == on;
            let any = f.op(c) == Op::AnyLane && f.insts[c.0 as usize].guard.is_none();
            facts.get(&c) == Some(&on) || on && any && holds(f, &facts, f.args(c)[0])
        };
        !self.seen.loops().iter().any(|l| l.has(home))
            && f.insts[store.0 as usize].guard.is_none_or(|guard| told(guard, true))
            && self.led(0, home, told)
    }

    fn gathered(&self, load: V, atomics: &[V]) -> Option<At> {
        let home = self.ways.spot(load).0;
        let mut b = home;
        loop {
            let past = |&atomic: &V| {
                let x = self.ways.spot(atomic).0;
                x != b && !reaches(self.seen.f, b, x, NOWHERE)
            };
            if !atomics.iter().all(past) || !self.level(b, home) {
                return None;
            }
            if !self.seen.partial(b) {
                return Some(b);
            }
            if b == 0 {
                return None;
            }
            b = self.seen.graph.idom[b as usize];
        }
    }
}

#[derive(Default)]
struct Word {
    stores: Vec<V>,
    atomics: Vec<V>,
    loads: Vec<V>,
}

fn sums(seen: &Seen) -> Option<Site> {
    let f = seen.f;
    let mut all: BTreeMap<u32, Word> = BTreeMap::new();
    for (_, v) in seen.body() {
        let op = f.op(v);
        if !shared(op) {
            continue;
        }
        let word = all.entry(f.constant(f.args(v)[0])?).or_default();
        match op {
            Op::LoadShared => word.loads.push(v),
            Op::StoreShared => word.stores.push(v),
            Op::SharedAtomic(Atomic::Add) => word.atomics.push(v),
            _ => return None,
        }
    }
    if all.is_empty() || all.len() as u32 * seen.threads() > MOST_WORDS {
        return None;
    }
    let ways = Ways::of(seen);
    let look = Look { seen, ways: &ways };
    let mut values = Vec::new();
    let mut words = vec![all.len() as u32];
    let mut homes = Vec::new();
    for word in all.values() {
        let &[store] = &word.stores[..] else { return None };
        if word.atomics.is_empty() {
            return None;
        }
        let start = f.constant(bare(f, f.args(store)[1]))?;
        if word.atomics.iter().chain(&word.loads).any(|&v| look.later(v, store)) {
            return None;
        }
        words.extend([start, word.atomics.len() as u32, word.loads.len() as u32]);
        values.push(store);
        for &atomic in &word.atomics {
            values.extend([atomic, look.added(atomic)?]);
        }
        for &load in &word.loads {
            if !look.begun(store, load) {
                return None;
            }
            values.push(load);
            homes.push(look.gathered(load, &word.atomics)?);
        }
    }
    words.extend(homes);
    Some(Site { values, words, ..Site::default() })
}

fn insert(f: &mut Func, past: V, list: &[V]) {
    let home = f.insts[past.0 as usize].home;
    let body = &mut f.blocks[home as usize].body;
    let spot = body.iter().position(|&v| v == past).map_or(body.len(), |spot| spot + 1);
    body.splice(spot..spot, list.iter().copied());
}

impl Idiom for Sums {
    fn name(&self) -> &'static str {
        "a group's total added lane by lane"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        if seen.opts.stage != ShaderStage::Compute || seen.threads() > seen.lanes() {
            return Vec::new();
        }
        sums(seen).into_iter().collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, opts: &ShaderOptions) -> Result<(), Refused> {
        let &[count, ref rest @ ..] = &site.words[..] else { return refuse("a total with no measure") };
        if rest.len() < 3 * count as usize {
            return refuse("a total with half a measure");
        }
        let (heads, homes) = rest.split_at(3 * count as usize);
        let mut values = site.values.iter().copied();
        let mut homes = homes.iter().copied();
        let index = f.u(Op::Input(Input::Index), &[]);
        let (by, zero) = (f.word(count), f.word(0));
        let row = f.u(Op::IMul, &[index, by]);
        let mut swaps = HashMap::default();
        let mut gone = Vec::new();
        for (k, word) in (0..count).zip(heads.chunks_exact(3)) {
            let place = f.word(k);
            let own = f.u(Op::IAdd, &[row, place]);
            let Some(store) = values.next() else { return refuse("a total that never starts") };
            gone.push(store);
            let first = f.raw(Op::StoreShared, Ty::None, Args::from_slice(&[own, zero]), 0);
            f.blocks[0].body.insert(0, first);
            for _ in 0..word[1] {
                let (Some(atomic), Some(total)) = (values.next(), values.next()) else {
                    return refuse("a total with nothing added");
                };
                gone.push(atomic);
                let home = f.insts[total.0 as usize].home;
                let value = f.args(total)[0];
                let held = f.raw(Op::LoadShared, Ty::U32, Args::from_slice(&[own]), home);
                let sum = f.u(Op::IAdd, &[held, value]);
                let kept = f.raw(Op::StoreShared, Ty::None, Args::from_slice(&[own, sum]), home);
                insert(f, total, &[held, kept]);
            }
            let start = f.word(word[0]);
            for _ in 0..word[2] {
                let (Some(load), Some(home)) = (values.next(), homes.next()) else {
                    return refuse("a total nobody reads");
                };
                gone.push(load);
                let held = f.raw(Op::LoadShared, Ty::U32, Args::from_slice(&[own]), home);
                let all = f.raw(Op::Reduce(Reduce::Add), Ty::U32, Args::from_slice(&[held]), home);
                f.blocks[home as usize].body.splice(0..0, [held, all]);
                swaps.insert(load, f.u(Op::IAdd, &[all, start]));
            }
        }
        for v in gone {
            let home = f.insts[v.0 as usize].home;
            f.blocks[home as usize].body.retain(|&x| x != v);
        }
        f.shared = Some(count * threads(f, opts));
        swap_values(f, &swaps);
        Ok(())
    }
}

use std::collections::BTreeSet;
use crate::lane::maps::{HashMap, HashSet};

use super::super::flow::swap_values;
use super::super::ir::*;
use super::super::{Refused, refuse};
use super::corpo_slots::{first, held, index, last, shared, words};
use super::corpo_ways::Ways;
use super::{Idiom, Seen, Site, straight};
use crate::spirv::{ShaderOptions, ShaderStage};

const WARP: u32 = 32;
const FEWEST_LEAVES: usize = 8;
const MOST_LEAVES: usize = 4096;
const MOST_SLOTS: usize = 512;

pub(super) const KINDS: [(Op, Reduce, u32); 9] = [
    (Op::FMin, Reduce::Min, 0x7f80_0000),
    (Op::FMax, Reduce::Max, 0xff80_0000),
    (Op::UMin, Reduce::UMin, u32::MAX),
    (Op::UMax, Reduce::UMax, 0),
    (Op::SMin, Reduce::SMin, i32::MAX as u32),
    (Op::SMax, Reduce::SMax, i32::MIN as u32),
    (Op::IAdd, Reduce::Add, 0),
    (Op::And, Reduce::And, u32::MAX),
    (Op::Or, Reduce::Or, 0),
];

pub(super) struct Trees;
pub(super) struct Unread;
pub(super) struct Waits;
pub(super) struct Hollows;

pub(super) fn bare(f: &Func, mut v: V) -> V {
    while f.op(v) == Op::Bits {
        v = f.args(v)[0];
    }
    v
}

fn by_index(f: &Func, c: V, on: bool) -> bool {
    let (c, held) = straight(f, c);
    match f.op(c) {
        Op::UCmp(cmp) => {
            let &[a, b] = f.args(c) else { return false };
            let told = match if held == on { cmp } else { cmp.inverse() } {
                Cmp::Lt | Cmp::Le => f.constant(b).is_some(),
                Cmp::Eq => f.is(b, 0),
                _ => false,
            };
            told && index(f, a)
        }
        Op::BAnd => held == on && f.args(c).iter().all(|&part| by_index(f, part, true)),
        _ => false,
    }
}

pub(super) struct Slot {
    pub v: V,
    pub home: At,
    pub start: u32,
    pub step: Option<u32>,
    pub count: u32,
    pub last: u32,
}

impl Slot {
    fn of(seen: &Seen, ways: &Ways, v: V) -> Self {
        let f = seen.f;
        let home = f.insts[v.0 as usize].home;
        let count = first(&ways.at(v), f, seen.threads());
        let known = words(f, f.args(v)[0]).and_then(|sum| {
            let last = last(f, &sum, count).filter(|&last| last < held(seen))?;
            Some((sum, last))
        });
        let Some((sum, last)) = known else {
            return Self { v, home, start: 0, step: None, count, last: u32::MAX };
        };
        let step = match sum.terms[..] {
            [] => Some(0),
            [(at, by)] if index(f, at) => Some(by),
            _ => None,
        };
        Self { v, home, start: sum.fixed, step, count, last }
    }

    fn reaches(&self, place: u32) -> bool {
        let within = self.start <= place && place <= self.last;
        within
            && match self.step {
                Some(0) => place == self.start,
                Some(step) => (place - self.start) % step == 0,
                None => true,
            }
    }

    fn thread(&self, place: u32) -> Option<u32> {
        match self.step? {
            0 => (self.count == 1).then_some(0),
            step => Some((place - self.start) / step),
        }
    }

    fn place(&self, thread: u32) -> Option<u32> {
        (thread < self.count).then_some(self.start + self.step? * thread)
    }

    fn meets(&self, other: &Self) -> bool {
        if self.last < other.start || other.last < self.start {
            return false;
        }
        match (self.step, other.step) {
            (Some(a), Some(b)) => {
                let grain = divisor(a, b);
                grain == 0 && self.start == other.start || grain != 0 && self.start.abs_diff(other.start) % grain == 0
            }
            _ => true,
        }
    }
}

fn divisor(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { divisor(b, a % b) }
}

pub(super) struct Room<'s, 'a> {
    pub seen: &'s Seen<'a>,
    pub ways: &'s Ways<'s>,
    pub slots: Vec<Slot>,
    waits: Vec<V>,
}

impl<'s, 'a> Room<'s, 'a> {
    pub fn of(seen: &'s Seen<'a>, ways: &'s Ways<'s>) -> Self {
        let f = seen.f;
        let slots = seen.body().filter(|&(_, v)| shared(f.op(v))).map(|(_, v)| Slot::of(seen, ways, v)).collect();
        let waits = seen.body().map(|(_, v)| v).filter(|&v| f.op(v) == Op::Barrier).collect();
        Self { seen, ways, slots, waits }
    }

    pub fn find(&self, v: V) -> Option<usize> {
        self.slots.iter().position(|slot| slot.v == v)
    }

    fn turns(&self, b: At) -> bool {
        self.seen.loops().iter().any(|l| l.has(b))
    }

    fn waited(&self, from: &Slot, to: &Slot) -> bool {
        self.ways.waited(&self.waits, from.v, to.v)
    }

    fn open(&self, from: &Slot, to: At) -> bool {
        let f = self.seen.f;
        let guard = f.insts[from.v.0 as usize].guard;
        if guard.is_some_and(|guard| !by_index(f, guard, true)) {
            return false;
        }
        let mut b = from.home;
        while !self.seen.graph.dominates(b, to) {
            if b == 0 {
                return false;
            }
            let top = self.seen.graph.idom[b as usize];
            if !self.ways.follows(top, b) {
                let End::If(c, yes, no) = f.blocks[top as usize].end else { return false };
                if yes == no || f.blocks[b as usize].preds != [top] || !by_index(f, c, yes == b) {
                    return false;
                }
            }
            b = top;
        }
        true
    }

    pub fn writer(&self, load: usize, place: u32) -> Option<(usize, u32)> {
        let to = &self.slots[load];
        let (k, from) = self.slots[..load]
            .iter()
            .enumerate()
            .rev()
            .find(|(_, slot)| self.seen.f.op(slot.v) != Op::LoadShared && slot.reaches(place))?;
        let sure = self.seen.f.op(from.v) == Op::StoreShared
            && !self.turns(from.home)
            && !self.turns(to.home)
            && self.waited(from, to)
            && self.open(from, to.home);
        let thread = from.thread(place)?;
        sure.then_some((k, thread))
    }

    fn leaves(&self, v: V, kind: Op, thread: u32, tops: &mut Vec<usize>, out: &mut Vec<(usize, u32)>) -> Option<()> {
        let f = self.seen.f;
        let v = bare(f, v);
        if f.op(v) == Op::LoadShared {
            let load = self.find(v)?;
            let (from, by) = self.writer(load, self.slots[load].place(thread)?)?;
            tops.push(load);
            let value = bare(f, f.args(self.slots[from].v)[1]);
            let known = out.len();
            let inner = f.op(value) == kind && self.leaves(value, kind, by, &mut Vec::new(), out).is_some();
            if !inner {
                out.truncate(known);
                out.push((from, by));
            }
            return (out.len() <= MOST_LEAVES).then_some(());
        }
        if f.op(v) != kind {
            return None;
        }
        let &[a, b] = f.args(v) else { return None };
        self.leaves(a, kind, thread, tops, out)?;
        self.leaves(b, kind, thread, tops, out)
    }

    fn tree(&self, root: V) -> Option<Tree> {
        let f = self.seen.f;
        let kinds = if f.op(root) == Op::LoadShared {
            let load = self.find(root)?;
            let (from, _) = self.writer(load, self.slots[load].place(0)?)?;
            f.op(bare(f, f.args(self.slots[from].v)[1]))
        } else {
            f.op(root)
        };
        let kind = KINDS.iter().position(|kind| kind.0 == kinds)?;
        let (mut tops, mut leaves) = (Vec::new(), Vec::new());
        self.leaves(root, kinds, 0, &mut tops, &mut leaves)?;
        if leaves.len() < FEWEST_LEAVES || tops.iter().any(|&top| self.slots[top].step != Some(0)) {
            return None;
        }
        let from = leaves[0].0;
        let leaf = &self.slots[from];
        let all: BTreeSet<u32> = leaves.iter().map(|leaf| leaf.1).collect();
        let whole = leaves.iter().all(|leaf| leaf.0 == from)
            && all.len() as u32 == leaf.count
            && all.last().is_some_and(|&last| last < leaf.count)
            && (KINDS[kind].1 != Reduce::Add || leaves.len() == all.len());
        let guarded = f.insts[leaf.v.0 as usize].guard.is_some();
        let top = tops.into_iter().max()?;
        (whole && !guarded).then_some(Tree { root, kind, leaf: from, top })
    }
}

struct Tree {
    root: V,
    kind: usize,
    leaf: usize,
    top: usize,
}

fn joined(seen: &Seen, leaf: &Slot, top: &Slot) -> Option<At> {
    let f = seen.f;
    let join = match f.blocks[leaf.home as usize].end {
        _ if leaf.count == seen.threads() => leaf.home,
        End::Jump(join) if f.blocks[join as usize].preds.len() == 2 => join,
        _ => return None,
    };
    (!seen.partial(join) && seen.graph.dominates(join, top.home)).then_some(join)
}

impl Idiom for Trees {
    fn name(&self) -> &'static str {
        "a group reduced warp by warp"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        if seen.opts.stage != ShaderStage::Compute || !seen.threads().is_multiple_of(WARP) {
            return Vec::new();
        }
        if seen.body().filter(|&(_, v)| f.op(v) == Op::StoreShared).count() < 2 {
            return Vec::new();
        }
        let ways = Ways::of(seen);
        let room = Room::of(seen, &ways);
        if room.slots.len() > MOST_SLOTS {
            return Vec::new();
        }
        let gathers = |v: V| f.op(v) == Op::LoadShared || KINDS.iter().any(|kind| kind.0 == f.op(v)) && f.args(v).len() == 2;
        let list = (0..f.insts.len() as u32).map(V).filter(|&v| seen.live[v.0 as usize] && gathers(v));
        let trees: Vec<Tree> = list.filter_map(|v| room.tree(v)).collect();
        let inner: HashSet<V> = trees
            .iter()
            .filter(|tree| f.op(tree.root) != Op::LoadShared)
            .flat_map(|tree| f.args(tree.root).iter().map(|&a| bare(f, a)))
            .collect();
        trees
            .into_iter()
            .filter(|tree| !inner.contains(&tree.root))
            .filter_map(|tree| {
                let (leaf, top) = (&room.slots[tree.leaf], &room.slots[tree.top]);
                let join = joined(seen, leaf, top)?;
                let words = vec![tree.kind as u32, seen.threads() / WARP];
                Some(Site { entry: leaf.home, exit: join, values: vec![tree.root, leaf.v, top.v], words })
            })
            .collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, opts: &ShaderOptions) -> Result<(), Refused> {
        let &[kind, warps] = &site.words[..] else { return refuse("a tree with no measure") };
        let &[root, leaf, top] = &site.values[..] else { return refuse("a tree with no root") };
        let (home, join) = (site.entry, site.exit);
        let (op, how, none) = KINDS[kind as usize];
        let ty = if matches!(op, Op::FMin | Op::FMax) { Ty::F32 } else { Ty::U32 };
        let value = f.args(leaf)[1];
        let value = f.cast(value, ty);
        let (value, mut spot) = if home == join {
            let spot = f.blocks[home as usize].body.iter().position(|&v| v == leaf);
            let Some(spot) = spot else { return refuse("a tree with no leaves") };
            (value, spot + 1)
        } else {
            let empty = if ty == Ty::F32 { f.float_bits(none) } else { f.word(none) };
            let phi = f.phi(join, ty);
            let args = f.blocks[join as usize].preds.iter().map(|&p| if p == home { value } else { empty }).collect();
            f.insts[phi.0 as usize].args = args;
            (phi, 0)
        };
        let how = if f.paired { Op::ReduceHalf(how) } else { Op::Reduce(how) };
        let own = f.raw(how, ty, Args::from_slice(&[value]), join);
        f.blocks[join as usize].body.insert(spot, own);
        spot += 1;
        let mut all = own;
        if warps > 1 {
            let start = f.shared.unwrap_or(opts.lds_bytes / 4);
            f.shared = Some(start + warps);
            let index = f.u(Op::Input(Input::Index), &[]);
            let [five, last, zero, base] = [5, WARP - 1, 0, start].map(|k| f.word(k));
            let warp = f.u(Op::Shr, &[index, five]);
            let place = f.u(Op::IAdd, &[warp, base]);
            let lane = f.u(Op::And, &[index, last]);
            let lead = f.b(Op::UCmp(Cmp::Eq), &[lane, zero]);
            let word = f.cast(own, Ty::U32);
            let store = f.raw(Op::StoreShared, Ty::None, Args::from_slice(&[place, word]), join);
            f.only_where(store, Some(lead));
            f.blocks[join as usize].body.insert(spot, store);
            let block = f.insts[top.0 as usize].home;
            let Some(mut near) = f.blocks[block as usize].body.iter().position(|&v| v == top) else {
                return refuse("a tree nobody reads");
            };
            for warp in 0..warps {
                let place = f.word(start + warp);
                let load = f.raw(Op::LoadShared, Ty::U32, Args::from_slice(&[place]), block);
                f.blocks[block as usize].body.insert(near, load);
                near += 1;
                let next = f.cast(load, ty);
                all = if warp == 0 { next } else { f.pure(op, ty, &[all, next]) };
            }
        }
        let to = f.ty(root);
        let all = f.cast(all, to);
        swap_values(f, &HashMap::from_iter([(root, all)]));
        Ok(())
    }
}

fn unread(seen: &Seen) -> Vec<V> {
    let f = seen.f;
    let ways = Ways::of(seen);
    let room = Room::of(seen, &ways);
    let mut dead: HashSet<V> = HashSet::default();
    loop {
        let mut stack: Vec<V> = Vec::new();
        for (_, v) in seen.body().filter(|&(_, v)| f.op(v).writes() && !dead.contains(&v)) {
            let inst = &f.insts[v.0 as usize];
            stack.extend(inst.args.iter().chain(&inst.guard).copied());
        }
        for &b in &seen.graph.order {
            if let End::If(c, ..) = f.blocks[b as usize].end {
                stack.push(c);
            }
        }
        let mut need = HashSet::default();
        while let Some(v) = stack.pop() {
            if need.insert(v) {
                let inst = &f.insts[v.0 as usize];
                stack.extend(inst.args.iter().chain(&inst.guard).copied());
            }
        }
        let heard = |slot: &Slot| {
            room.slots.iter().any(|other| match f.op(other.v) {
                Op::LoadShared => need.contains(&other.v) && slot.meets(other),
                Op::SharedAtomic(_) => slot.meets(other),
                _ => false,
            })
        };
        let more: Vec<V> = room
            .slots
            .iter()
            .filter(|&slot| f.op(slot.v) == Op::StoreShared && !dead.contains(&slot.v) && !heard(slot))
            .map(|slot| slot.v)
            .collect();
        if more.is_empty() {
            break;
        }
        dead.extend(more);
    }
    room.slots.iter().map(|slot| slot.v).filter(|v| dead.contains(v)).collect()
}

impl Idiom for Unread {
    fn name(&self) -> &'static str {
        "group memory nobody reads"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        if seen.opts.stage != ShaderStage::Compute || !seen.body().any(|(_, v)| seen.f.op(v) == Op::StoreShared) {
            return Vec::new();
        }
        let values = unread(seen);
        if values.is_empty() { Vec::new() } else { vec![Site { values, ..Site::default() }] }
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        for &v in &site.values {
            let home = f.insts[v.0 as usize].home;
            f.blocks[home as usize].body.retain(|&held| held != v);
        }
        Ok(())
    }
}

fn touches(op: Op) -> bool {
    op.reads() || op.writes() && !matches!(op, Op::Barrier | Op::Fence)
}

fn waited(f: &Func, body: &[V]) -> Option<bool> {
    body.iter().rev().find_map(|&v| match f.op(v) {
        Op::Barrier => Some(true),
        op if touches(op) => Some(false),
        _ => None,
    })
}

fn idle(seen: &Seen, b: At, k: usize) -> bool {
    let f = seen.f;
    if let Some(waited) = waited(f, &f.blocks[b as usize].body[..k]) {
        return waited;
    }
    let mut stack = f.blocks[b as usize].preds.clone();
    let mut met = HashSet::default();
    while let Some(x) = stack.pop() {
        if !seen.graph.reached(x) || !met.insert(x) {
            continue;
        }
        match waited(f, &f.blocks[x as usize].body) {
            Some(true) => {}
            Some(false) => return false,
            None => stack.extend(f.blocks[x as usize].preds.iter().copied()),
        }
    }
    true
}

fn hollow(seen: &Seen, b: At) -> Option<At> {
    let f = seen.f;
    let End::If(_, yes, no) = f.blocks[b as usize].end else { return None };
    [(yes, no), (no, yes)].into_iter().find_map(|(go, join)| {
        let way = &f.blocks[go as usize];
        let empty = go != join && way.end == End::Jump(join) && way.preds == [b] && way.body.is_empty() && way.phis.is_empty();
        let preds = &f.blocks[join as usize].preds;
        let from = |p: At| preds.iter().position(|&x| x == p);
        let (Some(there), Some(here)) = (from(go), from(b)) else { return None };
        let same = |p: &V| !seen.live[p.0 as usize] || f.args(*p)[there] == f.args(*p)[here];
        (empty && f.blocks[join as usize].phis.iter().all(same)).then_some(join)
    })
}

impl Idiom for Hollows {
    fn name(&self) -> &'static str {
        "a branch around nothing"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let order = seen.graph.order.iter();
        order.filter_map(|&b| hollow(seen, b).map(|join| Site { entry: b, exit: join, ..Site::default() })).collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        f.blocks[site.entry as usize].end = End::Jump(site.exit);
        Ok(())
    }
}

impl Idiom for Waits {
    fn name(&self) -> &'static str {
        "a wait with nothing to wait for"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        let mut out = Vec::new();
        for &b in &seen.graph.order {
            for (k, &v) in f.blocks[b as usize].body.iter().enumerate() {
                if f.op(v) == Op::Barrier && idle(seen, b, k) {
                    out.push(Site { entry: b, values: vec![v], ..Site::default() });
                }
            }
        }
        out
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        f.blocks[site.entry as usize].body.retain(|v| !site.values.contains(v));
        Ok(())
    }
}

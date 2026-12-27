use std::collections::BTreeMap;
use crate::lane::maps::HashSet;

use super::super::graph::Loop;
use super::super::ir::*;
use super::super::pass::Among;
use super::Seen;
use crate::spirv::indexed_abi::{SDIM_1D, SDIM_2D_ARRAY, SDIM_2DMS, SDIM_2DMS_ARRAY, SDIM_3D};

const DEEP: u32 = 24;
const MOST_TURNS: u64 = 1 << 20;

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(in crate::lane) struct Sum {
    pub terms: Vec<(V, u32)>,
    pub fixed: u32,
}

impl Sum {
    pub fn of(f: &Func, v: V) -> Self {
        let mut terms = BTreeMap::new();
        let mut fixed = 0;
        gather(f, v, 1, DEEP, &mut terms, &mut fixed);
        Self { terms: terms.into_iter().filter(|term| term.1 != 0).collect(), fixed }
    }

    pub fn only(&self) -> Option<(V, u32)> {
        if let [term] = self.terms[..] { Some(term) } else { None }
    }

    pub fn build(&self, f: &mut Func) -> V {
        let mut all: Option<V> = None;
        for &(v, by) in &self.terms {
            let part = match by {
                1 => v,
                by if by.is_power_of_two() => {
                    let n = f.word(by.trailing_zeros());
                    f.u(Op::Shl, &[v, n])
                }
                by => {
                    let by = f.word(by);
                    f.u(Op::IMul, &[v, by])
                }
            };
            all = Some(all.map_or(part, |all| f.u(Op::IAdd, &[all, part])));
        }
        let fixed = f.word(self.fixed);
        match all {
            Some(all) if self.fixed == 0 => all,
            Some(all) => f.u(Op::IAdd, &[all, fixed]),
            None => fixed,
        }
    }
}

fn gather(f: &Func, v: V, by: u32, depth: u32, terms: &mut BTreeMap<V, u32>, fixed: &mut u32) {
    if let Some(k) = f.constant(v) {
        *fixed = fixed.wrapping_add(k.wrapping_mul(by));
        return;
    }
    let of = f.args(v);
    if depth != 0 && f.ty(v) == Ty::U32 {
        let next = depth - 1;
        match f.op(v) {
            Op::IAdd => {
                gather(f, of[0], by, next, terms, fixed);
                return gather(f, of[1], by, next, terms, fixed);
            }
            Op::ISub => {
                gather(f, of[0], by, next, terms, fixed);
                return gather(f, of[1], by.wrapping_neg(), next, terms, fixed);
            }
            Op::Or if f.zeros(of[0], 8) | f.zeros(of[1], 8) == u32::MAX => {
                gather(f, of[0], by, next, terms, fixed);
                return gather(f, of[1], by, next, terms, fixed);
            }
            Op::IMul => {
                for (x, k) in [(of[0], of[1]), (of[1], of[0])] {
                    if let Some(k) = f.constant(k) {
                        return gather(f, x, by.wrapping_mul(k), next, terms, fixed);
                    }
                }
            }
            Op::Shl => {
                if let Some(n) = f.constant(of[1]).filter(|&n| n < 32) {
                    return gather(f, of[0], by.wrapping_mul(1 << n), next, terms, fixed);
                }
            }
            Op::Shr if f.most(of[0], 8) != u32::MAX => {
                if let Some(n) = f.constant(of[1]).filter(|&n| n < 32) {
                    let whole = |k: u32| k & ((1 << n) - 1) == 0;
                    let (mut inner, mut first) = (BTreeMap::new(), 0);
                    gather(f, of[0], 1, next, &mut inner, &mut first);
                    if whole(first) && inner.values().all(|&k| whole(k)) {
                        *fixed = fixed.wrapping_add((first >> n).wrapping_mul(by));
                        for (v, k) in inner {
                            let slot = terms.entry(v).or_insert(0);
                            *slot = slot.wrapping_add((k >> n).wrapping_mul(by));
                        }
                        return;
                    }
                }
            }
            _ => {}
        }
    }
    let slot = terms.entry(v).or_insert(0);
    *slot = slot.wrapping_add(by);
}

#[derive(Clone, Debug)]
pub(in crate::lane) struct Counter {
    pub phi: V,
    pub start: V,
    pub step: u32,
}

#[derive(Clone, Debug)]
pub(in crate::lane) struct Count {
    pub counter: V,
    pub limit: V,
    pub past: bool,
    pub test: At,
    pub turns: Option<u32>,
    pub most: Option<u32>,
}

#[derive(Clone, Debug)]
pub(in crate::lane) struct Turns {
    pub header: At,
    pub latches: Vec<At>,
    pub blocks: Vec<At>,
    pub inside: Vec<bool>,
    pub before: Option<At>,
    pub exits: Vec<(At, At)>,
    pub depth: u32,
    pub counters: Vec<Counter>,
    pub count: Option<Count>,
}

impl Turns {
    pub fn has(&self, b: At) -> bool {
        self.inside.get(b as usize).copied().unwrap_or(false)
    }

    pub fn counter(&self, v: V) -> Option<&Counter> {
        self.counters.iter().find(|c| c.phi == v)
    }

    pub fn once(&self, seen: &Seen, b: At) -> bool {
        self.latches.iter().all(|&l| seen.graph.dominates(b, l))
    }

    pub fn holds(&self, seen: &Seen, v: V) -> bool {
        !self.has(seen.early(v)) || seen.f.constant(v).is_some()
    }
}

pub(super) fn turns(seen: &Seen) -> Vec<Turns> {
    let f = seen.f;
    let all = seen.graph.loops(f);
    let depth = |b: At| all.iter().filter(|l| l.has(b)).count() as u32;
    all.iter().map(|l| turn(seen, l, depth(l.header))).collect()
}

fn turn(seen: &Seen, l: &Loop, depth: u32) -> Turns {
    let (f, g) = (seen.f, &seen.graph);
    let blocks: Vec<At> = g.order.iter().copied().filter(|&b| l.has(b)).collect();
    let outside: Vec<At> =
        f.blocks[l.header as usize].preds.iter().copied().filter(|&p| g.reached(p) && !l.has(p)).collect();
    let mut exits = Vec::new();
    for &b in &blocks {
        exits.extend(successors(f.blocks[b as usize].end).into_iter().filter(|&to| !l.has(to)).map(|to| (b, to)));
    }
    let mut out = Turns {
        header: l.header,
        latches: l.latches.clone(),
        blocks,
        inside: l.inside.clone(),
        before: if let [only] = outside[..] { Some(only) } else { None },
        exits,
        depth,
        counters: Vec::new(),
        count: None,
    };
    let Some(before) = out.before else { return out };
    let header = &f.blocks[l.header as usize];
    for &phi in header.phis.iter().filter(|p| seen.live[p.0 as usize]) {
        let from = |b: At| header.preds.iter().position(|&p| p == b).map(|k| f.args(phi)[k]);
        let Some(start) = from(before) else { continue };
        let nexts: HashSet<V> = l.latches.iter().filter_map(|&b| from(b)).collect();
        let Some(&next) = nexts.iter().next().filter(|_| nexts.len() == 1) else { continue };
        if f.ty(phi) == Ty::U32 {
            let sum = Sum::of(f, next);
            if sum.only() == Some((phi, 1)) {
                out.counters.push(Counter { phi, start, step: sum.fixed });
            }
        }
    }
    out.count = count(seen, &out);
    out
}

fn count(seen: &Seen, l: &Turns) -> Option<Count> {
    let f = seen.f;
    for &(test, _) in &l.exits {
        let End::If(c, yes, no) = f.blocks[test as usize].end else { continue };
        let (c, on) = super::straight(f, c);
        let stays = l.has(if on { yes } else { no });
        let (op, signed) = match f.op(c) {
            Op::UCmp(op) => (op, false),
            Op::SCmp(op) => (op, true),
            _ => continue,
        };
        let op = if stays { op } else { op.inverse() };
        let of = f.args(c);
        for (moving, limit, cmp) in [(of[0], of[1], op), (of[1], of[0], op.swapped())] {
            let sum = Sum::of(f, moving);
            let Some((phi, 1)) = sum.only() else { continue };
            let Some(counter) = l.counter(phi) else { continue };
            let past = moving != phi && sum.fixed == counter.step;
            if moving != phi && !past {
                continue;
            }
            let most = told(f, counter, limit, cmp, signed, past, l.once(seen, test));
            let turns = most.filter(|_| l.once_from(f, test));
            return Some(Count { counter: phi, limit, past, test, turns, most });
        }
    }
    None
}

impl Turns {
    fn once_from(&self, f: &Func, test: At) -> bool {
        self.exits.iter().all(|e| e.0 == test) && matches!(f.blocks[test as usize].end, End::If(..))
    }
}

fn told(f: &Func, counter: &Counter, limit: V, cmp: Cmp, signed: bool, past: bool, only: bool) -> Option<u32> {
    let (start, limit) = (f.constant(counter.start)?, f.constant(limit)?);
    if !only {
        return None;
    }
    let mut at = start;
    let mut turns = 0u64;
    loop {
        let tested = if past { at.wrapping_add(counter.step) } else { at };
        let on = if signed { cmp.holds(tested as i32, limit as i32) } else { cmp.holds(tested, limit) };
        if !on {
            return u32::try_from(turns + u64::from(past)).ok();
        }
        turns += 1;
        if turns > MOST_TURNS {
            return None;
        }
        at = at.wrapping_add(counter.step);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::lane) enum Does {
    Read,
    Write,
    Atomic(Atomic),
}

#[derive(Clone, Debug)]
pub(in crate::lane) enum Place {
    Buffer { base: V, index: Option<V> },
    Shared { at: V },
    Cell { cell: V, at: V },
    Image { image: V, at: Args },
}

#[derive(Clone, Debug)]
pub(in crate::lane) struct Touch {
    pub by: V,
    pub home: At,
    pub place: Place,
    pub does: Does,
    pub inside: Option<V>,
    pub values: Args,
}

fn stored(dim: u8) -> usize {
    match u32::from(dim) {
        SDIM_1D => 1,
        SDIM_3D | SDIM_2D_ARRAY | SDIM_2DMS_ARRAY => 3,
        _ => 2,
    }
}

fn fetched(dim: u8) -> usize {
    stored(dim) + usize::from(matches!(u32::from(dim), SDIM_2DMS | SDIM_2DMS_ARRAY))
}

fn buffer(f: &Func, at: V) -> Place {
    let mut base = at;
    while f.op(base) == Op::Add64 && f.constant(f.args(base)[1]).is_some() {
        base = f.args(base)[0];
    }
    if f.op(base) == Op::Add64 {
        return Place::Buffer { base: f.args(base)[0], index: Some(f.args(base)[1]) };
    }
    Place::Buffer { base, index: None }
}

fn touch(f: &Func, home: At, v: V) -> Option<Touch> {
    let of = f.args(v);
    let args = |from: usize| Args::from_slice(of.get(from..).unwrap_or(&[]));
    let image = |n: usize| Place::Image { image: of[0], at: Args::from_slice(&of[1..1 + n]) };
    let made = |place: Place, does: Does, inside: Option<V>, values: Args| Some(Touch { by: v, home, place, does, inside, values });
    match f.op(v) {
        Op::Memory { .. } => made(buffer(f, of[0]), Does::Read, Some(of[1]), Args::new()),
        Op::StoreMemory { .. } => made(buffer(f, of[0]), Does::Write, Some(of[1]), args(2)),
        Op::BufferAtomic(op) => made(buffer(f, of[0]), Does::Atomic(op), Some(of[1]), args(2)),
        Op::LoadShared => made(Place::Shared { at: of[0] }, Does::Read, None, Args::new()),
        Op::StoreShared => made(Place::Shared { at: of[0] }, Does::Write, None, args(1)),
        Op::SharedAtomic(op) => made(Place::Shared { at: of[0] }, Does::Atomic(op), None, args(1)),
        Op::Typed { .. } => made(Place::Cell { cell: of[0], at: of[1] }, Does::Read, None, Args::new()),
        Op::StoreTyped { .. } => made(Place::Cell { cell: of[0], at: of[1] }, Does::Write, None, args(2)),
        Op::Fetch { dim, .. } => made(image(fetched(dim)), Does::Read, None, args(1 + fetched(dim))),
        Op::ImageRead { dim, .. } => made(image(stored(dim)), Does::Read, None, Args::new()),
        Op::ImageWrite { dim, .. } => made(image(stored(dim)), Does::Write, None, args(1 + stored(dim))),
        Op::ImageAtomic { op, .. } => {
            let n = of.len() - 2 - usize::from(op == Atomic::CmpSwap);
            made(image(n), Does::Atomic(op), None, args(1 + n))
        }
        _ => None,
    }
}

pub(in crate::lane) fn touches(seen: &Seen) -> Vec<Touch> {
    seen.body().filter_map(|(b, v)| touch(seen.f, b, v)).collect()
}

#[derive(Clone, Debug)]
pub(in crate::lane) struct Tally {
    pub by: V,
    pub op: Atomic,
    pub value: V,
    pub read: bool,
    pub one_place: bool,
}

pub(super) fn tallies(seen: &Seen) -> Vec<Tally> {
    let even = |v: V| seen.even(v, Among::Wave);
    let mut out = Vec::new();
    for touch in seen.touches() {
        let Does::Atomic(op) = touch.does else { continue };
        if matches!(op, Atomic::Swap | Atomic::CmpSwap) {
            continue;
        }
        let place = match &touch.place {
            Place::Shared { at } => even(*at),
            Place::Cell { cell, at } => even(*cell) && even(*at),
            Place::Buffer { base, index, .. } => even(*base) && index.is_none_or(even),
            Place::Image { image, at, .. } => even(*image) && at.iter().all(|&a| even(a)),
        };
        let one_place = place && touch.inside.is_none_or(even);
        out.push(Tally { by: touch.by, op, value: touch.values[0], read: seen.used(touch.by), one_place });
    }
    out
}

pub(in crate::lane) fn reaches(f: &Func, from: At, to: At, past: At) -> bool {
    let mut stack: Vec<At> = successors(f.blocks[from as usize].end).to_vec();
    let mut seen = HashSet::default();
    while let Some(b) = stack.pop() {
        if b == to {
            return true;
        }
        if b != past && seen.insert(b) {
            stack.extend(successors(f.blocks[b as usize].end));
        }
    }
    false
}

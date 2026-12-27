use std::cell::RefCell;
use std::collections::BTreeSet;
use crate::lane::maps::{HashMap, HashSet};
use std::rc::Rc;

use smallvec::SmallVec;

use super::super::flow::{split, swap_values};
use super::super::ir::*;
use super::super::pass::{Among, Facts, learn};
use super::super::{Refused, refuse};
use super::corpo_flat::below;
use super::corpo_ways::{Ways, fails, holds};
use super::luz_tables::whole;
use super::{Idiom, Place, Seen, Site};
use crate::spirv::{ShaderOptions, ShaderStage};

const WARP: u32 = 32;
const MOST_TURNS: u32 = 6;
const DEEP: u32 = 48;
const MOST_STEPS: usize = 4096;

pub(super) struct Ahead;

type Literal = (V, bool);

fn adds(op: Op) -> bool {
    matches!(op, Op::BufferAtomic(Atomic::Add | Atomic::Sub))
}

fn elects(op: Op) -> bool {
    matches!(op, Op::HalfMask | Op::Reduce(Reduce::UMin))
}

fn known(f: &Func, facts: &Facts, (v, on): Literal) -> bool {
    if on { holds(f, facts, v) } else { fails(f, facts, v) }
}

fn spread(f: &Func, list: Vec<Literal>) -> Vec<Literal> {
    let mut out = BTreeSet::new();
    let mut stack = list;
    while let Some((v, on)) = stack.pop() {
        match (f.op(v), on) {
            (Op::BNot, _) => stack.push((f.args(v)[0], !on)),
            (Op::BAnd, true) | (Op::BOr, false) => stack.extend(f.args(v).iter().map(|&a| (a, on))),
            _ if f.constant(v) == Some(u32::from(on)) => {}
            _ => {
                out.insert((v, on));
            }
        }
    }
    out.into_iter().collect()
}

fn trail(seen: &Seen, ways: &Ways, top: At, to: At) -> Option<Vec<Literal>> {
    let f = seen.f;
    let mut out = Vec::new();
    let mut b = to;
    while b != top {
        if b == 0 {
            return None;
        }
        let up = seen.graph.idom[b as usize];
        if !ways.follows(up, b) {
            let End::If(c, yes, no) = f.blocks[up as usize].end else { return None };
            if yes == no || f.blocks[b as usize].preds != [up] {
                return None;
            }
            out.push((c, yes == b));
        }
        b = up;
    }
    Some(spread(f, out))
}

fn reached(seen: &Seen, ways: &Ways, top: At, v: V) -> Option<Vec<Literal>> {
    let inst = &seen.f.insts[v.0 as usize];
    let mut out = trail(seen, ways, top, inst.home)?;
    out.extend(inst.guard.map(|guard| (guard, true)));
    let f = seen.f;
    let all = spread(f, out);
    let told = |&(v, on): &Literal| {
        let own = f.op(v) == Op::AnyLane && f.insts[v.0 as usize].guard.is_none() && on;
        own && spread(f, vec![(f.args(v)[0], true)]).iter().all(|part| all.contains(part))
    };
    Some(all.iter().copied().filter(|one| !told(one)).collect())
}

type Row = Rc<[u64; 2 * WARP as usize]>;

struct Leader<'a> {
    f: &'a Func,
    facts: &'a Facts,
    by: V,
    first: u32,
    known: HashMap<V, Row>,
}

impl Leader<'_> {
    fn row(&mut self, v: V, depth: u32) -> Option<Row> {
        if let Some(row) = self.known.get(&v) {
            return Some(row.clone());
        }
        let f = self.f;
        let all = |of: &dyn Fn(u32) -> u64| Rc::new(std::array::from_fn(|lane| of(lane as u32)));
        let first = self.first;
        let row = if v == self.by {
            if f.op(v) == Op::HalfMask { all(&|_| 1 << first) } else { all(&|lane| u64::from(lane & WARP | first)) }
        } else if let Some(bits) = f.constant(v) {
            all(&|_| bits.into())
        } else if f.ty(v) == Ty::Bool && known(f, self.facts, (v, true)) {
            all(&|_| 1)
        } else if f.ty(v) == Ty::Bool && known(f, self.facts, (v, false)) {
            all(&|_| 0)
        } else {
            match f.op(v) {
                Op::Input(Input::LaneInWave) => all(&|lane| lane.into()),
                Op::Input(Input::Thread) => all(&|lane| (lane % WARP).into()),
                Op::Input(Input::Upper) => all(&|lane| (lane / WARP).into()),
                _ => {
                    let of = f.args(v);
                    if depth == 0 || f.insts[v.0 as usize].home != NOWHERE || of.is_empty() {
                        return None;
                    }
                    let rows = of.iter().map(|&a| self.row(a, depth - 1)).collect::<Option<Vec<Row>>>()?;
                    let mut out = [0; 2 * WARP as usize];
                    for (lane, slot) in (0u32..).zip(&mut out) {
                        let args: SmallVec<[u64; 4]> = rows.iter().map(|row| row[lane as usize]).collect();
                        *slot = self.cell(v, &args, lane)?;
                    }
                    Rc::new(out)
                }
            }
        };
        self.known.insert(v, row.clone());
        Some(row)
    }

    fn cell(&self, v: V, args: &[u64], lane: u32) -> Option<u64> {
        let f = self.f;
        let of = f.args(v);
        let masked = f.op(self.by) == Op::HalfMask && of.contains(&self.by);
        Some(match (f.op(v), args) {
            (Op::LowBit, &[word]) if word != 0 => word.trailing_zeros().into(),
            (Op::Join64, &[low, high]) => low | high << 32,
            (Op::Low64, &[word]) => word & u64::from(u32::MAX),
            (Op::High64, &[word]) => word >> 32,
            (Op::Shl64, &[word, by]) => word << (by & 63),
            (Op::LaneBit, words) => {
                let word = if lane < WARP { words[0] } else { *words.last()? };
                word >> (lane % WARP) & 1
            }
            (op, _) => {
                if masked && !(matches!(op, Op::UCmp(Cmp::Eq | Cmp::Ne)) && args.contains(&0)) {
                    return None;
                }
                let args: SmallVec<[u32; 4]> = args.iter().map(|&a| u32::try_from(a).ok()).collect::<Option<_>>()?;
                whole(op, &args)?.into()
            }
        })
    }
}

struct Judge<'s, 'a> {
    seen: &'s Seen<'a>,
    ways: &'s Ways<'s>,
    elected: RefCell<HashMap<V, Option<V>>>,
}

struct Read {
    by: V,
    of: V,
}

impl Judge<'_, '_> {
    fn even(&self, v: V) -> bool {
        self.seen.even(v, Among::Wave)
    }

    fn balloted(&self, by: V) -> Option<Facts> {
        let f = self.seen.f;
        let inst = &f.insts[by.0 as usize];
        let on = match inst.op {
            Op::HalfMask => inst.args[0],
            Op::Reduce(Reduce::UMin) => {
                let own = inst.args[0];
                let &[on, place, none] = f.args(own) else { return None };
                let fits = f.op(own) == Op::Select && f.op(place) == Op::Input(Input::LaneInWave) && f.is(none, u32::MAX);
                fits.then_some(on)?
            }
            _ => return None,
        };
        if inst.guard.is_some() {
            return None;
        }
        let mut facts = self.ways.at(by);
        learn(f, &mut facts, on, true);
        Some(facts)
    }

    fn uneven(&self, facts: &Facts) -> Vec<Literal> {
        facts.iter().map(|(&v, &on)| (v, on)).filter(|&(v, _)| !self.even(v)).collect()
    }

    fn elected(&self, atomic: V) -> Option<V> {
        if let Some(&known) = self.elected.borrow().get(&atomic) {
            return known;
        }
        let made = self.elects(atomic, &self.ways.at(atomic));
        self.elected.borrow_mut().insert(atomic, made);
        made
    }

    fn elects(&self, atomic: V, own: &Facts) -> Option<V> {
        let f = self.seen.f;
        let mut found = None;
        for (v, _) in self.uneven(own) {
            for leaf in below(f, v) {
                if elects(f.op(leaf)) && found.replace(leaf).is_some_and(|held| held != leaf) {
                    return None;
                }
            }
        }
        let by = found.filter(|&by| by != atomic)?;
        let facts = self.balloted(by)?;
        let extra: Vec<Literal> = self.uneven(own).into_iter().filter(|&one| !known(f, &facts, one)).collect();
        let sole = !extra.is_empty()
            && (0..WARP).all(|first| {
                let mut leader = Leader { f, facts: &facts, by, first, known: HashMap::default() };
                let mut all = [true; 2 * WARP as usize];
                for &(v, on) in &extra {
                    let Some(row) = leader.row(v, DEEP) else { return false };
                    all.iter_mut().zip(row.iter()).for_each(|(all, &value)| *all &= (value != 0) == on);
                }
                (0u32..).zip(all).all(|(lane, on)| on == (lane % WARP == first))
            });
        sole.then_some(by)
    }

    fn origin(&self, v: V, facts: &Facts, depth: u32) -> Option<V> {
        let (seen, f) = (self.seen, self.seen.f);
        let of = f.args(v);
        if depth == 0 {
            return None;
        }
        match f.op(v) {
            op if adds(op) => Some(v),
            Op::Bits => self.origin(of[0], facts, depth - 1),
            Op::Select if holds(f, facts, of[0]) => self.origin(of[1], facts, depth - 1),
            Op::Select if fails(f, facts, of[0]) => self.origin(of[2], facts, depth - 1),
            Op::Phi => {
                let home = f.insts[v.0 as usize].home;
                let top = seen.graph.idom[home as usize];
                let End::If(c, yes, no) = f.blocks[top as usize].end else { return None };
                if yes == no || seen.after(top) != home || seen.loops().iter().any(|l| l.header == home) {
                    return None;
                }
                let way = if holds(f, facts, c) { yes } else { fails(f, facts, c).then_some(no)? };
                let from = |p: At| if way == home { p == top } else { p != top && seen.graph.dominates(way, p) };
                let mut found = f.blocks[home as usize].preds.iter().zip(of).filter(|&(&p, _)| from(p)).map(|(_, &a)| a);
                let own = found.next().filter(|_| found.next().is_none())?;
                self.origin(own, facts, depth - 1)
            }
            _ => None,
        }
    }

    fn read(&self, by: V) -> Option<Read> {
        let f = self.seen.f;
        let own = f.args(by)[0];
        let at = self.ways.at(by);
        for of in sources(f, own) {
            let mut facts = self.ways.at(of);
            let Some(ballot) = self.elected(of) else { continue };
            let Some(asked) = self.balloted(ballot) else { continue };
            let spoken = |v: V, on: bool| on && f.op(v) == Op::AnyLane && f.insts[v.0 as usize].guard.is_none() && holds(f, &facts, f.args(v)[0]);
            let level = facts.iter().all(|(&v, &on)| !self.even(v) || known(f, &at, (v, on)) || spoken(v, on));
            let alike = self.uneven(&at).into_iter().all(|one| known(f, &asked, one)) && self.uneven(&asked).into_iter().all(|one| known(f, &at, one));
            if !level || !alike {
                continue;
            }
            facts.extend(at.iter().map(|(&v, &on)| (v, on)));
            if self.origin(own, &facts, DEEP) == Some(of) {
                return Some(Read { by, of });
            }
        }
        None
    }

    fn reads(&self) -> Vec<Read> {
        let firsts = self.seen.body().map(|(_, v)| v).filter(|&v| self.seen.f.op(v) == Op::First);
        firsts.filter_map(|v| self.read(v)).collect()
    }

    fn only_read(&self, atomic: V, firsts: &HashSet<V>) -> bool {
        let f = self.seen.f;
        let mut stack = vec![atomic];
        let mut met = HashSet::default();
        while let Some(v) = stack.pop() {
            if !met.insert(v) {
                continue;
            }
            let uses = self.seen.uses(v);
            if !uses.ends.is_empty() {
                return false;
            }
            for &u in &uses.values {
                let inst = &f.insts[u.0 as usize];
                if inst.guard == Some(v) {
                    return false;
                }
                if inst.home == NOWHERE || inst.op == Op::Phi {
                    stack.push(u);
                } else if !firsts.contains(&u) {
                    return false;
                }
            }
        }
        true
    }

    fn passes(&self, atomics: &[V], over: &[At], from: Option<(At, usize)>, firsts: &HashSet<V>) -> bool {
        let f = self.seen.f;
        let bases: HashSet<V> = atomics.iter().filter_map(|&v| self.base(v)).collect();
        if bases.is_empty() || atomics.iter().any(|&v| self.base(v).is_none()) {
            return false;
        }
        over.iter().all(|&b| {
            let start = from.filter(|from| from.0 == b).map_or(0, |from| from.1);
            f.blocks[b as usize].body[start..].iter().filter(|v| self.seen.live[v.0 as usize]).all(|&v| match f.op(v) {
                op if adds(op) => true,
                Op::StoreMemory { coherent: false, .. } => below(f, f.args(v)[0]).iter().any(|a| firsts.contains(a)),
                Op::StoreTyped { coherent: false, .. } => below(f, f.args(v)[1]).iter().any(|a| firsts.contains(a)),
                Op::Memory { coherent: false, .. } => self.base(v).is_some_and(|base| !bases.contains(&base)),
                Op::Typed { stored: false, coherent: false } | Op::Fetch { .. } | Op::Sample(_) => true,
                op => !op.writes() && !op.reads(),
            })
        })
    }

    fn base(&self, v: V) -> Option<V> {
        let touch = self.seen.touches().iter().find(|touch| touch.by == v)?;
        if let Place::Buffer { base, .. } = touch.place { Some(base) } else { None }
    }
}

fn sources(f: &Func, v: V) -> Vec<V> {
    let mut out = Vec::new();
    let mut met = HashSet::default();
    let mut stack = vec![v];
    while let Some(v) = stack.pop() {
        if met.len() > MOST_STEPS || !met.insert(v) {
            continue;
        }
        let inst = &f.insts[v.0 as usize];
        if adds(inst.op) {
            out.push(v);
        } else if matches!(inst.op, Op::Phi | Op::Bits) {
            stack.extend(inst.args.iter().rev().copied());
        } else if inst.op == Op::Select {
            stack.extend([inst.args[2], inst.args[1]]);
        }
    }
    out
}

struct Zone {
    top: At,
    after: Option<usize>,
    inside: HashSet<At>,
    before: Option<At>,
    counter: Option<(V, u32, u32)>,
    turns: u32,
}

impl Zone {
    fn of(seen: &Seen, ways: &Ways, site: &Site) -> Option<Self> {
        let f = seen.f;
        let &[turns, straight, ..] = &site.words[..] else { return None };
        if straight != 0 {
            let (top, spot) = ways.spot(site.values[0]);
            let inside = (0..f.blocks.len() as At).filter(|&b| b != top && seen.graph.reached(b) && seen.graph.dominates(top, b)).collect();
            return Some(Self { top, after: Some(spot + 1), inside, before: None, counter: None, turns });
        }
        let l = seen.loops().iter().find(|l| l.header == site.entry)?;
        let count = l.count.as_ref()?;
        let counter = l.counter(count.counter)?;
        let start = f.constant(counter.start)?;
        let inside = l.blocks.iter().copied().collect();
        Some(Self { top: site.entry, after: None, inside, before: l.before, counter: Some((counter.phi, start, counter.step)), turns })
    }
}

struct Rounds<'s, 'a> {
    seen: &'s Seen<'a>,
    ways: &'s Ways<'s>,
    zone: &'s Zone,
    at: At,
    leans: HashMap<V, bool>,
    memo: HashMap<(V, u32), V>,
    asked: HashMap<V, V>,
    loads: HashMap<(Op, Args, V), V>,
}

impl Rounds<'_, '_> {
    fn leans(&mut self, v: V) -> bool {
        if let Some(&known) = self.leans.get(&v) {
            return known;
        }
        let f = self.seen.f;
        let inst = &f.insts[v.0 as usize];
        let made = if inst.home == NOWHERE {
            inst.args.iter().any(|&a| self.leans(a))
        } else {
            let late = self.zone.after.is_some_and(|after| inst.home == self.zone.top && inst.op != Op::Phi && self.ways.spot(v).1 >= after);
            late || self.zone.inside.contains(&inst.home)
        };
        self.leans.insert(v, made);
        made
    }

    fn told(&mut self, f: &mut Func, list: &[Literal], turn: u32) -> Option<V> {
        let mut all = f.yes(true);
        for &(v, on) in list {
            let own = self.value(f, v, turn)?;
            let own = if on { own } else { f.not(own) };
            all = f.and(all, own);
        }
        Some(all)
    }

    fn ballot(&mut self, f: &mut Func, on: V) -> V {
        if let Some(&word) = self.asked.get(&on) {
            return word;
        }
        let word = f.anchor(self.at, Op::HalfMask, Ty::U32, &[on]);
        self.asked.insert(on, word);
        word
    }

    fn value(&mut self, f: &mut Func, v: V, turn: u32) -> Option<V> {
        if !self.leans(v) {
            return Some(v);
        }
        if let Some(&made) = self.memo.get(&(v, turn)) {
            return Some(made);
        }
        let made = self.made(f, v, turn)?;
        self.memo.insert((v, turn), made);
        Some(made)
    }

    fn made(&mut self, f: &mut Func, v: V, turn: u32) -> Option<V> {
        let from = self.seen.f;
        let Inst { op, ty, ref args, home, exact, .. } = from.insts[v.0 as usize];
        if op == Op::Phi {
            let block = &from.blocks[home as usize];
            if self.zone.after.is_some() || home != self.zone.top || block.preds.len() != 2 {
                return None;
            }
            let first = block.preds.iter().position(|&p| Some(p) == self.zone.before)?;
            return if turn == 0 { Some(args[first]) } else { self.value(f, args[1 - first], turn - 1) };
        }
        if home == NOWHERE {
            let args = args.iter().map(|&a| self.value(f, a, turn)).collect::<Option<Vec<V>>>()?;
            let was = std::mem::replace(&mut f.exact, exact);
            let made = f.pure(op, ty, &args);
            f.exact = was;
            return Some(made);
        }
        let mut on = reached(self.seen, self.ways, self.zone.top, v)?;
        let picked = |own: V| match *from.args(own) {
            [on, a, b] if from.op(own) == Op::Select => Some((on, a, b)),
            _ => None,
        };
        let asks = match op {
            Op::HalfMask | Op::AnyLane => Some(args[0]),
            Op::Reduce(Reduce::Add) => Some(picked(args[0]).filter(|own| from.is(own.1, 1) && from.is(own.2, 0) && from.ty(own.1) == Ty::U32)?.0),
            Op::Reduce(Reduce::UMin) => {
                let lane = |v: V| from.op(v) == Op::Input(Input::LaneInWave);
                Some(picked(args[0]).filter(|own| lane(own.1) && from.is(own.2, u32::MAX))?.0)
            }
            _ => None,
        };
        if let Some(asks) = asks {
            if from.insts[v.0 as usize].guard.is_some() {
                return None;
            }
            on.push((asks, true));
            let on = self.told(f, &spread(from, on), turn)?;
            let word = self.ballot(f, on);
            let zero = f.word(0);
            return Some(match op {
                Op::HalfMask => word,
                Op::AnyLane => f.b(Op::UCmp(Cmp::Ne), &[word, zero]),
                Op::Reduce(Reduce::Add) => f.u(Op::BitCount, &[word]),
                _ => {
                    let (lane, half, none) = (f.u(Op::Input(Input::LaneInWave), &[]), f.word(WARP), f.word(u32::MAX));
                    let half = f.u(Op::And, &[lane, half]);
                    let low = f.u(Op::LowBit, &[word]);
                    let low = f.u(Op::Or, &[low, half]);
                    let some = f.b(Op::UCmp(Cmp::Ne), &[word, zero]);
                    f.select(some, low, none)
                }
            });
        }
        let plain = match op {
            Op::Memory { coherent, .. } => !coherent,
            Op::Typed { stored, coherent } => !stored && !coherent,
            op => op.fixed_read(),
        };
        if !plain {
            return None;
        }
        let args: Args = args.iter().map(|&a| self.value(f, a, turn)).collect::<Option<_>>()?;
        let on = self.told(f, &on, turn)?;
        if let Some(&made) = self.loads.get(&(op, args.clone(), on)) {
            return Some(made);
        }
        let made = f.anchor(self.at, op, ty, &args);
        let always = f.is(on, 1);
        f.only_where(made, (!always).then_some(on));
        self.loads.insert((op, args, on), made);
        Some(made)
    }

    fn atomic(&mut self, f: &mut Func, v: V, turn: u32) -> Option<V> {
        let from = self.seen.f;
        let on = reached(self.seen, self.ways, self.zone.top, v)?;
        let on = self.told(f, &on, turn)?;
        let args = from.args(v).iter().map(|&a| self.value(f, a, turn)).collect::<Option<Vec<V>>>()?;
        let made = f.anchor(self.at, from.op(v), from.ty(v), &args);
        f.only_where(made, Some(on));
        Some(made)
    }

    fn first(&mut self, f: &mut Func, read: V, of: V, turn: u32) -> Option<V> {
        let on = reached(self.seen, self.ways, self.zone.top, read)?;
        let on = self.told(f, &on, turn)?;
        let word = self.ballot(f, on);
        let lead = f.u(Op::LowBit, &[word]);
        Some(f.anchor(self.at, Op::ReadLane, f.ty(of), &[of, lead]))
    }

    fn pick(&self, f: &mut Func, list: &[V]) -> V {
        let Some((phi, start, step)) = self.zone.counter else { return list[0] };
        let mut out = list[list.len() - 1];
        for turn in (0..list.len() - 1).rev() {
            let at = f.word(start.wrapping_add(step.wrapping_mul(turn as u32)));
            let here = f.b(Op::UCmp(Cmp::Eq), &[phi, at]);
            out = f.select(here, list[turn], out);
        }
        out
    }
}

fn rounds<'s, 'a>(seen: &'s Seen<'a>, ways: &'s Ways<'s>, zone: &'s Zone, at: At) -> Rounds<'s, 'a> {
    Rounds { seen, ways, zone, at, leans: HashMap::default(), memo: HashMap::default(), asked: HashMap::default(), loads: HashMap::default() }
}

fn innermost(seen: &Seen, b: At) -> Option<At> {
    seen.loops().iter().filter(|l| l.has(b)).max_by_key(|l| l.depth).map(|l| l.header)
}

fn looped(judge: &Judge, free: &[V], reads: &[Read], firsts: &HashSet<V>) -> Vec<Site> {
    let (seen, f) = (judge.seen, judge.seen.f);
    let home = |v: V| f.insts[v.0 as usize].home;
    let mut out = Vec::new();
    for l in seen.loops() {
        let Some(count) = &l.count else { continue };
        let Some(turns) = count.turns.filter(|turns| (2..=MOST_TURNS).contains(turns)) else { continue };
        let ([latch], [(test, _)], Some(_)) = (&l.latches[..], &l.exits[..], l.before) else { continue };
        let constant = l.counter(count.counter).is_some_and(|counter| f.constant(counter.start).is_some());
        if !count.past || latch != test || !constant {
            continue;
        }
        let list: Vec<V> = free
            .iter()
            .copied()
            .filter(|&v| innermost(seen, home(v)) == Some(l.header) && reads.iter().all(|read| read.of != v || l.has(home(read.by))))
            .collect();
        if !list.is_empty() && judge.passes(&list, &l.blocks, None, firsts) {
            out.push(Site { entry: l.header, values: list, words: vec![turns, 0], ..Site::default() });
        }
    }
    out
}

fn straight(judge: &Judge, free: &[V], reads: &[Read], firsts: &HashSet<V>) -> Vec<Site> {
    let (seen, f) = (judge.seen, judge.seen.f);
    let home = |v: V| f.insts[v.0 as usize].home;
    let mut by: Vec<(V, Vec<V>)> = Vec::new();
    for &v in free {
        let Some(ballot) = judge.elected(v) else { continue };
        match by.iter_mut().find(|held| held.0 == ballot) {
            Some(held) => held.1.push(v),
            None => by.push((ballot, vec![v])),
        }
    }
    let mut out = Vec::new();
    for (ballot, list) in by {
        let (top, spot) = judge.ways.spot(ballot);
        let list: Vec<V> = list.into_iter().filter(|&v| innermost(seen, home(v)) == innermost(seen, top) && seen.graph.dominates(top, home(v))).collect();
        let waits = |v: V| {
            reads.iter().any(|read| {
                let ((a, i), (b, k)) = (judge.ways.spot(read.by), judge.ways.spot(v));
                read.of != v && list.contains(&read.of) && (a == b && i < k || a != b && seen.graph.dominates(a, b))
            })
        };
        if list.len() < 2 || !list.iter().any(|&v| waits(v)) {
            continue;
        }
        let mut over = vec![top];
        for &v in &list {
            for b in judge.ways.between(top, home(v)).into_iter().chain([home(v)]) {
                if !over.contains(&b) {
                    over.push(b);
                }
            }
        }
        if judge.passes(&list, &over, Some((top, spot + 1)), firsts) {
            let values = std::iter::once(ballot).chain(list).collect();
            out.push(Site { entry: top, values, words: vec![1, 1], ..Site::default() });
        }
    }
    out
}

fn list(site: &Site) -> &[V] {
    &site.values[site.words[1] as usize..]
}

impl Idiom for Ahead {
    fn name(&self) -> &'static str {
        "counters asked for together"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        let asks = |v: V| adds(f.op(v)) && seen.used(v);
        if f.paired || seen.opts.stage != ShaderStage::Compute || !seen.body().any(|(_, v)| asks(v)) {
            return Vec::new();
        }
        let ways = Ways::of(seen);
        let judge = Judge { seen, ways: &ways, elected: RefCell::default() };
        let reads = judge.reads();
        let firsts: HashSet<V> = reads.iter().map(|read| read.by).collect();
        let free: Vec<V> = seen
            .body()
            .map(|(_, v)| v)
            .filter(|&v| asks(v) && reads.iter().any(|read| read.of == v) && judge.only_read(v, &firsts))
            .collect();
        let mut sites = looped(&judge, &free, &reads, &firsts);
        if sites.is_empty() {
            sites = straight(&judge, &free, &reads, &firsts);
        }
        let mut scratch = f.clone();
        for site in &mut sites {
            let Some(zone) = Zone::of(seen, &ways, site) else {
                site.values.clear();
                continue;
            };
            let at = scratch.block();
            let mut own = rounds(seen, &ways, &zone, at);
            let keep = site.words[1] as usize;
            let fits = |v: &V| {
                (0..zone.turns).all(|turn| {
                    let Some(asked) = own.atomic(&mut scratch, *v, turn) else { return false };
                    reads.iter().filter(|read| read.of == *v).all(|read| own.first(&mut scratch, read.by, asked, turn).is_some())
                })
            };
            let able: Vec<V> = site.values[keep..].iter().copied().filter(fits).collect();
            site.values.truncate(keep);
            site.values.extend(able);
        }
        sites.retain(|site| site.values.len() > 2 * site.words.get(1).copied().unwrap_or(0) as usize);
        sites
    }

    fn rewrite(&self, f: &mut Func, site: &Site, opts: &ShaderOptions) -> Result<(), Refused> {
        let from = f.clone();
        let seen = Seen::of(&from, opts);
        let ways = Ways::of(&seen);
        let judge = Judge { seen: &seen, ways: &ways, elected: RefCell::default() };
        let Some(zone) = Zone::of(&seen, &ways, site) else { return refuse("counters of turns that went away") };
        let at = match (zone.after, zone.before) {
            (Some(after), _) => {
                let rest = split(f, zone.top, after);
                f.end(zone.top, End::Jump(rest));
                zone.top
            }
            (None, Some(before)) => {
                let at = f.block();
                let to = |b: At| if b == zone.top { at } else { b };
                f.blocks[before as usize].end = match f.blocks[before as usize].end {
                    End::Jump(b) => End::Jump(to(b)),
                    End::If(c, yes, no) if yes != no => End::If(c, to(yes), to(no)),
                    _ => return refuse("a loop entered some other way"),
                };
                for p in &mut f.blocks[zone.top as usize].preds {
                    if *p == before {
                        *p = at;
                    }
                }
                let block = &mut f.blocks[at as usize];
                (block.preds, block.end) = (vec![before], End::Jump(zone.top));
                at
            }
            _ => return refuse("a loop entered from two places"),
        };
        let mut own = rounds(&seen, &ways, &zone, at);
        let mut made: HashMap<V, Vec<V>> = HashMap::default();
        for turn in 0..zone.turns {
            for &v in list(site) {
                let Some(asked) = own.atomic(f, v, turn) else { return refuse("a counter that leans on something late") };
                made.entry(v).or_default().push(asked);
            }
        }
        let mut swaps = HashMap::default();
        for read in judge.reads() {
            let Some(asked) = made.get(&read.of) else { continue };
            let mut told = Vec::new();
            for (turn, &of) in (0u32..).zip(asked) {
                let Some(first) = own.first(f, read.by, of, turn) else { return refuse("a counter read by lanes nobody knows yet") };
                told.push(first);
            }
            let value = own.pick(f, &told);
            let value = f.cast(value, f.ty(read.by));
            swaps.insert(read.by, value);
        }
        for &v in list(site) {
            let none = f.undef(f.ty(v));
            swaps.insert(v, none);
        }
        let gone: HashSet<V> = swaps.keys().copied().collect();
        for block in &mut f.blocks {
            block.body.retain(|v| !gone.contains(v));
        }
        swap_values(f, &swaps);
        Ok(())
    }
}

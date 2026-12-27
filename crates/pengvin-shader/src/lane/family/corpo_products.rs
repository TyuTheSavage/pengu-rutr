use std::collections::{BTreeMap, BTreeSet};
use crate::lane::maps::{HashMap, HashSet};

use super::super::flow::{Swap, swap_values};
use super::super::ir::*;
use super::super::pass::{Among, Facts, learn};
use super::super::{Refused, refuse};
use super::ceu_lanes::cell;
use super::corpo_flat::{Flat, Made, all_of, asked, below, home, packed, path, plain, total};
use super::corpo_slots::shared;
use super::corpo_sums::parts;
use super::corpo_ways::Ways;
use super::{Craft, Family, Seen, Site, Sum, Told, deepened, straight};
use crate::spirv::ShaderStage;

const WARP: u32 = 32;
const SIDE: u32 = 16;
const STEP: u32 = 8;
const FOUR: u32 = 4;
const DEEP: u32 = 64;
const MOST_STEPS: usize = 8192;

pub(super) struct Products;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Kind {
    Row,
    Column,
    Down,
    Across,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Place {
    kind: Kind,
    more: u32,
}

type Places = HashMap<V, Place>;

#[derive(Clone, PartialEq, Eq)]
struct Base {
    terms: Vec<(V, u32)>,
    fixed: u32,
}

struct Shape<'s, 'a> {
    seen: &'s Seen<'a>,
    side: u32,
    turn: V,
    row: Option<Base>,
    column: Option<Base>,
}

fn number(f: &Func, v: V, thread: u32, lanes: u32, depth: u32) -> Option<u32> {
    let inst = &f.insts[v.0 as usize];
    match inst.op {
        Op::Const(bits) => return Some(bits),
        Op::Input(Input::Index) => return Some(thread),
        Op::Input(Input::LaneInWave) => return Some(thread % lanes),
        Op::Input(Input::WaveInGroup) => return Some(thread / lanes),
        _ => {}
    }
    if inst.home != NOWHERE || inst.args.is_empty() || depth == 0 || !matches!(inst.ty, Ty::U32 | Ty::Bool) {
        return None;
    }
    let args: Vec<u32> = inst.args.iter().map(|&a| number(f, a, thread, lanes, depth - 1)).collect::<Option<_>>()?;
    cell(inst.op, &args)
}

fn nothing(g: &mut Func, told: &mut Told, word: V) -> bool {
    let whole = told.here(g, word);
    g.is(whole, 0) || [0, 1].into_iter().all(|k| {
        let half = g.pure(Op::HalfOf(k), Ty::Half, &[word]);
        let half = told.here(g, half);
        g.is(half, 0)
    })
}

fn fours(f: &Func, v: V, turn: (V, V), depth: u32) -> bool {
    if v == turn.0 {
        return fours(f, turn.1, turn, 0);
    }
    if f.zeros(v, DEEP / 8).trailing_ones() >= FOUR.trailing_zeros() {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let of = |k: usize| fours(f, f.args(v)[k], turn, depth - 1);
    match f.op(v) {
        Op::IAdd | Op::ISub | Op::Or | Op::Xor => of(0) && of(1),
        Op::IMul | Op::And => of(0) || of(1),
        Op::Select => of(1) && of(2),
        Op::Shl => of(0),
        _ => false,
    }
}

fn raised(f: &mut Func, turn: (V, V)) {
    let mut swaps = HashMap::default();
    for k in 0..f.insts.len() {
        let v = V(k as u32);
        if f.op(v) != Op::Or {
            continue;
        }
        let (a, b) = (f.args(v)[0], f.args(v)[1]);
        if f.constant(b).is_some_and(|more| more < FOUR) && fours(f, a, turn, DEEP / 8) {
            let a = Swap::new(&swaps).map(f, a);
            let made = f.u(Op::IAdd, &[a, b]);
            swaps.insert(v, made);
        }
    }
    swap_values(f, &swaps);
}

#[derive(Default)]
struct Line {
    terms: BTreeMap<V, u32>,
    kinds: BTreeMap<Kind, u32>,
    fixed: u32,
}

impl Line {
    fn of(g: &Func, places: &Places, v: V) -> Self {
        let mut line = Self::default();
        line.gather(g, places, v, 1, DEEP);
        line.terms.retain(|_, by| *by != 0);
        line.kinds.retain(|_, by| *by != 0);
        line
    }

    fn gather(&mut self, g: &Func, places: &Places, v: V, by: u32, depth: u32) {
        if let Some(place) = places.get(&v) {
            let slot = self.kinds.entry(place.kind).or_insert(0);
            *slot = slot.wrapping_add(by);
            self.fixed = self.fixed.wrapping_add(by.wrapping_mul(place.more));
            return;
        }
        if let Some(k) = g.constant(v) {
            self.fixed = self.fixed.wrapping_add(by.wrapping_mul(k));
            return;
        }
        let of = g.args(v);
        let fixed = |k: usize| g.constant(of[k]);
        match g.op(v) {
            Op::IAdd if depth != 0 => of.iter().for_each(|&a| self.gather(g, places, a, by, depth - 1)),
            Op::ISub if depth != 0 => {
                self.gather(g, places, of[0], by, depth - 1);
                self.gather(g, places, of[1], by.wrapping_neg(), depth - 1);
            }
            Op::Shl if depth != 0 && fixed(1).is_some_and(|n| n < 32) => {
                self.gather(g, places, of[0], by << fixed(1).unwrap_or(0), depth - 1);
            }
            Op::IMul if depth != 0 && fixed(1).is_some() => {
                self.gather(g, places, of[0], by.wrapping_mul(fixed(1).unwrap_or(0)), depth - 1);
            }
            _ => {
                let slot = self.terms.entry(v).or_insert(0);
                *slot = slot.wrapping_add(by);
            }
        }
    }

    fn whole(&self, v: V) -> bool {
        self.kinds.is_empty() && self.fixed == 0 && self.terms.len() == 1 && self.terms.get(&v) == Some(&1)
    }
}

impl Shape<'_, '_> {
    fn even(&self, g: &Func, v: V, depth: u32) -> bool {
        if (v.0 as usize) < self.seen.f.insts.len() {
            return self.seen.even(v, Among::Group);
        }
        depth != 0 && home(g, v) == NOWHERE && g.args(v).iter().all(|&a| self.even(g, a, depth - 1))
    }

    fn place(&mut self, g: &Func, v: V) -> Option<Place> {
        let threads = self.side * self.side / (FOUR * FOUR);
        let across = self.side / FOUR;
        let lanes = self.seen.lanes();
        let sum = Sum::of(g, v);
        let (moving, terms): (Vec<(V, u32)>, Vec<(V, u32)>) = sum.terms.iter().partition(|term| number(g, term.0, 0, lanes, DEEP).is_some());
        if moving.is_empty() || terms.is_empty() || !terms.iter().all(|&(v, _)| v == self.turn || self.even(g, v, DEEP)) {
            return None;
        }
        let mut place = vec![0u32; threads as usize];
        for (v, by) in moving {
            for (thread, place) in (0..).zip(&mut place) {
                *place = place.wrapping_add(number(g, v, thread, lanes, DEEP)?.wrapping_mul(by));
            }
        }
        let fits = |of: &dyn Fn(u32) -> u32| (0..).zip(&place).all(|(thread, &place)| place == FOUR * of(thread));
        let (x, y) = (fits(&|thread| thread % across), fits(&|thread| thread / across));
        if !x && !y {
            return None;
        }
        if let Some(turn) = terms.iter().position(|term| term.0 == self.turn) {
            let alone = terms.len() == 1 && terms[turn].1 == 1 && sum.fixed < FOUR;
            return alone.then_some(Place { kind: if x { Kind::Across } else { Kind::Down }, more: sum.fixed });
        }
        let slot = if x { &mut self.column } else { &mut self.row };
        let more = sum.fixed.wrapping_sub(slot.as_ref().map_or(sum.fixed & !(FOUR - 1), |base| base.fixed));
        let base = Base { terms, fixed: sum.fixed.wrapping_sub(more) };
        if more >= FOUR || slot.as_ref().is_some_and(|held| *held != base) {
            return None;
        }
        *slot = Some(base);
        Some(Place { kind: if x { Kind::Column } else { Kind::Row }, more })
    }

    fn trimmed(&mut self, g: &mut Func, value: V, end: V) -> V {
        self.trims(g, value, end).unwrap_or(value)
    }

    fn trims(&mut self, g: &mut Func, value: V, end: V) -> Option<V> {
        let all = below(g, value);
        let mut rest = None;
        for &v in all.iter().filter(|&&v| g.op(v) == Op::UMin && g.is(g.args(v)[1], FOUR)) {
            let more = g.args(v)[0];
            if g.op(more) != Op::ISub || g.args(more)[0] != end || rest.replace((v, g.args(more)[1])).is_some() {
                return None;
            }
        }
        let (rest, start) = rest?;
        if self.place(g, start) != Some(Place { kind: Kind::Across, more: 0 }) {
            return None;
        }
        let (mut counts, mut tests) = (Vec::new(), Vec::new());
        for &v in &all {
            let Op::UCmp(cmp) = g.op(v) else { continue };
            let (a, b) = (g.args(v)[0], g.args(v)[1]);
            if a != rest && b != rest {
                tests.push(v);
                continue;
            }
            let (cmp, k) = if a == rest { (cmp, b) } else { (cmp.swapped(), a) };
            counts.push((v, cmp, g.constant(k)?));
        }
        let mut facts = Facts::default();
        let mut live = g.yes(true);
        let mut within = false;
        for &test in &tests {
            let gone = [true, false].into_iter().find(|&on| {
                let mut facts = Facts::default();
                learn(g, &mut facts, test, on);
                nothing(g, &mut Told::of(facts), value)
            })?;
            learn(g, &mut facts, test, !gone);
            let on = if gone { g.not(test) } else { test };
            live = g.and(live, on);
            let Op::UCmp(cmp) = g.op(test) else { return None };
            let cmp = if gone { cmp.inverse() } else { cmp };
            within |= matches!((cmp, g.args(test)), (Cmp::Lt, &[a, b]) | (Cmp::Gt, &[b, a]) if a == start && b == end);
        }
        if !within {
            return None;
        }
        let mut cases = Vec::new();
        for left in 1..=FOUR {
            let mut facts = facts.clone();
            for &(v, cmp, k) in &counts {
                learn(g, &mut facts, v, cmp.holds(left, k));
            }
            let mut told = Told::of(facts);
            cases.push([0, 1].map(|k| {
                let half = g.pure(Op::HalfOf(k), Ty::Half, &[value]);
                told.here(g, half)
            }));
        }
        let mut asked: HashMap<V, V> = HashMap::default();
        let mut made = Vec::new();
        for k in 0..2 {
            let most = cases[FOUR as usize - 1][k];
            let some = cases.iter().position(|case| !g.is(case[k], 0))?;
            let (own, held) = (Places::default(), HashMap::default());
            let mut twin = Twin { own: &own, lead: &own, kind: Kind::Row, by: 0, held: &held, met: HashSet::default(), free: true };
            if !cases[some..].iter().all(|case| twin.same(g, case[k], most)) {
                return None;
            }
            let some = g.word(some as u32);
            let enough = g.b(Op::UCmp(Cmp::Lt), &[some, rest]);
            let on = g.and(live, enough);
            let near: HashSet<V> = below(g, most).into_iter().filter(|&v| home(g, v) != NOWHERE).collect();
            let mut stack: Vec<V> = near.iter().copied().collect();
            let mut met = HashSet::default();
            while let Some(v) = stack.pop() {
                if !met.insert(v) {
                    continue;
                }
                stack.extend(g.args(v).iter().copied());
                if home(g, v) != NOWHERE && g.insts[v.0 as usize].guard.is_some() {
                    if !g.op(v).reads() {
                        return None;
                    }
                    let on = if near.contains(&v) { on } else { live };
                    if *asked.entry(v).or_insert(on) != on {
                        asked.insert(v, live);
                    }
                }
            }
            let none = g.half(0.0);
            made.push(g.select(on, most, none));
        }
        for (v, on) in asked {
            g.only_where(v, Some(on));
        }
        Some(g.u(Op::PackHalves, &made))
    }

    fn places(&mut self, g: &Func, roots: &[V], known: &HashSet<V>) -> Made<Places> {
        let mut out = Places::default();
        let mut met = HashSet::default();
        let mut stack = roots.to_vec();
        while let Some(v) = stack.pop() {
            if !met.insert(v) || known.contains(&v) {
                continue;
            }
            let inst = &g.insts[v.0 as usize];
            if inst.home == NOWHERE && inst.ty == Ty::U32 && !inst.args.is_empty()
                && let Some(place) = self.place(g, v)
            {
                out.insert(v, place);
                continue;
            }
            let own = matches!(inst.op, Op::Input(Input::Index | Input::LaneInWave | Input::WaveInGroup | Input::Upper | Input::LocalId(_) | Input::Thread) | Op::LaneBit);
            if own || inst.op == Op::Phi || inst.op.lanes() || inst.op.writes() || shared(inst.op) {
                return refuse("an element of a matrix that asks more than its place");
            }
            stack.extend(inst.args.iter().chain(&inst.guard).copied());
        }
        Ok(out)
    }
}

struct Twin<'a> {
    own: &'a Places,
    lead: &'a Places,
    kind: Kind,
    by: u32,
    held: &'a HashMap<V, V>,
    met: HashSet<(V, V)>,
    free: bool,
}

impl Twin<'_> {
    fn same(&mut self, g: &Func, a: V, b: V) -> bool {
        if self.met.contains(&(a, b)) {
            return true;
        }
        let made = self.alike(g, a, b);
        if made {
            self.met.insert((a, b));
        }
        made
    }

    fn alike(&mut self, g: &Func, a: V, b: V) -> bool {
        if let Some(&to) = self.held.get(&a) {
            return to == b;
        }
        match (self.own.get(&a), self.lead.get(&b)) {
            (Some(own), Some(lead)) => {
                let by = if own.kind == self.kind { self.by } else { 0 };
                return own.kind == lead.kind && own.more == lead.more + by;
            }
            (None, None) => {}
            _ => return false,
        }
        if a == b {
            return true;
        }
        if g.ty(a) == Ty::U32 && g.ty(b) == Ty::U32 {
            let (p, q) = (Line::of(g, self.own, a), Line::of(g, self.lead, b));
            if !p.whole(a) || !q.whole(b) {
                return self.in_line(g, &p, &q);
            }
        }
        let (x, y) = (&g.insts[a.0 as usize], &g.insts[b.0 as usize]);
        if (x.op, x.ty, x.exact) != (y.op, y.ty, y.exact) || x.op == Op::Phi || x.args.len() != y.args.len() {
            return false;
        }
        let asked = match (x.guard, y.guard) {
            _ if self.free => true,
            (Some(p), Some(q)) => self.same(g, p, q),
            (p, q) => p == q,
        };
        if !asked {
            return false;
        }
        let mut all = |turned: bool| (0..x.args.len()).all(|k| self.same(g, x.args[k], y.args[if turned && k < 2 { 1 - k } else { k }]));
        all(false) || x.op.commutes() && all(true)
    }

    fn in_line(&mut self, g: &Func, p: &Line, q: &Line) -> bool {
        let moved = q.kinds.get(&self.kind).map_or(0, |by| by.wrapping_mul(self.by));
        if p.kinds != q.kinds || p.terms.len() != q.terms.len() || p.fixed != q.fixed.wrapping_add(moved) {
            return false;
        }
        let mut left: Vec<(V, u32)> = q.terms.iter().map(|(&v, &by)| (v, by)).collect();
        p.terms.iter().all(|(&v, &by)| {
            let Some(k) = left.iter().position(|&(to, other)| other == by && self.same(g, v, to)) else { return false };
            left.remove(k);
            true
        })
    }
}

struct Leaf {
    words: [V; 2],
    places: Places,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Element {
    left: bool,
    line: u32,
    four: u32,
    at: u32,
}

struct Kept {
    op: Op,
    args: Vec<V>,
    on: Vec<V>,
    places: Places,
}

struct Plan {
    side: u32,
    row: Base,
    column: Base,
    left: Leaf,
    right: Leaf,
    first: V,
    end: V,
    ends: Vec<Kept>,
    sums: Vec<(V, u32, Option<u32>)>,
    exact: bool,
}

fn halves(f: &Func, v: V) -> Option<(V, u32)> {
    let Op::HalfOf(k) = f.op(v) else { return None };
    let word = f.args(v)[0];
    (f.op(word) == Op::LoadShared).then_some((word, k.into()))
}

fn chain(f: &Func, mut v: V, to: V) -> Option<Vec<(V, V, bool)>> {
    let mut out = Vec::new();
    while v != to {
        if f.op(v) != Op::Fma || f.ty(v) != Ty::Half {
            return None;
        }
        let &[a, b, c] = f.args(v) else { return None };
        out.push((a, b, f.insts[v.0 as usize].exact));
        v = c;
    }
    out.reverse();
    (!out.is_empty()).then_some(out)
}

struct Written {
    v: V,
    left: bool,
    line: u32,
    at: u32,
}

struct Acc {
    phi: V,
    half: Option<u32>,
    row: u32,
    column: u32,
}

fn root(threads: u32) -> u32 {
    1 << (threads.trailing_zeros() / 2)
}

fn elements(seen: &Seen, stores: &[Written], loads: &[V]) -> Made<HashMap<V, Vec<Element>>> {
    let f = seen.f;
    let (threads, lanes) = (seen.threads(), seen.lanes());
    let mut kept: HashMap<u32, Element> = HashMap::default();
    let across = root(threads);
    for store in stores {
        for thread in 0..threads {
            let Some(at) = number(f, f.args(store.v)[0], thread, lanes, DEEP) else { return refuse("a matrix kept at an unknown place") };
            let (x, y) = (thread % across, thread / across);
            let own = Element { left: store.left, line: FOUR * y + store.line, four: x, at: store.at };
            if kept.insert(at, own).is_some() {
                return refuse("two elements of a matrix in one place");
            }
        }
    }
    let mut out = HashMap::default();
    for &load in loads {
        let row: Option<Vec<Element>> =
            (0..threads).map(|thread| number(f, f.args(load)[0], thread, lanes, DEEP).and_then(|at| kept.get(&at).copied())).collect();
        let Some(row) = row else { return refuse("an element of a matrix nobody kept") };
        out.insert(load, row);
    }
    Ok(out)
}

fn summed(g: &Func, threads: u32, found: &HashMap<V, Vec<Element>>, list: &[(V, V, bool)]) -> Option<(u32, u32)> {
    let across = root(threads);
    let mut spot = None;
    for (turn, &(a, b, _)) in (0u32..).zip(list) {
        let inner = turn ^ (FOUR - 1);
        let (p, q) = (halves(g, a)?, halves(g, b)?);
        let (first, second) = (found.get(&p.0)?, found.get(&q.0)?);
        for thread in 0..threads as usize {
            let (x, y) = (thread as u32 % across, thread as u32 / across);
            let (own, other) = ((first[thread], p.1), (second[thread], q.1));
            let (left, right) = if own.0.left { (own, other) } else { (other, own) };
            if !left.0.left || right.0.left {
                return None;
            }
            let column = right.0.four * FOUR + 2 * right.0.at + right.1;
            let fits = left.0.four * FOUR + 2 * left.0.at + left.1 == inner && right.0.line == inner;
            let here = (left.0.line.checked_sub(FOUR * y)?, column.checked_sub(FOUR * x)?);
            if !fits || here.0 >= FOUR || here.1 >= FOUR || *spot.get_or_insert(here) != here {
                return None;
            }
        }
    }
    spot
}

fn gone(g: &mut Func, leaf: &Leaf, kind: Kind, end: V) -> bool {
    let mut stack = leaf.words.to_vec();
    let mut met = HashSet::default();
    let mut tests = Vec::new();
    while let Some(v) = stack.pop() {
        if !met.insert(v) || leaf.places.contains_key(&v) {
            continue;
        }
        let inst = &g.insts[v.0 as usize];
        if let Op::UCmp(cmp) = inst.op {
            let (a, b) = (inst.args[0], inst.args[1]);
            let own = |v: V| leaf.places.get(&v).is_some_and(|place| place.kind == kind);
            let past = match cmp {
                _ if own(a) && b == end => cmp,
                _ if own(b) && a == end => cmp.swapped(),
                _ => Cmp::Eq,
            };
            match past {
                Cmp::Lt => tests.push((v, false)),
                Cmp::Ge => tests.push((v, true)),
                _ => {}
            }
        }
        stack.extend(inst.args.iter().chain(&inst.guard).copied());
    }
    if tests.is_empty() {
        return false;
    }
    let mut facts = Facts::default();
    for (c, on) in tests {
        learn(g, &mut facts, c, on);
    }
    let mut told = Told::of(facts);
    leaf.words.iter().all(|&word| nothing(g, &mut told, word))
}

impl Plan {
    fn of(seen: &Seen, ways: &Ways, g: &mut Func) -> Made<Self> {
        let f = seen.f;
        let [turns] = seen.loops() else { return refuse("a product of matrices with more than one loop") };
        let side = FOUR * root(seen.threads());
        let Some(count) = &turns.count else { return refuse("a product of matrices with no count") };
        let turn = count.counter;
        let Some(counter) = turns.counter(turn).filter(|counter| counter.step == side && count.past) else {
            return refuse("a product of matrices with a step of its own");
        };
        let (first, end) = (counter.start, count.limit);
        let ([(test, _)], [latch], Some(before)) = (&turns.exits[..], &turns.latches[..], turns.before) else {
            return refuse("a product of matrices left in two places");
        };
        let next = g.word(side);
        let next = g.u(Op::IAdd, &[turn, next]);
        let more = g.b(Op::UCmp(Cmp::Lt), &[next, end]);
        let begins = g.b(Op::UCmp(Cmp::Lt), &[first, end]);
        let End::If(c, yes, no) = f.blocks[*test as usize].end else { return refuse("a product of matrices with no way out") };
        let (c, on) = straight(f, c);
        let c = if on { c } else { g.not(c) };
        let c = if turns.has(yes) { c } else { g.not(c) };
        if c != more || turns.has(yes) == turns.has(no) || test != latch {
            return refuse("a product of matrices that counts another way");
        }
        let mut told = path(seen, ways, before)?;
        if let End::If(c, yes, _) = f.blocks[before as usize].end
            && yes == turns.header
        {
            told.extend(parts(f, c));
        }
        if !told.contains(&begins) {
            return refuse("a product of matrices that turns with nothing to add");
        }
        let limit = Self::limit(g, first, end, side)?;
        let list: Vec<V> = seen.body().map(|(_, v)| v).filter(|&v| shared(f.op(v))).collect();
        let split = list.iter().position(|&v| f.op(v) == Op::LoadShared).unwrap_or(0);
        let (kept, loads) = list.split_at(split);
        let inside = |v: &V| turns.has(home(f, *v)) && f.insts[v.0 as usize].guard.is_none() && ways.follows(turns.header, home(f, *v));
        if !list.iter().all(inside) || !loads.iter().all(|&v| f.op(v) == Op::LoadShared) || !kept.iter().all(|&v| f.op(v) == Op::StoreShared) {
            return refuse("matrices kept only by some lanes");
        }
        let Some(&last) = kept.last() else { return refuse("matrices never kept") };
        let mut flat = Flat::of(HashMap::default());
        flat.between(seen, ways, g, turns.header, home(f, last))?;
        let mut shape = Shape { seen, side, turn, row: None, column: None };
        let (stores, leaves) = Self::leaves(&mut shape, g, &flat, kept, limit)?;
        let found = elements(seen, &stores, loads)?;
        let (accs, exact) = Self::accs(seen, g, turns.header, *latch, &found, side)?;
        let [left, right] = leaves;
        if !gone(g, &left, Kind::Across, limit) || !gone(g, &right, Kind::Down, limit) {
            return refuse("matrices with something past their end");
        }
        let (join, sums) = Self::sums(seen, &accs, *latch, turns.header)?;
        let ends = Self::ends(&mut shape, ways, g, &mut flat, join, &sums)?;
        let (Some(row), Some(column)) = (shape.row, shape.column) else { return refuse("a product of matrices at no place") };
        let sums = sums.into_iter().filter(|sum| sum.1 < FOUR).collect();
        Ok(Self { side, row, column, left, right, first, end, ends, sums, exact })
    }

    fn limit(g: &mut Func, first: V, end: V, side: u32) -> Made<V> {
        if g.op(end) != Op::UMin {
            return refuse("a product of matrices with no end of its own");
        }
        let of = Args::from_slice(g.args(end));
        for (own, limit) in [(of[0], of[1]), (of[1], of[0])] {
            if g.op(own) == Op::IAdd
                && let Some(wide) = g.constant(g.args(own)[1])
                && g.args(own)[0] == first
                && wide.is_multiple_of(side)
            {
                return Ok(limit);
            }
        }
        refuse("a product of matrices that ends out of step")
    }

    fn leaves(shape: &mut Shape, g: &mut Func, flat: &Flat, kept: &[V], end: V) -> Made<(Vec<Written>, [Leaf; 2])> {
        let f = shape.seen.f;
        let lanes = shape.seen.lanes();
        let none = HashSet::default();
        let mut list: Vec<(bool, u32, u32, V, V, Places)> = Vec::new();
        for &v in kept {
            let value = flat.now(g, f.args(v)[1]);
            let value = packed(g, value);
            let value = shape.trimmed(g, value, end);
            let places = shape.places(g, &[value], &none)?;
            let lines = |kind: Kind| places.values().filter(|place| place.kind == kind).map(|place| place.more).collect::<BTreeSet<u32>>();
            let [row, column, down, across] = [Kind::Row, Kind::Column, Kind::Down, Kind::Across].map(lines);
            let left = match (row.len(), column.len(), down.len(), across.len()) {
                (1, 0, 0, n) if n != 0 => true,
                (0, n, 1, 0) if n != 0 => false,
                _ => return refuse("an element of a matrix from two matrices"),
            };
            let line = *(if left { &row } else { &down }).first().unwrap();
            let Some(at) = number(f, f.args(v)[0], 0, lanes, DEEP) else { return refuse("a matrix kept at an unknown place") };
            list.push((left, line, at, v, value, places));
        }
        list.sort_by_key(|one| (!one.0, one.1, one.2));
        if list.len() != 4 * FOUR as usize {
            return refuse("matrices kept in other pieces");
        }
        let mut stores = Vec::new();
        let mut leaves = Vec::new();
        for (side, half) in list.chunks(2 * FOUR as usize).enumerate() {
            let lead = &half[..2];
            let kind = if side == 0 { Kind::Row } else { Kind::Down };
            for (k, two) in half.chunks(2).enumerate() {
                for (word, (left, line, _, v, value, places)) in two.iter().enumerate() {
                    let held = HashMap::default();
                    let mut twin = Twin { own: places, lead: &lead[word].5, kind, by: k as u32, held: &held, met: HashSet::default(), free: false };
                    if *left != (side == 0) || *line != k as u32 || !twin.same(g, *value, lead[word].4) {
                        return refuse("lines of a matrix read differently");
                    }
                    stores.push(Written { v: *v, left: *left, line: *line, at: word as u32 });
                }
            }
            let places = lead[0].5.iter().chain(&lead[1].5).map(|(&v, &place)| (v, place)).collect();
            leaves.push(Leaf { words: [lead[0].4, lead[1].4], places });
        }
        let Ok(leaves) = <[Leaf; 2]>::try_from(leaves) else { return refuse("a product of one matrix") };
        Ok((stores, leaves))
    }

    fn accs(seen: &Seen, g: &mut Func, header: At, latch: At, found: &HashMap<V, Vec<Element>>, side: u32) -> Made<(Vec<Acc>, bool)> {
        let f = seen.f;
        let block = &f.blocks[header as usize];
        let Some(back) = block.preds.iter().position(|&p| p == latch) else { return refuse("a loop with no way back") };
        let mut out = Vec::new();
        let mut manners = BTreeSet::new();
        for &phi in block.phis.iter().filter(|p| seen.live[p.0 as usize]) {
            let next = f.args(phi)[back];
            let parts: Vec<Option<u32>> = match f.ty(phi) {
                Ty::Half => vec![None],
                Ty::U32 => vec![Some(0), Some(1)],
                _ => continue,
            };
            for half in parts {
                let pick = |g: &mut Func, v: V| half.map_or(v, |k| g.pure(Op::HalfOf(k as u8), Ty::Half, &[v]));
                let (from, to) = (pick(g, next), pick(g, phi));
                let Some(list) = chain(g, from, to).filter(|list| list.len() == side as usize) else { continue };
                let Some((row, column)) = summed(g, seen.threads(), found, &list) else { return refuse("a sum of products in another order") };
                manners.extend(list.iter().map(|one| one.2));
                out.push(Acc { phi, half, row, column });
            }
        }
        let spots: BTreeSet<(u32, u32)> = out.iter().map(|acc| (acc.row, acc.column)).collect();
        if out.len() != (FOUR * FOUR) as usize || spots.len() != out.len() || manners.len() != 1 {
            return refuse("a product of matrices with an element missing");
        }
        Ok((out, manners.contains(&true)))
    }

    fn sums(seen: &Seen, accs: &[Acc], latch: At, header: At) -> Made<(At, Vec<(V, u32, Option<u32>)>)> {
        let f = seen.f;
        let mut out = Vec::new();
        let mut at = None;
        for acc in accs {
            let turns = &f.blocks[header as usize];
            let back = turns.preds.iter().position(|&p| p == latch).unwrap();
            let (next, start) = (f.args(acc.phi)[back], f.args(acc.phi)[1 - back]);
            let users: Vec<V> = (0..f.insts.len() as u32)
                .map(V)
                .filter(|&v| seen.live[v.0 as usize] && f.op(v) == Op::Phi && v != acc.phi && f.args(v).contains(&next))
                .collect();
            let [sum] = users[..] else { return refuse("a sum of products read in two places") };
            let fits = turns.preds.len() == 2 && f.is(start, 0) && f.args(sum).len() == 2 && f.args(sum).iter().all(|&a| a == next || f.is(a, 0));
            if !fits || at.is_some_and(|at| at != home(f, sum)) {
                return refuse("a sum of products that starts from something");
            }
            at = Some(home(f, sum));
            out.push((sum, acc.row * FOUR + acc.column, acc.half));
        }
        let Some(at) = at else { return refuse("a product of matrices nobody reads") };
        let own: HashSet<V> = accs.iter().map(|acc| acc.phi).collect();
        if (0..f.insts.len() as u32).map(V).any(|v| {
            let inst = &f.insts[v.0 as usize];
            let late = seen.live[v.0 as usize] && inst.home != NOWHERE && !seen.loops()[0].has(inst.home);
            late && inst.args.iter().chain(&inst.guard).any(|a| own.contains(a))
        }) {
            return refuse("a sum of products read before its end");
        }
        Ok((at, out))
    }

    fn ends(shape: &mut Shape, ways: &Ways, g: &mut Func, flat: &mut Flat, join: At, sums: &[(V, u32, Option<u32>)]) -> Made<Vec<Kept>> {
        let seen = shape.seen;
        let f = seen.f;
        let outs: Vec<V> = seen.body().map(|(_, v)| v).filter(|&v| f.op(v).writes() && !shared(f.op(v)) && f.op(v) != Op::Barrier).collect();
        let Some(&last) = outs.last() else { return refuse("a product of matrices never kept") };
        flat.between(seen, ways, g, join, home(f, last))?;
        let known: HashSet<V> = sums.iter().map(|sum| sum.0).collect();
        let mut all: Vec<(u32, Kept)> = Vec::new();
        for &out in &outs {
            if seen.loops()[0].has(home(f, out)) || !matches!(f.op(out), Op::StoreTyped { .. } | Op::StoreMemory { .. }) {
                return refuse("a product of matrices with another effect");
            }
            let on: Vec<V> = plain(f, &asked(seen, ways, out)?).into_iter().collect();
            let on = flat.all(g, &on);
            let args = flat.all(g, f.args(out));
            let roots: Vec<V> = args.iter().chain(&on).copied().collect();
            let places = shape.places(g, &roots, &known)?;
            let lines: BTreeSet<u32> = places.values().filter(|place| place.kind == Kind::Row).map(|place| place.more).collect();
            let turns = places.values().any(|place| matches!(place.kind, Kind::Down | Kind::Across));
            let Some(&line) = lines.first().filter(|_| lines.len() == 1 && !turns) else { return refuse("a product of matrices kept at no row") };
            all.push((line, Kept { op: f.op(out), args, on, places }));
        }
        let mut rows: Vec<Vec<Kept>> = (0..FOUR).map(|_| Vec::new()).collect();
        for (line, end) in all {
            rows[line as usize].push(end);
        }
        let mut spots = HashMap::default();
        for &(phi, spot, half) in sums {
            spots.insert((spot, half), phi);
        }
        for (line, row) in (0u32..).zip(&rows).skip(1) {
            let mut held = HashMap::default();
            for &(phi, spot, half) in sums {
                let to = if spot / FOUR == line { spots.get(&(spot % FOUR, half)).copied() } else { Some(V(u32::MAX)) };
                let Some(to) = to else { return refuse("rows of a product packed differently") };
                if held.insert(phi, to).is_some_and(|other| other != to) {
                    return refuse("rows of a product packed differently");
                }
            }
            let alike = row.len() == rows[0].len()
                && row.iter().zip(&rows[0]).all(|(own, lead)| {
                    let mut twin = Twin { own: &own.places, lead: &lead.places, kind: Kind::Row, by: line, held: &held, met: HashSet::default(), free: false };
                    let on = own.on.len() == lead.on.len() && own.on.iter().zip(&lead.on).all(|(&a, &b)| twin.same(g, a, b));
                    on && own.op == lead.op && own.args.len() == lead.args.len() && own.args.iter().zip(&lead.args).all(|(&a, &b)| twin.same(g, a, b))
                });
            if !alike {
                return refuse("rows of a product kept differently");
            }
        }
        Ok(rows.swap_remove(0))
    }
}

impl Plan {
    fn spot(c: &mut Craft, base: &Base, more: V) -> Made<V> {
        let start = total(c, &base.terms, base.fixed)?;
        Ok(c.add(start, more))
    }

    fn at(c: &mut Craft, places: &Places, from: &[(Kind, V)]) -> HashMap<V, V> {
        let mut list: Vec<(V, Place)> = places.iter().map(|(&v, &place)| (v, place)).collect();
        list.sort_unstable_by_key(|one| one.0);
        let mut own = HashMap::default();
        for (v, place) in list {
            if let Some(&(_, start)) = from.iter().find(|from| from.0 == place.kind) {
                own.insert(v, c.uk(Op::IAdd, start, place.more));
            }
        }
        own
    }

    fn read(c: &mut Craft, leaf: &Leaf, from: &[(Kind, V)]) -> Made<[V; 2]> {
        let own = Self::at(c, &leaf.places, from);
        let made = c.as_if(own, &leaf.words)?;
        Ok([made[0], made[1]])
    }

    fn passed(c: &mut Craft, words: [V; 2], from: V) -> [V; 2] {
        words.map(|word| c.does(Op::Shuffle, Ty::U32, &[word, from]))
    }

    fn turned(&self, c: &mut Craft, held: &[V], row: V, column: V) -> Made<Vec<V>> {
        let (lane, _) = c.seat();
        let n = held[0];
        let line = c.shr(lane, 1);
        let line = c.add(row, line);
        let four = c.uk(Op::And, lane, 1);
        let four = c.shl(four, 2);
        let across = c.add(n, four);
        let left = Self::read(c, &self.left, &[(Kind::Row, line), (Kind::Across, across)])?;
        let down = c.shr(lane, 2);
        let down = c.add(n, down);
        let right = Self::read(c, &self.right, &[(Kind::Down, down), (Kind::Column, column)])?;
        let mut sums = held[1..].to_vec();
        let (quad, x) = (c.uk(Op::And, lane, !3), c.uk(Op::And, lane, 3));
        let was = std::mem::replace(&mut c.f.exact, self.exact);
        for part in 0..STEP / FOUR {
            let rows = [part, part + 2].map(|more| {
                let from = c.uk(Op::IAdd, quad, more);
                Self::passed(c, left, from)
            });
            for k in (0..FOUR).rev() {
                let from = c.uk(Op::IAdd, x, (part * FOUR + k) * FOUR);
                let line = Self::passed(c, right, from);
                for (r, row) in rows.iter().enumerate() {
                    let a = c.f.pure(Op::HalfOf((k & 1) as u8), Ty::Half, &[row[k as usize / 2]]);
                    for j in 0..FOUR as usize {
                        let b = c.f.pure(Op::HalfOf((j & 1) as u8), Ty::Half, &[line[j / 2]]);
                        let at = r * FOUR as usize + j;
                        sums[at] = c.f.pure(Op::Fma, Ty::Half, &[a, b, sums[at]]);
                    }
                }
            }
        }
        c.f.exact = was;
        sums.insert(0, c.uk(Op::IAdd, n, STEP));
        Ok(sums)
    }

    fn build(&self, g: &Func, seen: &Seen) -> Made<Func> {
        let blocks = self.side / SIDE;
        let mut c = Craft::new(g, seen.opts);
        c.f.paired = false;
        c.f.size = Some([WARP * blocks * blocks, 1, 1]);
        let (lane, warp) = c.seat();
        let (down, across) = (c.shr(warp, blocks.trailing_zeros()), c.uk(Op::And, warp, blocks - 1));
        let (down, across) = (c.shl(down, SIDE.trailing_zeros()), c.shl(across, SIDE.trailing_zeros()));
        let (row, column) = (Self::spot(&mut c, &self.row, down)?, Self::spot(&mut c, &self.column, across)?);
        let own = c.shr(lane, 2);
        let own = c.shl(own, 1);
        let first = c.add(row, own);
        let rows = [first, c.uk(Op::IAdd, first, 1)];
        let x = c.uk(Op::And, lane, 3);
        let x = c.shl(x, 2);
        let mine = c.add(column, x);
        let mut some = c.yes(false);
        for row in rows {
            for end in &self.ends {
                let own = Self::at(&mut c, &end.places, &[(Kind::Row, row), (Kind::Column, mine)]);
                let on = c.as_if(own, &end.on)?;
                let on = all_of(&mut c, on);
                some = c.or(some, on);
            }
        }
        let some = c.any(some);
        let (first, end) = (c.carry(self.first)?, c.carry(self.end)?);
        for leaf in [&self.left, &self.right] {
            let own = leaf.places.keys().map(|&v| (v, v)).collect();
            c.settle(&own, &leaf.words)?;
        }
        c.when(some, |c| {
            let none = c.f.half(0.0);
            let mut held = vec![first];
            held.extend([none; 2 * FOUR as usize]);
            let mut sums = c.while_(&held, |c, held| Ok(c.lt(held[0], end)), |c, held| self.turned(c, held, row, mine))?;
            sums.remove(0);
            let wide = c.sub(end, first);
            let [near, far] = [STEP, self.side].map(|by| {
                let top = c.uk(Op::IAdd, wide, by - 1);
                c.uk(Op::And, top, !(by - 1))
            });
            let short = c.ne(near, far);
            let was = std::mem::replace(&mut c.f.exact, true);
            for sum in &mut sums {
                let plain = c.f.pure(Op::FAdd, Ty::Half, &[*sum, none]);
                *sum = c.pick(short, plain, *sum);
            }
            c.f.exact = was;
            for (row, sums) in rows.into_iter().zip(sums.chunks(FOUR as usize)) {
                for end in &self.ends {
                    let mut own = Self::at(c, &end.places, &[(Kind::Row, row), (Kind::Column, mine)]);
                    for &(phi, spot, half) in &self.sums {
                        let value = match half {
                            None => sums[spot as usize],
                            Some(0) => {
                                let high = self.sums.iter().find(|other| other.0 == phi && other.2 == Some(1));
                                let Some(high) = high else { return refuse("half a sum of products") };
                                c.u(Op::PackHalves, &[sums[spot as usize], sums[high.1 as usize]])
                            }
                            Some(_) => continue,
                        };
                        own.insert(phi, value);
                    }
                    let roots: Vec<V> = end.args.iter().chain(&end.on).copied().collect();
                    let made = c.as_if(own, &roots)?;
                    let (args, on) = made.split_at(end.args.len());
                    let on = all_of(c, on.iter().copied());
                    let store = c.does(end.op, Ty::None, args);
                    c.f.only_where(store, Some(on));
                }
            }
            Ok(())
        })?;
        Ok(c.finish())
    }
}

impl Family for Products {
    fn name(&self) -> &'static str {
        "a product of matrices, tile by tile"
    }

    fn fits(&self, seen: &Seen) -> Option<Site> {
        let f = seen.f;
        let threads = seen.threads();
        if seen.opts.stage != ShaderStage::Compute || !matches!(threads, 64 | 256) || seen.loops().len() != 1 {
            return None;
        }
        let count = |test: &dyn Fn(V) -> bool| (0..f.insts.len() as u32).map(V).filter(|&v| seen.live[v.0 as usize] && test(v)).count();
        let sums = count(&|v| f.op(v) == Op::Fma && f.ty(v) == Ty::Half);
        let kept = count(&|v| f.op(v) == Op::StoreShared);
        let fits = sums == 64 * root(threads) as usize && kept == 4 * FOUR as usize && seen.body().count() <= MOST_STEPS;
        fits.then(Site::default)
    }

    fn make(&self, seen: &Seen, _: &Site) -> Result<Func, Refused> {
        let mut own = deepened(seen.f);
        let turn = {
            let seen = Seen::of(&own, seen.opts);
            let [turns] = seen.loops() else { return refuse("a product of matrices with more than one loop") };
            turns.count.as_ref().and_then(|count| turns.counter(count.counter).map(|counter| (count.counter, counter.start)))
        };
        let Some(turn) = turn else { return refuse("a product of matrices with no count") };
        raised(&mut own, turn);
        let seen = &Seen::of(&own, seen.opts);
        let ways = Ways::of(seen);
        let mut g = own.clone();
        g.exact = false;
        let plan = Plan::of(seen, &ways, &mut g)?;
        plan.build(&g, seen)
    }
}

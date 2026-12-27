use std::collections::BTreeSet;
use crate::lane::maps::HashMap;

use super::super::ir::*;
use super::super::{Refused, refuse};
use super::corpo_counts::counted;
use super::corpo_flat::{Flat, Made, all_of, any, asked, below, home, opening, path, place, plain, total};
use super::corpo_slots::{held, index, words};
use super::corpo_sums::{elects, granted, parts};
use super::corpo_trees::bare;
use super::corpo_ways::Ways;
use super::{Craft, Family, Seen, Site, Sum, Told, deepened};
use crate::spirv::ShaderStage;

const WARP: u32 = 32;
const FEWEST: usize = 4;
const HOPS: [u8; 5] = [1, 2, 4, 8, 16];

pub(super) struct Tiles;

#[derive(Default)]
struct Ops {
    waits: Vec<V>,
    stores: Vec<V>,
    loads: Vec<V>,
    counts: Vec<V>,
    lists: Vec<V>,
}

struct Class {
    bit: u32,
    row: u32,
    tally: V,
    asks: BTreeSet<V>,
}

struct Row {
    base: V,
    terms: Vec<(V, u32)>,
    first: u32,
    step: u32,
    room: V,
    least: u32,
    by: u32,
}

struct Chunks {
    base: V,
    terms: Vec<(V, u32)>,
    first: u32,
    bytes: V,
    ahead: u32,
    moves: bool,
    by: u32,
    full: u32,
    tail: u32,
}

struct List {
    bases: Row,
    starts: Row,
    sum: V,
    at: V,
    cell: V,
    values: Vec<V>,
    op: Op,
}

enum Work {
    Count(Chunks),
    List(List),
}

struct Plan {
    classes: u32,
    mask: V,
    first: u32,
    common: Vec<V>,
    lead: Vec<V>,
    work: Work,
}

fn by_wave(f: &Func, at: &Sum) -> bool {
    at.only().is_some_and(|(v, by)| by == 1 && f.op(v) == Op::Input(Input::WaveInGroup))
}

fn tally(seen: &Seen, v: V) -> Option<(u32, V)> {
    let f = seen.f;
    let &[at, value] = f.args(v) else { return None };
    let (at, value) = (words(f, at)?, bare(f, value));
    let (on, sign) = counted(f, value)?;
    let whole = f.op(value) == Op::Reduce(Reduce::Add) && f.insts[value.0 as usize].guard.is_none() && !seen.partial(home(f, value));
    (whole && sign && by_wave(f, &at)).then_some((at.fixed, on))
}

fn bit(f: &Func, c: V) -> Option<(V, u32)> {
    if f.op(c) != Op::UCmp(Cmp::Ne) || !f.is(f.args(c)[1], 0) {
        return None;
    }
    let second = |v: V| f.args(v).get(1).and_then(|&k| f.constant(k));
    let word = f.args(c)[0];
    let (mut v, mut n) = match (f.op(word), second(word)) {
        (Op::And, Some(k)) if k.is_power_of_two() => (f.args(word)[0], k.trailing_zeros()),
        (Op::UBits, Some(at)) if f.is(f.args(word)[2], 1) => (f.args(word)[0], at),
        _ => return None,
    };
    loop {
        match (f.op(v), second(v)) {
            (Op::Shr, Some(k)) if k < 32 - n => n += k,
            (Op::UBits, Some(k)) if k < 32 - n && f.constant(f.args(v)[2]).is_some_and(|len| n < len) => n += k,
            (Op::And, Some(k)) if k >> n & 1 != 0 => {}
            _ => return Some((v, n)),
        }
        v = f.args(v)[0];
    }
}

fn dword(f: &Func, v: V) -> Option<(V, Sum, V)> {
    let v = bare(f, v);
    let Op::Part(k) = f.op(v) else { return None };
    let from = f.args(v)[0];
    let Op::Memory { coherent: false, .. } = f.op(from) else { return None };
    let &[at, inside] = f.args(from) else { return None };
    let (base, mut at) = place(f, at);
    at.fixed = at.fixed.wrapping_add(4 * u32::from(k));
    Some((base, at, inside))
}

impl Work {
    fn now(self, flat: &Flat, g: &mut Func) -> Self {
        match self {
            Self::Count(chunks) => Self::Count(Chunks {
                base: flat.now(g, chunks.base),
                terms: chunks.terms.iter().map(|&(v, by)| (flat.now(g, v), by)).collect(),
                bytes: flat.now(g, chunks.bytes),
                ..chunks
            }),
            Self::List(list) => Self::List(List {
                bases: list.bases.now(flat, g),
                starts: list.starts.now(flat, g),
                sum: flat.now(g, list.sum),
                at: flat.now(g, list.at),
                cell: flat.now(g, list.cell),
                values: flat.all(g, &list.values),
                op: list.op,
            }),
        }
    }
}

impl Row {
    fn now(self, flat: &Flat, g: &mut Func) -> Self {
        Self {
            base: flat.now(g, self.base),
            terms: self.terms.iter().map(|&(v, by)| (flat.now(g, v), by)).collect(),
            room: flat.now(g, self.room),
            ..self
        }
    }

    fn of(g: &mut Func, words: &[V]) -> Option<Self> {
        let all: Vec<(V, Sum, V)> = words.iter().map(|&v| dword(g, v)).collect::<Option<_>>()?;
        let limit = |k: usize| {
            let c = all[k].2;
            if g.op(c) != Op::UCmp(Cmp::Gt) {
                return None;
            }
            Some((g.args(c)[0], g.constant(g.args(c)[1])?))
        };
        let ((room, one), (other, two)) = (limit(1)?, limit(2)?);
        let by = two.wrapping_sub(one);
        let least = one.wrapping_sub(by);
        let (base, first) = (all[0].0, all[0].1.fixed);
        let step = all[1].1.fixed.wrapping_sub(first);
        for (k, (from, at, inside)) in (0u32..).zip(&all) {
            let last = g.word(least.wrapping_add(by.wrapping_mul(k)));
            let held = g.b(Op::UCmp(Cmp::Gt), &[room, last]);
            let same = *from == base && at.terms == all[0].1.terms && at.fixed == first.wrapping_add(step.wrapping_mul(k));
            if !same || held != *inside {
                return None;
            }
        }
        (other == room).then(|| Self { base, terms: all[0].1.terms.clone(), first, step, room, least, by })
    }

    fn read(&self, c: &mut Craft, k: V) -> Made<V> {
        let (base, room) = (c.carry(self.base)?, c.carry(self.room)?);
        let start = total(c, &self.terms, self.first)?;
        let more = c.uk(Op::IMul, k, self.step);
        let at = c.add(start, more);
        let last = c.uk(Op::IMul, k, self.by);
        let last = c.uk(Op::IAdd, last, self.least);
        let inside = c.lt(last, room);
        let at = c.address(base, at);
        Ok(c.load(at, inside, 1, 4)[0])
    }
}

fn limit(f: &Func, inside: V, at: &Sum) -> Option<(V, u32, u32)> {
    let Op::UCmp(cmp) = f.op(inside) else { return None };
    let &[a, b] = f.args(inside) else { return None };
    let (first, most) = match cmp {
        Cmp::Lt => (a, b),
        Cmp::Gt => (b, a),
        _ => return None,
    };
    let first = Sum::of(f, first);
    if f.op(most) != Op::IAdd || first.terms != at.terms {
        return None;
    }
    let (top, last) = (f.args(most)[0], f.constant(f.args(most)[1])?.wrapping_neg());
    let fits = f.op(top) == Op::UMax && f.is(f.args(top)[1], last) && first.fixed <= at.fixed;
    fits.then(|| (f.args(top)[0], at.fixed - first.fixed, last))
}

fn gathered(f: &Func, v: V) -> Option<BTreeSet<u32>> {
    let sum = Sum::of(f, bare(f, v));
    let one = |&(v, by): &(V, u32)| if by == 1 && f.op(v) == Op::LoadShared { f.constant(f.args(v)[0]) } else { None };
    let all: BTreeSet<u32> = sum.terms.iter().map(one).collect::<Option<_>>()?;
    (sum.fixed == 0 && all.len() == sum.terms.len()).then_some(all)
}

fn same(f: &Func, a: V, b: V, meet: (V, V)) -> bool {
    if (a, b) == meet || a == b {
        return true;
    }
    let (x, y) = (&f.insts[a.0 as usize], &f.insts[b.0 as usize]);
    if (x.op, x.ty, x.exact, x.home, y.home) != (y.op, y.ty, y.exact, NOWHERE, NOWHERE) || x.args.len() != y.args.len() {
        return false;
    }
    let all = |turned: bool| (0..x.args.len()).all(|k| same(f, x.args[k], y.args[if turned && k < 2 { 1 - k } else { k }], meet));
    all(false) || x.op.commutes() && all(true)
}

struct Entry {
    sum: V,
    base: V,
    start: V,
}

fn entry(f: &Func, at: V, class: &Class, bases: &HashMap<u32, V>) -> Option<Entry> {
    let fixed = |v: V| if f.op(v) == Op::LoadShared { f.constant(f.args(v)[0]) } else { None };
    below(f, at).into_iter().filter(|&v| f.op(v) == Op::IAdd).find_map(|sum| {
        let all = Sum::of(f, sum);
        if all.fixed != 0 || all.terms.len() != 4 || all.terms.iter().any(|term| term.1 != 1) {
            return None;
        }
        let (mut base, mut start, mut own, mut rank) = (None, None, false, false);
        for &(v, _) in &all.terms {
            let v = if f.op(v) == Op::First && fixed(f.args(v)[0]).is_some() { f.args(v)[0] } else { v };
            match f.op(v) {
                Op::Prefix => rank = parts(f, f.args(v)[0]).into_iter().collect::<BTreeSet<_>>() == class.asks,
                Op::Part(_) => start = Some(v),
                Op::LoadShared => match fixed(v) {
                    Some(place) => base = bases.get(&place).copied(),
                    None => own = words(f, f.args(v)[0]).is_some_and(|at| at.fixed == class.row && by_wave(f, &at)),
                },
                _ => return None,
            }
        }
        if rank && own { Some(Entry { sum, base: base?, start: start? }) } else { None }
    })
}

struct Look<'s, 'a> {
    seen: &'s Seen<'a>,
    ways: &'s Ways<'s>,
    ops: Ops,
    waves: u32,
    classes: Vec<Class>,
    common: BTreeSet<V>,
    lead: BTreeSet<V>,
}

impl Ops {
    fn of(seen: &Seen) -> Option<Self> {
        let mut out = Self::default();
        for (_, v) in seen.body() {
            match seen.f.op(v) {
                Op::Barrier => out.waits.push(v),
                Op::StoreShared => out.stores.push(v),
                Op::LoadShared => out.loads.push(v),
                Op::StoreMemory { .. } => out.counts.push(v),
                Op::StoreTyped { .. } => out.lists.push(v),
                op if op.writes() => return None,
                _ => {}
            }
        }
        Some(out)
    }
}

impl Look<'_, '_> {
    fn waited(&self, from: V, to: V) -> bool {
        self.ways.waited(&self.ops.waits, from, to)
    }

    fn led(&self, v: V) -> Made<bool> {
        Ok(plain(self.seen.f, &asked(self.seen, self.ways, v)?) == self.lead)
    }

    fn mask(&mut self, tallies: Vec<(V, u32, V)>) -> Made<(V, u32)> {
        let f = self.seen.f;
        let asks: Vec<BTreeSet<V>> = tallies.iter().map(|&(.., on)| parts(f, on).into_iter().collect()).collect();
        self.common = asks[1..].iter().fold(asks[0].clone(), |all, own| &all & own);
        let mut mask = None;
        for (&(tally, row, _), asks) in tallies.iter().zip(asks) {
            let own: Vec<V> = asks.difference(&self.common).copied().collect();
            let Some((word, bit)) = (if let [c] = own[..] { bit(f, c) } else { None }) else {
                return refuse("a class of tiles that is no bit of a word");
            };
            if mask.is_some_and(|mask| mask != word) || row + self.waves > held(self.seen) {
                return refuse("classes of tiles kept in two words");
            }
            mask = Some(word);
            self.classes.push(Class { bit, row, tally, asks });
        }
        self.classes.sort_by_key(|class| class.bit);
        let first = self.classes[0].bit;
        let mut rows: Vec<u32> = self.classes.iter().map(|class| class.row).collect();
        rows.sort_unstable();
        let fits = (first..).zip(&self.classes).all(|(bit, class)| class.bit == bit) && rows.windows(2).all(|two| two[1] - two[0] >= self.waves);
        match mask {
            Some(mask) if fits => Ok((mask, first)),
            _ => refuse("classes of tiles with a gap"),
        }
    }

    fn elected(&self) -> Made<()> {
        let f = self.seen.f;
        for class in &self.classes {
            let asked = asked(self.seen, self.ways, class.tally)?;
            let Some(elect) = asked.iter().find_map(|&c| elects(f, c)) else {
                return refuse("a count of tiles every lane writes");
            };
            let sure = asked.iter().all(|&c| granted(f, c, elect))
                && elect.on.is_none_or(|on| parts(f, on).iter().all(|c| self.common.contains(c)))
                && !self.seen.partial(home(f, elect.by));
            if !sure {
                return refuse("a count of tiles that may go unwritten");
            }
        }
        Ok(())
    }

    fn cleared(&mut self, zeros: &[V]) -> Made<At> {
        let f = self.seen.f;
        let Some(&last) = zeros.iter().max_by_key(|&&v| self.ways.spot(v)) else {
            return refuse("tiles counted over whatever the memory held");
        };
        let guard = |v: V| f.insts[v.0 as usize].guard;
        let mut places = BTreeSet::new();
        for &v in zeros {
            let &[at, value] = f.args(v) else { return refuse("a store with no value") };
            let Some(at) = f.constant(at).filter(|_| f.is(bare(f, value), 0)) else {
                return refuse("tiles counted from something else than nothing");
            };
            if home(f, v) != home(f, last) || guard(v) != guard(last) {
                return refuse("tiles cleared in two places");
            }
            places.insert(at);
        }
        let all = self.classes.iter().all(|class| {
            self.waited(last, class.tally) && (class.row..class.row + self.waves).all(|at| places.contains(&at))
        });
        self.lead = plain(f, &asked(self.seen, self.ways, last)?);
        let first = |c: &V| f.op(*c) == Op::UCmp(Cmp::Eq) && index(f, f.args(*c)[0]) && f.is(f.args(*c)[1], 0);
        if !all || !self.lead.iter().any(first) {
            return refuse("tiles cleared by some thread but the first");
        }
        Ok(home(f, last))
    }

    fn counts(&self, g: &mut Func) -> Made<Chunks> {
        let mut all: Vec<(Sum, V, V, Vec<V>)> = Vec::new();
        for &v in &self.ops.counts {
            let asked = plain(self.seen.f, &asked(self.seen, self.ways, v)?);
            let more: Vec<V> = asked.difference(&self.lead).copied().collect();
            let mut args = Args::from_slice(self.seen.f.args(v));
            match more[..] {
                [] => {}
                [inside] if g.is(args[1], 1) => args[1] = inside,
                _ => return refuse("tiles totalled by another thread"),
            }
            if !self.lead.is_subset(&asked) {
                return refuse("tiles totalled by every thread");
            }
            let mut told = Told::of(self.ways.at(v));
            let inside = args[1];
            let args: Vec<V> = args.iter().map(|&a| if a == inside { a } else { told.here(g, a) }).collect();
            let (base, at) = place(g, args[0]);
            all.push((at, base, args[1], args[2..].to_vec()));
        }
        all.sort_by_key(|chunk| chunk.0.fixed);
        let (first, base, by) = (all[0].0.clone(), all[0].1, all[0].3.len() as u32);
        let last = all.len() - 1;
        let tail = all[last].3.len() as u32;
        let (mut bytes, mut gaps) = (None, Vec::new());
        let mut done = 0u32;
        for (k, (at, from, inside, values)) in all.iter().enumerate() {
            let n = values.len() as u32;
            let Some((held, ahead, past)) = limit(g, *inside, at) else { return refuse("a total of tiles kept past an unknown end") };
            gaps.push((ahead, done));
            let fits = *from == base
                && at.terms == first.terms
                && at.fixed == first.fixed.wrapping_add(4 * done)
                && past == ahead + 4 * n - 1
                && (n == by || k == last && n < by)
                && bytes.is_none_or(|bytes| bytes == held);
            if !fits {
                return refuse("totals of tiles that do not follow one another");
            }
            bytes = Some(held);
            for &value in values {
                let row = self.classes.get(done as usize).map(|class| (class.row..class.row + self.waves).collect::<BTreeSet<_>>());
                if row.is_none() || gathered(g, value) != row {
                    return refuse("a total of tiles that is no sum of its waves");
                }
                done += 1;
            }
        }
        let Some(bytes) = bytes.filter(|_| done as usize == self.classes.len() && by.is_power_of_two()) else {
            return refuse("classes of tiles nobody totals");
        };
        let ahead = gaps[0].0;
        let moves = gaps.iter().all(|gap| gap.0 == ahead);
        if !moves && gaps.iter().any(|gap| gap.0 != ahead + 4 * gap.1) {
            return refuse("totals of tiles held to different ends");
        }
        let full = if tail == by { done } else { done - tail };
        Ok(Chunks { base, terms: first.terms, first: first.fixed, bytes, ahead, moves, by, full, tail })
    }

    fn summed(&self, after: &[V]) -> Made<HashMap<u32, V>> {
        let f = self.seen.f;
        let mut bases = HashMap::default();
        let mut rows: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); self.classes.len()];
        for &v in after {
            let &[at, value] = f.args(v) else { return refuse("a store with no value") };
            let Some(at) = f.constant(at).filter(|_| home(f, v) == home(f, after[0])) else {
                return refuse("tiles summed in two places");
            };
            let Some(k) = self.classes.iter().position(|class| (class.row..class.row + self.waves).contains(&at)) else {
                bases.insert(at, value);
                continue;
            };
            let row = self.classes[k].row;
            if gathered(f, value) != Some((row..at).collect()) || !rows[k].insert(at) {
                return refuse("tiles before a wave that are no sum");
            }
        }
        if rows.iter().any(|row| row.len() as u32 != self.waves) {
            return refuse("a wave of tiles with no place of its own");
        }
        for &load in self.ops.loads.iter().filter(|&&load| home(f, load) == home(f, after[0])) {
            let at = f.args(load)[0];
            let late = after.iter().any(|&store| f.args(store)[0] == at && self.ways.spot(store) < self.ways.spot(load));
            if f.constant(at).is_none() || late {
                return refuse("tiles summed after they were");
            }
        }
        Ok(bases)
    }

    fn lists(&self, g: &mut Func, after: &[V]) -> Made<List> {
        let f = self.seen.f;
        let bases = self.summed(after)?;
        let Some(&last) = after.iter().max_by_key(|&&v| self.ways.spot(v)) else { return refuse("tiles listed with no sums") };
        for &load in self.ops.loads.iter().filter(|&&load| home(f, load) != home(f, last)) {
            if !self.waited(last, load) {
                return refuse("tiles listed before they are summed");
            }
        }
        if self.ops.lists.len() != self.classes.len() {
            return refuse("a class of tiles listed twice");
        }
        let mut found: Vec<Option<(V, V, Vec<V>, Entry)>> = self.classes.iter().map(|_| None).collect();
        for &v in &self.ops.lists {
            let asked = plain(f, &asked(self.seen, self.ways, v)?);
            let Some(k) = self.classes.iter().position(|class| class.asks == asked) else {
                return refuse("tiles listed by lanes of no class");
            };
            let mut told = Told::of(self.ways.at(v));
            let args = Args::from_slice(f.args(v));
            let args: Vec<V> = args.iter().map(|&a| told.here(g, a)).collect();
            let Some(own) = entry(g, args[1], &self.classes[k], &bases) else {
                return refuse("a tile listed at some other place");
            };
            if f.op(v) != f.op(self.ops.lists[0]) {
                return refuse("tiles listed two ways");
            }
            found[k] = Some((args[1], args[0], args[2..].to_vec(), own));
        }
        let Some(found) = found.into_iter().collect::<Option<Vec<_>>>() else { return refuse("a class of tiles never listed") };
        let (at, cell, values, lead) = &found[0];
        let within = below(g, *at);
        for (other, from, stored, own) in &found[1..] {
            let alike = from == cell && stored == values && same(g, *other, *at, (own.sum, lead.sum));
            if !alike || within.contains(&own.sum) || below(g, *other).contains(&lead.sum) {
                return refuse("classes of tiles listed differently");
            }
        }
        let starts: Vec<V> = found.iter().map(|one| one.3.start).collect();
        let firsts: Vec<V> = found.iter().map(|one| one.3.base).collect();
        let (Some(bases), Some(starts)) = (Row::of(g, &firsts), Row::of(g, &starts)) else {
            return refuse("lists of tiles that start at no regular place");
        };
        Ok(List { bases, starts, sum: lead.sum, at: *at, cell: *cell, values: values.clone(), op: f.op(self.ops.lists[0]) })
    }

    fn looked(&self, g: &mut Func, zeros: At) -> Made<Flat> {
        let f = self.seen.f;
        let exit = self.seen.graph.idom[zeros as usize];
        let entry = opening(self.seen, self.ways, exit);
        let known = |c: &V| any(f, *c).is_some_and(|on| parts(f, on).iter().all(|part| self.common.contains(part)));
        if !path(self.seen, self.ways, entry)?.iter().all(known) {
            return refuse("tiles looked up only by some waves");
        }
        let inside = self.ways.between(entry, exit).into_iter().chain((entry != exit).then_some(entry));
        let writes = |b: At| f.blocks[b as usize].body.iter().any(|&v| f.op(v).writes());
        if inside.into_iter().any(writes) {
            return refuse("tiles looked up with an effect");
        }
        let mut flat = Flat::of(HashMap::default());
        flat.between(self.seen, self.ways, g, entry, exit)?;
        Ok(flat)
    }
}

fn row(c: &mut Craft, class: V, warp: V) -> V {
    let class = c.shl(class, WARP.trailing_zeros());
    c.add(class, warp)
}

fn counted_by(c: &mut Craft, warps: u32) -> (V, V) {
    let (lane, warp) = c.seat();
    let at = row(c, warp, lane);
    let n = c.shared_load(at);
    let (warps, zero) = (c.word(warps), c.word(0));
    let there = c.lt(lane, warps);
    (at, c.pick(there, n, zero))
}

impl Plan {
    fn of(seen: &Seen, g: &mut Func) -> Made<Self> {
        let f = seen.f;
        let Some(ops) = Ops::of(seen) else { return refuse("tiles with something else to do") };
        let mut tallies = Vec::new();
        let mut rest = Vec::new();
        for &v in &ops.stores {
            match tally(seen, v) {
                Some((row, on)) => tallies.push((v, row, on)),
                None => rest.push(v),
            }
        }
        let warps = seen.threads() / WARP;
        if tallies.len() < FEWEST || tallies.len() as u32 > warps.min(WARP) {
            return refuse("too few classes of tiles, or too many");
        }
        let ways = Ways::of(seen);
        let mut look = Look {
            seen,
            ways: &ways,
            ops,
            waves: seen.threads() / seen.lanes(),
            classes: Vec::new(),
            common: BTreeSet::new(),
            lead: BTreeSet::new(),
        };
        let (mask, first) = look.mask(tallies)?;
        look.elected()?;
        let (zeros, after): (Vec<V>, Vec<V>) = rest.into_iter().partition(|&v| look.waited(v, look.classes[0].tally));
        let zeros = look.cleared(&zeros)?;
        for &v in &after {
            if !look.led(v)? {
                return refuse("tiles summed by another thread");
            }
        }
        let late = |v: V| look.classes.iter().all(|class| look.waited(class.tally, v));
        if !after.iter().chain(&look.ops.loads).all(|&v| late(v)) {
            return refuse("tiles read before they are counted");
        }
        let flat = look.looked(g, zeros)?;
        let work = match (look.ops.counts.is_empty(), look.ops.lists.is_empty()) {
            (false, true) if after.is_empty() => Work::Count(look.counts(g)?),
            (true, false) if !after.is_empty() => Work::List(look.lists(g, &after)?),
            _ => return refuse("tiles neither totalled nor listed"),
        };
        let work = work.now(&flat, g);
        let named = |c: &V| f.op(*c) == Op::UCmp(Cmp::Eq) && index(f, f.args(*c)[0]);
        Ok(Self {
            classes: look.classes.len() as u32,
            mask: flat.now(g, mask),
            first,
            common: look.common.iter().map(|&c| flat.now(g, c)).collect(),
            lead: look.lead.iter().filter(|c| !named(*c)).map(|&c| flat.now(g, c)).collect(),
            work,
        })
    }

    fn build(&self, g: &Func, seen: &Seen) -> Made<Func> {
        let mut c = Craft::new(g, seen.opts);
        c.f.paired = false;
        c.f.shared = Some(self.classes * WARP);
        let (lane, warp) = c.seat();
        let (zero, one) = (c.word(0), c.word(1));
        let count = c.word(self.classes);
        let common = c.carry_all(&self.common)?;
        let live = all_of(&mut c, common);
        let lead = c.as_first(&self.lead)?;
        let lead = all_of(&mut c, lead);
        let word = c.carry(self.mask)?;
        let word = c.bits(word, self.first, self.classes);
        let mine = c.pick(live, word, zero);
        let left = c.total(Reduce::Or, mine);
        let own = c.while_(
            &[left, zero],
            |c, held| Ok(c.ne(held[0], zero)),
            |c, held| {
                let (class, on, next) = Self::turn(c, held[0], mine);
                let with = c.does(Op::MaskWord(0), Ty::U32, &[on]);
                let many = c.u(Op::BitCount, &[with]);
                let this = c.eq(lane, class);
                Ok(vec![next, c.pick(this, many, held[1])])
            },
        )?[1];
        let named = c.lt(lane, count);
        c.when(named, |c| {
            let at = row(c, lane, warp);
            c.shared_store(at, own);
            Ok(())
        })?;
        c.barrier();
        let summing = c.lt(warp, count);
        let summing = c.and(summing, lead);
        let warps = seen.threads() / WARP;
        match &self.work {
            Work::Count(chunks) => {
                c.when(summing, |c| {
                    let (_, n) = counted_by(c, warps);
                    let sum = c.total(Reduce::Add, n);
                    let first = c.eq(lane, zero);
                    c.when(first, |c| chunks.store(c, warp, sum))
                })?;
            }
            Work::List(list) => {
                c.when(summing, |c| {
                    let (at, n) = counted_by(c, warps);
                    let (mut sum, mut before) = (n, zero);
                    for by in HOPS {
                        let other = c.swapped_lanes(sum, by);
                        let bit = c.uk(Op::And, lane, by.into());
                        let past = c.ne(bit, zero);
                        let more = c.pick(past, other, zero);
                        before = c.add(before, more);
                        sum = c.add(sum, other);
                    }
                    let (base, start) = (list.bases.read(c, warp)?, list.starts.read(c, warp)?);
                    let first = c.add(base, start);
                    let place = c.add(first, before);
                    c.shared_store(at, place);
                    Ok(())
                })?;
                c.barrier();
                let cell = c.carry(list.cell)?;
                let values = c.carry_all(&list.values)?;
                c.bring(list.at, list.sum)?;
                let bit = c.u(Op::Shl, &[one, lane]);
                let below = c.sub(bit, one);
                let left = c.pick(lead, left, zero);
                c.while_(
                    &[left],
                    |c, held| Ok(c.ne(held[0], zero)),
                    |c, held| {
                        let (class, on, next) = Self::turn(c, held[0], mine);
                        let with = c.does(Op::MaskWord(0), Ty::U32, &[on]);
                        let before = c.u(Op::And, &[with, below]);
                        let rank = c.u(Op::BitCount, &[before]);
                        c.when(on, |c| {
                            let at = row(c, class, warp);
                            let first = c.shared_load(at);
                            let place = c.add(first, rank);
                            c.stand(list.sum, place);
                            let mut args = Args::from_slice(&[cell, c.carry(list.at)?]);
                            args.extend(values.iter().copied());
                            c.does(list.op, Ty::None, &args);
                            Ok(())
                        })?;
                        Ok(vec![next])
                    },
                )?;
            }
        }
        Ok(c.finish())
    }

    fn turn(c: &mut Craft, left: V, mine: V) -> (V, V, V) {
        let class = c.u(Op::LowBit, &[left]);
        let (zero, one) = (c.word(0), c.word(1));
        let own = c.u(Op::Shr, &[mine, class]);
        let own = c.u(Op::And, &[own, one]);
        let on = c.ne(own, zero);
        let less = c.sub(left, one);
        let next = c.u(Op::And, &[left, less]);
        (class, on, next)
    }
}

impl Chunks {
    fn store(&self, c: &mut Craft, class: V, value: V) -> Made<()> {
        let (base, bytes) = (c.carry(self.base)?, c.carry(self.bytes)?);
        let start = total(c, &self.terms, self.first)?;
        let lead = c.uk(Op::And, class, !(self.by - 1));
        let lead = c.shl(lead, 2);
        let mut last = c.word(self.ahead + 4 * self.by - 1);
        if self.tail != self.by {
            let (tail, full) = (c.word(self.ahead + 4 * self.tail - 1), c.word(self.full));
            let whole = c.lt(class, full);
            last = c.pick(whole, last, tail);
        }
        let mut first = c.uk(Op::ISub, start, self.ahead);
        if self.moves {
            first = c.add(first, lead);
        } else {
            last = c.add(last, lead);
        }
        let most = c.u(Op::UMax, &[bytes, last]);
        let room = c.sub(most, last);
        let inside = c.lt(first, room);
        let more = c.shl(class, 2);
        let more = c.add(start, more);
        let at = c.address(base, more);
        c.store(at, inside, &[value]);
        Ok(())
    }
}

impl Family for Tiles {
    fn name(&self) -> &'static str {
        "tiles sorted by class"
    }

    fn fits(&self, seen: &Seen) -> Option<Site> {
        let threads = seen.threads();
        let fits = seen.opts.stage == ShaderStage::Compute && threads.is_multiple_of(WARP) && threads / WARP <= WARP && seen.loops().is_empty();
        let tallies = || seen.body().filter(|&(_, v)| seen.f.op(v) == Op::StoreShared && tally(seen, v).is_some()).count();
        (fits && tallies() >= FEWEST).then(Site::default)
    }

    fn make(&self, seen: &Seen, _: &Site) -> Result<Func, Refused> {
        let own = deepened(seen.f);
        let seen = &Seen::of(&own, seen.opts);
        let mut g = own.clone();
        let plan = Plan::of(seen, &mut g)?;
        plan.build(&g, seen)
    }
}

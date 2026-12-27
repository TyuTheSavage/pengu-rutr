use std::collections::BTreeSet;
use crate::lane::maps::{HashMap, HashSet};

use super::super::ir::*;
use super::super::pass::Among;
use super::super::{Refused, refuse};
use super::ceu_lanes::Lanes;
use super::corpo_flat::{Flat, Made, all_of, asked, below, home, packed, plain};
use super::corpo_slots::shared;
use super::corpo_ways::Ways;
use super::{Craft, Family, Seen, Site, Sum, deepened};
use crate::spirv::ShaderStage;

const WARP: usize = 32;
const FEWEST_WAITS: usize = 5;
const MOST_ROWS: usize = 256;
const HOPS: [u8; 5] = [16, 8, 4, 2, 1];
const HELD: Op = Op::Literal(u8::MAX);

pub(super) struct Folds;

struct Step {
    v: V,
    at: Vec<Option<u32>>,
    on: Vec<bool>,
    deep: bool,
}

struct Grid {
    rows: usize,
    columns: usize,
    row: usize,
    column: usize,
}

impl Grid {
    fn thread(&self, column: usize, row: usize) -> usize {
        column * self.column + row * self.row
    }
}

struct Leaf {
    places: Vec<Vec<u32>>,
    values: Vec<V>,
    asks: BTreeSet<V>,
}

struct Run {
    held: HashMap<V, V>,
    words: Vec<V>,
    halves: Vec<[V; 2]>,
}

fn rank(seen: &Seen, lanes: &mut Lanes, c: V) -> Option<Vec<u32>> {
    let f = seen.f;
    let &[a, b] = f.args(c) else { return None };
    let (x, most) = match f.op(c) {
        Op::UCmp(Cmp::Lt) => (a, b),
        Op::UCmp(Cmp::Gt) => (b, a),
        _ => return None,
    };
    if !seen.even(most, Among::Group) {
        return None;
    }
    let sum = Sum::of(f, x);
    let mut place = vec![sum.fixed; lanes.threads as usize];
    let mut grain = 32;
    for &(v, by) in &sum.terms {
        let row = lanes.row(v);
        if row.iter().all(Option::is_some) {
            for (place, k) in place.iter_mut().zip(row.iter()) {
                *place = place.checked_add(k.unwrap().checked_mul(by)?)?;
            }
        } else if seen.even(v, Among::Group) {
            grain = grain.min(by.trailing_zeros() + f.zeros(v, 8).trailing_ones());
        } else {
            return None;
        }
    }
    let most = place.iter().max()?;
    (grain >= 32 || most >> grain == 0).then_some(place)
}

fn spread(place: &[u32]) -> Vec<u32> {
    let all: BTreeSet<u32> = place.iter().copied().collect();
    all.into_iter().collect()
}

fn grid(ranks: &[Vec<u32>], threads: usize) -> Option<Grid> {
    let (rows, columns) = match ranks {
        [rows] => (rows, None),
        [a, b] if spread(a).len() >= spread(b).len() => (a, Some(b)),
        [a, b] => (b, Some(a)),
        _ => return None,
    };
    let steps = spread(rows);
    let sides = columns.map_or_else(|| vec![0], |columns| spread(columns));
    let find = |x: usize, y: usize| (0..threads).find(|&k| rows[k] == steps[y] && columns.is_none_or(|columns| columns[k] == sides[x]));
    if steps.len() < 2 || steps.len() * sides.len() != threads {
        return None;
    }
    let row = find(0, 1)?;
    let column = if sides.len() > 1 { find(1, 0)? } else { 0 };
    let out = Grid { rows: steps.len(), columns: sides.len(), row, column };
    let fits = (0..out.columns).all(|x| {
        (0..out.rows).all(|y| {
            let k = out.thread(x, y);
            k < threads && rows[k] == steps[y] && columns.is_none_or(|columns| columns[k] == sides[x])
        })
    });
    fits.then_some(out)
}

fn worked(b: &mut Func, v: V, held: &HashMap<V, V>, memo: &mut HashMap<V, V>) -> Option<V> {
    if let Some(&made) = held.get(&v).or_else(|| memo.get(&v)) {
        return Some(made);
    }
    let Inst { op, ty, args, home, .. } = b.insts[v.0 as usize].clone();
    if home != NOWHERE || matches!(op, Op::Input(_)) {
        return None;
    }
    let args = args.iter().map(|&a| worked(b, a, held, memo)).collect::<Option<Args>>()?;
    let made = match (op, ty) {
        (Op::Const(bits), Ty::U32) => b.word(bits),
        (Op::Const(bits), Ty::Bool) => b.yes(bits != 0),
        (Op::Const(bits), Ty::Half) => b.half(f32::from_bits(bits)),
        (Op::Const(bits), Ty::F32) => b.float_bits(bits),
        _ => b.pure(op, ty, &args),
    };
    memo.insert(v, made);
    Some(made)
}

fn token(f: &mut Func, row: usize, word: usize) -> V {
    let (row, word) = (f.word(row as u32), f.word(word as u32));
    f.pure(HELD, Ty::U32, &[row, word])
}

fn folded(f: &mut Func, mut list: Vec<V>) -> V {
    while list.len() > 1 {
        let far = list.split_off(list.len() / 2);
        for (own, far) in list.iter_mut().zip(far) {
            *own = f.pure(Op::FAdd, Ty::Half, &[*own, far]);
        }
    }
    list[0]
}

struct Look<'s, 'a> {
    seen: &'s Seen<'a>,
    ways: &'s Ways<'s>,
    grid: Grid,
    leaf: Leaf,
    steps: Vec<Step>,
    exact: bool,
}

impl Look<'_, '_> {
    fn alike(&self) -> bool {
        (1..self.grid.columns).all(|x| {
            let mut moved = HashMap::default();
            for places in &self.leaf.places {
                for y in 0..self.grid.rows {
                    moved.insert(places[self.grid.thread(0, y)], places[self.grid.thread(x, y)]);
                }
            }
            self.steps.iter().all(|step| {
                (0..self.grid.rows).all(|y| {
                    let (own, far) = (self.grid.thread(0, y), self.grid.thread(x, y));
                    step.on[own] == step.on[far]
                        && (!step.on[own] || step.at[own].is_some_and(|at| moved.get(&at).copied() == step.at[far]))
                })
            })
        })
    }

    fn run(&self, b: &mut Func, count: usize) -> Option<Run> {
        let f = self.seen.f;
        let rows = self.grid.rows;
        let mut memory: HashMap<u32, V> = HashMap::default();
        let mut words = Vec::new();
        let mut halves = Vec::new();
        for (w, places) in self.leaf.places.iter().enumerate() {
            let zero = b.word(0);
            let own: Vec<V> = (0..rows).map(|y| if y < count { token(b, y, w) } else { zero }).collect();
            for (y, &v) in own.iter().enumerate() {
                memory.insert(places[self.grid.thread(0, y)], v);
            }
            let sums = [0, 1].map(|k| {
                let list = own.iter().map(|&v| b.pure(Op::HalfOf(k), Ty::Half, &[v])).collect();
                folded(b, list)
            });
            words.push(b.u(Op::PackHalves, &sums));
            halves.push(sums);
        }
        let mut held: Vec<HashMap<V, V>> = vec![HashMap::default(); rows];
        for step in &self.steps {
            let busy = |y: &usize| step.on[self.grid.thread(0, *y)] && (!step.deep || *y < count);
            let mut kept = Vec::new();
            for y in (0..rows).filter(busy) {
                let at = step.at[self.grid.thread(0, y)]?;
                if f.op(step.v) == Op::LoadShared {
                    held[y].insert(step.v, *memory.get(&at)?);
                } else {
                    kept.push((at, worked(b, f.args(step.v)[1], &held[y], &mut HashMap::default())?));
                }
            }
            let places: HashSet<u32> = kept.iter().map(|kept| kept.0).collect();
            if places.len() != kept.len() {
                return None;
            }
            memory.extend(kept);
        }
        Some(Run { held: held.swap_remove(0), words, halves })
    }

    fn totals(&self, b: &mut Func, g: &mut Func, runs: &[Run], outs: &[V]) -> Made<HashMap<V, V>> {
        let f = self.seen.f;
        let mut swaps = HashMap::default();
        let mut met = HashSet::default();
        let mut stack: Vec<V> = Vec::new();
        for &out in outs {
            stack.extend(f.args(out).iter().chain(&f.insts[out.0 as usize].guard).copied());
        }
        while let Some(v) = stack.pop() {
            if !met.insert(v) {
                continue;
            }
            let inst = &f.insts[v.0 as usize];
            let leans = matches!(inst.ty, Ty::U32 | Ty::Half) && below(f, v).into_iter().any(|v| f.op(v) == Op::LoadShared);
            if leans {
                let mut memos: Vec<HashMap<V, V>> = vec![HashMap::default(); runs.len()];
                let mut is = |b: &mut Func, want: &dyn Fn(&Run) -> V| {
                    runs.iter().zip(&mut memos).all(|(run, memo)| worked(b, v, &run.held, memo) == Some(want(run)))
                };
                let found = (0..self.leaf.values.len()).find_map(|w| {
                    if inst.ty == Ty::U32 {
                        is(b, &|run| run.words[w]).then_some((w, None))
                    } else {
                        (0..2).find(|&k| is(b, &|run| run.halves[w][k])).map(|k| (w, Some(k)))
                    }
                });
                if let Some((w, half)) = found {
                    let word = token(g, 0, w);
                    swaps.insert(v, half.map_or(word, |k| g.pure(Op::HalfOf(k as u8), Ty::Half, &[word])));
                    continue;
                }
                if inst.op == Op::LoadShared {
                    return refuse("a sum read before it is whole");
                }
            }
            stack.extend(inst.args.iter().chain(&inst.guard).copied());
        }
        Ok(swaps)
    }
}

fn kept(f: &Func, lanes: &mut Lanes, v: V) -> Option<Vec<u32>> {
    lanes.row(f.args(v)[0]).iter().copied().collect()
}

fn leaf(seen: &Seen, ways: &Ways, lanes: &mut Lanes, heads: &[V]) -> Made<Leaf> {
    let f = seen.f;
    let (zeros, stores): (Vec<V>, Vec<V>) = heads.iter().partition(|&&v| f.is(f.args(v)[1], 0));
    let Some(&first) = stores.first() else { return refuse("a column with nothing to sum") };
    let guard = |v: V| f.insts[v.0 as usize].guard;
    let mut places = Vec::new();
    for &v in &stores {
        let Some(at) = kept(f, lanes, v) else { return refuse("a column kept at an unknown place") };
        if home(f, v) != home(f, first) || guard(v) != guard(first) {
            return refuse("a column written in two places");
        }
        places.push(at);
    }
    for &v in &zeros {
        if !asked(seen, ways, v)?.is_empty() || ways.spot(v).0 != 0 {
            return refuse("a column cleared only by some lanes");
        }
    }
    let cleared: Vec<Option<Vec<u32>>> = zeros.iter().map(|&v| kept(f, lanes, v)).collect();
    let all: HashSet<u32> = places.iter().flatten().copied().collect();
    let fits = places.iter().all(|at| cleared.iter().any(|zero| zero.as_ref() == Some(at)));
    if !fits || all.len() != places.len() * lanes.threads as usize {
        return refuse("a column kept over something else");
    }
    let values = stores.iter().map(|&v| f.args(v)[1]).collect();
    Ok(Leaf { places, values, asks: plain(f, &asked(seen, ways, first)?) })
}

impl Family for Folds {
    fn name(&self) -> &'static str {
        "columns summed over a group in halves"
    }

    fn fits(&self, seen: &Seen) -> Option<Site> {
        let f = seen.f;
        if seen.opts.stage != ShaderStage::Compute || !seen.loops().is_empty() {
            return None;
        }
        let count = |test: &dyn Fn(V) -> bool| seen.body().filter(|&(_, v)| test(v)).count();
        let sums = |v: V| f.op(v) == Op::StoreShared && below(f, f.args(v)[1]).into_iter().any(|v| f.op(v) == Op::FAdd && f.ty(v) == Ty::Half);
        let fits = count(&|v| f.op(v) == Op::Barrier) >= FEWEST_WAITS && count(&sums) >= FEWEST_WAITS;
        fits.then(Site::default)
    }

    fn make(&self, seen: &Seen, _: &Site) -> Result<Func, Refused> {
        let own = deepened(seen.f);
        let seen = &Seen::of(&own, seen.opts);
        let f = seen.f;
        let ways = Ways::of(seen);
        let Some(mut lanes) = Lanes::of(seen, &ways) else { return refuse("a column in a group of no known shape") };
        let list: Vec<V> = seen.body().map(|(_, v)| v).filter(|&v| shared(f.op(v))).collect();
        let writes = |v: V| f.op(v).writes() && !shared(f.op(v)) && f.op(v) != Op::Barrier;
        let outs: Vec<V> = seen.body().map(|(_, v)| v).filter(|&v| writes(v)).collect();
        let Some(start) = list.iter().position(|&v| f.op(v) == Op::LoadShared) else { return refuse("a column nobody sums") };
        if list.iter().any(|&v| matches!(f.op(v), Op::SharedAtomic(_))) {
            return refuse("a column summed by atomics");
        }
        let (heads, tail) = list.split_at(start);
        let leaf = leaf(seen, &ways, &mut lanes, heads)?;
        let mut ranks = Vec::new();
        for &c in &leaf.asks {
            if lanes.row(c).iter().all(|told| *told == Some(1)) || seen.even(c, Among::Group) {
                continue;
            }
            let Some(place) = rank(seen, &mut lanes, c) else { return refuse("a column of no plain shape") };
            ranks.push(place);
        }
        let threads = lanes.threads as usize;
        let Some(grid) = grid(&ranks, threads) else { return refuse("a column of no plain shape") };
        if !grid.rows.is_power_of_two() || grid.rows < WARP || grid.rows > MOST_ROWS {
            return refuse("a column of an odd height");
        }
        let mut numbered = |v: V| -> Made<(bool, Vec<bool>)> {
            let asks = plain(f, &asked(seen, &ways, v)?);
            let deep = leaf.asks.is_subset(&asks);
            let mut on = vec![true; threads];
            for &c in &asks {
                if deep && leaf.asks.contains(&c) {
                    continue;
                }
                let row = lanes.row(c);
                for (on, told) in on.iter_mut().zip(row.iter()) {
                    let Some(told) = told else { return refuse("a step of a sum only some columns take") };
                    *on &= *told != 0;
                }
            }
            Ok((deep, on))
        };
        let mut marks = Vec::new();
        for &v in tail.iter().chain(&outs) {
            marks.push(numbered(v)?);
        }
        let last = marks.split_off(tail.len());
        let lead = |on: &[bool]| (0..grid.columns).all(|x| (0..grid.rows).all(|y| on[grid.thread(x, y)] == (y == 0)));
        if outs.is_empty() || !last.iter().all(|(deep, on)| *deep && lead(on)) || outs.iter().any(|&v| home(f, v) != home(f, outs[0])) {
            return refuse("a sum kept by some lane but the first");
        }
        let steps: Vec<Step> = tail.iter().zip(marks).map(|(&v, (deep, on))| Step { v, at: lanes.row(f.args(v)[0]).to_vec(), on, deep }).collect();
        let adds = |v: &V| f.op(*v) == Op::FAdd && f.ty(*v) == Ty::Half;
        let sums = steps.iter().filter(|step| f.op(step.v) == Op::StoreShared).flat_map(|step| below(f, f.args(step.v)[1])).filter(adds);
        let exact: BTreeSet<bool> = sums.map(|v| f.insts[v.0 as usize].exact).collect();
        let Some(&exact) = exact.first().filter(|_| exact.len() == 1) else { return refuse("a column summed in two manners") };
        let look = Look { seen, ways: &ways, grid, leaf, steps, exact };
        if !look.alike() {
            return refuse("columns summed differently");
        }
        let mut bench = f.clone();
        bench.exact = false;
        let runs: Option<Vec<Run>> = (1..=look.grid.rows).map(|count| look.run(&mut bench, count)).collect();
        let Some(runs) = runs else { return refuse("a sum of something never written") };
        let mut g = f.clone();
        let swaps = look.totals(&mut bench, &mut g, &runs, &outs)?;
        look.build(g, swaps, list[..start].iter().rev().copied().find(|&v| !f.is(f.args(v)[1], 0)).unwrap(), &outs)
    }
}

impl Look<'_, '_> {
    fn build(&self, mut g: Func, swaps: HashMap<V, V>, store: V, outs: &[V]) -> Made<Func> {
        let (f, ways) = (self.seen.f, self.ways);
        let mut flat = Flat::of(swaps);
        flat.over(self.seen, ways, &mut g, home(f, store))?;
        flat.over(self.seen, ways, &mut g, home(f, outs[0]))?;
        let asks: Vec<V> = self.leaf.asks.iter().copied().collect();
        let asks = flat.all(&mut g, &asks);
        let values: Vec<V> = flat.all(&mut g, &self.leaf.values).into_iter().map(|v| packed(&mut g, v)).collect();
        let mut ends = Vec::new();
        for &out in outs {
            let on: Vec<V> = plain(f, &asked(self.seen, ways, out)?).into_iter().collect();
            let args = Args::from_slice(f.args(out));
            ends.push((f.op(out), flat.all(&mut g, &args), flat.all(&mut g, &on)));
        }
        let held: Vec<V> = (0..values.len()).map(|w| token(&mut g, 0, w)).collect();
        let mut c = Craft::new(&g, self.seen.opts);
        c.f.paired = false;
        c.f.size = Some([(self.grid.columns * WARP) as u32, 1, 1]);
        let (lane, warp) = c.seat();
        let zero = c.word(0);
        let column = c.uk(Op::IMul, warp, self.grid.column as u32);
        let mut roots = asks.clone();
        roots.extend(&values);
        let mut leaves: Vec<(V, Vec<V>)> = Vec::new();
        let first = {
            let row = c.uk(Op::IMul, lane, self.grid.row as u32);
            let index = c.add(column, row);
            let own = c.as_thread(index);
            let on = c.as_if(own, &asks)?;
            all_of(&mut c, on)
        };
        let some = c.any(first);
        c.when(some, |c| {
            for part in 0..self.grid.rows / WARP {
                let row = c.uk(Op::IAdd, lane, (part * WARP) as u32);
                let row = c.uk(Op::IMul, row, self.grid.row as u32);
                let index = c.add(column, row);
                let own = c.as_thread(index);
                let made = c.as_if(own, &roots)?;
                let (on, words) = made.split_at(asks.len());
                let on = all_of(c, on.iter().copied());
                leaves.push((on, words.to_vec()));
            }
            let was = std::mem::replace(&mut c.f.exact, self.exact);
            let mut sums: Vec<[V; 2]> = Vec::new();
            for w in 0..values.len() {
                let own: Vec<V> = leaves.iter().map(|(on, words)| c.pick(*on, words[w], zero)).collect();
                sums.push([0, 1].map(|k| {
                    let list = own.iter().map(|&v| c.f.pure(Op::HalfOf(k), Ty::Half, &[v])).collect();
                    folded(&mut c.f, list)
                }));
            }
            for by in HOPS {
                for sum in &mut sums {
                    let word = c.u(Op::PackHalves, &sum[..]);
                    let far = c.swapped_lanes(word, by);
                    for (k, half) in (0..).zip(sum.iter_mut()) {
                        let far = c.f.pure(Op::HalfOf(k), Ty::Half, &[far]);
                        *half = c.f.pure(Op::FAdd, Ty::Half, &[*half, far]);
                    }
                }
            }
            c.f.exact = was;
            let lead = c.eq(lane, zero);
            c.when(lead, |c| {
                for (op, args, on) in &ends {
                    let mut own = c.as_thread(column);
                    for (&token, sum) in held.iter().zip(&sums) {
                        let word = c.u(Op::PackHalves, &sum[..]);
                        own.insert(token, word);
                    }
                    let roots: Vec<V> = args.iter().chain(on).copied().collect();
                    let made = c.as_if(own, &roots)?;
                    let (args, on) = made.split_at(args.len());
                    let on = all_of(c, on.iter().copied());
                    let store = c.does(*op, Ty::None, args);
                    c.f.only_where(store, Some(on));
                }
                Ok(())
            })
        })?;
        Ok(c.finish())
    }
}

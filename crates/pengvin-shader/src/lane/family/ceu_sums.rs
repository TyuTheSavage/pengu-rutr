use crate::lane::maps::{HashMap, HashSet};

use super::super::flow::{split, swap_values};
use super::super::ir::*;
use super::super::{Refused, refuse};
use super::ceu_copy::{Strip, bypass, drawn_from, ends, escapes, seats, threaded, turned, within};
use super::ceu_reach::words;
use super::corpo_slots::{held, index, shared};
use super::corpo_ways::Ways;
use super::{Idiom, Seen, Site, Turns, straight};
use crate::spirv::{ShaderOptions, ShaderStage};

const WARP: u32 = 32;
const MOST_COLUMNS: usize = 32;

pub(super) struct Climb;
pub(super) struct Columns;

struct Walk {
    top: At,
    before: At,
    header: At,
    test: At,
    out: At,
    counter: V,
}

fn walk(seen: &Seen, ways: &Ways, l: &Turns) -> Option<Walk> {
    let f = seen.f;
    let threads = seen.threads();
    let count = l.count.as_ref()?;
    let counter = l.counter(count.counter)?;
    let (before, &[(test, out)]) = (l.before?, &l.exits[..]) else { return None };
    let nested = seen.loops().iter().any(|o| o.header != l.header && (l.has(o.header) || o.has(l.header)));
    let plain = count.past && count.turns == Some(threads) && counter.step == 1 && f.is(counter.start, 0);
    if nested || !plain || threads <= WARP || !threads.is_multiple_of(WARP) || threads > WARP * WARP {
        return None;
    }
    let (mut b, mut side) = (before, l.header);
    loop {
        match f.blocks[b as usize].end {
            End::If(c, yes, no) if yes != no => {
                let (c, on) = straight(f, c);
                let &[x, k] = f.args(c) else { return None };
                let first = f.op(c) == Op::UCmp(Cmp::Eq) && index(f, x) && f.is(k, 0) && on == (yes == side);
                let own = Walk { top: b, before, header: l.header, test, out, counter: count.counter };
                return (first && ways.follows(0, b) && !seen.partial(b)).then_some(own);
            }
            End::Jump(_) => {
                let &[p] = &f.blocks[b as usize].preds[..] else { return None };
                (side, b) = (b, p);
            }
            _ => return None,
        }
    }
}

fn placed(f: &Func, at: V, turns: u32, is: impl Fn(V) -> bool) -> Option<u32> {
    let (mut at, mut most) = (at, u32::MAX);
    while let (Op::UMin | Op::And, &[x, k]) = (f.op(at), f.args(at)) {
        let k = f.constant(k)?;
        if f.op(at) == Op::And && k.wrapping_add(1) & k != 0 {
            return None;
        }
        most = most.min(k);
        at = x;
    }
    let sum = words(f, at);
    let (v, by) = sum.only()?;
    (by == 1 && is(v) && sum.fixed.checked_add(turns - 1)? <= most).then_some(sum.fixed)
}

fn room(seen: &Seen, v: V) -> Option<u32> {
    let (f, n) = (seen.f, seen.threads());
    let at = f.args(v)[0];
    let turning = |x: V| {
        seen.loops().iter().any(|l| {
            let whole = l.count.as_ref().is_some_and(|c| c.counter == x && c.turns == Some(n));
            whole && l.counter(x).is_some_and(|c| c.step == 1 && f.is(c.start, 0))
        })
    };
    placed(f, at, n, |x| index(f, x)).or_else(|| placed(f, at, n, turning))
}

fn stops(seen: &Seen) -> Vec<V> {
    seen.body().map(|(_, v)| v).filter(|&v| matches!(seen.f.op(v), Op::Barrier | Op::Abreast)).collect()
}

fn alone(seen: &Seen, ways: &Ways, l: &Turns, v: V) -> bool {
    seen.f.insts[v.0 as usize].guard.is_none() && l.once(seen, ways.spot(v).0)
}

struct Prefix {
    walk: Walk,
    kept: V,
    first: V,
    second: Option<V>,
    reads: Vec<V>,
    after: bool,
    room: u32,
    warps: u32,
}

fn prefix(seen: &Seen, ways: &Ways, l: &Turns) -> Option<Prefix> {
    let f = seen.f;
    let n = seen.threads();
    let walk = walk(seen, ways, l)?;
    let &[load, store] = &within(seen, l)[..] else { return None };
    let shape = f.op(load) == Op::LoadShared && f.op(store) == Op::StoreShared && !escapes(seen, l);
    if !shape || !alone(seen, ways, l, load) || !alone(seen, ways, l, store) {
        return None;
    }
    let turning = |v: V| v == walk.counter;
    let from = placed(f, f.args(load)[0], n, turning)?;
    let to = placed(f, f.args(store)[0], n, turning)?;
    let phis: Vec<V> = turned(seen, l).into_iter().filter(|&p| p != walk.counter).collect();
    let &[sum] = &phis[..] else { return None };
    let (start, next) = ends(seen, l, sum)?;
    let of = f.args(next);
    let adds = f.op(next) == Op::IAdd && of.contains(&sum) && of.contains(&load);
    let value = f.args(store)[1];
    let apart = |a: u32, b: u32| a.abs_diff(b) >= n;
    if !adds || !f.is(start, 0) || value != sum && value != next || !apart(from, to) {
        return None;
    }
    let (mut kept, mut reads) = (None, Vec::new());
    for (_, v) in seen.body().filter(|&(_, v)| shared(f.op(v)) && v != load && v != store) {
        let at = room(seen, v)?;
        let mine = placed(f, f.args(v)[0], n, |x| index(f, x)).is_some();
        match f.op(v) {
            Op::StoreShared if at == from && mine && kept.is_none() => kept = Some(v),
            Op::LoadShared if at == to && mine => reads.push(v),
            _ if apart(at, from) && apart(at, to) => {}
            _ => return None,
        }
    }
    let kept = kept.filter(|&v| f.insts[v.0 as usize].guard.is_none() && ways.follows(0, ways.spot(v).0))?;
    let waits: Vec<V> = stops(seen).into_iter().filter(|&w| ways.follows(0, ways.spot(w).0)).collect();
    let first = waits.iter().copied().filter(|&w| ways.waited(&[w], kept, load)).next_back()?;
    if reads.is_empty() || !reads.iter().all(|&r| waits.iter().any(|&w| ways.waited(&[w], store, r))) {
        return None;
    }
    let when = |v: V| {
        let (b, k) = ways.spot(v);
        (seen.graph.number[b as usize], k)
    };
    let quiet = |w: V| {
        seen.body().all(|(b, v)| {
            let between = when(first) < when(v) && when(v) < when(w);
            l.has(b) || !between || !f.op(v).writes() && !shared(f.op(v))
        })
    };
    let second = waits.iter().copied().find(|&w| when(w) > when(first)).filter(|&w| quiet(w));
    let (room, warps) = (held(seen), n / WARP);
    let fits = 4 * (room + warps) <= seen.opts.target.lds_limits.compute;
    fits.then_some(Prefix { walk, kept, first, second, reads, after: value == next, room, warps })
}

impl Idiom for Climb {
    fn name(&self) -> &'static str {
        "a running sum climbed by every warp"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        if seen.opts.stage != ShaderStage::Compute || seen.f.paired || seen.loops().is_empty() {
            return Vec::new();
        }
        let ways = Ways::of(seen);
        let l = seen.loops().iter().find(|l| prefix(seen, &ways, l).is_some());
        l.map(|l| Site { entry: l.header, ..Site::default() }).into_iter().collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, opts: &ShaderOptions) -> Result<(), Refused> {
        let plan = {
            let seen = Seen::of(f, opts);
            let ways = Ways::of(&seen);
            seen.loops().iter().find(|l| l.header == site.entry).and_then(|l| prefix(&seen, &ways, l))
        };
        let Some(plan) = plan else { return refuse("a sum that no longer runs") };
        let own = f.args(plan.kept)[1];
        let own = f.cast(own, Ty::U32);
        let (lane, warp) = seats(f);
        let (room, count, zero) = (f.word(plan.room), f.word(plan.warps), f.word(0));
        let lead = f.b(Op::UCmp(Cmp::Eq), &[lane, zero]);
        let near = f.b(Op::UCmp(Cmp::Lt), &[lane, count]);
        let (put, take) = (f.u(Op::IAdd, &[warp, room]), f.u(Op::IAdd, &[lane, room]));
        let mut strip = Strip::before(f, plan.first)?;
        let (local, all) = strip.climb(lane, own);
        strip.put(Op::StoreShared, Ty::None, &[put, all], Some(lead));
        strip.past();
        let total = strip.put(Op::LoadShared, Ty::U32, &[take], Some(near));
        let total = strip.f.select(near, total, zero);
        let (sums, _) = strip.climb(lane, total);
        let below = strip.put(Op::ReadLane, Ty::U32, &[sums, warp], None);
        let mut value = f.u(Op::IAdd, &[local, below]);
        if plan.after {
            value = f.u(Op::IAdd, &[value, own]);
        }
        let walk = plan.walk;
        bypass(f, walk.before, walk.header, walk.test, walk.out)?;
        if let Some(wait) = plan.second {
            let home = f.insts[wait.0 as usize].home;
            f.blocks[home as usize].body.retain(|&v| v != wait);
        }
        f.shared = Some(plan.room + plan.warps);
        swap_values(f, &plan.reads.iter().map(|&v| (v, value)).collect());
        Ok(())
    }
}

struct Sheet {
    walk: Walk,
    bases: Vec<u32>,
    nexts: Vec<V>,
    touched: HashSet<At>,
    wait: V,
    room: u32,
    warps: u32,
}

fn sheet(seen: &Seen, ways: &Ways, l: &Turns) -> Option<Sheet> {
    let f = seen.f;
    let n = seen.threads();
    let walk = walk(seen, ways, l)?;
    let loads = within(seen, l);
    let reads = |&v: &V| f.op(v) == Op::LoadShared && alone(seen, ways, l, v);
    if !(2..=MOST_COLUMNS).contains(&loads.len()) || !loads.iter().all(reads) {
        return None;
    }
    let phis: Vec<V> = turned(seen, l).into_iter().filter(|&p| p != walk.counter).collect();
    if phis.len() != loads.len() {
        return None;
    }
    let bare = |v: V| if f.op(v) == Op::Bits { f.args(v)[0] } else { v };
    let (mut bases, mut nexts): (Vec<u32>, Vec<V>) = (Vec::new(), Vec::new());
    for &load in &loads {
        bases.push(placed(f, f.args(load)[0], n, |v| v == walk.counter)?);
        let next = phis.iter().find_map(|&phi| {
            let (start, next) = ends(seen, l, phi)?;
            let of = f.args(next);
            let adds = f.op(next) == Op::FAdd && (of[0] == phi && bare(of[1]) == load || of[1] == phi && bare(of[0]) == load);
            (adds && f.ty(phi) == Ty::F32 && f.is(start, 0)).then_some(next)
        })?;
        if nexts.contains(&next) {
            return None;
        }
        nexts.push(next);
    }
    let apart = |a: u32, b: u32| a.abs_diff(b) >= n;
    let clear = (0..bases.len()).all(|k| bases[..k].iter().all(|&b| apart(b, bases[k])));
    if !clear || !drawn_from(seen, l, &nexts) {
        return None;
    }
    let mut stores: Vec<(usize, V)> = Vec::new();
    for (b, v) in seen.body().filter(|&(_, v)| shared(f.op(v)) && !loads.contains(&v)) {
        let at = room(seen, v)?;
        match bases.iter().position(|&base| base == at) {
            Some(k) if f.op(v) == Op::StoreShared && !seen.loops().iter().any(|l| l.has(b)) => stores.push((k, v)),
            None if bases.iter().all(|&base| apart(base, at)) => {}
            _ => return None,
        }
    }
    let when = |v: V| {
        let (b, k) = ways.spot(v);
        (seen.graph.number[b as usize], k)
    };
    let zero = |v: V| f.is(bare(f.args(v)[1]), 0) && f.insts[v.0 as usize].guard.is_none() && ways.follows(0, ways.spot(v).0);
    for k in 0..bases.len() {
        let own = || stores.iter().filter(|store| store.0 == k).map(|store| store.1);
        let first = own().next()?;
        if !zero(first) || !own().all(|v| when(first) <= when(v)) {
            return None;
        }
    }
    let waited = |w: &V| ways.follows(0, ways.spot(*w).0) && stores.iter().all(|&(_, v)| ways.waited(&[*w], v, loads[0]));
    let wait = stops(seen).into_iter().rev().find(waited)?;
    let touched = stores.iter().filter(|store| !zero(store.1)).map(|store| ways.spot(store.1).0).collect();
    let (room, warps) = (held(seen), n / WARP);
    let fits = 4 * (room + warps) <= seen.opts.target.lds_limits.compute;
    fits.then_some(Sheet { walk, bases, nexts, touched, wait, room, warps })
}

impl Idiom for Columns {
    fn name(&self) -> &'static str {
        "columns of a group summed by a lane each"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        if seen.opts.stage != ShaderStage::Compute || seen.f.paired || seen.loops().is_empty() {
            return Vec::new();
        }
        let ways = Ways::of(seen);
        let l = seen.loops().iter().find(|l| sheet(seen, &ways, l).is_some());
        l.map(|l| Site { entry: l.header, ..Site::default() }).into_iter().collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, opts: &ShaderOptions) -> Result<(), Refused> {
        let plan = {
            let seen = Seen::of(f, opts);
            let ways = Ways::of(&seen);
            seen.loops().iter().find(|l| l.header == site.entry).and_then(|l| sheet(&seen, &ways, l))
        };
        let Some(plan) = plan else { return refuse("columns no longer summed in turns") };
        let home = f.insts[plan.wait.0 as usize].home;
        let (yes, no) = (f.yes(true), f.yes(false));
        let set: HashMap<At, V> = plan.touched.iter().map(|&b| (b, yes)).collect();
        let some = if plan.touched.contains(&home) { yes } else { threaded(f, &set, no, home)? };
        let (lane, warp) = seats(f);
        let words = [0, 1, 5, 31, plan.room, plan.warps, WARP, plan.bases.len() as u32, plan.bases.len() as u32 - 1].map(|k| f.word(k));
        let [zero, one, five, _, room, warps, wide, count, last] = words;
        let none = f.float(0.0);
        let lead = f.b(Op::UCmp(Cmp::Eq), &[lane, zero]);
        let put = f.u(Op::IAdd, &[warp, room]);
        let mut strip = Strip::before(f, plan.wait)?;
        let mask = strip.put(Op::MaskWord(0), Ty::U32, &[some], None);
        strip.put(Op::StoreShared, Ty::None, &[put, mask], Some(lead));

        let top = plan.walk.top;
        let len = f.blocks[top as usize].body.len();
        let rest = split(f, top, len);
        f.blocks[rest as usize].apart = f.blocks[top as usize].apart;
        let [pick, enter, outer, inner, add, next, join] = [0; 7].map(|_: u32| f.block());
        let index = f.u(Op::Input(Input::Index), &[]);
        let first = f.b(Op::UCmp(Cmp::Lt), &[index, wide]);
        f.end(top, End::If(first, pick, rest));
        let mut list = Args::from_slice(&[f.u(Op::UMin, &[lane, last])]);
        list.extend(plan.bases.iter().map(|&base| f.word(base)));
        let base = f.u(Op::OneOf, &list);
        let busy = f.b(Op::UCmp(Cmp::Lt), &[lane, count]);
        f.end(pick, End::If(busy, enter, join));
        f.end(enter, End::Jump(outer));

        let (row, total) = (f.phi(outer, Ty::U32), f.phi(outer, Ty::F32));
        let at = f.u(Op::IAdd, &[row, room]);
        let marks = f.anchor(outer, Op::LoadShared, Ty::U32, &[at]);
        f.end(outer, End::Jump(inner));
        let (left, sum) = (f.phi(inner, Ty::U32), f.phi(inner, Ty::F32));
        let more = f.b(Op::UCmp(Cmp::Ne), &[left, zero]);
        f.end(inner, End::If(more, add, next));
        let bit = f.u(Op::LowBit, &[left]);
        let from = f.u(Op::Shl, &[row, five]);
        let from = f.u(Op::IAdd, &[base, from]);
        let at = f.u(Op::IAdd, &[from, bit]);
        let word = f.anchor(add, Op::LoadShared, Ty::U32, &[at]);
        let word = f.cast(word, Ty::F32);
        let was = std::mem::replace(&mut f.exact, f.insts[plan.nexts[0].0 as usize].exact);
        let held = f.f(Op::FAdd, &[sum, word]);
        f.exact = was;
        let less = f.u(Op::ISub, &[left, one]);
        let cleared = f.u(Op::And, &[left, less]);
        f.end(add, End::Jump(inner));
        let further = f.u(Op::IAdd, &[row, one]);
        let again = f.b(Op::UCmp(Cmp::Lt), &[further, warps]);
        f.end(next, End::If(again, outer, join));
        for (phi, args) in [(row, [zero, further]), (total, [none, sum]), (left, [marks, cleared]), (sum, [total, held])] {
            f.insts[phi.0 as usize].args = Args::from_slice(&args);
        }
        let all = f.phi(join, Ty::F32);
        f.insts[all.0 as usize].args = Args::from_slice(&[none, sum]);
        let mut swaps = HashMap::default();
        let hole = f.undef(Ty::F32);
        for (k, &old) in plan.nexts.iter().enumerate() {
            let from = f.word(k as u32);
            let own = f.anchor(join, Op::ReadLane, Ty::F32, &[all, from]);
            let phi = f.phi(rest, Ty::F32);
            f.insts[phi.0 as usize].args = Args::from_slice(&[hole, own]);
            swaps.insert(old, phi);
        }
        f.end(join, End::Jump(rest));
        let walk = &plan.walk;
        let before = if walk.before == top { rest } else { walk.before };
        bypass(f, before, walk.header, walk.test, walk.out)?;
        f.shared = Some(plan.room + plan.warps);
        swap_values(f, &swaps);
        Ok(())
    }
}

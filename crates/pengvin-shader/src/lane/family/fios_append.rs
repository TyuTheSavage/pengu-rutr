use crate::lane::maps::{HashMap, HashSet};
use std::rc::Rc;

use super::super::flow::swap_values;
use super::super::ir::*;
use super::super::pass::{Among, Facts, learn};
use super::super::{Refused, refuse};
use super::corpo_ways::{Ways, fails, holds};
use super::halves::{Ask, Keep, Proof};
use super::luz_tables::whole;
use super::{Does, Idiom, Seen, Site, Sum, Touch};
use crate::spirv::{ShaderOptions, ShaderStage};

const WAVE: usize = 64;
const DEEP: u32 = 64;

pub(super) struct Append;

type Lanes = Option<Rc<[u32; WAVE]>>;
type Shares = Option<Rc<[u64; WAVE]>>;

struct Scan<'s, 'a> {
    seen: &'s Seen<'a>,
    lanes: HashMap<V, Lanes>,
    shares: HashMap<V, Shares>,
}

impl Scan<'_, '_> {
    fn per_lane(&mut self, v: V, depth: u32) -> Lanes {
        if let Some(known) = self.lanes.get(&v) {
            return known.clone();
        }
        let made = if depth == 0 { None } else { self.placed(v, depth - 1) };
        self.lanes.insert(v, made.clone());
        made
    }

    fn placed(&mut self, v: V, depth: u32) -> Lanes {
        let f = self.seen.f;
        let all = |of: &dyn Fn(u32) -> u32| Some(Rc::new(std::array::from_fn(|lane| of(lane as u32))));
        let of = Args::from_slice(f.args(v));
        match f.op(v) {
            Op::Const(bits) => return all(&|_| bits),
            Op::Input(Input::LaneInWave) => return all(&|lane| lane),
            Op::Input(Input::Thread) => return all(&|lane| lane & 31),
            Op::Input(Input::Upper) => return all(&|lane| lane >> 5),
            Op::Input(Input::Index) if self.seen.threads() == WAVE as u32 => return all(&|lane| lane),
            Op::LaneBit => {
                let low = f.constant(of[0])?;
                let high = if of.len() == 2 { f.constant(of[1])? } else { low };
                return all(&|lane| if lane < 32 { low >> lane & 1 } else { high >> (lane & 31) & 1 });
            }
            _ => {}
        }
        if f.insts[v.0 as usize].home != NOWHERE || of.is_empty() {
            return None;
        }
        let args = of.iter().map(|&a| self.per_lane(a, depth)).collect::<Option<Vec<_>>>()?;
        let mut out = [0; WAVE];
        for (lane, slot) in out.iter_mut().enumerate() {
            let own: Vec<u32> = args.iter().map(|row| row[lane]).collect();
            *slot = whole(f.op(v), &own)?;
        }
        Some(Rc::new(out))
    }

    fn summed(&mut self, v: V, of: V, depth: u32) -> Shares {
        if v == of {
            return Some(Rc::new(std::array::from_fn(|lane| 1 << lane)));
        }
        if let Some(known) = self.shares.get(&v) {
            return known.clone();
        }
        let made = if depth == 0 { None } else { self.gathered(v, of, depth - 1) };
        self.shares.insert(v, made.clone());
        made
    }

    fn gathered(&mut self, v: V, of: V, depth: u32) -> Shares {
        let f = self.seen.f;
        let args = Args::from_slice(f.args(v));
        if f.insts[v.0 as usize].guard.is_some() {
            return None;
        }
        let moved = |row: &[u64; WAVE], from: &dyn Fn(usize) -> usize| Some(Rc::new(std::array::from_fn(|lane| row[from(lane)])));
        match f.op(v) {
            Op::Const(0) => Some(Rc::new([0; WAVE])),
            Op::IAdd => {
                let (a, b) = (self.summed(args[0], of, depth)?, self.summed(args[1], of, depth)?);
                let apart = a.iter().zip(b.iter()).all(|(x, y)| x & y == 0);
                apart.then(|| Rc::new(std::array::from_fn(|lane| a[lane] | b[lane])))
            }
            Op::Select => {
                let on = self.per_lane(args[0], depth)?;
                let (a, b) = (self.summed(args[1], of, depth)?, self.summed(args[2], of, depth)?);
                Some(Rc::new(std::array::from_fn(|lane| if on[lane] != 0 { a[lane] } else { b[lane] })))
            }
            Op::Shuffle => {
                let (row, from) = (self.summed(args[0], of, depth)?, self.per_lane(args[1], depth)?);
                moved(&row, &|lane| lane & 32 | from[lane] as usize & 31)
            }
            Op::LaneXor(by) => {
                let row = self.summed(args[0], of, depth)?;
                moved(&row, &|lane| (lane ^ usize::from(by)) & 63)
            }
            Op::ReadLane => {
                let (row, from) = (self.summed(args[0], of, depth)?, f.constant(args[1])?);
                moved(&row, &|_| from as usize & 63)
            }
            _ => None,
        }
    }

    fn source(&mut self, v: V) -> Option<V> {
        let f = self.seen.f;
        let mut stack = vec![v];
        let mut known = HashSet::default();
        let mut found = None;
        while let Some(v) = stack.pop() {
            if !known.insert(v) || f.constant(v).is_some() {
                continue;
            }
            let of = Args::from_slice(f.args(v));
            match f.op(v) {
                Op::IAdd => stack.extend(of),
                Op::Select if self.per_lane(of[0], DEEP).is_some() => stack.extend([of[1], of[2]]),
                Op::Shuffle | Op::LaneXor(_) | Op::ReadLane => stack.push(of[0]),
                _ => {
                    if found.replace(v).is_some_and(|held| held != v) {
                        return None;
                    }
                }
            }
        }
        found
    }

    fn runs(&mut self, v: V) -> Option<V> {
        let of = self.source(v)?;
        self.shares.clear();
        let shares = self.summed(v, of, DEEP)?;
        (0..WAVE).all(|lane| shares[lane] == u64::MAX >> (63 - lane)).then_some(of)
    }
}

fn told(f: &Func, v: V, words: [V; 2], given: [u32; 2], depth: u32) -> Option<u32> {
    if let Some(k) = words.iter().position(|&word| word == v) {
        return Some(given[k]);
    }
    if let Some(bits) = f.constant(v) {
        return Some(bits);
    }
    if depth == 0 || f.insts[v.0 as usize].home != NOWHERE {
        return None;
    }
    let of = f.args(v);
    let asks = of.iter().any(|a| words.contains(a));
    let plain = matches!(f.op(v), Op::HighBit) || matches!(f.op(v), Op::UCmp(Cmp::Eq | Cmp::Ne)) && f.is(of[1], 0);
    if asks && !plain {
        return None;
    }
    let args = of.iter().map(|&a| told(f, a, words, given, depth - 1)).collect::<Option<Vec<u32>>>()?;
    match f.op(v) {
        Op::HighBit => Some(if args[0] == 0 { u32::MAX } else { 31 - args[0].leading_zeros() }),
        op => whole(op, &args),
    }
}

fn last_on(f: &Func, lane: V) -> Option<V> {
    let mut stack = vec![lane];
    let mut words = [None; 2];
    let mut known = HashSet::default();
    while let Some(v) = stack.pop() {
        if let Op::MaskWord(k) = f.op(v) {
            words[usize::from(k)] = Some(v);
        } else if known.insert(v) && f.insts[v.0 as usize].home == NOWHERE {
            stack.extend(f.args(v).iter().copied());
        }
    }
    let [Some(low), Some(high)] = words else { return None };
    let on = f.args(low)[0];
    if f.args(low) != f.args(high) || f.args(low).len() != 1 || f.insts[low.0 as usize].guard.is_some() || f.insts[high.0 as usize].guard.is_some() {
        return None;
    }
    let tops = || std::iter::once(None).chain((0..32u32).map(Some));
    let sure = tops().all(|low_top| {
        tops().all(|high_top| {
            let top = match (low_top, high_top) {
                (_, Some(k)) => k + 32,
                (Some(k), None) => k,
                (None, None) => return true,
            };
            let given = [low_top, high_top].map(|k| k.map_or(0, |k| 1 << k));
            told(f, lane, [low, high], given, DEEP).is_some_and(|lane| lane & 63 == top)
        })
    });
    sure.then_some(on)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pair {
    Free,
    Is(u32, u32),
    Lost,
}

impl Pair {
    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Self::Free, x) | (x, Self::Free) => x,
            (a, b) if a == b => a,
            _ => Self::Lost,
        }
    }

    fn with(self, other: Self, how: impl Fn(u32, u32) -> u32) -> Self {
        match (self, other) {
            (Self::Lost, _) | (_, Self::Lost) => Self::Lost,
            (Self::Free, _) | (_, Self::Free) => Self::Free,
            (Self::Is(a, b), Self::Is(c, d)) => Self::Is(how(a, c), how(b, d)),
        }
    }
}

struct List {
    each: V,
    on: V,
    run: V,
    total: V,
    lead: V,
    first: V,
    atomic: V,
}

struct Judge<'s, 'a> {
    seen: &'s Seen<'a>,
    ways: &'s Ways<'s>,
    list: &'s List,
    keep: Keep,
    proof: &'s Proof<'s, 'a>,
    tainted: HashSet<V>,
}

impl Judge<'_, '_> {
    fn taint(seen: &Seen, list: &List) -> HashSet<V> {
        let mut out: HashSet<V> = [list.run, list.total, list.lead, list.first, list.atomic].into_iter().collect();
        let mut stack: Vec<V> = out.iter().copied().collect();
        while let Some(v) = stack.pop() {
            for &u in &seen.uses(v).values {
                let inst = &seen.f.insts[u.0 as usize];
                if (inst.home == NOWHERE || inst.op == Op::Phi) && out.insert(u) {
                    stack.push(u);
                }
            }
        }
        out
    }

    fn sure(&self, v: V, open: &mut HashSet<V>) -> Option<HashSet<V>> {
        let f = self.seen.f;
        if let Some(bits) = f.constant(v) {
            return (bits != 0).then(HashSet::default);
        }
        let of = f.args(v);
        match f.op(v) {
            Op::BAnd => {
                let mut all = self.sure(of[0], open)?;
                all.extend(self.sure(of[1], open)?);
                all.insert(v);
                Some(all)
            }
            Op::Phi => {
                if !open.insert(v) {
                    return None;
                }
                let home = f.insts[v.0 as usize].home;
                let mut held: Option<HashSet<V>> = None;
                for &a in of {
                    let Some(own) = self.sure(a, open) else { continue };
                    held = Some(match held {
                        None => own,
                        Some(held) => held.intersection(&own).copied().collect(),
                    });
                }
                open.remove(&v);
                let mut held = held?;
                for l in self.seen.loops().iter().filter(|l| l.header == home) {
                    held.retain(|&c| !l.has(self.seen.early(c)));
                }
                held.insert(v);
                Some(held)
            }
            _ => Some(HashSet::from_iter([v])),
        }
    }

    fn richer(&self, mut facts: Facts) -> Facts {
        let f = self.seen.f;
        let turns: Vec<V> = facts.iter().filter(|&(&v, &on)| on && f.op(v) == Op::Phi).map(|(&v, _)| v).collect();
        for v in turns {
            for more in self.sure(v, &mut HashSet::default()).unwrap_or_default() {
                learn(f, &mut facts, more, true);
            }
        }
        facts
    }

    fn stale(&self, home: At) -> bool {
        let f = self.seen.f;
        let own = [self.list.first, self.list.total].map(|v| f.insts[v.0 as usize].home);
        self.seen.loops().iter().any(|l| l.header == home && own.iter().any(|&b| l.has(b)))
    }

    fn pair(&self, v: V, facts: &Facts, open: &mut HashSet<V>, depth: u32) -> Pair {
        let f = self.seen.f;
        if f.undefined(v) {
            return Pair::Free;
        }
        if !self.tainted.contains(&v) {
            return Pair::Is(0, 0);
        }
        if v == self.list.first {
            return Pair::Is(1, 0);
        }
        if v == self.list.run {
            return Pair::Is(0, 1);
        }
        if depth == 0 || [self.list.total, self.list.lead, self.list.atomic].contains(&v) {
            return Pair::Lost;
        }
        let of = Args::from_slice(f.args(v));
        match f.op(v) {
            Op::Bits => self.pair(of[0], facts, open, depth - 1),
            Op::IAdd => self.pair(of[0], facts, open, depth - 1).with(self.pair(of[1], facts, open, depth - 1), u32::wrapping_add),
            Op::ISub => self.pair(of[0], facts, open, depth - 1).with(self.pair(of[1], facts, open, depth - 1), u32::wrapping_sub),
            Op::Shl => match f.constant(of[1]).filter(|&n| n < 32) {
                Some(n) => self.pair(of[0], facts, open, depth - 1).with(Pair::Is(0, 0), |a, _| a << n),
                None => Pair::Lost,
            },
            Op::IMul => {
                let scaled = [(of[0], of[1]), (of[1], of[0])].into_iter().find_map(|(x, k)| f.constant(k).map(|k| (x, k)));
                match scaled {
                    Some((x, k)) => self.pair(x, facts, open, depth - 1).with(Pair::Is(0, 0), |a, _| a.wrapping_mul(k)),
                    None => Pair::Lost,
                }
            }
            Op::Select if holds(f, facts, of[0]) => self.pair(of[1], facts, open, depth - 1),
            Op::Select if fails(f, facts, of[0]) => self.pair(of[2], facts, open, depth - 1),
            Op::Select if !self.tainted.contains(&of[0]) => {
                self.pair(of[1], facts, open, depth - 1).meet(self.pair(of[2], facts, open, depth - 1))
            }
            Op::Phi => {
                let home = f.insts[v.0 as usize].home;
                if self.stale(home) {
                    return Pair::Lost;
                }
                if !open.insert(v) {
                    return Pair::Free;
                }
                let mut all = Pair::Free;
                for (&p, &a) in f.blocks[home as usize].preds.iter().zip(&of) {
                    if self.seen.graph.reached(p) {
                        let known = self.richer(self.ways.known(p).clone());
                        all = all.meet(self.pair(a, &known, open, depth - 1));
                    }
                }
                open.remove(&v);
                all
            }
            _ => Pair::Lost,
        }
    }

    fn fair(&self, v: V, facts: &Facts, depth: u32) -> bool {
        let f = self.seen.f;
        if !self.tainted.contains(&v) {
            return true;
        }
        match self.pair(v, facts, &mut HashSet::default(), DEEP) {
            Pair::Free => return true,
            Pair::Is(first, run) => return first == run,
            Pair::Lost => {}
        }
        let inst = &f.insts[v.0 as usize];
        if depth == 0 || inst.home != NOWHERE || matches!(inst.op, Op::Bits | Op::IAdd | Op::ISub | Op::Shl | Op::IMul) {
            return false;
        }
        if inst.op == Op::Select {
            if holds(f, facts, inst.args[0]) {
                return self.fair(inst.args[1], facts, depth - 1);
            }
            if fails(f, facts, inst.args[0]) {
                return self.fair(inst.args[2], facts, depth - 1);
            }
        }
        inst.args.iter().all(|&a| self.fair(a, facts, depth - 1))
    }

    fn settled(&self, v: V, facts: &Facts) -> bool {
        if holds(self.seen.f, facts, self.list.on) {
            return self.fair(v, facts, DEEP);
        }
        matches!(self.pair(v, facts, &mut HashSet::default(), DEEP), Pair::Free | Pair::Is(0, 0))
    }

    fn whole(&self) -> bool {
        let (seen, f) = (self.seen, self.seen.f);
        let own = [self.list.total, self.list.lead, self.list.first, self.list.atomic];
        for (_, v) in seen.body() {
            let inst = &f.insts[v.0 as usize];
            let asks: Vec<V> = inst.args.iter().chain(&inst.guard).copied().filter(|a| self.tainted.contains(a)).collect();
            let votes = inst.op == Op::AnyLane && inst.guard.is_none() && self.proof.sole(inst.args[0]) == Some(self.keep);
            if asks.is_empty() || own.contains(&v) || votes {
                continue;
            }
            let facts = self.richer(self.ways.at(v));
            if !asks.iter().all(|&a| self.settled(a, &facts)) {
                return false;
            }
        }
        let top = seen.graph.idom[f.insts[self.list.atomic.0 as usize].home as usize];
        seen.graph.order.iter().all(|&b| match f.blocks[b as usize].end {
            End::If(c, ..) if b != top && self.tainted.contains(&c) => self.settled(c, &self.richer(self.ways.known(b).clone())),
            _ => true,
        })
    }
}

fn listed(seen: &Seen, scan: &mut Scan, touch: &Touch) -> Option<List> {
    let f = seen.f;
    let atomic = touch.by;
    let total = touch.values[0];
    if f.op(total) != Op::ReadLane || f.insts[total.0 as usize].guard.is_some() {
        return None;
    }
    let &[from, lane] = f.args(total) else { return None };
    let on = last_on(f, lane)?;
    let from = if f.op(from) == Op::Select && f.args(from)[0] == on { f.args(from)[1] } else { from };
    let sum = Sum::of(f, from);
    let (run, 1) = sum.only().filter(|_| sum.fixed == 0)? else { return None };
    let each = scan.runs(run)?;
    let counts = f.op(each) == Op::Select && f.args(each)[0] == on && f.is(f.args(each)[2], 0);
    if !counts {
        return None;
    }
    let leads = |v: V| {
        let of = f.args(v);
        f.op(v) == Op::Reduce(Reduce::UMin)
            && f.insts[v.0 as usize].guard.is_none()
            && f.op(of[0]) == Op::Select
            && f.args(of[0])[0] == on
            && f.op(f.args(of[0])[1]) == Op::Input(Input::LaneInWave)
            && f.is(f.args(of[0])[2], u32::MAX)
    };
    let mut lead = seen.body().map(|(_, v)| v).filter(|&v| leads(v));
    let lead = lead.next().filter(|_| lead.next().is_none())?;
    let mut firsts = seen.body().map(|(_, v)| v).filter(|&v| f.op(v) == Op::First && f.insts[v.0 as usize].guard == Some(on));
    let first = firsts.next().filter(|_| firsts.next().is_none())?;
    Some(List { each, on, run, total, lead, first, atomic })
}

fn last_step(seen: &Seen, list: &List) -> Option<V> {
    let f = seen.f;
    let mut stack = vec![list.run];
    let mut known = HashSet::default();
    let mut steps = Vec::new();
    while let Some(v) = stack.pop() {
        if v == list.each || !known.insert(v) {
            continue;
        }
        if f.insts[v.0 as usize].home != NOWHERE {
            steps.push(v);
        }
        stack.extend(f.args(v).iter().copied());
    }
    let home = f.insts[steps.first()?.0 as usize].home;
    if steps.iter().any(|v| f.insts[v.0 as usize].home != home) {
        return None;
    }
    f.blocks[home as usize].body.iter().copied().rfind(|v| steps.contains(v))
}

fn half_run(f: &mut Func, b: At, spot: usize, each: V) -> V {
    let lane = f.u(Op::Input(Input::LaneInWave), &[]);
    let (low, zero) = (f.word(31), f.word(0));
    let lane = f.u(Op::And, &[lane, low]);
    let mut all = each;
    let mut at = spot;
    for step in [1, 2, 4, 8, 16] {
        let by = f.word(step);
        let from = f.u(Op::ISub, &[lane, by]);
        let from = f.u(Op::And, &[from, low]);
        let past = f.raw(Op::Shuffle, Ty::U32, Args::from_slice(&[all, from]), b);
        f.blocks[b as usize].body.insert(at, past);
        at += 1;
        let some = f.b(Op::UCmp(Cmp::Ge), &[lane, by]);
        let past = f.select(some, past, zero);
        all = f.u(Op::IAdd, &[all, past]);
    }
    all
}

fn place_before(f: &mut Func, v: V, op: Op, args: &[V]) -> Result<V, Refused> {
    let home = f.insts[v.0 as usize].home;
    let Some(spot) = f.blocks[home as usize].body.iter().position(|&held| held == v) else { return refuse("a list that lost a step") };
    let made = f.raw(op, Ty::U32, Args::from_slice(args), home);
    f.blocks[home as usize].body.insert(spot, made);
    Ok(made)
}

impl Idiom for Append {
    fn name(&self) -> &'static str {
        "a wave's list, reserved by each warp"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        if seen.opts.stage != ShaderStage::Compute || !seen.f.paired || !seen.threads().is_multiple_of(WAVE as u32) {
            return Vec::new();
        }
        let level = |v: V| !seen.partial(seen.f.insts[v.0 as usize].home);
        let grows = |touch: &&Touch| touch.does == Does::Atomic(Atomic::Add) && seen.used(touch.by) && sums_a_wave(seen, touch);
        let candidates: Vec<&Touch> = seen.touches().iter().filter(grows).collect();
        if candidates.is_empty() {
            return Vec::new();
        }
        let ways = Ways::of(seen);
        let mut scan = Scan { seen, lanes: HashMap::default(), shares: HashMap::default() };
        for touch in candidates {
            let Some(list) = listed(seen, &mut scan, touch) else { continue };
            let Some(step) = last_step(seen, &list) else { continue };
            if ![list.total, list.lead, list.first, step].into_iter().all(level) {
                continue;
            }
            let keep = Keep { on: Some(list.on), scene: 0 };
            let asked = HashMap::from_iter([(list.lead, Ask::Lead(keep)), (list.first, Ask::Taken(keep))]);
            let proof = Proof { seen, asked, whole: true };
            let home = seen.f.insts[list.atomic.0 as usize].home;
            let own = proof.origin(seen.f.args(list.first)[0], keep, 16) == Some(list.atomic);
            if !own || !proof.guarded(list.atomic, home, keep) || !proof.lands_evenly(&touch.place, touch.inside) {
                continue;
            }
            let judge = Judge { seen, ways: &ways, list: &list, keep, proof: &proof, tainted: Judge::taint(seen, &list) };
            if judge.whole() {
                let values = vec![list.each, list.on, list.run, list.total, list.lead, list.first, step];
                return vec![Site { values, ..Site::default() }];
            }
        }
        Vec::new()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let &[each, on, run, total, lead, first, step] = &site.values[..] else { return refuse("a list with nothing in it") };
        let home = f.insts[step.0 as usize].home;
        let Some(spot) = f.blocks[home as usize].body.iter().position(|&v| v == step) else { return refuse("a list that lost a step") };
        let own_run = half_run(f, home, spot + 1, each);
        let (last, zero, none, half) = (f.word(31), f.word(0), f.word(u32::MAX), f.word(32));
        let own_total = place_before(f, total, Op::Shuffle, &[own_run, last])?;
        let here = place_before(f, lead, Op::HalfMask, &[on])?;
        let lane = f.u(Op::Input(Input::LaneInWave), &[]);
        let upper = f.u(Op::And, &[lane, half]);
        let low = f.u(Op::LowBit, &[here]);
        let low = f.u(Op::Or, &[low, upper]);
        let some = f.b(Op::UCmp(Cmp::Ne), &[here, zero]);
        let own_lead = f.select(some, low, none);
        let there = place_before(f, first, Op::HalfMask, &[on])?;
        let from = f.u(Op::LowBit, &[there]);
        let from = f.u(Op::And, &[from, last]);
        let value = f.args(first)[0];
        let ty = f.ty(first);
        let value = f.cast(value, Ty::U32);
        let own_first = place_before(f, first, Op::Shuffle, &[value, from])?;
        let own_first = f.cast(own_first, ty);
        swap_values(f, &HashMap::from_iter([(run, own_run), (total, own_total), (lead, own_lead), (first, own_first)]));
        Ok(())
    }
}

fn sums_a_wave(seen: &Seen, touch: &Touch) -> bool {
    let f = seen.f;
    let value = touch.values[0];
    f.op(value) == Op::ReadLane && !seen.even(f.args(value)[0], Among::Wave)
}

use crate::lane::maps::{HashMap, HashSet};

use super::graph::{Graph, NONE, nesting};
use super::ir::*;
use super::meet::{after, torn};
use super::pass::{earliest, needed};
use super::{Refused, refuse};

const NOTHING: V = V(u32::MAX);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Merge {
    Selection(At),
    Loop(At, At),
}

pub(super) struct Shape {
    pub merges: Vec<Option<Merge>>,
    pub order: Vec<At>,
}

pub(super) fn drop_pred(f: &mut Func, to: At, from: At) -> Vec<(V, V)> {
    let k = f.blocks[to as usize].preds.iter().position(|&p| p == from).unwrap();
    f.blocks[to as usize].preds.remove(k);
    f.blocks[to as usize]
        .phis
        .clone()
        .into_iter()
        .map(|p| (p, f.insts[p.0 as usize].args.remove(k)))
        .collect()
}

fn add_pred(f: &mut Func, to: At, from: At, values: &[(V, V)]) {
    f.blocks[to as usize].preds.push(from);
    for &(phi, v) in values {
        f.insts[phi.0 as usize].args.push(v);
    }
}

pub(super) fn split(f: &mut Func, b: At, at: usize) -> At {
    let rest = f.block();
    let body = f.blocks[b as usize].body.split_off(at);
    for &v in &body {
        f.insts[v.0 as usize].home = rest;
    }
    let end = std::mem::replace(&mut f.blocks[b as usize].end, End::Open);
    f.blocks[rest as usize].body = body;
    f.blocks[rest as usize].end = end;
    for to in successors(end) {
        for p in &mut f.blocks[to as usize].preds {
            if *p == b {
                *p = rest;
            }
        }
    }
    rest
}

pub(super) struct Swap<'a> {
    from: &'a HashMap<V, V>,
    memo: Vec<V>,
}

impl<'a> Swap<'a> {
    pub fn new(from: &'a HashMap<V, V>) -> Self {
        Self::resumed(from, Vec::new())
    }

    pub fn resumed(from: &'a HashMap<V, V>, memo: Vec<V>) -> Self {
        Self { from, memo }
    }

    pub fn memo(self) -> Vec<V> {
        self.memo
    }

    fn known(&self, v: V) -> Option<V> {
        self.memo.get(v.0 as usize).copied().filter(|&to| to != NOTHING)
    }

    pub fn keep(&mut self, v: V, to: V) {
        let k = v.0 as usize;
        if k >= self.memo.len() {
            self.memo.resize(k + 1, NOTHING);
        }
        self.memo[k] = to;
    }

    pub fn map(&mut self, f: &mut Func, v: V) -> V {
        if let Some(to) = self.known(v) {
            return to;
        }
        if let Some(&to) = self.from.get(&v) {
            return to;
        }
        if f.insts[v.0 as usize].home != NOWHERE || f.args(v).is_empty() {
            return v;
        }
        self.memo.resize(f.insts.len(), NOTHING);
        let mut stack = vec![v];
        while let Some(&top) = stack.last() {
            if self.known(top).is_some() {
                stack.pop();
                continue;
            }
            if let Some(&to) = self.from.get(&top) {
                self.keep(top, to);
                stack.pop();
                continue;
            }
            if f.insts[top.0 as usize].home != NOWHERE || f.args(top).is_empty() {
                self.keep(top, top);
                stack.pop();
                continue;
            }
            let depth = stack.len();
            stack.extend(f.args(top).iter().copied().filter(|&a| self.known(a).is_none()));
            if stack.len() != depth {
                continue;
            }
            let old = Args::from_slice(f.args(top));
            let new: Args = old.iter().map(|a| self.memo[a.0 as usize]).collect();
            let made = if new == old {
                top
            } else {
                let (op, ty, exact) = (f.op(top), f.ty(top), f.insts[top.0 as usize].exact);
                let was = std::mem::replace(&mut f.exact, exact);
                let made = f.pure(op, ty, &new);
                f.exact = was;
                made
            };
            self.keep(top, made);
            stack.pop();
        }
        self.memo[v.0 as usize]
    }
}

pub(super) fn swap_uses(f: &mut Func, from: &HashMap<V, V>, within: impl Fn(At) -> bool, skip: &HashSet<V>) {
    if from.is_empty() {
        return;
    }
    let mut swap = Swap::new(from);
    for b in 0..f.blocks.len() as At {
        if within(b) {
            for v in f.blocks[b as usize].body.clone() {
                for k in 0..f.insts[v.0 as usize].args.len() {
                    let a = f.insts[v.0 as usize].args[k];
                    let to = swap.map(f, a);
                    f.insts[v.0 as usize].args[k] = to;
                }
                if let Some(guard) = f.insts[v.0 as usize].guard {
                    f.insts[v.0 as usize].guard = Some(swap.map(f, guard));
                }
            }
            if let End::If(c, yes, no) = f.blocks[b as usize].end {
                let c = swap.map(f, c);
                f.blocks[b as usize].end = End::If(c, yes, no);
            }
        }
        if f.blocks[b as usize].preds.is_empty() {
            continue;
        }
        for v in f.blocks[b as usize].phis.clone() {
            if skip.contains(&v) {
                continue;
            }
            for k in 0..f.insts[v.0 as usize].args.len() {
                let p = f.blocks[b as usize].preds[k];
                if within(p) {
                    let a = f.insts[v.0 as usize].args[k];
                    f.insts[v.0 as usize].args[k] = swap.map(f, a);
                }
            }
        }
    }
}

pub(super) fn swap_values(f: &mut Func, from: &HashMap<V, V>) {
    swap_uses(f, from, |_| true, &HashSet::default());
}

pub(super) fn guard_regions(f: &mut Func) -> usize {
    let g = Graph::of(f);
    let live = needed(f, &g.order);
    let mut made = 0;
    let mut owned: HashMap<V, V> = HashMap::default();
    let mut inner: HashMap<At, Vec<V>> = HashMap::default();
    let mut fresh = HashSet::default();
    let mut work: Vec<At> = g.order.clone();
    work.reverse();
    while let Some(b) = work.pop() {
        f.blocks[b as usize].body.retain(|v| live.get(v.0 as usize).copied().unwrap_or(true));
        let body = f.blocks[b as usize].body.clone();
        let Some(from) = body.iter().position(|v| f.insts[v.0 as usize].guard.is_some()) else { continue };
        let guard = f.insts[body[from].0 as usize].guard;
        let count = body[from..].iter().take_while(|v| f.insts[v.0 as usize].guard == guard).count();
        let then = split(f, b, from);
        let join = split(f, then, count);
        let guard = guard.unwrap();
        f.blocks[then as usize].end = End::Jump(join);
        f.blocks[then as usize].preds = vec![b];
        f.blocks[b as usize].end = End::If(guard, then, join);
        f.blocks[join as usize].preds = vec![b, then];
        for v in f.blocks[then as usize].body.clone() {
            f.insts[v.0 as usize].guard = None;
            let ty = f.ty(v);
            if ty == Ty::None {
                continue;
            }
            let phi = f.phi(join, ty);
            let hole = f.undef(ty);
            f.insts[phi.0 as usize].args = Args::from_slice(&[hole, v]);
            owned.insert(v, phi);
            inner.entry(then).or_default().push(v);
            fresh.insert(phi);
        }
        made += 1;
        work.push(join);
    }
    if made == 0 {
        return 0;
    }
    let thens: HashSet<At> = inner.keys().copied().collect();
    swap_uses(f, &owned, |b| !thens.contains(&b), &fresh);
    for (then, own) in inner {
        let mut others = owned.clone();
        for v in own {
            others.remove(&v);
        }
        swap_uses(f, &others, |b| b == then, &fresh);
    }
    made
}

pub(super) fn latest(f: &Func, g: &Graph, live: &[bool]) -> Vec<At> {
    let mut late = vec![NONE; f.insts.len()];
    let mut work: Vec<(V, At)> = Vec::new();
    for &b in &g.order {
        let block = &f.blocks[b as usize];
        for &v in &block.body {
            let inst = &f.insts[v.0 as usize];
            if live[v.0 as usize] {
                work.extend(inst.args.iter().chain(&inst.guard).map(|&a| (a, b)));
            }
        }
        if let End::If(c, ..) = block.end {
            work.push((c, b));
        }
        for &p in &block.phis {
            if live[p.0 as usize] {
                for (k, &a) in f.args(p).iter().enumerate() {
                    if g.reached(block.preds[k]) {
                        work.push((a, block.preds[k]));
                    }
                }
            }
        }
    }
    while let Some((v, at)) = work.pop() {
        let k = v.0 as usize;
        let next = if late[k] == NONE { at } else { g.common(late[k], at) };
        if next == late[k] {
            continue;
        }
        late[k] = next;
        if f.insts[k].home == NOWHERE {
            work.extend(f.insts[k].args.iter().map(|&a| (a, next)));
        }
    }
    late
}

const MOST_COPIED: usize = 3;

type Truth = Vec<(V, bool)>;

fn truth(f: &Func, c: V) -> (Truth, bool) {
    if f.op(c) == Op::BNot {
        let (of, turned) = truth(f, f.args(c)[0]);
        return (of, !turned);
    }
    let whole = f.op(c);
    if !matches!(whole, Op::BOr | Op::BAnd) {
        return (vec![(c, true)], false);
    }
    let every = whole == Op::BAnd;
    let mut of = Truth::new();
    let mut stack = f.args(c).to_vec();
    while let Some(part) = stack.pop() {
        if f.op(part) == whole {
            stack.extend(f.args(part).iter().copied());
        } else if f.op(part) == Op::BNot {
            of.push((f.args(part)[0], every));
        } else {
            of.push((part, !every));
        }
    }
    of.sort_unstable();
    of.dedup();
    (of, every)
}

struct Meeting {
    join: At,
    sides: Vec<bool>,
    plain: bool,
}

fn meeting(f: &Func, g: &Graph, top: At, yes: At, no: At, join: At) -> Option<Meeting> {
    let arm = |side: At, p: At| side != join && f.blocks[side as usize].preds.len() == 1 && g.dominates(side, p);
    let mut sides = Vec::new();
    for &p in &f.blocks[join as usize].preds {
        sides.push(if p == top {
            yes == join
        } else if arm(yes, p) {
            true
        } else if arm(no, p) {
            false
        } else {
            return None;
        });
    }
    let plain = no == join && f.blocks[yes as usize].end == End::Jump(join) && sides.len() == 2;
    (yes != no && sides.contains(&true) && sides.contains(&false)).then_some(Meeting { join, sides, plain })
}

fn at_hand(f: &Func, g: &Graph, early: &[At], v: V, at: At) -> bool {
    let mut stack = vec![v];
    let mut seen = HashSet::default();
    while let Some(v) = stack.pop() {
        if !seen.insert(v) {
            continue;
        }
        let home = f.insts[v.0 as usize].home;
        if home != NOWHERE {
            if !g.dominates(home, at) {
                return false;
            }
        } else if (v.0 as usize) < early.len() {
            if !g.dominates(early[v.0 as usize], at) {
                return false;
            }
        } else {
            stack.extend(f.args(v).iter().copied());
        }
    }
    true
}

pub(super) fn sink_choices(f: &mut Func) -> usize {
    let g = Graph::of(f);
    let live = needed(f, &g.order);
    let early = earliest(f, &g);
    let late = latest(f, &g, &live);
    let mut regions: HashMap<Truth, Vec<Meeting>> = HashMap::default();
    for &join in &g.order {
        let top = g.idom[join as usize];
        if f.blocks[join as usize].preds.len() < 2 {
            continue;
        }
        let End::If(c, yes, no) = f.blocks[top as usize].end else { continue };
        let (c, turned) = truth(f, c);
        let (yes, no) = if turned { (no, yes) } else { (yes, no) };
        if let Some(found) = meeting(f, &g, top, yes, no, join) {
            regions.entry(c).or_default().push(found);
        }
    }
    let mut swaps: HashMap<V, V> = HashMap::default();
    let mut fresh = HashSet::default();
    for k in 0..live.len() {
        let v = V(k as u32);
        if !live[k] || f.op(v) != Op::Select || late[k] == NONE {
            continue;
        }
        let [c, a, b] = [f.args(v)[0], f.args(v)[1], f.args(v)[2]];
        let (c, over) = truth(f, c);
        let (a, b) = if over { (b, a) } else { (a, b) };
        let Some(list) = regions.get(&c) else { continue };
        for Meeting { join, sides, plain } in list {
            let join = *join;
            if !g.dominates(join, late[k]) {
                continue;
            }
            if !plain && f.ty(v) == Ty::Bool {
                continue;
            }
            let mut turned = false;
            let mut args = Args::new();
            let before = f.insts.len();
            for (at, &side) in sides.iter().enumerate() {
                let phis = f.blocks[join as usize].phis.iter();
                let held: HashMap<V, V> = phis.map(|&p| (p, f.args(p)[at])).collect();
                let kept = if side { a } else { b };
                let value = Swap::new(&held).map(f, kept);
                turned |= value != kept;
                args.push(value);
            }
            let preds = f.blocks[join as usize].preds.clone();
            let ready = args.iter().zip(&preds).all(|(&value, &p)| at_hand(f, &g, &early, value, p));
            if !ready || !plain && (!turned || f.insts.len() - before > MOST_COPIED) {
                continue;
            }
            let phi = f.phi(join, f.ty(v));
            f.insts[phi.0 as usize].args = args;
            fresh.insert(phi);
            swaps.insert(v, phi);
            break;
        }
    }
    let n = swaps.len();
    swap_uses(f, &swaps, |_| true, &fresh);
    n
}

struct Fork {
    pick: V,
    links: Vec<At>,
    ways: Vec<At>,
}

impl Fork {
    fn loose(&self, edges: &[(At, At)]) -> &[At] {
        let last = self.links.len() - 1;
        let leaves = |k: usize| edges.contains(&(self.links[k.min(last)], self.ways[k]));
        let from = (0..self.ways.len()).rev().take_while(|&k| leaves(k)).last().unwrap_or(last);
        &self.links[from.min(last)..]
    }

    fn holds(&self, top: At, inside: &HashSet<At>) -> bool {
        self.links.contains(&top) && inside.iter().all(|b| self.links.contains(b))
    }
}

fn dispatch(f: &mut Func, g: &Graph, forks: &mut Vec<Fork>, edges: &[(At, At)]) -> At {
    let mut targets: Vec<At> = edges.iter().map(|e| e.1).collect();
    targets.sort_by_key(|&t| g.number.get(t as usize).copied().unwrap_or(NONE));
    targets.dedup();
    let mut froms: Vec<At> = edges.iter().map(|e| e.0).collect();
    froms.sort_unstable();
    froms.dedup();
    let two = targets.len() == 2;
    let door = f.block();
    let mut picks = Args::new();
    let mut carried: HashMap<(At, At), Vec<(V, V)>> = HashMap::default();
    let value = |f: &mut Func, to: At| if two { f.yes(to == targets[0]) } else { f.word(to) };
    let mut passed: HashMap<At, V> = HashMap::default();
    forks.retain(|fork| {
        let [head, rest @ ..] = fork.loose(edges) else { return true };
        let Some(&last) = rest.last() else { return true };
        let ways = &fork.ways[fork.links.len() - rest.len() - 1..];
        for (&link, &to) in [*head].iter().chain(rest).chain([&last]).zip(ways) {
            let values = drop_pred(f, to, link);
            carried.insert((*head, to), values);
        }
        for &link in rest {
            f.blocks[link as usize].end = End::Open;
            f.blocks[link as usize].preds.clear();
        }
        froms.retain(|b| !rest.contains(b));
        passed.insert(*head, fork.pick);
        false
    });
    for &from in &froms {
        if let Some(&pick) = passed.get(&from) {
            f.blocks[from as usize].end = End::Jump(door);
            f.blocks[door as usize].preds.push(from);
            picks.push(pick);
            continue;
        }
        let mine: Vec<At> = edges.iter().filter(|e| e.0 == from).map(|e| e.1).collect();
        for &to in &mine {
            let values = drop_pred(f, to, from);
            carried.insert((from, to), values);
        }
        let (end, pick) = match f.blocks[from as usize].end {
            End::Jump(to) => (End::Jump(door), value(f, to)),
            End::If(c, yes, no) => {
                let (out_yes, out_no) = (mine.contains(&yes), mine.contains(&no));
                if out_yes && out_no {
                    let (a, b) = (value(f, yes), value(f, no));
                    let pick = f.select(c, a, b);
                    (End::Jump(door), pick)
                } else if out_yes {
                    (End::If(c, door, no), value(f, yes))
                } else {
                    (End::If(c, yes, door), value(f, no))
                }
            }
            end => unreachable!("{end:?} leaves nowhere"),
        };
        f.blocks[from as usize].end = end;
        f.blocks[door as usize].preds.push(from);
        picks.push(pick);
    }
    let mut chain = vec![door];
    for _ in 2..targets.len() {
        chain.push(f.block());
    }
    let sel = if targets.len() > 1 {
        let phi = f.phi(door, if two { Ty::Bool } else { Ty::U32 });
        f.insts[phi.0 as usize].args = picks;
        Some(phi)
    } else {
        None
    };
    for (k, &to) in targets.iter().enumerate() {
        let last = chain[k.min(chain.len() - 1)];
        let mut through = Vec::new();
        for phi in f.blocks[to as usize].phis.clone() {
            let ty = f.ty(phi);
            let args: Vec<V> = froms
                .iter()
                .map(|&from| carried.get(&(from, to)).and_then(|vs| vs.iter().find(|x| x.0 == phi)).map(|x| x.1).unwrap_or(NOTHING))
                .collect();
            let all = args.iter().copied().filter(|&a| a != NOTHING).collect::<HashSet<_>>();
            let v = if let [only] = all.iter().copied().collect::<Vec<_>>()[..]
                && (f.constant(only).is_some() || args.iter().all(|&a| a != NOTHING))
                && f.constant(only).is_some()
            {
                only
            } else {
                let mid = f.phi(door, ty);
                let hole = f.undef(ty);
                f.insts[mid.0 as usize].args = args.iter().map(|&a| if a == NOTHING { hole } else { a }).collect();
                mid
            };
            through.push((phi, v));
        }
        add_pred(f, to, last, &through);
    }
    match (sel, targets.len()) {
        (None, _) => f.blocks[door as usize].end = End::Jump(targets[0]),
        (Some(sel), 2) => f.blocks[door as usize].end = End::If(sel, targets[0], targets[1]),
        (Some(sel), n) => {
            for k in 0..n - 1 {
                let kth = f.word(targets[k]);
                let c = f.b(Op::UCmp(Cmp::Eq), &[sel, kth]);
                let next = if k + 2 == n { targets[n - 1] } else { chain[k + 1] };
                f.blocks[chain[k] as usize].end = End::If(c, targets[k], next);
                if k + 2 < n {
                    f.blocks[chain[k + 1] as usize].preds.push(chain[k]);
                }
            }
            forks.push(Fork { pick: sel, links: chain, ways: targets });
        }
    }
    door
}

fn close_loop(f: &mut Func, g: &Graph, inside: &[bool], door: At) {
    let within = |b: At| inside.get(b as usize).copied().unwrap_or(false);
    let mut swaps: HashMap<V, V> = HashMap::default();
    let mut seen: HashSet<V> = HashSet::default();
    let mut escape: Vec<V> = Vec::new();
    let mut note = |f: &Func, v: V| {
        let mut stack = vec![v];
        while let Some(v) = stack.pop() {
            if !seen.insert(v) {
                continue;
            }
            let home = f.insts[v.0 as usize].home;
            if home == NOWHERE {
                stack.extend(f.args(v).iter().copied());
            } else if within(home) {
                escape.push(v);
            }
        }
    };
    for b in 0..f.blocks.len() as At {
        if within(b) {
            continue;
        }
        for &v in &f.blocks[b as usize].body {
            for &a in f.insts[v.0 as usize].args.iter().chain(&f.insts[v.0 as usize].guard) {
                note(f, a);
            }
        }
        if let End::If(c, ..) = f.blocks[b as usize].end {
            note(f, c);
        }
        for &p in &f.blocks[b as usize].phis {
            for (k, &a) in f.args(p).iter().enumerate() {
                if !within(f.blocks[b as usize].preds[k]) {
                    note(f, a);
                }
            }
        }
    }
    let froms = f.blocks[door as usize].preds.clone();
    if froms.iter().all(|&p| escape.iter().all(|v| g.dominates(f.insts[v.0 as usize].home, p))) {
        return;
    }
    let mut fresh = HashSet::default();
    for v in escape {
        let ty = f.ty(v);
        let home = f.insts[v.0 as usize].home;
        let phi = f.phi(door, ty);
        let hole = f.undef(ty);
        f.insts[phi.0 as usize].args = froms.iter().map(|&p| if g.dominates(home, p) { v } else { hole }).collect();
        fresh.insert(phi);
        swaps.insert(v, phi);
    }
    swap_uses(f, &swaps, |b| !within(b), &fresh);
}

pub(super) fn shape(f: &mut Func) -> Result<Shape, Refused> {
    let g = Graph::of(f);
    if !g.reducible(f) {
        return refuse("a loop entered in two places");
    }
    let stops: Vec<At> = g.order.iter().copied().filter(|&b| f.blocks[b as usize].end == End::Stop).collect();
    if stops.len() > 1 {
        let last = f.block();
        f.blocks[last as usize].end = End::Stop;
        for b in stops {
            f.blocks[b as usize].end = End::Open;
            f.end(b, End::Jump(last));
        }
    }
    prune(f);
    let mut loops: Vec<(At, At, At)> = Vec::new();
    let mut handled: HashSet<At> = HashSet::default();
    let mut forks: Vec<Fork> = Vec::new();
    loop {
        let g = Graph::of(f);
        let mut found = g.loops(f);
        found.sort_by_key(|l| l.size);
        let Some(l) = found.into_iter().find(|l| !handled.contains(&l.header)) else { break };
        let h = l.header;
        handled.insert(h);
        let mut edges = Vec::new();
        for &b in &g.order {
            if l.has(b) {
                edges.extend(successors(f.blocks[b as usize].end).into_iter().filter(|&t| !l.has(t)).map(|t| (b, t)));
            }
        }
        if edges.is_empty() {
            return refuse("a loop with no way out");
        }
        let back: Vec<(At, At)> = l.latches.iter().map(|&p| (p, h)).collect();
        let door = dispatch(f, &g, &mut forks, &edges);
        close_loop(f, &g, &l.inside, door);
        let latch = dispatch(f, &g, &mut forks, &back);
        let body = split(f, h, 0);
        f.end(h, End::Jump(body));
        if f.blocks[h as usize].preds.len() > 2 {
            let outside: Vec<(At, At)> =
                f.blocks[h as usize].preds.iter().copied().filter(|&p| p != latch).map(|p| (p, h)).collect();
            dispatch(f, &g, &mut forks, &outside);
        }
        loops.push((h, door, latch));
    }
    let mut merges: Vec<Option<Merge>> = vec![None; f.blocks.len()];
    for &(h, door, latch) in &loops {
        merges[h as usize] = Some(Merge::Loop(door, latch));
    }
    let mut taken: HashSet<At> = loops.iter().flat_map(|&(h, door, latch)| [h, door, latch]).collect();
    let mut g = Graph::of(f);
    let mut order: Vec<At> = g.order.clone();
    order.sort_by_key(|&b| (g.depth[b as usize], g.number[b as usize]));
    let mut owner = owners(f, &g, &loops);
    let most = 40 * f.blocks.len() + 400;
    while let Some(x) = order.pop() {
        if f.blocks.len() > most {
            return refuse("a flow that never settles");
        }
        let End::If(_, yes, no) = f.blocks[x as usize].end else { continue };
        let home = owner[x as usize];
        let leaves = |t: At| home != NONE && (loops[home as usize].1 == t || loops[home as usize].2 == t);
        if leaves(yes) || leaves(no) {
            continue;
        }
        let mut inside: HashSet<At> = HashSet::default();
        let mut out: Vec<(At, At)> = Vec::new();
        let mut stack = Vec::new();
        let ahead = |f: &Func, g: &Graph, t: At| f.blocks[t as usize].preds.iter().filter(|&&p| !g.dominates(t, p)).count();
        let joins = |f: &Func, g: &Graph, t: At| !g.dominates(x, t) || g.idom[t as usize] == x && ahead(f, g, t) > 1;
        for t in [yes, no] {
            if joins(f, &g, t) {
                out.push((x, t));
            } else {
                stack.push(t);
            }
        }
        while let Some(b) = stack.pop() {
            if !inside.insert(b) {
                continue;
            }
            for t in successors(f.blocks[b as usize].end) {
                if leaves(t) || inside.contains(&t) || home != NONE && loops[home as usize].0 == t {
                    continue;
                }
                if joins(f, &g, t) {
                    out.push((b, t));
                } else {
                    stack.push(t);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        let mut targets: Vec<At> = out.iter().map(|e| e.1).collect();
        targets.sort_unstable();
        targets.dedup();
        if out.len() == inside.len() + 2 && (inside.is_empty() || forks.iter().any(|fork| fork.holds(x, &inside))) {
            continue;
        }
        let merge = match targets[..] {
            [] => {
                let arm = if f.blocks[no as usize].preds.len() == 1 && !taken.contains(&no) { no } else { yes };
                if taken.contains(&arm) || f.blocks[arm as usize].preds.len() != 1 {
                    let never = f.block();
                    never
                } else {
                    arm
                }
            }
            [only]
                if g.idom[only as usize] == x
                    && !taken.contains(&only)
                    && ahead(f, &g, only) == out.len() =>
            {
                only
            }
            _ => {
                let door = dispatch(f, &g, &mut forks, &out);
                g = Graph::of(f);
                owner = owners(f, &g, &loops);
                if matches!(f.blocks[door as usize].end, End::If(..)) {
                    let mut next = door;
                    let mut chain = vec![door];
                    while let End::If(_, _, no) = f.blocks[next as usize].end
                        && no as usize >= merges.len()
                        && f.blocks[no as usize].preds == [next]
                        && f.blocks[no as usize].phis.is_empty()
                        && matches!(f.blocks[no as usize].end, End::If(..))
                    {
                        chain.push(no);
                        next = no;
                    }
                    order.extend(chain);
                }
                door
            }
        };
        taken.insert(merge);
        merges.resize(f.blocks.len(), None);
        merges[x as usize] = Some(Merge::Selection(merge));
    }
    merges.resize(f.blocks.len(), None);
    let g = Graph::of(f);
    for &b in &g.order {
        if let End::If(_, yes, no) = f.blocks[b as usize].end
            && merges[b as usize].is_none()
            && !loops.iter().any(|&(_, door, latch)| [door, latch].contains(&yes) || [door, latch].contains(&no))
        {
            let text: Vec<String> = g
                .order
                .iter()
                .map(|&b| {
                    let m = match merges[b as usize] {
                        Some(Merge::Selection(m)) => format!("[{m}]"),
                        Some(Merge::Loop(m, c)) => format!("[loop {m} {c}]"),
                        None => String::new(),
                    };
                    let e = match f.blocks[b as usize].end {
                        End::If(_, yes, no) => format!("{yes},{no}"),
                        End::Jump(t) => format!("{t}"),
                        _ => "fim".into(),
                    };
                    format!("{b}{m}>{e}")
                })
                .collect();
            return Err(Refused(format!("a branch left with no join: at {b} in {}", text.join(" "))));
        }
    }
    let mut order = g.order.clone();
    for m in merges.iter().flatten() {
        if let Merge::Selection(b) | Merge::Loop(b, _) = *m
            && !g.reached(b)
        {
            order.push(b);
        }
        if let Merge::Loop(_, c) = *m
            && !g.reached(c)
        {
            order.push(c);
        }
    }
    Ok(Shape { merges, order })
}

fn owners(f: &Func, g: &Graph, loops: &[(At, At, At)]) -> Vec<u32> {
    let mut owner = vec![NONE; f.blocks.len()];
    let found = g.loops(f);
    let mut size = vec![usize::MAX; f.blocks.len()];
    for l in &found {
        let Some(k) = loops.iter().position(|x| x.0 == l.header) else { continue };
        for b in 0..f.blocks.len() {
            if l.inside[b] && l.size < size[b] {
                size[b] = l.size;
                owner[b] = k as u32;
            }
        }
    }
    owner
}

pub(super) fn prune(f: &mut Func) {
    let g = Graph::of(f);
    for b in 0..f.blocks.len() as At {
        if !g.reached(b) {
            for to in successors(f.blocks[b as usize].end) {
                if g.reached(to) && f.blocks[to as usize].preds.contains(&b) {
                    drop_pred(f, to, b);
                }
            }
            f.blocks[b as usize].end = End::Open;
            f.blocks[b as usize].body.clear();
        }
    }
}

pub(super) fn one_stop(f: &mut Func) {
    let g = Graph::of(f);
    let stops: Vec<At> = g.order.iter().copied().filter(|&b| f.blocks[b as usize].end == End::Stop).collect();
    if stops.len() < 2 {
        return;
    }
    let last = f.block();
    f.blocks[last as usize].end = End::Stop;
    for b in stops {
        f.blocks[b as usize].end = End::Open;
        f.end(b, End::Jump(last));
    }
}

pub(super) fn trim(f: &mut Func) -> usize {
    let g = Graph::of(f);
    let next = after(f, &g);
    let exit = f.blocks.len() as At;
    if g.order.iter().any(|&b| next[b as usize] == NONE) {
        return 0;
    }
    let mut leads: Vec<Vec<At>> = vec![Vec::new(); f.blocks.len()];
    for &b in &g.order {
        let ways = successors(f.blocks[b as usize].end);
        for &to in ways.iter().filter(|_| ways.len() > 1) {
            let mut at = to;
            while at != next[b as usize] && at != exit {
                if !leads[at as usize].contains(&b) {
                    leads[at as usize].push(b);
                }
                at = next[at as usize];
            }
        }
    }
    let mut used = vec![false; f.blocks.len()];
    let mut chosen = vec![false; f.blocks.len()];
    let mut live = vec![false; f.insts.len()];
    let mut stack: Vec<V> = Vec::new();
    let mut open: Vec<At> = Vec::new();
    for &b in &g.order {
        let body = &f.blocks[b as usize].body;
        stack.extend(body.iter().copied().filter(|&v| f.op(v).writes()));
    }
    loop {
        if let Some(b) = open.pop() {
            if std::mem::replace(&mut used[b as usize], true) {
                continue;
            }
            for &c in &leads[b as usize] {
                if !std::mem::replace(&mut chosen[c as usize], true) {
                    open.push(c);
                    if let End::If(on, ..) = f.blocks[c as usize].end {
                        stack.push(on);
                    }
                }
            }
            continue;
        }
        let Some(v) = stack.pop() else { break };
        if std::mem::replace(&mut live[v.0 as usize], true) {
            continue;
        }
        let inst = &f.insts[v.0 as usize];
        stack.extend(inst.args.iter().chain(&inst.guard).copied());
        if inst.home != NOWHERE {
            open.push(inst.home);
            if inst.op == Op::Phi {
                open.extend(f.blocks[inst.home as usize].preds.iter().copied().filter(|&p| g.reached(p)));
            }
        }
    }
    let mut made = 0;
    for &b in &g.order {
        let End::If(_, yes, no) = f.blocks[b as usize].end else { continue };
        let to = next[b as usize];
        if yes == no || chosen[b as usize] || to == exit {
            continue;
        }
        drop_pred(f, yes, b);
        drop_pred(f, no, b);
        f.blocks[b as usize].end = End::Jump(to);
        f.blocks[to as usize].preds.push(b);
        for p in f.blocks[to as usize].phis.clone() {
            let ty = f.ty(p);
            let hole = f.undef(ty);
            f.insts[p.0 as usize].args.push(hole);
        }
        made += 1;
    }
    if made != 0 {
        prune(f);
    }
    made
}

fn looks_up(f: &Func, v: V) -> bool {
    let mut stack = vec![v];
    let mut seen = HashSet::default();
    while let Some(v) = stack.pop() {
        let inst = &f.insts[v.0 as usize];
        if inst.home != NOWHERE || !seen.insert(v) {
            continue;
        }
        if matches!(inst.op, Op::Typed { .. } | Op::Sample(_) | Op::Fetch { .. } | Op::ImageRead { .. }) {
            return true;
        }
        stack.extend(inst.args.iter().copied());
    }
    false
}

pub(super) fn straighten(f: &mut Func) {
    prune(f);
    let g = Graph::of(f);
    for &b in &g.order {
        loop {
            let End::Jump(to) = f.blocks[b as usize].end else { break };
            if to == b || to == 0 || f.blocks[to as usize].preds.len() != 1 || !f.blocks[to as usize].phis.is_empty() {
                break;
            }
            let body = std::mem::take(&mut f.blocks[to as usize].body);
            for &v in &body {
                f.insts[v.0 as usize].home = b;
            }
            f.blocks[b as usize].body.extend(body);
            let end = std::mem::replace(&mut f.blocks[to as usize].end, End::Open);
            f.blocks[b as usize].end = end;
            f.blocks[to as usize].preds.clear();
            for next in successors(end) {
                for p in &mut f.blocks[next as usize].preds {
                    if *p == to {
                        *p = b;
                    }
                }
            }
        }
    }
    for &b in &g.order {
        if b == 0 || !f.blocks[b as usize].body.is_empty() || !f.blocks[b as usize].phis.is_empty() {
            continue;
        }
        let End::Jump(to) = f.blocks[b as usize].end else { continue };
        if to == b || f.blocks[b as usize].preds.is_empty() {
            continue;
        }
        let preds = f.blocks[b as usize].preds.clone();
        if preds.iter().any(|&p| f.blocks[to as usize].preds.contains(&p)) || preds.len() > 1 && !f.blocks[to as usize].phis.is_empty() {
            continue;
        }
        let k = f.blocks[to as usize].preds.iter().position(|&p| p == b).unwrap();
        if f.blocks[to as usize].phis.iter().any(|&p| looks_up(f, f.args(p)[k])) {
            continue;
        }
        let values = drop_pred(f, to, b);
        for p in preds {
            let swap = |t: At| if t == b { to } else { t };
            f.blocks[p as usize].end = match f.blocks[p as usize].end {
                End::Jump(t) => End::Jump(swap(t)),
                End::If(c, yes, no) => End::If(c, swap(yes), swap(no)),
                end => end,
            };
            add_pred(f, to, p, &values);
        }
        f.blocks[b as usize].preds.clear();
        f.blocks[b as usize].end = End::Open;
    }
}

pub(super) fn narrow(f: &mut Func) -> usize {
    let g = Graph::of(f);
    let live = needed(f, &g.order);
    let mut used: HashMap<V, Vec<(u8, V)>> = HashMap::default();
    for k in 0..live.len() {
        let v = V(k as u32);
        if live[k]
            && let Op::Part(n) = f.op(v)
        {
            used.entry(f.args(v)[0]).or_default().push((n, v));
        }
    }
    let mut swaps: HashMap<V, V> = HashMap::default();
    for k in 0..live.len() {
        let v = V(k as u32);
        let Op::Title { dwords, offset, wide } = f.op(v) else { continue };
        if !live[k] || dwords == 1 {
            continue;
        }
        let parts = used.remove(&v).unwrap_or_default();
        let mask = parts.iter().fold(0u8, |m, p| m | 1 << p.0);
        let windows: Vec<(u8, u8)> = if wide {
            match mask {
                m if m.is_power_of_two() => vec![(m.trailing_zeros() as u8, 1)],
                m if m & 0b1100 == 0 => vec![(0, 2)],
                m if m & 0b0011 == 0 => vec![(2, 2)],
                _ => vec![(0, dwords)],
            }
        } else {
            (0..dwords).filter(|n| mask >> n & 1 != 0).map(|n| (n, 1)).collect()
        };
        if windows == [(0, dwords)] {
            continue;
        }
        let args = Args::from_slice(f.args(v));
        let home = f.insts[k].home;
        for (first, count) in windows {
            let op = Op::Title { dwords: count, offset: offset + 4 * i32::from(first), wide };
            let made = if home == NOWHERE {
                f.pure(op, Ty::Words(count), &args)
            } else {
                let made = f.raw(op, Ty::Words(count), args.clone(), home);
                let body = &mut f.blocks[home as usize].body;
                let at = body.iter().position(|&x| x == v).unwrap();
                body.insert(at, made);
                made
            };
            for &(n, part) in parts.iter().filter(|p| p.0 >= first && p.0 < first + count) {
                let to = f.part(made, n - first);
                swaps.insert(part, to);
            }
        }
    }
    let n = swaps.len();
    swap_uses(f, &swaps, |_| true, &HashSet::default());
    n
}

fn counts(f: &Func, v: V) -> bool {
    match f.op(v) {
        Op::Input(Input::Thread | Input::Index | Input::LaneInWave) => true,
        Op::IAdd | Op::And | Op::Shr => f.args(v).iter().all(|&a| f.uniform(a) || counts(f, a)),
        _ => false,
    }
}

fn counted(f: &Func, cond: V) -> bool {
    match f.op(cond) {
        Op::BAnd => f.args(cond).iter().all(|&a| counted(f, a)),
        Op::UCmp(_) | Op::SCmp(_) => f.args(cond).iter().all(|&a| f.uniform(a) || counts(f, a)) && !f.uniform(cond),
        _ => false,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Gate {
    Open,
    Lane,
    Wave,
}

fn asks_wave(f: &Func, cond: V) -> bool {
    let mut stack = vec![cond];
    let mut seen = HashSet::default();
    while let Some(v) = stack.pop() {
        if f.constant(v).is_some() || !seen.insert(v) {
            continue;
        }
        if f.uniform(v) {
            return true;
        }
        match f.op(v) {
            Op::Phi | Op::LaneBit => return true,
            Op::BAnd | Op::BOr | Op::BXor | Op::BNot | Op::Select | Op::QuadAny => stack.extend(f.args(v).iter().copied()),
            _ => {}
        }
    }
    false
}

struct Gates<'a> {
    f: &'a Func,
    g: &'a Graph,
    next: Vec<At>,
    known: HashMap<At, Gate>,
}

impl<'a> Gates<'a> {
    fn of(f: &'a Func, g: &'a Graph) -> Self {
        Self { f, g, next: after(f, g), known: HashMap::default() }
    }

    fn always(&self, from: At, to: At) -> bool {
        let mut at = from;
        while (at as usize) < self.f.blocks.len() {
            if at == to {
                return true;
            }
            at = self.next[at as usize];
        }
        false
    }

    fn above(&mut self, b: At) -> Gate {
        if let Some(&known) = self.known.get(&b) {
            return known;
        }
        let (f, g) = (self.f, self.g);
        let top = g.idom[b as usize];
        let before = |x: At| f.blocks[x as usize].preds.iter().copied().filter(move |&p| g.reached(p) && !g.dominates(x, p));
        let mut worst = Gate::Open;
        let mut seen = HashSet::default();
        let mut stack: Vec<At> = before(b).collect();
        while let Some(x) = stack.pop() {
            if !seen.insert(x) {
                continue;
            }
            if let End::If(c, yes, no) = f.blocks[x as usize].end
                && yes != no
                && !self.always(x, b)
            {
                worst = worst.max(if asks_wave(f, c) { Gate::Wave } else { Gate::Lane });
            }
            if x != top {
                stack.extend(before(x));
            }
        }
        self.known.insert(b, worst);
        worst
    }
}

pub(super) fn stuck(f: &Func, at: &[At], live: &[bool]) -> Vec<bool> {
    let mut out = vec![false; f.insts.len()];
    let g = Graph::of(f);
    let loops = g.loops(f);
    if loops.is_empty() {
        return out;
    }
    let nest = nesting(f, &loops);
    let early = earliest(f, &g);
    let mut gates = Gates::of(f, &g);
    for (k, inst) in f.insts.iter().enumerate() {
        let least = match inst.op {
            Op::Memory { fixed: true, .. } if inst.uniform => Gate::Wave,
            Op::Memory { fixed: true, .. } => Gate::Lane,
            Op::Title { .. } if inst.args.len() > 2 || !f.given(inst.args[0]) => Gate::Lane,
            _ => continue,
        };
        let from = if inst.home == NOWHERE { at[k] } else { inst.home };
        if !live[k] || from == NONE || nest[from as usize] == 0 {
            continue;
        }
        let mut b = from;
        let mut shut = false;
        while b != 0 && !inst.args.iter().any(|a| early[a.0 as usize] == b) {
            shut |= gates.above(b) >= least;
            b = g.idom[b as usize];
            if shut && nest[b as usize] < nest[from as usize] {
                out[k] = true;
                break;
            }
        }
    }
    out
}

fn operand(f: &Func, v: V) -> bool {
    let of = f.args(v);
    match f.op(v) {
        Op::Block { .. } => f.uniform(v) && f.is(of[2], 0),
        Op::Part(_) | Op::Bits | Op::FNeg | Op::FAbs => operand(f, of[0]),
        _ => false,
    }
}

pub(super) fn place(f: &Func, light: bool) -> (Vec<At>, Vec<bool>) {
    let g = Graph::of(f);
    let live = needed(f, &g.order);
    let early = earliest(f, &g);
    let late = latest(f, &g, &live);
    let loops = g.loops(f);
    let nest = nesting(f, &loops);
    let even: Vec<bool> = f.insts.iter().map(|inst| inst.uniform).collect();
    let dark = torn(f, &g, &even);
    let mut gates = Gates::of(f, &g);
    let mut at = vec![NONE; f.insts.len()];
    for k in 0..f.insts.len() {
        if !live[k] || f.insts[k].home != NOWHERE || late[k] == NONE {
            continue;
        }
        let mut best = late[k];
        let inst = &f.insts[k];
        let table = matches!(inst.op, Op::Title { .. });
        if light && !table && !(inst.op.reads() && inst.uniform) || operand(f, V(k as u32)) {
            at[k] = best;
            continue;
        }
        let chosen = inst.op.reads() || table && inst.args.len() > 2 || f.mixed && inst.op.fixed_read() && !inst.uniform;
        let fixed = matches!(inst.op, Op::Memory { fixed: true, .. });
        let shared = fixed && inst.uniform && nest[late[k] as usize] != 0;
        let mut crossed = false;
        let mut b = late[k];
        while b != early[k] && b != 0 {
            let top = g.idom[b as usize];
            if fixed {
                match gates.above(b) {
                    Gate::Open => {}
                    Gate::Lane if shared => crossed = true,
                    Gate::Lane | Gate::Wave => break,
                }
            } else if chosen
                && f.blocks[b as usize].preds == [top]
                && let End::If(c, yes, no) = f.blocks[top as usize].end
                && !counted(f, c)
                && !loops.iter().any(|l| l.has(top) && !(l.has(yes) && l.has(no)))
            {
                break;
            }
            b = top;
            if crossed && dark[b as usize] {
                continue;
            }
            if nest[b as usize] < nest[best as usize] || crossed && nest[b as usize] == nest[best as usize] {
                best = b;
                crossed = false;
            }
        }
        at[k] = best;
    }
    let mut stack: Vec<usize> = (0..f.insts.len()).filter(|&k| at[k] != NONE).collect();
    while let Some(k) = stack.pop() {
        for a in f.insts[k].args.iter().map(|a| a.0 as usize) {
            if at[a] != NONE && !g.dominates(at[a], at[k]) {
                at[a] = g.common(at[a], at[k]);
                stack.push(a);
            }
        }
    }
    (at, live)
}

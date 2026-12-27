use std::collections::BTreeMap;
use crate::lane::maps::{HashMap, HashSet};

use super::collectives::{counted, prefix};
use super::flow::{Swap, place, swap_uses, swap_values};
use super::graph::{Graph, NONE};
use super::ir::*;
use super::pass::{Among, crossings, earliest, evenness, needed, roots, spread};
use super::{Refused, Stop};
use crate::spirv::ShaderOptions;

pub(super) const WORDS: u32 = 4;

pub(super) fn halves(f: &Func, opts: &ShaderOptions) -> u32 {
    super::family::threads(f, opts).div_ceil(32)
}

fn asked(op: Op) -> bool {
    matches!(op, Op::AnyLane | Op::MaskWord(_) | Op::First | Op::ReadLane | Op::Reduce(_) | Op::Prefix)
}

fn whole(op: Op) -> bool {
    asked(op) || matches!(op, Op::Barrier | Op::Shuffle | Op::LaneXor(_))
}

pub(super) fn after(f: &Func, g: &Graph) -> Vec<At> {
    let exit = f.blocks.len() as At;
    let stops: Vec<At> = g.order.iter().copied().filter(|&b| successors(f.blocks[b as usize].end).is_empty()).collect();
    let before = |b: At, k: usize| -> Option<At> {
        if b == exit { stops.get(k).copied() } else { f.blocks[b as usize].preds.get(k).copied() }
    };
    let mut seen = vec![false; exit as usize + 1];
    let mut order = Vec::new();
    let mut stack = vec![(exit, 0usize)];
    seen[exit as usize] = true;
    while let Some(top) = stack.last_mut() {
        let (b, k) = *top;
        top.1 += 1;
        match before(b, k) {
            Some(p) if g.reached(p) && !seen[p as usize] => {
                seen[p as usize] = true;
                stack.push((p, 0));
            }
            Some(_) => {}
            None => {
                order.push(b);
                stack.pop();
            }
        }
    }
    let mut place = vec![NONE; exit as usize + 1];
    for (k, &b) in order.iter().enumerate() {
        place[b as usize] = k as u32;
    }
    let mut next = vec![NONE; exit as usize + 1];
    next[exit as usize] = exit;
    let mut again = true;
    while again {
        again = false;
        for &b in order.iter().rev().skip(1) {
            let mut best = NONE;
            let ways = successors(f.blocks[b as usize].end);
            let ways: Vec<At> = if ways.is_empty() { vec![exit] } else { ways.to_vec() };
            for to in ways {
                if next[to as usize] == NONE {
                    continue;
                }
                if best == NONE {
                    best = to;
                    continue;
                }
                let (mut x, mut y) = (to, best);
                while x != y {
                    while place[x as usize] < place[y as usize] {
                        x = next[x as usize];
                    }
                    while place[y as usize] < place[x as usize] {
                        y = next[y as usize];
                    }
                }
                best = x;
            }
            if next[b as usize] != best {
                next[b as usize] = best;
                again = true;
            }
        }
    }
    next
}

fn passes(f: &Func, v: V) -> bool {
    match f.op(v) {
        Op::Phi => true,
        Op::Select => super::pass::one_lane(f, f.args(v)[0]).is_some(),
        _ => false,
    }
}

fn leftover(f: &Func, users: &HashMap<V, Vec<V>>, v: V) -> bool {
    let mut web = HashSet::default();
    let mut stack: Vec<V> = users.get(&v).cloned().unwrap_or_default();
    if stack.is_empty() || stack.iter().any(|&u| !passes(f, u)) {
        return false;
    }
    let mut from = HashSet::default();
    while let Some(p) = stack.pop() {
        if !web.insert(p) {
            continue;
        }
        for &u in users.get(&p).into_iter().flatten() {
            match f.op(u) {
                _ if passes(f, u) => stack.push(u),
                Op::BitCount | Op::LowBit | Op::HighBit | Op::ReadLane => return false,
                _ => {}
            }
        }
        for &a in &f.args(p)[usize::from(f.op(p) == Op::Select)..] {
            match f.op(a) {
                _ if passes(f, a) => stack.push(a),
                Op::MaskWord(_) | Op::Undef | Op::Const(0 | u32::MAX) => {}
                _ => {
                    from.insert(a);
                }
            }
        }
    }
    from.into_iter().any(|a| {
        let mut stack = vec![a];
        let mut seen = HashSet::default();
        while let Some(x) = stack.pop() {
            if web.contains(&x) {
                return false;
            }
            if seen.insert(x) {
                stack.extend(f.args(x).iter().copied());
            }
        }
        true
    })
}

fn readers(f: &Func, users: &HashMap<V, Vec<V>>, v: V) -> String {
    let (mut told, mut from) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
    let mut stack = vec![v];
    let mut seen = HashSet::default();
    while let Some(x) = stack.pop() {
        if !seen.insert(x) {
            continue;
        }
        for &u in users.get(&x).into_iter().flatten() {
            if passes(f, u) {
                stack.push(u);
                from.extend(f.args(u).iter().map(|&a| format!("{:?}", f.op(a)).split([' ', '(']).next().unwrap_or("").to_owned()));
            } else {
                told.insert(format!("{:?}", f.op(u)).split([' ', '(']).next().unwrap_or("").to_owned());
            }
        }
    }
    let list = |set: std::collections::BTreeSet<String>| set.into_iter().collect::<Vec<_>>().join(" ");
    format!("read by {}, beside {}", list(told), list(from))
}

struct Reading {
    words: Vec<V>,
    users: HashMap<V, Vec<V>>,
}

fn reading(f: &Func, g: &Graph, whole: &HashSet<V>) -> Reading {
    let mut seen = vec![false; f.insts.len()];
    let mut stack = roots(f, &g.order);
    let mut all = Reading { words: Vec::new(), users: HashMap::default() };
    while let Some(v) = stack.pop() {
        if std::mem::replace(&mut seen[v.0 as usize], true) {
            continue;
        }
        let inst = &f.insts[v.0 as usize];
        let mut args = &inst.args[..];
        if matches!(inst.op, Op::MaskWord(_)) {
            all.words.push(v);
            args = if whole.contains(&v) { &args[1..] } else { &args[..1] };
        }
        for &a in args.iter().chain(&inst.guard) {
            all.users.entry(a).or_default().push(v);
            stack.push(a);
        }
    }
    all.words.sort_unstable_by_key(|&v| (g.number[f.insts[v.0 as usize].home as usize], v));
    all
}

fn crosses(f: &Func, users: &HashMap<V, Vec<V>>, crossed: &[bool], v: V) -> bool {
    let mut stack = vec![v];
    let mut seen = HashSet::default();
    while let Some(x) = stack.pop() {
        for &u in users.get(&x).into_iter().flatten() {
            if f.op(u) == Op::Phi && seen.insert(u) {
                if crossed[f.insts[u.0 as usize].home as usize] {
                    return true;
                }
                stack.push(u);
            }
        }
    }
    false
}

pub(super) fn numbers(f: &mut Func) -> Result<usize, Stop> {
    let g = Graph::of(f);
    let mut whole: HashSet<V> = HashSet::default();
    let mut read = reading(f, &g, &whole);
    if read.words.is_empty() {
        return Ok(0);
    }
    let even = evenness(f, Among::Wave, true);
    let next = after(f, &g);
    let tops = if f.paired { Vec::new() } else { partings(f, &g, &even) };
    let mut split = vec![false; f.blocks.len()];
    let mut over: Vec<Vec<At>> = vec![Vec::new(); f.blocks.len()];
    for &top in &tops {
        split[top as usize] = true;
    }
    for &top in &g.order {
        let list = if split[top as usize] {
            region(f, &next, top)
        } else if dismisses(f, &even, top) {
            ahead(f, top)
        } else {
            continue;
        };
        for b in list {
            over[b as usize].push(top);
        }
    }
    let crossed = crossings(f, &g, &split);
    let tops_of = |f: &Func, v: V| &over[f.insts[v.0 as usize].home as usize];
    let apart = |f: &Func, v: V| -> Option<Vec<usize>> {
        tops_of(f, v).iter().map(|&top| f.blocks[top as usize].apart).collect()
    };
    loop {
        let more: Vec<V> = read
            .words
            .iter()
            .copied()
            .filter(|&v| !whole.contains(&v) && !tops_of(f, v).is_empty())
            .filter(|&v| f.args(v).get(1).is_some_and(|&rest| !f.is(rest, 0)) && !leftover(f, &read.users, v))
            .collect();
        if more.is_empty() {
            break;
        }
        whole.extend(more);
        read = reading(f, &g, &whole);
    }
    let none = f.undef(Ty::U32);
    let mut swaps: HashMap<V, V> =
        read.words.iter().filter(|&&v| !whole.contains(&v) && leftover(f, &read.users, v)).map(|&v| (v, none)).collect();
    let mut list: Vec<V> = whole.iter().copied().collect();
    list.sort_unstable();
    let mut memo = Vec::new();
    for v in list {
        let rest = f.args(v)[1];
        let mut swap = Swap::resumed(&swaps, memo);
        let to = swap.map(f, rest);
        swap.keep(v, to);
        memo = swap.memo();
        swaps.insert(v, to);
    }
    swap_uses(f, &swaps, |_| true, &HashSet::default());
    let mut made = swaps.len();
    swaps.clear();
    let mut together = HashSet::default();
    let mut lost = None;
    let read = reading(f, &g, &HashSet::default());
    for &v in &read.words {
        if whole.contains(&v) {
            return Err(Refused("a lane mask that feeds its own number".into()).into());
        }
        if leftover(f, &read.users, v) {
            swaps.insert(v, none);
            continue;
        }
        let on = f.constant(f.args(v)[0]);
        let told = f.args(v).len() > 1;
        if !tops_of(f, v).is_empty() {
            let ways = apart(f, v);
            if ways.is_some() && told && !crosses(f, &read.users, &crossed, v) {
                continue;
            }
            if ways.is_some() || !told || on.is_none() {
                let why = Refused(format!("a lane mask read as a number where only some lanes go: {}", readers(f, &read.users, v)));
                let Some(way) = ways.and_then(|ways| ways.last().copied()) else { return Err(why.into()) };
                together.insert(way);
                lost.get_or_insert(why);
                continue;
            }
        }
        if !told {
            continue;
        }
        made += 1;
        match on {
            Some(on) => {
                let word = f.word(if on != 0 { u32::MAX } else { 0 });
                swaps.insert(v, word);
            }
            None => f.insts[v.0 as usize].args.truncate(1),
        }
    }
    if let Some(why) = lost {
        return Err(Stop::Torn(together, why));
    }
    made += swaps.len();
    swap_uses(f, &swaps, |_| true, &HashSet::default());
    Ok(made)
}

fn partings(f: &Func, g: &Graph, even: &[bool]) -> Vec<At> {
    let parts = |b: &At| matches!(f.blocks[*b as usize].end, End::If(c, yes, no) if yes != no && !even[c.0 as usize]);
    g.order.iter().copied().filter(parts).collect()
}

pub(super) fn region(f: &Func, next: &[At], b: At) -> HashSet<At> {
    let join = next[b as usize];
    let mut stack = successors(f.blocks[b as usize].end).to_vec();
    let mut seen = HashSet::default();
    while let Some(x) = stack.pop() {
        if x != join && seen.insert(x) {
            stack.extend(successors(f.blocks[x as usize].end));
        }
    }
    seen
}

pub(super) fn ahead(f: &Func, from: At) -> HashSet<At> {
    let mut stack = vec![from];
    let mut seen = HashSet::default();
    while let Some(x) = stack.pop() {
        if seen.insert(x) {
            stack.extend(successors(f.blocks[x as usize].end));
        }
    }
    seen
}

fn dismisses(f: &Func, even: &[bool], b: At) -> bool {
    f.blocks[b as usize].body.iter().any(|&v| f.op(v) == Op::Leave && !even[f.args(v)[0].0 as usize])
}

pub(super) fn torn(f: &Func, g: &Graph, even: &[bool]) -> Vec<bool> {
    let next = after(f, g);
    let mut dark = vec![false; f.blocks.len()];
    for b in partings(f, g, even) {
        for x in region(f, &next, b) {
            dark[x as usize] = true;
        }
    }
    dark
}

pub(super) fn partial(f: &Func, g: &Graph, even: &[bool]) -> Vec<bool> {
    let mut dark = torn(f, g, even);
    for &b in g.order.iter().filter(|&&b| dismisses(f, even, b)) {
        for x in ahead(f, b) {
            dark[x as usize] = true;
        }
    }
    dark
}

pub(super) fn count_whole_waves(f: &mut Func) -> usize {
    let counts: Vec<(At, V)> = (0..f.blocks.len() as At)
        .flat_map(|b| f.blocks[b as usize].body.iter().map(move |&v| (b, v)))
        .filter(|&(_, v)| f.op(v) == Op::Prefix && f.is(f.args(v)[0], 1))
        .collect();
    if counts.is_empty() {
        return 0;
    }
    let g = Graph::of(f);
    let dark = partial(f, &g, &evenness(f, Among::Wave, true));
    let lane = f.u(Op::Input(Input::LaneInWave), &[]);
    let swaps: HashMap<V, V> = counts.into_iter().filter(|&(b, _)| !dark[b as usize]).map(|(_, v)| (v, lane)).collect();
    swap_uses(f, &swaps, |_| true, &HashSet::default());
    swaps.len()
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Touch {
    read: bool,
    written: bool,
    atomics: u16,
    spots: u32,
}

impl Touch {
    fn with(self, other: Self) -> Self {
        Self {
            read: self.read || other.read,
            written: self.written || other.written,
            atomics: self.atomics | other.atomics,
            spots: self.spots | other.spots,
        }
    }

    fn overwrites(self, next: Self) -> bool {
        self.spots & next.spots != 0
    }

    fn clashes(self, next: Self) -> bool {
        next.read && (self.written || self.atomics != 0)
            || next.written && (self.read || self.atomics != 0)
            || next.atomics != 0 && (self.read || self.written || self.atomics != 0 && (self.atomics | next.atomics).count_ones() > 1)
    }
}

fn spot(f: &Func, spots: &mut Vec<V>, at: V) -> u32 {
    if !f.uniform(at) {
        return 0;
    }
    let same = |&other: &V| other == at || f.constant(other).is_some() && f.constant(other) == f.constant(at);
    let k = spots.iter().position(same).unwrap_or_else(|| {
        spots.push(at);
        spots.len() - 1
    });
    1 << k.min(31)
}

fn touch(f: &Func, body: &[V], k: usize, spots: &mut Vec<V>) -> Option<Touch> {
    let v = body[k];
    let beside = |other: Option<&V>, kind: Atomic| {
        other.is_some_and(|&w| f.op(w) == Op::SharedAtomic(kind) && f.args(w)[0] == f.args(v)[0])
    };
    let written = Touch { written: true, ..Touch::default() };
    Some(match f.op(v) {
        Op::LoadShared => Touch { read: true, ..Touch::default() },
        Op::StoreShared => Touch { spots: spot(f, spots, f.args(v)[0]), ..written },
        Op::SharedAtomic(Atomic::And) if beside(body.get(k + 1), Atomic::Or) => {
            Touch { spots: spot(f, spots, f.args(v)[0]), ..written }
        }
        Op::SharedAtomic(Atomic::Or) if k != 0 && beside(body.get(k - 1), Atomic::And) => written,
        Op::SharedAtomic(kind) => Touch { atomics: 1 << (kind as u16), ..Touch::default() },
        _ => return None,
    })
}

#[derive(Default)]
struct Fences {
    before: BTreeMap<At, Vec<usize>>,
    inside: Vec<At>,
    near: Vec<At>,
}

fn fences(f: &Func, g: &Graph, live: &[bool], dark: &[bool]) -> Fences {
    let mut spots = Vec::new();
    let steps: Vec<Vec<(usize, Option<Touch>)>> = f
        .blocks
        .iter()
        .map(|block| {
            let body = &block.body;
            let of = |k: usize| match f.op(body[k]) {
                _ if !live[body[k].0 as usize] => None,
                Op::Barrier | Op::Meet | Op::Abreast => Some((k, None)),
                _ => touch(f, body, k, &mut spots).map(|t| (k, Some(t))),
            };
            (0..body.len()).filter_map(of).collect()
        })
        .collect();
    if steps.iter().flatten().all(|step| step.1.is_none()) {
        return Fences::default();
    }
    let ahead: Vec<Touch> = (0..f.blocks.len())
        .map(|b| {
            let mut all = Touch::default();
            let mut stack = if dark[b] { Vec::new() } else { successors(f.blocks[b].end).to_vec() };
            let mut seen = HashSet::default();
            while let Some(x) = stack.pop() {
                if dark[x as usize] && seen.insert(x) {
                    all = steps[x as usize].iter().filter_map(|step| step.1).fold(all, Touch::with);
                    stack.extend(successors(f.blocks[x as usize].end));
                }
            }
            all
        })
        .collect();
    let walk = |b: At, mut held: Touch| {
        let mut stops = Vec::new();
        for &(k, touch) in &steps[b as usize] {
            let Some(touch) = touch else {
                held = Touch::default();
                continue;
            };
            if held.clashes(touch) || !dark[b as usize] && held.overwrites(touch) {
                stops.push(k);
                held = Touch::default();
            }
            held = held.with(touch);
        }
        let next = ahead[b as usize];
        if held.clashes(next) || held.overwrites(next) {
            stops.push(f.blocks[b as usize].body.len());
            held = Touch::default();
        }
        (held, stops)
    };
    let mut into = vec![Touch::default(); f.blocks.len()];
    let mut again = true;
    while again {
        again = false;
        for &b in &g.order {
            let (out, _) = walk(b, into[b as usize]);
            for to in successors(f.blocks[b as usize].end) {
                let slot = &mut into[to as usize];
                let next = slot.with(out);
                again |= next != *slot;
                *slot = next;
            }
        }
    }
    let mut all = Fences::default();
    for &b in &g.order {
        let k = b as usize;
        if !dark[k] && (ahead[k] != Touch::default() || steps[k].iter().any(|step| step.1.is_some())) {
            all.near.push(b);
        }
        let (_, stops) = walk(b, into[k]);
        if stops.is_empty() {
            continue;
        }
        if dark[k] {
            all.inside.push(b);
        } else {
            all.before.insert(b, stops);
        }
    }
    all
}

fn choices(f: &Func, g: &Graph, b: At) -> Vec<(V, At)> {
    let top = g.idom[b as usize];
    let mut stack = f.blocks[b as usize].preds.clone();
    let mut seen = HashSet::default();
    let mut out = Vec::new();
    while let Some(x) = stack.pop() {
        if !g.reached(x) || !seen.insert(x) {
            continue;
        }
        if let End::If(c, yes, no) = f.blocks[x as usize].end
            && yes != no
        {
            out.push((c, x));
        }
        if x != top {
            stack.extend(f.blocks[x as usize].preds.iter().copied());
        }
    }
    out
}

fn remembered(op: Op) -> bool {
    op.reads() || op.fixed_read() || matches!(op, Op::Root { .. })
}

fn recalled(f: &Func, g: &Graph, even: &[bool], gates: Vec<(V, At)>) -> Vec<V> {
    let loops = g.loops(f);
    let early = earliest(f, g);
    let mut left = vec![false; loops.len()];
    let mut seen = HashSet::default();
    let mut out = Vec::new();
    let mut stack = gates;
    while let Some((v, at)) = stack.pop() {
        if !even[v.0 as usize] {
            continue;
        }
        for (l, left) in loops.iter().zip(&mut left) {
            if *left || !l.has(early[v.0 as usize]) || l.has(at) {
                continue;
            }
            *left = true;
            for &b in g.order.iter().filter(|&&b| l.has(b)) {
                if let End::If(c, yes, no) = f.blocks[b as usize].end
                    && !(l.has(yes) && l.has(no))
                {
                    stack.push((c, b));
                }
            }
        }
        if !seen.insert(v) {
            continue;
        }
        let (op, args) = (f.op(v), f.args(v));
        if asked(op) {
            continue;
        }
        if op == Op::Phi {
            let home = f.insts[v.0 as usize].home;
            stack.extend(args.iter().copied().zip(f.blocks[home as usize].preds.iter().copied()));
            stack.extend(choices(f, g, home));
        } else if remembered(op) || matches!(op, Op::Part(_)) && remembered(f.op(args[0])) {
            out.push(v);
        } else {
            stack.extend(args.iter().map(|&a| (a, at)));
        }
    }
    out
}

fn ready(f: &Func, b: At, v: V) -> usize {
    let body = &f.blocks[b as usize].body;
    let mut stack = vec![v];
    let mut seen = HashSet::default();
    let mut at = 0;
    while let Some(x) = stack.pop() {
        if !seen.insert(x) {
            continue;
        }
        match f.insts[x.0 as usize].home {
            NOWHERE => stack.extend(f.args(x).iter().copied()),
            home if home == b => at = at.max(body.iter().position(|&y| y == x).map_or(0, |k| k + 1)),
            _ => {}
        }
    }
    at
}

pub(super) fn abreast(f: &mut Func, opts: &ShaderOptions) -> bool {
    let g = Graph::of(f);
    let dark = torn(f, &g, &spread(f, Among::Group));
    if halves(f, opts) <= 2 {
        let live = needed(f, &g.order);
        let all = fences(f, &g, &live, &dark);
        if !all.inside.is_empty() {
            return false;
        }
        stand_abreast(f, all.before);
    }
    super::abreast::stand(f, opts, &dark);
    true
}

fn stand_abreast(f: &mut Func, before: BTreeMap<At, Vec<usize>>) -> usize {
    let mut made = 0;
    for (b, stops) in before {
        made += stops.len();
        for k in stops.into_iter().rev() {
            let v = f.raw(Op::Abreast, Ty::None, Args::new(), b);
            f.blocks[b as usize].body.insert(k, v);
        }
    }
    made
}

type Told = HashMap<At, BTreeMap<(usize, Option<V>), Vec<V>>>;

fn told(f: &Func, g: &Graph, even: &[bool], gates: Vec<(V, At)>) -> Told {
    let mut all = Told::default();
    let list = recalled(f, g, even, gates);
    if list.is_empty() {
        return all;
    }
    let (spots, _) = place(f, false);
    for v in list {
        let from = if matches!(f.op(v), Op::Part(_)) { f.args(v)[0] } else { v };
        let inst = &f.insts[from.0 as usize];
        let at = if inst.home == NOWHERE { spots[from.0 as usize] } else { inst.home };
        if at != NONE {
            all.entry(at).or_default().entry((ready(f, at, from), inst.guard)).or_default().push(v);
        }
    }
    all
}

fn bare(f: &Func, mut v: V) -> V {
    while f.op(v) == Op::Bits {
        v = f.args(v)[0];
    }
    v
}

fn whole_reduction(f: &Func, v: V) -> Option<(Reduce, V)> {
    if f.op(v) != Op::ReadLane || f.constant(f.args(v)[1])? & 32 == 0 {
        return None;
    }
    let sum = bare(f, f.args(v)[0]);
    let &[p, q] = f.args(sum) else { return None };
    for (far, own) in [(p, q), (q, p)] {
        let (far, own) = (bare(f, far), bare(f, own));
        if let Op::ReduceHalf(kind) = f.op(own)
            && f.op(sum) == combined(kind, f.ty(own))
            && f.ty(sum) == f.ty(own)
            && f.op(far) == Op::ReadLane
            && bare(f, f.args(far)[0]) == own
            && f.constant(f.args(far)[1]).is_some_and(|k| k & 32 == 0)
        {
            return Some((kind, own));
        }
    }
    None
}

pub(super) fn whole_reductions(f: &mut Func) -> usize {
    let mut swaps: HashMap<V, V> = HashMap::default();
    for b in 0..f.blocks.len() as At {
        for k in 0..f.blocks[b as usize].body.len() {
            let v = f.blocks[b as usize].body[k];
            let Some((kind, half)) = whole_reduction(f, v) else { continue };
            if f.insts[half.0 as usize].home != b {
                continue;
            }
            let (args, from, to) = (Args::from_slice(f.args(half)), f.ty(half), f.ty(v));
            let made = f.raw(Op::Reduce(kind), from, args, b);
            f.blocks[b as usize].body[k] = made;
            let to = f.cast(made, to);
            swaps.insert(v, to);
        }
    }
    swap_uses(f, &swaps, |_| true, &HashSet::default());
    swaps.len()
}

struct Meeting<'a> {
    f: &'a mut Func,
    g: &'a Graph,
    at: At,
    body: Vec<V>,
    masks: &'a mut HashMap<V, (V, V, At)>,
}

impl Meeting<'_> {
    fn put(&mut self, op: Op, ty: Ty, args: &[V]) -> V {
        let v = self.f.raw(op, ty, Args::from_slice(args), self.at);
        self.body.push(v);
        v
    }

    fn exchange(&mut self, words: &[V]) -> Vec<V> {
        let mut out = Vec::with_capacity(words.len());
        for some in words.chunks(WORDS as usize) {
            let some: Vec<V> = some.iter().map(|&w| self.f.cast(w, Ty::U32)).collect();
            let n = some.len() as u8;
            let v = self.put(Op::Meet, Ty::Words(n), &some);
            out.extend((0..n).map(|k| self.f.part(v, k)));
        }
        out
    }

    fn upper(&mut self) -> V {
        self.f.b(Op::Input(Input::Upper), &[])
    }

    fn some(&mut self, word: V) -> V {
        let zero = self.f.word(0);
        self.f.b(Op::UCmp(Cmp::Ne), &[word, zero])
    }

    fn known(&mut self, mask: V) -> Option<(V, V)> {
        if let Some(on) = self.f.constant(mask) {
            let word = self.f.word(if on != 0 { u32::MAX } else { 0 });
            return Some((word, word));
        }
        self.masks.get(&mask).filter(|held| self.g.dominates(held.2, self.at)).map(|held| (held.0, held.1))
    }

    fn mask(&mut self, mask: V) -> (V, V) {
        if let Some(held) = self.known(mask) {
            return held;
        }
        let mine = self.put(Op::MaskWord(0), Ty::U32, &[mask]);
        let other = self.exchange(&[mine])[0];
        self.masks.insert(mask, (mine, other, self.at));
        (mine, other)
    }

    fn wave(&mut self, mask: V) -> [V; 2] {
        let (mine, other) = self.mask(mask);
        let upper = self.upper();
        [self.f.select(upper, other, mine), self.f.select(upper, mine, other)]
    }

    fn first(&mut self, on: Option<V>, values: &[V]) -> Vec<V> {
        let upper = self.upper();
        let zero = self.f.word(0);
        let on = on.unwrap_or_else(|| self.f.yes(true));
        let held = self.known(on);
        let word = match held {
            Some((mine, _)) => mine,
            None => self.put(Op::MaskWord(0), Ty::U32, &[on]),
        };
        let some = self.some(word);
        let low = self.f.u(Op::LowBit, &[word]);
        let from = self.f.select(some, low, zero);
        let mine: Vec<V> = values
            .iter()
            .map(|&v| {
                let ty = self.f.ty(v);
                self.put(Op::ReadLane, ty, &[v, from])
            })
            .collect();
        let (other, theirs) = match held {
            Some((_, other)) => (other, self.exchange(&mine)),
            None => {
                let mut words = vec![word];
                words.extend(&mine);
                let mut words = self.exchange(&words);
                let other = words.remove(0);
                self.masks.insert(on, (word, other, self.at));
                (other, words)
            }
        };
        let there = self.some(other);
        let empty = self.f.not(some);
        let (either, both) = (self.f.or(there, empty), self.f.and(there, empty));
        let away = self.f.select(upper, either, both);
        mine.into_iter()
            .zip(theirs)
            .map(|(mine, theirs)| {
                let ty = self.f.ty(mine);
                let theirs = self.f.cast(theirs, ty);
                self.f.select(away, theirs, mine)
            })
            .collect()
    }

    fn agreed(&mut self, on: Option<V>, values: &[V]) -> Vec<V> {
        if on.is_some() {
            return self.first(on, values);
        }
        let upper = self.upper();
        let theirs = self.exchange(values);
        values
            .iter()
            .zip(theirs)
            .map(|(&mine, theirs)| {
                let ty = self.f.ty(mine);
                let theirs = self.f.cast(theirs, ty);
                self.f.select(upper, theirs, mine)
            })
            .collect()
    }

    fn joined(&mut self, v: V) -> V {
        let (op, ty) = (self.f.op(v), self.f.ty(v));
        let args = Args::from_slice(self.f.args(v));
        let guard = self.f.insts[v.0 as usize].guard;
        match op {
            Op::AnyLane => {
                let (mine, other) = self.mask(args[0]);
                let all = self.f.u(Op::Or, &[mine, other]);
                self.some(all)
            }
            Op::MaskWord(k) => self.wave(args[0])[usize::from(k)],
            Op::Prefix => {
                let (mine, other) = self.mask(args[0]);
                let zero = self.f.word(0);
                let own = prefix(self.f, mine);
                let before = self.f.u(Op::BitCount, &[other]);
                let upper = self.upper();
                let before = self.f.select(upper, before, zero);
                self.f.u(Op::IAdd, &[own, before])
            }
            Op::Reduce(kind) => match counted(self.f, kind, args[0]) {
                Some(mask) if kind == Reduce::Add => {
                    let (mine, other) = self.mask(mask);
                    let counts = [mine, other].map(|word| self.f.u(Op::BitCount, &[word]));
                    self.f.u(Op::IAdd, &counts)
                }
                Some(mask) => {
                    let [low, high] = self.wave(mask);
                    let half = self.f.word(32);
                    let some = self.some(low);
                    let low = self.f.u(Op::LowBit, &[low]);
                    let high = self.f.u(Op::LowBit, &[high]);
                    let high = self.f.u(Op::Or, &[high, half]);
                    self.f.select(some, low, high)
                }
                None => {
                    let mine = self.put(Op::ReduceHalf(kind), ty, &args);
                    let other = self.exchange(&[mine])[0];
                    let other = self.f.cast(other, ty);
                    self.f.pure(combined(kind, ty), ty, &[mine, other])
                }
            },
            Op::ReadLane => {
                let (last, half) = (self.f.word(31), self.f.word(32));
                let place = self.f.u(Op::And, &[args[1], last]);
                let mine = self.put(op, ty, &[args[0], place]);
                let other = self.exchange(&[mine])[0];
                let other = self.f.cast(other, ty);
                let far = self.f.u(Op::And, &[args[1], half]);
                let far = self.some(far);
                let upper = self.upper();
                let away = self.f.b(Op::BXor, &[far, upper]);
                self.f.select(away, other, mine)
            }
            Op::First => {
                let value = self.first(guard, &args)[0];
                self.f.cast(value, ty)
            }
            _ => unreachable!("{op:?} asks no other lane"),
        }
    }
}

fn combined(kind: Reduce, ty: Ty) -> Op {
    match (kind, ty) {
        (Reduce::Add, Ty::U32) => Op::IAdd,
        (Reduce::Add, _) => Op::FAdd,
        (Reduce::Min, _) => Op::FMin,
        (Reduce::Max, _) => Op::FMax,
        (Reduce::UMin, _) => Op::UMin,
        (Reduce::UMax, _) => Op::UMax,
        (Reduce::SMin, _) => Op::SMin,
        (Reduce::SMax, _) => Op::SMax,
        (Reduce::And, _) => Op::And,
        (Reduce::Or, _) => Op::Or,
        (Reduce::Xor, _) => Op::Xor,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Turn {
    Unseen,
    Known(u32),
    Mixed,
}

fn turns(f: &mut Func, g: &Graph) {
    let steps: Vec<u32> =
        f.blocks.iter().map(|block| block.body.iter().filter(|&&v| f.op(v) == Op::Meet).count() as u32).collect();
    if steps.iter().all(|&n| n == 0) {
        return;
    }
    let mut into = vec![Turn::Unseen; steps.len()];
    into[0] = Turn::Known(0);
    let mut again = true;
    while again {
        again = false;
        for &b in &g.order {
            let out = match into[b as usize] {
                Turn::Unseen => continue,
                Turn::Known(n) => Turn::Known((n + steps[b as usize]) & 1),
                Turn::Mixed => Turn::Mixed,
            };
            for to in successors(f.blocks[b as usize].end) {
                let slot = &mut into[to as usize];
                let next = if *slot == Turn::Unseen || *slot == out { out } else { Turn::Mixed };
                again |= next != *slot;
                *slot = next;
            }
        }
    }
    let after = |f: &mut Func, (from, n): (V, u32)| {
        if n == 0 {
            return from;
        }
        let n = f.word(n);
        f.u(Op::Xor, &[from, n])
    };
    let zero = f.word(0);
    let mut start = vec![(zero, 0u32); steps.len()];
    let mut phis: Vec<(At, V)> = Vec::new();
    for &b in &g.order {
        let only = if let [p] = f.blocks[b as usize].preds[..] { Some(p) } else { None };
        start[b as usize] = match (into[b as usize], only) {
            (Turn::Known(n), _) => (f.word(n), 0),
            (_, Some(p)) => {
                let (from, n) = start[p as usize];
                (from, (n + steps[p as usize]) & 1)
            }
            _ => {
                let phi = f.phi(b, Ty::U32);
                phis.push((b, phi));
                (phi, 0)
            }
        };
    }
    for (b, phi) in phis {
        let mut args = Args::new();
        for p in f.blocks[b as usize].preds.clone() {
            let (from, n) = start[p as usize];
            let turn = if g.reached(p) { after(f, (from, (n + steps[p as usize]) & 1)) } else { f.undef(Ty::U32) };
            args.push(turn);
        }
        f.insts[phi.0 as usize].args = args;
    }
    for &b in &g.order {
        let (from, mut n) = start[b as usize];
        for v in f.blocks[b as usize].body.clone() {
            if f.op(v) == Op::Meet {
                let turn = after(f, (from, n));
                f.insts[v.0 as usize].args.push(turn);
                n ^= 1;
            }
        }
    }
}

pub(super) fn escapes(f: &Func, users: &HashMap<V, Vec<V>>, ends: &HashSet<V>, v: V, on: V) -> bool {
    let mut stack = vec![v];
    let mut seen = HashSet::default();
    while let Some(x) = stack.pop() {
        if !seen.insert(x) {
            continue;
        }
        if ends.contains(&x) {
            return true;
        }
        for &u in users.get(&x).into_iter().flatten() {
            let inst = &f.insts[u.0 as usize];
            let kept = match inst.op {
                Op::Select => inst.args[0] == on && inst.args[2] != x,
                Op::BAnd => inst.args.contains(&on),
                _ => inst.guard == Some(on),
            };
            if kept {
                continue;
            }
            if inst.home != NOWHERE {
                return true;
            }
            stack.push(u);
        }
    }
    false
}

fn hand_out(f: &mut Func) -> usize {
    let g = Graph::of(f);
    let live = needed(f, &g.order);
    let mut users: HashMap<V, Vec<V>> = HashMap::default();
    for (k, inst) in f.insts.iter().enumerate().filter(|(k, _)| live[*k]) {
        for &a in inst.args.iter().chain(&inst.guard) {
            users.entry(a).or_default().push(V(k as u32));
        }
    }
    let ends: HashSet<V> = g.order.iter().filter_map(|&b| if let End::If(c, ..) = f.blocks[b as usize].end { Some(c) } else { None }).collect();
    let mut swaps: HashMap<V, V> = HashMap::default();
    for &b in &g.order {
        let old = std::mem::take(&mut f.blocks[b as usize].body);
        let mut body = Vec::with_capacity(old.len());
        for v in old {
            let guard = f.insts[v.0 as usize].guard;
            if let (Op::First, true, Some(on)) = (f.op(v), live[v.0 as usize], guard)
                && escapes(f, &users, &ends, v, on)
            {
                let (value, ty) = (f.args(v)[0], f.ty(v));
                let word = f.raw(Op::MaskWord(0), Ty::U32, Args::from_slice(&[on]), b);
                let zero = f.word(0);
                let some = f.b(Op::UCmp(Cmp::Ne), &[word, zero]);
                let low = f.u(Op::LowBit, &[word]);
                let from = f.select(some, low, zero);
                let all = f.raw(Op::ReadLane, ty, Args::from_slice(&[value, from]), b);
                body.extend([word, all]);
                swaps.insert(v, all);
            } else {
                body.push(v);
            }
        }
        f.blocks[b as usize].body = body;
    }
    swap_uses(f, &swaps, |_| true, &HashSet::default());
    swaps.len()
}

fn word_by_word(f: &mut Func) -> usize {
    let wide = |ty: Ty| if let Ty::Words(n) | Ty::Floats(n) = ty { Some(n) } else { None };
    let phis: Vec<(At, V, u8)> = (0..f.blocks.len() as At)
        .flat_map(|b| f.blocks[b as usize].phis.iter().map(move |&p| (b, p)))
        .filter_map(|(b, p)| wide(f.ty(p)).map(|n| (b, p, n)))
        .collect();
    let mut swaps = HashMap::default();
    for &(b, p, n) in &phis {
        for k in 0..n {
            let word = f.part(p, k);
            let own = f.phi(b, f.ty(word));
            swaps.insert(word, own);
        }
    }
    for &(_, p, n) in &phis {
        for k in 0..n {
            let word = f.part(p, k);
            let args: Args = Args::from_slice(f.args(p)).iter().map(|&a| f.part(a, k)).collect();
            f.insts[swaps[&word].0 as usize].args = args;
        }
    }
    swap_values(f, &swaps);
    phis.len()
}

struct Halves {
    g: Graph,
    next: Vec<At>,
    found: Vec<(At, V)>,
    partings: Vec<At>,
    even: Vec<bool>,
    dark: Vec<bool>,
    shared: Fences,
    one: bool,
    ways: Vec<At>,
}

impl Halves {
    fn of(f: &Func, opts: &ShaderOptions) -> Self {
        let g = Graph::of(f);
        let live = needed(f, &g.order);
        let mut found: Vec<(At, V)> = Vec::new();
        for &b in &g.order {
            for &v in &f.blocks[b as usize].body {
                if live[v.0 as usize] && whole(f.op(v)) {
                    found.push((b, v));
                }
            }
        }
        let next = after(f, &g);
        let even = evenness(f, Among::Wave, true);
        let partings = partings(f, &g, &even);
        let regions: Vec<(At, HashSet<At>)> = partings.iter().map(|&b| (b, region(f, &next, b))).collect();
        let mut dark = vec![false; f.blocks.len()];
        for &x in regions.iter().flat_map(|part| &part.1) {
            dark[x as usize] = true;
        }
        let one = halves(f, opts) <= 2;
        let shared = if one { fences(f, &g, &live, &dark) } else { Fences::default() };
        let wanted: HashSet<At> = found.iter().map(|ask| ask.0).chain(shared.inside.iter().copied()).collect();
        let ways = regions.iter().filter(|part| part.1.iter().any(|x| wanted.contains(x))).map(|part| part.0).collect();
        Self { g, next, found, partings, even, dark, shared, one, ways }
    }

    fn known(&self, f: &Func) -> bool {
        self.ways.iter().all(|&b| f.blocks[b as usize].apart.is_some())
    }
}

pub(super) fn meets(f: &Func, opts: &ShaderOptions) -> bool {
    !f.paired || Halves::of(f, opts).known(f)
}

pub(super) fn join(f: &mut Func, opts: &ShaderOptions, plain: bool) -> Result<usize, Stop> {
    if !f.paired {
        return Ok(hand_out(f));
    }
    let mut made = whole_reductions(f) + word_by_word(f);
    let apart = |b: &At| f.blocks[*b as usize].apart;
    let held = Halves::of(f, opts);
    if !held.ways.is_empty() {
        let what = match held.found.iter().find(|ask| held.dark[ask.0 as usize]) {
            Some(&(b, v)) => format!("{:?} in block {b}", f.op(v)),
            None => "memory of the group".to_owned(),
        };
        let from = if held.known(f) { &held.ways } else { &held.partings };
        return Err(Stop::Torn(
            from.iter().filter_map(apart).collect(),
            Refused(format!("halves of a wave that would meet where only some lanes go ({what})")),
        ));
    }
    let Halves { g, next, found, partings, even, dark, shared, one, .. } = held;
    let halts = |op: Op| asked(op) || op == Op::Barrier;
    let mut stops: HashSet<At> = found.iter().filter(|ask| halts(f.op(ask.1))).map(|ask| ask.0).collect();
    if !shared.before.is_empty() {
        stops.extend(shared.near);
    }
    stops.extend(super::abreast::near(f, opts, &dark));
    let mut gates: Vec<(V, At)> = Vec::new();
    for &b in &g.order {
        if let End::If(c, yes, no) = f.blocks[b as usize].end
            && yes != no
            && region(f, &next, b).iter().any(|x| stops.contains(x))
        {
            gates.push((c, b));
        }
    }
    let mut told = told(f, &g, &even, gates);
    let alone: Vec<At> = told.keys().copied().filter(|&b| dark[b as usize]).collect();
    if let Some(&at) = alone.first() {
        let ways: Vec<At> = partings.iter().copied().filter(|&b| region(f, &next, b).iter().any(|x| alone.contains(x))).collect();
        let known = ways.iter().all(|&b| f.blocks[b as usize].apart.is_some());
        let from = if known { &ways } else { &partings };
        return Err(Stop::Torn(
            from.iter().filter_map(|&b| f.blocks[b as usize].apart).collect(),
            Refused(format!("halves of a wave that would agree on a read where only some lanes go (block {at})")),
        ));
    }
    let ask: HashSet<V> = found.iter().map(|ask| ask.1).filter(|&v| asked(f.op(v))).collect();
    let mut swaps: HashMap<V, V> = HashMap::default();
    let mut masks = HashMap::default();
    let mut held: Vec<(V, Args)> = Vec::new();
    for &b in &g.order {
        let old = std::mem::take(&mut f.blocks[b as usize].body);
        let mut told = told.remove(&b).unwrap_or_default();
        let mut meeting = Meeting { f: &mut *f, g: &g, at: b, body: Vec::with_capacity(old.len() + 8), masks: &mut masks };
        for k in 0..=old.len() {
            while let Some(entry) = told.first_entry().filter(|entry| entry.key().0 == k) {
                let ((_, guard), values) = entry.remove_entry();
                let mut swap = Swap::new(&swaps);
                let mine: Vec<V> = values.iter().map(|&v| swap.map(meeting.f, v)).collect();
                let guard = guard.map(|on| swap.map(meeting.f, on));
                let first = meeting.body.len();
                let agreed = meeting.agreed(guard, &mine);
                held.extend(meeting.body[first..].iter().map(|&v| (v, Args::from_slice(meeting.f.args(v)))));
                swaps.extend(values.into_iter().zip(agreed));
            }
            let Some(&v) = old.get(k) else { break };
            if !ask.contains(&v) {
                meeting.body.push(v);
                continue;
            }
            let mut swap = Swap::new(&swaps);
            let args = Args::from_slice(meeting.f.args(v)).iter().map(|&a| swap.map(meeting.f, a)).collect();
            let guard = meeting.f.insts[v.0 as usize].guard.map(|on| swap.map(meeting.f, on));
            let inst = &mut meeting.f.insts[v.0 as usize];
            (inst.args, inst.guard) = (args, guard);
            let to = meeting.joined(v);
            swaps.insert(v, to);
        }
        let body = meeting.body;
        f.blocks[b as usize].body = body;
    }
    swap_uses(f, &swaps, |_| true, &HashSet::default());
    for (v, args) in held {
        f.insts[v.0 as usize].args = args;
    }
    made += swaps.len();
    f.paired = false;
    if one {
        let live = needed(f, &g.order);
        let stops = fences(f, &g, &live, &dark).before;
        made += stand_abreast(f, stops);
    }
    made += super::abreast::stand(f, opts, &dark);
    if !plain {
        super::exchange::pack(f);
    }
    turns(f, &g);
    Ok(made)
}

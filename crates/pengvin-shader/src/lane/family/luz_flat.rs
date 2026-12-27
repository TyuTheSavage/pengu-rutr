use crate::lane::maps::{HashMap, HashSet};

use super::super::flow::{Swap, swap_uses};
use super::super::graph::Graph;
use super::super::ir::*;
use super::super::pass::Among;
use super::super::{Refused, refuse};
use super::luz_scans::{alone, instead, leaving, lowered};
use super::{Idiom, Seen, Site, Turns};
use crate::spirv::{ShaderOptions, ShaderStage};

const LEAST_BODY: usize = 48;
const MOST_SEARCH: usize = 160;
const MOST_CARRIED: usize = 12;
const WORDS: usize = 13;

pub(super) struct Flat;

struct Nest {
    left: V,
    first: At,
    before: At,
    again: At,
    head: At,
    entry: At,
    latch: At,
    test: At,
    gate: At,
    enters: At,
    join: At,
    kept: At,
    past: At,
    last: At,
    out: At,
    chain: HashSet<At>,
}

fn idle(seen: &Seen, b: At) -> bool {
    seen.f.blocks[b as usize].body.iter().all(|v| !seen.live[v.0 as usize])
}

fn bare(seen: &Seen, b: At) -> bool {
    idle(seen, b) && seen.f.blocks[b as usize].phis.iter().all(|p| !seen.live[p.0 as usize])
}

fn down(seen: &Seen, from: At, first: At, chain: &mut HashSet<At>) -> Option<(At, At)> {
    let f = seen.f;
    let (mut last, mut at) = (from, first);
    loop {
        let block = &f.blocks[at as usize];
        if block.preds.len() != 1 {
            return Some((last, at));
        }
        let End::Jump(next) = block.end else { return None };
        if !bare(seen, at) || !chain.insert(at) {
            return None;
        }
        (last, at) = (at, next);
    }
}

fn gate_of(seen: &Seen, outer: &Turns, before: At, head: At, chain: &mut HashSet<At>) -> Option<(At, At, At)> {
    let f = seen.f;
    let (mut to, mut at) = (head, before);
    loop {
        if !outer.has(at) {
            return None;
        }
        if let End::If(_, yes, no) = f.blocks[at as usize].end {
            return (yes != no).then_some((at, to, if yes == to { no } else { yes }));
        }
        let block = &f.blocks[at as usize];
        let &[up] = &block.preds[..] else { return None };
        if !bare(seen, at) || at == outer.header || !chain.insert(at) {
            return None;
        }
        (to, at) = (at, up);
    }
}

fn nest(seen: &Seen, outer: &Turns, inner: &Turns) -> Option<Nest> {
    let f = seen.f;
    let (before, &[again], &[(last, out)]) = (outer.before?, &outer.latches[..], &outer.exits[..]) else { return None };
    let (entry, &[latch], &[(test, leaves)]) = (inner.before?, &inner.latches[..], &inner.exits[..]) else { return None };
    let two = |b: At| f.blocks[b as usize].preds.len() == 2;
    if !two(outer.header) || !two(inner.header) || inner.has(outer.header) {
        return None;
    }
    let header = &f.blocks[inner.header as usize];
    let from = |b: At, phi: V| header.preds.iter().position(|&p| p == b).map(|k| f.args(phi)[k]);
    let left = header.phis.iter().copied().filter(|p| seen.live[p.0 as usize] && f.ty(*p) == Ty::U32).find(|&left| {
        let (Some(start), Some(next)) = (from(entry, left), from(latch, left)) else { return false };
        lowered(f, next, left)
            && !matches!(f.op(start), Op::Reduce(_) | Op::ReduceHalf(_))
            && !seen.even(start, Among::Wave)
            && leaving(seen, inner, left, next).is_some_and(|(at, to, first)| (at, to, first) == (test, leaves, false))
    })?;
    let mut chain = HashSet::default();
    let (gate, enters, skips) = gate_of(seen, outer, entry, inner.header, &mut chain)?;
    let (kept, join) = down(seen, test, leaves, &mut chain)?;
    let (past, met) = down(seen, gate, skips, &mut chain)?;
    if met != join || !two(join) || kept == past || join == outer.header || !outer.has(join) || inner.has(join) {
        return None;
    }
    let mut at = join;
    while at != last {
        let End::Jump(next) = f.blocks[at as usize].end else { return None };
        if !idle(seen, at) || !chain.insert(at) || f.blocks[next as usize].preds.len() != 1 {
            return None;
        }
        at = next;
    }
    let End::If(_, yes, no) = f.blocks[last as usize].end else { return None };
    if !idle(seen, last) || yes == no || !chain.insert(last) {
        return None;
    }
    let mut at = if yes == out { no } else { yes };
    while at != outer.header {
        let End::Jump(next) = f.blocks[at as usize].end else { return None };
        if !bare(seen, at) || !chain.insert(at) || f.blocks[at as usize].preds.len() != 1 {
            return None;
        }
        at = next;
    }
    seen.graph.dominates(gate, last).then_some(Nest {
        left,
        first: outer.header,
        before,
        again,
        head: inner.header,
        entry,
        latch,
        test,
        gate,
        enters,
        join,
        kept,
        past,
        last,
        out,
        chain,
    })
}

struct Reach<'a, 'b> {
    seen: &'a Seen<'b>,
    outer: &'a Turns,
    inner: &'a Turns,
    nest: &'a Nest,
    carried: Vec<V>,
    joined: Vec<V>,
    known: HashSet<V>,
}

impl Reach<'_, '_> {
    fn look(&mut self, start: V, last: bool) -> bool {
        let f = self.seen.f;
        let mut stack = vec![start];
        while let Some(v) = stack.pop() {
            if !self.outer.has(self.seen.early(v)) || !self.known.insert(v) {
                continue;
            }
            let inst = &f.insts[v.0 as usize];
            let split = |v: V| matches!(f.ty(v), Ty::Words(_) | Ty::Floats(_));
            if inst.home == NOWHERE {
                if matches!(inst.op, Op::Part(_)) && f.insts[inst.args[0].0 as usize].home != NOWHERE && !self.inner.has(f.insts[inst.args[0].0 as usize].home) {
                    self.carried.push(v);
                } else {
                    stack.extend(inst.args.iter().copied());
                }
            } else if self.nest.chain.contains(&inst.home) {
                if !last || inst.op != Op::Phi || inst.home != self.nest.join {
                    return false;
                }
                self.joined.push(v);
            } else if !self.inner.has(inst.home) {
                if split(v) {
                    return false;
                }
                self.carried.push(v);
            }
        }
        true
    }
}

fn carried(seen: &Seen, outer: &Turns, inner: &Turns, nest: &Nest) -> Option<(Vec<V>, Vec<V>)> {
    let f = seen.f;
    let live = |v: V| seen.live[v.0 as usize];
    let mut reach = Reach { seen, outer, inner, nest, carried: Vec::new(), joined: Vec::new(), known: HashSet::default() };
    let mut ok = true;
    for &b in &inner.blocks {
        let block = &f.blocks[b as usize];
        for &v in block.body.iter().filter(|&&v| live(v)) {
            let inst = &f.insts[v.0 as usize];
            for &a in inst.args.iter().chain(&inst.guard) {
                ok &= reach.look(a, false);
            }
        }
        if let End::If(c, ..) = block.end {
            ok &= reach.look(c, false);
        }
        for &phi in block.phis.iter().filter(|&&p| live(p)) {
            for (&p, &a) in block.preds.iter().zip(f.args(phi)) {
                if inner.has(p) {
                    ok &= reach.look(a, false);
                }
            }
        }
    }
    let arg = |b: At, from: At, phi: V| f.blocks[b as usize].preds.iter().position(|&p| p == from).map(|k| f.args(phi)[k]);
    for &phi in f.blocks[nest.join as usize].phis.iter().filter(|&&p| live(p)) {
        ok &= reach.look(arg(nest.join, nest.kept, phi)?, false);
    }
    for (b, from) in [(nest.first, nest.again), (nest.out, nest.last)] {
        for &phi in f.blocks[b as usize].phis.iter().filter(|&&p| live(p)) {
            ok &= reach.look(arg(b, from, phi)?, true);
        }
    }
    if let End::If(c, ..) = f.blocks[nest.last as usize].end {
        ok &= reach.look(c, true);
    }
    reach.joined.clear();
    reach.known.clear();
    let mut later = Vec::new();
    for &b in &seen.graph.order {
        let block = &f.blocks[b as usize];
        if !outer.has(b) {
            for &v in block.body.iter().filter(|&&v| live(v)) {
                let inst = &f.insts[v.0 as usize];
                later.extend(inst.args.iter().chain(&inst.guard).copied());
            }
            if let End::If(c, ..) = block.end {
                later.push(c);
            }
        }
        for &phi in block.phis.iter().filter(|&&p| live(p)) {
            later.extend(block.preds.iter().zip(f.args(phi)).filter(|(p, _)| !outer.has(**p)).map(|(_, &a)| a));
        }
    }
    let before = reach.carried.len();
    for v in later {
        ok &= reach.look(v, true);
    }
    let mut leaks: Vec<V> = reach.carried[before..].to_vec();
    leaks.extend(&reach.joined);
    if !ok || !leaks.is_empty() && f.blocks[nest.out as usize].preds.len() != 1 {
        return None;
    }
    let mut held = Vec::new();
    for v in reach.carried {
        if !held.contains(&v) {
            held.push(v);
        }
    }
    let shared = held.iter().any(|v| !f.blocks[nest.first as usize].phis.contains(v) && seen.even(*v, Among::Wave));
    (held.len() <= MOST_CARRIED && !shared).then_some((held, leaks))
}

pub(super) fn weight(seen: &Seen, blocks: impl Iterator<Item = At>) -> usize {
    let f = seen.f;
    let mut known: HashSet<V> = HashSet::default();
    for b in blocks {
        let mut stack: Vec<V> = f.blocks[b as usize].body.iter().copied().filter(|v| seen.live[v.0 as usize]).collect();
        while let Some(v) = stack.pop() {
            if known.insert(v) {
                let args = f.args(v).iter().copied();
                stack.extend(args.filter(|a| f.insts[a.0 as usize].home == NOWHERE && !f.args(*a).is_empty()));
            }
        }
    }
    known.len()
}

fn site(seen: &Seen, outer: &Turns, inner: &Turns) -> Option<Site> {
    let nest = nest(seen, outer, inner)?;
    if !alone(seen, outer) || weight(seen, inner.blocks.iter().copied()) < LEAST_BODY {
        return None;
    }
    let search = outer.blocks.iter().copied().filter(|&b| !inner.has(b));
    if weight(seen, search) > MOST_SEARCH {
        return None;
    }
    let (held, leaks) = carried(seen, outer, inner, &nest)?;
    let mut out = Site { entry: nest.first, exit: nest.out, ..Site::default() };
    out.values.push(nest.left);
    out.values.extend(&held);
    out.values.extend(&leaks);
    out.words = vec![
        nest.before,
        nest.again,
        nest.head,
        nest.entry,
        nest.latch,
        nest.test,
        nest.gate,
        nest.enters,
        nest.join,
        nest.kept,
        nest.past,
        nest.last,
        held.len() as u32,
    ];
    out.words.extend(&inner.blocks);
    Some(out)
}

struct Phis<'a> {
    f: &'a mut Func,
}

impl Phis<'_> {
    fn meet(&mut self, at: At, ty: Ty, from: [Option<V>; 2]) -> V {
        let phi = self.f.phi(at, ty);
        self.set(phi, from);
        phi
    }

    fn set(&mut self, phi: V, from: [Option<V>; 2]) {
        let ty = self.f.ty(phi);
        let hole = self.f.undef(ty);
        self.f.insts[phi.0 as usize].args = from.iter().map(|v| v.unwrap_or(hole)).collect();
    }
}

fn place(f: &Func, b: At, from: At) -> Result<usize, Refused> {
    match f.blocks[b as usize].preds.iter().position(|&p| p == from) {
        Some(k) => Ok(k),
        None => refuse("a nest entered another way"),
    }
}

fn mapped(f: &mut Func, from: &HashMap<V, V>, all: &[V]) -> Vec<V> {
    let mut swap = Swap::new(from);
    all.iter().map(|&v| swap.map(f, v)).collect()
}

impl Idiom for Flat {
    fn name(&self) -> &'static str {
        "one loop over every light of a lane"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        if seen.opts.stage != ShaderStage::Compute {
            return Vec::new();
        }
        let mut taken: HashSet<At> = HashSet::default();
        let mut out = Vec::new();
        for inner in seen.loops() {
            let around = seen.loops().iter().filter(|l| l.header != inner.header && l.has(inner.header));
            let Some(outer) = around.max_by_key(|l| l.depth).filter(|l| l.depth + 1 == inner.depth) else { continue };
            let Some(site) = site(seen, outer, inner) else { continue };
            let mut own: HashSet<At> = outer.blocks.iter().copied().collect();
            own.extend([site.words[0], site.exit]);
            if own.is_disjoint(&taken) {
                taken.extend(own);
                out.push(site);
            }
        }
        out
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let &[before, again, head, entry, latch, test, gate, enters, join, kept, past, last, held, ..] = &site.words[..] else {
            return refuse("a nest cut short");
        };
        let (first, out, left) = (site.entry, site.exit, site.values[0]);
        let inside: HashSet<At> = site.words[WORDS..].iter().copied().collect();
        let (held, leaks) = site.values[1..].split_at(held as usize);
        let [begin, back] = [place(f, first, before)?, place(f, first, again)?];
        let [enter, turn] = [place(f, head, entry)?, place(f, head, latch)?];
        let [stay, skip] = [place(f, join, kept)?, place(f, join, past)?];
        let leave = place(f, out, last)?;
        let End::If(over, yes, _) = f.blocks[last as usize].end else { return refuse("a nest with no last turn") };
        let ends_on = yes == out;
        let words = f.blocks[first as usize].phis.clone();
        let lights = f.blocks[head as usize].phis.clone();
        let sums = f.blocks[join as usize].phis.clone();
        let shown = f.blocks[out as usize].phis.clone();

        let mut inner: HashMap<V, V> = HashMap::default();
        for &v in held {
            let ty = f.ty(v);
            let own = f.phi(head, ty);
            inner.insert(v, own);
        }
        swap_uses(f, &inner, |b| inside.contains(&b), &HashSet::default());
        let ends: Vec<V> = sums.iter().map(|&p| f.args(p)[stay]).collect();
        let ends = mapped(f, &inner, &ends);
        let mut at_end = inner.clone();
        at_end.extend(sums.iter().copied().zip(ends));
        let at_skip: HashMap<V, V> = sums.iter().map(|&p| (p, f.args(p)[skip])).collect();

        let mut asked = vec![over];
        asked.extend(words.iter().map(|&p| f.args(p)[back]));
        asked.extend(shown.iter().map(|&p| f.args(p)[leave]));
        asked.extend(leaks);
        let done = mapped(f, &at_end, &asked);
        let passed = mapped(f, &at_skip, &asked);
        let (next_done, rest_done) = done[1..].split_at(words.len());
        let (next_passed, rest_passed) = passed[1..].split_at(words.len());

        let starts: Vec<V> = words.iter().map(|&p| f.args(p)[begin]).collect();
        let opens: Vec<V> = lights.iter().map(|&p| f.args(p)[enter]).collect();
        let turns: Vec<V> = lights.iter().map(|&p| f.args(p)[turn]).collect();
        let mut pairs: HashMap<usize, usize> = HashMap::default();
        for (k, open) in opens.iter().enumerate() {
            if let Some(w) = words.iter().position(|w| w == open)
                && !held.contains(open)
                && !pairs.values().any(|&other| other == w)
            {
                pairs.insert(k, w);
            }
        }

        let [main, search, found, close, near] = [f.block(), f.block(), f.block(), f.block(), f.block()];
        let zero = f.word(0);
        let (yes, no) = (f.yes(true), f.yes(false));
        let mut p = Phis { f: &mut *f };

        let mut word_main = Vec::new();
        for (w, &q) in words.iter().enumerate() {
            let ty = p.f.ty(q);
            let from_light = match pairs.iter().find(|pair| *pair.1 == w) {
                Some((&k, _)) => Some(turns[k]),
                None => inner.get(&q).copied(),
            };
            let end = p.meet(near, ty, [from_light, Some(next_done[w])]);
            word_main.push(p.meet(main, ty, [Some(starts[w]), Some(end)]));
        }
        let mut keep_main: HashMap<V, V> = words.iter().copied().zip(word_main.iter().copied()).collect();
        for &v in held {
            if !keep_main.contains_key(&v) {
                let ty = p.f.ty(v);
                let end = p.meet(near, ty, [Some(inner[&v]), None]);
                keep_main.insert(v, p.meet(main, ty, [None, Some(end)]));
            }
        }
        let mut left_main = zero;
        for (k, &light) in lights.iter().enumerate() {
            let ty = p.f.ty(light);
            let none = (light == left).then_some(zero);
            let from_main = match pairs.get(&k) {
                Some(&w) => word_main[w],
                None => {
                    let end = p.meet(near, ty, [Some(turns[k]), none]);
                    p.meet(main, ty, [none, Some(end)])
                }
            };
            if light == left {
                left_main = from_main;
            }
            let fresh = p.meet(found, ty, [Some(opens[k]), none]);
            p.set(light, [Some(from_main), Some(fresh)]);
        }
        for &v in held {
            let ty = p.f.ty(v);
            let fresh = p.meet(found, ty, [Some(v), None]);
            p.set(inner[&v], [Some(keep_main[&v]), Some(fresh)]);
        }
        for (w, &q) in words.iter().enumerate() {
            p.set(q, [Some(word_main[w]), Some(next_passed[w])]);
        }
        let more = p.meet(found, Ty::Bool, [Some(yes), Some(no)]);
        let mut later: HashMap<V, V> = HashMap::default();
        for (n, (&on_done, &on_passed)) in rest_done.iter().zip(rest_passed).enumerate() {
            let ty = p.f.ty(on_done);
            let stopped = p.meet(found, ty, [None, Some(on_passed)]);
            match shown.get(n) {
                Some(&phi) => {
                    let args = &mut p.f.insts[phi.0 as usize].args;
                    args[leave] = stopped;
                    args.push(on_done);
                }
                None => {
                    let phi = p.f.phi(out, ty);
                    p.set(phi, [Some(stopped), Some(on_done)]);
                    later.insert(leaks[n - shown.len()], phi);
                }
            }
        }

        f.blocks[main as usize].preds = vec![before, near];
        f.blocks[first as usize].preds = vec![main, search];
        f.blocks[search as usize].preds = vec![gate];
        f.blocks[found as usize].preds = vec![gate, search];
        f.blocks[head as usize].preds = vec![main, found];
        f.blocks[near as usize].preds = vec![latch, close];
        f.blocks[close as usize].preds = vec![test];
        f.blocks[out as usize].preds[leave] = found;
        f.blocks[out as usize].preds.push(close);

        instead(f, before, first, main);
        let going = f.b(Op::UCmp(Cmp::Ne), &[left_main, zero]);
        f.blocks[main as usize].end = End::If(going, head, first);
        let End::If(c, a, _) = f.blocks[gate as usize].end else { return refuse("a nest with no gate") };
        f.blocks[gate as usize].end = if a == enters { End::If(c, found, search) } else { End::If(c, search, found) };
        let split = |c: V, stop: At, on: At| if ends_on { End::If(c, stop, on) } else { End::If(c, on, stop) };
        f.blocks[search as usize].end = split(passed[0], found, first);
        f.blocks[found as usize].end = End::If(more, head, out);
        let End::If(c, a, b) = f.blocks[test as usize].end else { return refuse("a scan that never ends") };
        f.blocks[test as usize].end = if inside.contains(&a) { End::If(c, a, close) } else { End::If(c, close, b) };
        instead(f, latch, head, near);
        f.blocks[close as usize].end = split(done[0], out, near);
        f.blocks[near as usize].end = End::Jump(main);

        if !later.is_empty() {
            let made: HashSet<V> = later.values().copied().collect();
            let g = Graph::of(f);
            let beyond: Vec<bool> = (0..f.blocks.len() as At).map(|b| g.reached(b) && g.dominates(out, b)).collect();
            swap_uses(f, &later, |b| beyond[b as usize], &made);
        }
        Ok(())
    }
}

use std::collections::{BTreeMap, BTreeSet};
use crate::lane::maps::{HashMap, HashSet};

use super::super::flow::{Swap, swap_values};
use super::super::ir::*;
use super::super::pass::{Facts, learn};
use super::super::{Refused, refuse};
use super::corpo_sums::parts;
use super::corpo_ways::{Ways, holds};
use super::{Craft, Seen, Sum, Told, straight};

const MOST_CHOICES: u32 = 8;

pub(super) type Made<T> = Result<T, Refused>;

pub(super) fn home(f: &Func, v: V) -> At {
    f.insts[v.0 as usize].home
}

pub(super) fn path(seen: &Seen, ways: &Ways, to: At) -> Made<BTreeSet<V>> {
    let f = seen.f;
    let mut out = BTreeSet::new();
    let mut b = to;
    while b != 0 {
        let top = seen.graph.idom[b as usize];
        if !ways.follows(top, b) {
            let End::If(c, yes, no) = f.blocks[top as usize].end else { return refuse("a step reached some other way") };
            let (c, on) = straight(f, c);
            if yes == no || f.blocks[b as usize].preds != [top] || on != (yes == b) {
                return refuse("a step reached when something fails");
            }
            out.extend(parts(f, c));
        }
        b = top;
    }
    Ok(out)
}

pub(super) fn asked(seen: &Seen, ways: &Ways, v: V) -> Made<BTreeSet<V>> {
    let mut out = path(seen, ways, home(seen.f, v))?;
    out.extend(seen.f.insts[v.0 as usize].guard.into_iter().flat_map(|guard| parts(seen.f, guard)));
    Ok(out)
}

pub(super) fn any(f: &Func, c: V) -> Option<V> {
    (f.op(c) == Op::AnyLane && f.insts[c.0 as usize].guard.is_none()).then(|| f.args(c)[0])
}

pub(super) fn plain(f: &Func, asked: &BTreeSet<V>) -> BTreeSet<V> {
    let told = |c: V| any(f, c).is_some_and(|on| parts(f, on).iter().all(|part| asked.contains(part)));
    asked.iter().copied().filter(|&c| !told(c)).collect()
}

pub(super) fn place(f: &Func, at: V) -> (V, Sum) {
    let mut base = at;
    let mut terms: BTreeMap<V, u32> = BTreeMap::new();
    let mut fixed = 0u32;
    while f.op(base) == Op::Add64 && f.ty(f.args(base)[1]) == Ty::U32 {
        let more = Sum::of(f, f.args(base)[1]);
        for (v, by) in more.terms {
            let slot = terms.entry(v).or_insert(0);
            *slot = slot.wrapping_add(by);
        }
        fixed = fixed.wrapping_add(more.fixed);
        base = f.args(base)[0];
    }
    (base, Sum { terms: terms.into_iter().filter(|term| term.1 != 0).collect(), fixed })
}

pub(super) fn below(f: &Func, v: V) -> Vec<V> {
    let mut out = Vec::new();
    let mut met = HashSet::default();
    let mut stack = vec![v];
    while let Some(v) = stack.pop() {
        if met.insert(v) {
            out.push(v);
            if home(f, v) == NOWHERE {
                stack.extend(f.args(v).iter().copied());
            }
        }
    }
    out
}

pub(super) fn total(c: &mut Craft, terms: &[(V, u32)], fixed: u32) -> Made<V> {
    let mut all = c.word(fixed);
    for &(v, by) in terms {
        let v = c.carry(v)?;
        let part = c.uk(Op::IMul, v, by);
        all = c.add(all, part);
    }
    Ok(all)
}

pub(super) fn half(g: &mut Func, v: V, k: u8, depth: u32) -> V {
    let made = g.pure(Op::HalfOf(k), Ty::Half, &[v]);
    let Op::HalfOf(k) = g.op(made) else { return made };
    let word = g.args(made)[0];
    if g.op(word) != Op::Select || depth == 0 {
        return made;
    }
    let [c, a, b] = [0, 1, 2].map(|k| g.args(word)[k]);
    let (a, b) = (half(g, a, k, depth - 1), half(g, b, k, depth - 1));
    g.select(c, a, b)
}

pub(super) fn packed(g: &mut Func, v: V) -> V {
    let halves = [0, 1].map(|k| half(g, v, k, MOST_CHOICES));
    g.u(Op::PackHalves, &halves)
}

pub(super) fn all_of(c: &mut Craft, list: impl IntoIterator<Item = V>) -> V {
    let yes = c.yes(true);
    list.into_iter().fold(yes, |all, on| c.and(all, on))
}

pub(super) struct Flat {
    from: HashMap<V, V>,
}

fn learned(f: &Func, on: V, held: bool) -> Told {
    let mut facts = Facts::default();
    learn(f, &mut facts, on, held);
    Told::of(facts)
}

pub(super) fn opening(seen: &Seen, ways: &Ways, to: At) -> At {
    let mut entry = to;
    while entry != 0 && ways.follows(seen.graph.idom[entry as usize], entry) {
        entry = seen.graph.idom[entry as usize];
    }
    entry
}

fn steps(seen: &Seen, ways: &Ways, way: At, join: At) -> Vec<V> {
    let mut list: Vec<At> = ways.between(way, join).into_iter().collect();
    list.push(way);
    list.sort_unstable();
    let body = list.into_iter().flat_map(|b| seen.f.blocks[b as usize].body.iter().copied());
    body.filter(|v| seen.live[v.0 as usize]).collect()
}

fn quiet(seen: &Seen, ways: &Ways, own: Option<V>, way: At, join: At) -> Made<()> {
    let f = seen.f;
    for v in steps(seen, ways, way, join) {
        let op = f.op(v);
        if op == Op::Barrier || op.lanes() && (op != Op::AnyLane || !seen.uses(v).values.is_empty()) {
            return refuse("a way with a question to other lanes");
        }
        let kept = || {
            let (Some(own), Some(guard)) = (own, f.insts[v.0 as usize].guard) else { return false };
            let mut facts = Facts::default();
            learn(f, &mut facts, guard, true);
            holds(f, &facts, own)
        };
        if op.writes() && !kept() {
            return refuse("an effect lanes outside a way have");
        }
    }
    Ok(())
}

fn narrow(seen: &Seen, ways: &Ways, g: &mut Func, on: V, way: At, join: At) {
    for v in steps(seen, ways, way, join) {
        if seen.f.op(v).reads() {
            let on = g.insts[v.0 as usize].guard.map_or(on, |guard| g.and(guard, on));
            g.only_where(v, Some(on));
        }
    }
}

impl Flat {
    pub fn of(from: HashMap<V, V>) -> Self {
        Self { from }
    }

    pub fn over(&mut self, seen: &Seen, ways: &Ways, g: &mut Func, exit: At) -> Made<()> {
        let entry = opening(seen, ways, exit);
        self.between(seen, ways, g, entry, exit)
    }

    pub fn between(&mut self, seen: &Seen, ways: &Ways, g: &mut Func, entry: At, exit: At) -> Made<()> {
        let out = self;
        if entry == exit {
            swap_values(g, &out.from);
            return Ok(());
        }
        let (f, graph) = (seen.f, &seen.graph);
        let inside = ways.between(entry, exit);
        let order: Vec<At> = graph.order.iter().copied().filter(|b| *b == exit || inside.contains(b)).collect();
        for b in order {
            let live: Vec<V> = f.blocks[b as usize].phis.iter().copied().filter(|p| seen.live[p.0 as usize]).collect();
            let preds: Vec<At> = f.blocks[b as usize].preds.iter().copied().filter(|&p| graph.reached(p)).collect();
            if preds.len() < 2 {
                continue;
            }
            let top = graph.idom[b as usize];
            let within = top == entry || inside.contains(&top);
            let End::If(c, yes, no) = f.blocks[top as usize].end else { return refuse("two ways that meet with no branch") };
            if !within || preds.len() != 2 || yes == no || seen.after(top) != b {
                return refuse("ways that meet out of order");
            }
            let side = |p: At, way: At| if p == top { way == b } else { graph.dominates(way, p) };
            let Some(k) = f.blocks[b as usize].preds.iter().position(|&p| side(p, yes) && graph.reached(p)) else {
                return refuse("a way that never comes back");
            };
            let Some(j) = f.blocks[b as usize].preds.iter().position(|&p| side(p, no) && graph.reached(p)) else {
                return refuse("a way that never comes back");
            };
            let (c, on) = straight(f, c);
            let (k, j, yes, no) = if on { (k, j, yes, no) } else { (j, k, no, yes) };
            let own = any(f, c);
            if own.is_some() && no != b {
                return refuse("a way only taken when no lane asks");
            }
            let c = out.now(g, own.unwrap_or(c));
            for (way, held) in [(yes, true), (no, false)] {
                if way != b {
                    quiet(seen, ways, own, way, b)?;
                    if own.is_none() {
                        let on = if held { c } else { g.not(c) };
                        narrow(seen, ways, g, on, way, b);
                    }
                }
            }
            for phi in live {
                let [a, z] = [k, j].map(|k| f.args(phi)[k]);
                let (a, z) = (out.now(g, a), out.now(g, z));
                let mut made = a;
                if a != z {
                    let (mut told, mut untold) = (learned(g, c, true), learned(g, c, false));
                    let (inner, outer) = (told.here(g, a), untold.here(g, z));
                    if own.is_some() {
                        let other = untold.here(g, a);
                        if other != outer && !g.undefined(other) && !g.undefined(outer) {
                            return refuse("a value other lanes of the wave can change");
                        }
                    }
                    let inner = if g.undefined(inner) { a } else { inner };
                    made = g.select(c, inner, outer);
                }
                out.from.insert(phi, made);
            }
        }
        swap_values(g, &out.from);
        Ok(())
    }

    pub fn now(&self, g: &mut Func, v: V) -> V {
        Swap::new(&self.from).map(g, v)
    }

    pub fn all(&self, g: &mut Func, list: &[V]) -> Vec<V> {
        list.iter().map(|&v| self.now(g, v)).collect()
    }
}

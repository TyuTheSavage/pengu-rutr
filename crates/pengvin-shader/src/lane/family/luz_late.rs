use std::collections::BTreeMap;
use crate::lane::maps::{HashMap, HashSet};

use super::super::flow::{split, swap_uses};
use super::super::ir::*;
use super::super::{Refused, refuse};
use super::corpo_ways::{Ways, fails, holds};
use super::{Idiom, Seen, Site};
use crate::spirv::ShaderOptions;

const MOST_STEPS: usize = 192;
const MOST_TERMS: usize = 6;
const MOST_LITERALS: usize = 3;
const LAST: usize = usize::MAX;

pub(super) struct Late;

pub(super) type Term = Vec<(V, bool)>;
pub(super) type Spot = (At, usize);

pub(super) fn beside(op: Op) -> bool {
    match op {
        Op::QueryLod(_) => true,
        Op::Sample(how) => how.gather.is_none() && matches!(how.lod, Lod::Implicit | Lod::Bias),
        op => op.lanes(),
    }
}

pub(super) fn toward(seen: &Seen, from: At, to: At) -> Term {
    let f = seen.f;
    let (mut at, mut out) = (to, Term::new());
    while at != from && at != 0 {
        if let [only] = f.blocks[at as usize].preds[..]
            && let End::If(c, yes, no) = f.blocks[only as usize].end
            && yes != no
        {
            out.push((c, yes == at));
        }
        at = seen.graph.idom[at as usize];
    }
    out
}

fn heavy(op: Op) -> bool {
    match op {
        _ if beside(op) => false,
        Op::Sample(_) | Op::Fetch { .. } => true,
        Op::Typed { coherent, .. } | Op::ImageRead { coherent, .. } => !coherent,
        Op::Memory { coherent, dwords, .. } => !coherent && dwords > 1,
        _ => false,
    }
}

pub(super) fn places(seen: &Seen, ways: &Ways, v: V) -> Option<Vec<(Spot, Term)>> {
    let f = seen.f;
    let mut out = Vec::new();
    let mut met: HashSet<(V, Term)> = HashSet::default();
    let mut stack = vec![(v, Term::new())];
    while let Some((v, term)) = stack.pop() {
        if met.len() > MOST_STEPS {
            return None;
        }
        if !met.insert((v, term.clone())) {
            continue;
        }
        let uses = seen.uses(v);
        out.extend(uses.ends.iter().map(|&b| ((b, LAST), term.clone())));
        for &u in &uses.values {
            let inst = &f.insts[u.0 as usize];
            if beside(inst.op) {
                return None;
            }
            if inst.op == Op::Phi {
                let from = f.blocks[inst.home as usize].preds.iter().zip(&inst.args);
                out.extend(from.filter(|&(&p, &a)| a == v && seen.graph.reached(p)).map(|(&p, _)| ((p, LAST), term.clone())));
            } else if inst.home != NOWHERE {
                out.push((ways.spot(u), term.clone()));
            } else {
                let mut next = term.clone();
                let literal = match inst.op {
                    Op::Select if inst.args[0] != v && inst.args[1] != inst.args[2] => Some((inst.args[0], inst.args[1] == v)),
                    Op::BAnd | Op::BOr if inst.args[0] != inst.args[1] => {
                        Some((inst.args[usize::from(inst.args[0] == v)], inst.op == Op::BAnd))
                    }
                    _ => None,
                };
                next.extend(literal.filter(|literal| !term.contains(literal)));
                stack.push((u, next));
            }
        }
    }
    Some(out)
}

fn leans(f: &Func, v: V, on: V) -> bool {
    let mut stack = vec![v];
    let mut met = HashSet::default();
    while let Some(v) = stack.pop() {
        if v == on {
            return true;
        }
        if met.insert(v) && f.insts[v.0 as usize].home == NOWHERE {
            stack.extend(f.args(v).iter().copied());
        }
    }
    false
}

pub(super) fn around(seen: &Seen, b: At) -> Option<At> {
    seen.loops().iter().filter(|l| l.has(b)).max_by_key(|l| l.depth).map(|l| l.header)
}

fn clear(seen: &Seen, ways: &Ways, (a, i): Spot, (b, k): Spot) -> bool {
    let f = seen.f;
    let still = |x: At, from: usize, to: usize| f.blocks[x as usize].body[from..to].iter().all(|&v| !f.op(v).writes());
    if a == b {
        return still(a, i, k);
    }
    still(a, i, f.blocks[a as usize].body.len()) && still(b, 0, k) && ways.between(a, b).into_iter().all(|x| ways.whole(x))
}

fn told(f: &Func, ways: &Ways, at: At, (c, on): (V, bool)) -> Option<bool> {
    let known = ways.known(at);
    let (yes, no) = (holds(f, known, c), fails(f, known, c));
    if yes == no { None } else { Some(yes == on) }
}

pub(super) fn parts(f: &Func, term: Term) -> Term {
    let (mut stack, mut out) = (term, Term::new());
    while let Some((c, on)) = stack.pop() {
        match (f.op(c), on) {
            (Op::BNot, _) => stack.push((f.args(c)[0], !on)),
            (Op::BAnd, true) | (Op::BOr, false) => stack.extend(f.args(c).iter().map(|&a| (a, on))),
            _ => out.push((c, on)),
        }
    }
    out
}

fn cut_down(terms: &mut Vec<Term>) {
    let all = terms.clone();
    terms.retain(|t| !all.iter().any(|o| o != t && o.iter().all(|literal| t.contains(literal))));
    if terms.iter().any(|t| matches!(t[..], [(c, on)] if terms.iter().any(|o| o[..] == [(c, !on)]))) {
        *terms = vec![Term::new()];
    }
}

struct Move {
    to: At,
    soon: usize,
    limit: usize,
    terms: Vec<Term>,
    quick: bool,
}

fn moved(seen: &Seen, ways: &Ways, v: V) -> Option<Move> {
    let f = seen.f;
    if !heavy(f.op(v)) || f.insts[v.0 as usize].guard.is_some() {
        return None;
    }
    let from = ways.spot(v);
    let asked = places(seen, ways, v)?;
    let mut h = asked.iter().map(|place| place.0.0).reduce(|a, b| seen.graph.common(a, b))?;
    if !seen.graph.dominates(from.0, h) {
        return None;
    }
    let nest = around(seen, from.0);
    while h != from.0 && around(seen, h) != nest {
        h = seen.graph.idom[h as usize];
    }
    let last = f.blocks[h as usize].body.len();
    let limit = asked.iter().filter(|place| place.0.0 == h).map(|place| place.0.1).min().unwrap_or(last).min(last);
    let mut terms: Vec<Term> = Vec::new();
    for ((x, _), literals) in &asked {
        let mut term = toward(seen, h, *x);
        term.extend(literals.iter().copied());
        let mut term = parts(f, term);
        term.retain(|&(c, _)| ways.ready(c, (h, limit)) && !leans(f, c, v));
        let known: Vec<Option<bool>> = term.iter().map(|&literal| told(f, ways, h, literal)).collect();
        if known.contains(&Some(false)) {
            continue;
        }
        let mut open: Term = term.into_iter().zip(known).filter(|(_, known)| known.is_none()).map(|(literal, _)| literal).collect();
        open.sort_unstable();
        open.dedup();
        if !terms.contains(&open) {
            terms.push(open);
        }
    }
    if terms.is_empty() {
        return None;
    }
    let early: Vec<Term> = terms
        .iter()
        .map(|term| term.iter().copied().filter(|&(c, _)| ways.ready(c, from)).take(MOST_LITERALS).collect())
        .collect();
    let quick = early.iter().all(|term| !term.is_empty());
    if quick {
        terms = early;
    }
    terms.iter_mut().for_each(|term| term.truncate(MOST_LITERALS));
    terms.sort_unstable();
    terms.dedup();
    cut_down(&mut terms);
    if terms.len() > MOST_TERMS || terms.iter().any(|term| term.is_empty()) {
        if h == from.0 || ways.follows(from.0, h) {
            return None;
        }
        return clear(seen, ways, from, (h, 0)).then(|| Move { to: h, soon: 0, limit: 0, terms: Vec::new(), quick: true });
    }
    if !clear(seen, ways, from, (h, limit)) {
        return None;
    }
    let first = if h == from.0 { from.1 } else { 0 };
    let ready = |k: usize| terms.iter().flatten().all(|&(c, _)| ways.ready(c, (h, k)));
    let soon = (first..limit).find(|&k| ready(k)).unwrap_or(limit);
    Some(Move { to: h, soon, limit, terms, quick })
}

fn together(list: Vec<(Move, V)>) -> Option<(usize, Vec<V>)> {
    let (mut at, mut limit) = (list[0].0.soon, list[0].0.limit);
    let quick = list[0].0.quick;
    let mut reads = Vec::new();
    for (one, v) in list {
        let next = (at.max(one.soon), limit.min(one.limit));
        if next.0 <= next.1 {
            (at, limit) = next;
            reads.push(v);
        }
    }
    (quick || reads.len() > 1).then_some((at, reads))
}

impl Idiom for Late {
    fn name(&self) -> &'static str {
        "a read only where its value counts"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let ways = Ways::of(seen);
        let mut groups: BTreeMap<(At, Vec<Term>), Vec<(Move, V)>> = BTreeMap::new();
        for (_, v) in seen.body() {
            if let Some(one) = moved(seen, &ways, v) {
                groups.entry((one.to, one.terms.clone())).or_default().push((one, v));
            }
        }
        let mut taken: HashSet<At> = HashSet::default();
        let mut out = Vec::new();
        for ((h, terms), list) in groups {
            let Some((at, reads)) = together(list) else { continue };
            let mut own: HashSet<At> = reads.iter().map(|&v| ways.spot(v).0).collect();
            own.insert(h);
            if !own.is_disjoint(&taken) {
                continue;
            }
            taken.extend(own);
            let mut site = Site { entry: h, exit: h, words: vec![at as u32, reads.len() as u32, terms.len() as u32], values: reads };
            for term in terms {
                site.words.push(term.len() as u32);
                for (c, on) in term {
                    site.values.push(c);
                    site.words.push(u32::from(on));
                }
            }
            out.push(site);
        }
        out
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let &[at, count, many, ref rest @ ..] = &site.words[..] else { return refuse("a read with no new place") };
        let (reads, conds) = site.values.split_at(count as usize);
        let (h, mut words, mut conds) = (site.entry, rest.iter().copied(), conds.iter().copied());
        let mut any: Option<V> = None;
        for _ in 0..many {
            let mut all = f.yes(true);
            for _ in 0..words.next().unwrap_or(0) {
                let (Some(c), Some(on)) = (conds.next(), words.next()) else { return refuse("a condition cut short") };
                let c = if on != 0 { c } else { f.not(c) };
                all = f.and(all, c);
            }
            any = Some(any.map_or(all, |any| f.or(any, all)));
        }
        let anchor = f.blocks[h as usize].body[at as usize..].iter().copied().find(|v| !reads.contains(v));
        for &v in reads {
            let home = f.insts[v.0 as usize].home;
            f.blocks[home as usize].body.retain(|&x| x != v);
        }
        let body = &f.blocks[h as usize].body;
        let at = anchor.and_then(|a| body.iter().position(|&x| x == a)).unwrap_or(body.len());
        let Some(on) = any else {
            for (k, &v) in reads.iter().enumerate() {
                f.insts[v.0 as usize].home = h;
                f.blocks[h as usize].body.insert(at + k, v);
            }
            return Ok(());
        };
        let rest = split(f, h, at);
        f.blocks[rest as usize].apart = f.blocks[h as usize].apart.take();
        let then = f.block();
        f.end(h, End::If(on, then, rest));
        f.end(then, End::Jump(rest));
        let mut swaps = HashMap::default();
        let mut fresh = HashSet::default();
        for &v in reads {
            let ty = f.ty(v);
            f.insts[v.0 as usize].home = then;
            f.blocks[then as usize].body.push(v);
            let hole = f.undef(ty);
            let phi = f.phi(rest, ty);
            f.insts[phi.0 as usize].args = Args::from_slice(&[hole, v]);
            swaps.insert(v, phi);
            fresh.insert(phi);
        }
        swap_uses(f, &swaps, |b| b != then, &fresh);
        Ok(())
    }
}

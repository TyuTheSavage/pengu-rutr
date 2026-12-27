use crate::lane::maps::HashSet;

use super::super::flow::split;
use super::super::ir::*;
use super::super::{Refused, refuse};
use super::ceu_copy::closed;
use super::corpo_ways::{Ways, fails, holds};
use super::luz_late::{Term, beside, parts, places, toward};
use super::{Idiom, Seen, Site};
use crate::spirv::{ShaderOptions, ShaderStage};

const MOST_CLIMB: usize = 12;
const MOST_LITERALS: usize = 2;
const LEAST_READS: usize = 3;

pub(super) struct Spare;

struct Plan {
    top: At,
    region: HashSet<At>,
    outs: Vec<V>,
    term: Term,
}

fn nest(seen: &Seen, b: At) -> Vec<At> {
    seen.loops().iter().filter(|l| l.has(b)).map(|l| l.header).collect()
}

fn region(seen: &Seen, ways: &Ways, top: At, join: At) -> Option<HashSet<At>> {
    let f = seen.f;
    if !ways.follows(top, join) || nest(seen, top) != nest(seen, join) {
        return None;
    }
    let inside = ways.between(top, join);
    let still = |b: At| {
        let mut body = f.blocks[b as usize].body.iter().filter(|v| seen.live[v.0 as usize]);
        seen.graph.dominates(top, b) && body.all(|&v| !f.op(v).writes() && !beside(f.op(v)))
    };
    (!inside.contains(&join) && inside.iter().all(|&b| still(b))).then_some(inside)
}

fn heavy(seen: &Seen, inside: &HashSet<At>) -> bool {
    let f = seen.f;
    let reads = |b: &At| f.blocks[*b as usize].body.iter().filter(|v| seen.live[v.0 as usize] && f.op(**v).reads()).count();
    seen.loops().iter().any(|l| inside.contains(&l.header)) || inside.iter().map(reads).sum::<usize>() >= LEAST_READS
}

fn asked(seen: &Seen, ways: &Ways, top: At, join: At, inside: &HashSet<At>) -> Option<(Term, Vec<V>)> {
    let f = seen.f;
    let last = f.blocks[top as usize].body.len();
    let mut values: Vec<V> = f.blocks[join as usize].phis.clone();
    for &b in inside {
        let block = &f.blocks[b as usize];
        values.extend(block.phis.iter().chain(&block.body));
    }
    values.retain(|v| seen.live[v.0 as usize]);
    values.sort_unstable();
    let (mut held, mut outs): (Option<Term>, Vec<V>) = (None, Vec::new());
    for v in values {
        let mut far = false;
        for ((x, _), literals) in places(seen, ways, v)? {
            if inside.contains(&x) {
                continue;
            }
            if !seen.graph.dominates(join, x) {
                return None;
            }
            far = true;
            let mut term = toward(seen, join, x);
            term.extend(literals);
            let term = parts(f, term);
            held = Some(match held {
                None => term.into_iter().filter(|literal| ways.ready(literal.0, (top, last))).collect(),
                Some(held) => held.into_iter().filter(|literal| term.contains(literal)).collect(),
            });
            if held.as_ref().is_some_and(Vec::is_empty) {
                return None;
            }
        }
        if far && f.insts[v.0 as usize].home != join {
            outs.push(v);
        }
    }
    let facts = match f.blocks[top as usize].end {
        End::If(_, yes, no) if yes == join => ways.known(no),
        End::If(_, yes, no) if no == join => ways.known(yes),
        _ => ways.known(top),
    };
    let mut term = held?;
    term.sort_unstable();
    term.dedup();
    let told = |&(c, on): &(V, bool)| if on { holds(f, facts, c) } else { fails(f, facts, c) };
    term.retain(|literal| !told(literal));
    term.truncate(MOST_LITERALS);
    (!term.is_empty()).then_some((term, outs))
}

fn plan(seen: &Seen, ways: &Ways, join: At) -> Option<Plan> {
    let f = seen.f;
    let mut best = None;
    let mut top = join;
    for _ in 0..MOST_CLIMB {
        if top == 0 {
            break;
        }
        top = seen.graph.idom[top as usize];
        let Some(inside) = region(seen, ways, top, join) else { break };
        let Some((term, outs)) = asked(seen, ways, top, join, &inside) else { break };
        let typed = outs.iter().all(|&v| f.ty(v) != Ty::None);
        if typed && heavy(seen, &inside) {
            best = Some(Plan { top, region: inside, outs, term });
        }
    }
    best
}

impl Idiom for Spare {
    fn name(&self) -> &'static str {
        "work passed over where its result does not count"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        if seen.opts.stage != ShaderStage::Compute {
            return Vec::new();
        }
        let heads: HashSet<At> = seen.loops().iter().map(|l| l.header).collect();
        let ways = Ways::of(seen);
        let join = |b: &At| f.blocks[*b as usize].preds.len() > 1 && !heads.contains(b) && plan(seen, &ways, *b).is_some();
        let found = seen.graph.order.iter().copied().find(join);
        found.map(|exit| Site { exit, ..Site::default() }).into_iter().collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, opts: &ShaderOptions) -> Result<(), Refused> {
        let join = site.exit;
        let plan = {
            let seen = Seen::of(f, opts);
            let ways = Ways::of(&seen);
            plan(&seen, &ways, join)
        };
        let Some(Plan { top, region, outs, term }) = plan else { return refuse("work whose result always counts") };
        closed(f, join, &outs, &region);
        let mut on = f.yes(true);
        for (c, side) in term {
            let c = if side { c } else { f.not(c) };
            on = f.and(on, c);
        }
        let last = f.blocks[top as usize].body.len();
        let rest = split(f, top, last);
        f.blocks[rest as usize].apart = f.blocks[top as usize].apart.take();
        f.end(top, End::If(on, rest, join));
        for p in f.blocks[join as usize].phis.clone() {
            let ty = f.ty(p);
            let hole = f.undef(ty);
            f.insts[p.0 as usize].args.push(hole);
        }
        Ok(())
    }
}

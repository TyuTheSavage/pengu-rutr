use std::collections::BTreeMap;
use crate::lane::maps::HashMap;

use super::super::flow::swap_values;
use super::super::ir::*;
use super::super::pass::Facts;
use super::super::{Refused, refuse};
use super::corpo_ways::{Ways, read_only};
use super::{Idiom, Seen, Site};
use crate::spirv::{ShaderOptions, ShaderStage};

const FEWEST: usize = 8;
const MOST_READS: usize = 256;
const MOST_STEPS: u32 = 2048;
const DEEP: u32 = 24;

pub(super) struct Echoes;

type Pair = (V, V);

struct Match<'a> {
    f: &'a Func,
    steps: u32,
}

impl Match<'_> {
    fn all(&mut self, a: &[V], b: &[V], turned: bool, depth: u32, held: Option<Pair>) -> Option<Option<Pair>> {
        if a.len() != b.len() {
            return None;
        }
        let last = b.len().wrapping_sub(1);
        let other = |k: usize| if turned { b[last - k] } else { b[k] };
        a.iter().enumerate().try_fold(held, |held, (k, &a)| self.same(a, other(k), depth, held))
    }

    fn same(&mut self, a: V, b: V, depth: u32, held: Option<Pair>) -> Option<Option<Pair>> {
        if a == b || held == Some((a, b)) {
            return Some(held);
        }
        if depth == 0 || self.steps == 0 {
            return None;
        }
        self.steps -= 1;
        let f = self.f;
        let (x, y) = (&f.insts[a.0 as usize], &f.insts[b.0 as usize]);
        if x.ty != y.ty {
            return None;
        }
        if x.home == NOWHERE && y.home == NOWHERE && !x.args.is_empty() {
            let mirrored = match (x.op, y.op) {
                (Op::UCmp(c), Op::UCmp(d)) | (Op::SCmp(c), Op::SCmp(d)) => d == c.swapped(),
                (op, other) => op == other && op.commutes() && x.args.len() == 2,
            };
            let straight = x.op == y.op;
            for (tried, turned) in [(straight, false), (mirrored, true)] {
                if tried && let Some(found) = self.all(&x.args, &y.args, turned, depth - 1, held) {
                    return Some(found);
                }
            }
        }
        let given = matches!((x.op, y.op), (Op::Part(_), Op::Part(_)));
        (held.is_none() && given && matches!(x.ty, Ty::U32 | Ty::F32)).then_some(Some((a, b)))
    }
}

fn told_apart(f: &Func, facts: &Facts, (a, b): Pair) -> bool {
    let bare = |mut v: V| {
        while f.op(v) == Op::Bits {
            v = f.args(v)[0];
        }
        v
    };
    facts.iter().any(|(&c, &on)| {
        let apart = match f.op(c) {
            Op::UCmp(Cmp::Eq) => !on,
            Op::UCmp(Cmp::Ne) => on,
            _ => return false,
        };
        let pair = (bare(f.args(c)[0]), bare(f.args(c)[1]));
        apart && (pair == (a, b) || pair == (b, a))
    })
}

fn words(f: &Func, v: V) -> Option<u8> {
    let inst = &f.insts[v.0 as usize];
    let plain = matches!(inst.op, Op::Memory { coherent: false, .. } | Op::Typed { coherent: false, .. });
    match inst.ty {
        Ty::Words(n) | Ty::Floats(n) if plain && inst.home != NOWHERE => Some(n),
        _ => None,
    }
}

impl Idiom for Echoes {
    fn name(&self) -> &'static str {
        "a place read again only when it moved"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        if seen.opts.stage != ShaderStage::Compute {
            return Vec::new();
        }
        let split = |v: V| seen.uses(v).values.iter().all(|&u| matches!(f.op(u), Op::Part(_)));
        let reads: Vec<V> = seen.body().map(|(_, v)| v).filter(|&v| words(f, v).is_some() && split(v)).collect();
        if reads.len() < 2 * FEWEST || reads.len() > MOST_READS {
            return Vec::new();
        }
        let ways = Ways::of(seen);
        let mut pairs: BTreeMap<Pair, Vec<Pair>> = BTreeMap::new();
        for (k, &later) in reads.iter().enumerate() {
            let own = &f.insts[later.0 as usize];
            let facts = ways.at(later);
            let mut met: Vec<Pair> = Vec::new();
            for &first in reads[..k].iter().rev() {
                let old = &f.insts[first.0 as usize];
                if old.op != own.op || old.ty != own.ty || old.guard.is_some() && old.guard != own.guard {
                    continue;
                }
                if old.home != own.home && !seen.graph.dominates(old.home, own.home) {
                    continue;
                }
                let mut tried = Match { f, steps: MOST_STEPS };
                let Some(Some(pair)) = tried.all(&old.args, &own.args, false, DEEP, None) else { continue };
                if met.contains(&pair) || told_apart(f, &facts, pair) {
                    continue;
                }
                let base = if f.op(own.args[0]) == Op::Add64 { f.args(own.args[0])[0] } else { own.args[0] };
                if read_only(f, seen.opts, base) || ways.calm(first, later) {
                    met.push(pair);
                    pairs.entry(pair).or_default().push((later, first));
                }
            }
        }
        let best = pairs.into_iter().filter(|(_, list)| list.len() >= FEWEST).max_by_key(|(_, list)| list.len());
        best.map(|((a, b), list)| {
            let mut values = vec![a, b];
            values.extend(list.into_iter().flat_map(|(later, first)| [later, first]));
            Site { values, ..Site::default() }
        })
        .into_iter()
        .collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let &[a, b, ref list @ ..] = &site.values[..] else { return refuse("two places with no names") };
        let (a, b) = (f.cast(a, Ty::U32), f.cast(b, Ty::U32));
        let still = f.b(Op::UCmp(Cmp::Eq), &[a, b]);
        let moved = f.not(still);
        let mut swaps = HashMap::default();
        for pair in list.chunks_exact(2) {
            let (later, first) = (pair[0], pair[1]);
            let Some(count) = words(f, later) else { return refuse("a place no longer read") };
            for k in 0..count {
                let (old, new) = (f.part(first, k), f.part(later, k));
                swaps.insert(new, f.select(still, old, new));
            }
            if matches!(f.op(later), Op::Memory { .. }) {
                let inside = f.args(later)[1];
                f.insts[later.0 as usize].args[1] = f.and(inside, moved);
            } else {
                let on = f.insts[later.0 as usize].guard.map_or(moved, |guard| f.and(guard, moved));
                f.only_where(later, Some(on));
            }
        }
        swap_values(f, &swaps);
        Ok(())
    }
}

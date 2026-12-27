use std::collections::BTreeMap;
use crate::lane::maps::HashMap;

use super::super::flow::swap_values;
use super::super::ir::*;
use super::super::pass::{Among, Facts};
use super::super::{Refused, refuse};
use super::ceu_copy::{Lift, Pairs, brought, like, parts_of, still, threaded};
use super::corpo_ways::Ways;
use super::fios_tries::mapped;
use super::luz_late::beside;
use super::{Idiom, Seen, Site};
use crate::spirv::{ShaderOptions, ShaderStage};

const MOST_STEPS: usize = 256;
const MOST_READS: usize = 64;
const FEWEST: usize = 2;

pub(super) struct Same;

struct Look<'s, 'a> {
    seen: &'s Seen<'a>,
    ways: &'s Ways<'s>,
}

impl Look<'_, '_> {
    fn number(&self, v: V) -> bool {
        let f = self.seen.f;
        let part = matches!(f.op(v), Op::Part(_)) && f.op(f.args(v)[0]).fixed_read();
        part && self.seen.even(v, Among::Group)
    }

    fn told(&self, first: &Facts, second: &Facts, pair: (V, V)) -> bool {
        let f = self.seen.f;
        first.iter().filter(|(c, on)| second.get(*c) != Some(*on)).all(|(&c, &on)| {
            second.iter().filter(|other| *other.1 == on).any(|(&d, _)| {
                let (mut pairs, mut steps): (Pairs, usize) = (vec![pair], MOST_STEPS);
                like(f, c, d, &|_: V, _: V| false, &mut pairs, &mut steps)
            })
        })
    }

    fn twin(&self, first: V, second: V) -> Option<(V, V)> {
        let f = self.seen.f;
        let ((a, i), (b, k)) = (self.ways.spot(first), self.ways.spot(second));
        let order = |b: At| self.seen.graph.number[b as usize];
        if f.op(first) != f.op(second) || order(a) > order(b) || a == b && i >= k {
            return None;
        }
        let mut pairs = Pairs::new();
        let mut steps = MOST_STEPS;
        let loose = |a: V, b: V| f.ty(a) == f.ty(b) && self.number(a) && self.number(b);
        let kin = f.args(first).iter().zip(f.args(second)).all(|(&a, &b)| like(f, a, b, &loose, &mut pairs, &mut steps));
        pairs.sort_unstable();
        pairs.dedup();
        let &[pair] = &pairs[..] else { return None };
        let nested = self.seen.loops().iter().any(|l| l.has(a) || l.has(b));
        let fits = kin && !nested && still(self.seen, self.ways, (a, i), (b, k)) && self.told(&self.ways.at(first), &self.ways.at(second), pair);
        fits.then_some(pair)
    }
}

impl Idiom for Same {
    fn name(&self) -> &'static str {
        "reads that fall together when two numbers agree"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        if seen.opts.stage != ShaderStage::Compute {
            return Vec::new();
        }
        let whole = |v: V| {
            let uses = seen.uses(v);
            uses.ends.is_empty() && uses.values.iter().all(|&u| matches!(f.op(u), Op::Part(_)))
        };
        let texture = |v: V| matches!(f.op(v), Op::Sample(_) | Op::Fetch { .. }) && !beside(f.op(v)) && f.insts[v.0 as usize].guard.is_none() && whole(v);
        let list: Vec<V> = seen.body().map(|(_, v)| v).filter(|&v| texture(v)).take(MOST_READS).collect();
        if list.len() <= FEWEST {
            return Vec::new();
        }
        let ways = Ways::of(seen);
        let look = Look { seen, ways: &ways };
        let mut found: BTreeMap<(V, V), Vec<(V, V)>> = BTreeMap::new();
        for (k, &second) in list.iter().enumerate() {
            if let Some((first, pair)) = list[..k].iter().find_map(|&first| look.twin(first, second).map(|pair| (first, pair))) {
                found.entry(pair).or_default().push((first, second));
            }
        }
        let mut out = Vec::new();
        for ((a, b), twins) in found.into_iter().filter(|(_, twins)| twins.len() >= FEWEST) {
            let top = twins.iter().map(|&(_, second)| ways.spot(second).0).reduce(|a, b| seen.graph.common(a, b)).unwrap_or(0);
            let top = seen.graph.idom[top as usize];
            let mut lift = Lift::of(seen, &ways, top);
            if !lift.can(a) || !lift.can(b) || !lift.reads.iter().all(|&r| f.op(r).fixed_read()) {
                continue;
            }
            let mut site = Site { entry: top, values: vec![a, b], words: vec![lift.reads.len() as u32], ..Site::default() };
            site.values.extend(lift.reads);
            site.values.extend(twins.into_iter().flat_map(|(first, second)| [first, second]));
            out.push(site);
        }
        out
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let (&[a, b, ref rest @ ..], &[count]) = (&site.values[..], &site.words[..]) else { return refuse("two reads of nothing") };
        if rest.len() < count as usize {
            return refuse("two reads of nothing");
        }
        let (reads, twins) = rest.split_at(count as usize);
        let map = brought(f, site.entry, reads);
        let (a, b) = (mapped(f, &map, a), mapped(f, &map, b));
        let (a, b) = (f.cast(a, Ty::U32), f.cast(b, Ty::U32));
        let same = f.b(Op::UCmp(Cmp::Eq), &[a, b]);
        let other = f.not(same);
        let mut swaps = HashMap::default();
        for twin in twins.chunks_exact(2) {
            let (first, second) = (twin[0], twin[1]);
            let (from, to) = (f.insts[first.0 as usize].home, f.insts[second.0 as usize].home);
            let ty = f.ty(first);
            let hole = f.undef(ty);
            let known = if from == to { first } else { threaded(f, &HashMap::from_iter([(from, first)]), hole, to)? };
            for (n, old) in parts_of(f, second) {
                let held = f.part(known, n);
                swaps.insert(old, f.select(same, held, old));
            }
            f.only_where(second, Some(other));
        }
        swap_values(f, &swaps);
        Ok(())
    }
}

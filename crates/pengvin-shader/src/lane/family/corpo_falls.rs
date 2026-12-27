use crate::lane::maps::HashMap;

use super::super::flow::swap_values;
use super::super::ir::*;
use super::super::pass::{Facts, learn};
use super::super::{Refused, refuse};
use super::corpo_ways::Ways;
use super::{Idiom, Seen, Site, Turns};
use crate::spirv::{ShaderOptions, ShaderStage};

pub(super) struct Falls;

fn bare(f: &Func, mut v: V) -> V {
    while f.op(v) == Op::Bits {
        v = f.args(v)[0];
    }
    v
}

fn own_turn(f: &Func, facts: &Facts, first: V, own: V) -> bool {
    facts.iter().any(|(&c, &on)| {
        let same = match f.op(c) {
            Op::UCmp(Cmp::Eq) => on,
            Op::UCmp(Cmp::Ne) => !on,
            _ => false,
        };
        same && {
            let pair = [f.args(c)[0], f.args(c)[1]].map(|v| bare(f, v));
            pair == [first, own] || pair == [own, first]
        }
    })
}

fn fall(seen: &Seen, ways: &Ways, turns: &Turns) -> Option<Site> {
    let f = seen.f;
    let live = |v: &&V| seen.live[v.0 as usize];
    if turns.before.is_none() || turns.exits.is_empty() || f.blocks[turns.header as usize].phis.iter().any(|v| live(&v)) {
        return None;
    }
    let mut first = None;
    for &b in &turns.blocks {
        for &v in f.blocks[b as usize].body.iter().filter(live) {
            match f.op(v) {
                Op::First if first.is_none() && f.insts[v.0 as usize].guard.is_none() => first = Some(v),
                Op::Memory { coherent: false, .. } | Op::Title { .. } => {}
                _ => return None,
            }
        }
    }
    let first = first?;
    let own = bare(f, f.args(first)[0]);
    let leaves = |&(b, out): &(At, At)| {
        let mut facts = ways.known(b).clone();
        if let End::If(c, yes, no) = f.blocks[b as usize].end
            && yes != no
        {
            learn(f, &mut facts, c, yes == out);
        }
        own_turn(f, &facts, first, own)
    };
    (turns.holds(seen, own) && turns.exits.iter().all(leaves)).then(|| Site {
        entry: turns.header,
        values: vec![first],
        ..Site::default()
    })
}

impl Idiom for Falls {
    fn name(&self) -> &'static str {
        "a buffer each lane picks for itself"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        if seen.opts.stage != ShaderStage::Compute || !seen.body().any(|(_, v)| seen.f.op(v) == Op::First) {
            return Vec::new();
        }
        let ways = Ways::of(seen);
        seen.loops().iter().filter_map(|turns| fall(seen, &ways, turns)).collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let &[first] = &site.values[..] else { return refuse("a pick with nobody picked") };
        let (home, ty) = (f.insts[first.0 as usize].home, f.ty(first));
        let own = f.args(first)[0];
        let own = f.cast(own, ty);
        f.blocks[home as usize].body.retain(|&v| v != first);
        swap_values(f, &HashMap::from_iter([(first, own)]));
        Ok(())
    }
}

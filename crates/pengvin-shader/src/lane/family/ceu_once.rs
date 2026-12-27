use std::collections::BTreeMap;

use super::super::ir::*;
use super::super::pass::Among;
use super::super::{Refused, refuse};
use super::{Idiom, Seen, Site, Turns};
use crate::spirv::{ShaderOptions, ShaderStage};

pub(super) struct Once;

fn texel(f: &Func, v: V) -> bool {
    match f.op(v) {
        Op::Fetch { .. } => true,
        Op::Sample(how) => how.gather.is_none() && matches!(how.lod, Lod::Zero | Lod::Level),
        Op::Memory { coherent: false, .. } => f.constant(f.args(v)[1]).is_none(),
        _ => false,
    }
}

fn quiet(seen: &Seen, l: &Turns) -> bool {
    let f = seen.f;
    let again = l.count.as_ref().and_then(|count| count.turns).is_none_or(|n| n > 1);
    let still = |v: V| !f.op(v).writes() || matches!(f.op(v), Op::StoreShared | Op::SharedAtomic(_));
    again
        && l.before.is_some_and(|b| f.blocks[b as usize].end == End::Jump(l.header))
        && l.blocks.iter().all(|&b| f.blocks[b as usize].body.iter().filter(|v| seen.live[v.0 as usize]).all(|&v| still(v)))
}

impl Idiom for Once {
    fn name(&self) -> &'static str {
        "a read every turn makes alike, made before its loop"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        if seen.opts.stage != ShaderStage::Compute || seen.loops().is_empty() || !seen.body().any(|(_, v)| texel(f, v)) {
            return Vec::new();
        }
        let loops: Vec<&Turns> = seen.loops().iter().filter(|l| quiet(seen, l)).collect();
        let mut out: BTreeMap<(At, At), Vec<V>> = BTreeMap::new();
        for (b, v) in seen.body() {
            let inst = &f.insts[v.0 as usize];
            if !texel(f, v) || inst.guard.is_some() || !inst.args.iter().all(|&a| seen.even(a, Among::Wave)) {
                continue;
            }
            let free = |l: &&&Turns| l.has(b) && inst.args.iter().all(|&a| l.holds(seen, a));
            if let Some(l) = loops.iter().filter(free).min_by_key(|l| l.depth) {
                out.entry((l.before.unwrap_or(l.header), l.header)).or_default().push(v);
            }
        }
        out.into_iter().map(|((entry, exit), values)| Site { entry, exit, values, words: Vec::new() }).collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        if f.blocks[site.entry as usize].end != End::Jump(site.exit) {
            return refuse("a loop entered another way");
        }
        for &v in &site.values {
            let home = f.insts[v.0 as usize].home;
            f.blocks[home as usize].body.retain(|&held| held != v);
            f.insts[v.0 as usize].home = site.entry;
            f.blocks[site.entry as usize].body.push(v);
        }
        Ok(())
    }
}

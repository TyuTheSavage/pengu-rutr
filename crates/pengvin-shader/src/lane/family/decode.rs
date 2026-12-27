use crate::lane::maps::{HashMap, HashSet};

use super::super::ir::*;
use super::super::{Refused, refuse};
use super::{Idiom, Place, Seen, Site, Turns};
use crate::spirv::ShaderOptions;

pub(super) struct Decode;

struct Rise<'s, 'a> {
    seen: &'s Seen<'a>,
    turns: &'s Turns,
    lifted: HashSet<V>,
    known: HashMap<V, bool>,
}

impl Rise<'_, '_> {
    fn outside(&mut self, v: V) -> bool {
        if let Some(&known) = self.known.get(&v) {
            return known;
        }
        let f = self.seen.f;
        let inst = &f.insts[v.0 as usize];
        let out = if self.lifted.contains(&v) || !self.turns.has(self.seen.early(v)) {
            true
        } else if inst.home != NOWHERE {
            return false;
        } else {
            inst.args.iter().all(|&a| self.outside(a))
        };
        self.known.insert(v, out);
        out
    }

    fn first_turn(&self, b: At) -> bool {
        let g = &self.seen.graph;
        let passed = |from: At| self.turns.count.as_ref().is_some_and(|c| c.test == from && !c.past && c.turns.is_some_and(|n| n != 0));
        self.turns.exits.iter().all(|&(from, _)| g.dominates(b, from) || passed(from)) && self.turns.once(self.seen, b)
    }
}

fn still(seen: &Seen, turns: &Turns) -> bool {
    let shared = |place: &Place| matches!(place, Place::Shared { .. });
    turns.blocks.iter().all(|&b| {
        let body = &seen.f.blocks[b as usize].body;
        body.iter().filter(|v| seen.live[v.0 as usize]).all(|&v| {
            !seen.f.op(v).writes() || seen.touches().iter().any(|touch| touch.by == v && shared(&touch.place))
        })
    })
}

impl Idiom for Decode {
    fn name(&self) -> &'static str {
        "a read that never changes, taken out of its loop"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        let mut out = Vec::new();
        for turns in seen.loops() {
            let Some(before) = turns.before else { continue };
            if f.blocks[before as usize].end != End::Jump(turns.header) || turns.exits.is_empty() {
                continue;
            }
            let quiet = still(seen, turns);
            let mut rise = Rise { seen, turns, lifted: HashSet::default(), known: HashMap::default() };
            let mut values = Vec::new();
            let first: Vec<At> = turns.blocks.iter().copied().filter(|&b| rise.first_turn(b)).collect();
            for b in first {
                for &v in f.blocks[b as usize].body.iter().filter(|v| seen.live[v.0 as usize]) {
                    let inst = &f.insts[v.0 as usize];
                    let lasting = inst.op.fixed_read() || quiet && matches!(inst.op, Op::Memory { coherent: false, .. });
                    if lasting && inst.guard.is_none() && inst.args.iter().all(|&a| rise.outside(a)) {
                        rise.lifted.insert(v);
                        rise.known.retain(|_, outside| *outside);
                        values.push(v);
                    }
                }
            }
            if !values.is_empty() && !out.iter().any(|site: &Site| turns.has(site.entry) || site.values.iter().any(|v| values.contains(v))) {
                out.push(Site { entry: before, exit: turns.header, values, words: Vec::new() });
            }
        }
        out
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

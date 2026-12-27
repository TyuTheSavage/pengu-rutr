use crate::lane::maps::{HashMap, HashSet};

use super::super::ir::*;
use super::super::{Refused, refuse};
use super::ceu_copy::{Lift, brought, leans, still};
use super::corpo_ways::Ways;
use super::fios_tries::mapped;
use super::luz_late::{beside, toward};
use super::{Idiom, Seen, Site};
use crate::spirv::{ShaderOptions, ShaderStage};

const MOST_LITERALS: usize = 3;
const MOST_AHEAD: usize = 8;

pub(super) struct Early;

struct Place {
    top: At,
    term: Vec<(V, bool)>,
    fixed: Vec<V>,
}

fn texture(op: Op) -> bool {
    !beside(op) && matches!(op, Op::Sample(_) | Op::Fetch { .. })
}

fn nest(seen: &Seen, b: At) -> Vec<At> {
    seen.loops().iter().filter(|l| l.has(b)).map(|l| l.header).collect()
}

fn waits(seen: &Seen, ways: &Ways, top: At, home: At, pending: &HashSet<V>) -> bool {
    let f = seen.f;
    ways.between(top, home).into_iter().any(|x| match f.blocks[x as usize].end {
        End::If(c, yes, no) => yes != no && leans(f, c, pending),
        _ => false,
    })
}

fn place(seen: &Seen, ways: &Ways, v: V, reads: &HashSet<V>) -> Option<Place> {
    let f = seen.f;
    let spot = ways.spot(v);
    let own = nest(seen, spot.0);
    let pending: HashSet<V> = reads.iter().copied().filter(|&x| x != v).collect();
    let (mut best, mut top) = (None, spot.0);
    while top != 0 {
        top = seen.graph.idom[top as usize];
        if nest(seen, top) != own {
            break;
        }
        let mut term = toward(seen, top, spot.0);
        term.sort_unstable();
        term.dedup();
        let mut lift = Lift::of(seen, ways, top);
        let near = term.len() <= MOST_LITERALS && f.args(v).iter().chain(term.iter().map(|(c, _)| c)).all(|&a| lift.can(a));
        if !near || !lift.reads.iter().all(|&r| f.op(r).fixed_read()) {
            break;
        }
        let ahead = f.blocks[top as usize].body.iter().filter(|x| reads.contains(x)).count();
        let end = (top, f.blocks[top as usize].body.len());
        if (1..MOST_AHEAD).contains(&ahead) && still(seen, ways, end, spot) && waits(seen, ways, top, spot.0, &pending) {
            best = Some(Place { top, term, fixed: lift.reads });
        }
    }
    best
}

impl Idiom for Early {
    fn name(&self) -> &'static str {
        "a texture asked for with the ones before it"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        if seen.opts.stage != ShaderStage::Compute {
            return Vec::new();
        }
        let reads: HashSet<V> = seen.body().map(|(_, v)| v).filter(|&v| texture(f.op(v))).collect();
        if reads.len() < 2 {
            return Vec::new();
        }
        let ways = Ways::of(seen);
        let mut added: HashMap<At, usize> = HashMap::default();
        let mut out = Vec::new();
        for (_, v) in seen.body().filter(|(_, v)| reads.contains(v)) {
            if f.insts[v.0 as usize].guard.is_some() {
                continue;
            }
            let Some(place) = place(seen, &ways, v, &reads) else { continue };
            let more = added.entry(place.top).or_default();
            if *more == MOST_AHEAD {
                continue;
            }
            *more += 1;
            let mut site = Site { entry: place.top, values: vec![v], words: vec![place.term.len() as u32], ..Site::default() };
            for (c, on) in place.term {
                site.values.push(c);
                site.words.push(u32::from(on));
            }
            site.values.extend(place.fixed);
            out.push(site);
        }
        out
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let (Some((&v, rest)), Some((&count, sides))) = (site.values.split_first(), site.words.split_first()) else {
            return refuse("a texture nobody asked for");
        };
        if rest.len() < count as usize || sides.len() != count as usize {
            return refuse("a condition cut short");
        }
        let (conds, fixed) = rest.split_at(count as usize);
        let map = brought(f, site.entry, fixed);
        let mut all: Option<V> = None;
        for (&c, &on) in conds.iter().zip(sides) {
            let c = mapped(f, &map, c);
            let c = if on != 0 { c } else { f.not(c) };
            all = Some(all.map_or(c, |all| f.and(all, c)));
        }
        let args = f.insts[v.0 as usize].args.clone();
        let args: Args = args.iter().map(|&a| mapped(f, &map, a)).collect();
        let home = f.insts[v.0 as usize].home;
        f.blocks[home as usize].body.retain(|&held| held != v);
        f.insts[v.0 as usize].args = args;
        f.insts[v.0 as usize].home = site.entry;
        f.blocks[site.entry as usize].body.push(v);
        f.only_where(v, all);
        Ok(())
    }
}

use crate::lane::maps::{HashMap, HashSet};

use super::super::ir::*;
use super::super::{Refused, refuse};
use super::corpo_ways::Ways;
use super::{Idiom, Seen, Site};
use crate::spirv::{ShaderOptions, ShaderStage};

pub(super) struct Twins;

struct Pair {
    joins: (At, At),
    blocks: Vec<(At, At)>,
}

fn free(op: Op) -> bool {
    op.fixed_read()
        || matches!(op, Op::Memory { coherent: false, .. } | Op::Typed { coherent: false, .. } | Op::Fetch { .. } | Op::ImageRead { coherent: false, .. })
}

fn pair(seen: &Seen, a: At, b: At) -> Option<Pair> {
    let f = seen.f;
    let joins = (seen.after(a), seen.after(b));
    if joins.0.max(joins.1) as usize >= f.blocks.len() {
        return None;
    }
    let mut twin: HashMap<At, At> = HashMap::from_iter([(a, b)]);
    let mut back: HashMap<At, At> = HashMap::from_iter([(b, a)]);
    let mut blocks = Vec::new();
    let mut stack = vec![(a, b)];
    while let Some((x, y)) = stack.pop() {
        let ways = match (f.blocks[x as usize].end, f.blocks[y as usize].end) {
            (End::Jump(x), End::Jump(y)) => vec![(x, y)],
            (End::If(c, x, y), End::If(d, z, w)) if c == d && x != y && z != w => vec![(x, z), (y, w)],
            _ => return None,
        };
        for (x, y) in ways {
            if x == joins.0 || y == joins.1 {
                if (x, y) != joins {
                    return None;
                }
                continue;
            }
            match (twin.get(&x), back.get(&y)) {
                (Some(&held), Some(&own)) if held == y && own == x => continue,
                (None, None) => {}
                _ => return None,
            }
            twin.insert(x, y);
            back.insert(y, x);
            blocks.push((x, y));
            stack.push((x, y));
        }
    }
    let number = |b: At| seen.graph.number[b as usize];
    for &(x, y) in blocks.iter().chain([&joins]) {
        let (first, second) = (&f.blocks[x as usize].preds, &f.blocks[y as usize].preds);
        let matched = |p: &At| twin.get(p).is_some_and(|q| second.contains(q)) && number(*p) < number(x);
        if first.len() != second.len() || !first.iter().all(matched) || !second.iter().all(|q| back.contains_key(q)) {
            return None;
        }
    }
    Some(Pair { joins, blocks })
}

fn alike(f: &Func, blocks: &[(At, At)]) -> bool {
    let mut reads = 0;
    for &(x, y) in blocks {
        let (first, second) = (&f.blocks[x as usize].body, &f.blocks[y as usize].body);
        if first.len() != second.len() || first.iter().zip(second).any(|(&v, &w)| f.op(v) != f.op(w) || !free(f.op(w))) {
            return false;
        }
        reads += second.iter().filter(|&&v| matches!(f.op(v), Op::Memory { .. })).count();
    }
    reads != 0
}

struct Lift<'s, 'a> {
    seen: &'s Seen<'a>,
    ways: &'s Ways<'s>,
    head: At,
    inside: HashSet<At>,
    met: HashSet<V>,
    moved: Vec<V>,
}

impl Lift<'_, '_> {
    fn takes(&mut self, v: V) -> bool {
        let f = self.seen.f;
        let mut stack = vec![v];
        while let Some(v) = stack.pop() {
            if !self.met.insert(v) {
                continue;
            }
            let inst = &f.insts[v.0 as usize];
            if inst.home == NOWHERE {
                stack.extend(inst.args.iter().copied());
                continue;
            }
            if self.inside.contains(&inst.home) || self.seen.graph.dominates(inst.home, self.head) {
                continue;
            }
            if inst.op == Op::Phi || !free(inst.op) || !self.ways.beside(self.head, inst.home) {
                return false;
            }
            self.moved.push(v);
            stack.extend(inst.args.iter().chain(&inst.guard).copied());
        }
        true
    }
}

fn joined(seen: &Seen, ways: &Ways, a: At, b: At) -> Option<(Site, HashSet<At>)> {
    let f = seen.f;
    let Pair { joins, blocks } = pair(seen, a, b)?;
    if !alike(f, &blocks) {
        return None;
    }
    let mut span = ways.between(a, joins.1);
    if span.iter().any(|&x| !ways.whole(x)) {
        return None;
    }
    let inside: HashSet<At> = blocks.iter().map(|both| both.1).collect();
    let mut lift = Lift { seen, ways, head: a, inside, met: HashSet::default(), moved: Vec::new() };
    for &(_, y) in &blocks {
        let block = &f.blocks[y as usize];
        for &v in block.phis.iter().chain(&block.body).filter(|v| seen.live[v.0 as usize]) {
            let inst = &f.insts[v.0 as usize];
            if !inst.args.iter().chain(&inst.guard).all(|&a| lift.takes(a)) {
                return None;
            }
        }
    }
    for &p in f.blocks[joins.1 as usize].phis.iter().filter(|p| seen.live[p.0 as usize]) {
        if !f.args(p).iter().all(|&a| lift.takes(a)) {
            return None;
        }
    }
    let mut values = lift.moved;
    values.sort_by_key(|&v| {
        let (home, spot) = ways.spot(v);
        (seen.graph.number[home as usize], spot)
    });
    let mut words = vec![joins.0, joins.1];
    words.extend(blocks.iter().flat_map(|&(x, y)| [x, y]));
    span.extend([a, b, joins.0, joins.1]);
    Some((Site { entry: a, exit: b, values, words }, span))
}

impl Idiom for Twins {
    fn name(&self) -> &'static str {
        "two poses blended together"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        if seen.opts.stage != ShaderStage::Compute {
            return Vec::new();
        }
        let heads: Vec<(At, V)> = seen
            .graph
            .order
            .iter()
            .filter_map(|&b| match f.blocks[b as usize].end {
                End::If(c, yes, no) if yes != no => Some((b, c)),
                _ => None,
            })
            .collect();
        let twice = |(k, head): (usize, &(At, V))| heads[..k].iter().any(|held| held.1 == head.1);
        if !heads.iter().enumerate().any(twice) {
            return Vec::new();
        }
        let ways = Ways::of(seen);
        let mut out = Vec::new();
        let mut taken: HashSet<At> = HashSet::default();
        for (k, &(a, c)) in heads.iter().enumerate() {
            if taken.contains(&a) {
                continue;
            }
            for &(b, _) in heads[k + 1..].iter().filter(|head| head.1 == c) {
                if !taken.contains(&b)
                    && ways.beside(a, b)
                    && let Some((site, span)) = joined(seen, &ways, a, b)
                    && span.is_disjoint(&taken)
                {
                    taken.extend(span);
                    out.push(site);
                    break;
                }
            }
        }
        out
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let &[first, second, ref blocks @ ..] = &site.words[..] else { return refuse("two nests with no blocks") };
        let (a, b) = (site.entry, site.exit);
        let mut twin: HashMap<At, At> = HashMap::from_iter([(a, b)]);
        twin.extend(blocks.chunks_exact(2).map(|both| (both[0], both[1])));
        let all: Vec<(At, At)> = blocks.chunks_exact(2).map(|both| (both[0], both[1])).chain([(first, second)]).collect();
        let mut turned = Vec::with_capacity(all.len());
        for &(x, y) in &all {
            let from = &f.blocks[y as usize].preds;
            let place = |p: &At| twin.get(p).and_then(|q| from.iter().position(|held| held == q));
            let places: Option<Vec<usize>> = f.blocks[x as usize].preds.iter().map(place).collect();
            let Some(places) = places else { return refuse("two nests entered in different ways") };
            turned.push(places);
        }
        for &v in &site.values {
            let home = f.insts[v.0 as usize].home;
            f.blocks[home as usize].body.retain(|&x| x != v);
            f.insts[v.0 as usize].home = a;
            f.blocks[a as usize].body.push(v);
        }
        for (&(x, y), places) in all.iter().zip(turned) {
            for p in std::mem::take(&mut f.blocks[y as usize].phis) {
                let args: Args = places.iter().map(|&k| f.args(p)[k]).collect();
                let inst = &mut f.insts[p.0 as usize];
                (inst.args, inst.home) = (args, x);
                f.blocks[x as usize].phis.push(p);
            }
            if (x, y) == (first, second) {
                continue;
            }
            for v in std::mem::take(&mut f.blocks[y as usize].body) {
                f.insts[v.0 as usize].home = x;
                f.blocks[x as usize].body.push(v);
            }
            f.blocks[y as usize].end = End::Stop;
            f.blocks[y as usize].preds.clear();
        }
        f.blocks[b as usize].end = End::Jump(second);
        f.blocks[second as usize].preds = vec![b];
        Ok(())
    }
}

use crate::lane::maps::{HashMap, HashSet};

use super::super::flow::{split, swap_values};
use super::super::ir::*;
use super::super::{Refused, refuse};
use super::ceu_copy::{Lift, brought, copied, ends, leans, left_behind, plain, still, turned, within};
use super::corpo_ways::Ways;
use super::fios_tries::mapped;
use super::luz_late::toward;
use super::{Idiom, Seen, Site, Turns};
use crate::spirv::{ShaderOptions, ShaderStage};

const MOST_LITERALS: usize = 8;
const MOST_STEPS: usize = 512;

pub(super) struct Both;

struct Walk<'t> {
    start: V,
    query: u8,
    home: At,
    l: &'t Turns,
    test: At,
    out: At,
}

struct Side {
    early: Vec<(V, bool)>,
    late: Vec<(V, bool)>,
    reads: Vec<V>,
}

struct Plan {
    top: At,
    sides: [Side; 2],
    starts: [V; 2],
    queries: [u8; 2],
    homes: [At; 2],
    headers: [At; 2],
    exits: [(At, At); 2],
    blocks: Vec<At>,
    outs: Vec<(V, V)>,
}

fn query(op: Op) -> Option<u8> {
    match op {
        Op::RayStart { query, .. } | Op::RayStep { query } | Op::RayTake { query } | Op::RayGet { query, .. } => Some(query),
        _ => None,
    }
}

fn asked(op: Op, query: u8) -> Op {
    match op {
        Op::RayStart { own, .. } => Op::RayStart { query, own },
        Op::RayStep { .. } => Op::RayStep { query },
        Op::RayTake { .. } => Op::RayTake { query },
        Op::RayGet { taken, what, .. } => Op::RayGet { query, taken, what },
        op => op,
    }
}

fn walk<'t>(seen: &'t Seen, start: V) -> Option<Walk<'t>> {
    let f = seen.f;
    let (query, home) = (query(f.op(start))?, f.insts[start.0 as usize].home);
    let End::Jump(header) = f.blocks[home as usize].end else { return None };
    let l = seen.loops().iter().find(|l| l.header == header && l.before == Some(home))?;
    let &[(test, out)] = &l.exits[..] else { return None };
    let last = f.blocks[home as usize].body.iter().copied().filter(|v| seen.live[v.0 as usize]).next_back() == Some(start);
    let alone = seen.body().filter(|&(_, v)| matches!(f.op(v), Op::RayStart { query: q, .. } if q == query)).count() == 1;
    let own = |op: Op| match op {
        Op::RayStep { query: q } | Op::RayTake { query: q } | Op::RayGet { query: q, .. } => q == query,
        op => !op.writes() && !op.lanes(),
    };
    let inside = within(seen, l).into_iter().all(|v| own(f.op(v)));
    let outside = seen.body().filter(|&(b, _)| !l.has(b)).all(|(_, v)| match f.op(v) {
        Op::RayStep { query: q } | Op::RayTake { query: q } => q != query,
        Op::RayGet { query: q, taken, .. } => q != query || taken,
        _ => true,
    });
    let plain = f.insts[start.0 as usize].guard.is_none() && f.blocks[out as usize].preds == [test];
    (last && alone && inside && outside && plain && l.latches.len() == 1).then_some(Walk { start, query, home, l, test, out })
}

struct Kin<'s, 'a> {
    seen: &'s Seen<'a>,
    first: &'s Walk<'s>,
    second: &'s Walk<'s>,
    known: HashMap<V, V>,
    steps: usize,
}

impl Kin<'_, '_> {
    fn alike(&mut self, a: V, b: V) -> bool {
        if let Some(&held) = self.known.get(&a) {
            return held == b;
        }
        let f = self.seen.f;
        if a == b && !self.first.l.has(self.seen.early(a)) {
            return true;
        }
        if self.steps == 0 {
            return false;
        }
        self.steps -= 1;
        let (x, y) = (&f.insts[a.0 as usize], &f.insts[b.0 as usize]);
        let floats = x.home == NOWHERE && y.home == NOWHERE;
        let reads = x.op.fixed_read() || matches!(x.op, Op::Memory { coherent: false, .. } | Op::Typed { stored: false, coherent: false });
        let loose = reads && !self.first.l.has(x.home) && !self.second.l.has(y.home) && x.guard == y.guard;
        let kin = x.op == y.op && x.ty == y.ty && x.exact == y.exact && x.args.len() == y.args.len() && !x.args.is_empty();
        let same = kin && (floats || loose) && x.args.iter().zip(&y.args).all(|(&a, &b)| self.alike(a, b));
        if same {
            self.known.insert(a, b);
        }
        same
    }

    fn walks(&mut self) -> bool {
        let (seen, first, second) = (self.seen, self.first, self.second);
        let f = seen.f;
        let (l, m) = (first.l, second.l);
        let starts = f.args(first.start).iter().zip(f.args(second.start)).all(|(&a, &b)| self.alike(a, b));
        if !starts || own_op(f.op(first.start)) != own_op(f.op(second.start)) || l.blocks.len() != m.blocks.len() {
            return false;
        }
        let place: HashMap<At, At> = l.blocks.iter().copied().zip(m.blocks.iter().copied()).collect();
        let (phis, others) = (turned(seen, l), turned(seen, m));
        if phis.len() != others.len() {
            return false;
        }
        for (&p, &q) in phis.iter().zip(&others) {
            let (Some((a, _)), Some((b, _))) = (ends(seen, l, p), ends(seen, m, q)) else { return false };
            if f.ty(p) != f.ty(q) || !self.alike(a, b) {
                return false;
            }
        }
        self.known.extend(phis.iter().copied().zip(others.iter().copied()));
        let live = |b: At, body: bool| {
            let block = &f.blocks[b as usize];
            let list = if body { &block.body } else { &block.phis };
            list.iter().copied().filter(|v| seen.live[v.0 as usize]).collect::<Vec<V>>()
        };
        let mut joins = Vec::new();
        let mut bodies = Vec::new();
        for (&b, &c) in l.blocks.iter().zip(&m.blocks) {
            if b != l.header {
                joins.push((b, live(b, false), c, live(c, false)));
            }
            bodies.push((b, live(b, true), c, live(c, true)));
        }
        for (_, a, _, b) in joins.iter().chain(&bodies) {
            if a.len() != b.len() {
                return false;
            }
        }
        for (_, a, _, b) in &joins {
            self.known.extend(a.iter().copied().zip(b.iter().copied()));
        }
        for (b, own, c, far) in &bodies {
            for (&v, &w) in own.iter().zip(far) {
                let (x, y) = (&f.insts[v.0 as usize], &f.insts[w.0 as usize]);
                let args = x.args.len() == y.args.len() && x.args.iter().zip(&y.args).all(|(&a, &b)| self.alike(a, b));
                let guard = match (x.guard, y.guard) {
                    (None, None) => true,
                    (Some(a), Some(b)) => self.alike(a, b),
                    _ => false,
                };
                if own_op(x.op) != own_op(y.op) || x.ty != y.ty || !args || !guard {
                    return false;
                }
                self.known.insert(v, w);
            }
            let to = |b: At| place.get(&b).copied().or((b == first.out).then_some(second.out));
            let ends = match (f.blocks[*b as usize].end, f.blocks[*c as usize].end) {
                (End::Jump(a), End::Jump(b)) => to(a) == Some(b),
                (End::If(p, a, b), End::If(q, c, d)) => self.alike(p, q) && to(a) == Some(c) && to(b) == Some(d),
                _ => false,
            };
            if !ends {
                return false;
            }
        }
        let latches = phis.iter().zip(&others).all(|(&p, &q)| {
            let (Some((_, a)), Some((_, b))) = (ends(seen, l, p), ends(seen, m, q)) else { return false };
            self.alike(a, b)
        });
        latches
            && joins.iter().all(|(b, own, c, far)| {
                own.iter().zip(far).all(|(&p, &q)| {
                    f.blocks[*b as usize].preds.iter().zip(f.args(p)).all(|(from, &a)| {
                        let at = place.get(from).and_then(|to| f.blocks[*c as usize].preds.iter().position(|p| p == to));
                        at.is_some_and(|k| self.alike(a, f.args(q)[k]))
                    })
                })
            })
    }
}

fn own_op(op: Op) -> Op {
    asked(op, 0)
}

fn led(seen: &Seen, ways: &Ways, top: At, to: At) -> Option<Vec<(V, bool)>> {
    let mut b = to;
    while b != top {
        if b == 0 {
            return None;
        }
        let over = seen.graph.idom[b as usize];
        if seen.f.blocks[b as usize].preds != [over] && !ways.follows(over, b) {
            return None;
        }
        b = over;
    }
    let mut out: Vec<(V, bool)> = toward(seen, top, to).into_iter().map(|(c, on)| plain(seen, c, on)).collect();
    out.sort_unstable();
    out.dedup();
    (out.len() <= MOST_LITERALS).then_some(out)
}

fn side(seen: &Seen, ways: &Ways, top: At, walk: &Walk, more: &[V]) -> Option<Side> {
    let f = seen.f;
    let literals = led(seen, ways, top, walk.home)?;
    let mut lift = Lift::of(seen, ways, top);
    if !literals.iter().map(|literal| literal.0).chain(more.iter().copied()).all(|v| lift.can(v)) {
        return None;
    }
    let loose: HashSet<V> = lift.reads.iter().copied().filter(|&r| !f.op(r).fixed_read()).collect();
    let (late, early) = literals.into_iter().partition(|literal| leans(f, literal.0, &loose));
    Some(Side { early, late, reads: lift.reads })
}

fn bases(seen: &Seen, l: &Turns, held: &HashMap<V, V>) -> Option<Vec<(V, V)>> {
    let f = seen.f;
    let mut stack = left_behind(seen, l);
    let (mut met, mut out) = (HashSet::default(), Vec::new());
    while let Some(v) = stack.pop() {
        if !met.insert(v) || f.constant(v).is_some() || !l.has(seen.early(v)) {
            continue;
        }
        match held.get(&v) {
            Some(&other) => out.push((v, other)),
            None if f.insts[v.0 as usize].home == NOWHERE => stack.extend(f.args(v).iter().copied()),
            None => return None,
        }
    }
    Some(out)
}

fn plan(seen: &Seen, ways: &Ways, first: &Walk, second: &Walk) -> Option<Plan> {
    let f = seen.f;
    let mut kin = Kin { seen, first, second, known: HashMap::default(), steps: MOST_STEPS };
    if !kin.walks() {
        return None;
    }
    let top = seen.graph.common(first.home, second.home);
    let nest = |b: At| seen.loops().iter().filter(|l| l.has(b)).map(|l| l.header).collect::<Vec<At>>();
    if top == first.home || top == second.home || nest(top) != nest(first.home) || nest(top) != nest(second.home) {
        return None;
    }
    let own = within(seen, first.l);
    let last = (top, f.blocks[top as usize].body.len());
    let calm = [first, second].iter().all(|walk| still(seen, ways, last, ways.spot(walk.start)));
    if own.iter().any(|&v| f.op(v) == Op::LoadShared) || own.iter().any(|&v| f.op(v).reads()) && !calm {
        return None;
    }
    let mut needs: Vec<V> = f.args(first.start).to_vec();
    needs.extend(turned(seen, first.l).into_iter().filter_map(|p| ends(seen, first.l, p)).map(|ends| ends.0));
    for &b in &first.l.blocks {
        let block = &f.blocks[b as usize];
        for &v in block.body.iter().filter(|v| seen.live[v.0 as usize]) {
            let inst = &f.insts[v.0 as usize];
            needs.extend(inst.args.iter().chain(&inst.guard).copied());
        }
        if let End::If(c, ..) = block.end {
            needs.push(c);
        }
    }
    let mut outer: Vec<V> = Vec::new();
    let mut met = HashSet::default();
    while let Some(v) = needs.pop() {
        if !met.insert(v) || f.constant(v).is_some() {
            continue;
        }
        if !first.l.has(seen.early(v)) {
            outer.push(v);
        } else if f.insts[v.0 as usize].home == NOWHERE {
            needs.extend(f.args(v).iter().copied());
        }
    }
    let sides = [side(seen, ways, top, first, &outer)?, side(seen, ways, top, second, &[])?];
    let back: HashMap<V, V> = kin.known.iter().map(|(&a, &b)| (b, a)).collect();
    let mut outs: Vec<(V, V)> = bases(seen, first.l, &kin.known)?;
    for (w, v) in bases(seen, second.l, &back)? {
        if !outs.contains(&(v, w)) {
            outs.push((v, w));
        }
    }
    let part = |v: V| f.op(v) != Op::RayStep { query: first.query };
    outs.iter().all(|out| part(out.0)).then(|| Plan {
        top,
        sides,
        starts: [first.start, second.start],
        queries: [first.query, second.query],
        homes: [first.home, second.home],
        headers: [first.l.header, second.l.header],
        exits: [(first.test, first.out), (second.test, second.out)],
        blocks: first.l.blocks.clone(),
        outs,
    })
}

fn found(seen: &Seen, only: Option<(V, V)>) -> Option<(V, V, Plan)> {
    let f = seen.f;
    let starts: Vec<V> = seen.body().map(|(_, v)| v).filter(|&v| matches!(f.op(v), Op::RayStart { .. })).collect();
    if starts.len() < 2 {
        return None;
    }
    let ways = Ways::of(seen);
    let walks: Vec<Walk> = starts.into_iter().filter_map(|start| walk(seen, start)).collect();
    for (k, first) in walks.iter().enumerate() {
        for second in &walks[k + 1..] {
            if only.is_none_or(|only| only == (first.start, second.start))
                && let Some(plan) = plan(seen, &ways, first, second)
            {
                return Some((first.start, second.start, plan));
            }
        }
    }
    None
}

fn all_of(f: &mut Func, map: &HashMap<V, V>, literals: &[(V, bool)]) -> V {
    let mut all = f.yes(true);
    for &(c, on) in literals {
        let c = mapped(f, map, c);
        let c = if on { c } else { f.not(c) };
        all = f.and(all, c);
    }
    all
}

impl Idiom for Both {
    fn name(&self) -> &'static str {
        "one ray for two sides that ask the same"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        if seen.opts.stage != ShaderStage::Compute {
            return Vec::new();
        }
        found(seen, None).map(|(a, b, _)| Site { values: vec![a, b], ..Site::default() }).into_iter().collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, opts: &ShaderOptions) -> Result<(), Refused> {
        let &[a, b] = &site.values[..] else { return refuse("a ray with no twin") };
        let plan = {
            let seen = Seen::of(f, opts);
            found(&seen, Some((a, b)))
        };
        let Some((_, _, plan)) = plan else { return refuse("a ray with no twin") };
        let mut maps = Vec::new();
        let mut any = f.yes(false);
        for side in &plan.sides {
            let map = brought(f, plan.top, &side.reads);
            let early = all_of(f, &map, &side.early);
            for &r in &side.reads {
                if !f.op(r).fixed_read() {
                    let made = map[&r];
                    let guard = f.insts[made.0 as usize].guard.map_or(early, |on| f.and(on, early));
                    f.only_where(made, Some(guard));
                }
            }
            let late = all_of(f, &map, &side.late);
            let on = f.and(early, late);
            any = f.or(any, on);
            maps.push(map);
        }
        let Some(k) = f.blocks[plan.homes[0] as usize].body.iter().position(|&v| v == plan.starts[0]) else { return refuse("a ray that is gone") };
        let begin = split(f, plan.homes[0], k);
        f.end(plan.homes[0], End::Jump(begin));
        let len = f.blocks[plan.top as usize].body.len();
        let rest = split(f, plan.top, len);
        f.blocks[rest as usize].apart = f.blocks[plan.top as usize].apart;
        let land = f.block();
        let mut order = vec![begin];
        order.extend(&plan.blocks);
        let leave = HashMap::from_iter([(plan.exits[0].1, land)]);
        let made = copied(f, &order, &leave, &[], maps.swap_remove(0), |_, _, _| None)?;
        f.end(plan.top, End::If(any, made.blocks[&begin], rest));
        f.end(land, End::Jump(rest));
        let mut swaps = HashMap::default();
        for &(v, w) in &plan.outs {
            let ty = f.ty(v);
            let own = mapped(f, &made.values, v);
            let hole = f.undef(ty);
            let phi = f.phi(rest, ty);
            f.insts[phi.0 as usize].args = f.blocks[rest as usize].preds.iter().map(|&p| if p == land { own } else { hole }).collect();
            swaps.insert(v, phi);
            swaps.insert(w, phi);
        }
        for k in 0..2 {
            let (test, out) = plan.exits[k];
            f.blocks[plan.homes[k] as usize].body.retain(|&v| v != plan.starts[k]);
            f.blocks[plan.homes[k] as usize].end = End::Jump(out);
            let Some(place) = f.blocks[out as usize].preds.iter().position(|&p| p == test) else { return refuse("a ray left another way") };
            f.blocks[out as usize].preds[place] = plan.homes[k];
        }
        let gone: HashSet<At> = plan.headers.into_iter().chain(plan.blocks.iter().copied()).collect();
        for k in 0..f.insts.len() {
            if let Op::RayGet { query, taken: true, what } = f.insts[k].op
                && query == plan.queries[1]
                && !gone.contains(&f.insts[k].home)
            {
                f.insts[k].op = Op::RayGet { query: plan.queries[0], taken: true, what };
            }
        }
        swap_values(f, &swaps);
        Ok(())
    }
}

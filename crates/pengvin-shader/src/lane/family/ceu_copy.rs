use crate::lane::maps::{HashMap, HashSet};

use super::super::flow::swap_uses;
use super::super::graph::Graph;
use super::super::ir::*;
use super::super::pass::Among;
use super::super::{Refused, refuse};
use super::corpo_ways::Ways;
use super::fios_tries::mapped;
use super::{Seen, Sum, Turns, straight};

pub(super) struct Copied {
    pub blocks: HashMap<At, At>,
    pub values: HashMap<V, V>,
}

pub(super) fn leans(f: &Func, v: V, on: &HashSet<V>) -> bool {
    let mut stack = vec![v];
    let mut met = HashSet::default();
    while let Some(v) = stack.pop() {
        if on.contains(&v) {
            return true;
        }
        if met.insert(v) && f.insts[v.0 as usize].home == NOWHERE {
            stack.extend(f.args(v).iter().copied());
        }
    }
    false
}

pub(super) fn escapes(seen: &Seen, l: &Turns) -> bool {
    let f = seen.f;
    let inside = |v: V| f.constant(v).is_none() && l.has(seen.early(v));
    let live = |v: &&V| seen.live[v.0 as usize];
    seen.graph.order.iter().filter(|&&b| !l.has(b)).any(|&b| {
        let block = &f.blocks[b as usize];
        let asked = |v: V| {
            let inst = &f.insts[v.0 as usize];
            inst.args.iter().chain(&inst.guard).any(|&a| inside(a))
        };
        block.body.iter().chain(&block.phis).filter(live).any(|&v| asked(v)) || matches!(block.end, End::If(c, ..) if inside(c))
    })
}

fn apart(f: &Func, at: V) -> bool {
    let at = if f.op(at) == Op::Add64 { f.args(at)[0] } else { at };
    f.op(at) == Op::Join64 && f.args(at).iter().all(|&w| f.constant(w).is_some())
}

pub(super) fn stirs(f: &Func, v: V) -> bool {
    match f.op(v) {
        Op::StoreShared | Op::SharedAtomic(_) | Op::RayStart { .. } | Op::RayStep { .. } | Op::RayTake { .. } => false,
        Op::BufferAtomic(_) => !apart(f, f.args(v)[0]),
        op => op.writes(),
    }
}

pub(super) fn still(seen: &Seen, ways: &Ways, (a, i): (At, usize), (b, k): (At, usize)) -> bool {
    let f = seen.f;
    let quiet = |x: At, from: usize, to: usize| f.blocks[x as usize].body[from..to].iter().all(|&v| !stirs(f, v));
    let last = |x: At| f.blocks[x as usize].body.len();
    if a == b {
        return i <= k && quiet(a, i, k);
    }
    quiet(a, i, last(a)) && quiet(b, 0, k) && ways.between(a, b).into_iter().all(|x| quiet(x, 0, last(x)))
}

pub(super) struct Lift<'s, 'a> {
    seen: &'s Seen<'a>,
    ways: &'s Ways<'s>,
    to: (At, usize),
    known: HashMap<V, bool>,
    pub reads: Vec<V>,
}

impl<'s, 'a> Lift<'s, 'a> {
    pub fn of(seen: &'s Seen<'a>, ways: &'s Ways<'s>, to: At) -> Self {
        let last = seen.f.blocks[to as usize].body.len();
        Self { seen, ways, to: (to, last), known: HashMap::default(), reads: Vec::new() }
    }

    pub fn can(&mut self, v: V) -> bool {
        if let Some(&known) = self.known.get(&v) {
            return known;
        }
        let can = self.tried(v);
        self.known.insert(v, can);
        can
    }

    fn tried(&mut self, v: V) -> bool {
        if self.ways.ready(v, self.to) {
            return true;
        }
        let f = self.seen.f;
        let inst = &f.insts[v.0 as usize];
        if inst.home == NOWHERE {
            return !inst.args.is_empty() && inst.args.iter().all(|&a| self.can(a));
        }
        let loose = matches!(inst.op, Op::Memory { coherent: false, .. } | Op::Typed { stored: false, coherent: false } | Op::Fetch { .. })
            && still(self.seen, self.ways, self.to, self.ways.spot(v));
        if !inst.op.fixed_read() && !loose || !inst.args.iter().chain(&inst.guard).all(|&a| self.can(a)) {
            return false;
        }
        self.reads.push(v);
        true
    }
}

pub(super) fn brought(f: &mut Func, at: At, reads: &[V]) -> HashMap<V, V> {
    let mut map = HashMap::default();
    for &v in reads {
        let inst = f.insts[v.0 as usize].clone();
        let args: Args = inst.args.iter().map(|&a| mapped(f, &map, a)).collect();
        let guard = inst.guard.map(|on| mapped(f, &map, on));
        let made = f.anchor(at, inst.op, inst.ty, &args);
        f.only_where(made, guard);
        f.insts[made.0 as usize].exact = inst.exact;
        map.insert(v, made);
    }
    map
}

pub(super) fn plain(seen: &Seen, c: V, on: bool) -> (V, bool) {
    let f = seen.f;
    let (c, same) = straight(f, c);
    let own = (c, on == same);
    if f.op(c) != Op::Phi {
        return own;
    }
    let home = f.insts[c.0 as usize].home;
    let top = seen.graph.idom[home as usize];
    let End::If(test, yes, no) = f.blocks[top as usize].end else { return own };
    if yes == no || top == home {
        return own;
    }
    let mut told: [Option<bool>; 2] = [None; 2];
    for (&p, &a) in f.blocks[home as usize].preds.iter().zip(f.args(c)) {
        if !seen.graph.reached(p) {
            continue;
        }
        let Some(bits) = f.constant(a) else { return own };
        let arm = if p == top {
            usize::from(yes != home)
        } else if yes != home && seen.graph.dominates(yes, p) {
            0
        } else if no != home && seen.graph.dominates(no, p) {
            1
        } else {
            return own;
        };
        if told[arm].replace(bits != 0).is_some_and(|was| was != (bits != 0)) {
            return own;
        }
    }
    match told {
        [Some(a), Some(b)] if a != b => plain(seen, test, a == own.1),
        _ => own,
    }
}

pub(super) fn copied(
    f: &mut Func,
    order: &[At],
    leave: &HashMap<At, At>,
    enter: &[(At, At, At)],
    mut values: HashMap<V, V>,
    own: impl Fn(&mut Func, V, &[V]) -> Option<V>,
) -> Result<Copied, Refused> {
    let mut blocks = HashMap::default();
    for &b in order {
        let at = f.block();
        f.blocks[at as usize].apart = f.blocks[b as usize].apart;
        blocks.insert(b, at);
    }
    let mut phis = Vec::new();
    for &b in order {
        for p in f.blocks[b as usize].phis.clone() {
            if !values.contains_key(&p) {
                let ty = f.ty(p);
                let made = f.phi(blocks[&b], ty);
                values.insert(p, made);
                phis.push((b, p, made));
            }
        }
    }
    for &b in order {
        for v in f.blocks[b as usize].body.clone() {
            let inst = f.insts[v.0 as usize].clone();
            let args: Args = inst.args.iter().map(|&a| mapped(f, &values, a)).collect();
            let guard = inst.guard.map(|on| mapped(f, &values, on));
            let made = match own(f, v, &args) {
                Some(made) => made,
                None => {
                    let made = f.anchor(blocks[&b], inst.op, inst.ty, &args);
                    f.only_where(made, guard);
                    f.insts[made.0 as usize].exact = inst.exact;
                    made
                }
            };
            values.insert(v, made);
        }
    }
    let to = |b: At| leave.get(&b).or_else(|| blocks.get(&b)).copied().ok_or(Refused("a copy that leaves for nowhere".into()));
    for &b in order {
        let end = match f.blocks[b as usize].end {
            End::Jump(next) => End::Jump(to(next)?),
            End::If(c, yes, no) => {
                let c = mapped(f, &values, c);
                let (yes, no) = (to(yes)?, to(no)?);
                if yes == no { End::Jump(yes) } else { End::If(c, yes, no) }
            }
            _ => return refuse("a copy of the program's end"),
        };
        f.end(blocks[&b], end);
    }
    let mut back: HashMap<At, At> = blocks.iter().map(|(&old, &new)| (new, old)).collect();
    for &(from, was, to) in enter {
        let Some(&at) = blocks.get(&to) else { return refuse("a copy entered at a place it has not") };
        f.end(from, End::Jump(at));
        back.insert(from, was);
    }
    for (b, p, made) in phis {
        let mut args = Args::new();
        for from in f.blocks[blocks[&b] as usize].preds.clone() {
            let place = back.get(&from).and_then(|&was| f.blocks[b as usize].preds.iter().position(|&x| x == was));
            let Some(k) = place else { return refuse("a copy entered another way") };
            let a = f.args(p)[k];
            args.push(mapped(f, &values, a));
        }
        f.insts[made.0 as usize].args = args;
    }
    Ok(Copied { blocks, values })
}

pub(super) fn landed(f: &mut Func, out: At, known: usize, made: &Copied) -> Result<(), Refused> {
    let fresh = f.blocks[out as usize].preds[known..].to_vec();
    for from in fresh {
        let was = made.blocks.iter().find(|(_, new)| **new == from).map(|(&was, _)| was);
        let place = was.and_then(|was| f.blocks[out as usize].preds[..known].iter().position(|&p| p == was));
        let Some(k) = place else { return refuse("a copy that lands from nowhere") };
        for p in f.blocks[out as usize].phis.clone() {
            let a = f.args(p)[k];
            let a = mapped(f, &made.values, a);
            f.insts[p.0 as usize].args.push(a);
        }
    }
    Ok(())
}

pub(super) fn closed(f: &mut Func, out: At, outs: &[V], inside: &HashSet<At>) {
    let (mut swaps, mut fresh) = (HashMap::default(), HashSet::default());
    for &v in outs {
        let ty = f.ty(v);
        let phi = f.phi(out, ty);
        f.insts[phi.0 as usize].args = f.blocks[out as usize].preds.iter().map(|_| v).collect();
        swaps.insert(v, phi);
        fresh.insert(phi);
    }
    swap_uses(f, &swaps, |b| !inside.contains(&b), &fresh);
}

pub(super) fn parts_of(f: &Func, of: V) -> Vec<(u8, V)> {
    let part = |(k, inst): (usize, &Inst)| match inst.op {
        Op::Part(n) if inst.args[0] == of => Some((n, V(k as u32))),
        _ => None,
    };
    f.insts.iter().enumerate().filter_map(part).collect()
}

pub(super) struct Strip<'f> {
    pub f: &'f mut Func,
    home: At,
    at: usize,
}

impl<'f> Strip<'f> {
    pub fn before(f: &'f mut Func, spot: V) -> Result<Self, Refused> {
        let home = f.insts[spot.0 as usize].home;
        let place = f.blocks.get(home as usize).and_then(|b| b.body.iter().position(|&v| v == spot));
        match place {
            Some(at) => Ok(Self { f, home, at }),
            None => refuse("a place that is gone"),
        }
    }

    pub fn past(&mut self) {
        self.at += 1;
    }

    pub fn put(&mut self, op: Op, ty: Ty, args: &[V], guard: Option<V>) -> V {
        let v = self.f.raw(op, ty, Args::from_slice(args), self.home);
        self.f.blocks[self.home as usize].body.insert(self.at, v);
        self.at += 1;
        self.f.only_where(v, guard);
        v
    }

    pub fn climb(&mut self, lane: V, own: V) -> (V, V) {
        let zero = self.f.word(0);
        let (mut before, mut all) = (zero, own);
        for by in [1u8, 2, 4, 8, 16] {
            let far = self.put(Op::LaneXor(by), Ty::U32, &[all], None);
            let bit = self.f.word(by.into());
            let bit = self.f.u(Op::And, &[lane, bit]);
            let high = self.f.b(Op::UCmp(Cmp::Ne), &[bit, zero]);
            let more = self.f.select(high, far, zero);
            before = self.f.u(Op::IAdd, &[before, more]);
            all = self.f.u(Op::IAdd, &[all, far]);
        }
        (before, all)
    }
}

pub(super) fn seats(f: &mut Func) -> (V, V) {
    let index = f.u(Op::Input(Input::Index), &[]);
    let (last, bits) = (f.word(31), f.word(5));
    (f.u(Op::And, &[index, last]), f.u(Op::Shr, &[index, bits]))
}

pub(super) fn threaded(f: &mut Func, set: &HashMap<At, V>, start: V, to: At) -> Result<V, Refused> {
    let g = Graph::of(f);
    let loops = g.loops(f);
    let ty = f.ty(start);
    let mut outs: HashMap<At, V> = HashMap::default();
    for &b in &g.order {
        let own = if b == 0 {
            start
        } else {
            let preds = f.blocks[b as usize].preds.clone();
            let turns = preds.iter().any(|p| g.reached(*p) && !outs.contains_key(p));
            if turns && loops.iter().any(|l| l.header == b && set.keys().any(|&s| l.has(s))) {
                return refuse("a value set inside a loop");
            }
            let mut known: Vec<V> = preds.iter().filter_map(|p| outs.get(p).copied()).collect();
            known.dedup();
            match known[..] {
                [] => start,
                [only] => only,
                _ => {
                    let phi = f.phi(b, ty);
                    let hole = f.undef(ty);
                    let from = |p: &At| outs.get(p).copied().unwrap_or(if g.reached(*p) { phi } else { hole });
                    f.insts[phi.0 as usize].args = preds.iter().map(from).collect();
                    phi
                }
            }
        };
        if b == to {
            return Ok(own);
        }
        outs.insert(b, set.get(&b).copied().unwrap_or(own));
    }
    refuse("a value sent to nowhere")
}

pub(super) fn bypass(f: &mut Func, before: At, header: At, test: At, out: At) -> Result<(), Refused> {
    let Some(k) = f.blocks[out as usize].preds.iter().position(|&p| p == test) else { return refuse("a loop left another way") };
    if !successors(f.blocks[before as usize].end).contains(&header) {
        return refuse("a loop entered another way");
    }
    if f.blocks[out as usize].preds.contains(&before) {
        let open = f.blocks[out as usize].phis.clone();
        let place = f.blocks[out as usize].preds.iter().position(|&p| p == before);
        if open.iter().any(|&p| place.is_none_or(|own| f.args(p)[own] != f.args(p)[k])) {
            return refuse("a loop whose way around ends in another value");
        }
        f.blocks[before as usize].end = End::Jump(out);
        return Ok(());
    }
    super::luz_scans::instead(f, before, header, out);
    f.blocks[out as usize].preds.push(before);
    for p in f.blocks[out as usize].phis.clone() {
        let a = f.args(p)[k];
        f.insts[p.0 as usize].args.push(a);
    }
    Ok(())
}

pub(super) fn ends(seen: &Seen, l: &Turns, phi: V) -> Option<(V, V)> {
    let preds = &seen.f.blocks[l.header as usize].preds;
    let (before, &[latch]) = (l.before?, &l.latches[..]) else { return None };
    let from = |b: At| preds.iter().position(|&p| p == b).map(|k| seen.f.args(phi)[k]);
    Some((from(before)?, from(latch)?))
}

pub(super) fn turned(seen: &Seen, l: &Turns) -> Vec<V> {
    let f = seen.f;
    f.blocks[l.header as usize].phis.iter().copied().filter(|p| seen.live[p.0 as usize]).collect()
}

pub(super) fn within(seen: &Seen, l: &Turns) -> Vec<V> {
    let f = seen.f;
    l.blocks.iter().flat_map(|&b| f.blocks[b as usize].body.iter().copied()).filter(|v| seen.live[v.0 as usize]).collect()
}

pub(super) fn left_behind(seen: &Seen, l: &Turns) -> Vec<V> {
    let f = seen.f;
    let mut stack: Vec<V> = Vec::new();
    for &b in seen.graph.order.iter().filter(|&&b| !l.has(b)) {
        let block = &f.blocks[b as usize];
        for &v in block.body.iter().chain(&block.phis).filter(|v| seen.live[v.0 as usize]) {
            let inst = &f.insts[v.0 as usize];
            stack.extend(inst.args.iter().chain(&inst.guard).copied());
        }
        if let End::If(c, ..) = block.end {
            stack.push(c);
        }
    }
    let mut met = HashSet::default();
    let mut out = Vec::new();
    while let Some(v) = stack.pop() {
        if !met.insert(v) || f.constant(v).is_some() || !l.has(seen.early(v)) {
            continue;
        }
        out.push(v);
    }
    out.sort_unstable();
    out
}

pub(super) fn drawn_from(seen: &Seen, l: &Turns, stops: &[V]) -> bool {
    let f = seen.f;
    let mut stack = left_behind(seen, l);
    let mut met = HashSet::default();
    while let Some(v) = stack.pop() {
        if stops.contains(&v) || !met.insert(v) || f.constant(v).is_some() || !l.has(seen.early(v)) {
            continue;
        }
        if f.insts[v.0 as usize].home != NOWHERE {
            return false;
        }
        stack.extend(f.args(v).iter().copied());
    }
    true
}

pub(super) type Pairs = Vec<(V, V)>;

pub(super) fn like(f: &Func, a: V, b: V, loose: &impl Fn(V, V) -> bool, pairs: &mut Pairs, steps: &mut usize) -> bool {
    if a == b || pairs.contains(&(a, b)) {
        return true;
    }
    if *steps == 0 {
        return false;
    }
    *steps -= 1;
    let (x, y) = (&f.insts[a.0 as usize], &f.insts[b.0 as usize]);
    let kin = x.op == y.op && x.ty == y.ty && x.args.len() == y.args.len() && !x.args.is_empty();
    if kin && x.home == NOWHERE && y.home == NOWHERE {
        let known = pairs.len();
        if x.args.iter().zip(&y.args).all(|(&a, &b)| like(f, a, b, loose, pairs, steps)) {
            return true;
        }
        pairs.truncate(known);
        if x.op.commutes() && x.args.iter().zip(y.args.iter().rev()).all(|(&a, &b)| like(f, a, b, loose, pairs, steps)) {
            return true;
        }
        pairs.truncate(known);
    }
    if loose(a, b) {
        pairs.push((a, b));
        return true;
    }
    false
}

pub(in crate::lane) fn split_sum(seen: &Seen, sum: &Sum) -> (Sum, Sum) {
    let even = |v: V| seen.even(v, Among::Group);
    let (still, moving): (Vec<_>, Vec<_>) = sum.terms.iter().copied().partition(|term| even(term.0));
    (Sum { terms: still, fixed: sum.fixed }, Sum { terms: moving, fixed: 0 })
}

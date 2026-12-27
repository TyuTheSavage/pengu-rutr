use std::cmp::Reverse;
use std::collections::BTreeMap;
use crate::lane::maps::{HashMap, HashSet};
use std::rc::Rc;

use super::super::flow::guard_regions;
use super::super::graph::{Graph, NONE};
use super::super::ir::*;
use super::super::merge::{WHICH, kind, marks, overlap, parted, stitch};
use super::super::pass::{clean, needed, size};
use super::super::{Refused, refuse};
use super::luz_flat::weight;
use super::luz_late::{around, beside};
use super::{Idiom, Seen, Site};
use crate::spirv::{ShaderOptions, ShaderStage};

const MOST_HELD: usize = 8192;
const LEAST_PIECE: usize = 320;
const MOST_PIECES: usize = 48;
const MOST_COPIES: usize = 8;
const MOST_GIVEN: usize = 60_000;
const MOST_TASTE: usize = 64;
const NEAR: usize = 2;
const MOST_TRIES: usize = 3;
const ROUGHLY: usize = 8;
const SURELY: usize = 11;

pub(super) struct Rolls;

#[derive(Clone)]
struct Piece {
    head: At,
    join: At,
    blocks: Vec<At>,
    weight: usize,
    bag: Vec<u64>,
}

#[derive(Default)]
struct Given {
    all: Vec<V>,
    number: HashMap<V, u32>,
}

struct Cut<'a> {
    seen: &'a Seen<'a>,
    inside: HashSet<At>,
    to: Func,
    held: HashMap<V, V>,
    given: &'a mut Given,
}

struct Frame {
    top: At,
    end: At,
    zone: HashSet<At>,
}

struct One {
    head: At,
    join: At,
    blocks: Vec<At>,
    outs: Vec<Option<V>>,
}

struct Plan {
    top: At,
    copies: Vec<One>,
    types: Vec<Ty>,
    given: Vec<V>,
    loose: HashSet<V>,
    whole: Func,
}

struct Graft<'a> {
    m: &'a Func,
    given: &'a [V],
    which: V,
    held: HashMap<V, V>,
}

struct Mend<'a> {
    g: Graph,
    fronts: Vec<Vec<At>>,
    wide: HashMap<At, Rc<HashSet<At>>>,
    loose: &'a HashSet<V>,
    known: HashMap<V, bool>,
    memo: HashMap<(V, At), V>,
    phis: HashMap<(V, At), V>,
    open: Vec<(V, V, At)>,
}

fn given_at(op: Op) -> Option<usize> {
    match op {
        Op::Interp { at, chan, .. } => Some(usize::from(at) | usize::from(chan) << 8),
        _ => None,
    }
}

fn calm(op: Op) -> bool {
    let shared = matches!(op, Op::LoadShared | Op::RayGet { .. });
    let coherent = matches!(op, Op::Memory { coherent: true, .. } | Op::Typed { coherent: true, .. } | Op::ImageRead { coherent: true, .. });
    !shared && !coherent && !beside(op)
}

fn stores(op: Op) -> bool {
    matches!(
        op,
        Op::StoreMemory { .. } | Op::StoreTyped { .. } | Op::ImageWrite { .. } | Op::BufferAtomic(_) | Op::ImageAtomic { .. }
    )
}

impl Given {
    fn leaf(&mut self, to: &mut Func, v: V, ty: Ty) -> V {
        let next = self.all.len() as u32;
        let id = *self.number.entry(v).or_insert(next);
        if id == next {
            self.all.push(v);
        }
        to.pure(Op::Interp { at: id as u8, chan: (id >> 8) as u8, mode: Interp::Flat }, ty, &[])
    }
}

impl Cut<'_> {
    fn outer(&self, v: V) -> bool {
        let home = self.seen.f.insts[v.0 as usize].home;
        home != NOWHERE && !self.inside.contains(&home)
    }

    fn bring(&mut self, v: V) -> Result<V, Refused> {
        let f = self.seen.f;
        let mut stack = vec![v];
        while let Some(&top) = stack.last() {
            if self.held.contains_key(&top) {
                stack.pop();
                continue;
            }
            let inst = &f.insts[top.0 as usize];
            let made = if self.outer(top) || matches!(inst.op, Op::Part(_)) && self.outer(inst.args[0]) {
                self.given.leaf(&mut self.to, top, inst.ty)
            } else if inst.home != NOWHERE {
                return refuse("a copy that reads itself before it is there");
            } else {
                let before = stack.len();
                stack.extend(inst.args.iter().copied().filter(|a| !self.held.contains_key(a)));
                if stack.len() > before {
                    continue;
                }
                let args: Args = inst.args.iter().map(|a| self.held[a]).collect();
                self.to.exact = inst.exact;
                let made = self.to.pure(inst.op, inst.ty, &args);
                self.to.exact = false;
                made
            };
            self.held.insert(top, made);
            stack.pop();
        }
        Ok(self.held[&v])
    }
}

fn piece(seen: &Seen, head: At) -> Option<Piece> {
    let f = seen.f;
    let End::If(_, yes, no) = f.blocks[head as usize].end else { return None };
    let join = seen.after(head);
    if yes == no || join == NONE || join as usize >= f.blocks.len() || join == head {
        return None;
    }
    let mut inside: HashSet<At> = HashSet::default();
    let mut stack = vec![yes, no];
    while let Some(b) = stack.pop() {
        if b == join || !inside.insert(b) {
            continue;
        }
        if b == head || !seen.graph.dominates(head, b) {
            return None;
        }
        let block = &f.blocks[b as usize];
        let fine = |v: &V| !seen.live[v.0 as usize] || calm(f.op(*v)) && !f.op(*v).writes();
        if !block.body.iter().all(fine) {
            return None;
        }
        stack.extend(successors(block.end));
    }
    let mut blocks: Vec<At> = inside.into_iter().collect();
    blocks.sort_unstable_by_key(|&b| seen.graph.number[b as usize]);
    let weight = weight(seen, blocks.iter().copied());
    (weight >= LEAST_PIECE).then_some(Piece { head, join, blocks, weight, bag: Vec::new() })
}

fn cut(seen: &Seen, piece: &Piece, outs: &[(Option<V>, Ty)], given: &mut Given) -> Result<Func, Refused> {
    let f = seen.f;
    let mut from = vec![piece.head];
    from.extend(&piece.blocks);
    from.push(piece.join);
    let place: HashMap<At, At> = from.iter().enumerate().map(|(k, &b)| (b, k as At)).collect();
    let mut to = Func::default();
    to.by_slot = f.by_slot;
    from.iter().for_each(|_| {
        to.block();
    });
    let tail = from.len() as At - 1;
    let mut cut = Cut { seen, inside: piece.blocks.iter().copied().collect(), to, held: HashMap::default(), given };
    let mut phis: Vec<(V, V, At)> = Vec::new();
    for &b in &piece.blocks {
        for &p in f.blocks[b as usize].phis.iter().filter(|p| seen.live[p.0 as usize]) {
            let phi = cut.to.phi(place[&b], f.ty(p));
            cut.held.insert(p, phi);
            phis.push((phi, p, b));
        }
    }
    for &b in &from[..tail as usize] {
        let (at, block) = (place[&b], &f.blocks[b as usize]);
        for &v in block.body.iter().filter(|v| b != piece.head && seen.live[v.0 as usize]) {
            let inst = &f.insts[v.0 as usize];
            let mut args = Args::new();
            for &a in &inst.args {
                args.push(cut.bring(a)?);
            }
            let guard = match inst.guard {
                Some(guard) => Some(cut.bring(guard)?),
                None => None,
            };
            let made = cut.to.anchor(at, inst.op, inst.ty, &args);
            cut.to.only_where(made, guard);
            cut.to.insts[made.0 as usize].exact = inst.exact;
            cut.held.insert(v, made);
        }
        let end = match block.end {
            End::Jump(next) => End::Jump(place[&next]),
            End::If(_, yes, no) if yes == no => End::Jump(place[&yes]),
            End::If(c, yes, no) => End::If(cut.bring(c)?, place[&yes], place[&no]),
            End::Open | End::Stop => return refuse("a copy that ends inside itself"),
        };
        cut.to.end(at, end);
    }
    let mut values = Vec::new();
    for &(q, ty) in outs {
        values.push(match q {
            Some(q) => {
                let phi = cut.to.phi(tail, ty);
                phis.push((phi, q, piece.join));
                phi
            }
            None => cut.to.undef(ty),
        });
    }
    for (phi, old, b) in phis {
        let mut args = Args::new();
        for p in cut.to.blocks[place[&b] as usize].preds.clone() {
            let was = from[p as usize];
            let Some(k) = f.blocks[b as usize].preds.iter().position(|&x| x == was) else { return refuse("a copy entered another way") };
            args.push(cut.bring(f.args(old)[k])?);
        }
        cut.to.insts[phi.0 as usize].args = args;
    }
    for (k, value) in values.into_iter().enumerate() {
        cut.to.anchor(tail, Op::Color { slot: k as u8, index: (k >> 8) as u8, kind: 0 }, Ty::None, &[value]);
    }
    cut.to.end(tail, End::Stop);
    let mut to = cut.to;
    guard_regions(&mut to);
    let mut to = clean(to);
    for block in &mut to.blocks {
        if let End::If(_, yes, no) = block.end
            && yes == no
        {
            block.end = End::Jump(yes);
        }
    }
    Ok(to)
}

fn bag(seen: &Seen, piece: &Piece) -> Vec<u64> {
    let Ok(own) = cut(seen, piece, &[], &mut Given::default()) else { return Vec::new() };
    let g = Graph::of(&own);
    let live = needed(&own, &g.order);
    let marks = marks(&own, &live, NEAR, kind);
    let mut out = Vec::new();
    for &b in &g.order {
        let block = &own.blocks[b as usize];
        out.extend(block.body.iter().filter(|v| live[v.0 as usize]).map(|v| marks[v.0 as usize]));
        if let End::If(c, ..) = block.end {
            out.push(marks[c.0 as usize]);
        }
    }
    out.sort_unstable();
    out
}

fn rough(seen: &Seen, piece: &Piece, marks: &[u64]) -> Vec<u64> {
    let f = seen.f;
    let mut out = Vec::new();
    for &b in &piece.blocks {
        let block = &f.blocks[b as usize];
        out.extend(block.body.iter().filter(|v| seen.live[v.0 as usize]).map(|v| marks[v.0 as usize]));
        if let End::If(c, ..) = block.end {
            out.push(marks[c.0 as usize]);
        }
    }
    out.sort_unstable();
    out
}

fn alike(a: &Piece, b: &Piece, least: usize) -> bool {
    20 * overlap(&a.bag, &b.bag) >= least * a.bag.len().max(b.bag.len()).max(1)
}

fn apart(a: &Piece, b: &Piece) -> bool {
    a.head != b.head && !a.blocks.contains(&b.head) && !b.blocks.contains(&a.head)
}

fn beside_each_other(seen: &Seen, all: &[Piece], first: usize) -> (usize, Vec<usize>) {
    let nest = around(seen, all[first].head);
    let (mut saved, mut list) = (0, vec![first]);
    for j in first + 1..all.len() {
        let fits = list.len() < MOST_COPIES
            && list.iter().all(|&k| apart(&all[k], &all[j]))
            && around(seen, all[j].head) == nest
            && alike(&all[first], &all[j], ROUGHLY);
        if fits {
            saved += all[j].weight;
            list.push(j);
        }
    }
    (saved, list)
}

fn family(seen: &Seen) -> Option<Vec<Piece>> {
    let mut all: Vec<Piece> = seen.graph.order.iter().filter_map(|&b| piece(seen, b)).collect();
    all.sort_by_key(|piece| Reverse(piece.weight));
    all.truncate(MOST_PIECES);
    if all.len() < 2 {
        return None;
    }
    all.sort_by_key(|piece| seen.graph.number[piece.head as usize]);
    let marks = marks(seen.f, &seen.live, NEAR, kind);
    for piece in &mut all {
        piece.bag = rough(seen, piece, &marks);
    }
    let mut groups: Vec<(usize, Vec<usize>)> = (0..all.len()).map(|first| beside_each_other(seen, &all, first)).collect();
    groups.retain(|group| group.1.len() > 1);
    groups.sort_by_key(|group| Reverse(group.0));
    for (_, list) in groups.into_iter().take(MOST_TRIES) {
        let mut own: Vec<Piece> = list.into_iter().map(|k| all[k].clone()).collect();
        for piece in &mut own {
            piece.bag = bag(seen, piece);
        }
        let first = own[0].clone();
        own.retain(|piece| piece.head == first.head || alike(&first, piece, SURELY));
        if own.len() > 1 {
            return Some(own);
        }
    }
    None
}

fn ahead(f: &Func, from: At, end: At) -> HashSet<At> {
    let mut out = HashSet::default();
    let mut stack = vec![from];
    while let Some(b) = stack.pop() {
        if b != end && out.insert(b) {
            stack.extend(successors(f.blocks[b as usize].end));
        }
    }
    out
}

fn frame(seen: &Seen, pieces: &[Piece]) -> Option<Frame> {
    let f = seen.f;
    let chain = |b: At| {
        let mut out = Vec::new();
        let mut at = seen.after(b);
        while (at as usize) < f.blocks.len() {
            out.push(at);
            at = seen.after(at);
        }
        out
    };
    let nest = around(seen, pieces[0].head);
    let mut top = pieces.iter().map(|piece| piece.head).reduce(|a, b| seen.graph.common(a, b))?;
    while around(seen, top) != nest {
        if top == 0 {
            return None;
        }
        top = seen.graph.idom[top as usize];
    }
    let tails: Vec<Vec<At>> = pieces.iter().map(|piece| chain(piece.head)).collect();
    let end = chain(top).into_iter().find(|b| tails.iter().all(|tail| tail.contains(b)))?;
    if around(seen, end) != nest || !seen.graph.dominates(top, end) {
        return None;
    }
    let mut zone = HashSet::default();
    for to in successors(f.blocks[top as usize].end) {
        zone.extend(ahead(f, to, end));
    }
    let steady = |&b: &At| {
        let body = f.blocks[b as usize].body.iter().filter(|v| seen.live[v.0 as usize]);
        b != top && seen.graph.dominates(top, b) && body.map(|&v| f.op(v)).all(|op| calm(op) && (!op.writes() || stores(op)))
    };
    zone.iter().all(steady).then_some(Frame { top, end, zone })
}

fn taste(f: &Func, q: V, marks: &[u64]) -> Vec<u64> {
    let mut out = Vec::new();
    let mut met = HashSet::default();
    let mut stack = vec![q];
    while let Some(v) = stack.pop() {
        if out.len() == MOST_TASTE || !met.insert(v) {
            continue;
        }
        if f.op(v) == Op::Phi {
            stack.extend(f.args(v).iter().copied());
        } else {
            out.push(marks[v.0 as usize]);
        }
    }
    out.sort_unstable();
    out
}

fn answers(seen: &Seen, pieces: &[Piece]) -> (Vec<Ty>, Vec<Vec<Option<V>>>) {
    let f = seen.f;
    let marks = marks(f, &seen.live, NEAR, kind);
    let mut names: Vec<(Ty, Vec<u64>)> = Vec::new();
    let mut all: Vec<Vec<Option<V>>> = Vec::new();
    for piece in pieces {
        let phis = f.blocks[piece.join as usize].phis.iter().copied().filter(|p| seen.live[p.0 as usize]);
        let own: Vec<(V, Vec<u64>)> = phis.map(|q| (q, taste(f, q, &marks))).collect();
        let mut scores = Vec::new();
        for (n, (q, mine)) in own.iter().enumerate() {
            let same = names.iter().enumerate().filter(|(_, name)| name.0 == f.ty(*q));
            scores.extend(same.map(|(k, name)| (Reverse(overlap(mine, &name.1)), n, k)));
        }
        scores.sort_unstable();
        let mut held: Vec<Option<V>> = vec![None; names.len()];
        let mut placed = vec![false; own.len()];
        for (_, n, k) in scores {
            if !placed[n] && held[k].is_none() {
                placed[n] = true;
                held[k] = Some(own[n].0);
            }
        }
        for (n, (q, mine)) in own.into_iter().enumerate() {
            if !placed[n] {
                names.push((f.ty(q), mine));
                held.push(Some(q));
            }
        }
        all.push(held);
    }
    all.iter_mut().for_each(|held| held.resize(names.len(), None));
    (names.into_iter().map(|name| name.0).collect(), all)
}

fn turns_a_table(m: &Func) -> bool {
    let leans = |v: V| {
        let mut stack = vec![v];
        let mut met = HashSet::default();
        while let Some(v) = stack.pop() {
            if m.op(v) == Op::Push(WHICH) {
                return true;
            }
            if met.insert(v) && m.insts[v.0 as usize].home == NOWHERE {
                stack.extend(m.args(v).iter().copied());
            }
        }
        false
    };
    let live = needed(m, &Graph::of(m).order);
    let tables = m.insts.iter().zip(live).filter(|(inst, live)| *live && inst.op.fixed_read());
    tables.into_iter().any(|(inst, _)| inst.args.iter().take(2).any(|&a| leans(a)))
}

fn plan(seen: &Seen, heads: &[At]) -> Result<Plan, Refused> {
    let f = seen.f;
    let pieces: Option<Vec<Piece>> = heads.iter().map(|&b| piece(seen, b)).collect();
    let Some(pieces) = pieces.filter(|pieces| pieces.len() > 1) else { return refuse("copies that are gone") };
    let Some(frame) = frame(seen, &pieces) else { return refuse("copies with no common way") };
    let (types, outs) = answers(seen, &pieces);
    let mut given = Given::default();
    let mut whole: Option<Func> = None;
    let mut before = 0;
    for (n, (piece, outs)) in pieces.iter().zip(&outs).enumerate() {
        let list: Vec<(Option<V>, Ty)> = outs.iter().copied().zip(types.iter().copied()).collect();
        let own = cut(seen, piece, &list, &mut given)?;
        before += size(&own).0;
        whole = Some(match whole {
            None => own,
            Some(held) => stitch(held, own, n)?,
        });
    }
    let Some(whole) = whole.map(parted) else { return refuse("copies of nothing") };
    if 10 * size(&whole).0 > 7 * before || given.all.len() > MOST_GIVEN {
        return refuse("copies that differ too much to run as one");
    }
    if turns_a_table(&whole) {
        return refuse("copies that read tables of their own");
    }
    let inner: HashSet<At> = pieces.iter().flat_map(|piece| piece.blocks.iter().copied()).collect();
    let glue = frame.zone.iter().filter(|&b| !inner.contains(b));
    let loose = glue.flat_map(|&b| f.blocks[b as usize].phis.iter().chain(&f.blocks[b as usize].body)).copied().collect();
    let mut copies = Vec::new();
    for (piece, outs) in pieces.into_iter().zip(outs) {
        copies.push(One { head: piece.head, join: piece.join, blocks: piece.blocks, outs });
    }
    Ok(Plan { top: frame.top, copies, types, given: given.all, loose, whole })
}

impl Graft<'_> {
    fn bring(&mut self, f: &mut Func, v: V) -> Result<V, Refused> {
        let m = self.m;
        let mut stack = vec![v];
        while let Some(&top) = stack.last() {
            if self.held.contains_key(&top) {
                stack.pop();
                continue;
            }
            let inst = &m.insts[top.0 as usize];
            let made = if inst.home != NOWHERE {
                return refuse("copies read before they are there");
            } else if inst.op == Op::Push(WHICH) {
                self.which
            } else if let Some(id) = given_at(inst.op) {
                self.given[id]
            } else {
                let before = stack.len();
                stack.extend(inst.args.iter().copied().filter(|a| !self.held.contains_key(a)));
                if stack.len() > before {
                    continue;
                }
                let args: Args = inst.args.iter().map(|a| self.held[a]).collect();
                let was = std::mem::replace(&mut f.exact, inst.exact);
                let made = f.pure(inst.op, inst.ty, &args);
                f.exact = was;
                made
            };
            self.held.insert(top, made);
            stack.pop();
        }
        Ok(self.held[&v])
    }
}

fn choices(m: &Func) -> Vec<V> {
    let live = needed(m, &Graph::of(m).order);
    let count = m.insts.len();
    let (mut free, mut turns, mut real) = (vec![false; count], vec![false; count], vec![false; count]);
    let mut out = Vec::new();
    for (k, inst) in m.insts.iter().enumerate() {
        let of = || inst.args.iter().map(|a| a.0 as usize);
        free[k] = inst.home == NOWHERE && of().all(|a| free[a]);
        turns[k] = inst.op == Op::Push(WHICH) || of().any(|a| turns[a]);
        real[k] = given_at(inst.op).is_some() || of().any(|a| real[a]);
        let split = matches!(inst.ty, Ty::Words(_) | Ty::Floats(_));
        if live[k] && free[k] && real[k] && !split && inst.op == Op::Select && turns[inst.args[0].0 as usize] {
            out.push(V(k as u32));
        }
    }
    out
}

impl Plan {
    fn apply(self, f: &mut Func) -> Result<(), Refused> {
        let Self { top, copies, types, given, loose, whole: m } = self;
        let (gate, start) = (f.block(), f.block());
        let end = std::mem::replace(&mut f.blocks[top as usize].end, End::Open);
        f.blocks[start as usize].end = end;
        f.blocks[start as usize].apart = f.blocks[top as usize].apart.take();
        for to in successors(end) {
            for p in f.blocks[to as usize].preds.iter_mut().filter(|p| **p == top) {
                *p = start;
            }
        }
        f.end(top, End::Jump(gate));
        let places: Vec<At> = m.blocks.iter().map(|_| f.block()).collect();
        let enter = places[0];
        let state = f.phi(gate, Ty::U32);
        let mut held: BTreeMap<usize, V> = BTreeMap::new();
        let mut targets = vec![start];
        for copy in &copies {
            let head = if copy.head == top { start } else { copy.head };
            for &b in &copy.blocks {
                let block = &mut f.blocks[b as usize];
                block.phis.clear();
                block.body.clear();
                block.preds.clear();
                block.end = End::Open;
            }
            f.blocks[head as usize].end = End::Open;
            f.end(head, End::Jump(enter));
            let land = f.block();
            let preds = f.blocks[copy.join as usize].preds.clone();
            let stay: Vec<usize> = (0..preds.len()).filter(|&k| preds[k] != head && !copy.blocks.contains(&preds[k])).collect();
            for q in f.blocks[copy.join as usize].phis.clone() {
                let mut args: Args = stay.iter().map(|&k| f.args(q)[k]).collect();
                args.push(match copy.outs.iter().position(|&out| out == Some(q)) {
                    Some(k) => *held.entry(k).or_insert_with(|| f.phi(gate, types[k])),
                    None => f.undef(f.ty(q)),
                });
                f.insts[q.0 as usize].args = args;
            }
            f.blocks[copy.join as usize].preds = stay.into_iter().map(|k| preds[k]).collect();
            f.end(land, End::Jump(copy.join));
            targets.push(land);
        }
        let mut at = gate;
        for k in 0..copies.len() {
            let n = f.word(k as u32);
            let here = f.b(Op::UCmp(Cmp::Eq), &[state, n]);
            let next = if k + 1 == copies.len() { targets[k + 1] } else { f.block() };
            f.end(at, End::If(here, targets[k], next));
            at = next;
        }

        let which = f.phi(enter, Ty::U32);
        let mut turns = Args::new();
        for k in 0..copies.len() {
            turns.push(f.word(k as u32));
        }
        f.insts[which.0 as usize].args = turns.clone();
        let mut graft = Graft { m: &m, given: &given, which, held: HashMap::default() };
        let chosen = choices(&m);
        let mut args: Vec<Args> = vec![Args::new(); chosen.len()];
        for &turn in &turns {
            let mut own = Graft { m: &m, given: &given, which: turn, held: HashMap::default() };
            for (args, &v) in args.iter_mut().zip(&chosen) {
                args.push(own.bring(f, v)?);
            }
        }
        for (args, &v) in args.into_iter().zip(&chosen) {
            let phi = f.phi(enter, m.ty(v));
            f.insts[phi.0 as usize].args = args;
            graft.held.insert(v, phi);
        }

        let order = Graph::of(&m).order;
        let mut phis: Vec<(V, V, At)> = Vec::new();
        for &b in &order {
            for &p in &m.blocks[b as usize].phis {
                let phi = f.phi(places[b as usize], m.ty(p));
                graft.held.insert(p, phi);
                phis.push((phi, p, b));
            }
        }
        let mut results: HashMap<usize, V> = HashMap::default();
        let mut last = None;
        for &b in &order {
            let (at, block) = (places[b as usize], &m.blocks[b as usize]);
            for &v in &block.body {
                let inst = &m.insts[v.0 as usize];
                let mut args = Args::new();
                for &a in &inst.args {
                    args.push(graft.bring(f, a)?);
                }
                if let Op::Color { slot, index, .. } = inst.op {
                    let k = usize::from(slot) | usize::from(index) << 8;
                    if results.insert(k, args[0]).is_some() {
                        return refuse("copies that answer in two places");
                    }
                    continue;
                }
                let guard = match inst.guard {
                    Some(guard) => Some(graft.bring(f, guard)?),
                    None => None,
                };
                let made = f.anchor(at, inst.op, inst.ty, &args);
                f.only_where(made, guard);
                f.insts[made.0 as usize].exact = inst.exact;
                graft.held.insert(v, made);
            }
            match block.end {
                End::Jump(to) => f.end(at, End::Jump(places[to as usize])),
                End::If(c, yes, no) => {
                    let c = graft.bring(f, c)?;
                    f.end(at, End::If(c, places[yes as usize], places[no as usize]));
                }
                End::Stop if last.is_none() => last = Some(at),
                End::Stop | End::Open => return refuse("copies that end in two places"),
            }
        }
        for (phi, old, b) in phis {
            let mut args = Args::new();
            for p in f.blocks[places[b as usize] as usize].preds.clone() {
                let was = places.iter().position(|&place| place == p).map(|x| x as At);
                let k = was.and_then(|was| m.blocks[b as usize].preds.iter().position(|&x| x == was));
                let Some(k) = k else { return refuse("copies entered another way") };
                args.push(graft.bring(f, m.args(old)[k])?);
            }
            f.insts[phi.0 as usize].args = args;
        }

        let Some(last) = last else { return refuse("copies that never end") };
        let (zero, one) = (f.word(0), f.word(1));
        let next = f.u(Op::IAdd, &[which, one]);
        f.end(last, End::Jump(gate));
        f.insts[state.0 as usize].args = Args::from_slice(&[zero, next]);
        for (k, reg) in held {
            let Some(&value) = results.get(&k) else { return refuse("copies with an answer missing") };
            let hole = f.undef(types[k]);
            f.insts[reg.0 as usize].args = Args::from_slice(&[hole, value]);
        }
        mend(f, &loose);
        Ok(())
    }
}

impl Mend<'_> {
    fn leans(&mut self, f: &Func, v: V) -> bool {
        let mut stack = vec![v];
        while let Some(&top) = stack.last() {
            if self.known.contains_key(&top) {
                stack.pop();
                continue;
            }
            let inst = &f.insts[top.0 as usize];
            let on = if inst.home != NOWHERE {
                self.loose.contains(&top)
            } else {
                let before = stack.len();
                stack.extend(inst.args.iter().copied().filter(|a| !self.known.contains_key(a)));
                if stack.len() > before {
                    continue;
                }
                inst.args.iter().any(|a| self.known[a])
            };
            self.known.insert(top, on);
            stack.pop();
        }
        self.known[&v]
    }

    fn spot(&self, f: &Func, v: V) -> Option<At> {
        let own = |v: V| self.loose.contains(&v).then(|| f.insts[v.0 as usize].home);
        match f.op(v) {
            Op::Part(_) => own(f.args(v)[0]),
            _ => own(v),
        }
    }

    fn iterated(&mut self, d: At) -> Rc<HashSet<At>> {
        if let Some(all) = self.wide.get(&d) {
            return Rc::clone(all);
        }
        let mut all = HashSet::default();
        let mut stack = vec![d];
        while let Some(b) = stack.pop() {
            for &to in &self.fronts[b as usize] {
                if all.insert(to) {
                    stack.push(to);
                }
            }
        }
        let all = Rc::new(all);
        self.wide.insert(d, Rc::clone(&all));
        all
    }

    fn reach(&mut self, f: &mut Func, v: V, d: At, at: At) -> V {
        let fronts = self.iterated(d);
        let mut z = at;
        while z != d && !fronts.contains(&z) {
            if z == 0 {
                return f.undef(f.ty(v));
            }
            z = self.g.idom[z as usize];
        }
        if z == d {
            return v;
        }
        if let Some(&phi) = self.phis.get(&(v, z)) {
            return phi;
        }
        let phi = f.phi(z, f.ty(v));
        self.phis.insert((v, z), phi);
        self.open.push((phi, v, z));
        phi
    }

    fn at(&mut self, f: &mut Func, v: V, at: At) -> V {
        if !self.leans(f, v) {
            return v;
        }
        let mut stack = vec![v];
        while let Some(&top) = stack.last() {
            if self.memo.contains_key(&(top, at)) {
                stack.pop();
                continue;
            }
            let made = if !self.leans(f, top) {
                top
            } else if let Some(d) = self.spot(f, top) {
                self.reach(f, top, d, at)
            } else {
                let args = Args::from_slice(f.args(top));
                let before = stack.len();
                stack.extend(args.iter().copied().filter(|&a| !self.memo.contains_key(&(a, at))));
                if stack.len() > before {
                    continue;
                }
                let args: Args = args.iter().map(|&a| self.memo[&(a, at)]).collect();
                let (op, ty, exact) = (f.op(top), f.ty(top), f.insts[top.0 as usize].exact);
                let was = std::mem::replace(&mut f.exact, exact);
                let made = f.pure(op, ty, &args);
                f.exact = was;
                made
            };
            self.memo.insert((top, at), made);
            stack.pop();
        }
        self.memo[&(v, at)]
    }
}

fn mend(f: &mut Func, loose: &HashSet<V>) {
    let g = Graph::of(f);
    let mut fronts: Vec<Vec<At>> = vec![Vec::new(); f.blocks.len()];
    for &b in &g.order {
        let preds = &f.blocks[b as usize].preds;
        if preds.len() < 2 {
            continue;
        }
        for &p in preds.iter().filter(|&&p| g.reached(p)) {
            let mut at = p;
            while at != g.idom[b as usize] {
                if !fronts[at as usize].contains(&b) {
                    fronts[at as usize].push(b);
                }
                at = g.idom[at as usize];
            }
        }
    }
    let order = g.order.clone();
    let mut mend = Mend {
        g,
        fronts,
        wide: HashMap::default(),
        loose,
        known: HashMap::default(),
        memo: HashMap::default(),
        phis: HashMap::default(),
        open: Vec::new(),
    };
    for b in order {
        let block = &f.blocks[b as usize];
        let (phis, body, preds) = (block.phis.clone(), block.body.clone(), block.preds.clone());
        for v in body {
            for k in 0..f.args(v).len() {
                let from = f.args(v)[k];
                let to = mend.at(f, from, b);
                f.insts[v.0 as usize].args[k] = to;
            }
            if let Some(guard) = f.insts[v.0 as usize].guard {
                let to = mend.at(f, guard, b);
                f.insts[v.0 as usize].guard = Some(to);
            }
        }
        if let End::If(c, yes, no) = f.blocks[b as usize].end {
            let c = mend.at(f, c, b);
            f.blocks[b as usize].end = End::If(c, yes, no);
        }
        for p in phis {
            for k in 0..f.args(p).len() {
                if mend.g.reached(preds[k]) {
                    let from = f.args(p)[k];
                    let to = mend.at(f, from, preds[k]);
                    f.insts[p.0 as usize].args[k] = to;
                }
            }
        }
    }
    while let Some((phi, v, z)) = mend.open.pop() {
        let mut args = Args::new();
        for p in f.blocks[z as usize].preds.clone() {
            let to = if mend.g.reached(p) { mend.at(f, v, p) } else { f.undef(f.ty(v)) };
            args.push(to);
        }
        f.insts[phi.0 as usize].args = args;
    }
}

impl Idiom for Rolls {
    fn name(&self) -> &'static str {
        "one pass over the copies of a pass"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        if seen.opts.stage != ShaderStage::Compute || seen.live.iter().filter(|&&live| live).count() <= MOST_HELD {
            return Vec::new();
        }
        let Some(pieces) = family(seen) else { return Vec::new() };
        let Some(frame) = frame(seen, &pieces) else { return Vec::new() };
        vec![Site { entry: frame.top, exit: frame.end, words: pieces.iter().map(|piece| piece.head).collect(), ..Site::default() }]
    }

    fn rewrite(&self, f: &mut Func, site: &Site, opts: &ShaderOptions) -> Result<(), Refused> {
        let plan = {
            let seen = Seen::of(f, opts);
            plan(&seen, &site.words)?
        };
        plan.apply(f)
    }
}

use crate::lane::maps::{HashMap, HashSet};

use super::super::flow::split;
use super::super::graph::{Graph, Loop};
use super::super::ir::*;
use super::super::pass::Among;
use super::super::{Refused, refuse};
use super::fios_palette::moves_freely;
use super::fios_tries::{mapped, picked};
use super::{Idiom, Seen, Site, Sum};
use crate::spirv::{ShaderOptions, ShaderStage};

const LANES: u32 = 32;
const DEEP: u32 = 8;
const MOST_WORK: usize = 700;
const FEWEST_READS: usize = 2;

pub(super) struct Window;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Piece {
    base: V,
    index: V,
    limit: V,
    dwords: u8,
    align: u8,
}

impl Piece {
    fn of(f: &Func, v: V) -> Option<Self> {
        let Op::Memory { dwords, align, coherent: false, .. } = f.op(v) else { return None };
        let &[at, inside] = f.args(v) else { return None };
        if f.op(at) != Op::Add64 {
            return None;
        }
        let &[base, index] = f.args(at) else { return None };
        let &[a, b] = f.args(inside) else { return None };
        let limit = match f.op(inside) {
            Op::UCmp(Cmp::Lt) if a == index => b,
            Op::UCmp(Cmp::Gt) if b == index => a,
            _ => return None,
        };
        Some(Self { base, index, limit, dwords, align })
    }

    fn alike(self, other: Self) -> bool {
        Self { index: other.index, ..self } == other
    }
}

fn whole_steps(f: &Func, index: V, stride: u32) -> bool {
    f.zeros(index, DEEP).trailing_ones() >= stride.trailing_zeros()
}

fn flood(f: &Func, b: At, join: At) -> HashSet<At> {
    let mut stack = successors(f.blocks[b as usize].end).to_vec();
    let mut inside = HashSet::default();
    while let Some(x) = stack.pop() {
        if x != join && inside.insert(x) {
            stack.extend(successors(f.blocks[x as usize].end));
        }
    }
    inside
}

fn own_place(seen: &Seen, join: At, stride: u32) -> Option<V> {
    let f = seen.f;
    seen.body().filter(|&(b, v)| matches!(f.op(v), Op::StoreMemory { .. }) && seen.graph.dominates(join, b)).find_map(|(_, v)| {
        let at = f.args(v)[0];
        let index = *f.args(at).get(1).filter(|_| f.op(at) == Op::Add64)?;
        let sum = Sum::of(f, index);
        let mut moving = sum.terms.iter().filter(|term| !seen.even(term.0, Among::Wave));
        let &(lane, by) = moving.next()?;
        let steps = matches!(f.op(lane), Op::Input(Input::Index | Input::LocalId(0))) && by == stride && moving.next().is_none();
        let row = super::group(f, seen.opts)[1..].iter().all(|&n| n == 1);
        (steps && row && whole_steps(f, index, stride)).then_some(index)
    })
}

fn tried_before(f: &Func, b: At, join: At) -> bool {
    let [top] = f.blocks[b as usize].preds[..] else { return false };
    matches!(f.blocks[top as usize].end, End::If(c, yes, no) if yes == b && no == join && f.op(c) == Op::AnyLane)
}

fn merged(seen: &Seen, b: At) -> Option<Site> {
    let f = seen.f;
    let join = seen.after(b);
    if !matches!(f.blocks[b as usize].end, End::If(..)) || join as usize >= f.blocks.len() || tried_before(f, b, join) {
        return None;
    }
    let inside = flood(f, b, join);
    let closed = |x: &At| f.blocks[*x as usize].preds.iter().all(|p| *p == b || inside.contains(p) || !seen.graph.reached(*p));
    if inside.contains(&b) || !inside.iter().all(closed) {
        return None;
    }
    let mut piece: Option<Piece> = None;
    let mut reads = 0;
    for &x in &inside {
        let turning = seen.loops().iter().any(|l| l.has(x) && inside.contains(&l.header));
        for &v in f.blocks[x as usize].body.iter().filter(|v| seen.live[v.0 as usize]) {
            let inst = &f.insts[v.0 as usize];
            if inst.guard.is_some() || !moves_freely(inst.op) {
                return None;
            }
            let parted = seen.uses(v).ends.is_empty() && seen.uses(v).values.iter().all(|&u| matches!(f.op(u), Op::Part(_)));
            match Piece::of(f, v).filter(|own| parted && !seen.even(own.index, Among::Wave)) {
                Some(own) => {
                    if piece.is_some_and(|held| !held.alike(own)) {
                        return None;
                    }
                    piece = Some(own);
                    reads += usize::from(turning);
                }
                None if inst.args.iter().all(|&a| seen.even(a, Among::Wave)) => {
                    if !inst.op.fixed_read() && f.constant(inst.args[1]).is_some() {
                        return None;
                    }
                }
                None => return None,
            }
        }
    }
    let piece = piece.filter(|_| reads >= FEWEST_READS)?;
    let stride = 4 * u32::from(piece.dwords);
    let even = seen.even(piece.base, Among::Wave) && seen.even(piece.limit, Among::Wave);
    let outside = |v: V| seen.graph.dominates(seen.early(v), b);
    let floats = |&(k, inst): &(usize, &Inst)| seen.live[k] && inst.home == NOWHERE && inside.contains(&seen.early(V(k as u32)));
    let steps = seen.body().filter(|(x, _)| inside.contains(x)).filter_map(|(_, v)| Piece::of(f, v)).all(|own| whole_steps(f, own.index, stride));
    if !stride.is_power_of_two() || !even || !outside(piece.base) || !outside(piece.limit) || !steps {
        return None;
    }
    if f.insts.iter().enumerate().filter(floats).count() > MOST_WORK {
        return None;
    }
    let own = own_place(seen, join, stride).filter(|&own| outside(own))?;
    Some(Site {
        entry: b,
        exit: join,
        values: vec![own, piece.base, piece.limit],
        words: vec![piece.dwords.into(), piece.align.into()],
    })
}

struct Lent {
    base: V,
    first: V,
    here: V,
    stride: u32,
    words: Vec<V>,
}

struct Flat<'f> {
    f: &'f mut Func,
    at: At,
    join: At,
    region: Vec<At>,
    loops: Vec<Loop>,
    lent: Lent,
    parts: HashMap<V, Vec<(u8, V)>>,
    map: HashMap<V, V>,
    on: HashMap<At, V>,
    edges: HashMap<(At, At), V>,
    wrong: V,
}

impl Flat<'_> {
    fn mapped(&mut self, v: V) -> V {
        mapped(self.f, &self.map, v)
    }

    fn ways(&self, b: At, from: impl Fn(At) -> bool) -> Vec<(usize, V)> {
        let preds = self.f.blocks[b as usize].preds.iter().enumerate();
        preds.filter(|&(_, &p)| from(p)).filter_map(|(k, &p)| self.edges.get(&(p, b)).map(|&on| (k, on))).collect()
    }

    fn any(&mut self, all: &[(usize, V)]) -> V {
        let none = self.f.yes(false);
        all.iter().fold(none, |held, &(_, on)| self.f.or(held, on))
    }

    fn picked(&mut self, phi: V, ways: &[(usize, V)]) -> V {
        picked(self.f, &self.map, phi, ways)
    }

    fn leave(&mut self, b: At) {
        let on = self.on[&b];
        match self.f.blocks[b as usize].end {
            End::Jump(to) => {
                self.edges.insert((b, to), on);
            }
            End::If(c, yes, no) => {
                let c = self.mapped(c);
                let other = self.f.not(c);
                let (go, skip) = (self.f.and(on, c), self.f.and(on, other));
                self.edges.insert((b, yes), go);
                self.edges.insert((b, no), skip);
            }
            End::Open | End::Stop => {}
        }
    }

    fn read(&mut self, v: V, on: V) {
        let f = &mut *self.f;
        let Some(piece) = Piece::of(f, v).filter(|own| own.base == self.lent.base && self.parts.contains_key(&v)) else {
            let old = f.insts[v.0 as usize].clone();
            let args: Args = old.args.iter().map(|&a| mapped(f, &self.map, a)).collect();
            let made = f.anchor(self.at, old.op, old.ty, &args);
            f.insts[made.0 as usize].exact = old.exact;
            self.map.insert(v, made);
            return;
        };
        let inside = f.args(v)[1];
        let index = mapped(f, &self.map, piece.index);
        let fits = mapped(f, &self.map, inside);
        let [zero, one, low, span, step] =
            [0, 1, LANES - 1, LANES * self.lent.stride, self.lent.stride.trailing_zeros()].map(|k| f.word(k));
        let past = f.u(Op::ISub, &[index, self.lent.first]);
        let near = f.b(Op::UCmp(Cmp::Lt), &[past, span]);
        let lane = f.u(Op::Shr, &[past, step]);
        let lane = f.u(Op::And, &[lane, low]);
        let there = f.u(Op::Shr, &[self.lent.here, lane]);
        let there = f.u(Op::And, &[there, one]);
        let there = f.b(Op::UCmp(Cmp::Ne), &[there, zero]);
        let held = f.and(near, there);
        let away = f.not(held);
        let asks = f.and(on, fits);
        let away = f.and(asks, away);
        self.wrong = f.or(self.wrong, away);
        for &(n, part) in &self.parts[&v] {
            let word = f.anchor(self.at, Op::Shuffle, Ty::U32, &[self.lent.words[usize::from(n)], lane]);
            let word = f.select(fits, word, zero);
            self.map.insert(part, word);
        }
    }

    fn walk(&mut self, list: &[At], within: Option<At>) {
        let mut done: HashSet<At> = HashSet::default();
        for &b in list {
            if done.contains(&b) {
                continue;
            }
            if within != Some(b)
                && let Some(k) = self.loops.iter().position(|l| l.header == b)
            {
                let inner: Vec<At> = list.iter().copied().filter(|&x| self.loops[k].has(x)).collect();
                self.turn(b, &inner);
                done.extend(inner);
                continue;
            }
            if within != Some(b) {
                let ways = self.ways(b, |_| true);
                let on = self.any(&ways);
                self.on.insert(b, on);
                for phi in self.f.blocks[b as usize].phis.clone() {
                    let value = self.picked(phi, &ways);
                    self.map.insert(phi, value);
                }
            }
            let on = self.on[&b];
            for v in self.f.blocks[b as usize].body.clone() {
                self.read(v, on);
            }
            self.leave(b);
        }
    }

    fn told_outside(&self, inner: &HashSet<At>) -> Vec<V> {
        let f = &*self.f;
        let mut stack: Vec<V> = Vec::new();
        for &b in self.region.iter().chain([&self.join]) {
            let block = &f.blocks[b as usize];
            for &phi in &block.phis {
                let from = block.preds.iter().zip(f.args(phi)).filter(|(p, _)| self.region.contains(p) && !(inner.contains(&b) && inner.contains(*p)));
                stack.extend(from.map(|(_, &a)| a));
            }
            if b == self.join || inner.contains(&b) {
                continue;
            }
            for &v in &block.body {
                stack.extend(f.args(v).iter().copied());
            }
            if let End::If(c, ..) = block.end {
                stack.push(c);
            }
        }
        let mut known = HashSet::default();
        let mut out = Vec::new();
        while let Some(v) = stack.pop() {
            if !known.insert(v) {
                continue;
            }
            let inst = &f.insts[v.0 as usize];
            let lent = matches!(inst.op, Op::Part(_)) && self.parts.contains_key(&inst.args[0]);
            let home = if lent { f.insts[inst.args[0].0 as usize].home } else { inst.home };
            if home == NOWHERE {
                stack.extend(inst.args.iter().copied());
            } else if inner.contains(&home) {
                out.push(v);
            }
        }
        out.sort_unstable();
        out
    }

    fn turn(&mut self, header: At, list: &[At]) {
        let inner: HashSet<At> = list.iter().copied().collect();
        let outs = self.told_outside(&inner);
        let mut exits: Vec<(At, At)> = Vec::new();
        for &b in list {
            exits.extend(successors(self.f.blocks[b as usize].end).into_iter().filter(|to| !inner.contains(to)).map(|to| (b, to)));
        }
        let phis = self.f.blocks[header as usize].phis.clone();
        let ways = self.ways(header, |p| !inner.contains(&p));
        let entered = self.any(&ways);
        let none = self.f.yes(false);
        let mut starts = vec![entered, self.wrong];
        starts.extend(exits.iter().map(|_| none));
        for &phi in &phis {
            let value = self.picked(phi, &ways);
            starts.push(value);
        }
        for &v in &outs {
            let ty = self.f.ty(v);
            let hole = self.f.undef(ty);
            starts.push(hole);
        }
        let top = self.f.block();
        self.f.end(self.at, End::Jump(top));
        self.at = top;
        let held: Vec<V> = starts
            .iter()
            .map(|&v| {
                let ty = self.f.ty(v);
                self.f.phi(top, ty)
            })
            .collect();
        let (flags, rest) = held[2..].split_at(exits.len());
        let (turned, kept) = rest.split_at(phis.len());
        self.map.extend(phis.iter().copied().zip(turned.iter().copied()));
        self.on.insert(header, held[0]);
        self.wrong = held[1];
        self.walk(list, Some(header));

        let left: Vec<(usize, V)> = exits.iter().map(|edge| (0, self.edges[edge])).collect();
        let gone = self.any(&left);
        let back = self.ways(header, |p| inner.contains(&p));
        let again = self.any(&back);
        let mut nexts = vec![again, self.wrong];
        for (&flag, &(_, on)) in flags.iter().zip(&left) {
            nexts.push(self.f.or(flag, on));
        }
        for &phi in &phis {
            let value = self.picked(phi, &back);
            nexts.push(value);
        }
        for (&v, &old) in outs.iter().zip(kept) {
            let now = self.mapped(v);
            nexts.push(self.f.select(gone, now, old));
        }
        let more = self.f.anchor(self.at, Op::AnyLane, Ty::Bool, &[again]);
        let lost = self.f.anchor(self.at, Op::AnyLane, Ty::Bool, &[self.wrong]);
        let fine = self.f.not(lost);
        let go = self.f.and(more, fine);
        let after = self.f.block();
        self.f.end(self.at, End::If(go, top, after));
        for ((&phi, &first), &next) in held.iter().zip(&starts).zip(&nexts) {
            self.f.insts[phi.0 as usize].args = Args::from_slice(&[first, next]);
        }
        self.at = after;
        for (&edge, &on) in exits.iter().zip(&nexts[2..]) {
            self.edges.insert(edge, on);
        }
        self.map.extend(outs.iter().copied().zip(nexts[2 + exits.len() + phis.len()..].iter().copied()));
    }
}

impl Idiom for Window {
    fn name(&self) -> &'static str {
        "a search among what the warp's own lanes read"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let quiet = !seen.f.paired || seen.body().all(|(_, v)| !seen.f.op(v).lanes() && seen.f.op(v) != Op::Barrier);
        if seen.opts.stage != ShaderStage::Compute || seen.loops().is_empty() || !quiet {
            return Vec::new();
        }
        seen.graph.order.iter().find_map(|&b| merged(seen, b)).into_iter().collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let (b, join) = (site.entry, site.exit);
        let &[own, base, limit] = &site.values[..] else { return refuse("a window onto nothing") };
        let &[dwords, align] = &site.words[..] else { return refuse("a window onto nothing") };
        let g = Graph::of(f);
        let inside = flood(f, b, join);
        let region: Vec<At> = g.order.iter().copied().filter(|x| inside.contains(x)).collect();
        let loops: Vec<Loop> = g.loops(f).into_iter().filter(|l| inside.contains(&l.header)).collect();
        let phis = f.blocks[join as usize].phis.clone();
        let reads: HashSet<V> = region.iter().flat_map(|&x| f.blocks[x as usize].body.iter().copied()).filter(|&v| Piece::of(f, v).is_some_and(|own| own.base == base)).collect();
        let mut parts: HashMap<V, Vec<(u8, V)>> = HashMap::default();
        for (k, inst) in f.insts.iter().enumerate() {
            if let Op::Part(n) = inst.op
                && inst.home == NOWHERE
                && reads.contains(&inst.args[0])
            {
                parts.entry(inst.args[0]).or_default().push((n, V(k as u32)));
            }
        }
        f.paired = false;
        let last = f.blocks[b as usize].body.len();
        let direct = split(f, b, last);
        let End::If(c, yes, no) = f.blocks[direct as usize].end else { return refuse("a search nobody starts") };

        let stride = 4 * dwords;
        let (low, step, sure) = (f.word(LANES - 1), f.word(stride.trailing_zeros()), f.yes(true));
        let lane = f.u(Op::Input(Input::LaneInWave), &[]);
        let lane = f.u(Op::And, &[lane, low]);
        let past = f.u(Op::Shl, &[lane, step]);
        let first = f.u(Op::ISub, &[own, past]);
        let here = f.anchor(b, Op::HalfMask, Ty::U32, &[sure]);
        let at = f.pure(Op::Add64, Ty::U64, &[base, own]);
        let fits = f.b(Op::UCmp(Cmp::Lt), &[own, limit]);
        let op = Op::Memory { dwords: dwords as u8, align: align as u8, coherent: false, fixed: false };
        let row = f.anchor(b, op, Ty::Words(dwords as u8), &[at, fits]);
        let words: Vec<V> = (0..dwords as u8).map(|n| f.part(row, n)).collect();
        let none = f.yes(false);
        let mut flat = Flat {
            at: b,
            join,
            region: region.clone(),
            loops,
            lent: Lent { base, first, here, stride, words },
            parts,
            map: HashMap::default(),
            on: HashMap::default(),
            edges: HashMap::default(),
            wrong: none,
            f: &mut *f,
        };
        let other = flat.f.not(c);
        flat.edges.insert((direct, yes), c);
        flat.edges.insert((direct, no), other);
        flat.walk(&region, None);
        let ways = flat.ways(join, |p| p == direct || inside.contains(&p));
        let values: Vec<V> = phis.iter().map(|&phi| flat.picked(phi, &ways)).collect();
        let (at, wrong) = (flat.at, flat.wrong);
        let lost = f.anchor(at, Op::AnyLane, Ty::Bool, &[wrong]);
        f.end(at, End::If(lost, direct, join));
        for (&phi, &value) in phis.iter().zip(&values) {
            f.insts[phi.0 as usize].args.push(value);
        }
        Ok(())
    }
}

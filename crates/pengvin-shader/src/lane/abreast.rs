use std::collections::BTreeSet;
use std::hash::{DefaultHasher, Hash, Hasher};

use super::family::{Does, Lanes, Place, Seen, Sum, Ways, split_sum, threads, touches};
use super::ir::*;
use crate::lane::maps::HashMap;
use crate::spirv::{ShaderOptions, ShaderStage};

const HALF: usize = 32;
const WAVE: usize = 64;

#[derive(PartialEq, Eq, Clone, Copy)]
enum Kind {
    Buffer,
    Cell,
    Image,
}

struct Side {
    still: Vec<(V, u32)>,
    fixed: u32,
    lanes: Option<Vec<u32>>,
}

struct Access {
    by: V,
    does: Does,
    /// Something uses the value an atomic returns.
    read: bool,
    kind: Kind,
    /// The descriptors the access may go through; none if one of them is not known.
    roots: Option<BTreeSet<(u64, i64)>>,
    sides: Vec<Side>,
    wide: u32,
    on: Vec<bool>,
    /// Some part of the address the lanes share changes from one turn of a loop to the next.
    turns: bool,
}

/// Two values with different names never hold the same address of a descriptor; none for a value nobody can tell that of.
fn name(f: &Func, v: V, depth: u32) -> Option<u64> {
    let inst = &f.insts[v.0 as usize];
    // arithmetic and what differs from lane to lane could reach one place in two ways
    let fixed = matches!(inst.op, Op::Const(_) | Op::Push(_) | Op::Row(_) | Op::Root { .. } | Op::Part(_) | Op::Join64 | Op::Low64 | Op::High64 | Op::Bits);
    if depth == 0 || !fixed && !inst.op.fixed_read() {
        return None;
    }
    let mut h = DefaultHasher::new();
    format!("{:?}", inst.op).hash(&mut h);
    if matches!(inst.op, Op::Row(_)) {
        return Some(h.finish());
    }
    for &a in &inst.args {
        name(f, a, depth - 1)?.hash(&mut h);
    }
    Some(h.finish())
}

fn roots(f: &Func, v: V) -> Option<BTreeSet<(u64, i64)>> {
    let mut out = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let mut stack = vec![(v, 0i64)];
    while let Some((v, part)) = stack.pop() {
        if !seen.insert((v.0, part)) {
            continue;
        }
        let args = f.args(v);
        match f.op(v) {
            Op::Const(_) | Op::Undef => {}
            Op::Part(k) => stack.push((args[0], i64::from(k))),
            Op::Title { offset, .. } => {
                let mut h = DefaultHasher::new();
                for &a in args {
                    name(f, a, 12)?.hash(&mut h);
                }
                out.insert((h.finish(), (i64::from(offset) + 4 * part).div_euclid(32)));
            }
            Op::Root { binding, .. } => {
                let at = if let Some(&at) = args.first() { name(f, at, 12)? & 0xffff_ffff } else { 0 };
                out.insert((u64::from(binding) << 32 | at, i64::MIN + part / 8));
            }
            Op::Push(k) | Op::Row(k) => {
                out.insert((1, i64::from(k) / 4));
            }
            _ if f.insts[v.0 as usize].home == NOWHERE && !args.is_empty() => stack.extend(args.iter().map(|&a| (a, 0))),
            _ => return None,
        }
    }
    (!out.is_empty()).then_some(out)
}

fn width(f: &Func, v: V) -> u32 {
    match f.op(v) {
        Op::Memory { dwords, .. } => 4 * u32::from(dwords),
        Op::StoreMemory { unit, .. } => u32::from(unit) * (f.args(v).len() as u32 - 2),
        Op::BufferAtomic(_) => 4,
        _ => 1,
    }
}

fn side(seen: &Seen, lanes: &mut Option<Lanes>, v: V, more: u32) -> Side {
    let (still, moving) = split_sum(seen, &Sum::of(seen.f, v));
    let told = lanes.as_mut().and_then(|lanes| {
        let mut all = vec![0u32; lanes.threads as usize];
        for (v, by) in moving.terms {
            for (at, told) in all.iter_mut().zip(lanes.row(v).iter()) {
                *at = at.wrapping_add((*told)?.wrapping_mul(by));
            }
        }
        Some(all)
    });
    Side { still: still.terms, fixed: still.fixed.wrapping_add(more), lanes: told }
}

/// Every buffer and image access of the program, in no order.
fn accesses(seen: &Seen) -> Vec<Access> {
    let f = seen.f;
    let ways = Ways::of(seen);
    let mut lanes = Lanes::of(seen, &ways);
    let loops = seen.graph.loops(f);
    let mut out = Vec::new();
    for touch in touches(seen) {
        let on = lanes.as_mut().map_or_else(|| vec![true; WAVE], |lanes| lanes.at(touch.by));
        let mut one = |v: V, more: u32| side(seen, &mut lanes, v, more);
        let (kind, from, sides) = match &touch.place {
            Place::Shared { .. } => continue,
            &Place::Buffer { index, .. } => {
                let (mut at, mut more) = (f.args(touch.by)[0], 0u32);
                while f.op(at) == Op::Add64
                    && let Some(by) = f.constant(f.args(at)[1])
                {
                    more = more.wrapping_add(by);
                    at = f.args(at)[0];
                }
                let base = if f.op(at) == Op::Add64 { f.args(at)[0] } else { at };
                let none = Side { still: Vec::new(), fixed: more, lanes: Some(vec![0; on.len()]) };
                (Kind::Buffer, base, vec![index.map_or(none, |index| one(index, more))])
            }
            &Place::Cell { cell, at } => (Kind::Cell, cell, vec![one(at, 0)]),
            Place::Image { image, at } => (Kind::Image, image.to_owned(), at.iter().map(|&at| one(at, 0)).collect()),
        };
        let turns = sides.iter().flat_map(|side| &side.still).any(|&(v, _)| loops.iter().any(|l| l.has(touch.home) && l.has(seen.early(v))));
        out.push(Access { turns, by: touch.by, does: touch.does, read: seen.used(touch.by), kind, roots: roots(f, from), sides, wide: width(f, touch.by), on });
    }
    out
}

impl Access {
    /// Two known descriptors count as different memory, though the title may put both on one buffer: a read view and a write view,
    /// or two write views.
    fn meets(&self, other: &Self) -> bool {
        match (&self.roots, &other.roots) {
            (Some(a), Some(b)) => !a.is_disjoint(b),
            _ => (self.kind == Kind::Image) == (other.kind == Kind::Image),
        }
    }

    /// Whether a lane of one half may touch what a lane of the other half does.
    fn crosses(&self, other: &Self) -> bool {
        if self.kind != other.kind || self.sides.len() != other.sides.len() {
            return true;
        }
        let mut told = Vec::new();
        for (a, b) in self.sides.iter().zip(&other.sides) {
            if a.still == b.still
                && let (Some(x), Some(y)) = (&a.lanes, &b.lanes)
            {
                told.push((a.fixed, x, b.fixed, y));
            }
        }
        if told.is_empty() {
            return true;
        }
        let near = |k: usize, j: usize| {
            told.iter().all(|&(a, x, b, y)| {
                let (a, b) = (a.wrapping_add(x[k]), b.wrapping_add(y[j]));
                b.wrapping_sub(a) < self.wide || a.wrapping_sub(b) < other.wide
            })
        };
        (0..self.on.len()).filter(|&k| self.on[k]).any(|k| {
            let far = k / WAVE * WAVE + if k % WAVE < HALF { HALF } else { 0 };
            (far..(far + HALF).min(other.on.len())).any(|j| other.on[j] && near(k, j))
        })
    }

    /// Whether `next`, later in the program or `again` in a later turn of a loop, must not overtake this one in the other half of the wave.
    fn holds(&self, next: &Self, again: bool) -> bool {
        let quiet = match (self.does, next.does) {
            (Does::Read, Does::Read) => true,
            // the last exchange decides what stays, and a result that is read tells which half came first
            (Does::Atomic(a), Does::Atomic(b)) => a == b && !matches!(a, Atomic::Swap | Atomic::CmpSwap) && !self.read && !next.read,
            _ => false,
        };
        if quiet || !self.meets(next) {
            return false;
        }
        again && (self.turns || next.turns) || self.crosses(next)
    }
}

#[derive(Clone, Copy)]
enum Step {
    Wait(usize),
    Far(usize),
}

#[derive(Clone, Default)]
struct Bits(Vec<u64>);

impl Bits {
    fn put(&mut self, at: usize) {
        if self.0.len() <= at / 64 {
            self.0.resize(at / 64 + 1, 0);
        }
        self.0[at / 64] |= 1 << (at % 64);
    }

    /// Adds what `change` makes of the words of `other`, and tells whether that was news.
    fn join(&mut self, other: &Self, change: impl Fn(u64) -> u64) -> bool {
        if self.0.len() < other.0.len() {
            self.0.resize(other.0.len(), 0);
        }
        let mut news = false;
        for (word, &more) in self.0.iter_mut().zip(&other.0) {
            let more = change(more);
            news |= more & !*word != 0;
            *word |= more;
        }
        news
    }

    fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.0.iter().enumerate().flat_map(|(at, &word)| (0..64).filter(move |bit| word >> bit & 1 != 0).map(move |bit| 64 * at + bit))
    }
}

/// What a half may still be busy with: accesses since the last wait, those before it, and the waits passed last.
/// An access counts twice, as one of this turn (`2 * k`) and as one of an earlier turn of a loop around it (`2 * k + 1`).
#[derive(Clone, Default)]
struct Held {
    fresh: Bits,
    met: Bits,
    last: Bits,
}

impl Held {
    fn with(&mut self, other: &Self, again: bool) -> bool {
        let turn = |word: u64| if again { (word | word << 1) & 0xaaaa_aaaa_aaaa_aaaa } else { word };
        self.fresh.join(&other.fresh, turn) | self.met.join(&other.met, turn) | self.last.join(&other.last, |word| word)
    }
}

struct Order {
    all: Vec<Access>,
    waits: Vec<V>,
    clashes: HashMap<(usize, usize), bool>,
    steps: Vec<Vec<(usize, Step)>>,
    ahead: Vec<Vec<usize>>,
}

/// Where the halves have to wait for each other, and which waits they already have must let their buffer accesses end first.
#[derive(Default)]
struct Plan {
    stops: BTreeSet<(At, usize)>,
    deep: BTreeSet<usize>,
}

impl Order {
    /// None if no two accesses of the program can clash at all.
    fn of(seen: &Seen, dark: &[bool]) -> Option<Self> {
        let f = seen.f;
        let all = accesses(seen);
        let quiet = all.iter().all(|a| all.iter().all(|b| !a.holds(b, true)));
        if quiet {
            return None;
        }
        let place: HashMap<V, usize> = all.iter().enumerate().map(|(k, a)| (a.by, k)).collect();
        let mut waits = Vec::new();
        let mut step = |v: V| match f.op(v) {
            Op::Barrier | Op::Meet | Op::Abreast => {
                waits.push(v);
                Some(Step::Wait(waits.len() - 1))
            }
            _ => place.get(&v).map(|&k| Step::Far(k)),
        };
        let steps: Vec<Vec<(usize, Step)>> = f
            .blocks
            .iter()
            .map(|block| {
                let live = block.body.iter().enumerate().filter(|(_, v)| seen.live[v.0 as usize]);
                live.filter_map(|(k, &v)| step(v).map(|step| (k, step))).collect()
            })
            .collect();
        let ahead = (0..f.blocks.len())
            .map(|b| {
                let mut out = Vec::new();
                let mut stack = if dark[b] { Vec::new() } else { successors(f.blocks[b].end).to_vec() };
                let mut been = BTreeSet::new();
                while let Some(x) = stack.pop() {
                    if dark[x as usize] && been.insert(x) {
                        out.extend(steps[x as usize].iter().filter_map(|step| if let Step::Far(k) = step.1 { Some(k) } else { None }));
                        stack.extend(successors(f.blocks[x as usize].end));
                    }
                }
                out
            })
            .collect();
        Some(Self { all, waits, clashes: HashMap::default(), steps, ahead })
    }

    fn clash(&mut self, held: &Bits, next: usize) -> bool {
        let Self { all, clashes, .. } = self;
        held.iter().any(|at| *clashes.entry((at, next)).or_insert_with(|| all[at / 2].holds(&all[next], at % 2 != 0)))
    }

    /// The blocks a wait may have to stand in.
    fn near(&self, dark: &[bool]) -> Vec<At> {
        let far = |b: usize| self.steps[b].iter().any(|step| matches!(step.1, Step::Far(_))) || !self.ahead[b].is_empty();
        (0..self.steps.len()).filter(|&b| !dark[b] && far(b)).map(|b| b as At).collect()
    }

    fn walk(&mut self, plan: &mut Plan, dark: &[bool], b: At, mut held: Held, look: bool) -> Held {
        let k = b as usize;
        for (at, step) in self.steps[k].clone() {
            if plan.stops.contains(&(b, at)) {
                held = Held::default();
            }
            match step {
                Step::Wait(wait) if plan.deep.contains(&wait) => held = Held::default(),
                Step::Wait(wait) => {
                    let fresh = std::mem::take(&mut held.fresh);
                    held.met.join(&fresh, |word| word);
                    held.last = Bits::default();
                    held.last.put(wait);
                }
                Step::Far(next) => {
                    // no wait can stand where only some lanes go
                    if look && !dark[k] {
                        if self.clash(&held.fresh, next) {
                            plan.stops.insert((b, at));
                            held = Held::default();
                        } else if self.clash(&held.met, next) {
                            plan.deep.extend(held.last.iter());
                        }
                    }
                    held.fresh.put(2 * next);
                }
            }
        }
        let end = usize::MAX;
        if plan.stops.contains(&(b, end)) {
            return Held::default();
        }
        if look {
            for next in self.ahead[k].clone() {
                if self.clash(&held.fresh, next) {
                    plan.stops.insert((b, end));
                    return Held::default();
                }
                if self.clash(&held.met, next) {
                    plan.deep.extend(held.last.iter());
                }
            }
        }
        held
    }

    fn plan(&mut self, seen: &Seen, dark: &[bool]) -> Plan {
        let f = seen.f;
        let mut plan = Plan::default();
        let mut rank = vec![0; f.blocks.len()];
        for (k, &b) in seen.graph.order.iter().enumerate() {
            rank[b as usize] = k;
        }
        loop {
            let mut into = vec![Held::default(); f.blocks.len()];
            let mut again = true;
            while again {
                again = false;
                for &b in &seen.graph.order {
                    let out = self.walk(&mut plan, dark, b, into[b as usize].clone(), false);
                    for to in successors(f.blocks[b as usize].end) {
                        again |= into[to as usize].with(&out, rank[to as usize] <= rank[b as usize]);
                    }
                }
            }
            let had = (plan.stops.len(), plan.deep.len());
            for &b in &seen.graph.order {
                self.walk(&mut plan, dark, b, into[b as usize].clone(), true);
                if (plan.stops.len(), plan.deep.len()) != had {
                    break;
                }
            }
            if (plan.stops.len(), plan.deep.len()) == had {
                return plan;
            }
        }
    }
}

/// Whether the halves of a wave run apart in this program, on a driver that can stop one wave of its groups.
fn split(f: &Func, opts: &ShaderOptions) -> bool {
    let threads = threads(f, opts) as usize;
    opts.wave64 && opts.stage == ShaderStage::Compute && threads > HALF && (threads <= WAVE || opts.target.nvk_ir)
}

/// The blocks a wait of [`stand`] may have to stand in, so that both halves agree on the way there.
pub(super) fn near(f: &Func, opts: &ShaderOptions, dark: &[bool]) -> Vec<At> {
    if !split(f, opts) {
        return Vec::new();
    }
    let seen = Seen::of(f, opts);
    Order::of(&seen, dark).map_or_else(Vec::new, |order| order.near(dark))
}

/// Makes the halves of a wave wait for each other wherever one could overtake the other on a buffer or an image.
/// `dark` are the blocks only some lanes go to.
pub(super) fn stand(f: &mut Func, opts: &ShaderOptions, dark: &[bool]) -> usize {
    if !split(f, opts) {
        return 0;
    }
    let (plan, deep) = {
        let seen = Seen::of(f, opts);
        let Some(mut order) = Order::of(&seen, dark) else { return 0 };
        let plan = order.plan(&seen, dark);
        let deep: BTreeSet<V> = plan.deep.iter().map(|&wait| order.waits[wait]).collect();
        (plan, deep)
    };
    let made = plan.stops.len() + deep.len();
    for b in 0..f.blocks.len() as At {
        let old = std::mem::take(&mut f.blocks[b as usize].body);
        let mut body = Vec::with_capacity(old.len() + 4);
        for (k, v) in old.into_iter().enumerate() {
            let stop = plan.stops.contains(&(b, k));
            if stop || deep.contains(&v) {
                body.push(f.raw(Op::Settle, Ty::None, Args::new(), b));
            }
            if stop {
                body.push(f.raw(Op::Abreast, Ty::None, Args::new(), b));
            }
            body.push(v);
        }
        if plan.stops.contains(&(b, usize::MAX)) {
            body.push(f.raw(Op::Settle, Ty::None, Args::new(), b));
            body.push(f.raw(Op::Abreast, Ty::None, Args::new(), b));
        }
        f.blocks[b as usize].body = body;
    }
    made
}

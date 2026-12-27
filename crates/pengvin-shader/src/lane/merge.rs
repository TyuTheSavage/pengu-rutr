use crate::lane::maps::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::rc::Rc;
use std::sync::Arc;

use super::flow::{latest, one_stop, split, swap_uses, swap_values};
use super::graph::{Graph, Loop, NONE};
use super::ir::*;
use super::meet::after;
use super::pass::{self, interned, needed};
use super::{Literals, Raised, Refused, caught, flow, lower, mesh, raise, refuse};
use crate::dependencies::{self, Trace};
use crate::spirv::{CompiledShader, ShaderOptions, ShaderStage};

pub const ROWS: u32 = 32;
pub const BINS: u32 = 34;
pub const SPAN: u32 = 36;
pub const CONSTANTS: u32 = 38;
pub const PUSH_WORDS: u32 = 40;
pub const ROW_BYTES: u32 = 256;
pub const ROW_VARIANT: u32 = 32;
pub const BIN_BYTES: u32 = 16;
pub const MOST_VARIANTS: usize = 32;
pub const WIDEST_GRID: u32 = 65535;

const MOST_COLUMNS: usize = 2048;
const MOST_LIVE: usize = 100_000;
pub const MOST_HELD: usize = MOST_LIVE + MOST_LIVE / 2;
const ALIKE: u64 = 800;
const GROWTH: usize = 8;
const MOST_LITERALS: usize = 250;
const STACK: usize = 256 << 20;
pub(super) const WHICH: u8 = 200;
const COLUMN: u8 = 201;
const NEAR: usize = 2;
const DEEP: usize = 5;
const DEPTH: u32 = 96;
const HEAVY: u32 = 6;
const ROUNDS: usize = 24;
const LOOKS: usize = 6;

pub struct Member<'a> {
    pub code: &'a [u8],
    pub options: &'a ShaderOptions,
}

pub struct Gathered {
    pub shader: CompiledShader,
    pub whole: bool,
    pub full: bool,
    pub taken: Vec<usize>,
    pub width: u32,
    pub table: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Way {
    A,
    B,
    Both,
}

fn digest(what: &impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    what.hash(&mut h);
    h.finish()
}

pub(super) fn kind(op: Op) -> Op {
    match op {
        Op::Const(_) => Op::Const(0),
        Op::Literal(_) => Op::Literal(0),
        Op::Table { count, .. } => Op::Table { at: 0, count },
        Op::Title { dwords, offset, wide } if offset >= 0 => Op::Title { dwords, offset: 0, wide },
        Op::Block { dwords, .. } => Op::Block { dwords, offset: 0 },
        Op::Interp { .. } => Op::Interp { at: 0, chan: 0, mode: Interp::Flat },
        op => op,
    }
}

fn swapped(op: Op) -> Option<Op> {
    match op {
        Op::UCmp(c) => Some(Op::UCmp(c.swapped())),
        Op::SCmp(c) => Some(Op::SCmp(c.swapped())),
        _ => None,
    }
}

pub(super) fn marks(f: &Func, live: &[bool], rounds: usize, name: impl Fn(Op) -> Op) -> Vec<u64> {
    let own: Vec<u64> = f.insts.iter().map(|i| digest(&(name(i.op), i.ty))).collect();
    let mut all = own.clone();
    for _ in 0..rounds {
        let next = (0..f.insts.len())
            .map(|k| {
                let inst = &f.insts[k];
                if !live[k] || matches!(inst.op, Op::Phi | Op::Color { .. }) || inst.args.is_empty() {
                    return own[k];
                }
                let mut of: Vec<u64> = inst.args.iter().map(|a| all[a.0 as usize]).collect();
                let mut head = own[k];
                if of.len() == 2 && of[0] > of[1] {
                    if inst.op.commutes() {
                        of.swap(0, 1);
                    } else if let Some(other) = swapped(inst.op) {
                        head = digest(&(name(other), inst.ty));
                        of.swap(0, 1);
                    }
                }
                digest(&(head, of))
            })
            .collect();
        all = next;
    }
    all
}

pub(super) fn overlap(a: &[u64], b: &[u64]) -> usize {
    let (mut i, mut j, mut n) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
                n += 1;
            }
        }
    }
    n
}

fn aligned(n: usize, m: usize, weight: impl Fn(usize, usize) -> u32) -> Vec<(usize, usize)> {
    if n == 0 || m == 0 {
        return Vec::new();
    }
    let wide = m + 1;
    let mut own = vec![0u32; n * m];
    let mut best = vec![0u32; (n + 1) * wide];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            let w = weight(i, j);
            own[i * m + j] = w;
            let skip = best[(i + 1) * wide + j].max(best[i * wide + j + 1]);
            let take = if w == 0 { 0 } else { w + best[(i + 1) * wide + j + 1] };
            best[i * wide + j] = skip.max(take);
        }
    }
    let (mut i, mut j, mut out) = (0, 0, Vec::new());
    while i < n && j < m {
        let w = own[i * m + j];
        if w != 0 && best[i * wide + j] == w + best[(i + 1) * wide + j + 1] {
            out.push((i, j));
            i += 1;
            j += 1;
        } else if best[(i + 1) * wide + j] >= best[i * wide + j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

fn chosen(f: &Func, cond: V) -> bool {
    let mut stack = vec![cond];
    let mut asked = false;
    for _ in 0..256 {
        let Some(v) = stack.pop() else { return asked };
        match f.op(v) {
            Op::Push(WHICH) => asked = true,
            Op::Const(_) => {}
            Op::UCmp(_) | Op::BAnd | Op::BOr | Op::BXor | Op::BNot => stack.extend(f.args(v).iter().copied()),
            _ => return false,
        }
    }
    false
}

fn column_in(f: &Func, v: V) -> Option<usize> {
    let mut v = v;
    for op in [Op::ToHalf, Op::Bits] {
        if f.op(v) == op {
            v = f.args(v)[0];
        }
    }
    let Op::Part(k) = f.op(v) else { return None };
    let row = f.args(v)[0];
    let Op::Title { offset, .. } = f.op(row) else { return None };
    (f.op(f.args(row)[0]) == Op::Push(CONSTANTS as u8)).then_some(offset as usize / 4 + usize::from(k))
}

fn needs_wave(f: &Func, live: &[bool]) -> Result<bool, Refused> {
    let mut whole = false;
    for (inst, _) in f.insts.iter().zip(live).filter(|(_, on)| **on) {
        if inst.guard.is_some() {
            return refuse("an effect of a gathered program left under a mask");
        }
        let fits = match inst.op {
            Op::Input(input) => matches!(
                input,
                Input::GroupId(0 | 1) | Input::LocalId(_) | Input::LaneInWave | Input::Index | Input::Thread | Input::WaveInGroup
            ),
            Op::Abreast | Op::Barrier | Op::LoadShared | Op::StoreShared | Op::SharedAtomic(_) => false,
            Op::RayStart { .. } | Op::RayStep { .. } | Op::RayTake { .. } | Op::RayGet { .. } => false,
            Op::Demote | Op::Leave | Op::PushAt | Op::Root { .. } => false,
            Op::Image | Op::Twin | Op::Kind | Op::Sampler { .. } | Op::Cell(_) => false,
            Op::Push(word) => u32::from(word) < ROWS,
            _ => true,
        };
        if !fits {
            return Err(Refused(format!("a gathered program that needs its own group: {:?}", inst.op)));
        }
        whole |= inst.op.lanes();
    }
    Ok(whole || super::family::sloped(f))
}

fn plain_bits(f: &mut Func) -> usize {
    let mut swaps = HashMap::default();
    for k in 0..f.insts.len() {
        let v = V(k as u32);
        if f.op(v) != Op::LaneBit {
            continue;
        }
        let word = f.args(v)[0];
        let lane = f.u(Op::Input(Input::LaneInWave), &[]);
        let (one, none) = (f.word(1), f.word(0));
        let bit = f.u(Op::Shr, &[word, lane]);
        let bit = f.u(Op::And, &[bit, one]);
        swaps.insert(v, f.b(Op::UCmp(Cmp::Ne), &[bit, none]));
    }
    swap_values(f, &swaps);
    swaps.len()
}

fn ready(mut f: Func) -> Result<(Func, bool), Refused> {
    if f.paired || f.size.is_some() || f.shared.is_some() || f.joined != 0 {
        return refuse("a gathered program with a group of its own");
    }
    flow::guard_regions(&mut f);
    f = pass::clean(f);
    let whole = needs_wave(&f, &needed(&f, &Graph::of(&f).order))?;
    if !whole && plain_bits(&mut f) != 0 {
        f = pass::clean(f);
    }
    one_stop(&mut f);
    f = pass::clean(f);
    for block in &mut f.blocks {
        if let End::If(_, yes, no) = block.end
            && yes == no
        {
            block.end = End::Jump(yes);
        }
    }
    let g = Graph::of(&f);
    if !g.reducible(&f) || !f.blocks[0].preds.is_empty() {
        return refuse("a gathered program entered in two places");
    }
    if g.order.iter().any(|&b| f.blocks[b as usize].end == End::Open) {
        return refuse("a gathered program that ends nowhere");
    }
    Ok((f, whole))
}

struct Side {
    f: Func,
    g: Graph,
    live: Vec<bool>,
    next: Vec<At>,
    near: Vec<u64>,
    form: Vec<u64>,
    exact: Vec<u64>,
    loops: Vec<Loop>,
    inner: Vec<Option<usize>>,
    numbers: Vec<u8>,
    code: u32,
}

struct Item {
    at: At,
    blocks: Vec<At>,
    round: Option<usize>,
    odd: bool,
    near: Vec<u64>,
    form: Vec<u64>,
}

impl Side {
    fn of(f: Func, numbers: Vec<u8>, code: u32) -> Self {
        let g = Graph::of(&f);
        let live = needed(&f, &g.order);
        let next = after(&f, &g);
        let near = marks(&f, &live, NEAR, kind);
        let form = marks(&f, &live, DEEP, kind);
        let exact = marks(&f, &live, DEEP, |op| match op {
            Op::Literal(k) => Op::Literal(numbers[usize::from(k)]),
            Op::Table { count, .. } => Op::Table { at: 0, count },
            op => op,
        });
        let loops = g.loops(&f);
        let inner = (0..f.blocks.len() as At)
            .map(|b| (0..loops.len()).filter(|&l| loops[l].has(b)).min_by_key(|&l| loops[l].size))
            .collect();
        Self { f, g, live, next, near, form, exact, loops, inner, numbers, code }
    }

    fn body(&self, b: At) -> Vec<V> {
        self.f.blocks[b as usize].body.iter().copied().filter(|v| self.live[v.0 as usize]).collect()
    }

    fn chain(&self, from: At, stops: &[At]) -> Vec<At> {
        let exit = self.f.blocks.len();
        let (mut out, mut b) = (Vec::new(), from);
        while (b as usize) < exit && !stops.contains(&b) && out.len() < exit {
            out.push(b);
            b = self.next[b as usize];
        }
        out
    }

    fn under(&self, b: At, level: Option<usize>) -> Option<usize> {
        (0..self.loops.len())
            .filter(|&l| {
                let own = &self.loops[l];
                own.has(b) && level.is_none_or(|o| l != o && self.loops[o].has(own.header) && own.size < self.loops[o].size)
            })
            .max_by_key(|&l| self.loops[l].size)
    }

    fn cover(&self, at: At, end: At, stops: &[At]) -> Vec<At> {
        let mut seen = HashSet::from_iter([at]);
        let mut out = vec![at];
        let mut stack = successors(self.f.blocks[at as usize].end).to_vec();
        while let Some(b) = stack.pop() {
            if b == end || stops.contains(&b) || !seen.insert(b) {
                continue;
            }
            out.push(b);
            stack.extend(successors(self.f.blocks[b as usize].end));
        }
        out
    }

    fn bag(&self, blocks: &[At], marks: &[u64]) -> Vec<u64> {
        let mut out = Vec::new();
        for &b in blocks {
            let block = &self.f.blocks[b as usize];
            out.extend(block.body.iter().filter(|v| self.live[v.0 as usize]).map(|v| marks[v.0 as usize]));
            if let End::If(c, ..) = block.end {
                out.push(marks[c.0 as usize]);
            }
        }
        out.sort_unstable();
        out
    }

    fn items(&self, chain: &[At], level: Option<usize>, stops: &[At]) -> Vec<Item> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < chain.len() {
            let at = chain[i];
            let around = self.under(at, level);
            let round = around.filter(|&l| self.loops[l].header == at);
            let count = match round {
                Some(l) => chain[i..].iter().take_while(|&&b| self.loops[l].has(b)).count(),
                None => 1,
            };
            let blocks = chain[i..i + count].to_vec();
            i += count;
            let end = chain.get(i).copied().unwrap_or(self.next[blocks[count - 1] as usize]);
            let all = self.cover(at, end, stops);
            let (near, form) = (self.bag(&all, &self.near), self.bag(&all, &self.form));
            out.push(Item { at, blocks, round, odd: around.is_some() && round.is_none(), near, form });
        }
        out
    }
}

fn alike(x: &Item, y: &Item) -> u32 {
    if x.odd || y.odd || x.round.is_some() != y.round.is_some() {
        return 0;
    }
    let (small, large) = (x.near.len().min(y.near.len()), x.near.len().max(y.near.len()));
    if large == 0 {
        return 1;
    }
    let near = overlap(&x.near, &y.near);
    if near * 3 < small || near * 10 < large || near == 0 {
        return 0;
    }
    (1 + near + 2 * overlap(&x.form, &y.form)) as u32
}

fn likeness(xs: &[Item], ys: &[Item]) -> usize {
    let all = |items: &[Item]| {
        let mut out: Vec<u64> = items.iter().flat_map(|i| i.near.iter().chain(&i.form)).copied().collect();
        out.sort_unstable();
        out
    };
    overlap(&all(xs), &all(ys))
}

struct Twins<'s> {
    a: &'s Side,
    b: &'s Side,
    close: bool,
    to_b: Vec<At>,
    to_a: Vec<At>,
    turned: HashSet<At>,
}

impl<'s> Twins<'s> {
    fn of(a: &'s Side, b: &'s Side, close: bool) -> Self {
        let mut twins =
            Self { a, b, close, to_b: vec![NONE; a.f.blocks.len()], to_a: vec![NONE; b.f.blocks.len()], turned: HashSet::default() };
        let xs = a.items(&a.chain(0, &[]), None, &[]);
        let ys = b.items(&b.chain(0, &[]), None, &[]);
        twins.walk(&xs, &ys, &mut Vec::new(), &mut Vec::new(), true);
        twins
    }

    fn apart(a: &'s Side, b: &'s Side) -> Self {
        let mut twins =
            Self { a, b, close: false, to_b: vec![NONE; a.f.blocks.len()], to_a: vec![NONE; b.f.blocks.len()], turned: HashSet::default() };
        (twins.to_b[0], twins.to_a[0]) = (0, 0);
        twins
    }

    fn walk(&mut self, xs: &[Item], ys: &[Item], sa: &mut Vec<At>, sb: &mut Vec<At>, forced: bool) {
        let skip = usize::from(forced && !xs.is_empty() && !ys.is_empty());
        let mut pairs: Vec<(usize, usize)> = (0..skip).map(|k| (k, k)).collect();
        let rest = aligned(xs.len() - skip, ys.len() - skip, |i, j| alike(&xs[i + skip], &ys[j + skip]));
        pairs.extend(rest.into_iter().map(|(i, j)| (i + skip, j + skip)));
        pairs.push((xs.len(), ys.len()));
        let (mut i0, mut j0) = (0, 0);
        for (i, j) in pairs {
            self.nest(&xs[i0..i], &ys[j0..j], sa, sb);
            if i < xs.len() {
                self.join(&xs[i], &ys[j], sa, sb);
            }
            (i0, j0) = (i + 1, j + 1);
        }
    }

    fn join(&mut self, x: &Item, y: &Item, sa: &mut Vec<At>, sb: &mut Vec<At>) {
        match (x.round, y.round) {
            (Some(l), Some(m)) => {
                sa.push(x.at);
                sb.push(y.at);
                let xs = self.a.items(&x.blocks, Some(l), sa);
                let ys = self.b.items(&y.blocks, Some(m), sb);
                self.walk(&xs, &ys, sa, sb, true);
                sa.pop();
                sb.pop();
            }
            (None, None) => {
                let free = self.to_b[x.at as usize] == NONE && self.to_a[y.at as usize] == NONE;
                if free {
                    self.to_b[x.at as usize] = y.at;
                    self.to_a[y.at as usize] = x.at;
                    self.arms(x.at, y.at, sa, sb);
                }
            }
            _ => {}
        }
    }

    fn arms(&mut self, x: At, y: At, sa: &mut Vec<At>, sb: &mut Vec<At>) {
        let (End::If(_, xa, xb), End::If(_, ya, yb)) = (self.a.f.blocks[x as usize].end, self.b.f.blocks[y as usize].end) else {
            return;
        };
        sa.push(self.a.next[x as usize]);
        sb.push(self.b.next[y as usize]);
        let [p, q] = [xa, xb].map(|to| self.a.items(&self.a.chain(to, sa), self.a.inner[x as usize], sa));
        let [r, s] = [ya, yb].map(|to| self.b.items(&self.b.chain(to, sb), self.b.inner[y as usize], sb));
        let straight = likeness(&p, &r) + likeness(&q, &s);
        let crossed = likeness(&p, &s) + likeness(&q, &r);
        let (r, s) = if crossed > straight {
            self.turned.insert(x);
            (s, r)
        } else {
            (r, s)
        };
        self.walk(&p, &r, sa, sb, false);
        self.walk(&q, &s, sa, sb, false);
        sa.pop();
        sb.pop();
    }

    fn nest(&mut self, xs: &[Item], ys: &[Item], sa: &mut Vec<At>, sb: &mut Vec<At>) {
        if xs.is_empty() || ys.is_empty() {
            return;
        }
        let total: usize = ys.iter().map(|y| y.near.len() + y.form.len()).sum();
        let mut best: Option<(usize, At, Vec<Item>)> = None;
        for x in xs.iter().filter(|x| x.round.is_none() && !x.odd) {
            let End::If(c, yes, no) = self.a.f.blocks[x.at as usize].end else { continue };
            if !chosen(&self.a.f, c) {
                continue;
            }
            let join = self.a.next[x.at as usize];
            sa.push(join);
            for arm in [yes, no] {
                let items = self.a.items(&self.a.chain(arm, sa), self.a.inner[x.at as usize], sa);
                let score = likeness(&items, ys);
                if score * 2 >= total && score != 0 && best.as_ref().is_none_or(|held| held.0 < score) {
                    best = Some((score, join, items));
                }
            }
            sa.pop();
        }
        if let Some((_, join, items)) = best {
            sa.push(join);
            self.walk(&items, ys, sa, sb, false);
            sa.pop();
            return;
        }
        if self.close {
            return;
        }
        let total: usize = xs.iter().map(|x| x.near.len() + x.form.len()).sum();
        let mut best: Option<(usize, At, Vec<Item>)> = None;
        for y in ys.iter().filter(|y| y.round.is_none() && !y.odd) {
            let End::If(c, yes, no) = self.b.f.blocks[y.at as usize].end else { continue };
            if !chosen(&self.b.f, c) {
                continue;
            }
            let join = self.b.next[y.at as usize];
            sb.push(join);
            for arm in [yes, no] {
                let items = self.b.items(&self.b.chain(arm, sb), self.b.inner[y.at as usize], sb);
                let score = likeness(xs, &items);
                if score * 2 >= total && score != 0 && best.as_ref().is_none_or(|held| held.0 < score) {
                    best = Some((score, join, items));
                }
            }
            sb.pop();
        }
        if let Some((_, join, items)) = best {
            sb.push(join);
            self.walk(xs, &items, sa, sb, false);
            sb.pop();
        }
    }

    fn bodies(&self, xs: &[V], ys: &[V]) -> Vec<(usize, usize)> {
        let (a, b) = (self.a, self.b);
        let weight = |i: usize, j: usize| {
            let (x, y) = (xs[i].0 as usize, ys[j].0 as usize);
            let (p, q) = (&a.f.insts[x], &b.f.insts[y]);
            let same = kind(p.op) == kind(q.op)
                && p.ty == q.ty
                && p.args.len() == q.args.len()
                && p.args.iter().zip(&q.args).all(|(&s, &t)| a.f.ty(s) == b.f.ty(t))
                && (!self.close || !p.op.fixed_read() || p.op == q.op && a.exact[x] == b.exact[y]);
            if !same || a.near[x] != b.near[y] {
                0
            } else if a.exact[x] == b.exact[y] {
                24
            } else if a.form[x] == b.form[y] {
                16
            } else {
                8
            }
        };
        let pairs = aligned(xs.len(), ys.len(), weight);
        let mut out = Vec::with_capacity(pairs.len());
        let mut k = 0;
        while k < pairs.len() {
            let mut end = k + 1;
            while end < pairs.len() && pairs[end] == (pairs[end - 1].0 + 1, pairs[end - 1].1 + 1) {
                end += 1;
            }
            let (first, last) = (pairs[k], pairs[end - 1]);
            let edge = first.0 == 0 || first.1 == 0 || last.0 + 1 == xs.len() || last.1 + 1 == ys.len();
            let total: u32 = pairs[k..end].iter().map(|&(i, j)| weight(i, j)).sum();
            if edge || total >= 24 {
                out.extend_from_slice(&pairs[k..end]);
            }
            k = end;
        }
        out
    }
}

#[derive(Clone, Copy)]
enum Step {
    A(V),
    B(V),
    Both(V, V),
}

struct Site {
    way: Way,
    a: At,
    b: At,
    steps: Vec<Step>,
}

#[derive(Clone, Copy)]
enum Cond {
    Pick,
    One(Way, V),
    Two(V, V, bool),
}

enum Fill {
    One(V, Way, V, At),
    Two(V, V, V, At),
}

struct Looks {
    names: Vec<u64>,
    rounds: Vec<Vec<u64>>,
    uses: Vec<Vec<(V, usize)>>,
}

impl Looks {
    fn of(weave: &Weave<'_>, twins: &Twins<'_>, way: Way) -> Self {
        let side = weave.side(way);
        let name = |k: usize| {
            let (v, inst) = (V(k as u32), &side.f.insts[k]);
            match (inst.op, way) {
                (Op::Phi, Way::A) => digest(&(inst.ty, inst.home)),
                (Op::Phi, _) => digest(&(inst.ty, twins.to_a[inst.home as usize])),
                (_, Way::A) if weave.wed.contains_key(&v) => digest(&("wed", v)),
                (_, Way::B) if weave.mates.contains_key(&v) => digest(&("wed", weave.mates[&v])),
                _ => digest(&(kind(inst.op), inst.ty)),
            }
        };
        let count = side.f.insts.len();
        let names: Vec<u64> = (0..count).map(name).collect();
        let mut uses: Vec<Vec<(V, usize)>> = vec![Vec::new(); count];
        for k in (0..count).filter(|&k| side.live[k]) {
            let inst = &side.f.insts[k];
            for (n, a) in inst.args.iter().enumerate() {
                let at = if inst.op.commutes() || inst.op == Op::Phi { 0 } else { n };
                uses[a.0 as usize].push((V(k as u32), at));
            }
        }
        let mut rounds = vec![names.clone()];
        for _ in 0..LOOKS {
            let last = &rounds[rounds.len() - 1];
            let next = (0..count)
                .map(|k| {
                    let inst = &side.f.insts[k];
                    let anchored = inst.home != NOWHERE && inst.op != Op::Phi;
                    if !side.live[k] || anchored || inst.args.is_empty() {
                        return names[k];
                    }
                    let mut of: Vec<u64> = inst.args.iter().map(|a| last[a.0 as usize]).collect();
                    if inst.op.commutes() || inst.op == Op::Phi {
                        of.sort_unstable();
                    }
                    digest(&(names[k], of))
                })
                .collect();
            rounds.push(next);
        }
        Self { names, rounds, uses }
    }

    fn phi(&self, side: &Side, v: V) -> Vec<u64> {
        let mut out = Vec::new();
        for (n, round) in self.rounds.iter().enumerate() {
            out.push(digest(&(0, n, round[v.0 as usize])));
            out.extend(side.f.args(v).iter().map(|a| digest(&(1, n, round[a.0 as usize]))));
        }
        for &(user, at) in &self.uses[v.0 as usize] {
            let own = self.names[user.0 as usize];
            out.push(digest(&(2, at, own)));
            out.push(digest(&(3, at, self.rounds[2][user.0 as usize])));
            out.extend(self.uses[user.0 as usize].iter().map(|&(next, to)| digest(&(4, at, own, to, self.names[next.0 as usize]))));
        }
        out.sort_unstable();
        out
    }
}

struct Weave<'s> {
    a: &'s Side,
    b: &'s Side,
    code: &'s [u8],
    m: Func,
    pick: V,
    close: bool,
    counts: [usize; 2],
    sites: Vec<Site>,
    heads: [Vec<At>; 2],
    conds: HashMap<At, Cond>,
    wed: HashMap<V, V>,
    mates: HashMap<V, V>,
    spot: [HashMap<V, At>; 2],
    held: [HashMap<V, V>; 2],
    g: Graph,
    fronts: Vec<Vec<At>>,
    wide: HashMap<At, Rc<HashSet<At>>>,
    loose: [Vec<bool>; 2],
    fixed: [HashMap<V, V>; 2],
    moving: HashMap<(Way, V, At), V>,
    pairs: HashMap<(V, V, At), V>,
    gauges: HashMap<(V, V), (u32, u32)>,
    singles: HashMap<(Way, V, At), V>,
    doubles: HashMap<(V, V, At), V>,
    pending: Vec<Fill>,
    old: [&'s [Vec<u32>]; 2],
    columns: Vec<[Option<Vec<u32>>; 2]>,
}

impl<'s> Weave<'s> {
    fn new(a: &'s Side, b: &'s Side, old: [&'s [Vec<u32>]; 2], counts: [usize; 2], code: &'s [u8], close: bool) -> Self {
        let mut m = Func::default();
        m.by_slot = a.f.by_slot;
        let which = m.u(Op::Push(WHICH), &[]);
        let own = m.word(counts[0] as u32);
        let pick = m.b(Op::UCmp(if close { Cmp::Eq } else { Cmp::Ge }), &[which, own]);
        Self {
            a,
            b,
            code,
            m,
            pick,
            close,
            counts,
            sites: Vec::new(),
            heads: [vec![NONE; a.f.blocks.len()], vec![NONE; b.f.blocks.len()]],
            conds: HashMap::default(),
            wed: HashMap::default(),
            mates: HashMap::default(),
            spot: Default::default(),
            held: Default::default(),
            g: Graph::default(),
            fronts: Vec::new(),
            wide: HashMap::default(),
            loose: Default::default(),
            fixed: Default::default(),
            moving: HashMap::default(),
            pairs: HashMap::default(),
            gauges: HashMap::default(),
            singles: HashMap::default(),
            doubles: HashMap::default(),
            pending: Vec::new(),
            old,
            columns: Vec::new(),
        }
    }

    fn side(&self, way: Way) -> &'s Side {
        if way == Way::B { self.b } else { self.a }
    }

    fn site(&mut self, way: Way, a: At, b: At) -> At {
        self.sites.push(Site { way, a, b, steps: Vec::new() });
        self.m.block()
    }

    fn step(&mut self, at: At, step: Step) {
        match step {
            Step::A(v) => {
                self.spot[0].insert(v, at);
            }
            Step::B(v) => {
                self.spot[1].insert(v, at);
            }
            Step::Both(v, w) => {
                self.spot[0].insert(v, at);
                self.spot[1].insert(w, at);
                self.marry(v, w);
            }
        }
        self.sites[at as usize].steps.push(step);
    }

    fn marry(&mut self, x: V, y: V) {
        self.wed.insert(x, y);
        self.mates.insert(y, x);
    }

    fn couple(&self, way: Way, v: V) -> Option<(V, V)> {
        match way {
            _ if self.close => None,
            Way::B => self.mates.get(&v).map(|&x| (x, v)),
            _ => self.wed.get(&v).map(|&y| (v, y)),
        }
    }

    fn marry_phis(&mut self, twins: &Twins<'s>) {
        let looks = [Way::A, Way::B].map(|way| Looks::of(self, twins, way));
        for &x in &self.a.g.order {
            let y = twins.to_b[x as usize];
            if y == NONE {
                continue;
            }
            let phis = |side: &Side, looks: &Looks, b: At| -> Vec<(V, Vec<u64>)> {
                let live = side.f.blocks[b as usize].phis.iter().filter(|v| side.live[v.0 as usize]);
                live.map(|&v| (v, looks.phi(side, v))).collect()
            };
            let (xs, ys) = (phis(self.a, &looks[0], x), phis(self.b, &looks[1], y));
            let mut pairs: Vec<(usize, usize, usize)> = Vec::new();
            for (i, (v, p)) in xs.iter().enumerate() {
                for (j, (w, q)) in ys.iter().enumerate() {
                    if self.a.f.ty(*v) == self.b.f.ty(*w) {
                        pairs.push((overlap(p, q), i, j));
                    }
                }
            }
            pairs.sort_unstable_by_key(|&(score, i, j)| (std::cmp::Reverse(score), i, j));
            let (mut left, mut right) = (vec![true; xs.len()], vec![true; ys.len()]);
            for (_, i, j) in pairs {
                if left[i] && right[j] {
                    (left[i], right[j]) = (false, false);
                    self.marry(xs[i].0, ys[j].0);
                }
            }
        }
    }

    fn lay(&mut self, twins: &Twins<'s>) {
        for &x in &self.a.g.order {
            let y = twins.to_b[x as usize];
            let head = if y == NONE { self.site(Way::A, x, NONE) } else { self.site(Way::Both, x, y) };
            self.heads[0][x as usize] = head;
            if y != NONE {
                self.heads[1][y as usize] = head;
            }
        }
        for &y in &self.b.g.order {
            if twins.to_a[y as usize] == NONE {
                self.heads[1][y as usize] = self.site(Way::B, NONE, y);
            }
        }
        for &x in &self.a.g.order {
            let y = twins.to_b[x as usize];
            let head = self.heads[0][x as usize];
            if y == NONE {
                for v in self.a.body(x) {
                    self.step(head, Step::A(v));
                }
                self.leave(Way::A, x, head);
            } else {
                let tail = self.together(twins, x, y, head);
                self.part(twins, x, y, tail);
            }
        }
        for &y in &self.b.g.order {
            if twins.to_a[y as usize] == NONE {
                let head = self.heads[1][y as usize];
                for v in self.b.body(y) {
                    self.step(head, Step::B(v));
                }
                self.leave(Way::B, y, head);
            }
        }
    }

    fn together(&mut self, twins: &Twins<'s>, x: At, y: At, head: At) -> At {
        let (xs, ys) = (self.a.body(x), self.b.body(y));
        let mut pairs = twins.bodies(&xs, &ys);
        pairs.push((xs.len(), ys.len()));
        let (mut i, mut j, mut at) = (0, 0, head);
        for (p, q) in pairs {
            if i < p || j < q {
                let join = self.site(Way::Both, x, y);
                let mut yes = join;
                if j < q {
                    yes = self.site(Way::B, x, y);
                    for &v in &ys[j..q] {
                        self.step(yes, Step::B(v));
                    }
                }
                let mut no = join;
                if i < p {
                    no = self.site(Way::A, x, y);
                    for &v in &xs[i..p] {
                        self.step(no, Step::A(v));
                    }
                }
                self.conds.insert(at, Cond::Pick);
                self.m.end(at, End::If(self.pick, yes, no));
                for arm in [yes, no] {
                    if arm != join {
                        self.m.end(arm, End::Jump(join));
                    }
                }
                at = join;
            }
            if p < xs.len() {
                self.step(at, Step::Both(xs[p], ys[q]));
            }
            (i, j) = (p + 1, q + 1);
        }
        at
    }

    fn leave(&mut self, way: Way, from: At, at: At) {
        let heads = &self.heads[way as usize];
        let end = match self.side(way).f.blocks[from as usize].end {
            End::Jump(to) => End::Jump(heads[to as usize]),
            End::If(c, yes, no) => {
                self.conds.insert(at, Cond::One(way, c));
                End::If(self.pick, heads[yes as usize], heads[no as usize])
            }
            end => end,
        };
        self.m.end(at, end);
    }

    fn fork(&mut self, at: At, p: At, q: At) {
        let (no, yes) = (self.heads[0][p as usize], self.heads[1][q as usize]);
        if yes == no {
            self.m.end(at, End::Jump(yes));
        } else {
            self.conds.insert(at, Cond::Pick);
            self.m.end(at, End::If(self.pick, yes, no));
        }
    }

    fn toward(&mut self, x: At, y: At, p: At, q: At) -> At {
        let (no, yes) = (self.heads[0][p as usize], self.heads[1][q as usize]);
        if yes == no {
            return yes;
        }
        let at = self.site(Way::Both, x, y);
        self.fork(at, p, q);
        at
    }

    fn apart(&mut self, way: Way, x: At, y: At) -> At {
        let from = if way == Way::A { x } else { y };
        if let End::Jump(to) = self.side(way).f.blocks[from as usize].end {
            return self.heads[way as usize][to as usize];
        }
        let at = self.site(way, x, y);
        self.leave(way, from, at);
        at
    }

    fn part(&mut self, twins: &Twins<'s>, x: At, y: At, at: At) {
        match (self.a.f.blocks[x as usize].end, self.b.f.blocks[y as usize].end) {
            (End::Stop, End::Stop) => {
                self.m.end(at, End::Stop);
                return;
            }
            (End::Jump(p), End::Jump(q)) => {
                self.fork(at, p, q);
                return;
            }
            (End::If(c, p, r), End::If(d, q, s)) => {
                let flip = twins.turned.contains(&x);
                let (q, s) = if flip { (s, q) } else { (q, s) };
                let meets = |p: At, q: At| self.heads[0][p as usize] == self.heads[1][q as usize];
                if meets(p, q) || meets(r, s) {
                    let (yes, no) = (self.toward(x, y, p, q), self.toward(x, y, r, s));
                    self.conds.insert(at, Cond::Two(c, d, flip));
                    self.m.end(at, End::If(self.pick, yes, no));
                    return;
                }
            }
            _ => {}
        }
        let (yes, no) = (self.apart(Way::B, x, y), self.apart(Way::A, x, y));
        if yes == no {
            self.m.end(at, End::Jump(yes));
        } else {
            self.conds.insert(at, Cond::Pick);
            self.m.end(at, End::If(self.pick, yes, no));
        }
    }

    fn survey(&mut self) {
        self.g = Graph::of(&self.m);
        self.fronts = vec![Vec::new(); self.m.blocks.len()];
        for &b in &self.g.order {
            let preds = &self.m.blocks[b as usize].preds;
            if preds.len() < 2 {
                continue;
            }
            for &p in preds {
                let mut at = p;
                while at != self.g.idom[b as usize] {
                    if !self.fronts[at as usize].contains(&b) {
                        self.fronts[at as usize].push(b);
                    }
                    at = self.g.idom[at as usize];
                }
            }
        }
        for way in [Way::A, Way::B] {
            let side = self.side(way);
            let mut loose = vec![false; side.f.insts.len()];
            for (k, inst) in side.f.insts.iter().enumerate() {
                if side.live[k] && inst.home != NOWHERE {
                    let at = self.home(way, V(k as u32));
                    loose[k] = !self.fronts[at as usize].is_empty();
                }
            }
            let mut again = true;
            while again {
                again = false;
                for (k, inst) in side.f.insts.iter().enumerate() {
                    if side.live[k] && !loose[k] && inst.home == NOWHERE && inst.args.iter().any(|a| loose[a.0 as usize]) {
                        loose[k] = true;
                        again = true;
                    }
                }
            }
            self.loose[way as usize] = loose;
        }
    }

    fn home(&self, way: Way, v: V) -> At {
        let inst = &self.side(way).f.insts[v.0 as usize];
        if inst.op == Op::Phi { self.heads[way as usize][inst.home as usize] } else { self.spot[way as usize][&v] }
    }

    fn taken(&self, from: At, to: At) -> Way {
        let way = self.sites[from as usize].way;
        if way != Way::Both {
            return way;
        }
        match (self.conds.get(&from), self.m.blocks[from as usize].end) {
            (Some(Cond::Pick), End::If(_, yes, _)) => {
                if yes == to {
                    Way::B
                } else {
                    Way::A
                }
            }
            _ => Way::Both,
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

    fn nearest(&mut self, d: At, at: At) -> Option<At> {
        let fronts = self.iterated(d);
        let mut z = at;
        loop {
            if z == d || fronts.contains(&z) {
                return Some(z);
            }
            if z == 0 {
                return None;
            }
            z = self.g.idom[z as usize];
        }
    }

    fn single(&mut self, way: Way, v: V, z: At) -> V {
        if let Some(&phi) = self.singles.get(&(way, v, z)) {
            return phi;
        }
        let ty = self.side(way).f.ty(v);
        let phi = self.m.phi(z, ty);
        self.singles.insert((way, v, z), phi);
        self.pending.push(Fill::One(phi, way, v, z));
        phi
    }

    fn double(&mut self, x: V, y: V, z: At) -> V {
        if let Some(&phi) = self.doubles.get(&(x, y, z)) {
            return phi;
        }
        let phi = self.m.phi(z, self.a.f.ty(x));
        self.doubles.insert((x, y, z), phi);
        self.pending.push(Fill::Two(phi, x, y, z));
        phi
    }

    fn reach(&mut self, way: Way, v: V, at: At) -> V {
        let side = self.side(way);
        let d = self.home(way, v);
        let near = self.nearest(d, at);
        if let Some((x, y)) = self.couple(way, v) {
            return match near {
                Some(z) if z == d && side.f.op(v) != Op::Phi => self.held[way as usize][&v],
                Some(z) => self.double(x, y, z),
                None => self.m.undef(side.f.ty(v)),
            };
        }
        match near {
            Some(z) if z == d => {
                if side.f.op(v) == Op::Phi { self.single(way, v, d) } else { self.held[way as usize][&v] }
            }
            Some(z) => self.single(way, v, z),
            None => self.m.undef(side.f.ty(v)),
        }
    }

    fn known(&self, way: Way, v: V, at: At) -> Option<V> {
        if self.loose[way as usize][v.0 as usize] {
            self.moving.get(&(way, v, at)).copied()
        } else {
            self.fixed[way as usize].get(&v).copied()
        }
    }

    fn keep(&mut self, way: Way, v: V, at: At, to: V) {
        if self.loose[way as usize][v.0 as usize] {
            self.moving.insert((way, v, at), to);
        } else {
            self.fixed[way as usize].insert(v, to);
        }
    }

    fn translated(&self, way: Way, op: Op) -> Op {
        let side = self.side(way);
        match op {
            Op::Literal(k) => Op::Literal(side.numbers[usize::from(k)]),
            Op::Table { at, count } => Op::Table { at: at + side.code, count },
            op => op,
        }
    }

    fn made(&mut self, op: Op, ty: Ty, exact: bool, args: &[V]) -> V {
        let was = std::mem::replace(&mut self.m.exact, exact);
        let v = self.m.pure(op, ty, args);
        self.m.exact = was;
        v
    }

    fn one(&mut self, way: Way, v: V, at: At) -> V {
        let side = self.side(way);
        let mut stack = vec![v];
        while let Some(&top) = stack.last() {
            if self.known(way, top, at).is_some() {
                stack.pop();
                continue;
            }
            let inst = &side.f.insts[top.0 as usize];
            let to = if inst.home != NOWHERE {
                self.reach(way, top, at)
            } else if !self.close
                && let Some(c) = column_in(&side.f, top)
            {
                let mut held = [None, None];
                held[way as usize] = Some(self.old[way as usize][c].clone());
                self.column(held, inst.ty)
            } else {
                let before = stack.len();
                stack.extend(inst.args.iter().copied().filter(|&a| self.known(way, a, at).is_none()));
                if stack.len() > before {
                    continue;
                }
                let args: Args = inst.args.iter().map(|&a| self.known(way, a, at).unwrap()).collect();
                self.made(self.translated(way, inst.op), inst.ty, inst.exact, &args)
            };
            self.keep(way, top, at, to);
            stack.pop();
        }
        self.known(way, v, at).unwrap()
    }

    fn column(&mut self, held: [Option<Vec<u32>>; 2], ty: Ty) -> V {
        if self.close {
            let [first, second] = held.map(|all| all.map(|all| self.m.pure(Op::Const(all[0]), ty, &[])));
            return match (first, second) {
                (Some(first), Some(second)) => self.m.select(self.pick, second, first),
                (first, second) => first.or(second).unwrap(),
            };
        }
        let fits = |all: &[Option<Vec<u32>>; 2]| all.iter().zip(&held).all(|(a, b)| a.is_none() || b.is_none() || a == b);
        let at = self.columns.iter().position(fits).unwrap_or_else(|| {
            self.columns.push([None, None]);
            self.columns.len() - 1
        });
        for (all, own) in self.columns[at].iter_mut().zip(held) {
            *all = all.take().or(own);
        }
        let of = [CONSTANTS as u8, CONSTANTS as u8 + 1, COLUMN].map(|k| self.m.u(Op::Push(k), &[]));
        let row = Op::Title { dwords: 4, offset: (at / 4 * 16) as i32, wide: true };
        let row = self.m.pure(row, Ty::Words(4), &of);
        let word = self.m.part(row, (at % 4) as u8);
        match ty {
            Ty::Half => {
                let x = self.m.cast(word, Ty::F32);
                self.m.pure(Op::ToHalf, Ty::Half, &[x])
            }
            ty => self.m.cast(word, ty),
        }
    }

    fn values(&self, way: Way, v: V) -> Option<Vec<u32>> {
        let f = &self.side(way).f;
        if !matches!(f.ty(v), Ty::U32 | Ty::F32 | Ty::Half) {
            return None;
        }
        match f.constant(v) {
            Some(bits) => Some(vec![bits; self.counts[way as usize]]),
            None if self.close => None,
            None => column_in(f, v).map(|c| self.old[way as usize][c].clone()),
        }
    }

    fn equal_tables(&self, p: Op, q: Op) -> bool {
        let (Op::Table { at: a, count: n }, Op::Table { at: b, count: m }) = (self.translated(Way::A, p), self.translated(Way::B, q)) else {
            return false;
        };
        if (a, n) == (b, m) {
            return true;
        }
        let words = |at: u32| self.code.get(4 * at as usize..4 * (at as usize + usize::from(n)));
        n == m && words(a).is_some() && words(a) == words(b)
    }

    fn single_both(&self, x: V, y: V) -> bool {
        self.couple(Way::A, x).is_none() && self.couple(Way::B, y).is_none()
    }

    fn same(&self, x: V, y: V) -> bool {
        let (p, q) = (&self.a.f.insts[x.0 as usize], &self.b.f.insts[y.0 as usize]);
        if p.op == Op::Undef || q.op == Op::Undef {
            return true;
        }
        if p.ty != q.ty {
            return false;
        }
        match (p.home == NOWHERE, q.home == NOWHERE) {
            (false, false) if p.op == Op::Phi && q.op == Op::Phi && self.single_both(x, y) => self.home(Way::A, x) == self.home(Way::B, y),
            (false, false) => self.wed.get(&x) == Some(&y),
            (true, true) => {
                p.args.is_empty() && q.args.is_empty() && self.translated(Way::A, p.op) == self.translated(Way::B, q.op)
            }
            _ => false,
        }
    }

    fn facing(&mut self, x: V, y: V, depth: u32) -> Option<(bool, u32, u32)> {
        let (a, b) = (self.a, self.b);
        let (p, q) = (&a.f.insts[x.0 as usize], &b.f.insts[y.0 as usize]);
        if depth == 0
            || p.home != NOWHERE
            || q.home != NOWHERE
            || p.ty != q.ty
            || p.args.is_empty()
            || p.args.len() != q.args.len()
            || !self.close && (column_in(&a.f, x).is_some() || column_in(&b.f, y).is_some())
        {
            return None;
        }
        let level = kind(p.op) == kind(q.op) && (!matches!(p.op, Op::Table { .. }) || self.equal_tables(p.op, q.op));
        let crossed = p.args.len() == 2 && if p.op.commutes() { level } else { swapped(p.op) == Some(q.op) };
        let mut best: Option<(bool, u32, u32)> = None;
        for (turn, on) in [(false, level), (true, crossed)] {
            let plain = !self.close || !p.op.fixed_read();
            if !on || !plain && p.op != q.op {
                continue;
            }
            let n = p.args.len();
            let other = |k: usize| q.args[if turn { n - 1 - k } else { k }];
            if (0..n).any(|k| a.f.ty(p.args[k]) != b.f.ty(other(k))) {
                continue;
            }
            let (mut saved, mut moved) = (1u32, u32::from(!turn && p.op != q.op && !matches!(p.op, Op::Table { .. })));
            let mut fits = true;
            for k in 0..n {
                let (s, m) = self.gauge(p.args[k], other(k), depth - 1);
                fits &= plain || k > 1 || m == 0;
                saved = saved.saturating_add(s);
                moved = moved.saturating_add(m);
            }
            if !fits {
                continue;
            }
            let gain = |s: u32, m: u32| i64::from(s) - i64::from(m);
            if best.is_none_or(|(_, s, m)| gain(saved, moved) > gain(s, m)) {
                best = Some((turn, saved, moved));
            }
        }
        best
    }

    fn gauge(&mut self, x: V, y: V, depth: u32) -> (u32, u32) {
        if self.same(x, y) {
            return (0, 0);
        }
        if let Some(&known) = self.gauges.get(&(x, y)) {
            return known;
        }
        let found = match self.facing(x, y, depth) {
            Some((_, saved, moved)) if moved <= saved => (saved, moved),
            _ => (0, 1),
        };
        self.gauges.insert((x, y), found);
        found
    }

    fn free(&self, way: Way, v: V, z: At) -> bool {
        let side = self.side(way);
        let mut seen = HashSet::default();
        let mut stack = vec![v];
        while let Some(v) = stack.pop() {
            if !seen.insert(v) {
                continue;
            }
            let inst = &side.f.insts[v.0 as usize];
            if inst.home == NOWHERE {
                stack.extend(inst.args.iter().copied());
            } else if self.g.dominates(z, self.home(way, v)) {
                return false;
            }
        }
        true
    }

    fn choose(&mut self, x: V, y: V, at: At) -> V {
        let own = |s: &Site| (s.a, s.b);
        let here = own(&self.sites[at as usize]);
        let mut z = at;
        while own(&self.sites[z as usize]) == here && self.sites[z as usize].way == Way::Both {
            let preds = &self.m.blocks[z as usize].preds;
            let apart = preds.iter().any(|&p| self.taken(p, z) == Way::A) && preds.iter().any(|&p| self.taken(p, z) == Way::B);
            if apart && self.free(Way::A, x, z) && self.free(Way::B, y, z) {
                return self.double(x, y, z);
            }
            if z == 0 {
                break;
            }
            z = self.g.idom[z as usize];
        }
        let (yes, no) = (self.one(Way::B, y, at), self.one(Way::A, x, at));
        self.m.select(self.pick, yes, no)
    }

    fn reach_two(&mut self, x: V, y: V, d: At, at: At) -> V {
        let wed = self.wed.get(&x) == Some(&y) && self.a.f.op(x) != Op::Phi;
        match self.nearest(d, at) {
            Some(z) if z == d && wed => self.held[0][&x],
            Some(z) => self.double(x, y, z),
            None if self.a.f.insts[x.0 as usize].home != NOWHERE && self.home(Way::A, x) == d => self.one(Way::B, y, at),
            None => self.one(Way::A, x, at),
        }
    }

    fn two(&mut self, x: V, y: V, at: At) -> V {
        if let Some(&known) = self.pairs.get(&(x, y, at)) {
            return known;
        }
        let made = self.both(x, y, at);
        self.pairs.insert((x, y, at), made);
        made
    }

    fn both(&mut self, x: V, y: V, at: At) -> V {
        let (a, b) = (self.a, self.b);
        let (p, q) = (&a.f.insts[x.0 as usize], &b.f.insts[y.0 as usize]);
        if p.op == Op::Undef {
            return self.one(Way::B, y, at);
        }
        if q.op == Op::Undef {
            return self.one(Way::A, x, at);
        }
        if self.wed.get(&x) == Some(&y) {
            return self.reach_two(x, y, self.home(Way::A, x), at);
        }
        if p.ty == q.ty
            && let (Some(held), Some(more)) = (self.values(Way::A, x), self.values(Way::B, y))
        {
            let bits = held[0];
            if held.iter().chain(&more).all(|&h| h == bits) {
                return self.m.pure(Op::Const(bits), p.ty, &[]);
            }
            return self.column([Some(held), Some(more)], p.ty);
        }
        if p.home == NOWHERE && q.home == NOWHERE && self.same(x, y) {
            return self.one(Way::A, x, at);
        }
        let head = |s: &Self, way: Way, v: V, op: Op| (op == Op::Phi).then(|| s.home(way, v));
        let joint = match (head(self, Way::A, x, p.op), head(self, Way::B, y, q.op)) {
            (Some(h), Some(k)) if h == k => Some(h),
            (Some(h), Some(k)) if self.g.dominates(h, k) && self.free(Way::A, x, k) => Some(k),
            (Some(h), Some(k)) if self.g.dominates(k, h) && self.free(Way::B, y, h) => Some(h),
            (Some(h), None) if self.free(Way::B, y, h) => Some(h),
            (None, Some(k)) if self.free(Way::A, x, k) => Some(k),
            _ => None,
        };
        if let Some(h) = joint.filter(|&h| self.sites[h as usize].way == Way::Both && self.single_both(x, y)) {
            return self.reach_two(x, y, h, at);
        }
        match self.facing(x, y, DEPTH) {
            Some((turn, saved, moved)) if moved <= saved => {
                let n = p.args.len();
                let args: Args = (0..n)
                    .map(|k| {
                        let other = q.args[if turn { n - 1 - k } else { k }];
                        self.two(p.args[k], other, at)
                    })
                    .collect();
                let (op, args) = self.level(p.op, if turn { p.op } else { q.op }, args);
                self.made(op, p.ty, p.exact || q.exact, &args)
            }
            _ => self.choose(x, y, at),
        }
    }

    fn level(&mut self, p: Op, q: Op, mut args: Args) -> (Op, Args) {
        let (op, first, second) = match (p, q) {
            (Op::Title { dwords, offset: s, wide }, Op::Title { offset: t, .. }) if s != t => {
                let level = (s ^ t) & 15 == 0;
                let low = if level { s & 15 } else { 0 };
                (Op::Title { dwords, offset: low, wide: wide && level }, (s - low) as u32, (t - low) as u32)
            }
            (Op::Block { offset: s, .. }, Op::Block { offset: t, .. }) if s != t => (kind(p), s, t),
            _ => return (self.translated(Way::A, p), args),
        };
        let [held, more] = [(first, 0), (second, 1)].map(|(at, k)| Some(vec![at; self.counts[k]]));
        let by = self.column([held, more], Ty::U32);
        let more = match args.get(2).copied() {
            Some(more) => self.m.u(Op::IAdd, &[more, by]),
            None => by,
        };
        args.truncate(2);
        args.push(more);
        (op, args)
    }

    fn emit(&mut self) {
        for at in self.g.order.clone() {
            for k in 0..self.sites[at as usize].steps.len() {
                let step = self.sites[at as usize].steps[k];
                match step {
                    Step::A(v) => self.lone(Way::A, v, at),
                    Step::B(v) => self.lone(Way::B, v, at),
                    Step::Both(v, w) => {
                        let (p, q) = (&self.a.f.insts[v.0 as usize], &self.b.f.insts[w.0 as usize]);
                        let args: Args = p.args.iter().zip(&q.args).map(|(&s, &t)| self.two(s, t, at)).collect();
                        let (op, args) = self.level(p.op, q.op, args);
                        let to = self.anchored(at, op, p.ty, p.exact || q.exact, &args);
                        self.held[0].insert(v, to);
                        self.held[1].insert(w, to);
                    }
                }
            }
            let c = match self.conds.get(&at).copied() {
                None => continue,
                Some(Cond::Pick) => self.pick,
                Some(Cond::One(way, c)) => self.one(way, c, at),
                Some(Cond::Two(c, d, false)) => self.two(c, d, at),
                Some(Cond::Two(c, d, true)) => {
                    let (yes, no) = (self.one(Way::B, d, at), self.one(Way::A, c, at));
                    let yes = self.m.not(yes);
                    self.m.select(self.pick, yes, no)
                }
            };
            if let End::If(_, yes, no) = self.m.blocks[at as usize].end {
                self.m.blocks[at as usize].end = End::If(c, yes, no);
            }
        }
    }

    fn lone(&mut self, way: Way, v: V, at: At) {
        let inst = &self.side(way).f.insts[v.0 as usize];
        let args: Args = inst.args.iter().map(|&a| self.one(way, a, at)).collect();
        let op = self.translated(way, inst.op);
        let to = self.anchored(at, op, inst.ty, inst.exact, &args);
        self.held[way as usize].insert(v, to);
    }

    fn anchored(&mut self, at: At, op: Op, ty: Ty, exact: bool, args: &[V]) -> V {
        let was = std::mem::replace(&mut self.m.exact, exact);
        let v = self.m.anchor(at, op, ty, args);
        self.m.exact = was;
        v
    }

    fn through(&self, way: Way, v: V, z: At, p: At) -> V {
        let side = self.side(way);
        let inst = &side.f.insts[v.0 as usize];
        if inst.op != Op::Phi || self.heads[way as usize][inst.home as usize] != z {
            return v;
        }
        let site = &self.sites[p as usize];
        let from = if way == Way::A { site.a } else { site.b };
        let k = side.f.blocks[inst.home as usize].preds.iter().position(|&x| x == from).unwrap();
        inst.args[k]
    }

    fn fill(&mut self) {
        while let Some(next) = self.pending.pop() {
            let (phi, z) = match next {
                Fill::One(phi, _, _, z) | Fill::Two(phi, _, _, z) => (phi, z),
            };
            let ty = self.m.ty(phi);
            let mut args = Args::new();
            for p in self.m.blocks[z as usize].preds.clone() {
                let way = self.taken(p, z);
                args.push(match next {
                    Fill::One(_, own, v, _) => {
                        if way == Way::Both || way == own {
                            let v = self.through(own, v, z, p);
                            self.one(own, v, p)
                        } else {
                            self.m.undef(ty)
                        }
                    }
                    Fill::Two(_, x, y, _) => match way {
                        Way::A => {
                            let x = self.through(Way::A, x, z, p);
                            self.one(Way::A, x, p)
                        }
                        Way::B => {
                            let y = self.through(Way::B, y, z, p);
                            self.one(Way::B, y, p)
                        }
                        Way::Both => {
                            let (x, y) = (self.through(Way::A, x, z, p), self.through(Way::B, y, z, p));
                            self.two(x, y, p)
                        }
                    },
                });
            }
            self.m.insts[phi.0 as usize].args = args;
        }
    }
}

pub(super) fn stitch(a: Func, b: Func, count: usize) -> Result<Func, Refused> {
    deep(move || {
        let numbers: Vec<u8> = (0..=u8::MAX).collect();
        let (a, b) = (Side::of(a, numbers.clone(), 0), Side::of(b, numbers, 0));
        weave(&a, &b, [&[], &[]], [count, 1], &[], true, false).map(|made| made.0)
    })
}

pub(super) fn parted(mut f: Func) -> Func {
    for _ in 0..ROUNDS {
        if part_choices(&mut f) == 0 {
            break;
        }
        f = pass::rebuild(&f);
    }
    pass::clean(f)
}

fn weave(
    a: &Side,
    b: &Side,
    old: [&[Vec<u32>]; 2],
    counts: [usize; 2],
    code: &[u8],
    close: bool,
    alone: bool,
) -> Result<(Func, Vec<Vec<u32>>), Refused> {
    let twins = if alone { Twins::apart(a, b) } else { Twins::of(a, b, close) };
    let mut w = Weave::new(a, b, old, counts, code, close);
    w.lay(&twins);
    if !close {
        w.marry_phis(&twins);
    }
    w.survey();
    if !w.g.reducible(&w.m) {
        return refuse("two programs whose loops cross");
    }
    w.emit();
    w.fill();
    if w.columns.len() > MOST_COLUMNS {
        return refuse("more constants than a variant has room for");
    }
    super::family::sound::check(&w.m)?;
    let columns = w.columns.into_iter().map(|held| {
        let sides = held.into_iter().zip(counts);
        sides.flat_map(|(own, count)| own.unwrap_or_else(|| vec![0; count])).collect()
    });
    let columns = columns.collect();
    Ok((pass::clean(w.m), columns))
}

fn seat_together(f: &mut Func) -> usize {
    let g = Graph::of(f);
    let live = needed(f, &g.order);
    let mut swaps: HashMap<V, V> = HashMap::default();
    for &b in &g.order {
        let mut kept: Vec<(V, Args)> = Vec::new();
        for p in f.blocks[b as usize].phis.clone() {
            if !live[p.0 as usize] {
                continue;
            }
            let own = f.insts[p.0 as usize].args.clone();
            let fits = |all: &Args| all.iter().zip(&own).all(|(&a, &b)| a == b || f.undefined(a) || f.undefined(b));
            let Some((seat, all)) = kept.iter_mut().find(|(q, all)| f.ty(*q) == f.ty(p) && fits(all)) else {
                kept.push((p, own));
                continue;
            };
            for (a, &b) in all.iter_mut().zip(&own) {
                if f.undefined(*a) {
                    *a = b;
                }
            }
            swaps.insert(p, *seat);
        }
        for (p, all) in kept {
            f.insts[p.0 as usize].args = all;
        }
    }
    swap_uses(f, &swaps, |_| true, &HashSet::default());
    swaps.len()
}

fn weight(op: Op) -> u32 {
    match op {
        Op::Title { .. } | Op::Block { .. } | Op::QuerySize(_) => 4,
        Op::Part(_) | Op::Bits | Op::ToHalf | Op::FromHalf | Op::CutHalf | Op::FNeg | Op::FAbs => 0,
        Op::Push(_) | Op::Input(_) | Op::Literal(_) | Op::Const(_) | Op::Undef => 0,
        Op::Rcp | Op::Rsq | Op::Sqrt | Op::Exp2 | Op::Log2 | Op::Sin | Op::Cos | Op::Table { .. } | Op::OneOf => 2,
        _ => 1,
    }
}

fn own_cone(f: &Func, users: &[u32], root: V, out: &mut HashSet<V>) -> u32 {
    let mut seen: HashMap<V, u32> = HashMap::default();
    let mut stack = vec![root];
    let mut cost = 0;
    while let Some(v) = stack.pop() {
        let n = seen.entry(v).or_default();
        *n += 1;
        let inst = &f.insts[v.0 as usize];
        if inst.home != NOWHERE || *n != users[v.0 as usize] {
            continue;
        }
        cost += weight(inst.op);
        out.insert(v);
        stack.extend(inst.args.iter().copied());
    }
    cost
}

struct Choice {
    v: V,
    cond: V,
    flip: bool,
    first: usize,
}

fn cone(f: &Func, v: V, mut visit: impl FnMut(V) -> bool) {
    let mut seen = HashSet::default();
    let mut stack = vec![v];
    while let Some(v) = stack.pop() {
        if seen.insert(v) && visit(v) && f.insts[v.0 as usize].home == NOWHERE {
            stack.extend(f.args(v).iter().copied());
        }
    }
}

fn first_uses(f: &Func, live: &[bool], b: At) -> HashMap<V, usize> {
    let mut first: HashMap<V, usize> = HashMap::default();
    for (n, &user) in f.blocks[b as usize].body.iter().enumerate() {
        if !live[user.0 as usize] {
            continue;
        }
        for &a in f.args(user) {
            cone(f, a, |v| {
                let fresh = !first.contains_key(&v);
                first.entry(v).or_insert(n);
                fresh
            });
        }
    }
    first
}

fn heavy_choices(f: &Func, live: &[bool], late: &[At], order: &[At]) -> HashMap<At, Vec<Choice>> {
    let mut users = vec![0u32; f.insts.len()];
    for (inst, _) in f.insts.iter().zip(live).filter(|(_, on)| **on) {
        inst.args.iter().chain(&inst.guard).for_each(|a| users[a.0 as usize] += 1);
    }
    for &b in order {
        if let End::If(c, ..) = f.blocks[b as usize].end {
            users[c.0 as usize] += 1;
        }
    }
    let mut firsts: HashMap<At, HashMap<V, usize>> = HashMap::default();
    let mut found: HashMap<At, Vec<Choice>> = HashMap::default();
    let mut inside: HashSet<V> = HashSet::default();
    for k in (0..f.insts.len()).rev() {
        let (v, b) = (V(k as u32), late[k]);
        if !live[k] || f.op(v) != Op::Select || b == NONE || inside.contains(&v) || !chosen(f, f.args(v)[0]) {
            continue;
        }
        let mut own = HashSet::default();
        let cost = own_cone(f, &users, f.args(v)[1], &mut own) + own_cone(f, &users, f.args(v)[2], &mut own);
        if cost < HEAVY {
            continue;
        }
        let known = firsts.entry(b).or_insert_with(|| first_uses(f, live, b));
        let first = known.get(&v).copied().unwrap_or(f.blocks[b as usize].body.len());
        let held = found.entry(b).or_default();
        let mut clash = false;
        for other in held.iter().filter(|other| other.first == first) {
            cone(f, other.v, |a| {
                clash |= a == v;
                !clash
            });
        }
        if clash {
            continue;
        }
        inside.extend(own);
        let (mut cond, mut flip) = (f.args(v)[0], false);
        while f.op(cond) == Op::BNot {
            (cond, flip) = (f.args(cond)[0], !flip);
        }
        held.push(Choice { v, cond, flip, first });
    }
    found
}

fn part_choices(f: &mut Func) -> usize {
    let g = Graph::of(f);
    let live = needed(f, &g.order);
    let late = latest(f, &g, &live);
    let mut found = heavy_choices(f, &live, &late, &g.order);
    let mut swaps: HashMap<V, V> = HashMap::default();
    for &b in &g.order {
        let Some(mut list) = found.remove(&b) else { continue };
        list.sort_by_key(|c| (c.first, c.v));
        let mut spots: HashMap<V, usize> =
            f.blocks[b as usize].body.iter().enumerate().map(|(n, &v)| (v, n + 1)).collect();
        spots.extend(list.iter().map(|c| (c.v, c.first + 1)));
        let mut groups: Vec<(usize, V, Vec<Choice>)> = Vec::new();
        for choice in list {
            let mut ready = 0;
            for &a in f.args(choice.v) {
                cone(f, a, |v| {
                    ready = ready.max(spots.get(&v).copied().unwrap_or(0));
                    true
                });
            }
            let near = groups.iter_mut().rev().find(|(at, cond, _)| *cond == choice.cond && *at >= ready);
            match near {
                Some((_, _, all)) => all.push(choice),
                None => groups.push((choice.first, choice.cond, vec![choice])),
            }
        }
        for (at, cond, all) in groups.into_iter().rev() {
            let rest = split(f, b, at);
            let (yes, no) = (f.block(), f.block());
            f.end(b, End::If(cond, yes, no));
            f.end(yes, End::Jump(rest));
            f.end(no, End::Jump(rest));
            for choice in all {
                let ty = f.ty(choice.v);
                let (mut x, mut y) = (f.args(choice.v)[1], f.args(choice.v)[2]);
                if choice.flip {
                    (x, y) = (y, x);
                }
                let phi = f.phi(rest, ty);
                f.insts[phi.0 as usize].args = Args::from_slice(&[x, y]);
                swaps.insert(choice.v, phi);
            }
        }
    }
    let count = swaps.len();
    swap_uses(f, &swaps, |_| true, &HashSet::default());
    count
}

fn seat(f: &mut Func, opts: &ShaderOptions, width: u32, whole: bool) {
    let base = opts.user_sgpr_base;
    let user = base..base + u32::from(opts.user_sgpr_count);
    let body = split(f, 0, 0);
    let input = |f: &mut Func, input: Input| f.pure(Op::Input(input), Ty::U32, &[]);
    let (gx, gy, lane) = (input(f, Input::GroupId(0)), input(f, Input::GroupId(1)), input(f, Input::Index));
    let [none, one, four, five, eight] = [0, 1, 4, 5, 8].map(|k| f.word(k));
    let (most, last) = (f.word(WIDEST_GRID), f.word(31));
    let line = f.u(Op::IMul, &[gy, most]);
    let group = f.u(Op::IAdd, &[line, gx]);
    let lead = f.u(Op::Shl, &[group, five]);
    let entry = if whole { lead } else { f.u(Op::IAdd, &[lead, lane]) };
    let load = |f: &mut Func, table: u32, more: Option<V>, first: u32, dwords: u8| {
        let mut args = Args::from_slice(&[f.u(Op::Push(table as u8), &[]), f.u(Op::Push(table as u8 + 1), &[])]);
        args.extend(more);
        f.pure(Op::Title { dwords, offset: 4 * first as i32, wide: dwords == 4 }, Ty::Words(dwords), &args)
    };
    let span = load(f, SPAN, None, 0, 4);
    let [first, count, bin, bins] = [0, 1, 2, 3].map(|k| f.part(span, k));
    let live = f.b(Op::UCmp(Cmp::Lt), &[entry, count]);
    let want = f.u(Op::IAdd, &[first, entry]);
    let (out, search, turn) = (f.block(), f.block(), f.block());
    f.end(0, End::If(live, search, out));
    f.end(out, End::Stop);
    let (low, left) = (f.phi(search, Ty::U32), f.phi(search, Ty::U32));
    let more = f.b(Op::UCmp(Cmp::Gt), &[left, one]);
    f.end(search, End::If(more, turn, body));
    let half = f.u(Op::Shr, &[left, one]);
    let middle = f.u(Op::IAdd, &[low, half]);
    let at = f.u(Op::Shl, &[middle, four]);
    let start = load(f, BINS, Some(at), 0, 1);
    let start = f.part(start, 0);
    let past = f.b(Op::UCmp(Cmp::Le), &[start, want]);
    let rest = f.u(Op::ISub, &[left, half]);
    let (next, less) = (f.select(past, middle, low), f.select(past, rest, half));
    f.end(turn, End::Jump(search));
    f.insts[low.0 as usize].args = Args::from_slice(&[bin, next]);
    f.insts[left.0 as usize].args = Args::from_slice(&[bins, less]);
    let at = f.u(Op::Shl, &[low, four]);
    let held = load(f, BINS, Some(at), 0, 4);
    let [start, row, line] = [0, 1, 2].map(|k| f.part(held, k));
    let index = f.u(Op::ISub, &[want, start]);
    let row = f.u(Op::Shl, &[row, eight]);
    let word = |f: &mut Func, k: u32| {
        let part = load(f, ROWS, Some(row), k & !3, 4);
        f.part(part, (k & 3) as u8)
    };
    let own = f.u(Op::And, &[index, last]);
    let mut swaps: HashMap<V, V> = HashMap::default();
    let count = f.insts.len();
    for k in 0..count {
        let v = V(k as u32);
        let to = match f.op(v) {
            Op::Push(WHICH) => word(f, ROW_VARIANT),
            Op::Push(COLUMN) => {
                let (which, stride) = (word(f, ROW_VARIANT), f.word(4 * width));
                f.u(Op::IMul, &[which, stride])
            }
            Op::Push(k) if user.contains(&u32::from(k)) => word(f, u32::from(k)),
            Op::Input(Input::GroupId(0)) => f.u(Op::Shr, &[index, five]),
            Op::Input(Input::GroupId(1)) => line,
            Op::Input(Input::LocalId(0) | Input::LaneInWave | Input::Index | Input::Thread) if !whole => own,
            Op::Input(Input::LocalId(1 | 2) | Input::WaveInGroup) => none,
            _ => continue,
        };
        swaps.insert(v, to);
    }
    let front = [0, out, search, turn];
    swap_uses(f, &swaps, |b| !front.contains(&b), &HashSet::default());
    f.mixed = !whole;
    f.parted = true;
}

fn fits(lead: &ShaderOptions, own: &ShaderOptions) -> bool {
    own.stage == ShaderStage::Compute
        && !own.wave64
        && own.workgroup_size == [32, 1, 1]
        && own.lds_bytes == 0
        && own.scratch_bytes == 0
        && !own.dispatch_threads
        && !own.dispatch_rows
        && own.material_word.is_none()
        && own.user_sgpr_base + u32::from(own.user_sgpr_count) <= ROWS
        && (own.user_sgpr_base, own.user_sgpr_count, own.compute_rsrc2, own.float_mode)
            == (lead.user_sgpr_base, lead.user_sgpr_count, lead.compute_rsrc2, lead.float_mode)
}

pub struct Leaf {
    f: Func,
    literals: Literals,
    quads: Option<(u32, u32)>,
    strides: HashMap<u8, u32>,
    whole: bool,
    size: usize,
    trace: Trace,
}

impl Leaf {
    pub fn size(&self) -> usize {
        self.size
    }
}

pub fn leaf(member: &Member<'_>) -> Result<Leaf, Refused> {
    if !member.options.target.lane_ir || !fits(member.options, member.options) {
        return refuse("a program that shades alone");
    }
    deep(|| {
        let (made, trace) = dependencies::trace(|| {
            let Raised { f, literals, quads, strides, .. } = caught(|| raise(member.code, member.options, true))?;
            let (f, whole) = caught(|| ready(f))?;
            Ok((live(&f), f, literals, quads, strides, whole))
        });
        let (size, f, literals, quads, strides, whole) = made?;
        Ok(Leaf { f, literals, quads, strides, whole, size, trace })
    })
}

fn live(f: &Func) -> usize {
    pass::size(f).0
}

struct Branch {
    f: Func,
    quads: Option<(u32, u32)>,
    columns: Vec<Vec<u32>>,
    members: Vec<usize>,
    size: usize,
}

struct Shared {
    literals: Literals,
    code: Vec<u8>,
}

impl Shared {
    fn take(&mut self, own: &mut Raised, code: &[u8]) -> bool {
        let mut all = self.literals.clone();
        let mut spare = Func::default();
        let mut numbers: Vec<u8> = Vec::new();
        for &key in &own.literals {
            let Ok(at) = interned(&mut spare, &mut all, key) else { return false };
            match spare.op(at) {
                Op::Literal(k) if usize::from(k) < MOST_LITERALS && all.len() < MOST_LITERALS => numbers.push(k),
                _ => return false,
            }
        }
        let first = (self.code.len() / 4) as u32;
        for inst in &mut own.f.insts {
            match &mut inst.op {
                Op::Literal(k) => *k = numbers[usize::from(*k)],
                Op::Table { at, .. } => *at += first,
                _ => {}
            }
        }
        self.literals = all;
        self.code.extend_from_slice(code);
        self.code.resize(self.code.len().next_multiple_of(4), 0);
        true
    }
}

fn after_first(f: &mut Func, count: u32) {
    for k in 0..f.insts.len() {
        let inst = &f.insts[k];
        let Some(n) = inst.args.iter().position(|&a| f.op(a) == Op::Push(WHICH)) else { continue };
        let (op, which) = (inst.op, inst.args[n]);
        let other = inst.args.get(1 - n.min(1)).copied();
        match (op, other.and_then(|other| f.constant(other))) {
            (Op::UCmp(_), Some(bits)) => {
                let bits = f.word(bits + count);
                f.insts[k].args[1 - n] = bits;
            }
            _ => {
                let less = f.word(count.wrapping_neg());
                let own = f.u(Op::IAdd, &[which, less]);
                f.insts[k].args[n] = own;
            }
        }
    }
}

fn joined(a: &Branch, b: &Branch, shared: &Shared, alone: bool) -> Result<Option<Branch>, Refused> {
    let counts = [a.members.len(), b.members.len()];
    let numbers: Vec<u8> = (0..shared.literals.len() as u8).collect();
    let mut second = b.f.clone();
    after_first(&mut second, counts[0] as u32);
    let (x, y) = (Side::of(a.f.clone(), numbers.clone(), 0), Side::of(second, numbers, 0));
    let (f, columns) = weave(&x, &y, [&a.columns, &b.columns], counts, &shared.code, false, alone)?;
    let size = live(&f);
    let (small, large) = (a.size.min(b.size), a.size.max(b.size));
    if size > MOST_LIVE || !alone && size.saturating_sub(large) * GROWTH > small {
        return Ok(None);
    }
    let members = a.members.iter().chain(&b.members).copied().collect();
    Ok(Some(Branch { f, quads: a.quads.or(b.quads), columns, members, size }))
}

fn grown(leaves: Vec<Branch>, count: usize, old: usize, shared: &Shared) -> Option<Branch> {
    let looks: Vec<(usize, Vec<u64>)> = leaves
        .iter()
        .map(|leaf| {
            let g = Graph::of(&leaf.f);
            let on = needed(&leaf.f, &g.order);
            let all = marks(&leaf.f, &on, DEEP, kind);
            let mut all: Vec<u64> = all.into_iter().zip(on).filter(|(_, on)| *on).map(|(mark, _)| mark).collect();
            all.sort_unstable();
            (leaf.members[0], all)
        })
        .collect();
    let mut near = vec![0u64; count * count];
    for (i, (a, x)) in looks.iter().enumerate() {
        for (b, y) in &looks[..i] {
            let part = (overlap(x, y) * 1024 / x.len().max(y.len()).max(1)) as u64;
            near[a * count + b] = part;
            near[b * count + a] = part;
        }
    }
    let like = |a: &Branch, b: &Branch| {
        let row = |x: usize| b.members.iter().map(|&y| near[x * count + y]).sum::<u64>();
        a.members.iter().map(|&x| row(x)).sum::<u64>() / (a.members.len() * b.members.len()) as u64
    };
    let mut trees = leaves;
    let mut apart: HashSet<(usize, usize)> = HashSet::default();
    loop {
        let mut best: Option<(u64, usize, usize)> = None;
        for j in 0..trees.len() {
            for i in 0..j {
                let (a, b) = (&trees[i], &trees[j]);
                if a.members.len() + b.members.len() > MOST_VARIANTS || apart.contains(&(a.members[0], b.members[0])) {
                    continue;
                }
                let score = like(a, b);
                if score >= ALIKE && best.is_none_or(|(held, ..)| held < score) {
                    best = Some((score, i, j));
                }
            }
        }
        let Some((_, i, j)) = best else { break };
        match caught(|| joined(&trees[i], &trees[j], shared, false)) {
            Ok(Some(tree)) => {
                trees.swap_remove(j);
                trees[i] = tree;
            }
            _ => {
                apart.insert((trees[i].members[0], trees[j].members[0]));
            }
        }
    }
    trees.sort_by_key(|tree| (tree.members.iter().all(|&k| k >= old.max(1)), tree.size / tree.members.len(), tree.members[0]));
    trees.into_iter().reduce(|all, tree| {
        let room = all.members.len() + tree.members.len() <= MOST_VARIANTS && all.size + tree.size <= MOST_LIVE;
        match caught(|| if room { joined(&all, &tree, shared, true) } else { Ok(None) }) {
            Ok(Some(more)) => more,
            _ => all,
        }
    })
}

fn gathered(members: &[Member<'_>], leaves: &[Arc<Leaf>], old: usize) -> Result<Gathered, Refused> {
    let Some(first) = members.first() else { return refuse("a family of nobody") };
    let mut shared = Shared { literals: Literals::new(), code: Vec::new() };
    let mut branches: Vec<Branch> = Vec::new();
    let mut frame = None;
    let mut whole = None;
    let mut held = 0;
    for (k, (member, leaf)) in members.iter().zip(leaves).enumerate() {
        if held > MOST_HELD {
            break;
        }
        if !fits(first.options, member.options) {
            continue;
        }
        leaf.trace.replay();
        let Leaf { literals, quads, strides, size, .. } = &**leaf;
        let mut own = Raised { f: leaf.f.clone(), literals: literals.clone(), quads: *quads, shapes: mesh::Shapes::default(), strides: strides.clone() };
        if *whole.get_or_insert(leaf.whole) != leaf.whole || !shared.take(&mut own, member.code) {
            continue;
        }
        frame.get_or_insert(own.strides);
        held += size;
        branches.push(Branch { f: own.f, quads: own.quads, columns: Vec::new(), members: vec![k], size: *size });
    }
    let (Some(tree), Some(strides)) = (grown(branches, members.len(), old, &shared), frame) else {
        return refuse("no program of the family can be gathered");
    };
    let Branch { f, quads, columns, members: taken, size } = tree;
    let full = taken.len() == MOST_VARIANTS || 4 * size > 3 * MOST_LIVE;
    let mut f = parted(f);
    while seat_together(&mut f) != 0 {
        f = pass::clean(f);
    }
    let width = (columns.len() as u32).next_multiple_of(4).max(4);
    let options = members[taken[0]].options;
    let whole = whole == Some(true);
    seat(&mut f, options, width, whole);
    f = pass::clean(f);
    super::family::sound::check(&f)?;
    let quads = quads.filter(|_| super::family::sloped(&f));
    let mut table = vec![0; taken.len() * width as usize];
    for (c, column) in columns.iter().enumerate() {
        for (v, &bits) in column.iter().enumerate() {
            table[v * width as usize + c] = bits;
        }
    }
    let held = Raised { f, literals: shared.literals, quads, shapes: mesh::Shapes::default(), strides };
    let shader = lower(held, options, &shared.code, true)?;
    Ok(Gathered { shader, whole, full, taken, width, table })
}

fn deep<T: Send>(make: impl FnOnce() -> Result<T, Refused> + Send) -> Result<T, Refused> {
    std::thread::scope(|scope| {
        let builder = std::thread::Builder::new().name("ray hit family".into()).stack_size(STACK);
        let run = builder.spawn_scoped(scope, || caught(make)).map_err(|why| Refused(why.to_string()))?;
        run.join().unwrap_or_else(|_| refuse("a family that never came back"))
    })
}

pub fn gather(members: &[Member<'_>], leaves: &[Arc<Leaf>], old: usize) -> Result<(Gathered, Trace), Refused> {
    if members.iter().any(|member| !member.options.target.lane_ir) {
        return refuse("a family outside the lanes");
    }
    deep(|| {
        let (made, trace) = dependencies::trace(|| gathered(members, leaves, old));
        Ok((made?, trace))
    })
}

pub fn sketch(leaf: &Leaf) -> Vec<u32> {
    let g = Graph::of(&leaf.f);
    let live = needed(&leaf.f, &g.order);
    let near = marks(&leaf.f, &live, NEAR, kind);
    let mut out: Vec<u32> = Vec::new();
    for &b in &g.order {
        let block = &leaf.f.blocks[b as usize];
        out.extend(block.body.iter().filter(|v| live[v.0 as usize]).map(|v| near[v.0 as usize] as u32));
        if let End::If(c, ..) = block.end {
            out.push(near[c.0 as usize] as u32);
        }
    }
    out.sort_unstable();
    out
}

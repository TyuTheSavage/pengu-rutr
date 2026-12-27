use std::cell::Cell;
use crate::lane::maps::{HashMap, HashSet};

use super::flow;
use super::graph::Graph;
use super::ir::*;
use super::meet;
use super::pass::{self, Among, needed};
use crate::spirv::Target;

#[derive(Clone, Copy, Debug, Default)]
pub struct PixelWork {
    pub early_depth: bool,
    pub textures: usize,
    pub reused: usize,
    pub masks: usize,
    pub redundant_masks: usize,
    pub conditional: usize,
    pub voted: usize,
    pub lane_exits: usize,
    pub quad_exits: usize,
    pub guarded: usize,
}

thread_local! {
    static LAST: Cell<Option<PixelWork>> = const { Cell::new(None) };
}

pub fn pixel_work() -> Option<PixelWork> {
    LAST.take()
}

pub(super) fn report(work: Option<PixelWork>) {
    LAST.set(work);
}

fn helpers_only_skip_loads(f: &Func, live: &[bool]) -> bool {
    let used = || (0..f.insts.len() as u32).map(V).filter(|v| live[v.0 as usize]);
    let mut held: HashSet<V> = used().filter(|&v| f.op(v) == Op::Input(Input::Live)).collect();
    loop {
        let joined: Vec<V> = used()
            .filter(|v| !held.contains(v) && matches!(f.op(*v), Op::BAnd | Op::BOr) && f.args(*v).iter().any(|a| held.contains(a)))
            .collect();
        if joined.is_empty() {
            break;
        }
        held.extend(joined);
    }
    let skips = |v: V| {
        let inst = &f.insts[v.0 as usize];
        let load = matches!(inst.op, Op::Memory { coherent: false, .. });
        let joins = held.contains(&v);
        (load || inst.guard.is_none_or(|guard| !held.contains(&guard)))
            && inst.args.iter().enumerate().all(|(at, arg)| joins || load && at == 1 || !held.contains(arg))
    };
    used().all(skips) && f.blocks.iter().all(|block| !matches!(block.end, End::If(cond, ..) if held.contains(&cond)))
}

pub(super) fn can_test_early(f: &Func, live: &[bool]) -> bool {
    helpers_only_skip_loads(f, live) && f.insts.iter().zip(live).all(|(inst, &used)| {
        !used || match inst.op {
            Op::Color { .. } => true,
            Op::Input(Input::SampleMask | Input::SampleId | Input::LaneInWave)
            | Op::LaneBit
            | Op::ImageRead { coherent: true, .. }
            | Op::Memory { coherent: true, .. }
            | Op::Typed { coherent: true, .. } => false,
            op => !op.writes() && (!op.lanes() || matches!(op, Op::Slope { .. })),
        }
    })
}

fn texture(op: Op) -> bool {
    matches!(op, Op::Sample(_) | Op::Fetch { .. } | Op::QueryLod(_))
}

fn quad(op: Op) -> bool {
    match op {
        Op::QueryLod(_) | Op::QuadLane(_) | Op::QuadAny | Op::Slope { .. } => true,
        Op::Sample(s) => s.gather.is_some() || matches!(s.lod, Lod::Implicit | Lod::Bias),
        _ => false,
    }
}

fn tells_lanes(op: Op) -> bool {
    quad(op) && !matches!(op, Op::Sample(Sampling { gather: Some(_), .. }))
        || matches!(
            op,
            Op::MaskWord(_) | Op::HalfMask | Op::ReadLane | Op::Shuffle | Op::LaneXor(_) | Op::Prefix | Op::Meet | Op::LaneBit
                | Op::Input(Input::LaneInWave | Input::SampleMask)
        )
}

/// A pixel a quad only borrows writes nothing. Where nothing reads a neighbour either, it can go along as one of the
/// quad's own, and no value has to keep what the borrowed pixels would have held.
pub(super) fn take_helpers_along(f: &mut Func) -> bool {
    let live = needed(f, &Graph::of(f).order);
    let mut masks = Vec::new();
    for (k, inst) in f.insts.iter().enumerate().filter(|&(k, _)| live[k]) {
        if inst.op == Op::Input(Input::Live) {
            masks.push(k);
        } else if tells_lanes(inst.op) || inst.op.writes() && !material(inst.op) {
            return false;
        }
    }
    for &k in &masks {
        f.insts[k].op = Op::Const(1);
    }
    !masks.is_empty()
}

fn material(op: Op) -> bool {
    matches!(op, Op::Color { .. } | Op::Depth | Op::Stencil | Op::Coverage | Op::Leave | Op::Demote)
}

/// The console takes a slope from all four pixels of a quad, also from those whose lanes are off. NVIDIA takes it only from
/// the lanes that run the read, so all four run it as soon as one of them wants it.
pub(super) fn read_in_quads(f: &mut Func) {
    for b in 0..f.blocks.len() {
        let body = std::mem::take(&mut f.blocks[b].body);
        let mut next = Vec::with_capacity(body.len());
        let mut asked: HashMap<V, V> = HashMap::default();
        for v in body {
            let sloped = match f.op(v) {
                Op::QueryLod(_) => true,
                Op::Sample(s) => s.gather.is_none() && matches!(s.lod, Lod::Implicit | Lod::Bias),
                _ => false,
            };
            if let Some(on) = f.insts[v.0 as usize].guard.filter(|_| sloped) {
                let any = match asked.get(&on) {
                    Some(&any) => any,
                    None => {
                        let any = f.raw(Op::QuadAny, Ty::Bool, Args::from_slice(&[on]), b as At);
                        next.push(any);
                        asked.insert(on, any);
                        any
                    }
                };
                f.insts[v.0 as usize].guard = Some(any);
            }
            next.push(v);
        }
        f.blocks[b].body = next;
    }
}

fn reuse(f: &mut Func, g: &Graph, live: &[bool]) -> usize {
    let mut found: HashMap<_, Vec<(At, V)>> = HashMap::default();
    let mut replacements = HashMap::default();
    for &b in &g.order {
        let mut local = HashMap::default();
        for &v in &f.blocks[b as usize].body {
            let inst = &f.insts[v.0 as usize];
            if !live[v.0 as usize] {
                continue;
            }
            if matches!(inst.op, Op::Leave | Op::Demote) {
                local.clear();
            }
            if !texture(inst.op) || inst.guard.is_some() {
                continue;
            }
            let key = (inst.op, inst.ty, inst.exact, inst.args.clone());
            if quad(inst.op) {
                let old = *local.entry(key).or_insert(v);
                if old != v {
                    replacements.insert(v, old);
                }
            } else {
                let available = found.entry(key).or_default();
                if let Some(&(_, old)) = available.iter().rev().find(|&&(at, _)| g.dominates(at, b)) {
                    replacements.insert(v, old);
                } else {
                    available.push((b, v));
                }
            }
        }
    }
    flow::swap_values(f, &replacements);
    replacements.len()
}

fn inputs(f: &Func, b: At, root: V) -> HashSet<V> {
    let mut used = HashSet::default();
    let mut stack = vec![root];
    while let Some(v) = stack.pop() {
        let inst = &f.insts[v.0 as usize];
        if inst.home != NOWHERE && inst.home != b || inst.op == Op::Phi || !used.insert(v) {
            continue;
        }
        stack.extend(inst.args.iter().copied());
    }
    used
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Use {
    at: At,
    when: Option<(V, bool)>,
}

impl Use {
    fn all(at: At) -> Self {
        Self { at, when: None }
    }

    fn join(self, other: Self) -> Self {
        if self == other { self } else { Self::all(if self.at == other.at { self.at } else { NOWHERE }) }
    }
}

fn uses(f: &Func, graph: &Graph, live: &[bool]) -> Vec<Option<Use>> {
    let mut stack = Vec::new();
    for &b in &graph.order {
        let block = &f.blocks[b as usize];
        for &v in block.phis.iter().chain(&block.body) {
            if live[v.0 as usize] {
                let at = if f.op(v) == Op::Phi { NOWHERE } else { b };
                stack.extend(f.args(v).iter().map(|&a| (a, Use::all(at))));
            }
        }
        if let End::If(c, ..) = block.end {
            stack.push((c, Use::all(b)));
        }
    }
    let mut demand: Vec<Option<Use>> = vec![None; f.insts.len()];
    while let Some((v, use_)) = stack.pop() {
        let k = v.0 as usize;
        let next = demand[k].map_or(use_, |old| old.join(use_));
        if demand[k] == Some(next) {
            continue;
        }
        demand[k] = Some(next);
        let inst = &f.insts[k];
        if inst.home != NOWHERE {
            continue;
        }
        if inst.op == Op::Select && next.when.is_none() && next.at != NOWHERE {
            let c = inst.args[0];
            let (test, positive) = if f.op(c) == Op::BNot { (f.args(c)[0], false) } else { (c, true) };
            stack.push((c, next));
            stack.push((inst.args[1], Use { when: Some((test, positive)), ..next }));
            stack.push((inst.args[2], Use { when: Some((test, !positive)), ..next }));
        } else {
            let use_ = if inst.op.reads() || inst.op.fixed_read() || matches!(inst.op, Op::Root { .. } | Op::Table { .. } | Op::PushAt | Op::Row(_)) {
                Use::all(next.at)
            } else {
                next
            };
            stack.extend(inst.args.iter().map(|&a| (a, use_)));
        }
    }
    demand
}

fn pays(f: &Func, group: &[V], target: &Target) -> bool {
    let cost = if target.tunes(22) { 2 } else if target.nvidia_sm >= 120 { 4 } else { 3 };
    let mut saved = 0;
    for &v in group {
        saved += match f.op(v) {
            Op::Sample(s) if s.gather.is_some() || s.shadow || s.lod == Lod::Gradients => 4,
            Op::Sample(_) | Op::Fetch { .. } => 2,
            Op::QueryLod(_) => 1,
            _ => 0,
        };
        if saved >= cost {
            return true;
        }
    }
    false
}

fn partial_quads(f: &Func, graph: &Graph, even: &[bool]) -> Vec<bool> {
    let mut partial = meet::partial(f, graph, even);
    for &b in &graph.order {
        if partial[b as usize] && f.blocks[b as usize].body.iter().any(|&v| f.op(v) == Op::Leave && even[f.args(v)[0].0 as usize]) {
            for after in meet::ahead(f, b) {
                partial[after as usize] = true;
            }
        }
    }
    partial
}

fn choose(f: &mut Func, graph: &Graph, even: &[bool], partial: &[bool], target: &Target, work: &mut PixelWork) {
    let live = needed(f, &graph.order);
    let demand = uses(f, graph, &live);
    for &b in &graph.order {
        let body = f.blocks[b as usize].body.clone();
        let whole = !partial[b as usize] && !body.iter().any(|&v| f.op(v) == Op::Leave);
        let mut start = 0;
        while start < body.len() {
            let need = demand[body[start].0 as usize];
            let first = start;
            start += 1;
            let Some(Use { at, when: Some((test, positive)) }) = need else { continue };
            if at != b || !texture(f.op(body[first])) || matches!(f.op(test), Op::Input(Input::Live) | Op::Const(_)) {
                continue;
            }
            while start < body.len() && texture(f.op(body[start])) && demand[body[start].0 as usize] == need {
                start += 1;
            }
            let group = &body[first..start];
            let split = !even[test.0 as usize];
            let neighbours = group.iter().any(|&v| quad(f.op(v)));
            if (neighbours && !whole) || (split && !pays(f, group, target)) {
                continue;
            }
            let deps = inputs(f, b, test);
            if body[first..].iter().any(|v| deps.contains(v) || f.op(*v) == Op::Leave) {
                continue;
            }
            let mut guard = if positive { test } else { f.not(test) };
            if split && neighbours {
                guard = f.raw(Op::QuadAny, Ty::Bool, Args::from_slice(&[guard]), b);
                let list = &mut f.blocks[b as usize].body;
                let before = list.iter().position(|&v| v == body[first]).unwrap();
                list.insert(before, guard);
                work.voted += 1;
            }
            for &v in group {
                f.insts[v.0 as usize].guard = Some(guard);
            }
            work.conditional += group.len();
        }
    }
    if work.conditional != 0 {
        flow::guard_regions(f);
        pass::settle_uniform(f);
    }
}

fn trim(f: &mut Func, graph: &Graph) -> usize {
    let visible: pass::Facts = f.insts.iter().enumerate().filter_map(|(k, i)| {
        (i.op == Op::Input(Input::Live)).then_some((V(k as u32), true))
    }).collect();
    let mut count = 0;
    for &b in &graph.order {
        let mut body = std::mem::take(&mut f.blocks[b as usize].body);
        body.retain(|&v| {
            if f.op(v) == Op::Demote {
                let dead = f.args(v)[0];
                let needed = pass::under(f, &visible, dead, 10);
                if f.is(needed, 0) {
                    count += 1;
                    return false;
                }
            }
            true
        });
        f.blocks[b as usize].body = body;
    }
    count
}

fn crosses(op: Op) -> bool {
    texture(op) || quad(op) || op.fixed_read() || matches!(op,
        Op::Memory { coherent: false, fixed: true, .. } | Op::Color { .. } | Op::Depth | Op::Stencil | Op::Coverage
    )
}

fn hide(f: &mut Func, b: At, live: &[bool], partial: bool, target: &Target, work: &mut PixelWork) {
    let block = &f.blocks[b as usize];
    if block.end != End::Stop {
        return;
    }
    let Some((&end, body)) = block.body.split_last() else { return };
    if f.op(end) != Op::Demote || f.insts[end.0 as usize].guard.is_some() {
        return;
    }
    let dead = f.args(end)[0];
    let first = body.iter().rposition(|&v| !crosses(f.op(v))).map_or(0, |k| k + 1);
    let (prefix, tail) = body.split_at(first);
    if !tail.iter().any(|&v| texture(f.op(v))) {
        return;
    }
    let required = inputs(f, b, dead);
    let (ready, shade): (Vec<_>, Vec<_>) = tail.iter().copied().filter(|v| live[v.0 as usize]).partition(|v| required.contains(v));
    let guarded = shade.iter().filter(|&&v| texture(f.op(v))).count();
    if guarded == 0 {
        return;
    }
    let neighbours = shade.iter().any(|&v| quad(f.op(v)));
    let mut next = prefix.to_vec();
    next.extend(ready);
    if neighbours {
        if partial || prefix.iter().any(|&v| f.op(v) == Op::Leave) || !pays(f, &shade, target) {
            return;
        }
        let alive = f.not(dead);
        let any = f.anchor(b, Op::QuadAny, Ty::Bool, &[alive]);
        let empty = f.not(any);
        let leave = f.anchor(b, Op::Leave, Ty::None, &[empty]);
        next.extend([any, leave]);
        next.extend(shade);
        next.push(end);
        work.quad_exits += 1;
    } else {
        f.insts[end.0 as usize].op = Op::Leave;
        next.push(end);
        next.extend(shade);
        work.lane_exits += 1;
    }
    f.blocks[b as usize].body = next;
    work.guarded += guarded;
}

pub(super) fn plan(f: &mut Func, target: &Target) -> Option<PixelWork> {
    if !target.nvk_ir || !(target.tunes(6) || target.tunes(7)) {
        return None;
    }
    let graph = Graph::of(f);
    let mut live = needed(f, &graph.order);
    let mut work = PixelWork::default();
    let mut read_only = true;
    for (inst, _) in f.insts.iter().zip(&live).filter(|(_, live)| **live) {
        work.textures += usize::from(texture(inst.op));
        work.masks += usize::from(inst.op == Op::Demote);
        read_only &= !inst.op.writes() || material(inst.op);
        if inst.guard.is_some() || inst.home == NOWHERE && (inst.op.lanes() || texture(inst.op)) {
            return None;
        }
    }
    if !read_only {
        return Some(work);
    }
    if target.tunes(6) && work.masks != 0 {
        work.redundant_masks = trim(f, &graph);
        if work.redundant_masks != 0 {
            live = needed(f, &graph.order);
        }
    }
    if work.textures == 0 {
        return Some(work);
    }
    if target.tunes(7) && work.textures > 1 {
        work.reused = reuse(f, &graph, &live);
        if work.reused != 0 {
            live = needed(f, &graph.order);
        }
    }
    let exits = target.tunes(6) && work.masks > work.redundant_masks;
    let choices = target.tunes(7) && f.insts.iter().any(|inst| inst.op == Op::Select);
    if exits || choices {
        let even = pass::evenness(f, Among::Wave, true);
        let partial = partial_quads(f, &graph, &even);
        if exits {
            for &b in &graph.order {
                hide(f, b, &live, partial[b as usize], target, &mut work);
            }
        }
        if choices {
            choose(f, &graph, &even, &partial, target, &mut work);
        }
    }
    Some(work)
}

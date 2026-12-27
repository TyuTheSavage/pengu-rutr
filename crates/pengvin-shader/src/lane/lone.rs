use crate::lane::maps::{HashMap, HashSet};

use super::flow;
use super::graph::Graph;
use super::ir::*;
use super::meet::escapes;
use super::pass::needed;
use crate::gfx10::effects::{self, Effects, Spaces};
use crate::gfx10::{Encoding, Fields, Instruction, NULL, Operand, Valu, inline};
use crate::spirv::{ShaderOptions, ShaderStage};

const HEAD: usize = 64;
const ZERO: Operand = Operand::Const(128);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Lists {
    pub table: u32,
    pub program: u32,
    pub constants: u32,
    pub materials: u32,
    pub lists: u32,
    pub counts: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Held {
    Other,
    Word(u32),
    User(u32),
    Group(u8),
    Lane,
    Row(u32, u32),
    Constant(Lists),
    First(Lists),
    Line(Lists),
    Material(Lists),
    Rays(Lists),
    Ray,
}

struct Head {
    scalars: [Held; 128],
    vectors: [Held; 256],
}

impl Head {
    fn of(&self, from: &Operand) -> Held {
        match *from {
            Operand::Scalar { code, dwords: 1 } => self.scalars.get(usize::from(code)).copied().unwrap_or(Held::Other),
            Operand::Vector { reg, dwords: 1 } => self.vectors[usize::from(reg)],
            Operand::Literal(word) => Held::Word(word),
            Operand::Const(code) => inline(code, 32).map_or(Held::Other, |word| Held::Word(word as u32)),
            _ => Held::Other,
        }
    }

    fn put(&mut self, to: &Operand, k: usize, held: Held) {
        let slot = match *to {
            Operand::Scalar { code, .. } => self.scalars.get_mut(usize::from(code) + k),
            Operand::Vector { reg, .. } => self.vectors.get_mut(usize::from(reg) + k),
            _ => None,
        };
        if let Some(slot) = slot {
            *slot = held;
        }
    }

    fn row(&self, at: &Operand) -> Option<(u32, u32)> {
        let Operand::Scalar { code, dwords: 4 } = *at else { return None };
        let words = self.scalars.get(usize::from(code)..usize::from(code) + 4)?;
        let Held::Row(table, first) = words[0] else { return None };
        (1..4).all(|k| words[k] == Held::Row(table, first + 4 * k as u32)).then_some((table, first))
    }

    fn forget(&mut self, fields: &Fields, name: &str) {
        let (scalars, vectors) = (effects::sgprs(fields, name, false).write, effects::vgprs(fields, name).write);
        self.scalars.iter_mut().enumerate().filter(|(k, _)| scalars.has(*k)).for_each(|(_, held)| *held = Held::Other);
        self.vectors.iter_mut().enumerate().filter(|(k, _)| vectors.has(*k)).for_each(|(_, held)| *held = Held::Other);
    }

    fn step(&mut self, name: &str, fields: &Fields) {
        match (name, fields) {
            ("s_mov_b32", Fields::Sop { dst: Some(to), src, .. }) => {
                let held = self.of(&src[0]);
                self.put(to, 0, held);
            }
            ("v_mov_b32", Fields::Valu(v)) if plain(v) => {
                if let (Some(to), [from]) = (&v.dst, &v.src[..]) {
                    let held = self.of(from);
                    self.put(to, 0, held);
                }
            }
            ("s_mul_i32", Fields::Sop { dst: Some(to), src, .. }) => {
                let held = match (self.of(&src[0]), self.of(&src[1])) {
                    (Held::Constant(l), Held::User(program)) | (Held::User(program), Held::Constant(l)) => Held::First(Lists { program, ..l }),
                    _ => Held::Other,
                };
                self.put(to, 0, held);
            }
            ("s_add_u32" | "s_add_i32", Fields::Sop { dst: Some(to), src, .. }) => {
                let held = match (self.of(&src[0]), self.of(&src[1])) {
                    (Held::First(l), Held::Group(1)) | (Held::Group(1), Held::First(l)) => Held::Line(l),
                    _ => Held::Other,
                };
                self.put(to, 0, held);
            }
            ("v_lshl_add_u32", Fields::Valu(v)) if plain(v) => {
                if let (Some(to), [a, by, b]) = (&v.dst, &v.src[..]) {
                    let whole = (self.of(a), self.of(by), self.of(b)) == (Held::Group(0), Held::Word(5), Held::Lane);
                    self.put(to, 0, if whole { Held::Ray } else { Held::Other });
                }
            }
            (_, Fields::Smem { data: Some(to @ Operand::Scalar { dwords, .. }), base, offset, soffset, .. })
                if name.starts_with("s_load_dword") || name.starts_with("s_buffer_load_dword") =>
            {
                let fixed = *offset >= 0 && matches!(soffset, Operand::Scalar { code: NULL, .. });
                let from = self.address(name, base).filter(|_| fixed);
                for k in 0..usize::from(*dwords) {
                    let at = *offset as u32 + 4 * k as u32;
                    let held = match from {
                        Some(Held::User(table)) => Held::Row(table, at),
                        Some(Held::Row(table, constants)) => Held::Constant(Lists { table, constants, materials: at, ..Lists::default() }),
                        _ => Held::Other,
                    };
                    self.put(to, k, held);
                }
            }
            (
                "buffer_load_format_x",
                Fields::Buffer { data: Some(to), addr, rsrc, soffset: ZERO, offset: 0, offen: false, idxen: true, lds: false, tfe: false, .. },
            ) => {
                let held = match (self.of(addr), self.row(rsrc)) {
                    (Held::Line(l), Some((table, lists))) if table == l.table => Held::Material(Lists { lists, ..l }),
                    (Held::Material(l), Some((table, counts))) if table == l.table => Held::Rays(Lists { counts, ..l }),
                    _ => Held::Other,
                };
                self.put(to, 0, held);
            }
            _ => self.forget(fields, name),
        }
    }

    fn address(&self, name: &str, base: &Operand) -> Option<Held> {
        if name.starts_with("s_buffer") {
            return self.row(base).map(|(table, constants)| Held::Row(table, constants));
        }
        let Operand::Scalar { code, dwords: 2 } = *base else { return None };
        let [low, high] = [0, 1].map(|k| self.scalars.get(usize::from(code) + k).copied());
        low.filter(|low| matches!(low, Held::User(_)) && high == Some(Held::Word(0)))
    }
}

fn plain(v: &Valu) -> bool {
    v.sdwa.is_none() && v.dpp.is_none() && !v.clamp && v.neg | v.abs | v.opsel | v.omod == 0
}

fn listed(insts: &[Instruction], opts: &ShaderOptions) -> Option<Lists> {
    if opts.stage != ShaderStage::Compute || opts.wave64 || opts.workgroup_size != [32, 1, 1] || opts.user_sgpr_base != 0 {
        return None;
    }
    let group = opts.compute_rsrc2 >> 1 & 0x1f;
    if opts.compute_rsrc2 >> 7 & 3 != 3 || group != u32::from(opts.user_sgpr_count) {
        return None;
    }
    let mut head = Head { scalars: [Held::Other; 128], vectors: [Held::Other; 256] };
    for k in 0..group {
        head.scalars[k as usize] = Held::User(k);
    }
    head.scalars[group as usize] = Held::Group(0);
    head.scalars[group as usize + 1] = Held::Group(1);
    head.vectors[0] = Held::Lane;
    for inst in insts.iter().take(HEAD) {
        let (name, fields) = (inst.name()?, inst.fields(false));
        if inst.encoding == Encoding::Sopp {
            if name.starts_with("s_cbranch") || matches!(name, "s_branch" | "s_endpgm" | "s_barrier") {
                return None;
            }
            continue;
        }
        if name.starts_with("v_cmpx") {
            let Fields::Valu(v) = &fields else { return None };
            let [a, b] = &v.src[..] else { return None };
            return match (name, head.of(a), head.of(b)) {
                ("v_cmpx_gt_u32", Held::Rays(l), Held::Ray) | ("v_cmpx_lt_u32", Held::Ray, Held::Rays(l)) if plain(v) => Some(l),
                _ => None,
            };
        }
        head.step(name, &fields);
    }
    None
}

pub fn lists(code: &[u8], opts: &ShaderOptions) -> Option<Lists> {
    listed(&crate::gfx10::decode(code).ok()?, opts)
}

pub(super) fn repeats(name: &str) -> bool {
    matches!(
        name,
        "v_or_b32" | "v_and_b32" | "v_min_u32" | "v_max_u32" | "v_min_i32" | "v_max_i32" | "v_min_f32" | "v_max_f32"
    )
}

pub(super) fn allowed(insts: &[Instruction], opts: &ShaderOptions) -> bool {
    opts.target.lone_lanes
        && !opts.dispatch_threads
        && opts.lds_bytes == 0
        && opts.scratch_bytes == 0
        && listed(insts, opts).is_some()
        && insts.iter().all(apart)
}

fn apart(inst: &Instruction) -> bool {
    let Some(name) = inst.name() else { return false };
    let fields = inst.fields(false);
    let e = Effects::of(inst, &fields, false);
    let local = Spaces::LDS.or(Spaces::GDS).or(Spaces::SCRATCH);
    if e.fence.barrier || e.fence.message || e.memory.touches(local) || name.starts_with("v_mbcnt") {
        return false;
    }
    match &fields {
        Fields::Image { op, .. } => !op.implicit_lod(),
        Fields::Valu(_) if matches!(name, "v_readfirstlane_b32" | "v_readlane_b32" | "v_writelane_b32" | "v_permlanex16_b32") => true,
        Fields::Valu(v) if v.dpp.is_some() => repeats(name),
        _ => !e.lanes.cross,
    }
}

pub(super) fn read_when_off(f: &mut Func, reads: &[V]) -> usize {
    let g = Graph::of(f);
    let live = needed(f, &g.order);
    let mut users: HashMap<V, Vec<V>> = HashMap::default();
    for (k, inst) in f.insts.iter().enumerate().filter(|&(k, _)| live[k]) {
        for &a in inst.args.iter().chain(&inst.guard) {
            users.entry(a).or_default().push(V(k as u32));
        }
    }
    let ends: HashSet<V> = g.order.iter().filter_map(|&b| if let End::If(c, ..) = f.blocks[b as usize].end { Some(c) } else { None }).collect();
    let mut freed = 0;
    loop {
        let before = freed;
        for &v in reads.iter().rev().filter(|v| live[v.0 as usize]) {
            if let Some(on) = f.insts[v.0 as usize].guard
                && escapes(f, &users, &ends, v, on)
            {
                f.insts[v.0 as usize].guard = None;
                freed += 1;
            }
        }
        if freed == before {
            return freed;
        }
    }
}

fn reusable(op: Op) -> bool {
    match op {
        Op::Memory { coherent: false, .. }
        | Op::Typed { coherent: false, stored: false }
        | Op::Fetch { .. }
        | Op::ImageRead { coherent: false, .. }
        | Op::Title { .. }
        | Op::Block { .. } => true,
        Op::Sample(s) => matches!(s.lod, Lod::Level | Lod::Zero | Lod::Gradients),
        _ => false,
    }
}

fn independent(f: &Func, v: V, before: &[V]) -> bool {
    let inst = &f.insts[v.0 as usize];
    let mut stack: Vec<_> = inst.args.iter().copied().chain(inst.guard).collect();
    for _ in 0..128 {
        let Some(a) = stack.pop() else { return true };
        let src = &f.insts[a.0 as usize];
        if src.home == NOWHERE {
            stack.extend_from_slice(&src.args);
        } else if before.contains(&a) {
            return false;
        }
    }
    false
}

fn batches(f: &mut Func, b: At, width: usize) {
    let body = &f.blocks[b as usize].body;
    let mut start = 0;
    let mut order = Vec::with_capacity(body.len());
    while start < body.len() {
        let v = body[start];
        let inst = &f.insts[v.0 as usize];
        let Some(guard) = inst.guard.filter(|_| reusable(inst.op)) else {
            order.push(v);
            start += 1;
            continue;
        };
        let mut end = start + 1;
        while end < body.len() && end - start < width {
            let next = body[end];
            if !reusable(f.op(next)) || !independent(f, next, &body[start..end]) {
                break;
            }
            end += 1;
        }
        let same = |&&a: &&V| f.insts[a.0 as usize].guard == Some(guard);
        order.extend(body[start..end].iter().filter(same).copied());
        order.extend(body[start..end].iter().filter(|v| !same(v)).copied());
        start = end;
    }
    f.blocks[b as usize].body = order;
}

pub(super) fn resolve(f: &mut Func, sm: u8) {
    let graph = Graph::of(f);
    let mut ages = vec![None; f.blocks.len()];
    let mut serial = 0usize;
    let mut reads = HashMap::default();
    let mut share = HashMap::default();
    let (span, width) = match sm {
        75 | 86 => (48, 6),
        89 => (24, 8),
        _ => (32, 12),
    };
    for &b in &graph.order {
        let block = &f.blocks[b as usize];
        serial += 1;
        let mut age = block.preds.first().and_then(|&p| ages[p as usize])
            .filter(|&a| block.preds.iter().all(|&p| ages[p as usize] == Some(a)))
            .unwrap_or(serial);
        for &v in &block.body {
            serial += 1;
            let inst = &f.insts[v.0 as usize];
            if !reusable(inst.op) {
                if inst.op.writes() || inst.op.reads() {
                    age = serial;
                }
                continue;
            }
            let key = (inst.op, inst.ty, inst.args.clone(), inst.guard, inst.exact);
            if let Some(&(previous, at, since, last)) = reads.get(&key)
                && age == since && serial - last <= span && graph.dominates(at, b)
            {
                share.insert(v, previous);
                continue;
            }
            reads.insert(key, (v, b, age, serial));
        }
        ages[b as usize] = Some(age);
    }
    flow::swap_uses(f, &share, |_| true, &HashSet::default());
    for b in graph.order {
        f.blocks[b as usize].body.retain(|v| !share.contains_key(v));
        batches(f, b, width);
    }
}

use std::borrow::Cow;
use std::rc::Rc;

use super::build::{EXEC, Lane, Piece, Reg, Set, Touched, pair};
use super::emit::Emit;
use super::ir::*;
use super::{Refused, refuse};
use crate::gfx10::blocks::{Block, Terminator};
use crate::gfx10::{BVH_A16_HALVES, Fields, Instruction, Operand};
use crate::ir::ops::*;
use crate::spirv::rayquery::{
    AttrKind, AttrLoad, AttrSource, Callback, CallbackBody, CommitDecision, InputSrc, InstanceMask, LiveOutKind, Plan,
    PreboundLane, Query, Reg as Held, TMin, make_stub_inst, query_sentinel, ray_flag,
};
use crate::spirv::{LIVING_TOPS, RayNodes};

type Done = Result<(), Refused>;

const MISS: u32 = u32::MAX;
const BOX16: u32 = 4;
const BOX32: u32 = 5;
const CORNERS: [[usize; 3]; 4] = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]];
const TITLE_BYTES_SHIFTED: u32 = 1 << 29;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Ray {
    Kind,
    Distance,
    Weights,
    Front,
    Custom,
    Instance,
    Offset,
    Geometry,
    Primitive,
    Row(u8),
    Corner(u8),
}

impl Ray {
    fn ty(self) -> Ty {
        match self {
            Self::Distance => Ty::F32,
            Self::Weights => Ty::Floats(2),
            Self::Front => Ty::Bool,
            Self::Row(_) => Ty::Floats(4),
            Self::Corner(_) => Ty::Floats(3),
            _ => Ty::U32,
        }
    }

    fn of(kind: AttrKind) -> Option<Self> {
        Some(match kind {
            AttrKind::InstanceId => Self::Custom,
            AttrKind::InstanceIndex => Self::Instance,
            AttrKind::InstanceContribution => Self::Offset,
            AttrKind::GeometryIndexShl8 => Self::Geometry,
            AttrKind::PrimitiveIndex => Self::Primitive,
            AttrKind::ObjToWorldRow(row) => Self::Row(row.min(2)),
            AttrKind::TriVertex(k) => Self::Corner(k.min(2)),
            AttrKind::ConstU32(_) => return None,
        })
    }
}

pub(super) fn is_ray(inst: &Instruction) -> bool {
    matches!(inst.name(), Some("image_bvh64_intersect_ray" | "image_bvh_intersect_ray"))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Slot {
    Total(usize, usize),
    Pick(usize),
    Word(usize, AttrKind),
}

#[derive(Default)]
pub(super) struct Walks {
    plan: Option<Rc<Plan>>,
    spans: Vec<Touched>,
    slots: Vec<Slot>,
    commit: Option<(u8, usize, bool)>,
}

pub(super) const COMMIT: Reg = Reg::Flag(0);

fn hit_flag(query: usize) -> Reg {
    Reg::Flag(1 + query as u16)
}

impl Walks {
    pub fn of(plan: Plan) -> Self {
        Self { plan: plan.is_active().then(|| Rc::new(plan)), ..Self::default() }
    }
}

fn scalars_out(query: &Query) -> Set {
    query.live_outs.iter().fold(0, |m, &(reg, _)| match reg {
        Held::S(c) => m | 1 << c.min(127),
        _ => m,
    })
}

fn apart(query: &Query) -> bool {
    let vector = |r: &Held| matches!(r, Held::V(_));
    query.accumulators.iter().all(|a| {
        vector(&a.header_reg) && vector(&a.next_reg) && a.in_loop_regs.iter().all(vector) && a.out_regs.iter().all(vector)
    }) && query.live_outs.iter().all(|(r, kind)| vector(r) || *kind == LiveOutKind::IterOverflowZero)
}

impl Lane<'_> {
    pub fn pieces<'p>(&mut self, insts: &'p [Instruction], list: Vec<Block>) -> Vec<Piece<'p>> {
        let mut out: Vec<Piece> = list
            .into_iter()
            .enumerate()
            .map(|(id, b)| Piece {
                insts: Cow::Borrowed(&insts[b.range.start..b.range.start + b.body_len]),
                term: b.term,
                id,
                walk: None,
                leaves: None,
            })
            .collect();
        let Some(plan) = self.walks.plan.clone() else { return out };
        for query in &plan.query_list {
            let mut all = Touched::default();
            for &b in &query.loop_blocks {
                out[b].insts.iter().for_each(|i| all.step(i, self.wave64));
            }
            self.walks.spans.push(all);
        }
        for (q, query) in plan.query_list.iter().enumerate() {
            let head = &mut out[query.header];
            head.insts = Cow::Borrowed(&[]);
            head.term = Terminator::Jump(query.exit);
            head.walk = Some(q);
        }
        for (&(b, offset), &value) in &plan.dead_sites {
            if plan.attr_loads.contains_key(&(b, offset)) {
                continue;
            }
            if let Some(k) = out[b].insts.iter().position(|i| i.offset == offset) {
                let stub = make_stub_inst(&out[b].insts[k], value, self.wave64);
                out[b].insts.to_mut()[k] = stub;
            }
        }
        out
    }

    pub fn walk_touches(&self, q: usize) -> (Touched, Set) {
        (self.walks.spans[q].clone(), scalars_out(&self.walks.plan.as_ref().unwrap().query_list[q]))
    }

    fn slot(&mut self, slot: Slot) -> Reg {
        let k = self.walks.slots.iter().position(|&s| s == slot).unwrap_or_else(|| {
            self.walks.slots.push(slot);
            self.walks.slots.len() - 1
        });
        Reg::Kept(k as u16)
    }

    pub fn note_picks(&mut self) {
        let Some(plan) = self.walks.plan.clone() else { return };
        if self.alone {
            return;
        }
        for &m in plan.merged_by_block.get(&self.piece).into_iter().flatten() {
            let held = self.read(Reg::Word(plan.merged_queries[m].inst_reg));
            let slot = self.slot(Slot::Pick(m));
            self.define(slot, held);
        }
    }

    pub fn note_commit(&mut self, offset: usize) {
        let Some((code, at, invert)) = self.walks.commit else { return };
        if at != offset {
            return;
        }
        let bit = self.read(Reg::Mask(code));
        let bit = if invert { self.f.not(bit) } else { bit };
        let (exec, old) = (self.exec(), self.read(COMMIT));
        let bit = self.f.select(exec, bit, old);
        self.define(COMMIT, bit);
    }

    pub fn hit_load(&self, offset: usize) -> Option<AttrLoad> {
        self.walks.plan.as_ref()?.attr_loads.get(&(self.piece, offset)).copied()
    }

    fn ray_reg(&mut self, reg: Held) -> V {
        match reg {
            Held::S(c) => self.read(Reg::Scalar(c)),
            Held::V(r) => self.read(Reg::Word(r)),
            Held::Scc => {
                let v = self.read(Reg::Scc);
                self.f.cast(v, Ty::U32)
            }
        }
    }

    fn ray_set(&mut self, reg: Held, v: V) {
        let v = self.f.cast(v, Ty::U32);
        match reg {
            Held::S(c) => self.write_scalar(c, v),
            Held::V(r) => self.set(r, v),
            Held::Scc => {
                let v = self.f.cast(v, Ty::Bool);
                self.define(Reg::Scc, v);
            }
        }
    }

    fn ray_input(&mut self, src: InputSrc) -> V {
        match src {
            InputSrc::Reg(r) => self.ray_reg(r),
            InputSrc::Const(k) => self.f.word(k),
        }
    }

    pub fn ray_get(&mut self, query: usize, taken: bool, what: Ray, guard: Option<V>) -> V {
        let op = Op::RayGet { query: query as u8, taken, what };
        let guard = guard.filter(|&g| !self.f.is(g, 1));
        let mut beside = None;
        if self.opts.target.tunes(13) {
            let body = &self.f.blocks[self.at as usize].body;
            for (index, &held) in body.iter().enumerate().rev() {
                let inst = &self.f.insts[held.0 as usize];
                match inst.op {
                    Op::RayStep { .. } | Op::RayTake { .. } | Op::RayStart { .. } | Op::Leave | Op::Barrier | Op::Fence => break,
                    Op::RayGet { query: q, taken: same, .. } if usize::from(q) == query && same == taken => {
                        if inst.op == op && (inst.guard.is_none() || inst.guard == guard) {
                            return held;
                        }
                        if inst.guard == guard {
                            beside.get_or_insert(index + 1);
                        }
                    }
                    _ => {}
                }
            }
        }
        let v = self.f.anchor(self.at, op, what.ty(), &[]);
        self.f.only_where(v, guard);
        if let Some(k) = beside {
            self.f.blocks[self.at as usize].body[k..].rotate_right(1);
        }
        v
    }

    fn ray_words(&mut self, kind: AttrKind, v: V) -> Vec<V> {
        match self.f.ty(v) {
            Ty::Floats(n) => (0..n)
                .map(|k| {
                    let x = self.f.part(v, k);
                    self.f.cast(x, Ty::U32)
                })
                .collect(),
            _ if matches!(kind, AttrKind::GeometryIndexShl8) => {
                let n = self.f.word(8);
                vec![self.f.u(Op::Shl, &[v, n])]
            }
            _ => vec![v],
        }
    }

    pub fn hit_read(&mut self, fields: &Fields, load: AttrLoad) -> Done {
        let &Fields::Flat { dst: Some(Operand::Vector { reg, dwords }), .. } = fields else {
            return refuse("a hit read into scalars");
        };
        if let AttrKind::ConstU32(k) = load.kind {
            let v = self.f.word(k);
            self.write(reg, v);
            return Ok(());
        }
        let what = Ray::of(load.kind).unwrap();
        let exec = self.exec();
        let zero = self.f.word(0);
        let words = match load.source {
            AttrSource::Single(q) => {
                let on = if load.candidate { self.f.yes(true) } else { self.read(hit_flag(q)) };
                let guard = self.f.and(exec, on);
                let v = self.ray_get(q, !load.candidate, what, Some(guard));
                let words = self.ray_words(load.kind, v);
                words.into_iter().map(|w| self.f.select(on, w, zero)).collect::<Vec<V>>()
            }
            AttrSource::Merged(m) => {
                let plan = self.walks.plan.clone().unwrap();
                let pick = self.slot(Slot::Pick(m));
                let pick = self.read(pick);
                let mut words = vec![zero; 4];
                for &q in plan.merged_queries[m].queries.iter().rev() {
                    let mine = self.f.word(query_sentinel(q));
                    let mine = self.f.b(Op::UCmp(Cmp::Eq), &[pick, mine]);
                    let found = if what.ty() == Ty::U32 {
                        let slot = self.slot(Slot::Word(q, load.kind));
                        vec![self.read(slot)]
                    } else {
                        let guard = self.f.and(exec, mine);
                        let v = self.ray_get(q, true, what, Some(guard));
                        self.ray_words(load.kind, v)
                    };
                    for (word, found) in words.iter_mut().zip(found) {
                        *word = self.f.select(mine, found, *word);
                    }
                }
                words
            }
        };
        for (k, v) in words.into_iter().enumerate().take(usize::from(dwords).clamp(1, 4)) {
            self.write(reg.wrapping_add(k as u8), v);
        }
        Ok(())
    }

    fn fixed_wide(&mut self, address: u64) -> [V; 2] {
        [self.f.word(address as u32), self.f.word((address >> 32) as u32)]
    }

    fn top_tree(&mut self, query: &Query, active: V) -> (V, bool, V, V) {
        if self.opts.rq_null_tlas_counter == Some(0) {
            let zero = self.f.word(0);
            let null = self.f.pure(Op::Join64, Ty::U64, &[zero, zero]);
            let no = self.f.yes(false);
            return (null, true, no, no);
        }
        let lo = self.ray_input(query.tlas.base_lo);
        let hi = self.ray_input(query.tlas.base_hi);
        let byte = self.f.word(0xff);
        let hi = self.f.u(Op::And, &[hi, byte]);
        let zero = self.f.word(0);
        let less = self.f.word(u32::MAX);
        let most = self.f.word(TITLE_BYTES_SHIFTED - 1);
        let below = self.f.u(Op::IAdd, &[lo, less]);
        let below = self.f.b(Op::UCmp(Cmp::Lt), &[below, most]);
        let near = self.f.b(Op::UCmp(Cmp::Eq), &[hi, zero]);
        let named = self.f.and(below, near);
        let wide = self.f.pure(Op::Join64, Ty::U64, &[lo, hi]);
        let eight = self.f.word(8);
        let title = self.f.pure(Op::Shl64, Ty::U64, &[wide, eight]);
        let (tree, own, valid) = match self.opts.rq_living_tops {
            None => (title, false, named),
            Some(list) => {
                let inside = self.f.and(active, named);
                let record = self.f.anchor(self.at, Op::Memory { dwords: 4, align: 16, coherent: false, fixed: false }, Ty::Words(4), &[title, inside]);
                let [a, b, row] = [0, 1, 2].map(|k| self.f.part(record, k));
                let last = self.f.word(LIVING_TOPS - 1);
                let row = self.f.u(Op::And, &[row, last]);
                let three = self.f.word(3);
                let row = self.f.u(Op::Shl, &[row, three]);
                let [x, y] = self.fixed_wide(list);
                let op = Op::Title { dwords: 2, offset: 0, wide: false };
                let living = self.f.anchor(self.at, op, Ty::Words(2), &[x, y, row]);
                let [c, d] = [0, 1].map(|k| self.f.part(living, k));
                let same = self.f.b(Op::UCmp(Cmp::Eq), &[a, c]);
                let also = self.f.b(Op::UCmp(Cmp::Eq), &[b, d]);
                let same = self.f.and(same, also);
                let any = self.f.u(Op::Or, &[a, b]);
                let some = self.f.b(Op::UCmp(Cmp::Ne), &[any, zero]);
                let alive = self.f.and(same, some);
                (self.f.pure(Op::Join64, Ty::U64, &[a, b]), true, self.f.and(named, alive))
            }
        };
        (tree, own, valid, named)
    }

    fn part_on(&mut self) -> V {
        if self.opts.rq_null_tlas_counter == Some(0) {
            return self.f.yes(true);
        }
        let Some((word, bit)) = self.opts.rq_part_off else { return self.f.yes(true) };
        let [x, y] = self.fixed_wide(word);
        let off = self.f.anchor(self.at, Op::Title { dwords: 1, offset: 0, wide: false }, Ty::Words(1), &[x, y]);
        let off = self.f.part(off, 0);
        let (bit, zero) = (self.f.word(bit), self.f.word(0));
        let off = self.f.u(Op::And, &[off, bit]);
        self.f.b(Op::UCmp(Cmp::Eq), &[off, zero])
    }

    fn count_lost(&mut self, active: V, valid: V, named: V) {
        let Some(counter) = self.opts.rq_null_tlas_counter.filter(|&va| va != 0) else { return };
        let lost = self.f.not(valid);
        let lost = self.f.and(active, lost);
        let [x, y] = self.fixed_wide(counter);
        let at = self.f.pure(Op::Join64, Ty::U64, &[x, y]);
        let (four, zero) = (self.f.word(4), self.f.word(0));
        let more = if self.opts.rq_living_tops.is_some() { self.f.select(named, four, zero) } else { zero };
        let at = self.f.pure(Op::Add64, Ty::U64, &[at, more]);
        let (inside, one) = (self.f.yes(true), self.f.word(1));
        let v = self.f.anchor(self.at, Op::BufferAtomic(Atomic::Add), Ty::U32, &[at, inside, one]);
        self.f.insts[v.0 as usize].guard = Some(lost);
    }

    fn ray_flags(&mut self, plan: &Plan, q: usize, visibility: bool) -> V {
        let query = &plan.query_list[q];
        let mut fixed = query.const_ray_flags;
        let nearest = query.live_outs.iter().any(|&(_, kind)| kind == LiveOutKind::CommittedRayT);
        if nearest {
            fixed &= !ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH;
        } else if visibility || self.opts.rq_living_tops.is_some() && plan.any_hit_answers(q) {
            fixed |= ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH;
        }
        if self.opts.target.ray_triangles {
            fixed |= ray_flag::SKIP_AABBS;
        }
        let flags = self.f.word(fixed);
        let Some(reg) = query.dyn_ray_flags else { return flags };
        let mut kept: u32 = 0xf7;
        for (set, other) in [
            (ray_flag::FORCE_OPAQUE, ray_flag::FORCE_NON_OPAQUE),
            (ray_flag::CULL_BACK_FACING_TRIANGLES, ray_flag::CULL_FRONT_FACING_TRIANGLES),
            (ray_flag::CULL_OPAQUE, ray_flag::CULL_NON_OPAQUE),
        ] {
            for (set, other) in [(set, other), (other, set)] {
                if query.const_ray_flags & set != 0 {
                    kept &= !other;
                }
            }
        }
        if nearest {
            kept &= !ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH;
        }
        let (more, kept) = (self.ray_reg(reg), self.f.word(kept));
        let more = self.f.u(Op::And, &[more, kept]);
        self.f.u(Op::Or, &[flags, more])
    }

    fn ray_mask(&mut self, query: &Query) -> V {
        let byte = self.f.word(0xff);
        match query.instance_mask {
            InstanceMask::Const(m) => self.f.word(m.into()),
            InstanceMask::Reg(r) => {
                let v = self.ray_reg(r);
                self.f.u(Op::And, &[v, byte])
            }
            InstanceMask::RegShr24(r) => {
                let (v, n) = (self.ray_reg(r), self.f.word(24));
                self.f.u(Op::Shr, &[v, n])
            }
        }
    }

    pub fn walk(&mut self, q: usize) -> Done {
        let plan = self.walks.plan.clone().unwrap();
        let query = &plan.query_list[q];
        if !apart(query) {
            return refuse("a walk whose lanes count together");
        }
        let masks = self.masks;
        let exec = self.exec();
        let active = match query.active_mask_sgpr {
            Some(code) => {
                let on = self.read(Reg::Mask(code));
                self.f.and(exec, on)
            }
            None => exec,
        };
        let far = self.ray_input(query.tmax_src);
        let origin = query.origin_srcs.map(|s| self.ray_input(s));
        let along = query.dir_srcs.map(|s| self.ray_input(s));
        // The console only compares each hit's distance with the ray's bounds, so it takes any. A host's query may be
        // given no negative or NaN bound and no lower one past the upper: a negative lower bound lets every hit through,
        // as 0 does, and with the others the ray misses. As bits, a negative or NaN bound is past infinity.
        let zero = self.f.word(0);
        let infinity = self.f.word(f32::INFINITY.to_bits());
        let far_fits = self.f.b(Op::UCmp(Cmp::Le), &[far, infinity]);
        let (near, bounds_fit) = match query.tmin {
            TMin::Zero => (zero, far_fits),
            TMin::Reg(r) => {
                let bits = self.ray_reg(r);
                let magnitude = self.f.word(0x7FFF_FFFF);
                let magnitude = self.f.u(Op::And, &[bits, magnitude]);
                let number = self.f.b(Op::UCmp(Cmp::Le), &[magnitude, infinity]);
                let negative = self.f.b(Op::SCmp(Cmp::Lt), &[bits, zero]);
                let clamped = self.f.select(negative, zero, bits);
                let ordered = self.f.b(Op::UCmp(Cmp::Le), &[clamped, far]);
                let fits = self.f.and(number, ordered);
                let fits = self.f.and(fits, far_fits);
                (clamped, fits)
            }
        };
        let mask = self.ray_mask(query);
        let visibility = self.opts.target.tunes(12) && plan.stops_at_hit(q, self.wave64);
        let flags = self.ray_flags(&plan, q, visibility);
        let (tree, own, valid, named) = self.top_tree(query, active);
        let on = self.part_on();
        let totals: Vec<V> = query.accumulators.iter().map(|a| self.ray_reg(a.header_reg)).collect();
        let before_hit = self.read(hit_flag(q));
        let mut args = vec![tree, flags, mask];
        for w in origin.into_iter().chain([near]).chain(along).chain([far]) {
            args.push(self.f.cast(w, Ty::F32));
        }
        let can = self.f.and(active, valid);
        let can = self.f.and(can, on);
        let can = self.f.and(can, bounds_fit);
        let can = if self.opts.target.tunes(12) {
            let visible = self.f.b(Op::UCmp(Cmp::Ne), &[mask, zero]);
            self.f.and(can, visible)
        } else {
            can
        };
        let before = self.at;
        let [start, head, skip, done, after] = std::array::from_fn(|_| self.block());
        self.f.end(before, End::If(can, start, skip));
        self.seal(start);
        self.seal(skip);

        self.at = skip;
        self.count_lost(active, valid, named);
        let (zero, no) = (self.f.word(0), self.f.yes(false));
        let mut missed: Vec<(Held, V)> = Vec::new();
        for &(reg, kind) in &query.live_outs {
            match kind {
                LiveOutKind::CommittedHitSentinel | LiveOutKind::IterOverflowZero => missed.push((reg, zero)),
                LiveOutKind::CommittedRayT => missed.push((reg, far)),
                LiveOutKind::Accumulator(k) => missed.push((reg, totals[k])),
                _ => {}
            }
        }
        for (a, &total) in query.accumulators.iter().zip(&totals) {
            missed.extend(a.out_regs.iter().map(|&r| (r, total)));
        }
        for (reg, v) in missed {
            let v = match reg {
                Held::V(_) => {
                    let old = self.ray_reg(reg);
                    self.f.select(active, v, old)
                }
                _ => v,
            };
            self.ray_set(reg, v);
        }
        let none = self.f.select(active, no, before_hit);
        self.define(hit_flag(q), none);
        self.f.end(skip, End::Jump(after));

        self.masks = masks;
        self.at = start;
        self.f.anchor(start, Op::RayStart { query: q as u8, own }, Ty::None, &args);
        for (k, &total) in totals.iter().enumerate() {
            let slot = self.slot(Slot::Total(q, k));
            self.define(slot, total);
        }
        self.f.end(start, End::Jump(head));
        self.at = head;
        let more = self.f.anchor(head, Op::RayStep { query: q as u8 }, Ty::Bool, &[]);
        match &query.callback {
            None => self.f.end(head, End::If(more, head, done)),
            Some(callback) => {
                let found = self.block();
                self.f.end(head, End::If(more, found, done));
                self.seal(found);
                self.at = found;
                self.candidate(&plan, q, callback, [before, head, done], far, visibility)?;
            }
        }
        self.seal(head);
        self.seal(done);

        self.at = done;
        self.masks = masks;
        let totals: Vec<V> = (0..totals.len())
            .map(|k| {
                let slot = self.slot(Slot::Total(q, k));
                self.read(slot)
            })
            .collect();
        self.over[done as usize] = Some(before);
        let hole = self.f.undef(Ty::U32);
        for r in self.walks.spans[q].words() {
            self.set(r, hole);
        }
        let hit = self.ray_is(q, true, RQ_COMMITTED_TRIANGLE);
        self.define(hit_flag(q), hit);
        let mark = self.f.word(query_sentinel(q));
        let mut found: Vec<(Held, V)> = Vec::new();
        for (a, &total) in query.accumulators.iter().zip(&totals) {
            found.extend(a.out_regs.iter().map(|&r| (r, total)));
        }
        for &(reg, kind) in &query.live_outs {
            let v = match kind {
                LiveOutKind::CommittedHitSentinel => self.f.select(hit, mark, zero),
                LiveOutKind::IterOverflowZero => zero,
                LiveOutKind::Accumulator(k) => totals[k],
                LiveOutKind::CommittedRayT => {
                    let t = self.ray_get(q, true, Ray::Distance, Some(hit));
                    let t = self.f.cast(t, Ty::U32);
                    self.f.select(hit, t, far)
                }
                LiveOutKind::CommittedBaryU | LiveOutKind::CommittedBaryV => {
                    let old = self.old(before, reg);
                    let w = self.ray_get(q, true, Ray::Weights, Some(hit));
                    let w = self.f.part(w, u8::from(kind == LiveOutKind::CommittedBaryV));
                    let w = self.f.cast(w, Ty::U32);
                    self.f.select(hit, w, old)
                }
                LiveOutKind::CommittedFrontFace => {
                    let old = self.old(before, reg);
                    let front = self.ray_get(q, true, Ray::Front, Some(hit));
                    let face = self.face(front);
                    self.f.select(hit, face, old)
                }
            };
            found.push((reg, v));
        }
        for (reg, v) in found {
            self.ray_set(reg, v);
        }
        self.keep_words(&plan, q, hit);
        self.f.end(done, End::Jump(after));
        self.seal(after);
        self.at = after;
        self.masks = masks & !scalars_out(query);
        Ok(())
    }

    fn old(&mut self, before: At, reg: Held) -> V {
        match reg {
            Held::V(r) => self.read_at(before, Reg::Word(r)),
            Held::S(c) => self.read_at(before, Reg::Scalar(c)),
            Held::Scc => self.f.word(0),
        }
    }

    fn face(&mut self, front: V) -> V {
        let (yes, no) = (self.f.word(0xfe), self.f.word(0xff));
        self.f.select(front, yes, no)
    }

    fn ray_is(&mut self, q: usize, taken: bool, kind: u32) -> V {
        let have = self.ray_get(q, taken, Ray::Kind, None);
        let kind = self.f.word(kind);
        self.f.b(Op::UCmp(Cmp::Eq), &[have, kind])
    }

    fn keep_words(&mut self, plan: &Plan, q: usize, hit: V) {
        let mut kinds: Vec<AttrKind> = Vec::new();
        let mut loads: Vec<_> = plan.attr_loads.iter().collect();
        loads.sort_by_key(|&(&site, _)| site);
        for (_, load) in loads {
            if let AttrSource::Merged(m) = load.source
                && plan.merged_queries[m].queries.contains(&q)
                && !kinds.contains(&load.kind)
                && Ray::of(load.kind).is_some_and(|what| what.ty() == Ty::U32)
            {
                kinds.push(load.kind);
            }
        }
        for kind in kinds {
            let v = self.ray_get(q, true, Ray::of(kind).unwrap(), Some(hit));
            let word = self.ray_words(kind, v)[0];
            let slot = self.slot(Slot::Word(q, kind));
            self.define(slot, word);
        }
    }

    fn candidate(
        &mut self,
        plan: &Plan,
        q: usize,
        callback: &Callback,
        [before, head, done]: [At; 3],
        far: V,
        visibility: bool,
    ) -> Done {
        let query = &plan.query_list[q];
        let latch = self.block();
        if !self.opts.target.ray_triangles {
            let triangle = self.ray_is(q, false, RQ_CANDIDATE_TRIANGLE);
            let body = self.block();
            self.f.end(self.at, End::If(triangle, body, latch));
            self.seal(body);
            self.at = body;
        }
        let totals: Vec<V> = (0..query.accumulators.len())
            .map(|k| {
                let slot = self.slot(Slot::Total(q, k));
                self.read(slot)
            })
            .collect();
        self.over[self.at as usize] = Some(before);
        let masks = self.masks;
        let alone = std::mem::replace(&mut self.alone, true);
        let piece = self.piece;
        self.masks |= pair(EXEC, true);
        let (yes, no) = (self.f.yes(true), self.f.yes(false));
        self.define(Reg::Mask(EXEC), yes);
        let front = self.ray_get(q, false, Ray::Front, None);
        for &(code, bit) in &callback.prebound_sgpr_masks {
            let bit = match bit {
                PreboundLane::Const(on) => self.f.yes(on),
                PreboundLane::CandFrontFace => front,
            };
            self.write_mask(&Operand::Scalar { code, dwords: 1 + u8::from(self.wave64) }, bit);
        }
        let carried: Vec<(Held, V)> = callback.forwarded_regs.iter().map(|&(to, from)| (to, self.old(before, from))).collect();
        for (to, v) in carried {
            self.ray_set(to, v);
        }
        for (a, &total) in query.accumulators.iter().zip(&totals) {
            self.ray_set(a.header_reg, total);
            for &r in &a.in_loop_regs {
                self.ray_set(r, total);
            }
        }
        let t = self.ray_get(q, false, Ray::Distance, None);
        self.ray_set(callback.cand_t_reg, t);
        let (one, minus) = (self.f.float(1.0), self.f.float(-1.0));
        let turn = self.f.select(front, one, minus);
        self.ray_set(callback.cand_inv_d_reg, turn);
        if let Some(r) = callback.cand_ff_reg {
            let face = self.face(front);
            self.ray_set(r, face);
        }
        if callback.cand_u_reg.is_some() || callback.cand_v_reg.is_some() {
            let w = self.ray_get(q, false, Ray::Weights, None);
            for (k, r) in [callback.cand_u_reg, callback.cand_v_reg].into_iter().enumerate() {
                if let Some(r) = r {
                    let w = self.f.part(w, k as u8);
                    self.ray_set(r, w);
                }
            }
        }
        let mark = self.f.word(query_sentinel(q));
        for &r in callback.cand_tri_regs.iter().chain(&callback.cand_inst_regs) {
            self.ray_set(r, mark);
        }
        let flags = self.f.word(callback.cand_flag_init);
        for &r in &callback.cand_flag_regs {
            self.ray_set(r, flags);
        }
        let taken = self.ray_is(q, true, RQ_COMMITTED_TRIANGLE);
        let zero = self.f.word(0);
        let t = self.ray_get(q, true, Ray::Distance, Some(taken));
        let t = self.f.cast(t, Ty::U32);
        let t = self.f.select(taken, t, far);
        self.ray_set(callback.committed_t_old_reg, t);
        let [tri, inst, u, v, face] = callback.committed_old_regs;
        for r in [tri, inst].into_iter().flatten() {
            let v = self.f.select(taken, mark, zero);
            self.ray_set(r, v);
        }
        if u.is_some() || v.is_some() {
            let w = self.ray_get(q, true, Ray::Weights, Some(taken));
            for (k, r) in [u, v].into_iter().enumerate() {
                if let Some(r) = r {
                    let w = self.f.part(w, k as u8);
                    let w = self.f.cast(w, Ty::U32);
                    let w = self.f.select(taken, w, zero);
                    self.ray_set(r, w);
                }
            }
        }
        if let Some(r) = face {
            let front = self.ray_get(q, true, Ray::Front, Some(taken));
            let front = self.face(front);
            let none = self.f.word(0xff);
            let front = self.f.select(taken, front, none);
            self.ray_set(r, front);
        }
        self.define(COMMIT, no);
        self.walks.commit = match callback.commit_decision {
            CommitDecision::Mask { mask_reg, at_offset, invert } => Some((mask_reg, at_offset, invert)),
            _ => None,
        };
        let out = self.block();
        let list: Vec<Piece> = match &callback.body {
            CallbackBody::Inline { orig_block, insts } => {
                vec![Piece { insts: Cow::Borrowed(insts), term: Terminator::End, id: *orig_block, walk: None, leaves: None }]
            }
            CallbackBody::Blocks { sub_cfg } => sub_cfg
                .cfg
                .blocks
                .iter()
                .zip(&sub_cfg.orig_block_ids)
                .map(|(b, &id)| Piece { insts: Cow::Borrowed(&b.insts), term: b.term.clone(), id, walk: None, leaves: None })
                .collect(),
        };
        self.region(&list, Some(out))?;
        self.walks.commit = None;
        let next: Vec<V> = query.accumulators.iter().map(|a| self.ray_reg(a.next_reg)).collect();
        for (k, v) in next.into_iter().enumerate() {
            let slot = self.slot(Slot::Total(q, k));
            self.define(slot, v);
        }
        if !self.cone.is_empty()
            && let Some(walk) = plan.sun_walk(q)
        {
            self.sun_decide(q, walk)?;
        }
        let take = match callback.commit_decision {
            CommitDecision::Always => yes,
            CommitDecision::Never => no,
            CommitDecision::Mask { .. } => self.read(COMMIT),
        };
        let leave = if callback.abort_on_commit || visibility { done } else { latch };
        match self.f.constant(take) {
            Some(0) => self.f.end(self.at, End::Jump(latch)),
            Some(_) => {
                self.f.anchor(self.at, Op::RayTake { query: q as u8 }, Ty::None, &[]);
                self.f.end(self.at, End::Jump(leave));
            }
            None => {
                let accept = self.block();
                self.f.end(self.at, End::If(take, accept, latch));
                self.seal(accept);
                self.f.anchor(accept, Op::RayTake { query: q as u8 }, Ty::None, &[]);
                self.f.end(accept, End::Jump(leave));
            }
        }
        self.seal(latch);
        if !self.f.blocks[latch as usize].preds.is_empty() {
            self.f.end(latch, End::Jump(head));
        }
        self.alone = alone;
        self.masks = masks;
        self.piece = piece;
        Ok(())
    }

    fn quad(&mut self, at: V, bytes: u32, guard: Option<V>) -> [V; 4] {
        let at = if bytes == 0 {
            at
        } else {
            let k = self.f.word(bytes);
            self.f.pure(Op::Add64, Ty::U64, &[at, k])
        };
        let inside = self.f.yes(true);
        let v = self.f.anchor(self.at, Op::Memory { dwords: 4, align: 16, coherent: false, fixed: false }, Ty::Words(4), &[at, inside]);
        self.f.only_where(v, guard);
        std::array::from_fn(|k| self.f.part(v, k as u8))
    }

    fn node(&mut self, base: [V; 2], pointer: [V; 2]) -> (V, V) {
        let (low, up) = (self.f.word(!7), self.f.word(3));
        let fresh = |s: &mut Self, far: V, node: V| {
            let index = s.f.u(Op::And, &[node, low]);
            let bytes = s.f.u(Op::Shl, &[index, up]);
            (s.f.pure(Op::Add64, Ty::U64, &[far, bytes]), node)
        };
        let still = self.f.is(base[0], 0) && self.f.is(base[1], 0);
        if still && self.f.op(pointer[0]) == Op::IAdd {
            let of = Args::from_slice(self.f.args(pointer[0]));
            for (tree, node) in [(of[0], of[1]), (of[1], of[0])] {
                if self.f.op(tree) != Op::Low64 {
                    continue;
                }
                let wide = self.f.args(tree)[0];
                if self.f.op(wide) != Op::Shl64 || !self.f.is(self.f.args(wide)[1], 5) {
                    continue;
                }
                let tree = self.f.args(wide)[0];
                let eight = self.f.word(8);
                let far = self.f.pure(Op::Shl64, Ty::U64, &[tree, eight]);
                return fresh(self, far, node);
            }
        }
        if still {
            let index = self.f.u(Op::And, &[pointer[0], low]);
            let wide = self.f.pure(Op::Join64, Ty::U64, &[index, pointer[1]]);
            return (self.f.pure(Op::Shl64, Ty::U64, &[wide, up]), pointer[0]);
        }
        let eight = self.f.word(8);
        let wide = self.f.pure(Op::Join64, Ty::U64, &base);
        let far = self.f.pure(Op::Shl64, Ty::U64, &[wide, eight]);
        fresh(self, far, pointer[0])
    }

    pub fn intersect(&mut self, name: &str, fields: &Fields) -> Done {
        let Fields::Image { data: Operand::Vector { reg, .. }, addr, rsrc, a16, .. } = fields else {
            return refuse("a ray test into scalars");
        };
        if self.opts.target.ray_nodes == RayNodes::Structures {
            return refuse("a ray walk that is no query");
        }
        let desc = self.words(rsrc)?;
        let mut list = Vec::new();
        for a in addr {
            list.extend(self.words(a)?);
        }
        let wide = name == "image_bvh64_intersect_ray";
        let first = 1 + usize::from(wide);
        if desc.len() < 4 || list.len() != first + if *a16 { 7 } else { 10 } {
            return refuse("a ray test with another count of operands");
        }
        let zero = self.f.word(0);
        let byte = self.f.word(0xff);
        let high = self.f.u(Op::And, &[desc[1], byte]);
        let pointer = [list[0], if wide { list[1] } else { zero }];
        let (at, node) = self.node([desc[0], high], pointer);
        let float = |s: &mut Self, k: usize| s.f.cast(list[first + k], Ty::F32);
        let far = float(self, 0);
        let origin: [V; 3] = std::array::from_fn(|c| float(self, 1 + c));
        let (along, inverse): ([V; 3], [V; 3]) = if *a16 {
            let half: Vec<V> = BVH_A16_HALVES
                .iter()
                .map(|&(word, bit)| {
                    let h = self.f.pure(Op::HalfOf((bit / 16) as u8), Ty::Half, &[list[first + 4 + word]]);
                    self.f.cast(h, Ty::F32)
                })
                .collect();
            (std::array::from_fn(|c| half[c]), std::array::from_fn(|c| half[3 + c]))
        } else {
            (std::array::from_fn(|c| float(self, 4 + c)), std::array::from_fn(|c| float(self, 7 + c)))
        };
        let exec = self.exec();
        let seven = self.f.word(7);
        let kind = self.f.u(Op::And, &[node, seven]);
        let six = self.f.word(6);
        let known = self.f.b(Op::UCmp(Cmp::Lt), &[kind, six]);
        let go = self.f.and(exec, known);
        let [test, none, triangle, boxes, after] = std::array::from_fn(|_| self.block());
        self.f.end(self.at, End::If(go, test, none));
        self.seal(test);
        self.seal(none);
        self.at = none;
        let miss = self.f.word(MISS);
        for k in 0..4 {
            self.write(reg.wrapping_add(k), miss);
        }
        self.f.end(none, End::Jump(after));
        self.at = test;
        let quads: [[V; 4]; 4] = std::array::from_fn(|k| self.quad(at, 16 * k as u32, None));
        let words: Vec<V> = quads.iter().flatten().copied().collect();
        let four = self.f.word(BOX16);
        let leaf = self.f.b(Op::UCmp(Cmp::Lt), &[kind, four]);
        self.f.end(test, End::If(leaf, triangle, boxes));
        self.seal(triangle);
        self.seal(boxes);
        self.at = triangle;
        let hit = self.triangle(kind, &words, origin, along);
        for (k, v) in hit.into_iter().enumerate() {
            let v = self.f.cast(v, Ty::U32);
            self.set(reg.wrapping_add(k as u8), v);
        }
        self.f.end(triangle, End::Jump(after));
        self.at = boxes;
        let five = self.f.word(BOX32);
        let full = self.f.b(Op::UCmp(Cmp::Eq), &[kind, five]);
        let more: [[V; 4]; 3] = std::array::from_fn(|k| self.quad(at, 64 + 16 * k as u32, Some(full)));
        let words: Vec<V> = words.into_iter().chain(more.into_iter().flatten()).collect();
        let near = self.children(full, &words, far, origin, inverse);
        for (k, v) in near.into_iter().enumerate() {
            self.set(reg.wrapping_add(k as u8), v);
        }
        self.f.end(boxes, End::Jump(after));
        self.seal(after);
        self.at = after;
        Ok(())
    }

    fn below_zero(&mut self, v: V) -> V {
        let (bits, zero) = (self.f.cast(v, Ty::U32), self.f.word(0));
        self.f.b(Op::SCmp(Cmp::Lt), &[bits, zero])
    }

    fn children(&mut self, full: V, words: &[V], far: V, origin: [V; 3], inverse: [V; 3]) -> [V; 4] {
        let back = inverse.map(|v| self.below_zero(v));
        let less = origin.map(|v| self.f.f(Op::FNeg, &[v]));
        let (zero, never, miss) = (self.f.float(0.0), self.f.float(f32::INFINITY), self.f.word(MISS));
        let mut found = Vec::with_capacity(4);
        for i in 0..4 {
            let mut enter = zero;
            let mut leave = far;
            let mut ends = [[zero; 3]; 2];
            for c in 0..3 {
                let corner = |s: &mut Self, high: usize| {
                    let wide = s.f.cast(words[4 + 6 * i + 3 * high + c], Ty::F32);
                    let half = 16 + 12 * i + 6 * high + 2 * c;
                    let narrow = s.f.pure(Op::HalfOf((half / 2 % 2) as u8), Ty::Half, &[words[half / 4]]);
                    let narrow = s.f.cast(narrow, Ty::F32);
                    s.f.select(full, wide, narrow)
                };
                let (low, high) = (corner(self, 0), corner(self, 1));
                for (end, (a, b)) in ends.iter_mut().zip([(high, low), (low, high)]) {
                    let plane = self.f.select(back[c], a, b);
                    let was = std::mem::replace(&mut self.f.exact, true);
                    let from = self.f.f(Op::FAdd, &[plane, less[c]]);
                    end[c] = self.f.f(Op::FMul, &[from, inverse[c]]);
                    self.f.exact = was;
                }
            }
            for c in 0..3 {
                enter = self.f.f(Op::FMax, &[enter, ends[0][c]]);
                leave = self.f.f(Op::FMin, &[leave, ends[1][c]]);
            }
            let real = self.f.b(Op::UCmp(Cmp::Ne), &[words[i], miss]);
            let crossed = self.f.b(Op::FCmp(Cmp::Ge, true), &[leave, enter]);
            let hit = self.f.and(real, crossed);
            found.push((self.f.select(hit, enter, never), self.f.select(hit, words[i], miss)));
        }
        for (a, b) in [(0, 2), (1, 3), (0, 1), (2, 3), (1, 2)] {
            let ((x, p), (y, q)) = (found[a], found[b]);
            let swap = self.f.b(Op::FCmp(Cmp::Lt, true), &[y, x]);
            found[a] = (self.f.select(swap, y, x), self.f.select(swap, q, p));
            found[b] = (self.f.select(swap, x, y), self.f.select(swap, p, q));
        }
        std::array::from_fn(|k| found[k].1)
    }

    fn triangle(&mut self, kind: V, words: &[V], origin: [V; 3], along: [V; 3]) -> [V; 4] {
        let less = origin.map(|v| self.f.f(Op::FNeg, &[v]));
        let is: [V; 3] = std::array::from_fn(|k| {
            let k = self.f.word(k as u32 + 1);
            self.f.b(Op::UCmp(Cmp::Eq), &[kind, k])
        });
        let size = along.map(|v| self.f.f(Op::FAbs, &[v]));
        let xy = self.f.b(Op::FCmp(Cmp::Ge, true), &[size[0], size[1]]);
        let xz = self.f.b(Op::FCmp(Cmp::Ge, true), &[size[0], size[2]]);
        let yz = self.f.b(Op::FCmp(Cmp::Ge, true), &[size[1], size[2]]);
        let on_x = self.f.and(xy, xz);
        let not_x = self.f.not(xy);
        let on_y = self.f.and(not_x, yz);
        let turn = |s: &mut Self, v: [V; 3]| -> [V; 3] {
            std::array::from_fn(|k| {
                let [x, y, z] = [v[(1 + k) % 3], v[(2 + k) % 3], v[k]];
                let rest = s.f.select(on_y, y, z);
                s.f.select(on_x, x, rest)
            })
        };
        let d = turn(self, along);
        let corners: Vec<[V; 3]> = (0..3)
            .map(|k| {
                let p: [V; 3] = std::array::from_fn(|c| {
                    let mut at = words[3 * CORNERS[0][k] + c];
                    for (which, corner) in CORNERS.iter().enumerate().skip(1) {
                        let other = words[3 * corner[k] + c];
                        at = self.f.select(is[which - 1], other, at);
                    }
                    let at = self.f.cast(at, Ty::F32);
                    self.f.f(Op::FAdd, &[at, less[c]])
                });
                turn(self, p)
            })
            .collect();
        let minus = [d[0], d[1]].map(|v| self.f.f(Op::FNeg, &[v]));
        let flat = |s: &mut Self, p: [V; 3], c: usize| {
            let far = s.f.f(Op::FMul, &[minus[c], p[2]]);
            s.f.f(Op::Fma, &[p[c], d[2], far])
        };
        let x: Vec<V> = corners.iter().map(|&p| flat(self, p, 0)).collect();
        let y: Vec<V> = corners.iter().map(|&p| flat(self, p, 1)).collect();
        let edge = |s: &mut Self, a: usize, b: usize| {
            let was = std::mem::replace(&mut s.f.exact, true);
            let p = s.f.f(Op::FMul, &[x[a], y[b]]);
            let q = s.f.f(Op::FMul, &[y[a], x[b]]);
            let q = s.f.f(Op::FNeg, &[q]);
            let r = s.f.f(Op::FAdd, &[p, q]);
            s.f.exact = was;
            r
        };
        let u = edge(self, 2, 1);
        let v = edge(self, 0, 2);
        let w = edge(self, 1, 0);
        let sum = self.f.f(Op::FAdd, &[u, v]);
        let sum = self.f.f(Op::FAdd, &[sum, w]);
        let det = self.f.f(Op::FMul, &[sum, d[2]]);
        let t = self.f.f(Op::FMul, &[u, corners[0][2]]);
        let t = self.f.f(Op::Fma, &[v, corners[1][2], t]);
        let t = self.f.f(Op::Fma, &[w, corners[2][2], t]);
        let least = self.f.f(Op::FMin, &[u, v]);
        let least = self.f.f(Op::FMin, &[least, w]);
        let most = self.f.f(Op::FMax, &[u, v]);
        let most = self.f.f(Op::FMax, &[most, w]);
        let zero = self.f.float(0.0);
        let front = self.f.b(Op::FCmp(Cmp::Ge, true), &[least, zero]);
        let behind = self.f.b(Op::FCmp(Cmp::Le, true), &[most, zero]);
        let inside = self.f.or(front, behind);
        let ahead = self.f.f(Op::FMul, &[t, det]);
        let ahead = self.f.b(Op::FCmp(Cmp::Ge, true), &[ahead, zero]);
        let some = self.f.b(Op::FCmp(Cmp::Ne, true), &[det, zero]);
        let hit = self.f.and(inside, ahead);
        let hit = self.f.and(hit, some);
        let bits = self.f.cast(det, Ty::U32);
        let (sign, inf) = (self.f.word(1 << 31), self.f.word(f32::INFINITY.to_bits()));
        let away = self.f.u(Op::And, &[bits, sign]);
        let away = self.f.u(Op::Or, &[away, inf]);
        let away = self.f.cast(away, Ty::F32);
        let t = self.f.select(hit, t, away);
        let eight = self.f.word(3);
        let from = self.f.u(Op::Shl, &[kind, eight]);
        let two = self.f.word(2);
        let weight = |s: &mut Self, more: u32| {
            let more = s.f.word(more);
            let at = s.f.u(Op::IAdd, &[from, more]);
            let which = s.f.u(Op::UBits, &[words[15], at, two]);
            let (one, two) = (s.f.word(1), s.f.word(2));
            let is_v = s.f.b(Op::UCmp(Cmp::Eq), &[which, one]);
            let is_w = s.f.b(Op::UCmp(Cmp::Eq), &[which, two]);
            let r = s.f.select(is_w, w, u);
            let r = s.f.select(is_v, v, r);
            s.f.f(Op::FMul, &[r, d[2]])
        };
        let (i, j) = (weight(self, 0), weight(self, 2));
        [t, det, i, j]
    }
}

impl Emit<'_> {
    fn query(&mut self, query: u8) -> u32 {
        if let Some(&var) = self.queries.get(&query) {
            return var;
        }
        self.b.add_capability(CAP_RAY_QUERY_KHR);
        self.b.add_extension("SPV_KHR_ray_query");
        let ty = self.b.ty_ray_query();
        let var = self.b.local_var(ty);
        self.queries.insert(query, var);
        var
    }

    pub fn ray(&mut self, op: Op, ids: &[u32], id: u32, ty: u32) {
        let f = self.b.ty_f32();
        match op {
            Op::RayStart { query, own } => {
                let var = self.query(query);
                if self.opts.target.ray_triangles {
                    self.b.add_capability(CAP_RAY_TRAVERSAL_PRIMITIVE_CULLING_KHR);
                }
                let at = if own || self.module {
                    ids[0]
                } else {
                    let wide = self.b.ty_u64();
                    let arena = self.global(0);
                    self.t(OP_I_ADD, wide, &[arena, ids[0]])
                };
                let tree = self.b.ty_acceleration_structure();
                let tree = self.t(OP_CONVERT_U_TO_ACCELERATION_STRUCTURE_KHR, tree, &[at]);
                let origin = self.vector(f, &ids[3..6]);
                let along = self.vector(f, &ids[7..10]);
                self.b.emit(OP_RAY_QUERY_INITIALIZE_KHR, &[var, tree, ids[1], ids[2], origin, ids[6], along, ids[10]]);
                self.seen.clear();
            }
            Op::RayStep { query } => {
                let var = self.query(query);
                self.b.define(OP_RAY_QUERY_PROCEED_KHR, ty, id, &[var]);
                self.seen.clear();
            }
            Op::RayTake { query } => {
                let var = self.query(query);
                self.b.emit(OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR, &[var]);
                self.seen.clear();
            }
            Op::RayGet { query, taken, what } => {
                let var = self.query(query);
                let which = self.k(if taken { RQ_INTERSECTION_COMMITTED } else { RQ_INTERSECTION_CANDIDATE });
                let code = match what {
                    Ray::Kind => OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
                    Ray::Distance => OP_RAY_QUERY_GET_INTERSECTION_T_KHR,
                    Ray::Weights => OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
                    Ray::Front => OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR,
                    Ray::Custom => OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR,
                    Ray::Instance => OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR,
                    Ray::Offset => OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_SBT_OFFSET_KHR,
                    Ray::Geometry => OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR,
                    Ray::Primitive => OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR,
                    Ray::Row(row) => {
                        let place = (self.b.current_label(), query, taken, false);
                        let whole = match self.seen.get(&place) {
                            Some(&whole) => whole,
                            None => {
                                let matrix = self.b.ty_mat4x3_f32();
                                let whole = self.t(OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR, matrix, &[var, which]);
                                self.seen.insert(place, whole);
                                whole
                            }
                        };
                        let parts = [0, 1, 2, 3].map(|c| self.t(OP_COMPOSITE_EXTRACT, f, &[whole, c, row.into()]));
                        self.b.define(OP_COMPOSITE_CONSTRUCT, ty, id, &parts);
                        return;
                    }
                    Ray::Corner(corner) => {
                        let place = (self.b.current_label(), query, taken, true);
                        let whole = match self.seen.get(&place) {
                            Some(&whole) => whole,
                            None => {
                                self.b.add_capability(CAP_RAY_QUERY_POSITION_FETCH_KHR);
                                self.b.add_extension("SPV_KHR_ray_tracing_position_fetch");
                                let three = self.b.ty_vec(f, 3);
                                let list = self.b.ty_array(three, 3);
                                let whole =
                                    self.t(OP_RAY_QUERY_GET_INTERSECTION_TRIANGLE_VERTEX_POSITIONS_KHR, list, &[var, which]);
                                self.seen.insert(place, whole);
                                whole
                            }
                        };
                        self.b.define(OP_COMPOSITE_EXTRACT, ty, id, &[whole, corner.into()]);
                        return;
                    }
                };
                self.b.define(code, ty, id, &[var, which]);
            }
            _ => unreachable!("{op:?} is no ray's"),
        }
    }
}

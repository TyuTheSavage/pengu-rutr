
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::gfx10::effects::{self, Sgprs, Vgprs};
use crate::gfx10::{Encoding, Fields, Instruction, NULL, Operand};

use super::cfg::{BasicBlock, Cfg, LiveScalars, Terminator};
use super::tsharp::{self, Tsharps};

mod attrs;
mod callback;
mod detect;
mod emit;
mod ssa;
mod stacks;
#[cfg(test)]
mod tests;
mod walks;

pub use walks::{RayRegs, RayWalk, rayquery_walks};

use attrs::*;
use callback::*;
use detect::*;
use ssa::*;
pub(crate) use ssa::Reg;

pub(crate) mod ray_flag {
    pub const NONE: u32 = 0x00;
    pub const FORCE_OPAQUE: u32 = 0x01;
    pub const FORCE_NON_OPAQUE: u32 = 0x02;
    pub const ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x04;
    pub const CULL_BACK_FACING_TRIANGLES: u32 = 0x10;
    pub const CULL_FRONT_FACING_TRIANGLES: u32 = 0x20;
    pub const CULL_OPAQUE: u32 = 0x40;
    pub const CULL_NON_OPAQUE: u32 = 0x80;
    pub const SKIP_AABBS: u32 = 0x200;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputSrc {
    Reg(Reg),
    Const(u32),
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum TMin {
    Zero,
    Reg(Reg),
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum InstanceMask {
    Const(u8),
    Reg(Reg),
    RegShr24(Reg),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct TlasVaSrc {
    pub(crate) base_lo: InputSrc,
    pub(crate) base_hi: InputSrc,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum PreboundLane {
    Const(bool),
    CandFrontFace,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LiveOutKind {
    CommittedRayT,
    CommittedHitSentinel,
    CommittedBaryU,
    CommittedBaryV,
    CommittedFrontFace,
    IterOverflowZero,
    Accumulator(usize),
}

#[derive(Debug, Clone)]
pub(crate) struct Accumulator {
    pub(crate) header_reg: Reg,
    pub(crate) next_reg: Reg,
    pub(crate) in_loop_regs: Vec<Reg>,
    pub(crate) out_regs: Vec<Reg>,
}

#[derive(Debug, Clone)]
pub(crate) struct CallbackSubCfg {
    pub(crate) cfg: Cfg,
    pub(crate) orig_block_ids: Vec<usize>,
    /// The blocks of `cfg` whose branch each lane decides by its own candidate.
    pub(crate) lane_branches: HashSet<usize>,
}

#[derive(Debug, Clone)]
pub(crate) enum CallbackBody {
    Inline {
        orig_block: usize,
        insts: Vec<Instruction>,
    },
    Blocks { sub_cfg: Box<CallbackSubCfg> },
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum CommitDecision {
    Always,
    Never,
    Mask {
        mask_reg: u8,
        at_offset: usize,
        invert: bool,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct Callback {
    pub(crate) body: CallbackBody,
    pub(crate) cand_t_reg: Reg,
    pub(crate) cand_inv_d_reg: Reg,
    pub(crate) cand_u_reg: Option<Reg>,
    pub(crate) cand_v_reg: Option<Reg>,
    pub(crate) cand_ff_reg: Option<Reg>,
    pub(crate) cand_tri_regs: Vec<Reg>,
    pub(crate) cand_inst_regs: Vec<Reg>,
    pub(crate) cand_flag_regs: Vec<Reg>,
    pub(crate) cand_flag_init: u32,
    pub(crate) committed_t_old_reg: Reg,
    pub(crate) committed_old_regs: [Option<Reg>; 5],
    pub(crate) commit_decision: CommitDecision,
    pub(crate) abort_on_commit: bool,
    pub(crate) prebound_sgpr_masks: Vec<(u8, PreboundLane)>,
    pub(crate) saved_invariants: Vec<Reg>,
    pub(crate) forwarded_regs: Vec<(Reg, Reg)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AttrSource {
    Single(usize),
    Merged(usize),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct AttrLoad {
    pub(crate) source: AttrSource,
    pub(crate) candidate: bool,
    pub(crate) kind: AttrKind,
}

#[derive(Debug, Clone)]
pub(crate) struct MergedQuery {
    pub(crate) inst_reg: u8,
    pub(crate) queries: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum AttrKind {
    InstanceId,
    InstanceContribution,
    InstanceIndex,
    GeometryIndexShl8,
    PrimitiveIndex,
    ObjToWorldRow(u8),
    ConstU32(u32),
    TriVertex(u8),
}

#[derive(Debug, Clone)]
pub(crate) struct Query {
    pub(crate) stack: usize,
    pub(crate) header: usize,
    pub(crate) exit: usize,
    pub(crate) loop_blocks: HashSet<usize>,
    pub(crate) tlas: TlasVaSrc,
    pub(crate) origin_srcs: [InputSrc; 3],
    pub(crate) dir_srcs: [InputSrc; 3],
    pub(crate) tmax_src: InputSrc,
    pub(crate) active_mask_sgpr: Option<u8>,
    pub(crate) tmin: TMin,
    pub(crate) instance_mask: InstanceMask,
    pub(crate) const_ray_flags: u32,
    pub(crate) dyn_ray_flags: Option<Reg>,
    pub(crate) callback: Option<Callback>,
    pub(crate) accumulators: Vec<Accumulator>,
    pub(crate) live_outs: Vec<(Reg, LiveOutKind)>,
}

#[derive(Default, Clone)]
pub(crate) struct Plan {
    pub(crate) query_list: Vec<Query>,
    pub(crate) by_header: HashMap<usize, usize>,
    pub(crate) dead_sites: HashMap<(usize, usize), u32>,
    pub(crate) attr_loads: HashMap<(usize, usize), AttrLoad>,
    pub(crate) merged_queries: Vec<MergedQuery>,
    pub(crate) merged_by_block: HashMap<usize, Vec<usize>>,
    pub(crate) unrewritten_hit_loads: Vec<(usize, usize, String)>,
    /// The RayQuery variable each walk uses, from `apply_to_cfg`.
    pub(crate) query_slot: Vec<usize>,
    /// The image descriptors of the whole program, callbacks with it, from `follow_tsharps`.
    pub(crate) tsharps: Option<Tsharps>,
}

fn vector_regs(op: &Operand) -> Vec<u8> {
    match *op {
        Operand::Vector { reg, dwords } => (0..dwords).map(|k| reg.saturating_add(k)).collect(),
        _ => Vec::new(),
    }
}

fn is_bvh(name: Option<&str>) -> bool {
    matches!(
        name,
        Some("image_bvh64_intersect_ray" | "image_bvh_intersect_ray")
    )
}

pub(crate) fn query_sentinel(qidx: usize) -> u32 {
    ((qidx as u32) + 1) << 3
}

impl Query {
    /// Nothing one lane's candidates leave behind is read by another, so the lanes at a candidate are a wave of their own.
    fn lanes_stand_alone(&self) -> bool {
        let accumulated = self.accumulators.iter().flat_map(|acc| {
            [acc.header_reg, acc.next_reg].into_iter().chain(acc.in_loop_regs.iter().chain(&acc.out_regs).copied())
        });
        accumulated.chain(self.live_outs.iter().map(|&(r, _)| r)).all(|r| matches!(r, Reg::V(_)))
    }
}

impl CallbackBody {
    fn sites(&self) -> impl Iterator<Item = (usize, &Instruction)> {
        let (inline, sub) = match self {
            Self::Inline { orig_block, insts } => (Some((*orig_block, insts)), None),
            Self::Blocks { sub_cfg } => (None, Some(&**sub_cfg)),
        };
        let inline = inline
            .into_iter()
            .flat_map(|(b, insts)| insts.iter().map(move |inst| (b, inst)));
        let blocks = sub.into_iter().flat_map(|sub| {
            sub.cfg
                .blocks
                .iter()
                .zip(&sub.orig_block_ids)
                .flat_map(|(blk, &b)| blk.insts.iter().map(move |inst| (b, inst)))
        });
        inline.chain(blocks)
    }

    fn sites_mut(&mut self) -> impl Iterator<Item = (usize, &mut Instruction)> {
        let (inline, sub) = match self {
            Self::Inline { orig_block, insts } => (Some((*orig_block, insts)), None),
            Self::Blocks { sub_cfg } => (None, Some(&mut **sub_cfg)),
        };
        let inline = inline
            .into_iter()
            .flat_map(|(b, insts)| insts.iter_mut().map(move |inst| (b, inst)));
        let blocks = sub.into_iter().flat_map(|sub| {
            sub.cfg
                .blocks
                .iter_mut()
                .zip(&sub.orig_block_ids)
                .flat_map(|(blk, &b)| blk.insts.iter_mut().map(move |inst| (b, inst)))
        });
        inline.chain(blocks)
    }

    pub(crate) fn instructions(&self) -> impl Iterator<Item = &Instruction> {
        self.sites().map(|(_, inst)| inst)
    }
}

impl Callback {
    pub(crate) fn bound_regs(&self, wave64: bool) -> impl Iterator<Item = Reg> {
        let prebound = self.prebound_sgpr_masks.iter().flat_map(move |&(c, _)| {
            [Reg::S(c), Reg::S(c.saturating_add(1))]
                .into_iter()
                .take(1 + usize::from(wave64))
        });
        [
            self.cand_t_reg,
            self.committed_t_old_reg,
            self.cand_inv_d_reg,
        ]
        .into_iter()
        .chain(
            [self.cand_u_reg, self.cand_v_reg, self.cand_ff_reg]
                .into_iter()
                .flatten(),
        )
        .chain(self.committed_old_regs.into_iter().flatten())
        .chain(self.cand_tri_regs.iter().copied())
        .chain(self.cand_inst_regs.iter().copied())
        .chain(self.cand_flag_regs.iter().copied())
        .chain(prebound)
        .chain(self.forwarded_regs.iter().map(|&(dst, _)| dst))
    }
}

impl Plan {
    pub(crate) fn is_active(&self) -> bool {
        !self.query_list.is_empty()
    }

    pub(crate) fn is_query_header(&self, block_id: usize) -> bool {
        self.by_header.contains_key(&block_id)
    }

    pub(crate) fn lifted_bvh_offsets(&self, cfg: &Cfg) -> HashSet<usize> {
        let mut out = HashSet::new();
        for q in &self.query_list {
            for &b in &q.loop_blocks {
                for inst in &cfg.blocks[b].insts {
                    if is_bvh(inst.name()) {
                        out.insert(inst.offset);
                    }
                }
            }
        }
        out
    }

    pub(crate) fn any_hit_answers(&self, qidx: usize) -> bool {
        self.query_list[qidx].callback.is_none() && self.only_visibility(qidx, false)
    }

    pub(crate) fn stops_at_hit(&self, qidx: usize, wave64: bool) -> bool {
        let q = &self.query_list[qidx];
        self.only_visibility(qidx, true)
            && q.callback.as_ref().is_none_or(|callback| {
                if !emit::cb_exec_within_entry(callback, wave64) {
                    return false;
                }
                callback.body.instructions().all(|inst| {
                    let Some(name) = inst.name() else { return false };
                    let fields = inst.fields(wave64);
                    let effects = effects::Effects::of(inst, &fields, wave64);
                    !effects.memory.write.any()
                        && !effects.fence.barrier
                        && !effects.fence.message
                        && !effects.fence.mode
                        && !effects.fence.cache
                        && !effects.lanes.cross
                        && !effects.lanes.quad
                        && !name.starts_with("v_mbcnt")
                        && !matches!(fields, Fields::Image { op, .. } if op.implicit_lod())
                })
            })
    }

    fn only_visibility(&self, qidx: usize, allow_candidates: bool) -> bool {
        let q = &self.query_list[qidx];
        let hit_only = |&(_, kind): &(Reg, LiveOutKind)| {
            matches!(kind, LiveOutKind::CommittedHitSentinel | LiveOutKind::IterOverflowZero)
        };
        let reads = |load: &AttrLoad| match (load.kind, load.source) {
            (AttrKind::ConstU32(_), _) => false,
            (_, AttrSource::Single(read)) => read == qidx && !(allow_candidates && load.candidate),
            (_, AttrSource::Merged(m)) => self.merged_queries[m].queries.contains(&qidx),
        };
        q.accumulators.is_empty()
            && q.live_outs.iter().all(hit_only)
            && !self.attr_loads.values().any(reads)
            && self.unrewritten_hit_loads.is_empty()
    }

    /// Which walk of a sun trace `qidx` is, where they come in near / continuation / far triples and only the far ones
    /// have no code for a triangle.
    pub(crate) fn sun_walk(&self, qidx: usize) -> Option<super::sun_alpha::SunWalk> {
        let chooses = |q: &Query| q.callback.as_ref().is_some_and(|cb| matches!(cb.commit_decision, CommitDecision::Mask { .. }));
        let (triples, rest) = self.query_list.as_chunks::<3>();
        if !rest.is_empty() || !triples.iter().all(|[near, on, far]| chooses(near) && chooses(on) && far.callback.is_none()) {
            return None;
        }
        [Some(super::sun_alpha::SunWalk::Near), Some(super::sun_alpha::SunWalk::Continuation), None][qidx % 3]
    }

    pub(crate) fn has_any_callback(&self) -> bool {
        self.query_list.iter().any(|q| q.callback.is_some())
    }

    pub(crate) fn callback_insts(&self) -> impl Iterator<Item = &Instruction> {
        self.query_list.iter().filter_map(|q| q.callback.as_ref()).flat_map(|cb| cb.body.instructions())
    }

    pub(crate) fn written_vgprs(&self, wave64: bool) -> Vec<u8> {
        let mut regs = BTreeSet::new();
        for q in &self.query_list {
            let acc_regs = q.accumulators.iter().flat_map(|acc| {
                [acc.header_reg, acc.next_reg]
                    .into_iter()
                    .chain(acc.in_loop_regs.iter().copied())
                    .chain(acc.out_regs.iter().copied())
            });
            for r in q.live_outs.iter().map(|&(r, _)| r).chain(acc_regs) {
                if let Reg::V(v) = r {
                    regs.insert(v);
                }
            }
        }
        for inst in self.callback_insts() {
            let written = match inst.fields(wave64) {
                Fields::Valu(v) => v.dst,
                Fields::Flat { dst, .. }
                | Fields::Ds { dst, .. }
                | Fields::Buffer { data: dst, .. } => dst,
                Fields::Image { data, .. } => Some(data),
                _ => None,
            };
            if let Some(op) = written {
                regs.extend(vector_regs(&op));
            }
        }
        regs.into_iter().collect()
    }

    pub(crate) fn vector_inputs(&self, block: usize, wave64: bool) -> Vgprs {
        let mut reads = Vgprs::NONE;
        if let Some(queries) = self.merged_by_block.get(&block) {
            for &i in queries {
                reads.insert(self.merged_queries[i].inst_reg);
            }
        }
        let Some(&idx) = self.by_header.get(&block) else { return reads };
        let q = &self.query_list[idx];
        let mut mark = |r| {
            if let Reg::V(v) = r {
                reads.insert(v);
            }
        };
        for src in [q.tlas.base_lo, q.tlas.base_hi, q.tmax_src].into_iter().chain(q.origin_srcs).chain(q.dir_srcs) {
            if let InputSrc::Reg(r) = src {
                mark(r);
            }
        }
        if let TMin::Reg(r) = q.tmin {
            mark(r);
        }
        if let InstanceMask::Reg(r) | InstanceMask::RegShr24(r) = q.instance_mask {
            mark(r);
        }
        if let Some(r) = q.dyn_ray_flags {
            mark(r);
        }
        for acc in &q.accumulators {
            mark(acc.header_reg);
            mark(acc.next_reg);
        }
        if let Some(cb) = &q.callback {
            for &r in &cb.saved_invariants {
                mark(r);
            }
            for &(_, src) in &cb.forwarded_regs {
                mark(src);
            }
            for inst in cb.body.instructions() {
                let (input, _) = effects::vgprs(&inst.fields(wave64), inst.name().unwrap_or("")).live(false);
                reads = reads.or(input);
            }
        }
        reads
    }

    pub(super) fn scalar_inputs(&self, block: usize, wave64: bool) -> LiveScalars {
        let mut reads = LiveScalars::default();
        let Some(&idx) = self.by_header.get(&block) else { return reads };
        let q = &self.query_list[idx];
        let mut mark = |r| match r {
            Reg::S(c) => reads.regs = reads.regs.or(Sgprs::pair(c, false)),
            Reg::Scc => reads.scc = true,
            Reg::V(_) => {}
        };
        for src in [q.tlas.base_lo, q.tlas.base_hi, q.tmax_src].into_iter().chain(q.origin_srcs).chain(q.dir_srcs) {
            if let InputSrc::Reg(r) = src {
                mark(r);
            }
        }
        if let TMin::Reg(r) = q.tmin {
            mark(r);
        }
        if let InstanceMask::Reg(r) | InstanceMask::RegShr24(r) = q.instance_mask {
            mark(r);
        }
        if let Some(r) = q.dyn_ray_flags {
            mark(r);
        }
        for acc in &q.accumulators {
            mark(acc.header_reg);
            mark(acc.next_reg);
        }
        if let Some(cb) = &q.callback {
            for &r in cb.saved_invariants.iter().chain(cb.forwarded_regs.iter().map(|(_, src)| src)) {
                mark(r);
            }
            for inst in cb.body.instructions() {
                let e = effects::Effects::of(inst, &inst.fields(wave64), wave64);
                reads = reads.or(LiveScalars { regs: e.live_sgprs(), scc: e.scc.read });
            }
            if let CallbackBody::Blocks { sub_cfg } = &cb.body {
                for block in &sub_cfg.cfg.blocks {
                    reads = reads.or(block.term.scalars(wave64).0);
                }
            }
        }
        if let Some(c) = q.active_mask_sgpr {
            reads.regs = reads.regs.or(Sgprs::pair(c, wave64));
        }
        reads.regs = reads.regs.or(Sgprs::pair(126, wave64));
        reads
    }

    pub(crate) fn scalar_writes(&self, block: usize, wave64: bool) -> u128 {
        let Some(&idx) = self.by_header.get(&block) else { return 0 };
        let q = &self.query_list[idx];
        let mut written = Sgprs::NONE;
        let mark_reg = |r: Reg, written: &mut Sgprs| {
            if let Reg::S(c) = r {
                *written = written.or(Sgprs::pair(c, false));
            }
        };
        for &(r, _) in &q.live_outs {
            mark_reg(r, &mut written);
        }
        for acc in &q.accumulators {
            mark_reg(acc.header_reg, &mut written);
            for &r in acc.in_loop_regs.iter().chain(acc.out_regs.iter()) {
                mark_reg(r, &mut written);
            }
        }
        if let Some(cb) = &q.callback {
            for r in cb.bound_regs(wave64) {
                mark_reg(r, &mut written);
            }
            for inst in cb.body.instructions() {
                written = written.or(effects::operands(&inst.fields(wave64), inst.name().unwrap_or("")).write);
            }
        }
        written.0 & Sgprs::ALLOCATABLE.0
    }

    /// Follows the image descriptors while `cfg` still holds the walks: `apply_to_cfg` takes the callbacks out of it,
    /// and a T# may be loaded before a walk and sampled in its callback.
    pub(crate) fn follow_tsharps(&mut self, cfg: &Cfg, wave64: bool) {
        let mut found = tsharp::find(cfg, wave64);
        // A register a callback is handed back has the console's word again, but not the card's beside it.
        let restored: HashSet<u8> = self
            .query_list
            .iter()
            .filter_map(|q| q.callback.as_ref())
            .flat_map(|cb| cb.saved_invariants.iter().copied().chain(cb.forwarded_regs.iter().map(|&(dst, _)| dst)))
            .filter_map(|r| if let Reg::S(c) = r { Some(c) } else { None })
            .collect();
        found.written_without_kept(cfg, wave64, &restored);
        self.tsharps = Some(found);
    }

    pub(crate) fn apply_to_cfg(&mut self, cfg: &mut Cfg, wave64: bool) {
        if !self.is_active() {
            return;
        }

        for q in &self.query_list {
            cfg.blocks[q.header].insts.clear();
            cfg.blocks[q.header].term = Terminator::Jump(q.exit);
            for &b in &q.loop_blocks {
                if b != q.header {
                    cfg.blocks[b].insts.clear();
                    cfg.blocks[b].term = Terminator::End;
                }
            }
        }

        for (b, blk) in cfg.blocks.iter_mut().enumerate() {
            for inst in &mut blk.insts {
                if let Some(&stub_val) = self.dead_sites.get(&(b, inst.offset)) {
                    *inst = make_stub_inst(inst, stub_val, wave64);
                }
            }
        }

        let n = cfg.blocks.len();
        let reachable = flood(n, vec![0], |b| cfg.successors(b));
        for b in 0..n {
            if !reachable[b] {
                cfg.blocks[b].insts.clear();
                cfg.blocks[b].term = Terminator::End;
            }
        }

        let mut uses_lds = false;
        let mut uses_scratch = false;
        let mut uses_dynamic_vgprs = false;
        let mut modifies_exec = self.has_any_callback();

        let mut scan_inst = |inst: &Instruction| {
            let name = inst.name().unwrap_or("");
            let fields = inst.fields(wave64);
            match inst.encoding {
                Encoding::Ds => {
                    if !matches!(
                        name,
                        "ds_bpermute_b32"
                            | "ds_permute_b32"
                            | "ds_swizzle_b32"
                            | "ds_append"
                            | "ds_consume"
                            | "ds_nop"
                    ) {
                        uses_lds = true;
                    }
                }
                Encoding::Scratch => {
                    uses_scratch = true;
                }
                Encoding::Mubuf | Encoding::Mtbuf | Encoding::Flat | Encoding::Global => {
                    if matches!(
                        fields,
                        Fields::Buffer { lds: true, .. } | Fields::Flat { lds: true, .. }
                    ) {
                        uses_lds = true;
                    }
                }
                _ => {}
            }
            if name.starts_with("v_movrel") || name.starts_with("v_swaprel") {
                uses_dynamic_vgprs = true;
            }
            if name.starts_with("v_cmpx_")
                || name.contains("saveexec")
                || name.contains("wrexec")
            {
                modifies_exec = true;
            }
            if let Fields::Sop {
                dst: Some(Operand::Scalar { code, .. }),
                ..
            } = fields
                && (code == EXEC || (wave64 && code == EXEC + 1))
            {
                modifies_exec = true;
            }
        };

        for (b, blk) in cfg.blocks.iter().enumerate() {
            if !reachable[b] {
                continue;
            }
            for inst in &blk.insts {
                scan_inst(inst);
            }
        }
        for inst in self.callback_insts() {
            scan_inst(inst);
        }

        cfg.uses_lds = uses_lds;
        cfg.uses_scratch = uses_scratch;
        cfg.uses_dynamic_vgprs = uses_dynamic_vgprs;
        cfg.modifies_exec = modifies_exec;
        self.query_slot = if self.query_list.iter().enumerate().any(|(i, q)| q.stack != i) {
            self.query_list.iter().map(|q| q.stack).collect()
        } else {
            self.query_slots(cfg)
        };
    }

    pub(super) fn query_slot(&self, qidx: usize) -> usize {
        self.query_slot.get(qidx).copied().unwrap_or(qidx)
    }

    /// Gives walks one RayQuery variable unless one walk runs while the other's query
    /// still has loads to come. Each RayQuery variable holds a whole traversal state, so
    /// fewer of them live at once means fewer VGPRs. `cfg` is the one `apply_to_cfg` left,
    /// where each walk is its header block jumping to its exit.
    fn query_slots(&self, cfg: &Cfg) -> Vec<usize> {
        let n = cfg.blocks.len();
        let mut preds = vec![Vec::new(); n];
        for u in 0..n {
            for v in cfg.successors(u) {
                if v < n {
                    preds[v].push(u);
                }
            }
        }
        let mut owner: HashMap<usize, usize> = HashMap::new();
        for q in &self.query_list {
            for &b in &q.loop_blocks {
                owner.insert(b, q.header);
            }
        }
        let mut uses: Vec<Vec<usize>> = vec![Vec::new(); self.query_list.len()];
        for (&(b, _), al) in &self.attr_loads {
            let at = owner.get(&b).copied().unwrap_or(b);
            // A merged load reads copies each walk made as it ended, and a candidate load
            // inside the walk's own callback is done when the walk ends.
            if let AttrSource::Single(q) = al.source
                && at != self.query_list[q].header
            {
                uses[q].push(at);
            }
        }
        // A query is live from its walk to its loads. Paths that pass through the walk
        // again still count: a lane outside exec there keeps the state of an earlier pass.
        let live: Vec<Vec<bool>> = self
            .query_list
            .iter()
            .zip(uses)
            .map(|(q, u)| {
                let from = flood(n, vec![q.header], |b| cfg.successors(b));
                let to = flood(n, u, |b| preds[b].clone());
                from.iter().zip(&to).map(|(&f, &t)| f && t).collect()
            })
            .collect();
        let header = |q: usize| self.query_list[q].header;
        let mut slot: Vec<usize> = Vec::with_capacity(live.len());
        for i in 0..live.len() {
            let clash = |j: usize| live[i][header(j)] || live[j][header(i)];
            let s = (0..)
                .find(|&s| (0..i).all(|j| slot[j] != s || !clash(j)))
                .unwrap_or(i);
            slot.push(s);
        }
        slot
    }
}

fn flood(n: usize, mut starts: Vec<usize>, next: impl Fn(usize) -> Vec<usize>) -> Vec<bool> {
    let mut seen = vec![false; n];
    while let Some(b) = starts.pop() {
        if b < n && !seen[b] {
            seen[b] = true;
            starts.extend(next(b));
        }
    }
    seen
}

pub(crate) fn make_stub_inst(orig: &Instruction, val: u32, wave64: bool) -> Instruction {
    let name = orig.name().unwrap_or("");
    let (encoding, opcode, mov) = match orig.fields(wave64) {
        Fields::Smem {
            data: Some(Operand::Scalar { code, dwords }),
            ..
        } if !name.contains("store") && code != NULL && code < 106 && dwords == 1 => (
            Encoding::Sop1,
            0x03,
            0xBE80_0000 | (u32::from(code) << 16) | (0x03 << 8),
        ),
        Fields::Flat {
            dst: Some(Operand::Vector { reg, dwords: 1 }),
            ..
        } => (
            Encoding::Vop1,
            0x01,
            0x7E00_0000 | (u32::from(reg) << 17) | (0x01 << 9),
        ),
        _ => return Instruction::new(orig.offset, Encoding::Sopp, 0x00, vec![0xBF80_0000]),
    };
    let words = if val <= 64 {
        vec![mov | (128 + val)]
    } else {
        vec![mov | 0xFF, val]
    };
    Instruction::new(orig.offset, encoding, opcode, words)
}

pub(crate) fn analyze(cfg: &Cfg, wave64: bool) -> Plan {
    let mut plan = Plan::default();

    let has_bvh = cfg
        .blocks
        .iter()
        .any(|b| b.insts.iter().any(|i| is_bvh(i.name())));
    if !has_bvh {
        return plan;
    }

    let ir = SsaProg::build(cfg, wave64);
    let ex = ExecInfo::analyze(&ir);
    let mut meets = Meets::default();

    let mut bvh64_sites: Vec<Site> = Vec::new();
    let mut bvh32_sites: Vec<Site> = Vec::new();
    for &b in &ir.rpo_order {
        for (i, inst) in ir.blocks[b].insts.iter().enumerate() {
            match inst.name() {
                "image_bvh64_intersect_ray" => bvh64_sites.push((b, i)),
                "image_bvh_intersect_ray" => bvh32_sites.push((b, i)),
                _ => {}
            }
        }
    }

    let mut candidates: Vec<LoopCandidate> = Vec::new();
    let mut claimed_blocks: HashSet<usize> = HashSet::new();

    for bvh_site in bvh64_sites {
        if let Ok(cand) = analyze_bvh64_structure(&ir, &ex, bvh_site, &claimed_blocks) {
            claimed_blocks.extend(cand.loop_blocks.iter().copied());
            candidates.push(cand);
        }
    }

    let mut bvh32_outer_candidates: Vec<(Site, usize, HashSet<usize>)> = Vec::new();
    for bvh_site in bvh32_sites {
        if let Some((h, body)) = ir.innermost_loop_containing(bvh_site.0)
            && bvh_count(&ir, &body) == 2
        {
            bvh32_outer_candidates.push((bvh_site, h, body));
        }
    }
    for (outer_bvh, outer_header, outer_blocks) in bvh32_outer_candidates {
        if let Ok(cand) = analyze_bvh32_structure(
            &ir,
            &ex,
            outer_bvh,
            outer_header,
            outer_blocks,
            &claimed_blocks,
        ) {
            claimed_blocks.extend(cand.loop_blocks.iter().copied());
            candidates.push(cand);
        }
    }

    let mut active: Vec<bool> = vec![true; candidates.len()];
    let mut final_results: Vec<Option<FinalizedCandidate>> =
        (0..candidates.len()).map(|_| None).collect();

    let cand_meta: Vec<(Vec<usize>, Vec<(Value, usize)>)> = candidates
        .iter()
        .map(|other| {
            let cb_blocks = other
                .tri_info
                .callback
                .as_ref()
                .map(|cb| cb.kind.blocks())
                .unwrap_or_default();
            let non_cb_blocks: Vec<usize> = other
                .loop_blocks
                .iter()
                .copied()
                .filter(|b| !cb_blocks.contains(b))
                .collect();
            let mut seeds: Vec<(Value, usize)> = Vec::new();
            let seed_input = |out: &mut Vec<(Value, usize)>, v: Value| {
                if ir.def_phi.get(&v).is_some_and(|&(b, _)| b == other.header) {
                    if let Some(ev) = ir.header_phi_entry_val(v, &other.loop_blocks) {
                        out.push((ev, other.header));
                    } else {
                        for &ep in &other.entry_preds {
                            if let Some(pos) = ir.blocks[other.header]
                                .preds
                                .iter()
                                .position(|&x| x == ep)
                                && let Some(&(_, pi)) = ir.def_phi.get(&v)
                            {
                                out.push((ir.blocks[other.header].phis[pi].args[pos], ep));
                            }
                        }
                    }
                } else {
                    out.push((v, other.header));
                }
            };
            for c in 0..3 {
                seed_input(&mut seeds, other.ray.origin_vals[c]);
                seed_input(&mut seeds, other.ray.dir_vals[c]);
            }
            seed_input(&mut seeds, other.ray.tmax_val);
            if let Some(v) = other.tlas_info.base_lo_val {
                seed_input(&mut seeds, v);
            }
            if let Some(v) = other.tlas_info.base_hi_val {
                seed_input(&mut seeds, v);
            }
            if let RawTMin::Value(v) = other.tri_info.tmin {
                seeds.push((v, other.header));
            }
            match other.inst_block_info.mask {
                RawInstanceMask::Const(_) => {}
                RawInstanceMask::Value(v) | RawInstanceMask::ValueShr24(v) => {
                    seeds.push((v, other.header));
                }
            }
            if let Some(df) = other.inst_block_info.dyn_ray_flags {
                seeds.push((df, other.header));
            }
            if let Some(cb) = &other.tri_info.callback {
                let cb_sites_set: HashSet<Site> = cb.sites.iter().copied().collect();
                for phi in &ir.blocks[other.header].phis {
                    if matches!(phi.reg, Reg::V(_))
                        && other.tri_info.flags_phi != Some(phi.value)
                    {
                        let expanded =
                            expand_forward_in_loop(&ir, phi.value, other.header, &other.loop_blocks);
                        let explicitly_read_in_cb = expanded.iter().any(|&v| {
                            ir.inst_uses
                                .get(&v)
                                .is_some_and(|us| us.iter().any(|u| cb_sites_set.contains(u)))
                        });
                        if explicitly_read_in_cb {
                            seed_input(&mut seeds, phi.value);
                        }
                    }
                }
                for &(_, src_v) in &cb.forwarded_in_loop_vals {
                    seed_input(&mut seeds, src_v);
                }
            }
            if other
                .bvh32
                .as_ref()
                .is_some_and(|w| w.active_mask.is_some())
            {
                for hp in other.tri_info.hit_phis.into_iter().flatten() {
                    seed_input(&mut seeds, hp);
                }
            }
            (non_cb_blocks, seeds)
        })
        .collect();

    loop {
        let mut dropped_any = false;
        for idx in 0..candidates.len() {
            if !active[idx] {
                continue;
            }
            let mut other_skipped: HashSet<usize> = HashSet::new();
            let mut other_dead_sites: HashSet<Site> = HashSet::new();
            let mut other_seeds: Vec<(Value, usize)> = Vec::new();
            for (j, other) in candidates.iter().enumerate() {
                if j == idx || !active[j] {
                    continue;
                }
                let (ref non_cb_blocks, ref seeds) = cand_meta[j];
                other_skipped.extend(non_cb_blocks.iter().copied());
                if let Some(walk) = &other.bvh32 {
                    other_dead_sites.extend(walk.preloop_dead.iter().copied());
                }
                other_seeds.extend_from_slice(seeds);
            }

            match finalize_candidate(
                &ir,
                &ex,
                &candidates[idx],
                &other_skipped,
                &other_dead_sites,
                &other_seeds,
                &mut meets,
            ) {
                Ok(fin) => {
                    final_results[idx] = Some(fin);
                }
                Err(_) => {
                    active[idx] = false;
                    final_results[idx] = None;
                    dropped_any = true;
                }
            }
        }
        if !dropped_any {
            break;
        }
    }

    let mut all_lifted_blocks: HashSet<usize> = HashSet::new();
    let mut surviving_bvh32: Vec<(Option<Site>, Vec<Value>)> = Vec::new();
    let mut surviving_meta: Vec<SurvivingMeta> = Vec::new();
    let mut raw_dead_sites: HashMap<Site, u32> = HashMap::new();
    let mut raw_attr_loads: HashMap<Site, AttrLoad> = HashMap::new();

    for (idx, cand) in candidates.into_iter().enumerate() {
        let Some(fin) = final_results[idx].take() else {
            continue;
        };

        let qidx = plan.query_list.len();
        all_lifted_blocks.extend(cand.loop_blocks.iter().copied());
        let active_mask = cand.bvh32.as_ref().and_then(|walk| walk.active_mask);
        if let Some(walk) = cand.bvh32 {
            surviving_bvh32.push((walk.root_load, walk.preloop_regs));
        }

        let input_src = |v: Value| -> InputSrc {
            if let Some(k) = ir.const_val(v)
                && !ir.def_phi.contains_key(&v)
            {
                InputSrc::Const(k)
            } else {
                InputSrc::Reg(ir.val_reg(v))
            }
        };

        let origin_srcs = cand.ray.origin_vals.map(input_src);
        let dir_srcs = cand.ray.dir_vals.map(input_src);
        let tmax_src = input_src(cand.ray.tmax_val);

        let tlas = TlasVaSrc {
            base_lo: cand
                .tlas_info
                .base_lo_val
                .map_or(InputSrc::Const(0), input_src),
            base_hi: cand
                .tlas_info
                .base_hi_val
                .map_or(InputSrc::Const(0), input_src),
        };

        let active_mask_sgpr = active_mask.and_then(|v| match ir.val_reg(v) {
            Reg::S(c) => Some(c),
            _ => None,
        });

        let tmin = match cand.tri_info.tmin {
            RawTMin::Zero => TMin::Zero,
            RawTMin::Value(v) => TMin::Reg(ir.val_reg(v)),
        };

        let instance_mask = match cand.inst_block_info.mask {
            RawInstanceMask::Const(m) => InstanceMask::Const(m),
            RawInstanceMask::Value(v) => InstanceMask::Reg(ir.val_reg(v)),
            RawInstanceMask::ValueShr24(v) => InstanceMask::RegShr24(ir.val_reg(v)),
        };

        let dyn_ray_flags = cand.inst_block_info.dyn_ray_flags.map(|v| ir.val_reg(v));

        let accumulators: Vec<Accumulator> = fin
            .accumulators
            .iter()
            .map(|a| {
                let header_reg = ir.val_reg(a.header_phi);
                let mut in_loop_regs = ir.sorted_regs(&a.in_loop_vals);
                in_loop_regs.retain(|&r| r != header_reg);
                Accumulator {
                    header_reg,
                    next_reg: ir.val_reg(a.next_val),
                    in_loop_regs,
                    out_regs: ir.sorted_regs(&a.out_vals),
                }
            })
            .collect();

        let callback = cand
            .tri_info
            .callback
            .map(|rcb| lower_raw_callback(cfg, &ir, &ex, &rcb, &cand.loop_blocks, &accumulators));

        let mut live_outs: Vec<(Reg, LiveOutKind)> = Vec::new();
        for &(val, kind) in &fin.live_outs {
            let reg = ir.val_reg(val);
            if !live_outs.contains(&(reg, kind)) {
                live_outs.push((reg, kind));
            }
        }

        let query = Query {
            stack: qidx,
            header: cand.header,
            exit: cand.exit,
            loop_blocks: cand.loop_blocks,
            tlas,
            origin_srcs,
            dir_srcs,
            tmax_src,
            active_mask_sgpr,
            tmin,
            instance_mask,
            const_ray_flags: cand.const_ray_flags,
            dyn_ray_flags,
            callback,
            accumulators,
            live_outs,
        };

        plan.by_header.insert(query.header, qidx);
        for (site, val) in fin.dead_sites {
            raw_dead_sites.insert(site, val);
        }
        for (site, mut al) in fin.attr_loads {
            al.source = AttrSource::Single(qidx);
            raw_attr_loads.insert(site, al);
        }
        surviving_meta.push(SurvivingMeta {
            tlas_shr8_lo_vals: cand.tlas_info.tlas_shr8_lo_vals,
            tlas_lo_vals: cand.tlas_info.tlas_lo_vals,
            committed_inst_vals: fin.committed_inst_vals,
            committed_tri_vals: fin.committed_tri_vals,
        });
        plan.query_list.push(query);
    }

    if !surviving_meta.is_empty() {
        plan.unrewritten_hit_loads = resolve_post_loop_attr_loads(
            &ir,
            &ex,
            &surviving_meta,
            &all_lifted_blocks,
            &mut plan,
            &mut raw_dead_sites,
            &mut raw_attr_loads,
            &mut meets,
        );
    }

    for (root_load, preloop_regs) in surviving_bvh32 {
        if let Some(rl) = root_load {
            raw_dead_sites.insert(rl, 1);
        }
        collect_dead_preloop_bvh32_sites(&ir, &preloop_regs, &all_lifted_blocks, &mut raw_dead_sites);
    }

    for (site, val) in raw_dead_sites {
        let off = ir.inst(site).offset;
        plan.dead_sites.insert((site.0, off), val);
    }
    for (site, al) in raw_attr_loads {
        let off = ir.inst(site).offset;
        plan.attr_loads.insert((site.0, off), al);
    }

    for q in &mut plan.query_list {
        let Some(cb) = &mut q.callback else {
            continue;
        };
        for (orig_block, inst) in cb.body.sites_mut() {
            let key = (orig_block, inst.offset);
            if !plan.attr_loads.contains_key(&key)
                && let Some(&stub_val) = plan.dead_sites.get(&key)
            {
                *inst = make_stub_inst(inst, stub_val, wave64);
            }
        }
    }

    plan
}

fn lower_raw_callback(
    cfg: &Cfg,
    ir: &SsaProg,
    ex: &ExecInfo,
    rcb: &RawCallback,
    loop_blocks: &HashSet<usize>,
    accumulators: &[Accumulator],
) -> Callback {
    let body = match &rcb.kind {
        RawCallbackKind::Inline { block, start, end } => CallbackBody::Inline {
            orig_block: *block,
            insts: cfg.blocks[*block].insts[*start..*end].to_vec(),
        },
        RawCallbackKind::Blocks {
            blocks,
            merge_block,
        } => {
            let mut sub_cfg = build_callback_sub_cfg(cfg, blocks, *merge_block);
            sub_cfg.lane_branches = (0..blocks.len()).filter(|&k| branches_on_shared_candidate(ir, ex, blocks[k])).collect();
            CallbackBody::Blocks {
                sub_cfg: Box::new(sub_cfg),
            }
        }
    };

    let prebound_sgpr_masks: Vec<(u8, PreboundLane)> = rcb
        .prebound_lanes
        .iter()
        .filter_map(|&(lv, kind)| match ir.val_reg(lv) {
            Reg::S(c) if c != EXEC && c != EXEC + 1 => Some((c, kind)),
            _ => None,
        })
        .collect();

    let forwarded_regs: Vec<(Reg, Reg)> = rcb
        .forwarded_in_loop_vals
        .iter()
        .map(|&(dst_v, src_v)| (ir.val_reg(dst_v), ir.val_reg(src_v)))
        .filter(|(d, s)| d != s)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    let commit_decision = match rcb.commit_decision {
        RawCommitDecision::Always => CommitDecision::Always,
        RawCommitDecision::Never => CommitDecision::Never,
        RawCommitDecision::Mask {
            mask_val,
            site,
            invert,
        } => match ir.val_reg(mask_val) {
            Reg::S(c) => CommitDecision::Mask {
                mask_reg: c,
                at_offset: ir.inst(site).offset,
                invert,
            },
            _ => CommitDecision::Never,
        },
    };

    let mut callback = Callback {
        body,
        cand_t_reg: ir.val_reg(rcb.cand_t),
        cand_inv_d_reg: ir.val_reg(rcb.cand_inv_d),
        cand_u_reg: rcb.cand_u.map(|v| ir.val_reg(v)),
        cand_v_reg: rcb.cand_v.map(|v| ir.val_reg(v)),
        cand_ff_reg: rcb.cand_ff.map(|v| ir.val_reg(v)),
        cand_tri_regs: ir.sorted_regs(&rcb.cand_tris),
        cand_inst_regs: ir.sorted_regs(&rcb.cand_insts),
        cand_flag_regs: ir.sorted_regs(&rcb.cand_flags),
        cand_flag_init: rcb.cand_flag_init,
        committed_t_old_reg: ir.val_reg(rcb.committed_t_old),
        committed_old_regs: rcb.committed_old.map(|old| old.map(|v| ir.val_reg(v))),
        commit_decision,
        abort_on_commit: rcb.abort_on_commit,
        prebound_sgpr_masks,
        saved_invariants: Vec::new(),
        forwarded_regs,
    };

    let mut written_in_cb: HashSet<Reg> = callback.bound_regs(ir.wave64).collect();
    for &site in &rcb.sites {
        for &(r, _) in &ir.inst(site).writes {
            if !r.is_exec() && r != Reg::Scc {
                written_in_cb.insert(r);
            }
        }
    }

    let acc_regs: HashSet<Reg> = accumulators
        .iter()
        .flat_map(|a| {
            std::iter::once(a.header_reg)
                .chain(a.in_loop_regs.iter().copied())
                .chain(std::iter::once(a.next_reg))
        })
        .collect();

    let mut saved_invariants: BTreeSet<Reg> = BTreeSet::new();
    for &site in &rcb.sites {
        for &(r, rv) in &ir.inst(site).reads {
            if r.is_exec() || r == Reg::Scc || acc_regs.contains(&r) {
                continue;
            }
            if !ir.defined_in(rv, loop_blocks) && written_in_cb.contains(&r) {
                saved_invariants.insert(r);
            }
        }
    }
    callback.saved_invariants = saved_invariants.into_iter().collect();
    callback
}

fn build_callback_sub_cfg(cfg: &Cfg, blocks: &[usize], merge_block: usize) -> CallbackSubCfg {
    let mut id_map: HashMap<usize, usize> = HashMap::with_capacity(blocks.len());
    for (new_id, &orig_id) in blocks.iter().enumerate() {
        id_map.insert(orig_id, new_id);
    }
    let map_target = |t: usize| -> Option<usize> {
        if t == merge_block {
            None
        } else {
            id_map.get(&t).copied()
        }
    };
    let mut sub_blocks = Vec::with_capacity(blocks.len());
    let mut offset_to_block = HashMap::with_capacity(blocks.len());
    for (new_id, &orig_id) in blocks.iter().enumerate() {
        let orig = &cfg.blocks[orig_id];
        offset_to_block.insert(orig.offset, new_id);
        let term = match orig.term {
            Terminator::Jump(t) => match map_target(t) {
                Some(nt) => Terminator::Jump(nt),
                None => Terminator::End,
            },
            Terminator::Branch {
                cond_op,
                taken,
                not_taken,
            } => {
                match (map_target(taken), map_target(not_taken)) {
                    (Some(t), Some(nt)) => Terminator::Branch {
                        cond_op,
                        taken: t,
                        not_taken: nt,
                    },
                    (None, None) => Terminator::End,
                    (Some(t), None) => Terminator::Branch {
                        cond_op,
                        taken: t,
                        not_taken: usize::MAX, // patched to exit block below
                    },
                    (None, Some(nt)) => Terminator::Branch {
                        cond_op,
                        taken: usize::MAX, // patched to exit block below
                        not_taken: nt,
                    },
                }
            }
            Terminator::End => Terminator::End,
            Terminator::Call { .. } | Terminator::IndirectJump { .. } => Terminator::End,
        };
        sub_blocks.push(BasicBlock {
            id: new_id,
            offset: orig.offset,
            insts: orig.insts.clone(),
            term,
        });
    }

    let needs_exit_blk = sub_blocks.iter().any(|b| {
        matches!(
            b.term,
            Terminator::Branch {
                taken: usize::MAX,
                ..
            } | Terminator::Branch {
                not_taken: usize::MAX,
                ..
            }
        )
    });
    let mut orig_block_ids = blocks.to_vec();
    if needs_exit_blk {
        let exit_id = sub_blocks.len();
        for blk in &mut sub_blocks {
            if let Terminator::Branch {
                taken, not_taken, ..
            } = &mut blk.term
            {
                if *taken == usize::MAX {
                    *taken = exit_id;
                }
                if *not_taken == usize::MAX {
                    *not_taken = exit_id;
                }
            }
        }
        sub_blocks.push(BasicBlock {
            id: exit_id,
            offset: cfg.blocks[merge_block].offset,
            insts: Vec::new(),
            term: Terminator::End,
        });
        orig_block_ids.push(merge_block);
    }

    let sub_cfg = Cfg {
        blocks: sub_blocks,
        offset_to_block,
        modifies_exec: true,
        uses_dynamic_vgprs: cfg.uses_dynamic_vgprs,
        uses_lds: cfg.uses_lds,
        uses_scratch: cfg.uses_scratch,
        max_vgpr: cfg.max_vgpr,
        max_sgpr: cfg.max_sgpr,
        read_sgprs: cfg.read_sgprs,
        read_vgprs: cfg.read_vgprs,
        live_in_sgprs: cfg.live_in_sgprs,
        lane_images: cfg.lane_images.clone(),
    };
    CallbackSubCfg {
        cfg: sub_cfg,
        orig_block_ids,
        lane_branches: HashSet::new(),
    }
}

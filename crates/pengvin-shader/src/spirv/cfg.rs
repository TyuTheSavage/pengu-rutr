
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

use crate::ShaderError;
use crate::gfx10::effects::{self, Effects, Sgprs, Vgprs};
use crate::gfx10::{self, Encoding, Fields, Instruction, Operand};
pub(crate) use crate::gfx10::blocks::{Cond, Terminator};

/// The SGPRs a program reads before it writes them: read in the entry block before a write there
/// that `always_runs`, or read anywhere else with no such write in the entry block.
fn live_in_sgprs(
    entry: &[Instruction],
    wave64: bool,
    read_sgprs: &[bool; 128],
    always_runs: impl Fn(&Instruction) -> bool,
) -> [bool; 106] {
    let mut live_in = [false; 106];
    let mut written = [false; 106];
    for inst in entry {
        let sgpr = effects::sgprs(&inst.fields(wave64), inst.name().unwrap_or(""), wave64);
        let always = always_runs(inst);
        for s in 0..106 {
            if sgpr.read.has(s) && !written[s] {
                live_in[s] = true;
            }
            if sgpr.def.has(s) && always {
                written[s] = true;
            }
        }
    }
    for s in 0..106 {
        if read_sgprs[s] && !written[s] {
            live_in[s] = true;
        }
    }
    live_in
}

impl Cond {
    fn guarded(self, mask: u32) -> Self {
        match self {
            Self::Op(op) => Self::Guarded(mask, op),
            Self::Variant(m) => Self::Variant(mask & m),
            Self::Guarded(m, op) => Self::Guarded(mask & m, op),
        }
    }

    pub(super) fn name(self) -> std::borrow::Cow<'static, str> {
        match self {
            Self::Op(op) => op.into(),
            Self::Variant(m) => format!("variant_{m:08x}").into(),
            Self::Guarded(m, op) => format!("variant_{m:08x}&{op}").into(),
        }
    }

    fn opcode(self) -> Option<&'static str> {
        match self {
            Self::Op(op) | Self::Guarded(_, op) => Some(op),
            Self::Variant(_) => None,
        }
    }

    pub(super) fn reads(self, wave64: bool) -> (Sgprs, bool) {
        self.opcode().map_or((Sgprs::NONE, false), |op| effects::condition(op, wave64))
    }
}

impl Terminator {
    pub(super) fn scalars(&self, wave64: bool) -> (LiveScalars, LiveScalars) {
        let mut read = LiveScalars::default();
        let mut write = LiveScalars::default();
        match *self {
            Self::Branch { cond_op, .. } => (read.regs, read.scc) = cond_op.reads(wave64),
            Self::IndirectJump { src_sgpr } => read.regs = Sgprs::pair(src_sgpr, true),
            Self::Call { dst_sgpr, .. } => write.regs = Sgprs::pair(dst_sgpr, true),
            Self::Jump(_) | Self::End => {}
        }
        (read, write)
    }

    pub(super) fn exec_edges(&self) -> Option<(usize, usize)> {
        let &Self::Branch { cond_op, taken, not_taken } = self else { return None };
        if taken == not_taken {
            return None;
        }
        match cond_op {
            Cond::Op("s_cbranch_execz") => Some((not_taken, taken)),
            Cond::Op("s_cbranch_execnz") => Some((taken, not_taken)),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct BasicBlock {
    pub id: usize,
    pub offset: usize,
    pub insts: Vec<Instruction>,
    pub term: Terminator,
}

#[derive(Debug, Clone)]
pub struct Cfg {
    pub blocks: Vec<BasicBlock>,
    pub offset_to_block: HashMap<usize, usize>,
    pub modifies_exec: bool,
    pub uses_dynamic_vgprs: bool,
    pub uses_lds: bool,
    pub uses_scratch: bool,
    pub max_vgpr: u16,
    pub max_sgpr: u8,
    pub read_sgprs: [bool; 128],
    pub read_vgprs: [bool; 256],
    pub live_in_sgprs: [bool; 106],
    pub(super) lane_images: HashMap<usize, super::mirror::LaneImage>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Region {
    Block(usize),
    Seq(Vec<Region>),
    If {
        header: usize,
        cond_op: Cond,
        then_body: Box<Region>,
        else_body: Option<Box<Region>>,
    },
    End(usize),
    Loop(Box<Region>),
    Break,
    Continue,
    Return,
    Exit(u32),
    Dispatch(Vec<Region>),
}

#[derive(Debug, Clone)]
pub struct SmRegion {
    pub blocks: Vec<usize>,
    pub tail: SmTail,
}

#[derive(Debug, Clone)]
pub enum SmTail {
    DispatchJump(u32),
    DispatchBranch {
        cond_op: Cond,
        taken: u32,
        not_taken: u32,
    },
    DispatchCall {
        dst_sgpr: u8,
        target: u32,
        ret_pc: u32,
    },
    DispatchIndirect {
        src_sgpr: u8,
    },
    MergeBreak,
    InlineIf {
        cond_op: Cond,
        invert_cond: bool,
        then_region: Box<SmRegion>,
        else_region: Option<Box<SmRegion>>,
        cont: Box<SmRegion>,
    },
}

const INLINE_DEPTH: usize = 24;
const INLINE_BLOCKS: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Visit {
    Unseen,
    Queued,
    Claimed,
}

struct Entry {
    preds: Vec<usize>,
    pinned: bool,
    visit: Visit,
}

impl Entry {
    fn available(&self) -> bool {
        !self.pinned && self.visit != Visit::Claimed
    }
}

struct Machine<'a> {
    cfg: &'a Cfg,
    entries: Vec<Entry>,
    queue: VecDeque<usize>,
}

#[derive(Clone, Copy)]
struct Arm {
    end: usize,
    exit: usize,
}

impl SmRegion {
    pub fn pc(&self) -> u32 {
        self.blocks[0] as u32
    }

    fn empty(tail: SmTail) -> Self {
        Self { blocks: Vec::new(), tail }
    }
}

impl Machine<'_> {
    fn dispatch(&mut self, pc: usize) -> u32 {
        if let Some(entry) = self.entries.get_mut(pc)
            && entry.visit == Visit::Unseen
        {
            entry.visit = Visit::Queued;
            self.queue.push_back(pc);
        }
        pc as u32
    }

    fn chain(&mut self, start: usize, depth: usize) -> SmRegion {
        let mut blocks = vec![start];
        self.entries[start].visit = Visit::Claimed;
        let mut at = start;
        while let Terminator::Jump(next) = self.cfg.blocks[at].term
            && next > at
            && let Some(entry) = self.entries.get_mut(next)
            && entry.available() && entry.preds == [at]
        {
            entry.visit = Visit::Claimed;
            blocks.push(next);
            at = next;
        }
        let tail = match self.cfg.blocks[at].term {
            Terminator::End => SmTail::DispatchJump(u32::MAX),
            Terminator::Jump(t) => SmTail::DispatchJump(self.dispatch(t)),
            Terminator::Call { dst_sgpr, target, ret_block } => SmTail::DispatchCall {
                dst_sgpr,
                target: self.dispatch(target),
                ret_pc: if ret_block < self.entries.len() { self.dispatch(ret_block) } else { u32::MAX },
            },
            Terminator::IndirectJump { src_sgpr } => SmTail::DispatchIndirect { src_sgpr },
            Terminator::Branch { taken, not_taken, .. } if taken == not_taken => SmTail::DispatchJump(self.dispatch(taken)),
            Terminator::Branch { cond_op, taken, not_taken } => {
                self.inline(at, None, depth).unwrap_or_else(|| SmTail::DispatchBranch {
                    cond_op,
                    taken: self.dispatch(taken),
                    not_taken: self.dispatch(not_taken),
                })
            }
        };
        SmRegion { blocks, tail }
    }

    fn arm(&mut self, header: usize, start: usize, arm: Arm, depth: usize) -> Option<SmRegion> {
        if depth > INLINE_DEPTH || start >= arm.end {
            return None;
        }
        if !(start..arm.end).all(|b| self.entries[b].preds.iter().all(|&p| p == header || (start..b).contains(&p))) {
            return None;
        }
        self.region(start, arm, depth)
    }

    fn region(&mut self, start: usize, arm: Arm, depth: usize) -> Option<SmRegion> {
        let mut blocks = Vec::new();
        for at in start..arm.end {
            blocks.push(at);
            let target = match self.cfg.blocks[at].term {
                Terminator::Jump(t) => t,
                Terminator::Branch { taken, not_taken, .. } if taken == not_taken => taken,
                Terminator::Branch { .. } => {
                    let tail = self.inline(at, Some(arm), depth)?;
                    return Some(SmRegion { blocks, tail });
                }
                _ => return None,
            };
            if at + 1 == arm.end {
                return (target == arm.exit).then_some(SmRegion { blocks, tail: SmTail::MergeBreak });
            }
            if target != at + 1 || self.entries[target].preds != [at] {
                return None;
            }
        }
        None
    }

    fn inline(&mut self, at: usize, parent: Option<Arm>, depth: usize) -> Option<SmTail> {
        let Terminator::Branch { cond_op, taken, not_taken } = self.cfg.blocks[at].term else {
            return None;
        };
        let first = at + 1;
        if depth >= INLINE_DEPTH || taken.min(not_taken) != first || taken == not_taken {
            return None;
        }
        let limit = parent.map_or(self.entries.len(), |a| a.end);
        let far = taken.max(not_taken);
        let (split, join) = match self.cfg.blocks.get(far - 1).map(|b| &b.term) {
            Some(Terminator::Jump(t)) if far < limit && *t > far => (Some(far), *t),
            _ => (None, far),
        };
        let exits_parent = parent.is_some_and(|a| a.exit == join);
        let end = if exits_parent { limit } else { join };
        if end > limit || (parent.is_some() && !exits_parent && end == limit) {
            return None;
        }
        if parent.is_none() && (end - first > INLINE_BLOCKS || !self.entries[first..end].iter().all(Entry::available)) {
            return None;
        }
        let owns_join = self.entries.get(join).is_some_and(|entry| {
            entry.preds.iter().all(|&p| (first..end).contains(&p) || (p == at && split.is_none()))
        });
        let nested = if parent.is_some() { depth + 1 } else { 0 };
        let then_region = self.arm(at, first, Arm { end: split.unwrap_or(end), exit: join }, nested)?;
        let else_region = match split {
            Some(start) => Some(Box::new(self.arm(at, start, Arm { end, exit: join }, nested)?)),
            None => None,
        };
        let cont = if let Some(arm) = parent {
            if exits_parent {
                SmRegion::empty(SmTail::MergeBreak)
            } else if owns_join {
                self.region(join, arm, nested)?
            } else {
                return None;
            }
        } else {
            for entry in &mut self.entries[first..end] {
                entry.visit = Visit::Claimed;
            }
            if depth + 1 < INLINE_DEPTH && owns_join && self.entries[join].available() {
                self.chain(join, depth + 1)
            } else {
                SmRegion::empty(SmTail::DispatchJump(self.dispatch(join)))
            }
        };
        Some(SmTail::InlineIf {
            cond_op,
            invert_cond: taken == far,
            then_region: Box::new(then_region),
            else_region,
            cont: Box::new(cont),
        })
    }
}

#[derive(Debug, Clone)]
pub enum CfgPlan {
    SingleBlock,
    Structured(Region),
    StateMachine,
}

#[derive(Debug, Clone, Default)]
pub struct BarrierPaths {
    pub barriers: usize,
    pub uneven: Vec<(usize, Vec<u32>)>,
    pub ends: Vec<u32>,
    pub in_loops: bool,
}

impl BarrierPaths {
    pub fn even(&self) -> bool {
        self.uneven.is_empty() && self.ends.len() <= 1
    }
}

fn touches_memory(inst: &Instruction) -> bool {
    let e = Effects::of(inst, &inst.fields(false), false);
    e.memory.read.any() || e.memory.write.any() || e.fence.cache
}

impl Cfg {
    pub fn build(code: &[u8], wave64: bool, hint_vgprs: u16) -> Result<Self, ShaderError> {
        Self::from_decoded(gfx10::decode(code)?, code.len(), wave64, hint_vgprs)
    }

    pub(super) fn from_decoded(list: Vec<Instruction>, len: usize, wave64: bool, hint_vgprs: u16) -> Result<Self, ShaderError> {
        if list.is_empty() {
            return Ok(Self {
                blocks: vec![BasicBlock {
                    id: 0,
                    offset: 0,
                    insts: Vec::new(),
                    term: Terminator::End,
                }],
                offset_to_block: HashMap::from([(0, 0)]),
                modifies_exec: false,
                uses_dynamic_vgprs: false,
                uses_lds: false,
                uses_scratch: false,
                max_vgpr: hint_vgprs.max(4),
                max_sgpr: 0,
                read_sgprs: [false; 128],
                read_vgprs: [false; 256],
                live_in_sgprs: [false; 106],
                lane_images: HashMap::new(),
            });
        }

        let layout = gfx10::blocks::split(&list, len, wave64)?;
        let mut blocks = Vec::with_capacity(layout.len());
        let mut offset_to_block = HashMap::with_capacity(layout.len());
        let mut modifies_exec = false;
        let mut uses_dynamic_vgprs = false;
        let mut uses_lds = false;
        let mut uses_scratch = false;
        let mut max_vgpr = hint_vgprs;
        let mut max_sgpr: u8 = 0;
        let mut read_sgprs = [false; 128];
        let mut read_vgprs = [false; 256];

        let mut decoded = list.into_iter();
        for (id, block) in layout.into_iter().enumerate() {
            let mut insts = Vec::with_capacity(block.body_len);
            let mut offset = 0;
            for (k, inst) in decoded.by_ref().take(block.range.len()).enumerate() {
                if k == 0 {
                    offset = inst.offset;
                }
                scan_inst_metadata(
                    &inst,
                    &inst.fields(wave64),
                    inst.name().unwrap_or(""),
                    &mut modifies_exec,
                    &mut uses_dynamic_vgprs,
                    &mut uses_lds,
                    &mut uses_scratch,
                    &mut max_vgpr,
                    &mut max_sgpr,
                    &mut read_sgprs,
                    &mut read_vgprs,
                );
                if k < block.body_len {
                    insts.push(inst);
                }
            }
            offset_to_block.insert(offset, id);
            blocks.push(BasicBlock { id, offset, insts, term: block.term });
        }

        let live_in_sgprs = live_in_sgprs(&blocks[0].insts, wave64, &read_sgprs, |_| true);

        Ok(Self {
            blocks,
            offset_to_block,
            modifies_exec,
            uses_dynamic_vgprs,
            uses_lds,
            uses_scratch,
            max_vgpr: max_vgpr.min(256),
            max_sgpr: max_sgpr.min(106),
            read_sgprs,
            read_vgprs,
            live_in_sgprs,
            lane_images: HashMap::new(),
        })
    }

    pub fn split_paired_w64_blocks(&mut self, barriers_left_out: &HashSet<usize>) {
        if self.blocks.is_empty() {
            return;
        }
        let is_exec_narrow = |inst: &Instruction| -> bool {
            let Some(name) = inst.name() else {
                return false;
            };
            name.starts_with("v_cmpx_")
                || name.ends_with("_saveexec_b64")
                || name.ends_with("_wrexec_b64")
        };
        let is_waterfall_rfl = |insts: &[Instruction], idx: usize| -> bool {
            let Fields::Valu(v) = insts[idx].fields(true) else {
                return false;
            };
            let (Some(Operand::Scalar { code: sk, .. }), Some(Operand::Vector { reg: vk, .. })) =
                (v.dst, v.src.first().copied())
            else {
                return false;
            };
            let sk_c = sk & 0x7F;
            let mut j = idx + 1;
            while j < insts.len() {
                let n = insts[j].name().unwrap_or("");
                if n == "s_nop" || n.starts_with("s_waitcnt") {
                    j += 1;
                } else {
                    break;
                }
            }
            let Some(next) = insts.get(j) else {
                return false;
            };
            if !matches!(next.name(), Some("v_cmpx_eq_i32" | "v_cmpx_eq_u32")) {
                return false;
            }
            let Fields::Valu(cv) = next.fields(true) else {
                return false;
            };
            cv.src.len() >= 2
                && matches!(
                    (cv.src[0], cv.src[1]),
                    (Operand::Scalar { code: sc, .. }, Operand::Vector { reg: vr, .. })
                        | (Operand::Vector { reg: vr, .. }, Operand::Scalar { code: sc, .. })
                        if (sc & 0x7F) == sk_c && vr == vk
                )
        };

        let mut plan: Vec<Vec<usize>> = Vec::with_capacity(self.blocks.len());
        let mut any_split = false;
        for blk in &self.blocks {
            let len = blk.insts.len();
            let mut cuts = Vec::new();
            let term_is_exec_br = matches!(
                blk.term,
                Terminator::Branch {
                    cond_op: Cond::Op("s_cbranch_execz" | "s_cbranch_execnz"),
                    ..
                }
            );
            for (k, inst) in blk.insts.iter().enumerate() {
                let name = inst.name().unwrap_or("");
                if name == "s_barrier" && !barriers_left_out.contains(&inst.offset) {
                    if k > 0 {
                        cuts.push(k);
                    }
                    if k + 1 < len {
                        cuts.push(k + 1);
                    }
                } else if name == "v_readfirstlane_b32"
                    && k + 1 < len
                    && !is_waterfall_rfl(&blk.insts, k)
                {
                    let mut m = k + 1;
                    while m < len && blk.insts[m].name() == Some("v_readfirstlane_b32") {
                        m += 1;
                    }
                    if m == k + 1 {
                        let suffix_narrows =
                            term_is_exec_br || blk.insts[k + 1..].iter().any(is_exec_narrow);
                        if suffix_narrows {
                            cuts.push(k + 1);
                        }
                    }
                }
            }
            cuts.sort_unstable();
            cuts.dedup();
            if !cuts.is_empty() {
                any_split = true;
            }
            plan.push(cuts);
        }
        if !any_split {
            return;
        }

        self.split_blocks(plan);
    }

    pub(super) fn split_blocks(&mut self, plan: Vec<Vec<usize>>) {
        let mut old_to_new = Vec::with_capacity(self.blocks.len());
        let mut cur = 0usize;
        for cuts in &plan {
            old_to_new.push(cur);
            cur += cuts.len() + 1;
        }
        let remap = |b: usize| -> usize { old_to_new.get(b).copied().unwrap_or(b) };

        let old_blocks = std::mem::take(&mut self.blocks);
        let mut new_blocks = Vec::with_capacity(cur);
        for (blk, cuts) in old_blocks.into_iter().zip(plan) {
            let final_term = match blk.term {
                Terminator::Jump(t) => Terminator::Jump(remap(t)),
                Terminator::Branch {
                    cond_op,
                    taken,
                    not_taken,
                } => Terminator::Branch {
                    cond_op,
                    taken: remap(taken),
                    not_taken: remap(not_taken),
                },
                Terminator::Call {
                    dst_sgpr,
                    target,
                    ret_block,
                } => Terminator::Call {
                    dst_sgpr,
                    target: remap(target),
                    ret_block: remap(ret_block),
                },
                other => other,
            };
            if cuts.is_empty() {
                let id = new_blocks.len();
                new_blocks.push(BasicBlock {
                    id,
                    offset: blk.offset,
                    insts: blk.insts,
                    term: final_term,
                });
                continue;
            }
            let mut insts = blk.insts;
            let mut start = 0usize;
            let mut last_off = blk.offset;
            for cut in cuts {
                let take = cut - start;
                let rest = insts.split_off(take);
                let chunk = std::mem::replace(&mut insts, rest);
                let id = new_blocks.len();
                let off = chunk.first().map_or(last_off, |i| i.offset);
                last_off = off;
                new_blocks.push(BasicBlock {
                    id,
                    offset: off,
                    insts: chunk,
                    term: Terminator::Jump(id + 1),
                });
                start = cut;
            }
            let id2 = new_blocks.len();
            let off2 = insts.first().map_or(last_off, |i| i.offset);
            new_blocks.push(BasicBlock {
                id: id2,
                offset: off2,
                insts,
                term: final_term,
            });
        }
        self.offset_to_block.clear();
        for blk in &new_blocks {
            self.offset_to_block.insert(blk.offset, blk.id);
        }
        self.blocks = new_blocks;
    }

    /// Merged programs: every run of instructions that belongs to some of the programs only
    /// becomes a block of its own, entered through an empty block that branches on the program
    /// running ([`variant_cond`]). Analyses then see that the run may not execute. A branch or end
    /// that belongs to some programs only ends its block for those programs alone: the block
    /// branches on the program running to an empty block that ends as the instruction does, or on
    /// to the next block, where the other programs go on.
    pub(crate) fn guard_variants(&mut self, variants: &super::Variants) -> Result<(), super::SpirvError> {
        self.guard_variants_impl(variants, false)
    }

    /// NVIDIA-scoped variant guarding: drops dead `mask == 0` anchor branches, folds guarded
    /// fallthrough conditional branches into single compound-condition branches to prevent
    /// exponential structurizer duplication, and peels small acyclic multi-entry loop prefixes so
    /// merged CFGs stay reducible and lower via [`CfgPlan::Structured`].
    pub(crate) fn guard_variants_structured(
        &mut self,
        variants: &super::Variants,
        allow_image_peel: bool,
    ) -> Result<(), super::SpirvError> {
        self.guard_variants_impl(variants, true)?;
        self.peel_irreducible_entries(allow_image_peel);
        Ok(())
    }

    fn guard_variants_impl(&mut self, variants: &super::Variants, fold_terms: bool) -> Result<(), super::SpirvError> {
        let inside: HashSet<usize> = self.blocks.iter().flat_map(|b| b.insts.iter().map(|i| i.offset)).collect();
        let mut term_masks: Vec<Option<(usize, u32)>> = vec![None; self.blocks.len()];
        for &(at, mask) in variants.0.iter().filter(|&&(at, _)| !inside.contains(&(at as usize))) {
            let at = at as usize;
            let b = self.blocks.partition_point(|blk| blk.offset <= at).checked_sub(1);
            let Some(b) = b.filter(|&b| b + 1 < self.blocks.len()) else {
                return Err(super::SpirvError::Lowering(format!(
                    "the instruction at {at:#x} belongs to some merged programs only and ends the program"
                )));
            };
            let block = &self.blocks[b];
            let end = block.insts.last().map_or(block.offset, |i| i.offset + 4 * i.words.len());
            if at != end || term_masks[b].is_some() {
                return Err(super::SpirvError::Lowering(format!(
                    "no merged program terminator at {at:#x}"
                )));
            }
            term_masks[b] = Some((at, mask));
        }
        // A write in the entry block that only some programs make leaves the others' start value live.
        if let Some(entry) = self.blocks.first() {
            self.live_in_sgprs = live_in_sgprs(&entry.insts, false, &self.read_sgprs, |i| variants.mask(i.offset).is_none());
        }
        // Per block, its pieces in order: (mask of a guarded run or None, instructions).
        let mut plan: Vec<Vec<(Option<u32>, Vec<Instruction>)>> = Vec::with_capacity(self.blocks.len());
        let mut count = 0;
        let old_blocks = std::mem::take(&mut self.blocks);
        let mut terms = Vec::with_capacity(old_blocks.len());
        let mut offsets = Vec::with_capacity(old_blocks.len());
        let needs_extra = |old: usize, term: &Terminator| -> bool {
            let Some((_, mask)) = term_masks[old] else {
                return false;
            };
            if !fold_terms {
                return true;
            }
            if mask == 0 {
                return false;
            }
            !matches!(term, Terminator::Branch { not_taken, .. } if *not_taken == old + 1)
        };
        for blk in old_blocks {
            let old = plan.len();
            let mut pieces: Vec<(Option<u32>, Vec<Instruction>)> = Vec::new();
            for inst in blk.insts {
                let mask = variants.mask(inst.offset);
                match pieces.last_mut() {
                    Some((m, insts)) if *m == mask => insts.push(inst),
                    _ => pieces.push((mask, vec![inst])),
                }
            }
            // A run that ends the block is skipped to the block's own end, an empty block.
            if pieces.last().is_none_or(|(m, _)| m.is_some()) {
                pieces.push((None, Vec::new()));
            }
            count += pieces.iter().map(|(m, _)| if m.is_some() { 2 } else { 1 }).sum::<usize>()
                + usize::from(needs_extra(old, &blk.term));
            plan.push(pieces);
            terms.push(blk.term);
            offsets.push(blk.offset);
        }
        let mut old_to_new = Vec::with_capacity(plan.len());
        let mut cur = 0usize;
        for (old, (pieces, term)) in plan.iter().zip(&terms).enumerate() {
            old_to_new.push(cur);
            cur += pieces.iter().map(|(m, _)| if m.is_some() { 2 } else { 1 }).sum::<usize>()
                + usize::from(needs_extra(old, term));
        }
        let remap = |b: usize| -> usize { old_to_new.get(b).copied().unwrap_or(b) };
        let mut blocks = Vec::with_capacity(count);
        for (old, ((pieces, orig_term), offset)) in plan.into_iter().zip(terms).zip(offsets).enumerate() {
            let last = pieces.len() - 1;
            let guarded = term_masks[old];
            let extra = needs_extra(old, &orig_term);
            let mut term = Some(match orig_term {
                Terminator::Jump(t) => Terminator::Jump(remap(t)),
                Terminator::Branch { cond_op, taken, not_taken } => {
                    Terminator::Branch { cond_op, taken: remap(taken), not_taken: remap(not_taken) }
                }
                Terminator::Call { dst_sgpr, target, ret_block } => {
                    Terminator::Call { dst_sgpr, target: remap(target), ret_block: remap(ret_block) }
                }
                other => other,
            });
            for (k, (mask, insts)) in pieces.into_iter().enumerate() {
                let at = if k == 0 { offset } else { insts.first().map_or(offset, |i| i.offset) };
                let next = blocks.len() + if mask.is_some() { 2 } else { 1 };
                let term = match guarded {
                    _ if k < last => Terminator::Jump(next),
                    Some((_, 0)) if fold_terms => Terminator::Jump(remap(old + 1)),
                    Some((_, mask)) if !extra => match term.take().unwrap_or(Terminator::End) {
                        Terminator::Branch { cond_op, taken, not_taken } => Terminator::Branch {
                            cond_op: cond_op.guarded(mask),
                            taken,
                            not_taken,
                        },
                        other => other,
                    },
                    Some((_, mask)) => Terminator::Branch { cond_op: Cond::Variant(mask), taken: next, not_taken: remap(old + 1) },
                    None => term.take().unwrap_or(Terminator::End),
                };
                if let Some(mask) = mask {
                    let id = blocks.len();
                    blocks.push(BasicBlock {
                        id,
                        offset: at,
                        insts: Vec::new(),
                        term: Terminator::Branch { cond_op: Cond::Variant(mask), taken: id + 1, not_taken: next },
                    });
                    blocks.push(BasicBlock { id: id + 1, offset: at, insts, term });
                } else {
                    let id = blocks.len();
                    blocks.push(BasicBlock { id, offset: at, insts, term });
                }
            }
            // The last piece is never a guarded run, so it branches to this block as `next`.
            if extra && let Some((at, _)) = guarded {
                let id = blocks.len();
                blocks.push(BasicBlock { id, offset: at, insts: Vec::new(), term: term.take().unwrap_or(Terminator::End) });
            }
        }
        self.offset_to_block.clear();
        for blk in &blocks {
            self.offset_to_block.entry(blk.offset).or_insert(blk.id);
        }
        self.blocks = blocks;
        Ok(())
    }

    /// Controlled node splitting for multi-entry irreducible loops created when merged variants
    /// enter the same loop at slightly offset pre-header blocks (e.g. one variant skips a 1–6
    /// instruction back-edge landing pad on initial entry while another falls through it).
    /// Clones only bounded acyclic entry prefixes onto external predecessors, assigning fresh
    /// synthetic offsets so per-offset downstream analyses never collide between entry and loop
    /// copies.
    fn peel_irreducible_entries(&mut self, allow_image: bool) {
        const MAX_ITERS: usize = 32;
        const MAX_CHAIN_BLOCKS: usize = 32;
        const MAX_CHAIN_INSTS: usize = 32;
        const MAX_CLONED_BLOCKS: usize = 256;

        let mut next_offset = self
            .blocks
            .iter()
            .flat_map(|b| {
                std::iter::once(b.offset)
                    .chain(b.insts.iter().map(|i| i.offset + 4 * i.words.len()))
            })
            .max()
            .unwrap_or(0)
            .saturating_add(4);
        let mut total_cloned = 0usize;

        for _ in 0..MAX_ITERS {
            let n = self.blocks.len();
            if n <= 1
                || self.blocks.iter().any(|b| {
                    matches!(b.term, Terminator::Call { .. } | Terminator::IndirectJump { .. })
                })
            {
                break;
            }
            let succs: Vec<Vec<usize>> = (0..n).map(|b| self.successors(b)).collect();
            let mut post = Vec::with_capacity(n);
            let mut seen = vec![false; n];
            let mut stack = vec![(0usize, 0usize)];
            seen[0] = true;
            while let Some(&mut (b, ref mut i)) = stack.last_mut() {
                if let Some(&s) = succs[b].get(*i) {
                    *i += 1;
                    if !seen[s] {
                        seen[s] = true;
                        stack.push((s, 0));
                    }
                } else {
                    post.push(b);
                    stack.pop();
                }
            }
            let rpo: Vec<usize> = post.iter().rev().copied().collect();
            let mut order = vec![usize::MAX; n];
            for (i, &b) in rpo.iter().enumerate() {
                order[b] = i;
            }
            let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
            for &b in &rpo {
                for &s in &succs[b] {
                    preds[s].push(b);
                }
            }
            let mut idom = vec![usize::MAX; n];
            idom[0] = 0;
            let intersect = |idom: &[usize], mut a: usize, mut b: usize| {
                while a != b {
                    while order[a] > order[b] {
                        a = idom[a];
                    }
                    while order[b] > order[a] {
                        b = idom[b];
                    }
                }
                a
            };
            loop {
                let mut changed = false;
                for &b in rpo.iter().skip(1) {
                    let mut new = usize::MAX;
                    for &p in &preds[b] {
                        if idom[p] == usize::MAX {
                            continue;
                        }
                        new = if new == usize::MAX {
                            p
                        } else {
                            intersect(&idom, p, new)
                        };
                    }
                    if new != idom[b] {
                        idom[b] = new;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            let dominates = |a: usize, mut b: usize| loop {
                if a == b {
                    return true;
                }
                if b == 0 || b == usize::MAX {
                    return false;
                }
                b = idom[b];
            };

            let mut bad_edge = None;
            'find: for &u in &rpo {
                for &h in &succs[u] {
                    if order[h] <= order[u] && !dominates(h, u) {
                        bad_edge = Some((u, h));
                        break 'find;
                    }
                }
            }
            let Some((u, h)) = bad_edge else {
                break;
            };

            // Exclude all common dominators of `h` and `u` so we isolate the innermost
            // irreducible SCC rather than an enclosing reducible outer loop.
            let mut excluded = vec![false; n];
            let mut d = intersect(&idom, h, u);
            loop {
                excluded[d] = true;
                if d == 0 {
                    break;
                }
                d = idom[d];
            }

            let mut fwd = vec![false; n];
            let mut q = vec![h];
            fwd[h] = true;
            while let Some(x) = q.pop() {
                for &s in &succs[x] {
                    if !excluded[s] && !fwd[s] {
                        fwd[s] = true;
                        q.push(s);
                    }
                }
            }
            let mut in_scc = vec![false; n];
            if fwd[u] {
                let mut q = vec![u];
                in_scc[u] = true;
                while let Some(x) = q.pop() {
                    for &p in &preds[x] {
                        if fwd[p] && !in_scc[p] {
                            in_scc[p] = true;
                            q.push(p);
                        }
                    }
                }
            }

            let mut is_entry = vec![false; n];
            let mut entries = Vec::new();
            for &b in &rpo {
                if in_scc[b] && (b == 0 || preds[b].iter().any(|&p| !in_scc[p])) {
                    is_entry[b] = true;
                    entries.push(b);
                }
            }
            if entries.len() < 2 {
                break;
            }

            let mut best: Option<(usize, usize, usize, Vec<usize>)> = None;
            for &e in &entries {
                if e == 0 {
                    continue;
                }
                let mut chain = Vec::new();
                let mut state = vec![0u8; n];
                let mut dfs = vec![(e, 0usize)];
                state[e] = 1;
                let mut ok = true;
                let mut inst_count = 0usize;
                while let Some(&(x, i)) = dfs.last() {
                    if i == 0 {
                        inst_count += self.blocks[x].insts.len();
                        if chain.len() + dfs.len() > MAX_CHAIN_BLOCKS
                            || inst_count > MAX_CHAIN_INSTS
                            || (!allow_image
                                && self.blocks[x]
                                    .insts
                                    .iter()
                                    .any(|inst| inst.name().is_some_and(|n| n.starts_with("image_"))))
                        {
                            ok = false;
                            break;
                        }
                    }
                    if let Some(&s) = succs[x].get(i) {
                        dfs.last_mut().unwrap().1 += 1;
                        if !in_scc[s] || (is_entry[s] && s != e) {
                            continue;
                        }
                        if state[s] == 1 {
                            ok = false;
                            break;
                        }
                        if state[s] == 0 {
                            state[s] = 1;
                            dfs.push((s, 0));
                        }
                    } else {
                        state[x] = 2;
                        chain.push(x);
                        dfs.pop();
                    }
                }
                if !ok || total_cloned + chain.len() > MAX_CLONED_BLOCKS {
                    continue;
                }
                chain.reverse();
                let key = (inst_count, chain.len(), e);
                if best.as_ref().is_none_or(|b| key < (b.0, b.1, b.2)) {
                    best = Some((inst_count, chain.len(), e, chain));
                }
            }
            let Some((_, _, entry, chain)) = best else {
                break;
            };

            let mut clone_of: HashMap<usize, usize> = HashMap::with_capacity(chain.len());
            for &orig in &chain {
                let new_id = self.blocks.len();
                clone_of.insert(orig, new_id);
                let mut blk = self.blocks[orig].clone();
                blk.id = new_id;
                blk.offset = next_offset;
                for inst in &mut blk.insts {
                    inst.offset = next_offset;
                    next_offset = next_offset.saturating_add(4 * inst.words.len());
                }
                if blk.insts.is_empty() {
                    next_offset = next_offset.saturating_add(4);
                }
                self.blocks.push(blk);
            }
            for &orig in &chain {
                let new_id = clone_of[&orig];
                let map_t = |t: usize| clone_of.get(&t).copied().unwrap_or(t);
                match &mut self.blocks[new_id].term {
                    Terminator::Jump(t) => *t = map_t(*t),
                    Terminator::Branch { taken, not_taken, .. } => {
                        *taken = map_t(*taken);
                        *not_taken = map_t(*not_taken);
                    }
                    _ => {}
                }
            }
            let cloned_entry = clone_of[&entry];
            for &p in &preds[entry] {
                if in_scc[p] {
                    continue;
                }
                match &mut self.blocks[p].term {
                    Terminator::Jump(t) => {
                        if *t == entry {
                            *t = cloned_entry;
                        }
                    }
                    Terminator::Branch { taken, not_taken, .. } => {
                        if *taken == entry {
                            *taken = cloned_entry;
                        }
                        if *not_taken == entry {
                            *not_taken = cloned_entry;
                        }
                    }
                    _ => {}
                }
            }
            total_cloned += chain.len();
        }

        if total_cloned > 0 {
            self.offset_to_block.clear();
            for blk in &self.blocks {
                self.offset_to_block.entry(blk.offset).or_insert(blk.id);
            }
        }
    }

    pub fn plan(&self) -> CfgPlan {
        if self.blocks.len() == 1 && matches!(self.blocks[0].term, Terminator::End) {
            return CfgPlan::SingleBlock;
        }
        match self.structure() {
            Ok(region) => CfgPlan::Structured(region),
            Err(_) => CfgPlan::StateMachine,
        }
    }

    pub(crate) fn plan_with_returns(&self) -> CfgPlan {
        if self.blocks.len() > 1
            && let Ok(mut builder) = Structurizer::new(self)
        {
            builder.direct_returns = true;
            if let Ok(region) = builder.top() {
                return CfgPlan::Structured(region);
            }
        }
        self.plan()
    }

    pub(super) fn returns(&self) -> Vec<usize> {
        Terminator::returns(self.blocks.iter().map(|b| &b.term))
    }

    pub(super) fn propagate<S: Clone>(
        &self,
        entry: S,
        mut through: impl FnMut(&mut S, &BasicBlock),
        mut join: impl FnMut(&mut S, &S) -> bool,
    ) -> Vec<Option<S>> {
        let returns = self.returns();
        let mut flow = gfx10::blocks::Forward::new(self.blocks.len(), entry, |_, old, new| join(old, new));
        while let Some((b, mut state)) = flow.next() {
            through(&mut state, &self.blocks[b]);
            for next in self.blocks[b].term.outgoing(&returns) {
                flow.send(next, &state);
            }
        }
        flow.inputs
    }

    pub(super) fn scalar_inputs<T: Copy + Eq>(
        &self,
        entry: [T; 106],
        unknown: T,
        step: impl Fn(&mut [T; 106], &Instruction),
        meet: impl Fn(T, T) -> T,
    ) -> Vec<Option<[T; 106]>> {
        self.propagate(entry, |state, block| {
            if matches!(block.term, Terminator::Call { .. } | Terminator::IndirectJump { .. }) {
                state.fill(unknown);
            } else {
                for inst in &block.insts {
                    step(state, inst);
                }
            }
        }, |old, new| {
            let mut changed = false;
            for (a, &b) in old.iter_mut().zip(new) {
                let value = meet(*a, b);
                changed |= *a != value;
                *a = value;
            }
            changed
        })
    }

    pub(crate) fn successors(&self, b: usize) -> Vec<usize> {
        let term = &self.blocks[b].term;
        let mut next: Vec<_> = term.outgoing(&[]).collect();
        if let Terminator::Call { ret_block, .. } = *term
            && ret_block < self.blocks.len()
        {
            next.push(ret_block);
        }
        next
    }

    pub fn barrier_paths(&self, left_out: &HashSet<usize>) -> BarrierPaths {
        let n = self.blocks.len();
        let mut at: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n];
        at[0].insert(0);
        let mut paths = BarrierPaths::default();
        let mut ends = BTreeSet::new();
        for b in 0..n {
            let mut counts = std::mem::take(&mut at[b]);
            for inst in &self.blocks[b].insts {
                if inst.name() != Some("s_barrier") || left_out.contains(&inst.offset) {
                    continue;
                }
                paths.barriers += 1;
                if counts.len() > 1 {
                    paths.uneven.push((inst.offset, counts.iter().copied().collect()));
                }
                counts = counts.iter().map(|c| c + 1).collect();
            }
            if matches!(self.blocks[b].term, Terminator::End) {
                ends.extend(counts.iter().copied());
                continue;
            }
            for s in self.successors(b) {
                if s > b {
                    at[s].extend(counts.iter().copied());
                } else if (s..=b).any(|l| self.blocks[l].insts.iter().any(|i| i.name() == Some("s_barrier"))) {
                    paths.in_loops = true;
                }
            }
        }
        paths.ends = ends.into_iter().collect();
        paths
    }

    pub fn group_splits(&self, wave64: bool, uniform_in: &[bool; 128]) -> Vec<(usize, &'static str)> {
        let n = self.blocks.len();
        let wave = |name: &str| {
            name.starts_with("s_getreg") || name.starts_with("s_sendmsg") || name.starts_with("s_memtime") || name.starts_with("s_memrealtime")
        };
        let mut entry: Vec<Option<([bool; 128], bool)>> = vec![None; n];
        let mut start = [false; 128];
        for (c, u) in uniform_in.iter().enumerate().take(108) {
            start[c] = !u;
        }
        start[126] = true;
        start[127] = true;
        entry[0] = Some((start, false));
        let mut out: Vec<Option<([bool; 128], bool)>> = vec![None; n];
        let mut changed = true;
        while changed {
            changed = false;
            for b in 0..n {
                let Some((mut taint, mut scc)) = entry[b] else {
                    continue;
                };
                for inst in &self.blocks[b].insts {
                    let name = inst.name().unwrap_or("");
                    let fields = inst.fields(wave64);
                    let sgpr = effects::sgprs(&fields, name, wave64);
                    let lanes = matches!(inst.encoding, Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc | Encoding::Vop3 | Encoding::Vop3p);
                    let from = lanes || wave(name) || (0..128).any(|c| sgpr.read.has(c) && taint[c]) || (effects::reads_scc(&fields, name) && scc);
                    for c in 0..126 {
                        if sgpr.write.has(c) {
                            taint[c] = from;
                        }
                    }
                    if effects::writes_scc(name) {
                        scc = from;
                    }
                }
                let succs = self.successors(b);
                if out[b] != Some((taint, scc)) {
                    out[b] = Some((taint, scc));
                }
                for s in succs {
                    let merged = match entry[s] {
                        None => (taint, scc),
                        Some((t, c)) => {
                            let mut m = t;
                            for k in 0..128 {
                                m[k] |= taint[k];
                            }
                            (m, c || scc)
                        }
                    };
                    if entry[s] != Some(merged) {
                        entry[s] = Some(merged);
                        changed = true;
                    }
                }
            }
        }
        let own = |b: usize| self.blocks[b].insts.iter().filter(|i| i.name() == Some("s_barrier")).count() as u32;
        let mut rest: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n];
        for b in (0..n).rev() {
            let forward: Vec<usize> = self.successors(b).into_iter().filter(|&s| s > b).collect();
            rest[b] = if forward.is_empty() {
                BTreeSet::from([own(b)])
            } else {
                forward.iter().flat_map(|&s| rest[s].iter().map(|r| r + own(b))).collect()
            };
        }
        let loops: Vec<(usize, usize)> = (0..n)
            .flat_map(|b| self.successors(b).into_iter().filter(move |&s| s <= b).map(move |s| (s, b)))
            .filter(|&(head, latch)| (head..=latch).any(|l| own(l) > 0))
            .collect();
        let mut splits = Vec::new();
        for b in 0..n {
            let Terminator::Branch { cond_op, taken, not_taken } = self.blocks[b].term else {
                continue;
            };
            let Some((taint, scc)) = out[b] else {
                continue;
            };
            let Some(op) = cond_op.opcode() else { continue };
            let varies = match op {
                "s_cbranch_scc0" | "s_cbranch_scc1" => scc,
                "s_cbranch_vccz" | "s_cbranch_vccnz" => taint[106] || taint[107],
                _ => true,
            };
            if !varies {
                continue;
            }
            let uneven = taken > b && not_taken > b && rest[taken] != rest[not_taken];
            let in_loop = loops.iter().any(|&(head, latch)| (head..=latch).contains(&b) && [taken, not_taken].iter().any(|&s| b == latch || !(head..=latch).contains(&s)));
            if uneven || in_loop {
                splits.push((self.blocks[b].insts.last().map_or(self.blocks[b].offset, |i| i.offset), op));
            }
        }
        splits
    }

    pub fn barriers_left_out(&self) -> HashSet<usize> {
        let none = HashSet::new();
        let console = self.barrier_paths(&none);
        if console.even() || console.in_loops {
            return none;
        }
        let n = self.blocks.len();
        let unknown = |b: usize| match self.blocks[b].term {
            Terminator::IndirectJump { .. } => true,
            Terminator::Call { ret_block, .. } => ret_block >= n,
            _ => false,
        };
        let mut touches = vec![false; n];
        for b in (0..n).rev() {
            touches[b] = unknown(b)
                || self.blocks[b].insts.iter().any(touches_memory)
                || self.successors(b).into_iter().any(|s| s <= b || touches[s]);
        }
        let touches_after = |b: usize| unknown(b) || self.successors(b).into_iter().any(|s| s <= b || touches[s]);
        let mut left_out = HashSet::new();
        for (b, block) in self.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                if inst.name() == Some("s_barrier")
                    && !block.insts[i + 1..].iter().any(touches_memory)
                    && !touches_after(b)
                {
                    left_out.insert(inst.offset);
                }
            }
        }
        if self.barrier_paths(&left_out).even() { left_out } else { none }
    }

    pub(super) fn loop_bodies(&self) -> Vec<(usize, Vec<bool>)> {
        Structurizer::new(self).map_or_else(|_| Vec::new(), |s| s.loops.into_iter().map(|(head, info)| (head, info.body)).collect())
    }

    pub(crate) fn structure(&self) -> Result<Region, &'static str> {
        Structurizer::new(self)?.top()
    }

    pub fn plan_state_machine(&self) -> Vec<SmRegion> {
        let mut entries: Vec<_> = (0..self.blocks.len()).map(|i| Entry {
            preds: Vec::new(),
            pinned: i == 0,
            visit: Visit::Unseen,
        }).collect();
        for (id, block) in self.blocks.iter().enumerate() {
            for next in self.successors(id) {
                if let Some(entry) = entries.get_mut(next) {
                    entry.pinned |= next <= id || matches!(block.term, Terminator::Call { .. });
                    if entry.preds.last() != Some(&id) {
                        entry.preds.push(id);
                    }
                }
            }
        }
        let mut machine = Machine { cfg: self, entries, queue: VecDeque::new() };
        machine.dispatch(0);
        let mut cases = Vec::new();
        while let Some(pc) = machine.queue.pop_front() {
            if machine.entries[pc].visit != Visit::Claimed {
                cases.push(machine.chain(pc, 0));
            }
        }
        cases.sort_unstable_by_key(SmRegion::pc);
        cases
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_inst_metadata(
    inst: &Instruction,
    fields: &Fields,
    name: &str,
    modifies_exec: &mut bool,
    uses_dynamic_vgprs: &mut bool,
    uses_lds: &mut bool,
    uses_scratch: &mut bool,
    max_vgpr: &mut u16,
    max_sgpr: &mut u8,
    read_sgprs: &mut [bool; 128],
    read_vgprs: &mut [bool; 256],
) {
    if matches!(
        name,
        "v_movrels_b32" | "v_movreld_b32" | "v_movrelsd_b32" | "v_movrelsd_2_b32" | "v_swaprel_b32"
    ) {
        *uses_dynamic_vgprs = true;
    }
    if name.starts_with("v_cmpx_")
        || name.contains("_saveexec_")
        || name.contains("_wrexec_")
        || name == "s_wqm_b32"
        || name == "s_wqm_b64"
    {
        *modifies_exec = true;
    }
    if inst.encoding == Encoding::Scratch || name.starts_with("scratch_") {
        *uses_scratch = true;
    }
    if inst.encoding == Encoding::Ds
        && !matches!(
            name,
            "ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32" | "ds_nop"
        )
    {
        *uses_lds = true;
    }

    let mut touch_op = |op: &Operand, is_read: bool, is_write: bool| match *op {
        Operand::Scalar { code, dwords } => {
            for k in 0..dwords {
                let c = code.saturating_add(k);
                if (c == 126 || c == 127)
                    && is_write {
                        *modifies_exec = true;
                    }
                if (c as usize) < 128 && is_read {
                    read_sgprs[c as usize] = true;
                }
                if c < 106 {
                    *max_sgpr = (*max_sgpr).max(c + 1);
                }
            }
        }
        Operand::Vector { reg, dwords } => {
            for k in 0..dwords {
                let r = u16::from(reg) + u16::from(k);
                if r < 256 {
                    if is_read {
                        read_vgprs[r as usize] = true;
                    }
                    *max_vgpr = (*max_vgpr).max(r + 1);
                }
            }
        }
        _ => {}
    };

    match fields {
        Fields::Sop { dst, src, .. } => {
            for s in src {
                touch_op(s, true, false);
            }
            if let Some(d) = dst {
                touch_op(d, false, true);
            }
            if inst.encoding == Encoding::Sopk
                && let Some(d) = dst
                && !matches!(name, "s_movk_i32" | "s_getreg_b32" | "s_call_b64")
            {
                touch_op(d, true, false);
            }
        }
        Fields::Sopp { .. } => {}
        Fields::Smem {
            data,
            base,
            soffset,
            ..
        } => {
            touch_op(base, true, false);
            touch_op(soffset, true, false);
            if let Some(d) = data {
                let is_store = name.contains("_store_") || name.contains("_atomic_");
                touch_op(d, is_store, !is_store || name.contains("_atomic_"));
            }
        }
        Fields::Valu(v) => {
            for s in &v.src {
                touch_op(s, true, false);
            }
            if let Some(d) = &v.dst {
                touch_op(d, true, true);
            }
            if let Some(c) = &v.carry {
                touch_op(c, false, true);
            }
        }
        Fields::Vintrp { dst, src, attr } => {
            touch_op(src, true, false);
            touch_op(attr, true, false);
            touch_op(dst, true, true);
        }
        Fields::Ds {
            dst, addr, data, ..
        } => {
            if let Some(a) = addr {
                touch_op(a, true, false);
            }
            for d in data {
                touch_op(d, true, false);
            }
            if let Some(d) = dst {
                touch_op(d, false, true);
            }
        }
        Fields::Buffer {
            data,
            addr,
            rsrc,
            soffset,
            lds,
            ..
        } => {
            if *lds {
                *uses_lds = true;
            }
            touch_op(addr, true, false);
            touch_op(rsrc, true, false);
            touch_op(soffset, true, false);
            if let Some(d) = data {
                let is_store = name.contains("_store_") || name.contains("_atomic_");
                touch_op(d, is_store, !is_store || name.contains("_atomic_"));
            }
        }
        Fields::Image {
            data,
            addr,
            rsrc,
            sampler,
            ..
        } => {
            for a in addr {
                touch_op(a, true, false);
            }
            touch_op(rsrc, true, false);
            if let Some(s) = sampler {
                touch_op(s, true, false);
            }
            let is_store = name.starts_with("image_store") || name.starts_with("image_atomic");
            touch_op(data, is_store, !is_store || name.starts_with("image_atomic"));
        }
        Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            lds,
            ..
        } => {
            if *lds {
                *uses_lds = true;
            }
            if let Some(a) = addr {
                touch_op(a, true, false);
            }
            if let Some(s) = saddr {
                touch_op(s, true, false);
            }
            if let Some(d) = data {
                touch_op(d, true, false);
            }
            if let Some(d) = dst {
                touch_op(d, false, true);
            }
        }
        Fields::Exp { src, .. } => {
            for s in src.iter().flatten() {
                touch_op(s, true, false);
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct LiveScalars {
    pub regs: Sgprs,
    pub scc: bool,
}

impl LiveScalars {
    pub const ALL: Self = Self { regs: Sgprs(u128::MAX), scc: true };

    pub(super) fn or(self, other: Self) -> Self {
        Self { regs: self.regs.or(other.regs), scc: self.scc || other.scc }
    }

    fn minus(self, other: Self) -> Self {
        Self { regs: self.regs.minus(other.regs), scc: self.scc && !other.scc }
    }
}

impl Cfg {
    pub(super) fn compute_sgpr_liveness(&self, wave64: bool) -> (Vec<LiveScalars>, Vec<LiveScalars>) {
        self.sgpr_liveness_with_rays(wave64, &super::rayquery::Plan::default())
    }

    pub(super) fn sgpr_liveness_with_rays(
        &self,
        wave64: bool,
        rq: &super::rayquery::Plan,
    ) -> (Vec<LiveScalars>, Vec<LiveScalars>) {
        let blocks = self.blocks.iter().enumerate().map(|(b, blk)| {
            let mut used = rq.scalar_inputs(b, wave64);
            let mut defined = LiveScalars::default();
            for inst in &blk.insts {
                let e = Effects::of(inst, &inst.fields(wave64), wave64);
                let read = LiveScalars { regs: e.live_sgprs(), scc: e.scc.read };
                used = used.or(read.minus(defined));
                defined = defined.or(LiveScalars { regs: e.sgpr.def, scc: e.scc.write });
            }
            let (read, write) = blk.term.scalars(wave64);
            (used.or(read.minus(defined)), defined.or(write))
        });
        self.live(blocks.collect(), LiveScalars::ALL, LiveScalars::or, LiveScalars::minus)
    }

    pub(super) fn liveness_edges(&self) -> Vec<Vec<usize>> {
        let n = self.blocks.len();
        let returns = self.returns();
        let indirect = |b: usize| matches!(self.blocks[b].term, Terminator::IndirectJump { .. });
        (0..n).map(|b| if indirect(b) { returns.clone() } else { self.successors(b) }).collect()
    }

    fn live<T: Copy + Default + Eq>(
        &self,
        blocks: Vec<(T, T)>,
        all: T,
        or: impl Fn(T, T) -> T,
        minus: impl Fn(T, T) -> T,
    ) -> (Vec<T>, Vec<T>) {
        let n = self.blocks.len();
        let succs = self.liveness_edges();
        let mut live_in = vec![T::default(); n];
        let mut live_out = vec![T::default(); n];
        let mut changed = true;
        while changed {
            changed = false;
            for b in (0..n).rev() {
                let mut out = if succs[b].is_empty() && matches!(self.blocks[b].term, Terminator::IndirectJump { .. }) { all } else { T::default() };
                for &s in succs[b].iter().filter(|&&s| s < n) {
                    out = or(out, live_in[s]);
                }
                let (used, defined) = blocks[b];
                let inp = or(used, minus(out, defined));
                if inp != live_in[b] || out != live_out[b] {
                    live_in[b] = inp;
                    live_out[b] = out;
                    changed = true;
                }
            }
        }
        (live_in, live_out)
    }

    pub(super) fn vgpr_live_out(
        &self,
        wave64: bool,
        pixel: bool,
        exec_in: &[super::execflow::ExecState],
        rq: &super::rayquery::Plan,
    ) -> Vec<Vgprs> {
        if self.uses_dynamic_vgprs {
            return vec![Vgprs::ALL; self.blocks.len()];
        }
        let blocks = self.blocks.iter().enumerate().map(|(b, blk)| {
            let mut used = rq.vector_inputs(b, wave64);
            let mut defined = Vgprs::NONE;
            let mut st = exec_in.get(b).cloned();
            for inst in &blk.insts {
                let exec_all = !self.modifies_exec
                    || st.as_ref().is_some_and(|s| s.exec == super::execflow::ALL);
                let (read, kill) = effects::vgprs(&inst.fields(wave64), inst.name().unwrap_or("")).live(exec_all);
                used = used.or(read.minus(defined));
                defined = defined.or(kill);
                if let Some(s) = st.as_mut() {
                    s.step(inst, wave64, pixel);
                }
            }
            (used, defined)
        });
        self.live(blocks.collect(), Vgprs::ALL, Vgprs::or, Vgprs::minus).1
    }

    pub(super) fn compute_vgpr_inactive_obs(
        &self,
        wave64: bool,
        pixel: bool,
        exec_in: &[super::execflow::ExecState],
        vgpr_live_out: &[Vgprs],
        rq: &super::rayquery::Plan,
    ) -> Vec<Vgprs> {
        let blocks = self.blocks.iter().enumerate().map(|(b, block)| {
            let mut live = vgpr_live_out[b];
            let inputs = rq.vector_inputs(b, wave64);
            if rq.by_header.contains_key(&b) {
                return (live.or(inputs), Vgprs::NONE);
            }
            let insts = &block.insts;
            let mut exec_all_at = vec![false; insts.len()];
            if let Some(st_in) = exec_in.get(b) {
                let mut st = st_in.clone();
                for (k, inst) in insts.iter().enumerate() {
                    exec_all_at[k] = st.exec == super::execflow::ALL;
                    st.step(inst, wave64, pixel);
                }
            }
            let mut observed = Vgprs::NONE;
            let mut killed = Vgprs::NONE;
            for (inst, all) in insts.iter().zip(exec_all_at).rev() {
                let fields = inst.fields(wave64);
                let e = Effects::of(inst, &fields, wave64);
                if e.exec.unmasks() {
                    observed = observed.or(live);
                    killed = killed.minus(live);
                }
                let (read, def) = e.vgpr.live(true);
                let kill = if all { def } else { Vgprs::NONE };
                let cross = if e.cross_lane(pixel) { read } else { Vgprs::NONE };
                live = live.minus(kill).or(read);
                observed = observed.minus(kill).or(cross);
                killed = killed.or(kill).minus(cross);
            }
            (observed.or(inputs), killed.minus(inputs))
        });
        self.live(blocks.collect(), Vgprs::ALL, Vgprs::or, Vgprs::minus).1
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tgt {
    Node(usize),
    Break,
    Continue,
    Return,
    ExitTo(u32),
    Exit,
}

struct Reach {
    reach: HashMap<usize, Vec<u64>>,
    topo: HashMap<usize, usize>,
    ipdom: HashMap<usize, Option<usize>>,
    succs: HashMap<usize, Vec<Tgt>>,
    tails: HashSet<usize>,
}

struct LoopInfo {
    body: Vec<bool>,
    parent: Option<usize>,
    exits: Vec<usize>,
}

struct Structurizer<'a> {
    cfg: &'a Cfg,
    loops: HashMap<usize, LoopInfo>,
    innermost: Vec<Option<usize>>,
    budget: std::cell::Cell<usize>,
    direct_returns: bool,
}

impl<'a> Structurizer<'a> {
    fn new(cfg: &'a Cfg) -> Result<Self, &'static str> {
        let n = cfg.blocks.len();
        if cfg
            .blocks
            .iter()
            .any(|b| matches!(b.term, Terminator::Call { .. } | Terminator::IndirectJump { .. }))
        {
            return Err("call or indirect jump");
        }
        let succs: Vec<Vec<usize>> = (0..n).map(|b| cfg.successors(b)).collect();
        let mut post = Vec::with_capacity(n);
        let mut seen = vec![false; n];
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        seen[0] = true;
        while let Some(&mut (b, ref mut i)) = stack.last_mut() {
            if let Some(&s) = succs[b].get(*i) {
                *i += 1;
                if !seen[s] {
                    seen[s] = true;
                    stack.push((s, 0));
                }
            } else {
                post.push(b);
                stack.pop();
            }
        }
        let rpo: Vec<usize> = post.iter().rev().copied().collect();
        let mut order = vec![usize::MAX; n];
        for (i, &b) in rpo.iter().enumerate() {
            order[b] = i;
        }
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &b in &rpo {
            for &s in &succs[b] {
                preds[s].push(b);
            }
        }
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let intersect = |idom: &[usize], mut a: usize, mut b: usize| {
            while a != b {
                while order[a] > order[b] {
                    a = idom[a];
                }
                while order[b] > order[a] {
                    b = idom[b];
                }
            }
            a
        };
        loop {
            let mut changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX {
                        p
                    } else {
                        intersect(&idom, p, new)
                    };
                }
                if new != idom[b] {
                    idom[b] = new;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 {
                return false;
            }
            b = idom[b];
        };

        let mut loops: HashMap<usize, LoopInfo> = HashMap::new();
        for &u in &rpo {
            for &h in &succs[u] {
                if order[h] > order[u] {
                    continue;
                }
                if !dominates(h, u) {
                    return Err("irreducible");
                }
                let info = loops.entry(h).or_insert_with(|| LoopInfo {
                    body: vec![false; n],
                    parent: None,
                    exits: Vec::new(),
                });
                info.body[h] = true;
                let mut work = vec![u];
                while let Some(x) = work.pop() {
                    if info.body[x] {
                        continue;
                    }
                    info.body[x] = true;
                    work.extend(preds[x].iter().copied());
                }
            }
        }
        let mut innermost: Vec<Option<usize>> = vec![None; n];
        let mut headers: Vec<usize> = loops.keys().copied().collect();
        headers.sort_by_key(|h| std::cmp::Reverse(loops[h].body.iter().filter(|&&x| x).count()));
        for &h in &headers {
            for b in 0..n {
                if loops[&h].body[b] {
                    innermost[b] = Some(h);
                }
            }
        }
        for &h in &headers {
            let parent = {
                let mut p = None;
                for &o in &headers {
                    if o != h
                        && loops[&o].body[h]
                        && p.is_none_or(|q: usize| {
                            loops[&o].body.iter().filter(|&&x| x).count()
                                < loops[&q].body.iter().filter(|&&x| x).count()
                        })
                    {
                        p = Some(o);
                    }
                }
                p
            };
            let mut exits: Vec<usize> = Vec::new();
            for b in 0..n {
                if !loops[&h].body[b] {
                    continue;
                }
                for &t in &succs[b] {
                    if !loops[&h].body[t] && !exits.contains(&t) {
                        exits.push(t);
                    }
                }
            }
            exits.sort_unstable();
            let info = loops.get_mut(&h).unwrap();
            info.parent = parent;
            info.exits = exits;
        }
        Ok(Self {
            cfg,
            loops,
            innermost,
            budget: std::cell::Cell::new(4 * n + 64),
            direct_returns: false,
        })
    }

    fn map(&self, region: Option<usize>, t: usize) -> Result<Tgt, &'static str> {
        if let Some(h) = region {
            if t == h {
                return Ok(Tgt::Continue);
            }
            let exits = &self.loops[&h].exits;
            if let Some(i) = exits.iter().position(|&e| e == t) {
                return Ok(if exits.len() == 1 {
                    Tgt::Break
                } else {
                    Tgt::ExitTo(i as u32)
                });
            }
        }
        if self.direct_returns
            && matches!(self.cfg.blocks[t].term, Terminator::End)
            && self.cfg.blocks[t].insts.is_empty()
        {
            return Ok(Tgt::Return);
        }
        match self.innermost[t] {
            r if r == region => Ok(Tgt::Node(t)),
            Some(c) if c == t && self.loops[&c].parent == region => Ok(Tgt::Node(t)),
            _ => Err("branch into another region"),
        }
    }

    fn is_loop_node(&self, region: Option<usize>, b: usize) -> bool {
        region != Some(b) && self.loops.get(&b).is_some_and(|l| l.parent == region)
    }

    fn node_succs(&self, region: Option<usize>, b: usize) -> Result<Vec<Tgt>, &'static str> {
        if self.is_loop_node(region, b) {
            let exits = &self.loops[&b].exits;
            if exits.is_empty() {
                return Ok(vec![Tgt::Exit]);
            }
            return exits.iter().map(|&e| self.map(region, e)).collect();
        }
        match self.cfg.blocks[b].term {
            Terminator::End => Ok(vec![Tgt::Return]),
            _ => self
                .cfg
                .successors(b)
                .into_iter()
                .map(|t| self.map(region, t))
                .collect(),
        }
    }

    fn analyze(&self, region: Option<usize>, entry: usize) -> Result<Reach, &'static str> {
        let words = self.cfg.blocks.len().div_ceil(64);
        let mut post: Vec<usize> = Vec::new();
        let mut on_stack: HashSet<usize> = HashSet::from([entry]);
        let mut seen: HashSet<usize> = HashSet::from([entry]);
        let mut stack: Vec<(usize, Vec<Tgt>, usize)> = vec![(entry, self.node_succs(region, entry)?, 0)];
        while let Some(top) = stack.last_mut() {
            let b = top.0;
            if let Some(&t) = top.1.get(top.2) {
                top.2 += 1;
                if let Tgt::Node(s) = t {
                    if on_stack.contains(&s) {
                        return Err("cycle inside a region");
                    }
                    if seen.insert(s) {
                        on_stack.insert(s);
                        let ss = self.node_succs(region, s)?;
                        stack.push((s, ss, 0));
                    }
                }
            } else {
                post.push(b);
                on_stack.remove(&b);
                stack.pop();
            }
        }
        let mut reach: HashMap<usize, Vec<u64>> = HashMap::new();
        let mut topo: HashMap<usize, usize> = HashMap::new();
        let mut ipdom: HashMap<usize, Option<usize>> = HashMap::new();
        let mut depth: HashMap<usize, usize> = HashMap::new();
        let mut succs: HashMap<usize, Vec<Tgt>> = HashMap::new();
        let mut tails: HashSet<usize> = HashSet::new();
        for (i, &b) in post.iter().enumerate() {
            let ss = self.node_succs(region, b)?;
            let mut r = vec![0u64; words];
            r[b / 64] |= 1 << (b % 64);
            let mut acc: Option<Option<usize>> = None;
            for &t in &ss {
                let p = match t {
                    Tgt::Node(x) => {
                        for (w, y) in r.iter_mut().zip(&reach[&x]) {
                            *w |= y;
                        }
                        Some(x)
                    }
                    _ => None,
                };
                acc = Some(match acc {
                    None => p,
                    Some(q) => {
                        let d = |x: Option<usize>| x.map_or(0, |x| depth[&x]);
                        let (mut a, mut c) = (q, p);
                        while a != c {
                            if d(a) >= d(c) {
                                a = a.and_then(|x| ipdom[&x]);
                            } else {
                                c = c.and_then(|x| ipdom[&x]);
                            }
                        }
                        a
                    }
                });
            }
            let id = acc.unwrap_or(None);
            ipdom.insert(b, id);
            depth.insert(b, id.map_or(0, |x| depth[&x]) + 1);
            let tail = !self.is_loop_node(region, b)
                && match self.cfg.blocks[b].term {
                    Terminator::End => true,
                    Terminator::Jump(_) => matches!(ss.as_slice(), [Tgt::Node(x)] if tails.contains(x)),
                    _ => false,
                };
            if tail {
                tails.insert(b);
            }
            reach.insert(b, r);
            topo.insert(b, post.len() - i);
            succs.insert(b, ss);
        }
        Ok(Reach {
            reach,
            topo,
            ipdom,
            succs,
            tails,
        })
    }

    fn merge(&self, info: &Reach, at: usize, targets: &[Tgt], stop: Tgt) -> Option<usize> {
        if let Some(m) = info.ipdom[&at] {
            return Some(m);
        }
        let nodes: Vec<usize> = targets
            .iter()
            .filter_map(|t| match *t {
                Tgt::Node(x) => Some(x),
                _ => None,
            })
            .collect();
        let (&first, rest) = nodes.split_first()?;
        let limit = match stop {
            Tgt::Node(s) => info.topo[&s],
            _ => usize::MAX,
        };
        let bit = |set: &[u64], x: usize| set[x / 64] >> (x % 64) & 1 != 0;
        let mut candidates: Vec<usize> = Vec::new();
        for (w, &x) in info.reach[&first].iter().enumerate() {
            let mut common = rest.iter().fold(x, |acc, r| acc & info.reach[r][w]);
            while common != 0 {
                let c = w * 64 + common.trailing_zeros() as usize;
                common &= common - 1;
                if !info.tails.contains(&c) && info.topo[&c] <= limit {
                    candidates.push(c);
                }
            }
        }
        candidates.sort_by_key(|c| info.topo[c]);
        'next: for c in candidates {
            let after = &info.reach[&c];
            let mut seen: HashSet<usize> = HashSet::new();
            let mut work = nodes.clone();
            while let Some(x) = work.pop() {
                if x == c || info.tails.contains(&x) || !seen.insert(x) {
                    continue;
                }
                if bit(after, x) {
                    continue 'next;
                }
                for t in &info.succs[&x] {
                    if let Tgt::Node(y) = *t {
                        work.push(y);
                    }
                }
            }
            return Some(c);
        }
        None
    }

    fn top(&self) -> Result<Region, &'static str> {
        let info = self.analyze(None, 0)?;
        self.seq(None, &info, Tgt::Node(0), Tgt::Exit)
    }

    fn region(&self, h: usize) -> Result<Region, &'static str> {
        let info = self.analyze(Some(h), h)?;
        self.seq(Some(h), &info, Tgt::Node(h), Tgt::Exit)
    }

    fn seq(
        &self,
        region: Option<usize>,
        info: &Reach,
        mut cur: Tgt,
        stop: Tgt,
    ) -> Result<Region, &'static str> {
        let mut items = Vec::new();
        loop {
            if cur == stop {
                break;
            }
            let b = match cur {
                Tgt::Break => {
                    items.push(Region::Break);
                    break;
                }
                Tgt::Continue => {
                    items.push(Region::Continue);
                    break;
                }
                Tgt::Return => {
                    items.push(Region::Return);
                    break;
                }
                Tgt::ExitTo(i) => {
                    items.push(Region::Exit(i));
                    break;
                }
                Tgt::Exit => break,
                Tgt::Node(b) => b,
            };
            let left = self.budget.get();
            if left == 0 {
                return Err("too much duplication");
            }
            self.budget.set(left - 1);
            if self.is_loop_node(region, b) {
                items.push(Region::Loop(Box::new(self.region(b)?)));
                let targets = self.node_succs(region, b)?;
                match targets.as_slice() {
                    [Tgt::Exit] => break,
                    [one] => cur = *one,
                    _ => {
                        let joined = self.merge(info, b, &targets, stop);
                        let merge = joined.map_or(stop, Tgt::Node);
                        let arms = targets
                            .iter()
                            .map(|&t| self.seq(region, info, t, merge))
                            .collect::<Result<Vec<_>, _>>()?;
                        items.push(Region::Dispatch(arms));
                        if joined.is_none() {
                            break;
                        }
                        cur = merge;
                    }
                }
                continue;
            }
            match self.cfg.blocks[b].term {
                Terminator::End => {
                    items.push(Region::End(b));
                    break;
                }
                Terminator::Jump(t) => {
                    items.push(Region::Block(b));
                    cur = self.map(region, t)?;
                }
                Terminator::Branch {
                    cond_op,
                    taken,
                    not_taken,
                } => {
                    if taken == not_taken {
                        items.push(Region::Block(b));
                        cur = self.map(region, taken)?;
                        continue;
                    }
                    let then_t = self.map(region, taken)?;
                    let else_t = self.map(region, not_taken)?;
                    let joined = self.merge(info, b, &[then_t, else_t], stop);
                    let merge = joined.map_or(stop, Tgt::Node);
                    let then_body = self.seq(region, info, then_t, merge)?;
                    let else_body = if else_t == merge {
                        None
                    } else {
                        Some(Box::new(self.seq(region, info, else_t, merge)?))
                    };
                    items.push(Region::If {
                        header: b,
                        cond_op,
                        then_body: Box::new(then_body),
                        else_body,
                    });
                    if joined.is_none() {
                        break;
                    }
                    cur = merge;
                }
                Terminator::Call { .. } | Terminator::IndirectJump { .. } => {
                    return Err("call or indirect jump");
                }
            }
        }
        Ok(if items.len() == 1 {
            items.pop().unwrap()
        } else {
            Region::Seq(items)
        })
    }
}

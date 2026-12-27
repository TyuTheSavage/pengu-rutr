use std::collections::HashMap;
use std::ops::Range;

use super::super::execflow::{self, RegionPlan};
use super::super::ops::*;
use super::super::wave64;
use super::{BasicBlock, Effects, Encoding, Fields, Instruction, LoweringCtx, MaskStep, Operand, RegKey, Sgprs, SpirvError};
use crate::gfx10::Valu;
use crate::gfx10::effects::Spaces;
use crate::spirv::reduce::Act;

pub(super) struct Lanes {
    vgprs: [Option<u32>; 256],
    pub(super) vgpr_array: Option<u32>,
    bools: HashMap<u8, u32>,
    tree_key: Option<u32>,
    tree_near: Option<u32>,
    child_secondary: Option<u32>,
    child_root: Option<[u32; 5]>,
    raw_pixel: Option<u32>,
    scratch: Option<u32>,
}

impl Default for Lanes {
    fn default() -> Self {
        Self {
            vgprs: [None; 256],
            vgpr_array: None,
            bools: HashMap::new(),
            tree_key: None,
            tree_near: None,
            child_secondary: None,
            child_root: None,
            raw_pixel: None,
            scratch: None,
        }
    }
}

struct Steps<'s> {
    masks: Option<&'s [MaskStep]>,
    unmasked: Option<&'s [[u64; 4]]>,
    all: bool,
}

impl LoweringCtx<'_> {
    pub(in crate::spirv) fn outside_halves(&self) -> bool {
        self.half.is_none()
    }

    pub(in crate::spirv) fn set_half(&mut self, half: Option<u8>) {
        self.close_fused_group();
        if (self.half == Some(1)) != (half == Some(1)) {
            let own = if self.opts.vgprs == 0 { 256 } else { usize::from(self.opts.vgprs).min(256) };
            let other = &mut self.other_half;
            self.vgpr_vars[..own].swap_with_slice(&mut other.vgprs[..own]);
            std::mem::swap(&mut self.vgpr_array_var, &mut other.vgpr_array);
            std::mem::swap(&mut self.lane_bool_cache, &mut other.bools);
            std::mem::swap(&mut self.tree_key, &mut other.tree_key);
            std::mem::swap(&mut self.tree_near, &mut other.tree_near);
            std::mem::swap(&mut self.child_secondary, &mut other.child_secondary);
            std::mem::swap(&mut self.child_root, &mut other.child_root);
            std::mem::swap(&mut self.raw_pixel, &mut other.raw_pixel);
            std::mem::swap(&mut self.scratch_var, &mut other.scratch);
        }
        self.half = half;
    }

    pub(in crate::spirv) fn each_half(&mut self, mut body: impl FnMut(&mut Self)) {
        for half in 0..2 {
            self.set_half(Some(half));
            body(self);
        }
        self.set_half(None);
    }

    fn of_halves(&mut self, mut read: impl FnMut(&mut Self) -> u32) -> [u32; 2] {
        let mut out = [0; 2];
        for half in 0..2 {
            self.set_half(Some(half));
            out[usize::from(half)] = read(self);
        }
        self.set_half(None);
        out
    }

    fn misplace(&mut self, why: &'static str) {
        self.misplaced.get_or_insert((self.at, why));
    }

    pub(in crate::spirv) fn lane_half(&mut self) -> u32 {
        if self.half.is_none() {
            self.misplace("a lane outside its half");
        }
        u32::from(self.half.unwrap_or(0))
    }

    pub(super) fn vgpr_key(&mut self, reg: u8) -> RegKey {
        if !self.w64.folded {
            return RegKey::V(reg);
        }
        if self.lane_half() == 1 && !self.is_shared_vgpr(reg) { RegKey::Upper(reg) } else { RegKey::V(reg) }
    }

    pub(super) fn keeps_halves_apart(&self) -> Result<(), SpirvError> {
        if (self.w64.apart || self.w64.folded) && self.halves_met {
            return Err(SpirvError::HalvesMeet);
        }
        match self.misplaced {
            Some((at, why)) => Err(SpirvError::Lowering(format!("a folded wave has {why} at {at:#x}"))),
            None => Ok(()),
        }
    }

    pub(super) fn folded_index(&mut self, index: u32) -> u32 {
        let word = self.b.ty_u32();
        let half = self.lane_half();
        let wave = if self.w64.plan.max_waves <= 1 {
            index
        } else {
            let warp = self.b.const_u32(!31);
            let first = self.b.emit_res(OP_BITWISE_AND, word, &[index, warp]);
            self.b.emit_res(OP_I_ADD, word, &[index, first])
        };
        if half == 0 {
            return wave;
        }
        let lanes = self.b.const_u32(32);
        self.b.emit_res(OP_I_ADD, word, &[wave, lanes])
    }

    pub(super) fn half_ballot(&mut self, on: u32) -> u32 {
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_BALLOT);
        let ty = self.b.ty_uvec4();
        let scope = self.b.const_u32(SCOPE_SUBGROUP);
        let votes = self.b.emit_res(OP_GROUP_NON_UNIFORM_BALLOT, ty, &[scope, on]);
        let word = self.b.ty_u32();
        self.b.composite_extract(word, votes, 0)
    }

    pub(super) fn folded_dispatch_exec(&mut self) -> (u32, u32) {
        let word = self.b.ty_u32();
        let boolean = self.b.ty_bool();
        let [lo, hi] = self.of_halves(|ctx| {
            let yes = ctx.b.const_bool(true);
            let mut live = ctx.dispatch_threads_live().unwrap_or(yes);
            if super::super::whole_waves(ctx.opts).is_some() {
                let index = ctx.load_local_invocation_index();
                let threads = ctx.b.const_u32(ctx.group_lanes());
                let launched = ctx.b.emit_res(OP_U_LESS_THAN, boolean, &[index, threads]);
                live = ctx.b.emit_res(OP_LOGICAL_AND, boolean, &[live, launched]);
            }
            ctx.half_ballot(live)
        });
        if !self.cfg.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == Some("s_barrier")) {
            let any = self.b.emit_res(OP_BITWISE_OR, word, &[lo, hi]);
            let zero = self.b.const_u32(0);
            let any = self.b.emit_res(OP_I_NOT_EQUAL, boolean, &[any, zero]);
            self.return_where(any, false);
        }
        (lo, hi)
    }

    pub(in crate::spirv) fn write_mask_words(&mut self, code: u8, lo: u32, hi: u32) {
        if self.w64.folded && let Some(half) = self.half {
            let words = [lo, hi];
            self.writes_mask = true;
            self.write_sgpr(code.saturating_add(half), words[usize::from(half)]);
            self.writes_mask = false;
            if self.in_region && let Some(&(pred, ..)) = self.region_ballots.get(&words[usize::from(half ^ 1)]) {
                self.region_pending.insert(code.saturating_add(half ^ 1), (pred, half ^ 1, false, false));
            }
            return;
        }
        self.write_sgpr(code, lo);
        if self.wave64 {
            self.write_sgpr(code.saturating_add(1), hi);
        }
    }

    pub(super) fn write_uniform_mask(&mut self, code: u8, pred: u32) {
        let word = self.b.ty_u32();
        let boolean = self.b.ty_bool();
        let cached = self.cur_lane_bool_mode == super::LaneBoolMode::LocalOnly;
        if !cached {
            let zero = self.b.const_u32(0);
            let exec = [126, 127].map(|c| self.read_sgpr(c));
            let [lo, hi] = exec.map(|on| self.b.select(word, pred, on, zero));
            self.write_sgpr(code, lo);
            self.write_sgpr(code.saturating_add(1), hi);
        }
        if cached || self.lane_bool_pass_active {
            self.each_half(|ctx| {
                let on = ctx.exec_active();
                let eff = ctx.b.emit_res(OP_LOGICAL_AND, boolean, &[pred, on]);
                ctx.set_lane_bool(code & 0x7f, eff);
            });
        }
    }

    pub(super) fn forget_halves(&mut self, c: u8) {
        let bools = &mut self.other_half.bools;
        match self.half {
            Some(0) => {
                bools.remove(&c.wrapping_sub(1));
            }
            Some(_) => {
                bools.remove(&c);
            }
            None => {
                bools.remove(&c);
                bools.remove(&c.wrapping_sub(1));
            }
        }
        if self.half.is_some() && !self.writes_mask {
            self.misplace("a scalar written by one lane");
        }
    }

    pub(in crate::spirv) fn lane_bool_halves(
        &mut self,
        keep: bool,
        dst: u8,
        mut op: impl FnMut(&mut Self) -> Result<u32, SpirvError>,
    ) -> Result<[u32; 2], SpirvError> {
        let mut out = [0; 2];
        for half in 0..2 {
            self.set_half(Some(half));
            let res = op(self);
            if keep && let Ok(res) = res {
                self.set_lane_bool(dst, res);
            }
            match res {
                Ok(res) => out[usize::from(half)] = res,
                Err(why) => {
                    self.set_half(None);
                    return Err(why);
                }
            }
        }
        self.set_half(None);
        Ok(out)
    }

    pub(in crate::spirv) fn keep_lane_bools(&mut self, dst: u8, values: [u32; 2]) {
        self.lane_bool_cache.insert(dst, values[0]);
        self.other_half.bools.insert(dst, values[1]);
    }

    pub(in crate::spirv) fn lower_folded_block(&mut self, blk: &BasicBlock, span: Range<usize>) -> Result<(), SpirvError> {
        let insts = blk.insts.as_slice();
        let mut state = self.exec_in.get(blk.id).cloned();
        let reductions = crate::spirv::reduce::plan(insts, true);
        let unmasked = self.compute_block_unmasked_vgprs(blk, insts, state.as_ref(), &reductions);
        let masks = if span.len() == insts.len() { self.compute_block_sgpr_mask_uses(blk, insts) } else { None };
        let mut steps = Steps { masks: masks.as_deref(), unmasked: unmasked.as_deref(), all: false };
        self.lane_bool_cache.clear();
        self.other_half.bools.clear();
        self.lane_bool_pass_active = steps.masks.is_some();
        self.set_inst_modes(None);
        self.reductions.clear();
        let entry = self.w64.lds_in.get(blk.id).copied();
        let rewrites = self.w64.lds_rewrites.clone();
        let mut fences = wave64::lds_transitions(insts, true, entry, &rewrites).skip_while(|&at| at < span.start);
        let mut fence = fences.next().unwrap_or(insts.len());
        if let Some(state) = &mut state {
            for inst in &insts[..span.start] {
                state.step(inst, true, false);
            }
        }
        let mut i = span.start;
        while i < span.end {
            if i == fence {
                let scope = self.b.const_u32(SCOPE_SUBGROUP);
                let order = self.b.const_u32(MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_WORKGROUP_MEMORY);
                self.b.emit(OP_CONTROL_BARRIER, &[scope, scope, order]);
                fence = fences.next().unwrap_or(insts.len());
            }
            self.exec_nonempty = state.as_ref().is_some_and(|s| s.exec_nonempty());
            steps.all = !self.cfg.modifies_exec || state.as_ref().is_some_and(|s| s.exec == execflow::ALL);
            let run = self.folded_run(&insts[..fence.min(span.end)], i)
                .filter(|run| !(i..run.end).any(|k| reductions.contains_key(&k)));
            let end = if let Some(mut run) = run {
                for h in std::mem::take(&mut run.hoisted) {
                    self.lower_folded_inst(insts, h, &steps, None)?;
                }
                for half in 0..2 {
                    self.set_half(Some(half));
                    let done = self.lower_folded_lanes(insts, &run, &steps);
                    self.set_half(None);
                    done?;
                }
                run.end
            } else {
                self.lower_folded_inst(insts, i, &steps, reductions.get(&i).copied())?;
                i + 1
            };
            if let Some(state) = &mut state {
                for inst in &insts[i..end] {
                    state.step(inst, true, false);
                }
            }
            i = end;
        }
        self.exec_nonempty = false;
        self.lane_bool_cache.clear();
        self.other_half.bools.clear();
        self.lane_bool_pass_active = false;
        self.set_inst_modes(None);
        Ok(())
    }

    fn folded_run(&self, insts: &[Instruction], start: usize) -> Option<RegionPlan> {
        let mut plan = execflow::plan_region(insts, start, true, self.quads, false, true, true)?;
        let (mut read, mut written) = (Sgprs::NONE, Sgprs::NONE);
        let mut keep = 0;
        let (mut loads, mut stores, mut shared, mut pending) = (false, false, false, false);
        let mut last = start;
        for &k in &plan.region {
            if pending && insts[last..k].iter().any(|i| i.name() == Some("s_waitcnt")) {
                break;
            }
            last = k;
            let e = Effects::of(&insts[k], &insts[k].fields(true), true);
            read = read.or(data_words(&e));
            written = written.or(e.sgpr.write);
            let load = e.memory.read.has(Spaces::GLOBAL);
            let store = e.memory.write.has(Spaces::GLOBAL);
            let share = e.memory.write.has(Spaces::LDS);
            if read.overlaps(written) || self.touches_shared(&e) || load && stores || store && loads || share && shared {
                break;
            }
            loads |= load;
            stores |= store;
            shared |= share;
            pending |= load || e.memory.read.has(Spaces::LDS);
            keep += 1;
        }
        plan.region.truncate(keep);
        let last = *plan.region.last()?;
        plan.end = last + 1;
        plan.hoisted.retain(|&h| h < last);
        Some(plan)
    }

    fn touches_shared(&self, e: &Effects) -> bool {
        self.opts.vgprs != 0
            && (usize::from(self.opts.vgprs)..256).any(|r| e.vgpr.read.has(r) || e.vgpr.write.has(r) || e.vgpr.cross.has(r))
    }

    fn lower_folded_lanes(&mut self, insts: &[Instruction], run: &RegionPlan, steps: &Steps<'_>) -> Result<(), SpirvError> {
        if !steps.all && let Some(saved) = self.branchless_lane_region_saved_vgprs(insts, run, steps.unmasked) {
            let active = (!saved.is_empty()).then(|| self.exec_active());
            let kept: Vec<(u8, u32)> = saved.into_iter().map(|reg| (reg, self.read_vgpr(reg))).collect();
            self.unmasked_vgprs = Some([!0; 4]);
            let mut done = Ok(());
            for &k in &run.region {
                self.fused_grouping = true;
                self.set_inst_modes(steps.masks.map(|m| &m[k]));
                done = self.lower_inst(&insts[k]);
                if done.is_err() {
                    break;
                }
            }
            self.set_inst_modes(None);
            self.fused_grouping = false;
            self.close_fused_group();
            self.unmasked_vgprs = None;
            if let Some(active) = active {
                let word = self.b.ty_u32();
                for (reg, old) in kept {
                    let new = self.read_vgpr(reg);
                    if new != old {
                        let merged = self.b.select(word, active, new, old);
                        self.write_vgpr_raw(reg, merged);
                    }
                }
            }
            return done;
        }
        self.unmasked_vgprs = None;
        self.exec_all = steps.all;
        let done = self.lower_region_divergent(insts, run, steps.masks);
        self.exec_all = false;
        done
    }

    fn lower_folded_inst(
        &mut self,
        insts: &[Instruction],
        k: usize,
        steps: &Steps<'_>,
        act: Option<Act>,
    ) -> Result<(), SpirvError> {
        let inst = &insts[k];
        let fields = inst.fields(true);
        self.at = inst.offset as u32;
        self.exec_all = steps.all;
        self.unmasked_vgprs = if steps.all { None } else { steps.unmasked.map(|t| t[k]) };
        self.set_inst_modes(steps.masks.map(|m| &m[k]));
        let done = if act.is_some() {
            self.lower_with_reductions(inst, act)
        } else if self.runs_once(inst, &fields) {
            self.lower_inst(inst)
        } else {
            let e = Effects::of(inst, &fields, true);
            let clash: Vec<usize> = data_words(&e).and(e.sgpr.write).regs().filter(|c| c % 2 == 0).collect();
            let old: Vec<u32> = clash.iter().map(|&c| self.read_sgpr(c as u8)).collect();
            self.set_half(Some(0));
            let mut done = self.lower_inst(inst);
            let new: Vec<u32> = clash.iter().map(|&c| self.read_sgpr(c as u8)).collect();
            for (&c, &old) in clash.iter().zip(&old) {
                self.cache.insert(RegKey::S(c as u8), old);
            }
            if done.is_ok() {
                self.set_half(Some(1));
                done = self.lower_inst(inst);
            }
            self.set_half(None);
            for (&c, &new) in clash.iter().zip(&new) {
                self.cache.insert(RegKey::S(c as u8), new);
            }
            done
        };
        self.set_inst_modes(None);
        self.exec_all = false;
        self.unmasked_vgprs = None;
        done
    }

    fn runs_once(&self, inst: &Instruction, fields: &Fields) -> bool {
        let name = inst.name().unwrap_or("");
        match fields {
            Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. } => true,
            Fields::Valu(v) => match name {
                "v_readfirstlane_b32" | "v_readlane_b32" => true,
                "v_writelane_b32" => self.pure_lane(v.dst.as_ref(), v),
                _ => wave64::is_scalar_uniform_vcmp(fields, name),
            },
            _ => matches!(name, "ds_append" | "ds_consume") || inst.encoding == Encoding::Sopp,
        }
    }

    fn pure_lane(&self, reg: Option<&Operand>, v: &Valu) -> bool {
        matches!(reg, Some(Operand::Vector { reg, .. }) if self.lane_regs.get(reg).is_some_and(|r| r.pure))
            && v.src.get(1).is_some_and(|lane| execflow::const_lane(lane, true).is_some())
    }

    pub(in crate::spirv) fn reads_pure_lane(&self, v: &Valu) -> bool {
        self.pure_lane(v.src.first(), v)
    }

    pub(in crate::spirv) fn folded_first_lane(&mut self, offset: usize, v: &Valu) {
        let Some(Operand::Scalar { code, .. }) = v.dst else { return };
        let word = self.b.ty_u32();
        let boolean = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let [lower, upper] = self.of_halves(|ctx| ctx.read_op_u32(&v.src[0]));
        let same = self.w64.uniform_inputs.contains(&offset) || self.w64.uniform_readfirstlanes.contains(&offset);
        let (value, lane) = if same || self.exec_all {
            (lower, zero)
        } else {
            let [lo, hi] = [126, 127].map(|c| self.read_sgpr(c));
            let none = self.b.emit_res(OP_I_EQUAL, boolean, &[lo, zero]);
            let mask = self.b.select(word, none, hi, lo);
            let first = self.b.glsl(word, GLSL_FIND_I_LSB, &[mask]);
            if self.exec_nonempty {
                (self.b.select(word, none, upper, lower), first)
            } else {
                let some = self.b.emit_res(OP_I_NOT_EQUAL, boolean, &[hi, zero]);
                let above = self.b.emit_res(OP_LOGICAL_AND, boolean, &[none, some]);
                let any = self.b.emit_res(OP_I_NOT_EQUAL, boolean, &[mask, zero]);
                (self.b.select(word, above, upper, lower), self.b.select(word, any, first, zero))
            }
        };
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_BALLOT);
        let scope = self.b.const_u32(SCOPE_SUBGROUP);
        if self.opts.target.partial_hw_f32_flush && !self.exec_all {
            self.b.emit(OP_CONTROL_BARRIER, &[scope, scope, zero]);
        }
        let read = self.b.emit_res(OP_GROUP_NON_UNIFORM_BROADCAST, word, &[scope, value, lane]);
        self.write_sgpr(code, read);
    }

    pub(in crate::spirv) fn folded_read_lane(&mut self, v: &Valu) {
        let Some(Operand::Scalar { code, .. }) = v.dst else { return };
        let word = self.b.ty_u32();
        let boolean = self.b.ty_bool();
        let halves = self.of_halves(|ctx| ctx.read_op_u32(&v.src[0]));
        let read = if let Some(lane) = execflow::const_lane(&v.src[1], true) {
            let at = self.b.const_u32(u32::from(lane & 31));
            let read = self.safe_subgroup_shuffle(halves[usize::from(lane >> 5)], at);
            match v.src[0] {
                Operand::Vector { reg, .. } if self.lane_regs.contains_key(&reg) => {
                    let slot = self.lane_slot(reg, lane);
                    let live = self.lane_live_bit(lane);
                    let saved = self.b.load(word, slot);
                    self.b.select(word, live, read, saved)
                }
                _ => read,
            }
        } else {
            let lane = self.read_op_u32(&v.src[1]);
            let lane = self.bit_index(lane, true);
            let half = self.b.const_u32(32);
            let last = self.b.const_u32(31);
            let above = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, boolean, &[lane, half]);
            let value = self.b.select(word, above, halves[1], halves[0]);
            let at = self.b.emit_res(OP_BITWISE_AND, word, &[lane, last]);
            self.safe_subgroup_shuffle(value, at)
        };
        self.write_sgpr(code, read);
    }

    pub(in crate::spirv) fn folded_append(&mut self, append: bool, at: u32, dst: Option<Operand>) {
        let word = self.b.ty_u32();
        let boolean = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let [lo, hi] = [126, 127].map(|c| self.read_sgpr(c));
        let on = self.b.emit_res(OP_BITWISE_OR, word, &[lo, hi]);
        let on = self.b.emit_res(OP_I_NOT_EQUAL, boolean, &[on, zero]);
        let [lo, hi] = [lo, hi].map(|mask| self.b.emit_res(OP_BIT_COUNT, word, &[mask]));
        let lanes = self.b.emit_res(OP_I_ADD, word, &[lo, hi]);
        let at = self.b.const_u32(at);
        let result = self.b.temp_var(word, zero);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_BALLOT);
        let scope = self.b.const_u32(SCOPE_SUBGROUP);
        let group = self.b.const_u32(SCOPE_WORKGROUP);
        let order = self.b.const_u32(MEM_SEM_NONE);
        let op = if append { OP_ATOMIC_I_ADD } else { OP_ATOMIC_I_SUB };
        self.if_then(on, |ctx| {
            let elected = ctx.b.emit_res(OP_GROUP_NON_UNIFORM_ELECT, boolean, &[scope]);
            ctx.if_then(elected, |ctx| {
                let old = ctx.lds_access(at, |ctx, ptr| ctx.b.emit_res(op, word, &[ptr, group, order, lanes]));
                ctx.b.store(result, old);
            });
            let mine = ctx.b.load(word, result);
            let first = ctx.b.emit_res(OP_GROUP_NON_UNIFORM_BROADCAST_FIRST, word, &[scope, mine]);
            ctx.b.store(result, first);
        });
        self.invalidate_cache();
        if let Some(Operand::Vector { reg, .. }) = dst {
            let value = self.b.load(word, result);
            self.each_half(|ctx| ctx.write_vgpr(reg, value));
        }
    }
}

fn data_words(e: &Effects) -> Sgprs {
    let mask = if e.lanes.mask.is_some_and(|c| c % 2 == 0) { e.lanes.mask_only } else { Sgprs::NONE };
    e.sgpr.read.minus(mask)
}

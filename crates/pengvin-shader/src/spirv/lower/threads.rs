use std::collections::HashSet;

use super::{Instruction, LoweringCtx, RegKey, Region, SpirvError, collect_region_blocks, single_entry_block};
use crate::gfx10::effects::{self, Vgprs};
use crate::spirv::cfg::Terminator;
use crate::spirv::execflow::RegionPlan;

pub(super) struct ThreadLoop {
    head: Option<usize>,
    body: HashSet<usize>,
    touched: Vgprs,
    masks: Vec<usize>,
    exits: Vec<usize>,
}

impl LoweringCtx<'_> {
    fn touched(&self, blocks: &[usize]) -> Vgprs {
        let mut set = Vgprs::NONE;
        for inst in blocks.iter().flat_map(|&b| &self.cfg.blocks[b].insts) {
            set.union_with(effects::vgprs(&inst.fields(self.wave64), inst.name().unwrap_or("")).write);
        }
        set
    }

    fn dead_towards(&self, from: &[usize], leads: impl Fn(usize) -> bool) -> Vgprs {
        let Some(threads) = &self.thread_masks else { return Vgprs::NONE };
        let mut dead: Option<Vgprs> = None;
        for &p in from {
            for s in self.cfg.successors(p).into_iter().filter(|&s| leads(s)) {
                let edge = threads.dead(p, s);
                dead = Some(dead.map_or(edge, |set| set.and(edge)));
            }
        }
        dead.unwrap_or_default()
    }

    fn dead_ahead(&self) -> Vgprs {
        self.follow.map_or(Vgprs::NONE, |next| self.dead_towards(&self.here, |s| s == next))
    }

    pub(super) fn drop_vgprs(&mut self, set: Vgprs) {
        for reg in set.regs() {
            if self.is_shared_vgpr(reg) || self.lane_regs.contains_key(&reg) {
                continue;
            }
            let word = self.b.ty_u32();
            let nothing = self.b.undef(word);
            self.write_vgpr_raw(reg, nothing);
        }
    }

    pub(super) fn idle_vgprs(&self, insts: &[Instruction], plan: &RegionPlan) -> Vgprs {
        let mut idle = Vgprs::NONE;
        let Some(threads) = &self.thread_masks else { return idle };
        for inst in plan.region.iter().map(|&r| &insts[r]) {
            let written = effects::vgprs(&inst.fields(self.wave64), inst.name().unwrap_or("")).write;
            idle = idle.minus(written).or(written.and(threads.unmasked(inst.offset)));
        }
        idle
    }

    pub(super) fn skipped_lanes(&self, header: usize, arm: &Region) -> Vgprs {
        let mut blocks = Vec::new();
        collect_region_blocks(arm, &mut blocks);
        let next = self.cfg.successors(header).into_iter().find(|s| Some(*s) != single_entry_block(arm));
        self.dead_towards(&[header], |s| Some(s) == next).and(self.touched(&blocks))
    }

    fn touched_masks(&self, blocks: &[usize]) -> Vec<usize> {
        let Some(views) = &self.mask_views else { return Vec::new() };
        let mut list: Vec<usize> = blocks
            .iter()
            .flat_map(|&b| (0..self.cfg.blocks[b].insts.len()).flat_map(move |at| views.written(b, at)))
            .copied()
            .collect();
        list.sort_unstable();
        list.dedup();
        list
    }

    fn drop_masks(&mut self, touched: &[usize], from: &[usize], leads: impl Fn(usize) -> bool) {
        let Some(threads) = self.thread_masks.clone().filter(|_| self.lane_masks()) else { return };
        let mut edges = Vec::new();
        for &p in from {
            edges.extend(self.cfg.successors(p).into_iter().filter(|&s| leads(s)).map(|s| (p, s)));
        }
        if edges.is_empty() {
            return;
        }
        for &base in touched {
            if base != 126 && base != 127 && edges.iter().all(|&(p, s)| threads.idle_masks(p, s).contains(&base)) {
                let flag = self.b.ty_bool();
                let nothing = self.b.undef(flag);
                self.write_base(base, nothing);
            }
        }
    }

    pub(super) fn lower_threads_if(
        &mut self,
        header: usize,
        cond: u32,
        then_body: &Region,
        else_body: Option<&Region>,
    ) -> Result<bool, SpirvError> {
        let mut blocks = Vec::new();
        collect_region_blocks(then_body, &mut blocks);
        if let Some(body) = else_body {
            collect_region_blocks(body, &mut blocks);
        }
        let touched = self.touched(&blocks);
        let masks = self.touched_masks(&blocks);
        let next = self.follow;
        let start = vec![header];
        self.here.clone_from(&start);
        let split = self.split_here();
        let mut fixes = Vec::new();
        let mut exit_arm = 2;
        let mut going = 0;
        if let Some(split) = &split {
            let threads = self.thread_masks.clone();
            let idle = threads.as_ref().map_or(&[][..], |t| t.idle_masks(header, split.exit));
            fixes = split.fixes.iter().filter(|f| !idle.contains(&f.0)).copied().collect();
            exit_arm = usize::from(!matches!(self.cfg.blocks[header].term, Terminator::Branch { taken, .. } if taken == split.exit));
            if !fixes.is_empty() {
                let bit = self.split_test(split);
                going = self.some_lane(bit);
            }
        }
        let skipped = self.dead_ahead().and(touched) != Vgprs::NONE;
        let empty = |ctx: &Self, k: usize, body: Option<&Region>| {
            !skipped && (exit_arm != k || fixes.is_empty()) && body.is_none_or(|r| ctx.region_is_empty(r))
        };
        let then_empty = empty(self, 0, Some(then_body));
        let else_empty = empty(self, 1, else_body);
        let mut ends = Vec::new();
        let then_ends = std::cell::RefCell::new(None);
        let arm = |ctx: &mut Self, k: usize, body: Option<&Region>| -> Result<Option<Vec<usize>>, SpirvError> {
            ctx.follow = next;
            ctx.here = vec![header];
            if let Some(split) = &split
                && split.test < 128
            {
                let value = ctx.b.const_bool(exit_arm != k);
                ctx.cache.insert(RegKey::M(split.test as u8), value);
            }
            if exit_arm == k {
                ctx.fix_masks(&fixes, going);
            }
            if let Some(body) = body
                && ctx.lower_region(body)?
            {
                return Ok(None);
            }
            ctx.follow = next;
            let dead = ctx.dead_ahead().and(touched);
            ctx.drop_vgprs(dead);
            let here = std::mem::take(&mut ctx.here);
            if let Some(next) = next {
                ctx.drop_masks(&masks, &here, |s| s == next);
            }
            Ok(Some(here))
        };
        let mut else_ends = None;
        let ended = self.lower_if_arms(
            cond,
            then_empty,
            else_empty,
            |ctx| {
                let end = arm(ctx, 0, Some(then_body))?;
                let ended = end.is_none();
                *then_ends.borrow_mut() = end;
                Ok(ended)
            },
            |ctx| {
                else_ends = arm(ctx, 1, else_body)?;
                Ok(else_ends.is_none())
            },
        )?;
        for (empty, end) in [(then_empty, then_ends.into_inner()), (else_empty, else_ends)] {
            ends.extend(if empty { start.clone() } else { end.unwrap_or_default() });
        }
        self.here = ends;
        self.follow = next;
        Ok(ended)
    }

    pub(super) fn enter_thread_loop(&mut self, body: &Region) {
        if self.thread_masks.is_none() {
            return;
        }
        let mut blocks = Vec::new();
        collect_region_blocks(body, &mut blocks);
        let head = single_entry_block(body);
        let touched = self.touched(&blocks);
        let dead = self.dead_towards(&self.here, |s| Some(s) == head).and(touched);
        self.drop_vgprs(dead);
        let masks = self.touched_masks(&blocks);
        let here = self.here.clone();
        self.drop_masks(&masks, &here, |s| Some(s) == head);
        self.thread_loops.push(ThreadLoop { head, body: blocks.into_iter().collect(), touched, masks, exits: Vec::new() });
    }

    pub(super) fn leave_thread_loop(&mut self) {
        if let Some(inner) = self.thread_loops.pop() {
            self.here = inner.exits;
        }
    }

    pub(super) fn repeat_thread_loop(&mut self) {
        let Some(top) = self.thread_loops.last() else { return };
        let dead = self.dead_towards(&self.here, |s| Some(s) == top.head).and(top.touched);
        let (head, masks, here) = (top.head, top.masks.clone(), self.here.clone());
        self.drop_vgprs(dead);
        self.drop_masks(&masks, &here, |s| Some(s) == head);
    }

    pub(super) fn exit_thread_loop(&mut self) {
        let Some(top) = self.thread_loops.last() else { return };
        let dead = self.dead_towards(&self.here, |s| !top.body.contains(&s)).and(top.touched);
        let (body, masks) = (top.body.clone(), top.masks.clone());
        let here = std::mem::take(&mut self.here);
        self.drop_vgprs(dead);
        self.drop_masks(&masks, &here, |s| !body.contains(&s));
        if let Some(top) = self.thread_loops.last_mut() {
            top.exits.extend(here);
        }
    }
}

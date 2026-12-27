use super::lane_path::guarded_arm;
use super::{BasicBlock, Cond, Effects, Encoding, Fields, LoweringCtx, Operand, Region, Sgprs, SpirvError};
use crate::gfx10::effects::Vgprs;
use crate::spirv::cfg::LiveScalars;
use std::collections::{HashMap, HashSet};

use crate::ir::predicates::{Bit, Predicates};

pub(super) type Active = HashSet<(usize, usize)>;

#[derive(Clone, Default)]
struct State {
    values: HashMap<u8, Bit>,
    writes: Sgprs,
    scc: bool,
}

struct Domain<'a> {
    blocks: &'a [BasicBlock],
    wide: bool,
    entry: Bit,
    bits: Predicates,
    active: Active,
    fuel: usize,
}

impl Domain<'_> {
    fn read(&mut self, state: &mut State, op: Operand) -> Option<Bit> {
        match op {
            Operand::Scalar { code, dwords } if dwords == 1 + u8::from(self.wide) && code < 128 => {
                if let Some(&bit) = state.values.get(&code) {
                    return Some(bit);
                }
                let bit = self.bits.atom()?;
                state.values.insert(code, bit);
                Some(bit)
            }
            Operand::Const(128) | Operand::Literal(0) => Some(0),
            Operand::Const(193) => Some(1),
            Operand::Literal(u32::MAX) if !self.wide => Some(1),
            _ => self.bits.atom(),
        }
    }

    fn block(&mut self, state: &mut State, id: usize) -> Option<()> {
        let block = &self.blocks[id];
        self.fuel = self.fuel.checked_sub(block.insts.len() + 1)?;
        for inst in &block.insts {
            let name = inst.name()?;
            let fields = inst.fields(self.wide);
            let e = Effects::of(inst, &fields, self.wide);
            if e.lanes.cross || e.lanes.quad || e.vgpr.relative || e.fence.barrier || e.fence.cache
                || e.fence.mode || e.fence.message || name.starts_with("s_movrel")
                || name.starts_with("s_set_gpr_idx") || name.starts_with("s_wqm")
                || name.starts_with("v_mbcnt") || matches!(inst.encoding, Encoding::Exp | Encoding::Ds)
                || !e.exec.masked && e.memory.write.any()
            {
                return None;
            }
            let mask = state.values[&126];
            if e.exec.masked {
                if self.bits.and(mask, self.entry ^ 1)? != 0 {
                    return None;
                }
                if mask == self.entry {
                    self.active.insert((id, inst.offset));
                }
            }
            if !e.sgpr.write.any() && !e.exec.write {
                state.scc |= e.scc.write;
                continue;
            }
            state.scc |= e.scc.write;
            let writes = if e.exec.write { e.sgpr.write.or(e.exec.regs) } else { e.sgpr.write };
            let mut assigned = None;
            let mut next = None;
            if let Fields::Sop { dst: Some(Operand::Scalar { code, .. }), ref src, .. } = fields
                && name.ends_with(if self.wide { "_b64" } else { "_b32" })
                && (super::classify_salu_bool(name, self.wide).is_some()
                    || name.contains("_saveexec_") || name.contains("_wrexec_"))
            {
                let a = self.read(state, *src.first()?)?;
                let b = if src.len() > 1 { self.read(state, src[1])? } else { mask };
                let result = self.bits.logic(name.split('_').nth(1)?, a, b)?;
                let saves = name.contains("_saveexec_");
                if saves || name.contains("_wrexec_") || code == 126 {
                    next = Some(result);
                }
                if code < 107 {
                    assigned = Some((code, if saves { mask } else { result }));
                }
            } else if name.starts_with("v_cmp") {
                let compare = self.bits.atom()?;
                let result = self.bits.and(mask, compare)?;
                if e.exec.write {
                    next = Some(result);
                } else if let Fields::Valu(ref v) = fields
                    && let Some(Operand::Scalar { code, .. }) = v.dst
                    && code < 107
                {
                    assigned = Some((code, result));
                }
            }
            state.writes = state.writes.or(writes);
            state.values.retain(|&code, _| !writes.touches(code as usize, 1 + usize::from(self.wide)));
            if let Some((code, bit)) = assigned {
                state.values.insert(code, bit);
            }
            if e.exec.write {
                state.values.insert(126, next?);
            }
        }
        Some(())
    }

    fn walk(&mut self, state: &mut State, region: &Region) -> Option<()> {
        match region {
            Region::Block(id) => self.block(state, *id),
            Region::Seq(items) => items.iter().try_for_each(|part| self.walk(state, part)),
            Region::If { header, cond_op: Cond::Op(_), then_body, else_body } => {
                self.block(state, *header)?;
                let mut other = state.clone();
                self.walk(state, then_body)?;
                if let Some(body) = else_body {
                    self.walk(&mut other, body)?;
                }
                state.scc |= other.scc;
                state.writes = state.writes.or(other.writes);
                let side = self.bits.atom()?;
                state.values.retain(|code, _| other.values.contains_key(code));
                for (code, bit) in &mut state.values {
                    let right = other.values[code];
                    if *bit != right {
                        *bit = self.bits.merge(side, *bit, right)?;
                    }
                }
                Some(())
            }
            _ => None,
        }
    }

    fn prove(mut self, body: &Region, live: LiveScalars) -> Option<Active> {
        let mut state = State::default();
        state.values.insert(126, self.entry);
        self.walk(&mut state, body)?;
        let mut changed = state.writes;
        if state.values.get(&126) == Some(&self.entry) {
            changed = changed.minus(Sgprs::pair(126, self.wide));
        }
        if changed.overlaps(live.regs) || state.scc && live.scc {
            return None;
        }
        Some(self.active)
    }
}

impl LoweringCtx<'_> {
    pub(crate) fn warp_candidates(&mut self, root: &Region) -> Vec<(usize, Vec<usize>)> {
        let mut todo = vec![root];
        let mut scopes = Vec::new();
        while let Some(part) = todo.pop() {
            match part {
                Region::If { header, then_body, else_body, .. } => {
                    todo.push(then_body);
                    todo.extend(else_body.as_deref());
                    if let Some((arm, _)) = self.prove_arm(*header, then_body, else_body.as_deref()) {
                        let mut votes = Vec::new();
                        let mut work = vec![arm];
                        while let Some(inner) = work.pop() {
                            let id = match inner {
                                Region::Block(b) => *b,
                                Region::Seq(items) => {
                                    work.extend(items);
                                    continue;
                                }
                                Region::If { header, then_body, else_body, .. } => {
                                    work.push(then_body);
                                    work.extend(else_body.as_deref());
                                    *header
                                }
                                _ => unreachable!(),
                            };
                            votes.extend(self.cfg.blocks[id].insts.iter().filter_map(|inst| {
                                crate::spirv::wave64::is_ballot_producer(inst.name()?).then_some(inst.offset)
                            }));
                        }
                        self.w64.guards.insert(*header);
                        scopes.push((*header, votes));
                    }
                }
                Region::Loop(body) => todo.push(body),
                Region::Seq(parts) | Region::Dispatch(parts) => todo.extend(parts),
                _ => {}
            }
        }
        scopes
    }

    pub(crate) fn lane_domain<'a>(
        &self,
        header: usize,
        then_body: &'a Region,
        else_body: Option<&'a Region>,
    ) -> Option<(&'a Region, Active)> {
        if !self.b.project_masks || self.w64.folded || self.w64.active() && !self.w64.guards.contains(&header) || self.cfg.uses_dynamic_vgprs
            || self.lane_gate.is_some() || self.in_region || self.coherent || self.opts.variants.is_some()
            || self.wave64 && self.opts.vgprs != 0 && self.cfg.max_vgpr > self.opts.vgprs
        {
            return None;
        }
        self.prove_arm(header, then_body, else_body)
    }

    /// The rays of an arm are not among its instructions.
    fn traces_or_merges(&self, body: &Region) -> bool {
        match body {
            Region::Block(b) | Region::End(b) => self.rq.is_query_header(*b) || self.rq.merged_by_block.contains_key(b),
            Region::Seq(items) | Region::Dispatch(items) => items.iter().any(|r| self.traces_or_merges(r)),
            Region::If { header, then_body, else_body, .. } => {
                self.traces_or_merges(&Region::Block(*header))
                    || self.traces_or_merges(then_body)
                    || else_body.as_deref().is_some_and(|r| self.traces_or_merges(r))
            }
            Region::Loop(body) => self.traces_or_merges(body),
            Region::Break | Region::Continue | Region::Return | Region::Exit(_) => false,
        }
    }

    fn prove_arm<'a>(
        &self,
        header: usize,
        then_body: &'a Region,
        else_body: Option<&'a Region>,
    ) -> Option<(&'a Region, Active)> {
        let (exit, body) = guarded_arm(&self.cfg.blocks[header], then_body, else_body)?;
        if self.rq.is_active() && self.traces_or_merges(body) {
            return None;
        }
        let live = *self.sgpr_live_in.get(exit)?;
        let mut bits = Predicates::default();
        let entry = bits.atom()?;
        let proof = Domain {
            blocks: &self.cfg.blocks,
            wide: self.wave64,
            entry,
            bits,
            active: Active::new(),
            fuel: 4096,
        };
        Some((body, proof.prove(body, live)?))
    }

    pub(crate) fn emit_lanes(&mut self, body: &Region, active: Active, idle: Vgprs) -> Result<bool, SpirvError> {
        let participating = self.exec_active();
        let first = self.b.alloc_id();
        let join = self.b.alloc_id();
        let skip = if idle == Vgprs::NONE { join } else { self.b.alloc_id() };
        let saved = self.cache.clone();
        self.b.selection_merge_lanes(join);
        self.b.branch_cond(participating, first, skip);
        if skip != join {
            self.b.label(skip);
            self.enter_dom_arm(Some(&saved));
            self.drop_vgprs(idle);
            self.b.branch(join);
            self.pop_written_track();
        }
        self.b.label(first);
        self.enter_dom_arm(Some(&saved));
        self.lane_domains.push(active);
        let ended = self.lower_region(body)?;
        self.lane_domains.pop();
        if !ended {
            self.b.branch(join);
        }
        self.b.label(join);
        let written = self.pop_written_track();
        self.leave_dom(Some(saved), Some(written));
        Ok(false)
    }
}

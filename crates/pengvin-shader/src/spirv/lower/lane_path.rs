use super::{BasicBlock, Cond, Effects, Fields, LoweringCtx, Region, Sgprs, SpirvError};
use crate::spirv::cfg::Terminator;
use crate::spirv::execflow::empty_on_zero;

pub(super) fn guarded_arm<'a>(
    block: &BasicBlock,
    then_body: &'a Region,
    else_body: Option<&'a Region>,
) -> Option<(usize, &'a Region)> {
    let Terminator::Branch {
        cond_op,
        taken,
        not_taken,
    } = block.term
    else {
        return None;
    };
    match cond_op {
        Cond::Op("s_cbranch_execz") if matches!(then_body, Region::Seq(seq) if seq.is_empty()) => {
            Some((taken, else_body?))
        }
        Cond::Op("s_cbranch_execnz") if else_body.is_none() => Some((not_taken, then_body)),
        _ => None,
    }
}

impl LoweringCtx<'_> {
    pub(super) fn lane_path(
        &self,
        header: usize,
        then_body: &Region,
        else_body: Option<&Region>,
    ) -> Option<Vec<usize>> {
        if self.wave64 || !self.b.project_masks || self.cfg.uses_dynamic_vgprs || self.lane_gate.is_some() || self.rq.is_active() {
            return None;
        }
        let (exit, mut arm) = guarded_arm(&self.cfg.blocks[header], then_body, else_body)?;
        let mut path = Vec::new();
        let mut written = Sgprs::NONE;
        let mut scc = false;
        loop {
            let (id, next) = match arm {
                Region::Block(id) if matches!(self.cfg.blocks[*id].term, Terminator::Jump(to) if to == exit) => {
                    (*id, None)
                }
                Region::If {
                    header,
                    then_body,
                    else_body,
                    ..
                } => {
                    let (join, inner) =
                        guarded_arm(&self.cfg.blocks[*header], then_body, else_body.as_deref())?;
                    if join != exit {
                        return None;
                    }
                    (*header, Some(inner))
                }
                _ => return None,
            };
            let block = &self.cfg.blocks[id];
            for (i, inst) in block.insts.iter().enumerate() {
                let name = inst.name()?;
                let fields = inst.fields(false);
                let e = Effects::of(inst, &fields, false);
                if e.lanes.cross || e.lanes.quad || e.vgpr.relative || e.memory.write.any() {
                    return None;
                }
                if e.exec.write {
                    if !e.exec.narrows || next.is_none() || i + 1 != block.insts.len() {
                        return None;
                    }
                } else if !(matches!(fields, Fields::Valu(_)) && name.starts_with("v_cmp_"))
                    && !empty_on_zero(std::slice::from_ref(inst), false, self.quads)
                {
                    return None;
                }
                written = written.or(e.sgpr.write);
                scc |= e.scc.write;
            }
            path.push(id);
            let Some(inner) = next else {
                let live = self.sgpr_live_out.get(id)?;
                if written.overlaps(live.regs) || scc && live.scc {
                    return None;
                }
                return Some(path);
            };
            arm = inner;
        }
    }

    pub(super) fn lower_lane_path(&mut self, path: &[usize]) -> Result<bool, SpirvError> {
        let mut joins = Vec::with_capacity(path.len());
        for &id in path {
            let active = self.exec_active();
            let body = self.b.alloc_id();
            let join = self.b.alloc_id();
            let saved = self.cache.clone();
            self.b.selection_merge_lanes(join);
            self.b.branch_cond(active, body, join);
            self.b.label(body);
            self.enter_dom_arm(Some(&saved));
            joins.push((join, saved));
            self.lower_block_with_active_lanes(&self.cfg.blocks[id], true)?;
        }
        for (join, saved) in joins.into_iter().rev() {
            self.b.branch(join);
            self.b.label(join);
            let written = self.pop_written_track();
            self.leave_dom(Some(saved), Some(written));
        }
        Ok(false)
    }
}

use super::super::cfg::Terminator;
use super::super::family::{MESH_SELECTOR, Step, Trace, incompatible};
use super::*;

impl<'a> LoweringCtx<'a> {
    pub(super) fn capture_family_member(&mut self, trace: &mut Trace) -> Result<(), SpirvError> {
        if self.opts.stage == ShaderStage::Mesh {
            return self.capture_mesh_family(trace);
        }
        if (self.wave64 && (trace.pixel.is_none() || self.w64.active()))
            || self.rq.is_active()
            || self.cfg.uses_dynamic_vgprs
        {
            return Err(SpirvError::Lowering("unhandled register layout".into()));
        }
        let (first, variant) = if let Some(layout) = trace.pixel {
            trace
                .derivatives
                .ok_or_else(|| SpirvError::Lowering("missing pixel derivative guarantees".into()))?
                .enable(&mut self.b, self.opts)?;
            let ty = self.b.ty_u32();
            let table = self.b.push_constants_var();
            let ptr = self.b.ty_ptr(SC_PUSH_CONSTANT, ty);
            let zero = self.b.const_u32(0);
            let slot = self.b.const_u32(layout.ordinal());
            let ord = self.b.access_chain(ptr, table, &[zero, slot]);
            (0, self.b.load(ty, ord))
        } else {
            resolve_entry(self)?
        };
        let ty = self.b.ty_u32();
        let z = self.b.const_u32(first as u32);
        let pc = self.b.local_var_init(ty, z);
        let end = self.b.const_u32(u32::MAX);
        let head = self.b.alloc_id();
        let test = self.b.alloc_id();
        let step = self.b.alloc_id();
        let after = self.b.alloc_id();
        let exit = self.b.alloc_id();
        let other = self.b.alloc_id();
        let cases = self
            .cfg
            .blocks
            .iter()
            .skip(first)
            .map(|b| (b.id as u32, self.b.alloc_id()))
            .collect::<Vec<_>>();
        trace.ordinal = variant;
        trace.pc = pc;
        trace.scc = self.scc_var;
        trace.offset = self.b.boundary();
        self.b.branch(head);
        self.b.label(head);
        let current = self.b.load(ty, pc);
        let boolean = self.b.ty_bool();
        let keep = self.b.emit_res(OP_I_NOT_EQUAL, boolean, &[current, end]);
        self.b.loop_merge(exit, step);
        self.b.branch_cond(keep, test, exit);
        self.b.label(test);
        self.b.selection_merge(after);
        self.b.switch(current, other, &cases);
        self.capture_blocks(trace, first, &cases, after, end)?;
        self.b.label(other);
        self.b.store(pc, end);
        self.b.branch(after);
        self.b.label(after);
        self.b.branch(step);
        self.b.label(step);
        self.b.branch(head);
        self.b.label(exit);
        self.emit_epilogue_return();
        self.capture_registers(trace);
        Ok(())
    }

    fn capture_mesh_family(&mut self, trace: &mut Trace) -> Result<(), SpirvError> {
        let plan = self.w64.plan;
        if !self.ngg()
            || !self.nvidia_shapes
            || !self.wave64
            || !plan.active
            || !plan.coop_barrier
            || plan.needs_sync
            || !plan.always_has_partner
            || !(2..=32).contains(&plan.num_warps)
            || self.rq.is_active()
            || self.cfg.uses_dynamic_vgprs
            || self.cfg.uses_scratch
            || !self.mesh_outputs_set
            || super::super::task::fed_mesh(self.opts)
        {
            return Err(incompatible());
        }
        let ty = self.b.ty_u32();
        let table = self.b.push_constants_var();
        let ptr = self.b.ty_ptr(SC_PUSH_CONSTANT, ty);
        let zero = self.b.const_u32(0);
        let slot = self.b.const_u32(MESH_SELECTOR);
        let ord = self.b.access_chain(ptr, table, &[zero, slot]);
        trace.ordinal = self.b.load(ty, ord);
        trace.scc = self.scc_var;
        self.cooperative_machine(Some(trace))?;
        self.capture_registers(trace);
        Ok(())
    }

    pub(in crate::spirv) fn capture_mesh_cases(
        &mut self,
        trace: &mut Trace,
    ) -> Result<(), SpirvError> {
        let ring = trace.mesh.as_ref().ok_or_else(incompatible)?;
        let (after, end) = (ring.merge, ring.end);
        let cases: Vec<_> = self
            .cfg
            .blocks
            .iter()
            .map(|b| (b.id as u32, self.b.alloc_id()))
            .collect();
        self.w64
            .coop
            .as_mut()
            .ok_or_else(incompatible)?
            .cases
            .extend_from_slice(&cases);
        self.capture_blocks(trace, 0, &cases, after, end)
    }

    fn capture_blocks(
        &mut self,
        trace: &mut Trace,
        first: usize,
        cases: &[(u32, u32)],
        after: u32,
        end: u32,
    ) -> Result<(), SpirvError> {
        let ty = self.b.ty_u32();
        let pc = trace.pc;
        for (block, &(_, label)) in self.cfg.blocks.iter().skip(first).zip(cases) {
            self.b.label(label);
            self.invalidate_cache();
            self.last_block = Some(block.id);
            self.rq_cur_block = Some(block.id);
            if trace.mesh.is_some() && self.w64.plan.needs_lds_sync {
                (self.w64_lds_written, self.w64_lds_read) =
                    *self.w64.lds_in.get(block.id).ok_or_else(incompatible)?;
            }
            self.b.boundary();
            for inst in &block.insts {
                self.invalidate_cache();
                self.lane_bool_cache.clear();
                let offset = self.b.boundary();
                let origin = self.b.current_label();
                let memory = matches!(
                    inst.encoding,
                    Encoding::Mimg
                        | Encoding::Mubuf
                        | Encoding::Mtbuf
                        | Encoding::Flat
                        | Encoding::Global
                );
                if self.opts.stage == ShaderStage::Compute && memory {
                    let mut result = Ok(());
                    self.emit_guarded(|ctx| {
                        result = ctx.lower_inst(inst);
                        ctx.close_fused_group();
                        ctx.flush_pending_rfl();
                    });
                    result?;
                } else {
                    self.lower_inst(inst)?;
                    self.close_fused_group();
                    self.flush_pending_rfl();
                }
                let end = self.b.boundary();
                if offset != end {
                    trace.steps.push(Step {
                        block: block.id as u32,
                        start: offset,
                        end,
                        label: origin,
                        targets: None,
                    });
                }
            }
            self.invalidate_cache();
            self.lane_bool_cache.clear();
            let at = self.b.boundary();
            let (target, a, b) = match block.term {
                Terminator::Jump(t) => (self.b.const_u32(t as u32), t, t),
                Terminator::End => {
                    if let Some(ring) = &trace.mesh {
                        self.b.store(ring.state, ring.done);
                        self.b.store(ring.yielded, ring.yes);
                    }
                    (end, usize::MAX, usize::MAX)
                }
                Terminator::Branch {
                    cond_op,
                    taken,
                    not_taken,
                } => {
                    let cond = self.eval_branch_cond(&cond_op);
                    let left = self.b.const_u32(taken as u32);
                    let right = self.b.const_u32(not_taken as u32);
                    (self.b.select(ty, cond, left, right), taken, not_taken)
                }
                _ => return Err(SpirvError::Lowering("unhandled call".into())),
            };
            self.b.store(pc, target);
            trace.steps.push(Step {
                block: block.id as u32,
                start: at,
                end: self.b.boundary(),
                label: 0,
                targets: Some((a as u32, b as u32)),
            });
            self.b.branch(after);
        }
        Ok(())
    }

    fn capture_registers(&mut self, trace: &mut Trace) {
        trace.len = self.b.boundary();
        for (bank, vars) in [
            (b's', self.sgpr_vars.as_slice()),
            (b'v', self.vgpr_vars.as_slice()),
        ] {
            for (index, slot) in vars.iter().enumerate() {
                if let Some(id) = slot {
                    trace.vars.insert(*id, (bank, index as u32));
                }
            }
        }
        for (&(reg, lane), &id) in &self.lane_slots {
            trace
                .vars
                .insert(id, (b'l', u32::from(reg) * 64 + u32::from(lane)));
        }
    }
}

fn resolve_entry(ctx: &mut LoweringCtx<'_>) -> Result<(usize, u32), SpirvError> {
    let opts = ctx.opts;
    let cfg = ctx.cfg;
    if opts.stage != ShaderStage::Compute
        || opts.wave64
        || opts.dispatch_threads
        || opts.variants.is_some()
        || opts.harness.is_some()
        || opts.probe.is_some()
        || opts.workgroup_size != [32, 1, 1]
        || cfg.uses_dynamic_vgprs
        || cfg.uses_scratch
        || cfg.uses_lds
    {
        return Err(incompatible());
    }
    let (first, head) = super::super::family::resolve_head(&ctx.plan.program, cfg)
        .ok_or_else(|| SpirvError::Lowering("incompatible resolve entry".into()))?;
    if ctx.lower_region(&head)? {
        return Err(SpirvError::Lowering("unreachable resolve body".into()));
    }
    let ty = ctx.b.ty_u32();
    let boolean = ctx.b.ty_bool();
    let pc = ctx.b.push_constants_var();
    let ptr = ctx.b.ty_ptr(SC_PUSH_CONSTANT, ty);
    let zero = ctx.b.const_u32(0);
    let index = ctx.b.const_u32(super::super::VARIANT);
    let slot = ctx.b.access_chain(ptr, pc, &[zero, index]);
    let variant = ctx.b.load(ty, slot);
    let length = ctx.b.const_u32(2048);
    let valid = ctx.b.emit_res(OP_U_LESS_THAN, boolean, &[variant, length]);
    let dispatch = ctx.b.alloc_id();
    let leave = ctx.b.alloc_id();
    ctx.b.selection_merge(dispatch);
    ctx.b.branch_cond(valid, dispatch, leave);
    ctx.b.label(leave);
    ctx.b.ret();
    ctx.b.label(dispatch);
    ctx.invalidate_cache();
    Ok((first, variant))
}

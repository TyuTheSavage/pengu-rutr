
use super::super::cfg::{CfgPlan, Cond, Region, Terminator};
use super::super::lower::LoweringCtx;
use super::super::ops::*;
use super::super::{LIVING_TOPS, SpirvError};
use super::*;

const SEQUENTIAL_WALK: &str = "pengvin.sequential_walk";

fn slot(slots: &mut Vec<Option<u32>>, at: usize) -> &mut Option<u32> {
    if slots.len() <= at {
        slots.resize(at + 1, None);
    }
    &mut slots[at]
}

pub(super) fn cb_exec_within_entry(cb: &Callback, wave64: bool) -> bool {
    use crate::gfx10::effects::{self, Sgprs};
    let is_exec = |op: &Operand| match *op {
        Operand::Scalar { code: 126, dwords } => dwords == if wave64 { 2 } else { 1 },
        Operand::Scalar { code: 127, dwords: 1 } => wave64,
        _ => false,
    };
    let is_zero = |op: &Operand| matches!(*op, Operand::Const(128) | Operand::Literal(0));
    let is_sub = |op: &Operand, sub: Sgprs| -> bool {
        if is_exec(op) || is_zero(op) {
            return true;
        }
        if let Operand::Scalar { code, dwords } = *op {
            let need = if wave64 { 2 } else { 1 };
            if dwords == need && usize::from(code) + usize::from(dwords) <= 108 {
                let m = Sgprs::pair(code, wave64);
                return sub.and(m) == m;
            }
        }
        false
    };
    let step_inst = |inst: &Instruction, sub: &mut Sgprs| -> bool {
        let name = inst.name().unwrap_or("");
        if name.starts_with("s_movrel") || name.starts_with("s_set_gpr_idx") {
            return false;
        }
        let fields = inst.fields(wave64);
        let e = effects::Effects::of(inst, &fields, wave64);
        let base = name
            .strip_suffix(if wave64 { "_b64" } else { "_b32" })
            .unwrap_or("");
        if e.exec.write || e.sgpr.write.has(126) || (wave64 && e.sgpr.write.has(127)) {
            let safe_exec = if e.exec.narrows {
                true
            } else if let Fields::Sop { src, .. } = &fields {
                match base {
                    "s_mov" | "s_andn2_wrexec" => src.first().is_some_and(|s| is_sub(s, *sub)),
                    "s_and" => src.len() >= 2 && (is_sub(&src[0], *sub) || is_sub(&src[1], *sub)),
                    "s_andn2" => src.len() >= 2 && is_sub(&src[0], *sub),
                    "s_or" | "s_xor" => {
                        src.len() >= 2 && is_sub(&src[0], *sub) && is_sub(&src[1], *sub)
                    }
                    _ => false,
                }
            } else {
                false
            };
            if !safe_exec {
                return false;
            }
        }
        let written = e.sgpr.write.minus(Sgprs::EXEC);
        let produces_sub = match &fields {
            Fields::Valu(v) if name.starts_with("v_cmp_") => {
                match v.dst {
                    Some(Operand::Scalar { code, dwords })
                        if dwords == if wave64 { 2 } else { 1 }
                            && usize::from(code) + usize::from(dwords) <= 108 =>
                    {
                        Sgprs::pair(code, wave64)
                    }
                    _ => Sgprs::NONE,
                }
            }
            Fields::Sop {
                dst: Some(Operand::Scalar { code, dwords }),
                src,
                ..
            } if *dwords == if wave64 { 2 } else { 1 }
                && usize::from(*code) + usize::from(*dwords) <= 108 =>
            {
                let ok = match base {
                    "s_and_saveexec" | "s_andn1_saveexec" | "s_andn2_saveexec" => true,
                    "s_mov" | "s_andn2_wrexec" => src.first().is_some_and(|s| is_sub(s, *sub)),
                    "s_and" => src.len() >= 2 && (is_sub(&src[0], *sub) || is_sub(&src[1], *sub)),
                    "s_andn2" => src.len() >= 2 && is_sub(&src[0], *sub),
                    "s_or" | "s_xor" | "s_cselect" => {
                        src.len() >= 2 && is_sub(&src[0], *sub) && is_sub(&src[1], *sub)
                    }
                    _ => false,
                };
                if ok {
                    Sgprs::pair(*code, wave64)
                } else {
                    Sgprs::NONE
                }
            }
            _ => Sgprs::NONE,
        };
        *sub = sub.minus(written).or(produces_sub);
        true
    };

    let mut entry = Sgprs::NONE;
    for &(sr, _) in &cb.prebound_sgpr_masks {
        entry = entry.or(Sgprs::pair(sr, wave64));
    }
    match &cb.body {
        CallbackBody::Inline { insts, .. } => {
            let mut sub = entry;
            insts.iter().all(|inst| step_inst(inst, &mut sub))
        }
        CallbackBody::Blocks { sub_cfg } => {
            let n = sub_cfg.cfg.blocks.len();
            if n == 0 {
                return true;
            }
            let all_mask = Sgprs((1u128 << 108) - 1);
            let mut in_sub = vec![all_mask; n];
            let mut seen = vec![false; n];
            in_sub[0] = entry;
            seen[0] = true;
            let mut changed = true;
            while changed {
                changed = false;
                for b in 0..n {
                    if !seen[b] {
                        continue;
                    }
                    let mut sub = in_sub[b];
                    for inst in &sub_cfg.cfg.blocks[b].insts {
                        if !step_inst(inst, &mut sub) {
                            return false;
                        }
                    }
                    for s in sub_cfg.cfg.successors(b) {
                        if s >= n {
                            continue;
                        }
                        if !seen[s] {
                            seen[s] = true;
                            in_sub[s] = sub;
                            changed = true;
                        } else {
                            let next = in_sub[s].and(sub);
                            if next != in_sub[s] {
                                in_sub[s] = next;
                                changed = true;
                            }
                        }
                    }
                }
            }
            true
        }
    }
}

/// VGPRs that may be read inside `cb.body` (or as an accumulator's `next_reg`
/// right after `cb.body`) before being unconditionally written on all currently
/// active callback lanes, starting from `setup_written`.
fn cb_uninit_read_vgprs(
    cb: &Callback,
    accs: &[Accumulator],
    setup_written: crate::gfx10::effects::Vgprs,
    wave64: bool,
) -> crate::gfx10::effects::Vgprs {
    use crate::gfx10::effects::{self, Sgprs, Vgprs};

    let need = if wave64 { 2 } else { 1 };
    let is_entry_sgpr = |op: &Operand, entry_sgprs: Sgprs| -> bool {
        if let Operand::Scalar { code, dwords } = *op
            && dwords == need
            && usize::from(code) + usize::from(dwords) <= 108
        {
            let m = Sgprs::pair(code, wave64);
            return entry_sgprs.and(m) == m;
        }
        false
    };
    let is_exec = |op: &Operand| match *op {
        Operand::Scalar { code: 126, dwords } => dwords == need,
        Operand::Scalar { code: 127, dwords: 1 } => wave64,
        _ => false,
    };

    let step_inst = |inst: &Instruction,
                     full_def: &mut Vgprs,
                     cur_def: &mut Vgprs,
                     exec_is_entry: &mut bool,
                     entry_sgprs: &mut Sgprs,
                     uninit: &mut Vgprs|
     -> bool {
        let name = inst.name().unwrap_or("");
        let fields = inst.fields(wave64);
        let e = effects::Effects::of(inst, &fields, wave64);
        if e.vgpr.relative {
            return false;
        }
        let reads = e.vgpr.read.or(e.vgpr.write.minus(e.vgpr.def));
        *uninit = uninit.or(reads.minus(*cur_def));

        let base = name
            .strip_suffix(if wave64 { "_b64" } else { "_b32" })
            .unwrap_or("");
        let written_s = e.sgpr.write.minus(Sgprs::EXEC);
        let new_entry_s = match &fields {
            Fields::Sop {
                dst: Some(Operand::Scalar { code, dwords }),
                src,
                ..
            } if *dwords == need && usize::from(*code) + usize::from(*dwords) <= 108 => {
                let saves_entry = match base {
                    "s_and_saveexec" | "s_andn1_saveexec" | "s_andn2_saveexec" => *exec_is_entry,
                    "s_mov" => src.first().is_some_and(|s| {
                        (*exec_is_entry && is_exec(s)) || is_entry_sgpr(s, *entry_sgprs)
                    }),
                    _ => false,
                };
                if saves_entry {
                    Sgprs::pair(*code, wave64)
                } else {
                    Sgprs::NONE
                }
            }
            _ => Sgprs::NONE,
        };
        let restores_entry_exec = match &fields {
            Fields::Sop { src, .. } => match base {
                "s_mov" => src.first().is_some_and(|s| is_entry_sgpr(s, *entry_sgprs)),
                "s_or" => {
                    src.len() >= 2
                        && (is_entry_sgpr(&src[0], *entry_sgprs)
                            || is_entry_sgpr(&src[1], *entry_sgprs))
                }
                _ => false,
            },
            _ => false,
        };

        if e.exec.write || e.sgpr.write.has(126) || (wave64 && e.sgpr.write.has(127)) {
            if !e.exec.narrows {
                *cur_def = *full_def;
            }
            *exec_is_entry = restores_entry_exec;
        }
        *entry_sgprs = entry_sgprs.minus(written_s).or(new_entry_s);

        *cur_def = cur_def.or(e.vgpr.def);
        if *exec_is_entry {
            *full_def = full_def.or(e.vgpr.def);
        }
        true
    };

    let check_accs = |full_def: Vgprs, uninit: &mut Vgprs| {
        for acc in accs {
            if let Reg::V(v) = acc.next_reg
                && !full_def.contains(v)
            {
                uninit.insert(v);
            }
        }
    };

    let mut uninit = Vgprs::NONE;
    match &cb.body {
        CallbackBody::Inline { insts, .. } => {
            let mut full_def = setup_written;
            let mut cur_def = setup_written;
            let mut exec_is_entry = true;
            let mut entry_sgprs = Sgprs::NONE;
            for inst in insts {
                if !step_inst(
                    inst,
                    &mut full_def,
                    &mut cur_def,
                    &mut exec_is_entry,
                    &mut entry_sgprs,
                    &mut uninit,
                ) {
                    return Vgprs::ALL;
                }
            }
            check_accs(full_def, &mut uninit);
            uninit
        }
        CallbackBody::Blocks { sub_cfg } => {
            let n = sub_cfg.cfg.blocks.len();
            if n == 0 {
                check_accs(setup_written, &mut uninit);
                return uninit;
            }
            let all_s = Sgprs((1u128 << 108) - 1);
            let mut in_full = vec![Vgprs::ALL; n];
            let mut in_cur = vec![Vgprs::ALL; n];
            let mut in_entry = vec![true; n];
            let mut in_es = vec![all_s; n];
            let mut seen = vec![false; n];
            in_full[0] = setup_written;
            in_cur[0] = setup_written;
            in_entry[0] = true;
            in_es[0] = Sgprs::NONE;
            seen[0] = true;

            let mut changed = true;
            while changed {
                changed = false;
                for b in 0..n {
                    if !seen[b] {
                        continue;
                    }
                    let mut full_def = in_full[b];
                    let mut cur_def = in_cur[b];
                    let mut exec_is_entry = in_entry[b];
                    let mut entry_sgprs = in_es[b];
                    let mut dummy = Vgprs::NONE;
                    for inst in &sub_cfg.cfg.blocks[b].insts {
                        if !step_inst(
                            inst,
                            &mut full_def,
                            &mut cur_def,
                            &mut exec_is_entry,
                            &mut entry_sgprs,
                            &mut dummy,
                        ) {
                            return Vgprs::ALL;
                        }
                    }
                    for s in sub_cfg.cfg.successors(b) {
                        if s >= n {
                            continue;
                        }
                        if !seen[s] {
                            seen[s] = true;
                            in_full[s] = full_def;
                            in_cur[s] = cur_def;
                            in_entry[s] = exec_is_entry;
                            in_es[s] = entry_sgprs;
                            changed = true;
                        } else {
                            let nf = in_full[s].and(full_def);
                            let nc = in_cur[s].and(cur_def);
                            let ne = in_entry[s] && exec_is_entry;
                            let nes = in_es[s].and(entry_sgprs);
                            if nf != in_full[s]
                                || nc != in_cur[s]
                                || ne != in_entry[s]
                                || nes != in_es[s]
                            {
                                in_full[s] = nf;
                                in_cur[s] = nc;
                                in_entry[s] = ne;
                                in_es[s] = nes;
                                changed = true;
                            }
                        }
                    }
                }
            }
            for b in 0..n {
                if !seen[b] {
                    continue;
                }
                let mut full_def = in_full[b];
                let mut cur_def = in_cur[b];
                let mut exec_is_entry = in_entry[b];
                let mut entry_sgprs = in_es[b];
                for inst in &sub_cfg.cfg.blocks[b].insts {
                    if !step_inst(
                        inst,
                        &mut full_def,
                        &mut cur_def,
                        &mut exec_is_entry,
                        &mut entry_sgprs,
                        &mut uninit,
                    ) {
                        return Vgprs::ALL;
                    }
                }
                let succs = sub_cfg.cfg.successors(b);
                if succs.is_empty() || succs.iter().any(|&s| s >= n) {
                    check_accs(full_def, &mut uninit);
                }
            }
            uninit
        }
    }
}

impl<'a> LoweringCtx<'a> {
    fn rq_enable_ray_query(&mut self) {
        self.b.add_capability(CAP_RAY_QUERY_KHR);
        self.b.add_extension("SPV_KHR_ray_query");
        if self.opts.target.ray_traversal_primitive_culling {
            self.b.add_capability(CAP_RAY_TRAVERSAL_PRIMITIVE_CULLING_KHR);
            self.b.add_extension("SPV_KHR_ray_traversal_primitive_culling");
        }
    }

    fn rq_enable_position_fetch(&mut self) {
        self.rq_enable_ray_query();
        self.b.add_capability(CAP_RAY_QUERY_POSITION_FETCH_KHR);
        self.b.add_extension("SPV_KHR_ray_tracing_position_fetch");
    }

    fn rq_var(&mut self, query: usize) -> u32 {
        let stack = self.rq.query_slot(query);
        if let Some(id) = *slot(&mut self.rq_vars, stack) {
            return id;
        }
        self.rq_enable_ray_query();
        let rq_ty = self.b.ty_ray_query();
        let var = self.b.local_var(rq_ty);
        self.b.name(var, SEQUENTIAL_WALK);
        self.rq_vars[stack] = Some(var);
        var
    }

    fn rq_inited_var(&mut self, qidx: usize) -> u32 {
        if let Some(id) = *slot(&mut self.rq_inited_vars, qidx) {
            return id;
        }
        let bool_ty = self.b.ty_bool();
        let c_false = self.b.const_bool(false);
        let var = self.b.local_var_init(bool_ty, c_false);
        self.rq_inited_vars[qidx] = Some(var);
        var
    }

    fn rq_merge_sel_var(&mut self, midx: usize) -> u32 {
        if let Some(id) = *slot(&mut self.rq_merge_sel_vars, midx) {
            return id;
        }
        let u32_ty = self.b.ty_u32();
        let zero = self.b.const_u32(0);
        let var = self.b.local_var_init(u32_ty, zero);
        self.rq_merge_sel_vars[midx] = Some(var);
        var
    }

    /// Where walk `qidx` leaves the committed `kind` for the merged loads that may pick it.
    fn rq_merged_attr_vars(&mut self, qidx: usize, kind: AttrKind) -> [u32; 4] {
        if let Some(&vars) = self.rq_merged_attr_vars.get(&(qidx, kind)) {
            return vars;
        }
        let u32_ty = self.b.ty_u32();
        let c0 = self.b.const_u32(0);
        let vars = [(); 4].map(|()| self.b.local_var_init(u32_ty, c0));
        self.rq_merged_attr_vars.insert((qidx, kind), vars);
        vars
    }

    /// Copies what the merged loads over this walk read, so that they never read the
    /// query itself and the walk's RayQuery variable is free for later walks.
    fn rq_copy_merged_attrs(&mut self, qidx: usize) {
        let mut kinds: Vec<AttrKind> = Vec::new();
        let mut loads: Vec<_> = self.rq.attr_loads.iter().collect();
        loads.sort_by_key(|&(&site, _)| site);
        for (_, al) in loads {
            if let AttrSource::Merged(m) = al.source
                && !matches!(al.kind, AttrKind::ConstU32(_))
                && self.rq.merged_queries[m].queries.contains(&qidx)
                && !kinds.contains(&al.kind)
            {
                kinds.push(al.kind);
            }
        }
        let c0 = self.b.const_u32(0);
        if self.opts.ray_lanes() {
            let mut reads = Vec::with_capacity(kinds.len());
            for kind in kinds {
                let vars = self.rq_merged_attr_vars(qidx, kind);
                for &v in &vars {
                    self.b.store(v, c0);
                }
                reads.push((kind, vars));
            }
            if !reads.is_empty() {
                self.emit_rq_attrs_from_handle(qidx, false, &reads);
            }
            return;
        }
        for kind in kinds {
            let vars = self.rq_merged_attr_vars(qidx, kind);
            for &v in &vars {
                self.b.store(v, c0);
            }
            self.emit_rq_attr_from_handle(qidx, false, kind, &vars);
        }
    }

    fn rq_read_reg(&mut self, reg: Reg) -> u32 {
        match reg {
            Reg::S(c) => self.read_sgpr(c),
            Reg::V(r) => self.read_vgpr(r),
            Reg::Scc => {
                let b = self.read_scc();
                let u32_ty = self.b.ty_u32();
                let c1 = self.b.const_u32(1);
                let c0 = self.b.const_u32(0);
                self.b.select(u32_ty, b, c1, c0)
            }
        }
    }

    fn rq_write_reg_raw(&mut self, reg: Reg, val: u32) {
        match reg {
            Reg::S(c) => self.write_sgpr(c, val),
            Reg::V(r) => self.write_vgpr_raw(r, val),
            Reg::Scc => {
                let bool_ty = self.b.ty_bool();
                let c0 = self.b.const_u32(0);
                let nz = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[val, c0]);
                self.write_scc(nz);
            }
        }
    }

    fn rq_read_input(&mut self, src: InputSrc) -> u32 {
        match src {
            InputSrc::Reg(r) => self.rq_read_reg(r),
            InputSrc::Const(k) => self.b.const_u32(k),
        }
    }

    fn rq_wave_ballot(&mut self, pred_bool: u32) -> Result<(u32, u32), SpirvError> {
        if self.w64.active() {
            return Ok(self.w64_ballot(pred_bool));
        }
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_BALLOT);
        let u32_ty = self.b.ty_u32();
        let uvec4_ty = self.b.ty_uvec4();
        let scope = self.b.const_u32(SCOPE_SUBGROUP);
        let ballot = self
            .b
            .emit_res(OP_GROUP_NON_UNIFORM_BALLOT, uvec4_ty, &[scope, pred_bool]);
        let lo = self.b.composite_extract(u32_ty, ballot, 0);
        let hi = if self.wave64 {
            self.b.composite_extract(u32_ty, ballot, 1)
        } else {
            self.b.const_u32(0)
        };
        Ok((lo, hi))
    }

    fn rq_top_level_structure(&mut self, host_tlas_bda: u32) -> u32 {
        let accel_ty = self.b.ty_acceleration_structure();
        self.b.emit_res(OP_CONVERT_U_TO_ACCELERATION_STRUCTURE_KHR, accel_ty, &[host_tlas_bda])
    }

    /// The structure recorded at the title's address, and whether the host's list says it still lives.
    fn rq_recorded_top(&mut self, title: u32, list: u64) -> (u32, u32) {
        let (u32_ty, u64_ty, bool_ty) = (self.b.ty_u32(), self.b.ty_u64(), self.b.ty_bool());
        // Nothing writes a record or the list while a program that traces runs.
        let fixed = if self.opts.ray_lanes() { READ_ONLY_BLOCK } else { 0 };
        let recorded = self.title_ptr(title, u64_ty, 8, 8 | fixed);
        let address = self.b.load_aligned(u64_ty, recorded, 8);
        let c8 = self.b.const_u64(8);
        let row_at = self.b.emit_res(OP_I_ADD, u64_ty, &[title, c8]);
        let row = self.title_ptr(row_at, u32_ty, 4, 4 | fixed);
        let row = self.b.load_aligned(u32_ty, row, 4);
        let last = self.b.const_u32(LIVING_TOPS - 1);
        let row = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[row, last]);
        let row = self.b.emit_res(OP_U_CONVERT, u64_ty, &[row]);
        let offset = self.b.emit_res(OP_I_MUL, u64_ty, &[row, c8]);
        let list = self.b.const_u64(list);
        let at = self.b.emit_res(OP_I_ADD, u64_ty, &[list, offset]);
        let living = self.title_ptr(at, u64_ty, 8, 8 | fixed);
        let living = self.b.load_aligned(u64_ty, living, 8);
        let same = self.b.emit_res(OP_I_EQUAL, bool_ty, &[living, address]);
        let zero = self.b.const_u64(0);
        let some = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[address, zero]);
        (address, self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[same, some]))
    }

    fn rq_local(&mut self, ty: u32, init: u32, value: u32) -> u32 {
        let var = self.b.local_var_init(ty, init);
        self.b.store(var, value);
        var
    }

    fn rq_stash(&mut self, reg: Reg) -> u32 {
        let value = self.rq_read_reg(reg);
        let u32_ty = self.b.ty_u32();
        let c0 = self.b.const_u32(0);
        self.rq_local(u32_ty, c0, value)
    }

    fn rq_initialize(&mut self, rq_var: u32, host_tlas_bda: u32, ray: [u32; 6]) {
        let accel = self.rq_top_level_structure(host_tlas_bda);
        let [ray_flags, cull_mask, origin, tmin, dir, tmax] = ray;
        self.b.emit(
            OP_RAY_QUERY_INITIALIZE_KHR,
            &[rq_var, accel, ray_flags, cull_mask, origin, tmin, dir, tmax],
        );
    }

    fn rq_any_lane(&mut self, lane: u32) -> Result<(u32, u32, u32), SpirvError> {
        let (lo, hi) = self.rq_wave_ballot(lane)?;
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let c0 = self.b.const_u32(0);
        let any_u32 = if self.wave64 {
            self.b.emit_res(OP_BITWISE_OR, u32_ty, &[lo, hi])
        } else {
            lo
        };
        let any = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[any_u32, c0]);
        Ok((any, lo, hi))
    }

    fn rq_is_triangle(&mut self, rq_var: u32, inter: u32, triangle: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let kind = self.b.emit_res(
            OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
            u32_ty,
            &[rq_var, inter],
        );
        let want = self.b.const_u32(triangle);
        self.b.emit_res(OP_I_EQUAL, bool_ty, &[kind, want])
    }

    fn rq_t_bits(&mut self, rq_var: u32, inter: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let f32_ty = self.b.ty_f32();
        let t = self.b.emit_res(
            OP_RAY_QUERY_GET_INTERSECTION_T_KHR,
            f32_ty,
            &[rq_var, inter],
        );
        self.b.bitcast(u32_ty, t)
    }

    fn rq_bary(&mut self, rq_var: u32, inter: u32) -> u32 {
        let f32_ty = self.b.ty_f32();
        let vec2_ty = self.b.ty_vec(f32_ty, 2);
        self.b.emit_res(
            OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
            vec2_ty,
            &[rq_var, inter],
        )
    }

    fn rq_bary_bits(&mut self, bary: u32, component: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let f32_ty = self.b.ty_f32();
        let value = self.b.composite_extract(f32_ty, bary, component);
        self.b.bitcast(u32_ty, value)
    }

    fn rq_front_face(&mut self, rq_var: u32, inter: u32) -> u32 {
        let bool_ty = self.b.ty_bool();
        self.b.emit_res(
            OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR,
            bool_ty,
            &[rq_var, inter],
        )
    }

    fn rq_face_byte(&mut self, front: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let c_fe = self.b.const_u32(0xFE);
        let c_ff_byte = self.b.const_u32(0xFF);
        self.b.select(u32_ty, front, c_fe, c_ff_byte)
    }

    pub(crate) fn emit_ray_query(&mut self, qidx: usize) -> Result<(), SpirvError> {
        self.rq_enable_ray_query();
        let q = self.rq.query_list[qidx].clone();
        let rq_var = self.rq_var(qidx);

        let u32_ty = self.b.ty_u32();
        let u64_ty = self.b.ty_u64();
        let f32_ty = self.b.ty_f32();
        self.b.ty_vec(f32_ty, 2);
        let vec3_ty = self.b.ty_vec(f32_ty, 3);
        let bool_ty = self.b.ty_bool();
        self.b.ty_acceleration_structure();

        let c0 = self.b.const_u32(0);
        let c1 = self.b.const_u32(1);
        let c_false = self.b.const_bool(false);
        let c_true = self.b.const_bool(true);

        // 1. Compute 48-bit console TLAS VA with GFX10 V# stride/flags masked off:
        //    `((u64(base_lo) | (u64(base_hi & 0xFF) << 32)) << 8)`.
        let base_lo = self.rq_read_input(q.tlas.base_lo);
        let base_hi_raw = self.rq_read_input(q.tlas.base_hi);
        let c_ff = self.b.const_u32(0xFF);
        let base_hi = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[base_hi_raw, c_ff]);
        let shifted_va = self.pack_u64(base_lo, base_hi);
        let c8_64 = self.b.const_u64(8);
        let console_tlas_va = self
            .b
            .emit_res(OP_SHIFT_LEFT_LOGICAL, u64_ty, &[shifted_va, c8_64]);

        let mut vec3_of = |srcs: [InputSrc; 3]| {
            let bits = srcs.map(|src| self.rq_read_input(src));
            let [x, y, z] = bits.map(|word| self.b.bitcast(f32_ty, word));
            self.b.composite_construct(vec3_ty, &[x, y, z])
        };
        let origin_vec = vec3_of(q.origin_srcs);
        let dir_vec = vec3_of(q.dir_srcs);

        let tmax_u32 = self.rq_read_input(q.tmax_src);
        let tmax_f32 = self.b.bitcast(f32_ty, tmax_u32);
        // The console only compares each hit's distance with the ray's bounds, so it takes any. A host's query may be
        // given no negative or NaN bound and no lower one past the upper: a negative lower bound lets every hit through,
        // as 0 does, and with the others the ray misses. As bits, a negative or NaN bound is past infinity.
        let infinity = self.b.const_u32(f32::INFINITY.to_bits());
        let tmax_fits = self.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[tmax_u32, infinity]);
        let (tmin_f32, bounds_fit) = match q.tmin {
            TMin::Zero => (self.b.const_f32(0.0), tmax_fits),
            TMin::Reg(r) => {
                let bits = self.rq_read_reg(r);
                let magnitude = self.b.const_u32(0x7FFF_FFFF);
                let magnitude = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[bits, magnitude]);
                let number = self.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[magnitude, infinity]);
                let negative = self.b.emit_res(OP_S_LESS_THAN, bool_ty, &[bits, c0]);
                let clamped = self.b.select(u32_ty, negative, c0, bits);
                let ordered = self.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[clamped, tmax_u32]);
                let fits = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[number, ordered]);
                let fits = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[fits, tmax_fits]);
                (self.b.bitcast(f32_ty, clamped), fits)
            }
        };
        let ray_tmax_f32 = if let Some(cap_bits) = self.opts.rq_tmax_cap {
            let cap_f32 = self.b.const_f32(f32::from_bits(cap_bits));
            let safe_cap = self.b.glsl(f32_ty, GLSL_N_MAX, &[cap_f32, tmin_f32]);
            self.b.glsl(f32_ty, GLSL_N_MIN, &[tmax_f32, safe_cap])
        } else {
            tmax_f32
        };

        let cull_mask = match q.instance_mask {
            InstanceMask::Const(m) => self.b.const_u32(u32::from(m)),
            InstanceMask::Reg(r) => {
                let raw = self.rq_read_reg(r);
                self.b.emit_res(OP_BITWISE_AND, u32_ty, &[raw, c_ff])
            }
            InstanceMask::RegShr24(r) => {
                let raw = self.rq_read_reg(r);
                let c24 = self.b.const_u32(24);
                let shr = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[raw, c24]);
                self.b.emit_res(OP_BITWISE_AND, u32_ty, &[shr, c_ff])
            }
        };

        // The console walks the nearest box first, so the first hit it accepts is as a rule the nearest. The host may
        // return any hit (RADV on GFX11+ walks the largest box first): a program that reads how far it is needs the
        // nearest.
        let mut const_ray_flags = q.const_ray_flags;
        if self.opts.target.ray_traversal_primitive_culling {
            // Lifted ray queries only commit triangle intersections (never OpRayQueryGenerateIntersectionKHR),
            // so SkipAABBsKHR is semantically identical and lets drivers DCE dead AABB traversal branches.
            const_ray_flags |= ray_flag::SKIP_AABBS;
        }
        let force_opaque = self.opts.rq_force_opaque
            && matches!(
                q.callback.as_ref().map(|cb| cb.commit_decision),
                None | Some(CommitDecision::Always)
            );
        if force_opaque {
            const_ray_flags = (const_ray_flags
                & !(ray_flag::FORCE_NON_OPAQUE | ray_flag::CULL_NON_OPAQUE))
                | ray_flag::FORCE_OPAQUE;
        }
        let nearest_needed = q.live_outs.iter().any(|&(_, kind)| kind == LiveOutKind::CommittedRayT);
        if nearest_needed {
            const_ray_flags &= !ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH;
        } else if (self.opts.rq_living_tops.is_some() && self.rq.any_hit_answers(qidx))
            || (self.opts.target.tunes(12) && self.rq.stops_at_hit(qidx, self.wave64))
        {
            const_ray_flags |= ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH;
        }
        if self.opts.target.ray_triangles {
            self.b.add_capability(CAP_RAY_TRAVERSAL_PRIMITIVE_CULLING_KHR);
            const_ray_flags |= ray_flag::SKIP_AABBS;
        }
        let const_flags = self.b.const_u32(const_ray_flags);
        let ray_flags = if let Some(df_reg) = q.dyn_ray_flags {
            let mut dyn_mask: u32 = 0xF7;
            for (set, conflicting) in [
                (ray_flag::FORCE_OPAQUE, ray_flag::FORCE_NON_OPAQUE),
                (ray_flag::FORCE_NON_OPAQUE, ray_flag::FORCE_OPAQUE),
                (
                    ray_flag::CULL_BACK_FACING_TRIANGLES,
                    ray_flag::CULL_FRONT_FACING_TRIANGLES,
                ),
                (
                    ray_flag::CULL_FRONT_FACING_TRIANGLES,
                    ray_flag::CULL_BACK_FACING_TRIANGLES,
                ),
                (ray_flag::CULL_OPAQUE, ray_flag::CULL_NON_OPAQUE),
                (ray_flag::CULL_NON_OPAQUE, ray_flag::CULL_OPAQUE),
            ] {
                if (const_ray_flags & set) != 0 {
                    dyn_mask &= !conflicting;
                }
            }
            if force_opaque {
                dyn_mask &= !(ray_flag::FORCE_NON_OPAQUE | ray_flag::CULL_NON_OPAQUE);
            }
            if nearest_needed {
                dyn_mask &= !ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH;
            }
            let dyn_raw = self.rq_read_reg(df_reg);
            let mask_flags = self.b.const_u32(dyn_mask);
            let dyn_masked = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[dyn_raw, mask_flags]);
            self.b.emit_res(OP_BITWISE_OR, u32_ty, &[const_flags, dyn_masked])
        } else {
            const_flags
        };
        let ray = [
            ray_flags, cull_mask, origin_vec, tmin_f32, dir_vec, ray_tmax_f32,
        ];

        let mut lane_active = self.exec_active();
        if let Some(sr) = q.active_mask_sgpr {
            let m_lo = self.read_sgpr(sr);
            let m_hi = if self.wave64 {
                self.read_sgpr(sr.saturating_add(1))
            } else {
                c0
            };
            let m_bit = self.lane_bit_from_mask(m_lo, m_hi);
            lane_active = self
                .b
                .emit_res(OP_LOGICAL_AND, bool_ty, &[lane_active, m_bit]);
        }

        let force_miss = self.opts.rq_null_tlas_counter == Some(0);
        let (mut host_tlas_bda, mut has_valid_tlas) = if force_miss {
            (self.b.const_u64(0), c_false)
        } else {
            self.title_va_checked(console_tlas_va, 256)
        };
        let named = has_valid_tlas;
        if let Some(list) = self.opts.rq_living_tops.filter(|_| !force_miss) {
            let living;
            (host_tlas_bda, living) = self.rq_recorded_top(console_tlas_va, list);
            has_valid_tlas = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[named, living]);
        }
        if let Some(counter_va) = self.opts.rq_null_tlas_counter.filter(|&va| va != 0) {
            let not_valid = self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[has_valid_tlas]);
            let null_active = self
                .b
                .emit_res(OP_LOGICAL_AND, bool_ty, &[lane_active, not_valid]);
            let cnt_lbl = self.b.alloc_id();
            let after_cnt = self.b.alloc_id();
            self.b.selection_merge(after_cnt);
            self.b.branch_cond(null_active, cnt_lbl, after_cnt);
            self.b.label(cnt_lbl);
            let mut at = self.b.const_u64(counter_va);
            if self.opts.rq_living_tops.is_some() {
                let dead = self.b.const_u64(counter_va + 4);
                at = self.b.select(u64_ty, named, dead, at);
            }
            let word = self.title_word(at);
            let scope = self.b.const_u32(SCOPE_DEVICE);
            let order = self.b.const_u32(MEM_SEM_NONE);
            self.b.emit_res(OP_ATOMIC_I_ADD, u32_ty, &[word, scope, order, c1]);
            self.b.branch(after_cnt);
            self.b.label(after_cnt);
            self.invalidate_cache();
        }
        // After the null count: a part switched off is not a title fault.
        let has_valid_tlas = match self.opts.rq_part_off.filter(|_| !force_miss) {
            Some((word_va, bit)) => {
                let at = self.b.const_u64(word_va);
                let word = self.title_word(at);
                let off = self.b.load_aligned(u32_ty, word, 4);
                let mask = self.b.const_u32(bit);
                let masked = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[off, mask]);
                let on = self.b.emit_res(OP_I_EQUAL, bool_ty, &[masked, c0]);
                self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[has_valid_tlas, on])
            }
            None => has_valid_tlas,
        };
        let has_valid_tlas = if self.opts.target.tunes(12) {
            let visible = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[cull_mask, c0]);
            self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[has_valid_tlas, visible])
        } else {
            has_valid_tlas
        };
        // As with no structure, the query is not begun and the ray misses.
        let has_valid_tlas = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[has_valid_tlas, bounds_fit]);
        let can_trace = self
            .b
            .emit_res(OP_LOGICAL_AND, bool_ty, &[lane_active, has_valid_tlas]);

        let rq_inited_var = self.rq_inited_var(qidx);
        let prev_inited = self.b.load(bool_ty, rq_inited_var);
        let next_inited = self
            .b
            .select(bool_ty, lane_active, has_valid_tlas, prev_inited);
        self.b.store(rq_inited_var, next_inited);
        let lane_active_var = self.rq_local(bool_ty, c_false, lane_active);
        let valid_tlas_var = self.rq_local(bool_ty, c_false, has_valid_tlas);
        let tmax_in_var = self.rq_local(u32_ty, c0, tmax_u32);

        let acc_vars: Vec<u32> = q
            .accumulators
            .iter()
            .map(|acc| self.rq_stash(acc.header_reg))
            .collect();
        let acc_restores_header: Vec<bool> = q
            .accumulators
            .iter()
            .enumerate()
            .map(|(k, acc)| {
                q.callback.is_some()
                    && (acc.out_regs.contains(&acc.header_reg)
                        || q.live_outs.iter().any(|&(r, kind)| {
                            r == acc.header_reg
                                && matches!(kind, LiveOutKind::Accumulator(j) if j == k)
                        }))
                    && !q.live_outs.iter().any(|&(r, kind)| {
                        r == acc.header_reg
                            && !matches!(kind, LiveOutKind::Accumulator(j) if j == k)
                    })
                    && !q
                        .accumulators
                        .iter()
                        .enumerate()
                        .any(|(j, other)| j != k && other.out_regs.contains(&acc.header_reg))
            })
            .collect();

        if let Some(cb) = &q.callback {
            let saved_exec_lo_var = self.b.local_var_init(u32_ty, c0);
            let exec_lo_orig = self.read_sgpr(126);
            self.b.store(saved_exec_lo_var, exec_lo_orig);
            let saved_exec_hi_var = if self.wave64 {
                let v = self.b.local_var_init(u32_ty, c0);
                let exec_hi_orig = self.read_sgpr(127);
                self.b.store(v, exec_hi_orig);
                Some(v)
            } else {
                None
            };

            let inv_vars: Vec<(Reg, u32)> = cb
                .saved_invariants
                .iter()
                .map(|&r| (r, self.rq_stash(r)))
                .collect();
            let fwd_vars: Vec<(Reg, u32)> = cb
                .forwarded_regs
                .iter()
                .map(|&(dst_r, src_r)| (dst_r, self.rq_stash(src_r)))
                .collect();

            let init_lbl = self.b.alloc_id();
            let after_init = self.b.alloc_id();
            self.b.selection_merge(after_init);
            self.b.branch_cond(can_trace, init_lbl, after_init);
            self.b.label(init_lbl);
            self.rq_initialize(rq_var, host_tlas_bda, ray);
            self.b.branch(after_init);
            self.b.label(after_init);
            self.invalidate_cache();

            let lane_more_var = self.rq_local(bool_ty, c_false, can_trace);
            let cand_is_tri_var = self.b.local_var_init(bool_ty, c_false);
            let commit_var = self.b.local_var_init(bool_ty, c_false);

            let cb_clobber_vgprs: Vec<u8> = if self.can_clobber_dead_vgprs() {
                let mut always_restored = crate::gfx10::effects::Vgprs::NONE;
                for &(r, _) in &inv_vars {
                    if let Reg::V(v) = r {
                        always_restored.insert(v);
                    }
                }
                for (acc, &restore) in q.accumulators.iter().zip(&acc_restores_header) {
                    if restore
                        && let Reg::V(v) = acc.header_reg
                    {
                        always_restored.insert(v);
                    }
                }
                let extra = if !self.vgpr_live_in.is_empty() && cb_exec_within_entry(cb, self.wave64)
                {
                    let pixel = self.opts.stage == super::super::ShaderStage::Pixel;
                    let mut cross_lane_vgprs = crate::gfx10::effects::Vgprs::NONE;
                    let mut setup_written = always_restored;
                    let mut mark_setup = |r: Reg| {
                        if let Reg::V(v) = r {
                            setup_written.insert(v);
                        }
                    };
                    for &(r, _) in &fwd_vars {
                        mark_setup(r);
                    }
                    for r in cb.bound_regs(self.wave64) {
                        mark_setup(r);
                    }
                    for acc in &q.accumulators {
                        mark_setup(acc.header_reg);
                        for &r in &acc.in_loop_regs {
                            mark_setup(r);
                        }
                    }
                    let mut written = setup_written;
                    for inst in cb.body.instructions() {
                        let fields = inst.fields(self.wave64);
                        let name = inst.name().unwrap_or("");
                        let e = crate::gfx10::effects::Effects::of(inst, &fields, self.wave64);
                        written = written.or(e.vgpr.write);
                        if name != "v_readfirstlane_b32" && e.cross_lane(pixel) {
                            cross_lane_vgprs = cross_lane_vgprs.or(e.vgpr.read).or(e.vgpr.write);
                        }
                    }
                    let uninit_read =
                        cb_uninit_read_vgprs(cb, &q.accumulators, setup_written, self.wave64);
                    let exit_live = self.vgpr_live_in[q.exit];
                    let mut safe_overwrite = always_restored;
                    if self.exec_all && q.active_mask_sgpr.is_none() {
                        for &(r, kind) in &q.live_outs {
                            if let Reg::V(v) = r
                                && matches!(
                                    kind,
                                    LiveOutKind::CommittedHitSentinel
                                        | LiveOutKind::IterOverflowZero
                                        | LiveOutKind::Accumulator(_)
                                        | LiveOutKind::CommittedRayT
                                )
                            {
                                safe_overwrite.insert(v);
                            }
                        }
                        for acc in &q.accumulators {
                            for &r in &acc.out_regs {
                                if let Reg::V(v) = r {
                                    safe_overwrite.insert(v);
                                }
                            }
                        }
                    }
                    written
                        .minus(exit_live.minus(safe_overwrite))
                        .minus(cross_lane_vgprs)
                        .minus(uninit_read)
                } else {
                    crate::gfx10::effects::Vgprs::NONE
                };
                always_restored
                    .or(extra)
                    .regs()
                    .filter(|&v| !self.is_shared_vgpr(v) && !self.lane_regs.contains_key(&v))
                    .collect()
            } else {
                Vec::new()
            };
            let cb_clobber_val = (!cb_clobber_vgprs.is_empty()).then(|| {
                if self.opts.target.nvidia_shapes {
                    c0
                } else {
                    self.b.undef(u32_ty)
                }
            });
            if let Some(val) = cb_clobber_val {
                for &v in &cb_clobber_vgprs {
                    let slot = self.vgpr_var(v);
                    self.b.write_register(slot, val);
                }
            }

            let loop_hdr = self.b.alloc_id();
            let loop_body = self.b.alloc_id();
            let loop_cont = self.b.alloc_id();
            let loop_merge = self.b.alloc_id();
            self.b.branch(loop_hdr);

            self.b.label(loop_hdr);
            self.invalidate_cache();
            self.b.loop_merge(loop_merge, loop_cont);
            self.b.branch(loop_body);

            self.b.label(loop_body);
            self.b.store(cand_is_tri_var, c_false);
            let cur_more = self.b.load(bool_ty, lane_more_var);
            let step_lbl = self.b.alloc_id();
            let after_step = self.b.alloc_id();
            self.b.selection_merge(after_step);
            self.b.branch_cond(cur_more, step_lbl, after_step);

            self.b.label(step_lbl);
            let still = self
                .b
                .emit_res(OP_RAY_QUERY_PROCEED_KHR, bool_ty, &[rq_var]);
            self.b.store(lane_more_var, still);
            let chk_tri_lbl = self.b.alloc_id();
            let after_chk_tri = self.b.alloc_id();
            self.b.selection_merge(after_chk_tri);
            self.b.branch_cond(still, chk_tri_lbl, after_chk_tri);

            self.b.label(chk_tri_lbl);
            let c_cand = self.b.const_u32(RQ_INTERSECTION_CANDIDATE);
            let is_tri = if self.opts.target.ray_triangles {
                c_true
            } else {
                self.rq_is_triangle(rq_var, c_cand, RQ_CANDIDATE_TRIANGLE)
            };
            self.b.store(cand_is_tri_var, is_tri);
            self.b.branch(after_chk_tri);

            self.b.label(after_chk_tri);
            self.b.branch(after_step);

            self.b.label(after_step);
            self.invalidate_cache();

            let lane_more_now = self.b.load(bool_ty, lane_more_var);
            let apart = self.opts.ray_lanes() && !self.w64.active() && q.lanes_stand_alone();
            let any_more = if apart { lane_more_now } else { self.rq_any_lane(lane_more_now)?.0 };
            let limit = self.ray_limit(None);
            let (within, turn) = self.within_limit(any_more, limit);
            self.report_ended_loop(any_more, turn.as_ref());
            let any_more = within;
            let stay_lbl = self.b.alloc_id();
            self.b.selection_merge(stay_lbl);
            self.b.branch_cond(any_more, stay_lbl, loop_merge);

            self.b.label(stay_lbl);
            self.invalidate_cache();

            let cand_tri_now = self.b.load(bool_ty, cand_is_tri_var);
            let (any_cb, mut cb_lo, mut cb_hi) =
                if apart { (cand_tri_now, c0, c0) } else { self.rq_any_lane(cand_tri_now)? };
            let run_cb_lbl = self.b.alloc_id();
            let after_cb = self.b.alloc_id();
            self.b.selection_merge(after_cb);
            self.b.branch_cond(any_cb, run_cb_lbl, after_cb);

            self.b.label(run_cb_lbl);
            self.invalidate_cache();
            if apart {
                (cb_lo, cb_hi) = self.rq_wave_ballot(c_true)?;
            }
            self.write_sgpr(126, cb_lo);
            if self.wave64 {
                self.write_sgpr(127, cb_hi);
            }

            for &(sr, lane_kind) in &cb.prebound_sgpr_masks {
                let bit = match lane_kind {
                    PreboundLane::Const(true) => self.b.load(bool_ty, cand_is_tri_var),
                    PreboundLane::Const(false) => c_false,
                    PreboundLane::CandFrontFace => {
                        let ff_var = self.rq_local(bool_ty, c_false, c_false);
                        let is_c = self.b.load(bool_ty, cand_is_tri_var);
                        let ff_t = self.b.alloc_id();
                        let ff_m = self.b.alloc_id();
                        self.b.selection_merge(ff_m);
                        self.b.branch_cond(is_c, ff_t, ff_m);
                        self.b.label(ff_t);
                        let c_cand = self.b.const_u32(RQ_INTERSECTION_CANDIDATE);
                        let ff = self.rq_front_face(rq_var, c_cand);
                        self.b.store(ff_var, ff);
                        self.b.branch(ff_m);
                        self.b.label(ff_m);
                        self.invalidate_cache();
                        self.b.load(bool_ty, ff_var)
                    }
                };
                let (mlo, mhi) = self.rq_wave_ballot(bit)?;
                self.write_sgpr(sr, mlo);
                if self.wave64 {
                    self.write_sgpr(sr.saturating_add(1), mhi);
                }
            }

            for &(r, var) in &inv_vars {
                let v = self.b.load(u32_ty, var);
                self.rq_write_reg_raw(r, v);
            }
            for &(r, var) in &fwd_vars {
                if matches!(r, Reg::S(_)) {
                    let v = self.b.load(u32_ty, var);
                    self.rq_write_reg_raw(r, v);
                }
            }
            for ((acc, &var), &restore) in q
                .accumulators
                .iter()
                .zip(&acc_vars)
                .zip(&acc_restores_header)
            {
                if restore {
                    let v = self.b.load(u32_ty, var);
                    self.rq_write_reg_raw(acc.header_reg, v);
                }
            }

            let is_cand_setup = self.b.load(bool_ty, cand_is_tri_var);
            let setup_lbl = self.b.alloc_id();
            let after_setup = self.b.alloc_id();
            self.b.selection_merge(after_setup);
            self.b.branch_cond(is_cand_setup, setup_lbl, after_setup);

            self.b.label(setup_lbl);
            self.invalidate_cache();
            for &(r, var) in &fwd_vars {
                if !matches!(r, Reg::S(_)) {
                    let v = self.b.load(u32_ty, var);
                    self.rq_write_reg_raw(r, v);
                }
            }
            for ((acc, &var), &restore) in q
                .accumulators
                .iter()
                .zip(&acc_vars)
                .zip(&acc_restores_header)
            {
                let v = self.b.load(u32_ty, var);
                if !restore {
                    self.rq_write_reg_raw(acc.header_reg, v);
                }
                for &ir in &acc.in_loop_regs {
                    self.rq_write_reg_raw(ir, v);
                }
            }

            let c_cand = self.b.const_u32(RQ_INTERSECTION_CANDIDATE);
            let cand_t = self.rq_t_bits(rq_var, c_cand);
            self.rq_write_reg_raw(cb.cand_t_reg, cand_t);

            let front = self.rq_front_face(rq_var, c_cand);
            let pos1 = self.b.const_u32(1.0f32.to_bits());
            let neg1 = self.b.const_u32((-1.0f32).to_bits());
            let inv_val = self.b.select(u32_ty, front, pos1, neg1);
            self.rq_write_reg_raw(cb.cand_inv_d_reg, inv_val);
            if let Some(ff_r) = cb.cand_ff_reg {
                let ff_val = self.rq_face_byte(front);
                self.rq_write_reg_raw(ff_r, ff_val);
            }
            if cb.cand_u_reg.is_some() || cb.cand_v_reg.is_some() {
                let bary = self.rq_bary(rq_var, c_cand);
                for (component, reg) in [cb.cand_u_reg, cb.cand_v_reg].into_iter().enumerate() {
                    if let Some(r) = reg {
                        let bits = self.rq_bary_bits(bary, component as u32);
                        self.rq_write_reg_raw(r, bits);
                    }
                }
            }
            let sentinel = self.b.const_u32(query_sentinel(qidx));
            for &r in cb.cand_tri_regs.iter().chain(&cb.cand_inst_regs) {
                self.rq_write_reg_raw(r, sentinel);
            }
            let flag_init = self.b.const_u32(cb.cand_flag_init);
            for &r in &cb.cand_flag_regs {
                self.rq_write_reg_raw(r, flag_init);
            }

            let [tri_old, inst_old, u_old, v_old, ff_old] = cb.committed_old_regs;
            let c_comm = self.b.const_u32(RQ_INTERSECTION_COMMITTED);
            let has_comm = self.rq_is_triangle(rq_var, c_comm, RQ_COMMITTED_TRIANGLE);
            let comm_hit_lbl = self.b.alloc_id();
            let comm_miss_lbl = self.b.alloc_id();
            let comm_merge = self.b.alloc_id();
            self.b.selection_merge(comm_merge);
            self.b.branch_cond(has_comm, comm_hit_lbl, comm_miss_lbl);

            self.b.label(comm_hit_lbl);
            self.invalidate_cache();
            let old_t = self.rq_t_bits(rq_var, c_comm);
            self.rq_write_reg_raw(cb.committed_t_old_reg, old_t);
            for r in [tri_old, inst_old].into_iter().flatten() {
                self.rq_write_reg_raw(r, sentinel);
            }
            if u_old.is_some() || v_old.is_some() {
                let bary = self.rq_bary(rq_var, c_comm);
                for (component, reg) in [u_old, v_old].into_iter().enumerate() {
                    if let Some(r) = reg {
                        let bits = self.rq_bary_bits(bary, component as u32);
                        self.rq_write_reg_raw(r, bits);
                    }
                }
            }
            if let Some(r) = ff_old {
                let front = self.rq_front_face(rq_var, c_comm);
                let face = self.rq_face_byte(front);
                self.rq_write_reg_raw(r, face);
            }
            self.b.branch(comm_merge);

            self.b.label(comm_miss_lbl);
            self.invalidate_cache();
            let tmax_in_val = self.b.load(u32_ty, tmax_in_var);
            self.rq_write_reg_raw(cb.committed_t_old_reg, tmax_in_val);
            for r in [tri_old, inst_old, u_old, v_old].into_iter().flatten() {
                self.rq_write_reg_raw(r, c0);
            }
            if let Some(r) = ff_old {
                let c_ff_byte = self.b.const_u32(0xFF);
                self.rq_write_reg_raw(r, c_ff_byte);
            }
            self.b.branch(comm_merge);

            self.b.label(comm_merge);
            self.b.branch(after_setup);

            self.b.label(after_setup);
            self.invalidate_cache();

            self.b.store(commit_var, c_false);
            let capture = match cb.commit_decision {
                CommitDecision::Mask {
                    mask_reg,
                    at_offset,
                    invert,
                } => Some((mask_reg, at_offset, invert, commit_var)),
                CommitDecision::Always | CommitDecision::Never => None,
            };
            self.lower_callback_body(&cb.body, capture, cand_is_tri_var)?;

            let is_cand_post = self.b.load(bool_ty, cand_is_tri_var);
            let post_lbl = self.b.alloc_id();
            let after_post = self.b.alloc_id();
            self.b.selection_merge(after_post);
            self.b.branch_cond(is_cand_post, post_lbl, after_post);

            self.b.label(post_lbl);
            self.invalidate_cache();
            if self.sun.is_some()
                && let Some(walk) = self.rq.sun_walk(qidx)
            {
                self.sun_decide(walk, rq_var, commit_var)?;
            }
            let should_commit = match cb.commit_decision {
                CommitDecision::Always => c_true,
                CommitDecision::Never => c_false,
                CommitDecision::Mask { .. } => self.b.load(bool_ty, commit_var),
            };
            let do_commit = self.b.alloc_id();
            let after_commit = self.b.alloc_id();
            self.b.selection_merge(after_commit);
            self.b.branch_cond(should_commit, do_commit, after_commit);

            self.b.label(do_commit);
            self.b.emit(OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR, &[rq_var]);
            if cb.abort_on_commit {
                self.b.emit(OP_RAY_QUERY_TERMINATE_KHR, &[rq_var]);
                self.b.store(lane_more_var, c_false);
            }
            self.b.branch(after_commit);

            self.b.label(after_commit);
            self.invalidate_cache();
            for (acc, &var) in q.accumulators.iter().zip(&acc_vars) {
                let next_v = self.rq_read_reg(acc.next_reg);
                self.b.store(var, next_v);
            }
            self.b.branch(after_post);

            self.b.label(after_post);
            self.invalidate_cache();

            let orig_lo = self.b.load(u32_ty, saved_exec_lo_var);
            self.write_sgpr(126, orig_lo);
            if let Some(hi_var) = saved_exec_hi_var {
                let orig_hi = self.b.load(u32_ty, hi_var);
                self.write_sgpr(127, orig_hi);
            }
            self.b.branch(after_cb);

            self.b.label(after_cb);
            self.b.branch(loop_cont);

            self.b.label(loop_cont);
            self.invalidate_cache();
            if let Some(val) = cb_clobber_val {
                for &v in &cb_clobber_vgprs {
                    let slot = self.vgpr_var(v);
                    self.b.write_register(slot, val);
                }
            }
            self.b.branch(loop_hdr);

            self.b.label(loop_merge);
            self.invalidate_cache();

            for &(r, var) in &inv_vars {
                let v = self.b.load(u32_ty, var);
                self.rq_write_reg_raw(r, v);
            }
            for ((acc, &var), &restore) in q
                .accumulators
                .iter()
                .zip(&acc_vars)
                .zip(&acc_restores_header)
            {
                if restore {
                    let v = self.b.load(u32_ty, var);
                    self.rq_write_reg_raw(acc.header_reg, v);
                }
            }
        } else {
            let trace_lbl = self.b.alloc_id();
            let after_trace = self.b.alloc_id();
            self.b.selection_merge(after_trace);
            self.b.branch_cond(can_trace, trace_lbl, after_trace);

            self.b.label(trace_lbl);
            self.rq_initialize(rq_var, host_tlas_bda, ray);
            let p_hdr = self.b.alloc_id();
            let p_cont = self.b.alloc_id();
            let p_merge = self.b.alloc_id();
            self.b.branch(p_hdr);
            self.b.label(p_hdr);
            let more = self
                .b
                .emit_res(OP_RAY_QUERY_PROCEED_KHR, bool_ty, &[rq_var]);
            let limit = self.ray_limit(None);
            let (within, turn) = self.within_limit(more, limit);
            self.b.loop_merge(p_merge, p_cont);
            self.b.branch_cond(within, p_cont, p_merge);
            self.b.label(p_cont);
            self.b.branch(p_hdr);
            self.b.label(p_merge);
            self.report_ended_loop(more, turn.as_ref());
            self.b.branch(after_trace);

            self.b.label(after_trace);
            self.invalidate_cache();
        }

        let act_now = self.b.load(bool_ty, lane_active_var);
        let lo_lbl = self.b.alloc_id();
        let after_lo = self.b.alloc_id();
        self.b.selection_merge(after_lo);
        self.b.branch_cond(act_now, lo_lbl, after_lo);

        self.b.label(lo_lbl);
        self.invalidate_cache();

        let valid_tlas_now = self.b.load(bool_ty, valid_tlas_var);
        let has_hit_var = self.rq_local(bool_ty, c_false, c_false);
        let chk_hit = self.b.alloc_id();
        let after_chk_hit = self.b.alloc_id();
        self.b.selection_merge(after_chk_hit);
        self.b.branch_cond(valid_tlas_now, chk_hit, after_chk_hit);
        self.b.label(chk_hit);
        let c_comm = self.b.const_u32(RQ_INTERSECTION_COMMITTED);
        let hit_b = self.rq_is_triangle(rq_var, c_comm, RQ_COMMITTED_TRIANGLE);
        self.b.store(has_hit_var, hit_b);
        self.b.branch(after_chk_hit);
        self.b.label(after_chk_hit);
        self.invalidate_cache();

        let has_hit = self.b.load(bool_ty, has_hit_var);
        let sentinel = self.b.const_u32(query_sentinel(qidx));

        for &(reg, kind) in &q.live_outs {
            match kind {
                LiveOutKind::CommittedHitSentinel => {
                    let v = self.b.select(u32_ty, has_hit, sentinel, c0);
                    self.rq_write_reg_raw(reg, v);
                }
                LiveOutKind::IterOverflowZero => {
                    self.rq_write_reg_raw(reg, c0);
                }
                LiveOutKind::Accumulator(k) => {
                    if !(acc_restores_header[k] && reg == q.accumulators[k].header_reg) {
                        let v = self.b.load(u32_ty, acc_vars[k]);
                        self.rq_write_reg_raw(reg, v);
                    }
                }
                _ => {}
            }
        }
        for ((acc, &var), &restore) in q
            .accumulators
            .iter()
            .zip(&acc_vars)
            .zip(&acc_restores_header)
        {
            let mut loaded = None;
            for &r in &acc.out_regs {
                if restore && r == acc.header_reg {
                    continue;
                }
                let v = *loaded.get_or_insert_with(|| self.b.load(u32_ty, var));
                self.rq_write_reg_raw(r, v);
            }
        }

        let needs_hit_getters = q.live_outs.iter().any(|&(_, k)| {
            matches!(
                k,
                LiveOutKind::CommittedRayT
                    | LiveOutKind::CommittedBaryU
                    | LiveOutKind::CommittedBaryV
                    | LiveOutKind::CommittedFrontFace
            )
        });
        if needs_hit_getters {
            let hit_lbl = self.b.alloc_id();
            let miss_lbl = self.b.alloc_id();
            let hm_merge = self.b.alloc_id();
            self.b.selection_merge(hm_merge);
            self.b.branch_cond(has_hit, hit_lbl, miss_lbl);

            self.b.label(hit_lbl);
            self.invalidate_cache();
            let c_comm = self.b.const_u32(RQ_INTERSECTION_COMMITTED);
            let mut bary_cache = None;
            let mut ff_cache = None;
            let mut t_cache = None;
            for &(reg, kind) in &q.live_outs {
                match kind {
                    LiveOutKind::CommittedRayT => {
                        let t_u = *t_cache.get_or_insert_with(|| self.rq_t_bits(rq_var, c_comm));
                        self.rq_write_reg_raw(reg, t_u);
                    }
                    LiveOutKind::CommittedBaryU | LiveOutKind::CommittedBaryV => {
                        let bary = *bary_cache.get_or_insert_with(|| self.rq_bary(rq_var, c_comm));
                        let component = u32::from(kind == LiveOutKind::CommittedBaryV);
                        let bits = self.rq_bary_bits(bary, component);
                        self.rq_write_reg_raw(reg, bits);
                    }
                    LiveOutKind::CommittedFrontFace => {
                        let ff_u = *ff_cache.get_or_insert_with(|| {
                            let front = self.rq_front_face(rq_var, c_comm);
                            self.rq_face_byte(front)
                        });
                        self.rq_write_reg_raw(reg, ff_u);
                    }
                    _ => {}
                }
            }
            self.b.branch(hm_merge);

            self.b.label(miss_lbl);
            self.invalidate_cache();
            let tmax_in_val = self.b.load(u32_ty, tmax_in_var);
            for &(reg, kind) in &q.live_outs {
                if kind == LiveOutKind::CommittedRayT {
                    self.rq_write_reg_raw(reg, tmax_in_val);
                }
            }
            self.b.branch(hm_merge);

            self.b.label(hm_merge);
            self.invalidate_cache();
        }

        self.b.branch(after_lo);
        self.b.label(after_lo);
        self.invalidate_cache();
        self.rq_copy_merged_attrs(qidx);
        Ok(())
    }

    fn lower_callback_body(
        &mut self,
        body: &CallbackBody,
        commit_capture: Option<(u8, usize, bool, u32)>,
        cand_is_tri_var: u32,
    ) -> Result<(), SpirvError> {
        let prev_orig_blk = self.rq_cb_orig_block.take();
        let prev_capture = std::mem::replace(&mut self.rq_cb_commit_capture, commit_capture);
        let prev_cand_tri = self.rq_cb_cand_tri_var.replace(cand_is_tri_var);
        let prev_exec_all = self.exec_all;
        self.exec_all = false;

        let res = match body {
            CallbackBody::Inline { orig_block, insts } => {
                self.rq_cb_orig_block = Some(*orig_block);
                let mut r = Ok(());
                for inst in insts {
                    r = self.lower_inst(inst);
                    if r.is_err() {
                        break;
                    }
                }
                r
            }
            CallbackBody::Blocks { sub_cfg } => self.lower_callback_sub_cfg(sub_cfg),
        };

        self.rq_cb_orig_block = prev_orig_blk;
        self.rq_cb_commit_capture = prev_capture;
        self.rq_cb_cand_tri_var = prev_cand_tri;
        self.exec_all = prev_exec_all;
        res
    }

    fn lower_callback_block(&mut self, sub: &CallbackSubCfg, sub_b: usize) -> Result<(), SpirvError> {
        self.rq_cb_orig_block = Some(sub.orig_block_ids[sub_b]);
        self.exec_all = false;
        for inst in &sub.cfg.blocks[sub_b].insts {
            self.lower_inst(inst)?;
        }
        Ok(())
    }

    /// The condition of the branch that ends `sub_b`. Where each lane decides by its own candidate, a lane that is off
    /// goes with lanes that are on. Paired lanes trade masks across barriers, which all of them have to reach, so they
    /// stay together.
    fn callback_branch_cond(&mut self, sub: &CallbackSubCfg, sub_b: usize, cond_op: &Cond) -> u32 {
        if !sub.lane_branches.contains(&sub_b) || self.w64.active() {
            return self.eval_branch_cond(cond_op);
        }
        let bool_ty = self.b.ty_bool();
        let lo = self.read_sgpr(VCC);
        let hi = if self.wave64 { self.read_sgpr(VCC + 1) } else { self.b.const_u32(0) };
        let on = self.exec_active();
        let mine = self.lane_bit_from_mask(lo, hi);
        let any = self.eval_branch_cond(&Cond::Op("s_cbranch_vccnz"));
        let set = self.b.select(bool_ty, on, mine, any);
        if matches!(cond_op, Cond::Op("s_cbranch_vccz")) {
            self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[set])
        } else {
            set
        }
    }

    /// Before lanes part or meet: keeps whether this lane is on.
    fn callback_leave(&mut self, on_var: Option<u32>) {
        if let Some(on_var) = on_var {
            let on = self.exec_active();
            self.b.store(on_var, on);
        }
    }

    /// After it: makes EXEC the lanes that are here and on. Each way keeps a mask of its own lanes; where ways meet, a
    /// lane would bring that of its own way, and a mask has to be the same for every lane that reads it.
    fn callback_join(&mut self, on_var: Option<u32>) -> Result<(), SpirvError> {
        if let Some(on_var) = on_var {
            let bool_ty = self.b.ty_bool();
            let on = self.b.load(bool_ty, on_var);
            let (lo, hi) = self.rq_wave_ballot(on)?;
            self.write_sgpr(EXEC, lo);
            if self.wave64 {
                self.write_sgpr(EXEC + 1, hi);
            }
        }
        Ok(())
    }

    fn lower_callback_sub_cfg(&mut self, sub: &CallbackSubCfg) -> Result<(), SpirvError> {
        if sub.cfg.blocks.is_empty() {
            return Ok(());
        }
        if sub.cfg.blocks.len() == 1 && matches!(sub.cfg.blocks[0].term, Terminator::End) {
            self.lower_callback_block(sub, 0)?;
            return Ok(());
        }

        let on_var = (!sub.lane_branches.is_empty() && !self.w64.active()).then(|| {
            let bool_ty = self.b.ty_bool();
            let off = self.b.const_bool(false);
            self.b.local_var_init(bool_ty, off)
        });

        let plan = sub.cfg.plan();
        if let CfgPlan::Structured(region) = plan
            && !cb_region_has_end_in_loop(&region, false)
        {
            let wrap_hdr = self.b.alloc_id();
            let wrap_body = self.b.alloc_id();
            let wrap_cont = self.b.alloc_id();
            let cb_done = self.b.alloc_id();
            self.b.branch(wrap_hdr);
            self.b.label(wrap_hdr);
            self.invalidate_cache();
            self.b.loop_merge(cb_done, wrap_cont);
            self.b.branch(wrap_body);
            self.b.label(wrap_body);
            self.invalidate_cache();

            let ended = self.lower_cb_region(&region, sub, cb_done, on_var)?;
            if !ended {
                self.b.branch(cb_done);
            }
            self.b.label(wrap_cont);
            self.b.branch(wrap_hdr);
            self.b.label(cb_done);
            self.invalidate_cache();
            return Ok(());
        }

        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let c0 = self.b.const_u32(0);
        let n_blocks = sub.cfg.blocks.len() as u32;
        let n_blocks_c = self.b.const_u32(n_blocks);
        let end_pc = self.b.const_u32(u32::MAX);
        let cb_pc_var = self.b.local_var_init(u32_ty, c0);
        self.b.store(cb_pc_var, c0);
        self.callback_leave(on_var);

        let loop_hdr = self.b.alloc_id();
        let loop_body = self.b.alloc_id();
        let loop_cont = self.b.alloc_id();
        let loop_merge = self.b.alloc_id();
        self.b.branch(loop_hdr);

        self.b.label(loop_hdr);
        self.invalidate_cache();
        let cur_pc = self.b.load(u32_ty, cb_pc_var);
        let keep = self
            .b
            .emit_res(OP_U_LESS_THAN, bool_ty, &[cur_pc, n_blocks_c]);
        let limit = self.ray_limit(Some((&sub.cfg, 0)));
        let (within, turn) = self.within_limit(keep, limit);
        self.b.loop_merge(loop_merge, loop_cont);
        self.b.branch_cond(within, loop_body, loop_merge);

        self.b.label(loop_body);
        let sw_merge = self.b.alloc_id();
        let def_lbl = self.b.alloc_id();
        let case_lbls: Vec<u32> = (0..sub.cfg.blocks.len())
            .map(|_| self.b.alloc_id())
            .collect();
        let cases: Vec<(u32, u32)> = (0..sub.cfg.blocks.len())
            .map(|i| (i as u32, case_lbls[i]))
            .collect();
        self.b.selection_merge(sw_merge);
        self.b.switch(cur_pc, def_lbl, &cases);

        for (i, blk) in sub.cfg.blocks.iter().enumerate() {
            self.b.label(case_lbls[i]);
            self.invalidate_cache();
            self.callback_join(on_var)?;
            self.lower_callback_block(sub, i)?;
            self.callback_leave(on_var);
            match blk.term {
                Terminator::Jump(t) => {
                    let tc = self.b.const_u32(t as u32);
                    self.b.store(cb_pc_var, tc);
                }
                Terminator::Branch {
                    cond_op,
                    taken,
                    not_taken,
                } => {
                    let cond = self.callback_branch_cond(sub, i, &cond_op);
                    let tc = self.b.const_u32(taken as u32);
                    let fc = self.b.const_u32(not_taken as u32);
                    let next = self.b.select(u32_ty, cond, tc, fc);
                    self.b.store(cb_pc_var, next);
                }
                _ => {
                    self.b.store(cb_pc_var, end_pc);
                }
            }
            self.b.branch(sw_merge);
        }

        self.b.label(def_lbl);
        self.b.store(cb_pc_var, end_pc);
        self.b.branch(sw_merge);

        self.b.label(sw_merge);
        self.b.branch(loop_cont);

        self.b.label(loop_cont);
        self.b.branch(loop_hdr);

        self.b.label(loop_merge);
        self.invalidate_cache();
        self.report_ended_loop(keep, turn.as_ref());
        Ok(())
    }

    fn lower_cb_region(
        &mut self,
        region: &Region,
        sub: &CallbackSubCfg,
        cb_done: u32,
        on_var: Option<u32>,
    ) -> Result<bool, SpirvError> {
        match region {
            Region::Block(b) => {
                self.lower_callback_block(sub, *b)?;
                Ok(false)
            }
            Region::End(b) => {
                self.lower_callback_block(sub, *b)?;
                self.b.branch(cb_done);
                Ok(true)
            }
            Region::Seq(items) => {
                for item in items {
                    if self.lower_cb_region(item, sub, cb_done, on_var)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Region::If {
                header,
                cond_op,
                then_body,
                else_body,
            } => {
                self.lower_callback_block(sub, *header)?;
                let joined = on_var.filter(|_| sub.lane_branches.contains(header));
                self.callback_leave(joined);
                let cond = self.callback_branch_cond(sub, *header, cond_op);
                let merge_lbl = self.b.alloc_id();
                let then_lbl = self.b.alloc_id();
                if let Some(else_r) = else_body {
                    let else_lbl = self.b.alloc_id();
                    self.b.selection_merge(merge_lbl);
                    self.b.branch_cond(cond, then_lbl, else_lbl);

                    self.b.label(then_lbl);
                    self.invalidate_cache();
                    self.callback_join(joined)?;
                    let t_ended = self.lower_cb_region(then_body, sub, cb_done, on_var)?;
                    if !t_ended {
                        self.callback_leave(joined);
                        self.b.branch(merge_lbl);
                    }

                    self.b.label(else_lbl);
                    self.invalidate_cache();
                    self.callback_join(joined)?;
                    let e_ended = self.lower_cb_region(else_r, sub, cb_done, on_var)?;
                    if !e_ended {
                        self.callback_leave(joined);
                        self.b.branch(merge_lbl);
                    }

                    self.b.label(merge_lbl);
                    self.invalidate_cache();
                    if t_ended && e_ended {
                        self.b.unreachable();
                        return Ok(true);
                    }
                    self.callback_join(joined)?;
                } else {
                    self.b.selection_merge(merge_lbl);
                    self.b.branch_cond(cond, then_lbl, merge_lbl);
                    self.b.label(then_lbl);
                    self.invalidate_cache();
                    self.callback_join(joined)?;
                    let t_ended = self.lower_cb_region(then_body, sub, cb_done, on_var)?;
                    if !t_ended {
                        self.callback_leave(joined);
                        self.b.branch(merge_lbl);
                    }
                    self.b.label(merge_lbl);
                    self.invalidate_cache();
                    self.callback_join(joined)?;
                }
                Ok(false)
            }
            Region::Loop(body) => {
                let joined = on_var.filter(|_| cb_region_splits_lanes(body, &sub.lane_branches));
                let hdr = self.b.alloc_id();
                let entry = self.b.alloc_id();
                let cont = self.b.alloc_id();
                let merge = self.b.alloc_id();
                self.b.branch(hdr);
                self.b.label(hdr);
                self.invalidate_cache();
                let limit = self.ray_limit(super::super::wave64::region_entry_block(body).map(|b| (&sub.cfg, b)));
                if let Some(limit) = limit {
                    self.cap_structured_loop(limit, body, [entry, merge, cont]);
                    self.callback_leave(on_var);
                    self.b.branch(merge);
                } else {
                    self.b.loop_merge(merge, cont);
                    self.b.branch(entry);
                }
                self.b.label(entry);
                self.invalidate_cache();
                self.loops.push((merge, cont, false));
                let ended = self.lower_cb_region(body, sub, cb_done, on_var)?;
                if !ended {
                    self.callback_leave(joined);
                    self.b.branch(cont);
                }
                let (_, _, broke) = self.loops.pop().unwrap_or((merge, cont, true));
                self.b.label(cont);
                self.invalidate_cache();
                self.callback_join(joined)?;
                self.b.branch(hdr);
                self.b.label(merge);
                self.invalidate_cache();
                if broke {
                    self.callback_join(joined)?;
                    Ok(false)
                } else if limit.is_some() {
                    self.b.branch(cb_done);
                    Ok(true)
                } else {
                    self.b.unreachable();
                    Ok(true)
                }
            }
            Region::Break => {
                let top = self
                    .loops
                    .last_mut()
                    .ok_or_else(|| SpirvError::Lowering("callback break outside loop".into()))?;
                top.2 = true;
                let merge = top.0;
                self.callback_leave(on_var);
                self.b.branch(merge);
                Ok(true)
            }
            Region::Continue => {
                let cont = self
                    .loops
                    .last()
                    .ok_or_else(|| SpirvError::Lowering("callback continue outside loop".into()))?
                    .1;
                self.callback_leave(on_var);
                self.b.branch(cont);
                Ok(true)
            }
            Region::Return => {
                self.b.branch(cb_done);
                Ok(true)
            }
            Region::Exit(i) => {
                let var = self.exit_var();
                let v = self.b.const_u32(*i);
                self.b.store(var, v);
                let top = self
                    .loops
                    .last_mut()
                    .ok_or_else(|| SpirvError::Lowering("callback exit outside loop".into()))?;
                top.2 = true;
                let merge = top.0;
                self.callback_leave(on_var);
                self.b.branch(merge);
                Ok(true)
            }
            Region::Dispatch(arms) => {
                let var = self.exit_var();
                let u32_ty = self.b.ty_u32();
                let sel = self.b.load(u32_ty, var);
                let merge_lbl = self.b.alloc_id();
                let labels: Vec<u32> = (0..arms.len()).map(|_| self.b.alloc_id()).collect();
                let def_lbl = labels[0];
                let cases: Vec<(u32, u32)> = (1..arms.len())
                    .map(|i| (i as u32, labels[i]))
                    .collect();
                self.callback_leave(on_var);
                self.b.selection_merge(merge_lbl);
                self.b.switch(sel, def_lbl, &cases);
                let mut all_ended = true;
                for (i, arm) in arms.iter().enumerate() {
                    self.b.label(labels[i]);
                    self.invalidate_cache();
                    self.callback_join(on_var)?;
                    let ended = self.lower_cb_region(arm, sub, cb_done, on_var)?;
                    if !ended {
                        all_ended = false;
                        self.callback_leave(on_var);
                        self.b.branch(merge_lbl);
                    }
                }
                self.b.label(merge_lbl);
                self.invalidate_cache();
                if all_ended {
                    self.b.unreachable();
                    Ok(true)
                } else {
                    self.callback_join(on_var)?;
                    Ok(false)
                }
            }
        }
    }

    pub(crate) fn rq_capture_callback_commit(&mut self, inst_offset: usize) {
        let Some((mask_reg, at_offset, invert, commit_var)) = self.rq_cb_commit_capture else {
            return;
        };
        if inst_offset != at_offset {
            return;
        }
        let bool_ty = self.b.ty_bool();
        let c0 = self.b.const_u32(0);
        let m_lo = self.read_sgpr(mask_reg);
        let m_hi = if self.wave64 {
            self.read_sgpr(mask_reg.saturating_add(1))
        } else {
            c0
        };
        let mut bit = self.lane_bit_from_mask(m_lo, m_hi);
        if invert {
            bit = self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[bit]);
        }
        let act = self.exec_active();
        let prev = self.b.load(bool_ty, commit_var);
        let next = self.b.select(bool_ty, act, bit, prev);
        self.b.store(commit_var, next);
    }

    pub(crate) fn emit_rq_merge_snapshot(&mut self, block_id: usize) {
        let Some(midxs) = self.rq.merged_by_block.get(&block_id).cloned() else {
            return;
        };
        for midx in midxs {
            let inst_reg = self.rq.merged_queries[midx].inst_reg;
            let val = self.read_vgpr(inst_reg);
            let sel_var = self.rq_merge_sel_var(midx);
            self.b.store(sel_var, val);
        }
    }

    pub(crate) fn emit_rq_attr_load(
        &mut self,
        fields: &Fields,
        al: AttrLoad,
    ) -> Result<(), SpirvError> {
        let Fields::Flat {
            dst: Some(Operand::Vector {
                reg: dst_reg,
                dwords,
            }),
            ..
        } = *fields
        else {
            return Err(SpirvError::Lowering(
                "lifted ray-query attr load has no vector dst".into(),
            ));
        };

        if let AttrKind::ConstU32(k) = al.kind {
            let kv = self.b.const_u32(k);
            self.write_vgpr(dst_reg, kv);
            return Ok(());
        }

        let u32_ty = self.b.ty_u32();
        let c0 = self.b.const_u32(0);
        let n_words = usize::from(dwords).clamp(1, 4);
        let out_vars: Vec<u32> = (0..n_words)
            .map(|_| self.rq_local(u32_ty, c0, c0))
            .collect();

        match al.source {
            AttrSource::Single(qidx) => {
                self.emit_rq_attr_from_handle(qidx, al.candidate, al.kind, &out_vars);
            }
            AttrSource::Merged(midx) => {
                let queries = self.rq.merged_queries[midx].queries.clone();
                let sel_var = self.rq_merge_sel_var(midx);
                let sel = self.b.load(u32_ty, sel_var);
                let sw_merge = self.b.alloc_id();
                let def_lbl = self.b.alloc_id();
                let case_lbls: Vec<u32> = (0..queries.len()).map(|_| self.b.alloc_id()).collect();
                let cases: Vec<(u32, u32)> = queries
                    .iter()
                    .enumerate()
                    .map(|(i, &qidx)| (query_sentinel(qidx), case_lbls[i]))
                    .collect();
                self.b.selection_merge(sw_merge);
                self.b.switch(sel, def_lbl, &cases);
                for (i, &qidx) in queries.iter().enumerate() {
                    self.b.label(case_lbls[i]);
                    self.invalidate_cache();
                    let copies = self.rq_merged_attr_vars(qidx, al.kind);
                    for (&dst, &src) in out_vars.iter().zip(&copies) {
                        let v = self.b.load(u32_ty, src);
                        self.b.store(dst, v);
                    }
                    self.b.branch(sw_merge);
                }
                self.b.label(def_lbl);
                self.b.branch(sw_merge);
                self.b.label(sw_merge);
                self.invalidate_cache();
            }
        }

        for (k, &var) in out_vars.iter().enumerate() {
            let val = self.b.load(u32_ty, var);
            self.write_vgpr(dst_reg.saturating_add(k as u8), val);
        }
        Ok(())
    }

    fn emit_rq_attr_from_handle(&mut self, qidx: usize, candidate: bool, kind: AttrKind, out_vars: &[u32]) {
        let mut vars = [0; 4];
        vars[..out_vars.len()].copy_from_slice(out_vars);
        self.emit_rq_attrs_from_handle(qidx, candidate, &[(kind, vars)]);
    }

    fn emit_rq_attrs_from_handle(&mut self, qidx: usize, candidate: bool, reads: &[(AttrKind, [u32; 4])]) {
        let rq_var = self.rq_var(qidx);
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let inter = self.b.const_u32(if candidate {
            RQ_INTERSECTION_CANDIDATE
        } else {
            RQ_INTERSECTION_COMMITTED
        });

        if candidate {
            let Some(cand_var) = self.rq_cb_cand_tri_var else {
                return;
            };
            let is_cand = self.b.load(bool_ty, cand_var);
            let hit_lbl = self.b.alloc_id();
            let merge_lbl = self.b.alloc_id();
            self.b.selection_merge(merge_lbl);
            self.b.branch_cond(is_cand, hit_lbl, merge_lbl);

            self.b.label(hit_lbl);
            self.invalidate_cache();
            self.emit_rq_attr_getters(rq_var, inter, reads);
            self.b.branch(merge_lbl);
            self.b.label(merge_lbl);
            self.invalidate_cache();
            return;
        }

        let rq_inited_var = self.rq_inited_var(qidx);
        let expected_tri = self.b.const_u32(RQ_COMMITTED_TRIANGLE);
        let inited = self.b.load(bool_ty, rq_inited_var);
        let check_lbl = self.b.alloc_id();
        let outer_merge = self.b.alloc_id();
        self.b.selection_merge(outer_merge);
        self.b.branch_cond(inited, check_lbl, outer_merge);

        self.b.label(check_lbl);
        self.invalidate_cache();
        let cur_ty = self.b.emit_res(
            OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
            u32_ty,
            &[rq_var, inter],
        );
        let is_tri = self.b.emit_res(OP_I_EQUAL, bool_ty, &[cur_ty, expected_tri]);
        let hit_lbl = self.b.alloc_id();
        let merge_lbl = self.b.alloc_id();
        self.b.selection_merge(merge_lbl);
        self.b.branch_cond(is_tri, hit_lbl, merge_lbl);

        self.b.label(hit_lbl);
        self.invalidate_cache();
        self.emit_rq_attr_getters(rq_var, inter, reads);
        self.b.branch(merge_lbl);
        self.b.label(merge_lbl);
        self.b.branch(outer_merge);
        self.b.label(outer_merge);
        self.invalidate_cache();
    }

    fn rq_store_getter(&mut self, op: u32, rq_var: u32, inter: u32, out: u32) {
        let u32_ty = self.b.ty_u32();
        let v = self.b.emit_res(op, u32_ty, &[rq_var, inter]);
        self.b.store(out, v);
    }

    fn emit_rq_attr_getters(&mut self, rq_var: u32, inter: u32, reads: &[(AttrKind, [u32; 4])]) {
        let (mut matrix, mut corners) = (None, None);
        for (kind, out_vars) in reads {
            let out_vars: Vec<u32> = out_vars.iter().copied().filter(|&var| var != 0).collect();
            self.emit_rq_attr_getter(rq_var, inter, *kind, &out_vars, (&mut matrix, &mut corners));
        }
    }

    /// `matrix` and `corners` are the ones already read in this block.
    fn emit_rq_attr_getter(
        &mut self,
        rq_var: u32,
        inter: u32,
        kind: AttrKind,
        out_vars: &[u32],
        (matrix, corners): (&mut Option<u32>, &mut Option<u32>),
    ) {
        let u32_ty = self.b.ty_u32();
        let f32_ty = self.b.ty_f32();
        match kind {
            AttrKind::InstanceId => self.rq_store_getter(
                OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR,
                rq_var,
                inter,
                out_vars[0],
            ),
            AttrKind::InstanceIndex => self.rq_store_getter(
                OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR,
                rq_var,
                inter,
                out_vars[0],
            ),
            AttrKind::InstanceContribution => self.rq_store_getter(
                OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_SBT_OFFSET_KHR,
                rq_var,
                inter,
                out_vars[0],
            ),
            AttrKind::GeometryIndexShl8 => {
                let g = self.b.emit_res(
                    OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR,
                    u32_ty,
                    &[rq_var, inter],
                );
                let c8 = self.b.const_u32(8);
                let shl = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[g, c8]);
                self.b.store(out_vars[0], shl);
            }
            AttrKind::PrimitiveIndex => self.rq_store_getter(
                OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR,
                rq_var,
                inter,
                out_vars[0],
            ),
            AttrKind::ObjToWorldRow(row) => {
                let mat_ty = self.b.ty_mat4x3_f32();
                let o2w = *matrix.get_or_insert_with(|| {
                    self.b.emit_res(OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR, mat_ty, &[rq_var, inter])
                });
                let r = u32::from(row.min(2));
                for (col, &var) in out_vars.iter().enumerate().take(4) {
                    let f = self.b.composite_extract_chain(f32_ty, o2w, &[col as u32, r]);
                    let u = self.b.bitcast(u32_ty, f);
                    self.b.store(var, u);
                }
            }
            AttrKind::TriVertex(vidx) => {
                self.rq_enable_position_fetch();
                let vec3_ty = self.b.ty_vec(f32_ty, 3);
                let arr3_ty = self.b.ty_array(vec3_ty, 3);
                let verts = *corners.get_or_insert_with(|| {
                    self.b.emit_res(
                        OP_RAY_QUERY_GET_INTERSECTION_TRIANGLE_VERTEX_POSITIONS_KHR,
                        arr3_ty,
                        &[rq_var, inter],
                    )
                });
                let v = u32::from(vidx.min(2));
                for (comp, &var) in out_vars.iter().enumerate().take(3) {
                    let f = self.b.composite_extract_chain(f32_ty, verts, &[v, comp as u32]);
                    let u = self.b.bitcast(u32_ty, f);
                    self.b.store(var, u);
                }
            }
            AttrKind::ConstU32(k) => {
                let kv = self.b.const_u32(k);
                self.b.store(out_vars[0], kv);
            }
        }
    }
}

/// Whether lanes part inside `region` by their own candidates.
fn cb_region_splits_lanes(region: &Region, lane_branches: &HashSet<usize>) -> bool {
    match region {
        Region::Seq(items) | Region::Dispatch(items) => items.iter().any(|r| cb_region_splits_lanes(r, lane_branches)),
        Region::If { header, then_body, else_body, .. } => {
            lane_branches.contains(header)
                || cb_region_splits_lanes(then_body, lane_branches)
                || else_body.as_ref().is_some_and(|e| cb_region_splits_lanes(e, lane_branches))
        }
        Region::Loop(body) => cb_region_splits_lanes(body, lane_branches),
        _ => false,
    }
}

fn cb_region_has_end_in_loop(region: &Region, in_loop: bool) -> bool {
    match region {
        Region::End(_) | Region::Return => in_loop,
        Region::Block(_) | Region::Break | Region::Continue | Region::Exit(_) => false,
        Region::Seq(items) | Region::Dispatch(items) => {
            items.iter().any(|r| cb_region_has_end_in_loop(r, in_loop))
        }
        Region::If {
            then_body,
            else_body,
            ..
        } => {
            cb_region_has_end_in_loop(then_body, in_loop)
                || else_body
                    .as_ref()
                    .is_some_and(|e| cb_region_has_end_in_loop(e, in_loop))
        }
        Region::Loop(body) => cb_region_has_end_in_loop(body, true),
    }
}

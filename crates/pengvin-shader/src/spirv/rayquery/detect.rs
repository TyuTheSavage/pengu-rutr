
use super::*;

pub(super) enum RawInstanceMask {
    Const(u8),
    Value(Value),
    ValueShr24(Value),
}

pub(super) struct TlasInfo {
    pub base_lo_val: Option<Value>,
    pub base_hi_val: Option<Value>,
    pub tlas_lo_vals: HashSet<Value>,
    pub tlas_shr8_lo_vals: HashSet<Value>,
}

pub(super) struct SurvivingMeta {
    pub tlas_shr8_lo_vals: HashSet<Value>,
    pub tlas_lo_vals: HashSet<Value>,
    pub committed_inst_vals: HashSet<Value>,
    pub committed_tri_vals: HashSet<Value>,
}

pub(super) struct Ray {
    pub tmax_val: Value,
    pub tmax_phi: Option<Value>,
    pub origin_vals: [Value; 3],
    pub dir_vals: [Value; 3],
}

pub(super) struct Bvh32Walk {
    pub active_mask: Option<Value>,
    pub root_load: Option<Site>,
    pub preloop_regs: Vec<Value>,
    pub preloop_dead: Vec<Site>,
}

pub(super) struct LoopCandidate {
    pub header: usize,
    pub exit: usize,
    pub loop_blocks: HashSet<usize>,
    pub entry_preds: Vec<usize>,
    pub ray: Ray,
    pub tlas_info: TlasInfo,
    pub inst_block_info: InstanceBlockInfo,
    pub tri_info: TriHitInfo,
    pub const_ray_flags: u32,
    pub bvh32: Option<Bvh32Walk>,
}

pub(super) struct FinalizedCandidate {
    pub live_outs: Vec<(Value, LiveOutKind)>,
    pub accumulators: Vec<RawAccumulator>,
    pub attr_loads: Vec<(Site, AttrLoad)>,
    pub dead_sites: Vec<(Site, u32)>,
    pub committed_inst_vals: HashSet<Value>,
    pub committed_tri_vals: HashSet<Value>,
}

pub(super) fn bvh_count(ir: &SsaProg, blocks: &HashSet<usize>) -> usize {
    blocks
        .iter()
        .flat_map(|&b| ir.blocks[b].insts.iter())
        .filter(|i| i.name().starts_with("image_bvh"))
        .count()
}

fn entry_preds(ir: &SsaProg, header: usize, blocks: &HashSet<usize>) -> Result<Vec<usize>, String> {
    let preds: Vec<usize> = ir.blocks[header]
        .preds
        .iter()
        .copied()
        .filter(|q| !blocks.contains(q) && ir.rpo[*q] != usize::MAX)
        .collect();
    if preds.is_empty() {
        return Err("no reachable entry predecessor outside the walk loop".to_owned());
    }
    Ok(preds)
}

fn exit_edges(ir: &SsaProg, blocks: &HashSet<usize>) -> Result<Vec<(usize, usize)>, String> {
    let mut edges = Vec::new();
    for &b in blocks {
        match ir.blocks[b].term {
            Terminator::Jump(t) if !blocks.contains(&t) => edges.push((b, t)),
            Terminator::Branch {
                taken, not_taken, ..
            } => {
                if !blocks.contains(&taken) {
                    edges.push((b, taken));
                }
                if !blocks.contains(&not_taken) && not_taken != taken {
                    edges.push((b, not_taken));
                }
            }
            Terminator::End | Terminator::IndirectJump { .. } | Terminator::Call { .. } => {
                return Err(format!("block B{b} exits/calls inside the walk loop"));
            }
            _ => {}
        }
    }
    Ok(edges)
}

fn bvh_addr(inst: &SsaInst, words: usize) -> Result<Vec<Value>, String> {
    let Fields::Image { addr, .. } = &inst.fields else {
        return Err("bvh is not an image instruction".to_owned());
    };
    let regs: Vec<u8> = addr.iter().flat_map(vector_regs).collect();
    if regs.len() != words {
        return Err(format!("expected {words} addr VGPRs, got {}", regs.len()));
    }
    regs.iter()
        .map(|&r| {
            inst.read(Reg::V(r))
                .ok_or_else(|| format!("missing v{r} read"))
        })
        .collect()
}

fn bvh_result(inst: &SsaInst) -> Result<[Value; 4], String> {
    let Fields::Image {
        data: Operand::Vector { reg, .. },
        ..
    } = inst.fields
    else {
        return Err("bvh result is not vector".to_owned());
    };
    written_quad(inst, reg).ok_or_else(|| "missing bvh dst".to_owned())
}

fn written_quad(inst: &SsaInst, reg: u8) -> Option<[Value; 4]> {
    let [a, b, c, d] = [0, 1, 2, 3].map(|k| inst.write(Reg::V(reg.saturating_add(k))));
    Some([a?, b?, c?, d?])
}

fn trace_ray(
    ir: &SsaProg,
    addr: &[Value],
    node_words: usize,
    header: usize,
    loop_blocks: &HashSet<usize>,
) -> Result<Ray, String> {
    let input = |k: usize| {
        ir.trace_ray_input(addr[node_words + k], header, loop_blocks)
            .ok_or_else(|| format!("cannot trace ray input {k} to the walk header"))
    };
    let (tmax_val, tmax_is_phi) = input(0)?;
    let mut origin_vals = [Value(0); 3];
    let mut dir_vals = [Value(0); 3];
    for c in 0..3 {
        origin_vals[c] = input(1 + c)?.0;
        dir_vals[c] = input(4 + c)?.0;
    }
    Ok(Ray {
        tmax_val,
        tmax_phi: tmax_is_phi.then_some(tmax_val),
        origin_vals,
        dir_vals,
    })
}

#[allow(clippy::too_many_arguments)]
fn walk_candidate(
    ir: &SsaProg,
    ex: &ExecInfo,
    (header, exit): (usize, usize),
    loop_blocks: HashSet<usize>,
    entry_preds: Vec<usize>,
    ray: Ray,
    bvh_res: [Value; 4],
    tlas_info: TlasInfo,
    leaf_info: &LeafFetchInfo,
    inst_block_info: InstanceBlockInfo,
    bvh32: Option<Bvh32Walk>,
) -> Result<LoopCandidate, String> {
    let tri_info = find_triangle_hit_info(
        ir,
        ex,
        header,
        &loop_blocks,
        bvh_res,
        ray.tmax_phi,
        leaf_info,
        &inst_block_info,
    )?;

    let mut const_ray_flags = inst_block_info.cull_flags;
    if tri_info.callback.is_none() {
        const_ray_flags |= if tri_info.cull_non_opaque {
            ray_flag::CULL_NON_OPAQUE
        } else if tri_info.cull_opaque {
            ray_flag::CULL_OPAQUE
        } else {
            ray_flag::FORCE_OPAQUE
        };
    } else {
        const_ray_flags |= inst_block_info.opacity_flags;
    }
    if tri_info.accept_first_hit {
        const_ray_flags |= ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH;
    }

    Ok(LoopCandidate {
        header,
        exit,
        loop_blocks,
        entry_preds,
        ray,
        tlas_info,
        inst_block_info,
        tri_info,
        const_ray_flags,
        bvh32,
    })
}

pub(super) fn analyze_bvh64_structure(
    ir: &SsaProg,
    ex: &ExecInfo,
    bvh_site: Site,
    claimed_blocks: &HashSet<usize>,
) -> Result<LoopCandidate, String> {
    let (header, loop_blocks) = ir
        .innermost_loop_containing(bvh_site.0)
        .ok_or_else(|| "not inside a natural loop".to_owned())?;
    if loop_blocks.iter().any(|b| claimed_blocks.contains(b)) {
        return Err("overlaps an already-lifted loop".to_owned());
    }
    let count = bvh_count(ir, &loop_blocks);
    if count != 1 {
        return Err(format!("loop contains {count} image_bvh instructions"));
    }

    let entry_preds = entry_preds(ir, header, &loop_blocks)?;
    let exits = exit_edges(ir, &loop_blocks)?;
    if exits.len() != 1 {
        return Err(format!("expected 1 loop exit edge, found {exits:?}"));
    }
    let (latch, exit) = exits[0];
    let latch_succs = match ir.blocks[latch].term {
        Terminator::Branch {
            taken, not_taken, ..
        } => [taken, not_taken],
        _ => return Err("latch is not a conditional branch".to_owned()),
    };
    if !latch_succs.iter().any(|s| loop_blocks.contains(s)) {
        return Err("exit latch does not stay in loop".to_owned());
    }

    let bvh_inst = ir.inst(bvh_site);
    let addr = bvh_addr(bvh_inst, 12)?;
    let bvh_res = bvh_result(bvh_inst)?;
    let ray = trace_ray(ir, &addr, 2, header, &loop_blocks)?;
    let tlas_info = trace_tlas_source(ir, addr[0], header, &loop_blocks)?;
    let leaf_info = find_leaf_fetch_info(ir, bvh_site, header, &loop_blocks)?;
    let inst_block_info = find_instance_block_info(ir, &leaf_info, &loop_blocks, None)?;

    walk_candidate(
        ir,
        ex,
        (header, exit),
        loop_blocks,
        entry_preds,
        ray,
        bvh_res,
        tlas_info,
        &leaf_info,
        inst_block_info,
        None,
    )
}

pub(super) fn analyze_bvh32_structure(
    ir: &SsaProg,
    ex: &ExecInfo,
    outer_bvh: Site,
    outer_header: usize,
    mut outer_blocks: HashSet<usize>,
    claimed_blocks: &HashSet<usize>,
) -> Result<LoopCandidate, String> {
    if outer_blocks.iter().any(|b| claimed_blocks.contains(b)) {
        return Err("overlaps an already-lifted loop".to_owned());
    }
    let mut inner_bvh_opt = None;
    for &b in &outer_blocks {
        for (i, inst) in ir.blocks[b].insts.iter().enumerate() {
            if inst.name() == "image_bvh_intersect_ray" && (b, i) != outer_bvh {
                inner_bvh_opt = Some((b, i));
            }
        }
    }
    let inner_bvh = inner_bvh_opt.ok_or("cannot find inner image_bvh_intersect_ray")?;
    let (_inner_header, inner_blocks) = ir
        .innermost_loop_containing(inner_bvh.0)
        .ok_or("inner image_bvh_intersect_ray not inside a natural loop")?;
    if !inner_blocks.is_subset(&outer_blocks) || inner_blocks.len() >= outer_blocks.len() {
        return Err("inner bvh32 loop is not strictly nested inside outer loop".to_owned());
    }

    loop {
        let mut to_add = Vec::new();
        for &b in &outer_blocks {
            for &t in &ir.blocks[b].succs {
                if outer_blocks.contains(&t) || claimed_blocks.contains(&t) {
                    continue;
                }
                if let Terminator::Jump(next) = ir.blocks[t].term
                    && next != t
                    && !outer_blocks.contains(&next)
                    && ir.blocks[t].preds.iter().all(|pr| outer_blocks.contains(pr))
                    && ir.blocks[t]
                        .insts
                        .iter()
                        .all(|inst| matches!(inst.name(), "s_branch" | "s_nop"))
                {
                    to_add.push(t);
                }
            }
        }
        if to_add.is_empty() {
            break;
        }
        for t in to_add {
            outer_blocks.insert(t);
        }
    }

    let entry_preds = entry_preds(ir, outer_header, &outer_blocks)?;
    let exits = exit_edges(ir, &outer_blocks)?;
    let Some(&(_, exit)) = exits.first() else {
        return Err("outer bvh32 loop has no exit edge".to_owned());
    };
    if !exits.iter().all(|&(_, t)| t == exit) {
        return Err(format!(
            "outer bvh32 loop exits to multiple targets: {exits:?}"
        ));
    }

    let outer_inst = ir.inst(outer_bvh);
    let outer_addr = bvh_addr(outer_inst, 11)?;
    let Fields::Image {
        rsrc: outer_rsrc, ..
    } = &outer_inst.fields
    else {
        return Err("outer bvh32 not an image instruction".to_owned());
    };
    let outer_rsrc_lo =
        read_op_word(outer_inst, outer_rsrc, 0).ok_or("missing outer bvh32 rsrc word 0")?;
    let outer_rsrc_hi =
        read_op_word(outer_inst, outer_rsrc, 1).ok_or("missing outer bvh32 rsrc word 1")?;

    let inner_inst = ir.inst(inner_bvh);
    let inner_bvh_res = bvh_result(inner_inst)?;
    let inner_v_node = bvh_addr(inner_inst, 11)?[0];

    let ray = trace_ray(ir, &outer_addr, 1, outer_header, &outer_blocks)?;

    let s_node_raw = ir.strip_mov(outer_addr[0]);
    let s_node_phi = ir
        .trace_to_header_phi(s_node_raw, outer_header, &outer_blocks)
        .ok_or("cannot trace outer bvh32 s_node to outer_header PHI")?;

    let (active_mask, mut preloop_regs) =
        find_bvh32_active_mask_and_preloop(ir, ex, outer_header, &outer_blocks);

    let (tlas_info, root_load) = trace_tlas_source_bvh32(
        ir,
        outer_rsrc_lo,
        outer_rsrc_hi,
        s_node_phi,
        outer_header,
        &outer_blocks,
    )?;

    let mut preloop_dead: Vec<Site> = Vec::new();
    let mut wl_seen: HashSet<Site> = HashSet::new();
    for phi in &ir.blocks[outer_header].phis {
        if matches!(phi.reg, Reg::V(_))
            && let Some(ev) = ir.header_phi_entry_val(phi.value, &outer_blocks)
        {
            preloop_regs.push(ev);
            let mut wl_work = vec![ev];
            while let Some(v) = wl_work.pop() {
                if let Some(&s) = ir.def_inst.get(&v)
                    && !outer_blocks.contains(&s.0)
                    && ir.inst(s).name() == "v_writelane_b32"
                    && wl_seen.insert(s)
                {
                    let only_chain = ir.inst_uses.get(&v).is_none_or(|us| {
                        us.iter().all(|&u| {
                            outer_blocks.contains(&u.0)
                                || wl_seen.contains(&u)
                                || ir.inst(u).name() == "v_writelane_b32"
                        })
                    }) && ir
                        .phi_uses
                        .get(&v)
                        .is_none_or(|ps| ps.iter().all(|&(pb, _)| outer_blocks.contains(&pb)));
                    if only_chain {
                        preloop_dead.push(s);
                        for &(_, rv) in &ir.inst(s).reads {
                            wl_work.push(rv);
                        }
                    }
                }
            }
        }
    }

    let leaf_info = find_leaf_fetch_info_bvh32(
        ir,
        inner_bvh,
        inner_v_node,
        s_node_phi,
        outer_header,
        &outer_blocks,
        &inner_blocks,
    )?;
    let inst_block_info =
        find_instance_block_info(ir, &leaf_info, &outer_blocks, Some(&inner_blocks))?;

    walk_candidate(
        ir,
        ex,
        (outer_header, exit),
        outer_blocks,
        entry_preds,
        ray,
        inner_bvh_res,
        tlas_info,
        &leaf_info,
        inst_block_info,
        Some(Bvh32Walk {
            active_mask,
            root_load,
            preloop_regs,
            preloop_dead,
        }),
    )
}

pub(super) fn finalize_candidate(
    ir: &SsaProg,
    ex: &ExecInfo,
    cand: &LoopCandidate,
    other_skipped: &HashSet<usize>,
    other_dead_sites: &HashSet<Site>,
    other_seeds: &[(Value, usize)],
    meets: &mut Meets,
) -> Result<FinalizedCandidate, String> {
    let (live_outs, accumulators, committed_inst_vals, committed_tri_vals) = classify_live_outs(
        ir,
        ex,
        cand.header,
        &cand.loop_blocks,
        other_skipped,
        other_dead_sites,
        other_seeds,
        cand.ray.tmax_phi,
        &cand.tri_info,
        meets,
    )?;

    let mut attr_loads = Vec::new();
    let mut dead_sites_raw = Vec::new();

    if let Some(cb) = &cand.tri_info.callback {
        let cb_blocks: HashSet<usize> = cb.sites.iter().map(|&(b, _)| b).collect();
        find_candidate_attr_loads(
            ir,
            ex,
            &cb.sites,
            &cb_blocks,
            &cand.tlas_info,
            &cb.cand_insts,
            &cb.cand_tris,
            &mut attr_loads,
            &mut dead_sites_raw,
            meets,
        )?;
    }

    if cand.bvh32.is_none() {
        collect_dead_preloop_sites(
            ir,
            &cand.tlas_info,
            cand.header,
            &cand.loop_blocks,
            &mut dead_sites_raw,
        );
    }

    let dead_sites = dead_sites_raw.into_iter().map(|s| (s, 0u32)).collect();
    Ok(FinalizedCandidate {
        live_outs,
        accumulators,
        attr_loads,
        dead_sites,
        committed_inst_vals,
        committed_tri_vals,
    })
}

pub(super) fn trace_tlas_source(
    ir: &SsaProg,
    bvh_ptr_lo: Value,
    header: usize,
    loop_blocks: &HashSet<usize>,
) -> Result<TlasInfo, String> {
    let add_site = *ir
        .def_inst
        .get(&bvh_ptr_lo)
        .ok_or("bvh ptr_lo has no def inst")?;
    let add_inst = ir.inst(add_site);
    let Fields::Valu(add_v) = &add_inst.fields else {
        return Err("bvh ptr_lo def is not VALU".to_owned());
    };
    let mut cur_base_pair = None;
    for op in &add_v.src {
        if let Some(sv) = read_op(add_inst, op)
            && let Some(&shl_site) = ir.def_inst.get(&sv)
        {
            let shl_inst = ir.inst(shl_site);
            if shl_inst.name() == "v_lshlrev_b64"
                && let Fields::Valu(shl_v) = &shl_inst.fields
                && shl_v.src.len() >= 2
                && const_u32(&shl_v.src[0]) == Some(5)
            {
                let lo = read_op_word(shl_inst, &shl_v.src[1], 0);
                let hi = read_op_word(shl_inst, &shl_v.src[1], 1);
                if let Some(lo_v) = lo {
                    cur_base_pair = Some((lo_v, hi));
                }
            }
        }
    }
    let (cur_base_lo, cur_base_hi) =
        cur_base_pair.ok_or("cannot find v_lshlrev_b64(..., 5) feeding bvh ptr")?;
    let base_lo_phi = ir
        .trace_to_header_phi(cur_base_lo, header, loop_blocks)
        .ok_or("cannot trace cur_base_lo to header PHI")?;
    let base_hi_live = cur_base_hi
        .and_then(|hv| ir.trace_ray_input(hv, header, loop_blocks))
        .map(|(v, _)| v);

    let entry_base = ir
        .header_phi_entry_val(base_lo_phi, loop_blocks)
        .ok_or("cur_base_lo PHI has no entry value")?;
    let tlas_base_lo = ir.strip_mov(entry_base);

    let shr_site = *ir
        .def_inst
        .get(&tlas_base_lo)
        .ok_or("tlas_base_lo has no def")?;
    trace_tlas_from_shr(ir, shr_site, Some(base_lo_phi), base_hi_live)
}

pub(super) fn trace_tlas_source_bvh32(
    ir: &SsaProg,
    rsrc_lo: Value,
    rsrc_hi: Value,
    s_node_phi: Value,
    outer_header: usize,
    outer_blocks: &HashSet<usize>,
) -> Result<(TlasInfo, Option<Site>), String> {
    let base_lo_live = ir
        .trace_ray_input(rsrc_lo, outer_header, outer_blocks)
        .map(|(v, _)| v);
    let base_hi_live = ir
        .trace_ray_input(rsrc_hi, outer_header, outer_blocks)
        .map(|(v, _)| v);

    let mut cur = rsrc_lo;
    let mut visited = HashSet::new();
    let mut shr_site = None;
    for _ in 0..32 {
        if !visited.insert(cur) {
            break;
        }
        if let Some(&(pb, pi)) = ir.def_phi.get(&cur) {
            if pb == outer_header {
                if let Some(ev) = ir.header_phi_entry_val(cur, outer_blocks) {
                    cur = ev;
                    continue;
                }
                break;
            }
            let blk = &ir.blocks[pb];
            let forward = blk
                .preds
                .iter()
                .zip(&blk.phis[pi].args)
                .find(|&(&pr, &a)| ir.rpo[pr] < ir.rpo[pb] && a.0 != u32::MAX)
                .map(|(_, &a)| a);
            if let Some(arg) = forward {
                cur = arg;
                continue;
            }
            break;
        }
        let Some(&site) = ir.def_inst.get(&cur) else {
            break;
        };
        let inst = ir.inst(site);
        match (inst.name(), &inst.fields) {
            ("s_lshr_b64", _) => {
                shr_site = Some(site);
                break;
            }
            ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                if let Some(n) = read_op(inst, &src[0]) {
                    cur = n;
                    continue;
                }
            }
            ("v_mov_b32" | "v_readfirstlane_b32" | "v_readlane_b32", Fields::Valu(val))
                if !val.src.is_empty() =>
            {
                if let Some(n) = read_op(inst, &val.src[0]) {
                    cur = n;
                    continue;
                }
            }
            _ => {}
        }
        break;
    }
    let shr_site = shr_site.ok_or("cannot trace bvh32 rsrc[0] back to s_lshr_b64")?;

    let shr_inst = ir.inst(shr_site);
    let (shr_lo, shr_hi) = match &shr_inst.fields {
        Fields::Sop {
            dst: Some(Operand::Scalar { code, .. }),
            ..
        } => (
            shr_inst.write(Reg::S(*code)),
            shr_inst.write(Reg::S(code.saturating_add(1))),
        ),
        _ => (None, None),
    };
    let final_lo = base_lo_live.or(shr_lo);
    // A second descriptor word the walk makes from a constant holds address bits 40..47 itself. The title then
    // never reads the shift's high word and reuses its register before a later walk of the same structure
    // (CS_RTDistantLODLightShadow: s_mov_b32 s23, s11 ahead of the third walk), so reading that register there
    // puts another value in bits 40..47 of the structure's address.
    let final_hi = match ir.const_val(rsrc_hi) {
        Some(word) if word & 0xff == 0 => None,
        Some(_) => Some(rsrc_hi),
        None => base_hi_live.or(shr_hi),
    };
    let tlas_info = trace_tlas_from_shr(ir, shr_site, final_lo, final_hi)?;

    let mut tlas_root_load = None;
    if let Some(entry_node) = ir.header_phi_entry_val(s_node_phi, outer_blocks) {
        let entry_node = ir.strip_mov(entry_node);
        if let Some(&ls) = ir.def_inst.get(&entry_node)
            && !outer_blocks.contains(&ls.0)
            && ir.inst(ls).name() == "s_load_dword"
        {
            let safe = ir.inst_uses.get(&entry_node).is_none_or(|us| {
                us.iter().all(|&u| {
                    if outer_blocks.contains(&u.0) {
                        return true;
                    }
                    let ui = ir.inst(u);
                    matches!(
                        ui.name(),
                        "s_cmp_gt_i32" | "s_cmp_lt_i32" | "s_cmp_le_i32" | "s_cmp_ge_i32"
                    ) && matches!(&ui.fields, Fields::Sop { src, .. } if src.iter().any(|o| const_u32(o) == Some(0)))
                })
            });
            if safe {
                tlas_root_load = Some(ls);
            }
        }
    }

    Ok((tlas_info, tlas_root_load))
}

const VALUE_COPIES: &[&str] = &[
    "s_mov_b32",
    "v_mov_b32",
    "v_readfirstlane_b32",
    "v_readlane_b32",
];

fn copy_of(ui: &SsaInst, v: Value, movs: &[&str]) -> Option<Value> {
    if ui.name() == "s_mov_b64" {
        let Fields::Sop {
            src,
            dst: Some(Operand::Scalar { code, .. }),
            ..
        } = &ui.fields
        else {
            return None;
        };
        return if src
            .first()
            .is_some_and(|s| read_op_word(ui, s, 0) == Some(v))
        {
            ui.write(Reg::S(*code))
        } else {
            None
        };
    }
    if movs.contains(&ui.name()) {
        primary_write(ui)
    } else {
        None
    }
}

fn copies(
    ir: &SsaProg,
    seeds: impl IntoIterator<Item = Value>,
    movs: &[&str],
    through_phis: bool,
) -> HashSet<Value> {
    ir.forward_closure(seeds, |u, v| copy_of(ir.inst(u), v, movs), |_| through_phis)
}

pub(super) fn trace_tlas_from_shr(
    ir: &SsaProg,
    shr_site: Site,
    base_lo_val: Option<Value>,
    base_hi_val: Option<Value>,
) -> Result<TlasInfo, String> {
    let shr_inst = ir.inst(shr_site);
    if shr_inst.name() != "s_lshr_b64" {
        return Err(format!(
            "expected s_lshr_b64 for tlas_base, got {}",
            shr_inst.name()
        ));
    }
    let Fields::Sop { src, dst, .. } = &shr_inst.fields else {
        return Err("s_lshr_b64 not Sop".to_owned());
    };
    if src.len() < 2 || const_u32(&src[1]) != Some(8) {
        return Err("s_lshr_b64 shift is not 8".to_owned());
    }
    let d0_raw = read_op_word(shr_inst, &src[0], 0).ok_or("missing s_lshr_b64 src lo")?;
    let d0 = ir.strip_mov(d0_raw);

    let is_tlas_mask_lo = |v: Value| -> bool {
        if ir.const_val(v) == Some(0xffff_ff00) {
            return true;
        }
        let Some(&msite) = ir.def_inst.get(&v) else {
            return false;
        };
        let mi = ir.inst(msite);
        mi.name() == "s_bfm_b64"
            && matches!(&mi.fields, Fields::Sop { src, .. } if src.len() >= 2 && const_u32(&src[1]) == Some(8))
    };
    let mut tlas_lo_vals = HashSet::new();
    for &v in &copies(ir, [d0], &["s_mov_b32"], false) {
        for &u in ir.inst_uses.get(&v).into_iter().flatten() {
            let ui = ir.inst(u);
            if ui.name() == "s_and_b32"
                && let Fields::Sop { src, .. } = &ui.fields
                && src.iter().any(|o| const_u32(o) == Some(0xffff_ff00))
                && let Some(w) = primary_write(ui)
            {
                tlas_lo_vals.insert(w);
            } else if ui.name() == "s_and_b64"
                && let Fields::Sop {
                    src,
                    dst: Some(Operand::Scalar { code: dst_reg, .. }),
                    ..
                } = &ui.fields
                && src.len() >= 2
                && other_than(ui, src, v)
                    .and_then(|o| read_op(ui, o))
                    .is_some_and(is_tlas_mask_lo)
                && let Some(w) = ui.write(Reg::S(*dst_reg))
            {
                tlas_lo_vals.insert(w);
            }
        }
    }

    let base_lo0 = match *dst {
        Some(Operand::Scalar { code, .. }) => shr_inst.write(Reg::S(code)),
        _ => None,
    };
    let tlas_shr8_lo_vals = base_lo0
        .map(|base| copies(ir, [base], VALUE_COPIES, false))
        .unwrap_or_default();
    if let Some(base) = base_lo0 {
        for &bv in &copies(ir, [base], VALUE_COPIES, true) {
            for &u in ir.inst_uses.get(&bv).into_iter().flatten() {
                let ui = ir.inst(u);
                if ui.name() == "s_lshl_b64"
                    && let Fields::Sop {
                        src: shl_src,
                        dst: Some(Operand::Scalar { code: shl_dst, .. }),
                        ..
                    } = &ui.fields
                    && shl_src.len() >= 2
                    && const_u32(&shl_src[1]) == Some(8)
                    && read_op_word(ui, &shl_src[0], 0) == Some(bv)
                    && let Some(w) = ui.write(Reg::S(*shl_dst))
                {
                    tlas_lo_vals.insert(w);
                }
            }
        }
    }
    let tlas_lo_vals = copies(ir, tlas_lo_vals, VALUE_COPIES, false);

    Ok(TlasInfo {
        base_lo_val,
        base_hi_val,
        tlas_lo_vals,
        tlas_shr8_lo_vals,
    })
}

pub(super) fn find_bvh32_active_mask_and_preloop(
    ir: &SsaProg,
    ex: &ExecInfo,
    outer_header: usize,
    outer_blocks: &HashSet<usize>,
) -> (Option<Value>, Vec<Value>) {
    let mut preloop_regs = Vec::new();
    let blk = &ir.blocks[outer_header];
    let mut lane_bit_vals: HashSet<Value> = HashSet::new();
    for inst in &blk.insts {
        if inst.name() == "v_lshlrev_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
            && const_u32(&v.src[1]) == Some(1)
            && let Some(w) = primary_write(inst)
        {
            lane_bit_vals.insert(w);
            if let Some(mb) = read_op(inst, &v.src[0]) {
                preloop_regs.push(mb);
            }
        }
    }
    for inst in &blk.insts {
        if inst.name() == "v_and_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
        {
            let a = read_op(inst, &v.src[0]);
            let b = read_op(inst, &v.src[1]);
            let s_act = if b.is_some_and(|x| lane_bit_vals.contains(&x)) {
                a
            } else if a.is_some_and(|x| lane_bit_vals.contains(&x)) {
                b
            } else {
                continue;
            };
            if let Some(sa) = s_act
                && let Some(sa_phi) = ir.trace_to_header_phi(sa, outer_header, outer_blocks)
            {
                // Ensure `sa_phi` is actually an SGPR mask live at `outer_header` entry.
                if matches!(ir.val_reg(sa_phi), Reg::S(_)) {
                    let entry_act = ir.header_phi_entry_val(sa_phi, outer_blocks).unwrap_or(sa_phi);
                    let s_check = ir.strip_mov(entry_act);
                    let is_always_true = ex.masks.get(&s_check) == Some(&Bool::TRUE)
                        && ir.const_val(s_check) == Some(u32::MAX);
                    if !is_always_true {
                        return (Some(sa_phi), preloop_regs);
                    }
                }
            }
        }
    }
    (None, preloop_regs)
}

pub(super) struct LeafFetchInfo {
    pub dw0_vals: HashSet<Value>,
    pub cur_inst_vals: HashSet<Value>,
    pub cur_tri_vals: HashSet<Value>,
    pub tri_dw12_vals: HashSet<Value>,
}

pub(super) fn expand_forward_in_loop(
    ir: &SsaProg,
    root: Value,
    header: usize,
    loop_blocks: &HashSet<usize>,
) -> HashSet<Value> {
    ir.forward_closure(
        [root],
        |u, v| {
            if !loop_blocks.contains(&u.0) {
                return None;
            }
            let ui = ir.inst(u);
            if mov_source(ui) == Some(v) {
                primary_write(ui)
            } else {
                None
            }
        },
        |pb| pb != header && loop_blocks.contains(&pb),
    )
}

pub(super) fn find_leaf_fetch_info_bvh32(
    ir: &SsaProg,
    inner_bvh: Site,
    inner_v_node: Value,
    s_node_phi: Value,
    outer_header: usize,
    outer_blocks: &HashSet<usize>,
    inner_blocks: &HashSet<usize>,
) -> Result<LeafFetchInfo, String> {
    let mut dw0_vals = HashSet::new();
    for &b in outer_blocks {
        if inner_blocks.contains(&b) {
            continue;
        }
        for inst in &ir.blocks[b].insts {
            if inst.name() == "s_load_dwordx4"
                && let Fields::Smem {
                    data: Some(Operand::Scalar { code, .. }),
                    soffset,
                    offset,
                    ..
                } = &inst.fields
                && *offset == 0
                && const_u32(soffset) == Some(0)
                && let Some(d0) = inst.write(Reg::S(*code))
            {
                dw0_vals.extend(expand_forward_in_loop(ir, d0, outer_header, outer_blocks));
            }
        }
    }
    if dw0_vals.is_empty() {
        return Err("no outer s_load_dwordx4 instance fetch in bvh32 loop".to_owned());
    }

    let cur_inst_vals = expand_forward_in_loop(ir, s_node_phi, outer_header, outer_blocks);

    let mut cur_tri_val = None;
    let mut tri_dw12_val = None;
    for &b in inner_blocks {
        if !ir.dominates(inner_bvh.0, b) {
            continue;
        }
        let blk = &ir.blocks[b];
        let mut blk_has_tri_load = false;
        for inst in &blk.insts {
            if inst.name() == "global_load_dword"
                && let Fields::Flat {
                    addr: Some(addr_op),
                    ..
                } = &inst.fields
                && let Some(alo) = read_op_word(inst, addr_op, 0)
            {
                let (_, off) = strip_const_byte_offset(ir, alo, 0);
                if off == 48 {
                    blk_has_tri_load = true;
                    tri_dw12_val = primary_write(inst);
                }
            }
        }
        if blk_has_tri_load {
            for inst in &blk.insts {
                if inst.name() == "v_mov_b32"
                    && let Fields::Valu(v) = &inst.fields
                    && v.src.len() == 1
                    && read_op(inst, &v.src[0]) == Some(inner_v_node)
                {
                    cur_tri_val = primary_write(inst);
                    break;
                }
            }
            if cur_tri_val.is_some() {
                break;
            }
        }
    }
    let cur_tri_val =
        cur_tri_val.ok_or("cannot find inner bvh32 cur_tri copy beside [tri+48] load")?;
    let cur_tri_vals = expand_forward_in_loop(ir, cur_tri_val, outer_header, outer_blocks);
    let tri_dw12_vals = tri_dw12_val
        .map(|v| expand_forward_in_loop(ir, v, outer_header, outer_blocks))
        .unwrap_or_default();

    Ok(LeafFetchInfo {
        dw0_vals,
        cur_inst_vals,
        cur_tri_vals,
        tri_dw12_vals,
    })
}

pub(super) fn find_leaf_fetch_info(
    ir: &SsaProg,
    bvh_site: Site,
    header: usize,
    loop_blocks: &HashSet<usize>,
) -> Result<LeafFetchInfo, String> {
    let mut found = None;
    for &b in loop_blocks {
        if !ir.dominates(bvh_site.0, b) {
            continue;
        }
        let block = &ir.blocks[b];
        let has_leaf_dispatch = block.insts.iter().any(|inst| {
            matches!(inst.name(), "v_cmp_eq_u32" | "v_cmp_eq_i32")
                && matches!(&inst.fields, Fields::Valu(v)
                    if v.src.len() >= 2
                        && (const_u32(&v.src[0]) == Some(6) || const_u32(&v.src[1]) == Some(6)))
        });
        if !has_leaf_dispatch {
            continue;
        }
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.name() == "global_load_dwordx4"
                && matches!(inst.fields, Fields::Flat { offset: 0, .. })
            {
                if found.is_some() {
                    return Err("multiple global_load_dwordx4 inside BVH loop".to_owned());
                }
                found = Some((b, i));
            }
        }
    }
    let load_site = found.ok_or("no global_load_dwordx4 leaf/instance fetch in BVH loop")?;
    let load_inst = ir.inst(load_site);
    let Fields::Flat {
        dst: Some(Operand::Vector { reg, .. }),
        ..
    } = load_inst.fields
    else {
        return Err("leaf global_load_dwordx4 has non-vector dst".to_owned());
    };
    let inst_dwords: [Value; 4] = [0, 1, 2, 3]
        .map(|k| {
            load_inst
                .write(Reg::V(reg.saturating_add(k)))
                .ok_or("missing dwordx4 dst")
        })
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|s| s.to_owned())?
        .try_into()
        .unwrap();

    let blk = &ir.blocks[load_site.0];
    let mut is_inst_mask = None;
    let mut cur_node_val = None;
    for inst in &blk.insts {
        if inst.name() == "v_lshrrev_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
            && const_u32(&v.src[0]) == Some(3)
        {
            cur_node_val = read_op(inst, &v.src[1]);
        }
        if matches!(inst.name(), "v_cmp_eq_u32" | "v_cmp_eq_i32")
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
            && (const_u32(&v.src[0]) == Some(6) || const_u32(&v.src[1]) == Some(6))
        {
            is_inst_mask = primary_write(inst);
        }
    }
    let is_inst_mask =
        is_inst_mask.ok_or("cannot find v_cmp_eq_u32(..., 6, kind) in leaf fetch block")?;
    let cur_node_val = cur_node_val.ok_or("cannot find cur_node in leaf fetch block")?;

    let mut cur_inst_val = None;
    let mut cur_tri_val = None;
    for inst in &blk.insts {
        if inst.name() == "v_cndmask_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 3
            && read_op(inst, &v.src[2]) == Some(is_inst_mask)
        {
            let s0 = read_op(inst, &v.src[0]);
            let s1 = read_op(inst, &v.src[1]);
            if s1 == Some(cur_node_val) {
                cur_inst_val = primary_write(inst);
            } else if s0 == Some(cur_node_val) {
                cur_tri_val = primary_write(inst);
            }
        }
    }
    let cur_inst_val = cur_inst_val.ok_or("cannot find cur_inst cndmask in leaf fetch block")?;
    let cur_tri_val = cur_tri_val.ok_or("cannot find cur_tri cndmask in leaf fetch block")?;
    let dw0_vals = expand_forward_in_loop(ir, inst_dwords[0], header, loop_blocks);
    let cur_inst_vals = expand_forward_in_loop(ir, cur_inst_val, header, loop_blocks);
    let cur_tri_vals = expand_forward_in_loop(ir, cur_tri_val, header, loop_blocks);

    Ok(LeafFetchInfo {
        tri_dw12_vals: dw0_vals.clone(),
        dw0_vals,
        cur_inst_vals,
        cur_tri_vals,
    })
}

pub(super) struct InstanceBlockInfo {
    pub mask: RawInstanceMask,
    pub cull_flags: u32,
    pub opacity_flags: u32,
    pub dyn_ray_flags: Option<Value>,
    pub flags_bfi_val: Value,
}

pub(super) fn find_instance_block_info(
    ir: &SsaProg,
    leaf: &LeafFetchInfo,
    loop_blocks: &HashSet<usize>,
    inner_blocks: Option<&HashSet<usize>>,
) -> Result<InstanceBlockInfo, String> {
    let mask = leaf
        .dw0_vals
        .iter()
        .find_map(|&dw0| {
            ir.inst_uses.get(&dw0)?.iter().find_map(|&u| {
                if !loop_blocks.contains(&u.0)
                    || inner_blocks.is_some_and(|inner| inner.contains(&u.0))
                {
                    return None;
                }
                let inst = ir.inst(u);
                match inner_blocks {
                    None => vector_instance_mask(ir, inst, dw0, loop_blocks),
                    Some(_) => scalar_instance_mask(ir, inst, dw0, loop_blocks),
                }
            })
        })
        .ok_or("cannot determine the instance mask of the walk")?;
    let (cull_flags, opacity_flags, dyn_ray_flags, flags_bfi_val) =
        extract_cull_opacity_from_bfi60(ir, loop_blocks)?;

    Ok(InstanceBlockInfo {
        mask,
        cull_flags,
        opacity_flags,
        dyn_ray_flags,
        flags_bfi_val,
    })
}

fn vector_instance_mask(
    ir: &SsaProg,
    inst: &SsaInst,
    dw0: Value,
    loop_blocks: &HashSet<usize>,
) -> Option<RawInstanceMask> {
    let Fields::Valu(v) = &inst.fields else {
        return None;
    };
    if v.src.len() < 2 {
        return None;
    }
    match inst.name() {
        "v_lshrrev_b32" => {
            let shift = const_u32(&v.src[0]).filter(|s| (24..=31).contains(s))?;
            (read_op(inst, &v.src[1]) == Some(dw0))
                .then_some(RawInstanceMask::Const(1u8 << (shift - 24)))
        }
        "v_and_b32" => and_mask(ir, inst, &v.src, dw0, loop_blocks, true),
        "v_cmp_lt_u32" if read_op(inst, &v.src[1]) == Some(dw0) => {
            below_mask(const_u32(&v.src[0])?)
        }
        _ => None,
    }
}

fn scalar_instance_mask(
    ir: &SsaProg,
    inst: &SsaInst,
    dw0: Value,
    loop_blocks: &HashSet<usize>,
) -> Option<RawInstanceMask> {
    let Fields::Sop { src, .. } = &inst.fields else {
        return None;
    };
    if src.len() < 2 {
        return None;
    }
    let reads_first = read_op(inst, &src[0]) == Some(dw0);
    match inst.name() {
        "s_and_b32" => and_mask(ir, inst, src, dw0, loop_blocks, false),
        "s_cmp_lt_i32" | "s_cmp_ge_i32" if reads_first && const_u32(&src[1]) == Some(0) => {
            Some(RawInstanceMask::Const(0x80))
        }
        "s_cmp_gt_i32" | "s_cmp_le_i32"
            if const_u32(&src[0]) == Some(0) && read_op(inst, &src[1]) == Some(dw0) =>
        {
            Some(RawInstanceMask::Const(0x80))
        }
        "s_lshr_b32" if reads_first => {
            let shift = const_u32(&src[1]).filter(|s| (24..=31).contains(s))?;
            let mut m = 1u32 << (shift - 24);
            if let Some(w) = primary_write(inst)
                && let Some(wuses) = ir.inst_uses.get(&w)
            {
                for &wu in wuses {
                    let wui = ir.inst(wu);
                    if wui.name() == "s_and_b32"
                        && let Fields::Sop { src: ws, .. } = &wui.fields
                        && ws.len() >= 2
                        && let Some(k) = const_u32(&ws[0]).or_else(|| const_u32(&ws[1]))
                    {
                        m = (k << (shift - 24)) & 0xff;
                        break;
                    }
                }
            }
            (m != 0).then_some(RawInstanceMask::Const(m as u8))
        }
        "s_bfe_u32" if reads_first => {
            let imm = const_u32(&src[1])?;
            let off = imm & 0x1f;
            let width = (imm >> 16) & 0x7f;
            if off < 24 || !(1..=8).contains(&width) {
                return None;
            }
            let m = (((1u32 << width) - 1) << (off - 24)) & 0xff;
            (m != 0).then_some(RawInstanceMask::Const(m as u8))
        }
        "s_bitcmp1_b32" if reads_first => {
            let bit = const_u32(&src[1]).filter(|b| (24..=31).contains(b))?;
            Some(RawInstanceMask::Const(1u8 << (bit - 24)))
        }
        "s_cmp_lt_u32" if read_op(inst, &src[1]) == Some(dw0) => {
            below_mask(ir.const_operand(inst, &src[0])?)
        }
        "s_cmp_gt_u32" if reads_first => below_mask(ir.const_operand(inst, &src[1])?),
        _ => None,
    }
}

fn and_mask(
    ir: &SsaProg,
    inst: &SsaInst,
    srcs: &[Operand],
    dw0: Value,
    loop_blocks: &HashSet<usize>,
    vector_shift: bool,
) -> Option<RawInstanceMask> {
    let other = other_than(inst, srcs, dw0)?;
    if let Some(imm) = ir.const_operand(inst, other) {
        return (imm != 0 && (imm & 0x00ff_ffff) == 0)
            .then_some(RawInstanceMask::Const((imm >> 24) as u8));
    }
    let sv = read_op(inst, other)?;
    if let Some(&shl_site) = ir.def_inst.get(&sv) {
        let shl_inst = ir.inst(shl_site);
        let shifted = match (shl_inst.name(), &shl_inst.fields) {
            ("s_lshl_b32", Fields::Sop { src, .. })
                if src.len() >= 2 && const_u32(&src[1]) == Some(24) =>
            {
                read_op(shl_inst, &src[0])
            }
            ("v_lshlrev_b32", Fields::Valu(shl))
                if vector_shift && shl.src.len() >= 2 && const_u32(&shl.src[0]) == Some(24) =>
            {
                read_op(shl_inst, &shl.src[1])
            }
            _ => None,
        };
        if let Some(raw) = shifted
            && !ir.defined_in(raw, loop_blocks)
        {
            return Some(RawInstanceMask::Value(raw));
        }
    }
    (!ir.defined_in(sv, loop_blocks)).then_some(RawInstanceMask::ValueShr24(sv))
}

fn below_mask(k: u32) -> Option<RawInstanceMask> {
    if k < 0x00ff_ffff || !k.wrapping_add(1).is_power_of_two() {
        return None;
    }
    let m = ((!k) >> 24) as u8;
    (m != 0).then_some(RawInstanceMask::Const(m))
}

fn opacity_bits(bits: u32) -> Result<u32, String> {
    match bits {
        0 => Ok(ray_flag::NONE),
        4 => Ok(ray_flag::FORCE_OPAQUE),
        8 => Ok(ray_flag::FORCE_NON_OPAQUE),
        other => Err(format!("unknown constant opacity bits {other}")),
    }
}

/// Unwraps redundant GFX10 24-bit sign-extension (`v_ashrrev_i32(8, v_lshlrev_b32(8, x))`)
/// and optional `v_and_b32(3, x)` / `v_mov_b32(x)` wrappers around a cull expression.
fn unwrap_i24_sext(ir: &SsaProg, mut v: Value) -> Value {
    for _ in 0..4 {
        let Some(&site) = ir.def_inst.get(&v) else {
            break;
        };
        let inst = ir.inst(site);
        match (inst.name(), &inst.fields) {
            ("v_ashrrev_i32", Fields::Valu(av))
                if av.src.len() >= 2 && const_u32(&av.src[0]) == Some(8) =>
            {
                if let Some(sv) = read_op(inst, &av.src[1])
                    && let Some(&ssite) = ir.def_inst.get(&sv)
                    && ir.inst(ssite).name() == "v_lshlrev_b32"
                    && let Fields::Valu(shv) = &ir.inst(ssite).fields
                    && shv.src.len() >= 2
                    && const_u32(&shv.src[0]) == Some(8)
                    && let Some(inner) = read_op(ir.inst(ssite), &shv.src[1])
                {
                    v = inner;
                    continue;
                }
                break;
            }
            ("v_and_b32", Fields::Valu(av)) if av.src.len() >= 2 => {
                if let Some(inner) = beside(&av.src, 3).and_then(|o| read_op(inst, o)) {
                    v = inner;
                    continue;
                }
                break;
            }
            ("v_mov_b32", Fields::Valu(mv)) if mv.src.len() == 1 => {
                if let Some(inner) = read_op(inst, &mv.src[0]) {
                    v = inner;
                    continue;
                }
                break;
            }
            _ => break,
        }
    }
    v
}

pub(super) fn extract_cull_opacity_from_bfi60(
    ir: &SsaProg,
    loop_blocks: &HashSet<usize>,
) -> Result<(u32, u32, Option<Value>, Value), String> {
    let mut bfi_site = None;
    for &b in loop_blocks {
        for (i, inst) in ir.blocks[b].insts.iter().enumerate() {
            if inst.name() == "v_bfi_b32"
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() >= 3
                && const_u32(&v.src[0]) == Some(60)
            {
                bfi_site = Some((b, i));
                break;
            }
        }
    }
    let bfi_site = bfi_site.ok_or("cannot find v_bfi_b32(..., 60, ...) in instance block")?;
    let bfi_inst = ir.inst(bfi_site);
    let Fields::Valu(bfi_v) = &bfi_inst.fields else {
        unreachable!()
    };
    let flags_bfi_val = primary_write(bfi_inst).ok_or("missing bfi dst")?;

    if let Some(k) = const_u32(&bfi_v.src[1]) {
        let packed = (k & 60) >> 2;
        let cull_flags = match packed & 3 {
            0 => ray_flag::NONE,
            1 => ray_flag::CULL_BACK_FACING_TRIANGLES,
            3 => ray_flag::CULL_FRONT_FACING_TRIANGLES,
            other => return Err(format!("unknown constant cull bits {other} in bfi 60")),
        };
        return Ok((cull_flags, opacity_bits(packed & 12)?, None, flags_bfi_val));
    }

    let shl2_val = read_op(bfi_inst, &bfi_v.src[1]).ok_or("missing bfi src1")?;
    let shl2_site = *ir.def_inst.get(&shl2_val).ok_or("no def for bfi src1")?;
    let shl2_inst = ir.inst(shl2_site);
    let shl2_srcs = shl2_inst.srcs();

    let (cull_val_opt, opacity_src_inst, opacity_op, opacity_already_shl2) =
        if shl2_inst.name() == "v_and_or_b32"
            && shl2_srcs.len() >= 3
            && let Some(other_op) = beside(shl2_srcs, 12)
        {
            let shifted_cull = read_op(shl2_inst, other_op)
                .ok_or("missing shifted cull in bfi 60 v_and_or_b32")?;
            let &sc_site = ir
                .def_inst
                .get(&shifted_cull)
                .ok_or("no def for shifted cull")?;
            let sc_inst = ir.inst(sc_site);
            if sc_inst.name() != "v_lshlrev_b32" {
                return Err(format!(
                    "expected v_lshlrev_b32 inside bfi 60 v_and_or_b32, got {}",
                    sc_inst.name()
                ));
            }
            let sc_srcs = sc_inst.srcs();
            if sc_srcs.len() < 2 || const_u32(&sc_srcs[0]) != Some(2) {
                return Err("expected shift-by-2 inside bfi 60 v_and_or_b32".to_owned());
            }
            let cv = read_op(sc_inst, &sc_srcs[1]).ok_or("missing cull src in shift-by-2")?;
            (Some(cv), shl2_inst, shl2_srcs[2], true)
        } else if shl2_inst.name() == "v_lshlrev_b32" {
            let packed_val = read_op(shl2_inst, &shl2_srcs[1]).ok_or("missing shl2 src1")?;
            let packed_site = *ir
                .def_inst
                .get(&packed_val)
                .ok_or("no def for packed flags")?;
            let packed_inst = ir.inst(packed_site);
            let packed_name = packed_inst.name();
            let srcs = packed_inst.srcs();
            let (cv_opt, op_op) = if packed_name == "v_and_or_b32"
                && srcs.len() >= 3
                && let Some(cv_op) = beside(srcs, 3)
            {
                (
                    Some(read_op(packed_inst, cv_op).ok_or("missing and_or cull source")?),
                    srcs[2],
                )
            } else if packed_name == "v_and_or_b32"
                && srcs.len() >= 3
                && let Some(&op_src) = beside(srcs, 12)
            {
                let cv = read_op(packed_inst, &srcs[2])
                    .ok_or("missing cull src2 in mask-12 v_and_or_b32")?;
                (Some(cv), op_src)
            } else if packed_name == "v_and_b32"
                && srcs.len() >= 2
                && let Some(&op_src) = beside(srcs, 12)
            {
                (None, op_src)
            } else if packed_name == "v_and_b32"
                && srcs.len() >= 2
                && let Some(cv_op) = beside(srcs, 3)
            {
                (
                    Some(read_op(packed_inst, cv_op).ok_or("missing cull in mask-3 v_and_b32")?),
                    Operand::Const(128),
                )
            } else if packed_name == "v_or_b32" && srcs.len() >= 2 {
                let mut found = None;
                for (a, b) in [(0, 1), (1, 0)] {
                    if let Some(av) = read_op(packed_inst, &srcs[a])
                        && let Some(&and_site) = ir.def_inst.get(&av)
                        && ir.inst(and_site).name() == "v_and_b32"
                        && let Fields::Valu(and_v) = &ir.inst(and_site).fields
                        && and_v.src.len() >= 2
                        && let Some(cv) =
                            beside(&and_v.src, 3).and_then(|o| read_op(ir.inst(and_site), o))
                    {
                        found = Some((Some(cv), srcs[b]));
                    }
                }
                found.ok_or("cannot parse v_or_b32 opacity/cull pattern")?
            } else {
                return Err(format!("unexpected packed flags op: {packed_name}"));
            };
            (cv_opt, packed_inst, op_op, false)
        } else {
            return Err(format!(
                "expected v_lshlrev_b32 feeding bfi 60, got {}",
                shl2_inst.name()
            ));
        };

    let mut dyn_ray_flags = None;
    let opacity_flags = if let Some(c) = const_u32(&opacity_op) {
        opacity_bits(if opacity_already_shl2 { c >> 2 } else { c })?
    } else {
        if let Some(ov) = read_op(opacity_src_inst, &opacity_op)
            && let Some(&cm_site) = ir.def_inst.get(&ov)
            && ir.inst(cm_site).name() == "v_cndmask_b32"
            && let Fields::Valu(cm_v) = &ir.inst(cm_site).fields
            && cm_v.src.len() >= 2
        {
            for op in &cm_v.src[..2] {
                if let Some(av) = read_op(ir.inst(cm_site), op)
                    && let Some(&asite) = ir.def_inst.get(&av)
                    && ir.inst(asite).name() == "v_and_b32"
                    && let Fields::Valu(av2) = &ir.inst(asite).fields
                    && av2.src.len() >= 2
                    && let Some(shv) = beside(&av2.src, 12).and_then(|o| read_op(ir.inst(asite), o))
                    && let Some(&ssite) = ir.def_inst.get(&shv)
                    && ir.inst(ssite).name() == "v_lshlrev_b32"
                    && let Fields::Valu(sv2) = &ir.inst(ssite).fields
                    && sv2.src.len() >= 2
                    && const_u32(&sv2.src[0]) == Some(2)
                    && let Some(df) = read_op(ir.inst(ssite), &sv2.src[1])
                    && !ir.defined_in(df, loop_blocks)
                {
                    dyn_ray_flags = Some(df);
                }
            }
        }
        ray_flag::NONE
    };

    let Some(raw_cull_val) = cull_val_opt else {
        return Ok((ray_flag::NONE, opacity_flags, dyn_ray_flags, flags_bfi_val));
    };
    let mut cull_val = unwrap_i24_sext(ir, raw_cull_val);
    let mut cull_negated = false;
    if let Some(&neg_site) = ir.def_inst.get(&cull_val) {
        let neg_inst = ir.inst(neg_site);
        let neg_srcs = neg_inst.srcs();
        if matches!(
            neg_inst.name(),
            "v_sub_nc_u32" | "v_sub_nc_i32" | "v_sub_co_u32"
        ) && neg_srcs.len() >= 2
            && const_u32(&neg_srcs[0]) == Some(0)
            && let Some(inner) = read_op(neg_inst, &neg_srcs[1])
        {
            cull_negated = true;
            cull_val = unwrap_i24_sext(ir, inner);
        }
    }
    let cull_site = *ir.def_inst.get(&cull_val).ok_or("no def for cull_val")?;
    let cull_inst = ir.inst(cull_site);
    let cull_srcs = cull_inst.srcs();

    if cull_inst.name() == "v_mul_lo_u32" {
        if cull_srcs.len() < 2 {
            return Err("v_mul_lo_u32 cull missing operands".to_owned());
        }
        let a = read_op(cull_inst, &cull_srcs[0]).map(|x| unwrap_i24_sext(ir, x));
        let b = read_op(cull_inst, &cull_srcs[1]).map(|x| unwrap_i24_sext(ir, x));
        let mut matched_cull = None;
        for (x_opt, y_opt) in [(a, b), (b, a)] {
            let (Some(x), Some(y)) = (x_opt, y_opt) else {
                continue;
            };
            let (Some(&x_site), Some(&y_site)) = (ir.def_inst.get(&x), ir.def_inst.get(&y)) else {
                continue;
            };
            let (xi, yi) = (ir.inst(x_site), ir.inst(y_site));
            if xi.name() == "v_bfe_i32"
                && yi.name() == "v_and_b32"
                && let Fields::Valu(xv) = &xi.fields
                && let Fields::Valu(yv) = &yi.fields
                && xv.src.len() >= 3
                && yv.src.len() >= 2
                && const_u32(&xv.src[1]) == Some(0)
                && const_u32(&xv.src[2]) == Some(2)
                && beside(&yv.src, 1).is_some_and(|o| read_op(yi, o) == Some(x))
                && let Some(xor_v) = read_op(xi, &xv.src[0])
                && let Some(&xor_site) = ir.def_inst.get(&xor_v)
                && ir.inst(xor_site).name() == "v_xor_b32"
                && let Fields::Valu(xor_f) = &ir.inst(xor_site).fields
                && xor_f.src.len() >= 2
            {
                let mask_k = const_u32(&xor_f.src[0]).or_else(|| const_u32(&xor_f.src[1]));
                match mask_k {
                    Some(1) => {
                        matched_cull = Some(if cull_negated {
                            ray_flag::CULL_FRONT_FACING_TRIANGLES
                        } else {
                            ray_flag::CULL_BACK_FACING_TRIANGLES
                        });
                    }
                    Some(3) => {
                        matched_cull = Some(if cull_negated {
                            ray_flag::CULL_BACK_FACING_TRIANGLES
                        } else {
                            ray_flag::CULL_FRONT_FACING_TRIANGLES
                        });
                    }
                    _ => {}
                }
            }
        }
        if let Some(cf) = matched_cull {
            return Ok((cf, opacity_flags, dyn_ray_flags, flags_bfi_val));
        }
        return Err("unrecognized v_mul_lo_u32 cull pattern".to_owned());
    }

    if cull_inst.name() != "v_mul_i32_i24" {
        return Err(format!(
            "expected v_mul_i32_i24 for cull, got {}",
            cull_inst.name()
        ));
    }
    let cull_flags = if let Some(k) = const_u32(&cull_srcs[0]).or_else(|| const_u32(&cull_srcs[1]))
    {
        match k as i32 {
            0 => ray_flag::NONE,
            1 => ray_flag::CULL_BACK_FACING_TRIANGLES,
            -1 => ray_flag::CULL_FRONT_FACING_TRIANGLES,
            other => return Err(format!("unexpected cull multiplier {other}")),
        }
    } else if dyn_ray_flags.is_some() {
        ray_flag::NONE
    } else {
        let mut dyn_cull_flags = None;
        for op in &cull_srcs[..2] {
            if let Some(mv) = read_op(cull_inst, op)
                && let Some(&msite) = ir.def_inst.get(&mv)
                && ir.inst(msite).name() == "v_max_i32"
                && let Fields::Valu(mv2) = &ir.inst(msite).fields
                && mv2.src.len() >= 2
                && let Some(bv) =
                    beside(&mv2.src, u32::MAX).and_then(|o| read_op(ir.inst(msite), o))
                && let Some(&bsite) = ir.def_inst.get(&bv)
                && ir.inst(bsite).name() == "v_bfe_i32"
                && let Fields::Valu(bv2) = &ir.inst(bsite).fields
                && bv2.src.len() >= 3
                && const_u32(&bv2.src[1]) == Some(4)
                && const_u32(&bv2.src[2]) == Some(2)
                && let Some(df) = read_op(ir.inst(bsite), &bv2.src[0])
                && !ir.defined_in(df, loop_blocks)
            {
                dyn_cull_flags = Some(df);
            }
        }
        if let Some(df) = dyn_cull_flags {
            dyn_ray_flags = Some(df);
            ray_flag::NONE
        } else {
            return Err("dynamic cull multiplier not yet supported".to_owned());
        }
    };

    Ok((cull_flags, opacity_flags, dyn_ray_flags, flags_bfi_val))
}

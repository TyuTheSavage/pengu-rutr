//! The wave plan for compute (#755 `NV11a`, #1260 design 4; Vesuvite `lower_wave/plan.rs`
//! `plan_wave`): a 64-lane compute program in which nothing crosses the halves of a wave runs
//! as two plain 32-lane waves on a host that has only 32-lane subgroups, instead of
//! `Wave64::Paired`'s pairing of every wave.
//!
//! Each half then runs the program alone, its 64-bit masks in a 32-lane subgroup (the high
//! word of a ballot is 0). That is the console's result for every lane where nothing reads
//! the other half: a vector instruction only reads and writes its own lane. A wave-wide test
//! of a mask is not such an instruction: the console tests all 64 bits and the whole wave
//! takes one path, while each half tests its own 32. So the only branch on a mask the plan
//! keeps is one on an exec nothing writes, which is never zero in a half that has a lane, and
//! goes the same way in both halves as on the console. A half with no lane (the padding of a
//! group of 32 or 96 threads, or the lanes past the end of a counted dispatch) takes every such
//! branch the other way. Such a program writes no scalar and has no barrier and no loop, so
//! that half still reaches the end, having written nothing. A loop could hold it: an
//! `s_cbranch_execz` back to itself does, where the console falls through. The plan is refused
//! where any of that does not hold:
//!
//! - an instruction that reads another lane or the wave's own place: `v_mbcnt`, lane reads
//!   and writes, `ds_permute`/`ds_bpermute`, `ds_append`/`ds_consume`, GDS and GWS, DPP's
//!   broadcasts past row 1, its wave shifts and rotates, and a row mask that tells rows 0 and 1
//!   from rows 2 and 3 (each half has its own rows 0 and 1), `s_wqm_b64` (lowered from every
//!   lane's bit), the hardware's ids (`s_getreg`), a shared VGPR (one 32-lane register of the
//!   whole wave), a `v_readfirstlane` whose source is not the same in every lane, and a buffer
//!   access on the card's raw descriptors whose descriptor may add the lane to its index
//!   (`ADD_TID_ENABLE`: the console's lane is 0-63, a half's 0-31);
//! - a mask read as data: a scalar instruction other than the 64-bit mask operations that
//!   reads EXEC, VCC or an SGPR (a ttmp too) a mask was written to (a saveexec or wrexec reads
//!   EXEC), a vector or memory one that reads it other than as its lane select or carry-in, a
//!   mask operation with a constant other than 0 or -1 (a lane-constant mask), and an SCC that a
//!   mask operation set read by a select, a carry or `src_scc` (a source or a buffer's offset);
//! - a mask through any SGPRs but its own pair, which a half would read from its own words where
//!   the console reads another mask's: a mask read through a pair that only overlaps its own, a
//!   write over part of a mask's pair, and two masks' pairs that share an SGPR (a compare into
//!   `null` puts its high word in exec_lo); and a mask written to `m0`, which holds no pair and
//!   which instructions read in place of an operand;
//! - data where a mask is read: a lane select or carry-in other than a mask the plan built or
//!   0 or -1, an SGPR read as a mask where it may still hold the wave's starting data, and a
//!   write other than a mask's (a 32-bit move or saveexec, a load, a vector result) to EXEC,
//!   VCC or an SGPR a mask was written to;
//! - a branch on SCC in a program where a mask operation sets it: the SCC is whether all 64
//!   bits are 0 on the console, and each half would test its own 32;
//! - work the console does once a wave: a scalar store or atomic, a message, a read of the
//!   clock (`s_memtime`, `s_memrealtime`: each half would read its own);
//! - a branch on `vccz`/`vccnz`, which each half would decide from its own 32 bits of `vcc`;
//! - a branch on exec in a program that writes exec (a 32-lane `vcc` leaves exec's high word as
//!   the wave started), writes a scalar (an SGPR, SCC, a scalar store or load) or loops;
//! - a barrier in a program that branches on a mask, where one half may skip it alone, and
//!   barriers the waves of a group may reach at different instructions, which the console
//!   counts as one and `Wave64::Paired` lowers cooperatively.
//!
//! The SGPRs a mask was written to are found over the whole program, not per path, so a
//! register that holds a mask in one place and data in another refuses the plan.
//!
//! The halves take the Native lowering, which does not enable the Vulkan memory model that
//! `Wave64::Paired` takes for the release/acquire sync between its two subgroups. None is
//! needed: the plan refuses a program whose halves share LDS.

use crate::spirv::cfg::Cond;
use std::collections::HashSet;

use super::cfg::{Cfg, Terminator};
use super::ShaderOptions;
use crate::gfx10::{Dpp, Fields, NULL, Operand};

/// EXEC and VCC's operand codes, low and high.
const MASKS: [u8; 4] = [106, 107, 126, 127];
/// VCC and EXEC as pairs, by their first register.
const MASK_PAIRS: [u8; 2] = [106, 126];
/// `m0`'s operand code; `null` follows it.
const M0: u8 = 124;

/// Whether a 64-lane `program` runs as two plain 32-lane waves (see the module).
pub(super) fn can_split(
    cfg: &Cfg, options: &ShaderOptions, uniform_rfl: &HashSet<usize>, pair_fences: bool,
) -> Result<(), &'static str> {
    // The VGPRs past the allocation are shared: lanes n and n + 32 read and write one register,
    // which two separate halves cannot.
    if options.vgprs != 0 && cfg.max_vgpr > options.vgprs {
        return Err("shared registers");
    }
    // A branch on vcc: the console tests all 64 bits and the whole wave takes one path; split,
    // each half would go by its own 32 bits, and a vcc bit says nothing about which lanes are
    // live.
    if cfg.blocks.iter().any(|b| {
        matches!(b.term, Terminator::Branch { cond_op: Cond::Op(cond_op), .. } if cond_op.starts_with("s_cbranch_vcc"))
    }) {
        return Err("branch on vcc");
    }
    let warp32 = options.nvk_ir();
    let exec_branch = cfg.blocks.iter().any(|b| {
        matches!(b.term, Terminator::Branch { cond_op: Cond::Op(cond_op), .. }
            if cond_op.starts_with("s_cbranch_exec"))
    });
    if pair_fences && exec_branch {
        return Err("fences behind an exec branch");
    }
    if exec_branch && !(warp32 && independent_exits(cfg)) {
        if cfg.blocks.iter().flat_map(|b| &b.insts).any(|i| writes_exec(i) || writes_scalar(i)) {
            return Err("exec or scalar written around an exec branch");
        }
        // Every loop has a branch back, to its own block or an earlier one.
        if (0..cfg.blocks.len()).any(|b| {
            cfg.successors(b)
                .into_iter()
                .any(|t| cfg.blocks[t].offset <= cfg.blocks[b].offset)
        }) {
            return Err("loop on exec");
        }
    }
    let insts = || cfg.blocks.iter().flat_map(|b| &b.insts);

    let linear = warp32 && cfg.blocks.iter().all(|block| match block.term {
        Terminator::End => block.id + 1 == cfg.blocks.len(),
        Terminator::Jump(next) => next == block.id + 1,
        _ => block.term.exec_edges().is_some_and(|(live, exit)| {
            live == block.id + 1 && exit + 1 == cfg.blocks.len() && cfg.blocks[exit].insts.is_empty()
        }),
    });
    let mut masks: HashSet<u8> = MASKS.into_iter().collect();
    let mut pairs: HashSet<u8> = MASK_PAIRS.into_iter().collect();
    if !linear {
        expand_masks(cfg, &mut masks, &mut pairs);
    }

    // An SGPR read as a mask where it may still hold the wave's starting data (a user SGPR): a
    // half would read the low word in place of the high one.
    let (live_in, ..) = cfg.compute_sgpr_liveness(true);
    if live_in.first().is_some_and(|entry| {
        masks
            .iter()
            .any(|&s| !MASKS.contains(&s) && entry.regs.has(usize::from(s)))
    }) {
        return Err("mask from the start");
    }
    // Whether a buffer access may add the lane to its index (ADD_TID_ENABLE): only on the card's
    // raw descriptors, and only where its descriptor's modes (`buffer_modes`) leave it possible.
    let native_buffers = super::mem::native_buffers_allowed(options);
    let modes = super::buffer_modes::analyze(cfg, options.wave64);

    let mut mask_scc = false;
    let mut scc_data = false;
    let mut scc_branch = false;
    let mut mask_branch = false;
    let mut barrier = false;
    for block in &cfg.blocks {
        match block.term {
            Terminator::Branch { cond_op: Cond::Op(cond_op), .. } => {
                mask_branch |=
                    cond_op.starts_with("s_cbranch_exec") || cond_op.starts_with("s_cbranch_vcc");
                scc_branch |= cond_op.starts_with("s_cbranch_scc");
            }
            Terminator::Call { .. } | Terminator::IndirectJump { .. } => {
                return Err("call");
            }
            Terminator::Branch { .. } | Terminator::Jump(_) | Terminator::End => {}
        }
    }
    for inst in insts() {
        let name = inst.name().unwrap_or("");
        if crosses_by_name(name) && !(warp32 && matches!(name, "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32")) {
            return Err("crosses");
        }
        if matches!(inst.fields(true), Fields::Ds { gds: true, .. }) {
            return Err("global memory");
        }
        if name == "v_readfirstlane_b32" && !uniform_rfl.contains(&inst.offset) {
            return Err("first lane read");
        }
        if name == "s_barrier" {
            barrier = true;
        }
        let fields = inst.fields(true);
        scc_data |= crate::gfx10::effects::reads_scc(&fields, name);
        match fields {
            Fields::Sop { dst, src, .. } => {
                // A 64-bit select of 0 or -1 writes one mask to the whole wave, as the console
                // does.
                let uniform_mask = name == "s_cselect_b64"
                    && src.iter().all(|o| matches!(o, Operand::Const(128 | 193)));
                let uses_mask = implicit_exec(name) || src.iter().any(|o| reads(&masks, o));
                if mask_op(name) {
                    if linear && !uses_mask && !dst.is_some_and(|o| writes(&masks, &o)) {
                        continue;
                    }
                    if uses_mask {
                        mask_scc = true;
                        mask_branch |= !warp32;
                    }
                    // Every source is a whole mask the plan knows, or 0 or -1: any other SGPR
                    // holds 64 bits of data, which the two halves would read from their own
                    // 32-bit words, and a pair that only overlaps a mask's would read one mask's
                    // word in another's place.
                    if src.iter().any(|o| !is_mask(&pairs, o)) {
                        return Err("data as a mask");
                    }
                    if linear && let Some(out) = dst {
                        add_pair(&mut pairs, &mut masks, out);
                    }
                } else if uses_mask {
                    // A 32-bit saveexec reads and writes exec's low word as data.
                    return Err("mask as data");
                }
                // A write to a mask's SGPR writes its whole pair, as a mask: a mask operation, or
                // a select of 0 or -1.
                if dst.is_some_and(|o| {
                    writes(&masks, &o) && !((mask_op(name) || uniform_mask) && is_mask(&pairs, &o))
                }) {
                    return Err("mask register written");
                }
            }
            Fields::Smem {
                base,
                soffset,
                data,
                ..
            } => {
                if [base, soffset].iter().any(|o| reads(&masks, o)) {
                    return Err("mask as data");
                }
                if linear && (name.starts_with("s_load_") || name.starts_with("s_buffer_load_"))
                    && let Some(Operand::Scalar { code, dwords }) = data
                {
                    let end = code.saturating_add(dwords).min(106);
                    for reg in code..end.saturating_sub(1) {
                        if pairs.remove(&reg) {
                            masks.remove(&reg);
                            masks.remove(&(reg + 1));
                        }
                    }
                }
                if data.is_some_and(|o| writes(&masks, &o)) {
                    return Err("mask register written");
                }
            }
            // A memory instruction's SGPRs are data: a descriptor, an offset or a base.
            Fields::Buffer { rsrc, soffset, .. } => {
                if [rsrc, soffset].iter().any(|o| reads(&masks, o)) {
                    return Err("mask as data");
                }

                // On the card's raw descriptors ADD_TID_ENABLE adds the lane to the index, with or
                // without `idxen`: the console's lane is 0-63, a half's 0-31. The software path
                // adds no lane, under `Paired` either.
                let known = modes.get(&inst.offset).copied().unwrap_or_default();
                if native_buffers
                    && !name.ends_with("_inv")
                    && known.add_tid != Some(false)
                    && !known.ignores_index()
                {
                    return Err("lane added to an index");
                }
            }
            Fields::Image { rsrc, sampler, .. } => {
                if std::iter::once(rsrc)
                    .chain(sampler)
                    .any(|o| reads(&masks, &o))
                {
                    return Err("mask as data");
                }
            }
            // `off`, no SGPR base, is the null SGPR, whose pair would reach EXEC.
            Fields::Flat { saddr, .. } => {
                if saddr.is_some_and(|o| {
                    !matches!(o, Operand::Scalar { code: NULL, .. }) && reads(&masks, &o)
                }) {
                    return Err("mask as data");
                }
            }
            Fields::Valu(v) => {
                // The broadcasts and the wave shifts and rotates cross rows. A row mask numbers the
                // wave's four rows of 16 lanes; a half's lanes are its own rows 0 and 1, which are
                // the console's 2 and 3 in the high half.
                if let Some(dpp @ Dpp::Row { ctrl, row_mask, .. }) = v.dpp
                    && (dpp.wave_step().is_some() || matches!(ctrl, 0x142 | 0x143)
                        || (row_mask & 3) != (row_mask >> 2))
                {
                    return Err("row shift");
                }

                let select = lane_select(name);
                for (i, o) in v.src.iter().enumerate() {
                    let wrong = if select && i + 1 == v.src.len() {
                        !is_mask(&pairs, o)
                    } else {
                        reads(&masks, o)
                    };
                    if wrong {
                        return Err("mask as data");
                    }
                }
                if !name.starts_with("v_cmp") && v.dst.is_some_and(|o| writes(&masks, &o)) {
                    return Err("mask register written");
                }
                if linear {
                    let cmp = v.dst.filter(|_| name.starts_with("v_cmp_"));
                    for out in [v.carry, cmp].into_iter().flatten() {
                        add_pair(&mut pairs, &mut masks, out);
                    }
                }
            }
            _ => {}
        }
        if linear && pairs.iter().any(|r| pairs.contains(&r.saturating_add(1))) {
            return Err("masks overlap");
        }
    }
    // A mask is one pair, read and written whole. Two pairs that share an SGPR leave one mask's
    // word in the other's place, where a half would read its own word (a compare into `null` puts
    // its high word in exec_lo). `m0` holds no mask: its high word would be `null`, and
    // instructions read `m0` in place of an operand (`v_movrels`).
    if pairs
        .iter()
        .any(|&b| b.checked_add(1).is_some_and(|next| pairs.contains(&next)))
    {
        return Err("masks overlap");
    }
    if masks.contains(&M0) {
        return Err("mask in m0");
    }
    if mask_scc && scc_data {
        return Err("mask scc as data");
    }
    // The SCC of a mask operation says whether all 64 bits are 0; each half would test its own
    // 32. Found over the whole program, like `scc_data`.
    if mask_scc && scc_branch {
        return Err("branch on mask scc");
    }
    if barrier && mask_branch {
        return Err("barrier behind a mask branch");
    }
    // Barriers the waves of a group may reach at different instructions: the console counts them
    // as one barrier, but SPIR-V's must be reached in uniform control flow, so `Wave64::Paired`
    // lowers them cooperatively (`has_nonuniform_barrier`).
    if barrier && super::wave64::has_nonuniform_barrier(cfg) {
        return Err("uneven barriers");
    }
    Ok(())
}

fn expand_masks(cfg: &Cfg, masks: &mut HashSet<u8>, pairs: &mut HashSet<u8>) {
    // The pairs of SGPRs masks are written to, by their first register, and the SGPRs in them, to
    // a fixed point: compares and carries, and the mask operations over a mask.
    loop {
        let before = masks.len() + pairs.len();
        for inst in cfg.blocks.iter().flat_map(|b| &b.insts) {
            let name = inst.name().unwrap_or("");
            match inst.fields(true) {
                Fields::Valu(v) => {
                    let compare = v.dst.filter(|_| name.starts_with("v_cmp_"));
                    for o in [v.carry, compare].into_iter().flatten() {
                        add_pair(pairs, masks, o);
                    }
                }
                Fields::Sop {
                    dst: Some(dst),
                    src,
                    ..
                } if mask_op(name)
                    && (implicit_exec(name) || src.iter().any(|o| reads(masks, o))) =>
                {
                    add_pair(pairs, masks, dst);
                }
                _ => {}
            }
        }
        if masks.len() + pairs.len() == before {
            break;
        }
    }
}

fn independent_exits(cfg: &Cfg) -> bool {
    let mut suffix = vec![false; cfg.blocks.len()];
    for block in &cfg.blocks {
        if matches!(block.term, Terminator::Branch { cond_op: Cond::Op("s_cbranch_execz" | "s_cbranch_execnz"), .. }) {
            let Some((live, empty)) = block.term.exec_edges() else { return false };
            let exit = &cfg.blocks[empty];
            if !matches!(exit.term, Terminator::End) || !exit.insts.is_empty() {
                return false;
            }
            suffix[live] = true;
        }
        if suffix[block.id] && block.insts.iter().any(|inst| {
            let effect = crate::gfx10::effects::exec(inst, &inst.fields(true), inst.name().unwrap_or(""), true);
            effect.write && !effect.narrows
        }) {
            return false;
        }
        for next in cfg.successors(block.id) {
            if next <= block.id {
                return false;
            }
            suffix[next] |= suffix[block.id];
        }
    }
    true
}

/// An instruction that writes exec: a scalar destination of exec, a saveexec or wrexec (which
/// write exec too), or a compare that writes it.
fn writes_exec(inst: &crate::gfx10::Instruction) -> bool {
    crate::gfx10::effects::exec(inst, &inst.fields(true), inst.name().unwrap_or(""), true).write
}

/// An instruction that writes a scalar a skipped path would leave behind: an SGPR other than the
/// masks, SCC (a scalar compare), or a scalar store.
fn writes_scalar(inst: &crate::gfx10::Instruction) -> bool {
    let name = inst.name().unwrap_or("");
    if name.starts_with("s_") && name.contains("store")
        || name.starts_with("s_cmp")
        || name.starts_with("s_bitcmp")
    {
        return true;
    }
    match inst.fields(true) {
        Fields::Sop {
            dst: Some(Operand::Scalar { code, .. }),
            ..
        } => !matches!(code, 106 | 107 | 126 | 127),
        Fields::Smem { data: Some(_), .. } => true,
        _ => false,
    }
}

/// The 64-bit mask operations: what they compute in one lane depends on that lane's bits only.
fn mask_op(name: &str) -> bool {
    name == "s_mov_b64" || (name != "s_wqm_b64" && super::wave64::is_safe_mask_b64_bitwise(name))
}

/// A saveexec or a wrexec: besides its operands, it reads and writes EXEC.
fn implicit_exec(name: &str) -> bool {
    name.contains("_saveexec_") || name.contains("_wrexec_")
}

/// A vector instruction whose last source is a lane mask it reads its own bit of (GFX10's
/// names). `v_div_fmas_*` reads VCC too, but VCC is not among its sources.
fn lane_select(name: &str) -> bool {
    matches!(
        name,
        "v_cndmask_b32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32"
    )
}

/// `s_wqm_b64` is lowered through each lane's bit of its source and a ballot, which in a half
/// sees 32 of the 64 bits. The console reads the clock once for the wave; each half would read
/// it on its own.
pub(super) fn crosses_by_name(name: &str) -> bool {
    name.starts_with("v_mbcnt")
        || matches!(
            name,
            "v_readlane_b32"
                | "v_writelane_b32"
                | "ds_permute_b32"
                | "ds_bpermute_b32"
                | "ds_append"
                | "ds_consume"
                | "ds_ordered_count"
                | "s_wqm_b64"
                | "s_memtime"
                | "s_memrealtime"
        )
        || name.starts_with("ds_gws")
        || name.starts_with("s_getreg")
        || name.starts_with("s_sendmsg")
        || name.starts_with("s_store_")
        || name.starts_with("s_buffer_store_")
        || name.starts_with("s_scratch_store_")
        || name.starts_with("s_atomic_")
        || name.starts_with("s_buffer_atomic_")
}

fn reads(masks: &HashSet<u8>, o: &Operand) -> bool {
    match *o {
        Operand::Scalar { code, dwords } => {
            (code..code.saturating_add(dwords.max(1))).any(|c| masks.contains(&c))
        }
        Operand::Const(251 | 252) => true, // vccz, execz
        _ => false,
    }
}

/// Whether `o` is a whole mask the plan knows: a pair a mask is written to, from its first SGPR,
/// or 0 or -1.
fn is_mask(pairs: &HashSet<u8>, o: &Operand) -> bool {
    match *o {
        Operand::Scalar { code, dwords } => dwords == 2 && pairs.contains(&code),
        Operand::Const(c) => matches!(c, 128 | 193),
        _ => false,
    }
}

/// Whether a destination `o` is, or overlaps, an SGPR that holds a mask.
fn writes(masks: &HashSet<u8>, o: &Operand) -> bool {
    matches!(*o, Operand::Scalar { .. }) && reads(masks, o)
}

/// Adds a mask's destination `o`: its first register to `pairs`, and its scalar registers but
/// `null` to `masks`.
fn add_pair(pairs: &mut HashSet<u8>, masks: &mut HashSet<u8>, o: Operand) {
    if let Operand::Scalar { code, dwords } = o {
        pairs.insert(code);
        masks.extend((code..code.saturating_add(dwords.max(2))).filter(|&c| c != NULL && c < 128));
    }
}

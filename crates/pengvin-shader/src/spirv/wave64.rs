mod uniform;

use crate::spirv::cfg::Cond;
use std::collections::{HashMap, HashSet};

use super::cfg::{Cfg, LiveScalars, Region, Terminator};
use super::execflow::LaneReg;
use effects::{Effects, Sgprs, Vgprs};
use crate::gfx10::{Dpp, Encoding as E, Fields, Instruction, NULL, Operand, Valu, effects};
use super::lower::LoweringCtx;
use super::ops::*;
use super::target::Wave64;
use super::{ShaderOptions, ShaderStage, SpirvError};

#[doc(hidden)]
#[derive(Debug, Clone, Default)]
pub struct UniformW64Census {
    pub path: &'static str,
    pub paired: &'static str,
    pub meetings: Vec<(u32, &'static str)>,
    pub unfolded: String,
    pub refused: &'static str,
    pub refused_cond: String,
    pub refused_arm_yields: Vec<(usize, &'static str)>,
    pub refused_arm_shape: String,
    pub hoisted_ifs: u32,
    pub hoisted_yields: u32,
}

thread_local! {
    pub(crate) static UNIFORM_W64_CENSUS: std::cell::RefCell<Option<UniformW64Census>> =
        const { std::cell::RefCell::new(None) };
}

pub(crate) fn uniform_w64_census(f: impl FnOnce(&mut UniformW64Census)) {
    UNIFORM_W64_CENSUS.with(|c| {
        if let Some(c) = c.borrow_mut().as_mut() {
            f(c);
        }
    });
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Wave64Plan {
    pub active: bool,
    /// True on `Wave64::Paired` `Mesh`/`Amplification` stages with `total_threads > 32` that use
    /// `s_barrier` or Wave64 cross-subgroup ops. Hosts with `maxPreferredMeshWorkGroupInvocations == 32`
    /// execute multi-subgroup Mesh/Task workgroups serially on a single 32-lane subgroup between
    /// workgroup barriers and require every `OpControlBarrier(Workgroup)` to be in strictly
    /// workgroup-uniform control flow.
    pub coop_barrier: bool,
    pub independent_pairs: bool,
    pub total_threads: u32,
    pub num_warps: u32,
    pub max_waves: u32,
    pub always_has_partner: bool,
    exchanges: bool,
    pub needs_lds_sync: bool,
    pub needs_sync: bool,
    pub scalar_stride: u32,
    pub reserved_lds_bytes: u32,
}

impl Wave64Plan {
    fn named_pairs(&self) -> bool {
        self.independent_pairs && self.max_waves < 16
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LdsOp {
    None,
    Read,
    Write,
    Rewrite,
    Atomic,
    Barrier,
}

fn classify_lds_op(inst: &Instruction, wave64: bool) -> LdsOp {
    let Some(name) = inst.name() else {
        return LdsOp::None;
    };
    if name == "s_barrier" {
        return LdsOp::Barrier;
    }
    match inst.encoding {
        E::Ds => {
            if matches!(
                name,
                "ds_bpermute_b32" | "ds_permute_b32" | "ds_swizzle_b32" | "ds_append" | "ds_consume" | "ds_nop"
            ) {
                LdsOp::None
            } else if name.starts_with("ds_read") {
                LdsOp::Read
            } else if name.starts_with("ds_write") {
                LdsOp::Write
            } else {
                LdsOp::Atomic
            }
        }
        E::Mubuf
        | E::Mtbuf
        | E::Flat
        | E::Global
        | E::Scratch => match inst.fields(wave64) {
            Fields::Buffer { lds: true, .. }
            | Fields::Flat { lds: true, .. } => LdsOp::Write,
            _ => LdsOp::None,
        },
        _ => LdsOp::None,
    }
}

fn lds_op(inst: &Instruction, wave64: bool, rewrites: &HashSet<usize>) -> LdsOp {
    match classify_lds_op(inst, wave64) {
        LdsOp::Write if rewrites.contains(&inst.offset) => LdsOp::Rewrite,
        op => op,
    }
}

fn lds_rewrites(cfg: &Cfg, wave64: bool) -> HashSet<usize> {
    if cfg.uses_dynamic_vgprs {
        return HashSet::new();
    }
    let mut writes: HashMap<u32, Vec<usize>> = HashMap::new();
    for block in &cfg.blocks {
        let mut known: HashMap<u8, u32> = HashMap::new();
        for inst in &block.insts {
            let Some(name) = inst.name() else {
                known.clear();
                continue;
            };
            let fields = inst.fields(wave64);
            if let Fields::Ds { addr: Some(Operand::Vector { reg, .. }), offset0, offset1, gds: false, .. } = &fields
                && name.starts_with("ds_write")
                && let Some(&base) = known.get(reg)
            {
                let words = match name.rsplit('_').next() {
                    Some("b64") => 2,
                    Some("b96") => 3,
                    Some("b128") => 4,
                    _ => 1,
                };
                let starts = if name.starts_with("ds_write2") {
                    let step = 4 * words * if name.contains("st64") { 64 } else { 1 };
                    vec![u32::from(*offset0) * step, u32::from(*offset1) * step]
                } else {
                    vec![u32::from(*offset0) | u32::from(*offset1) << 8]
                };
                for word in starts.into_iter().flat_map(|at| (0..words).map(move |k| base.wrapping_add(at) / 4 + k)) {
                    writes.entry(word).or_default().push(inst.offset);
                }
            }
            let written = effects::vgprs(&fields, name).write;
            known.retain(|&reg, _| !written.contains(reg));
            if let Fields::Valu(v) = &fields
                && name == "v_mov_b32"
                && v.neg | v.abs == 0
                && v.sdwa.is_none()
                && v.dpp.is_none()
                && let (Some(Operand::Vector { reg, .. }), Some(src)) = (v.dst, v.src.first())
            {
                let bits = match *src {
                    Operand::Literal(bits) => Some(bits),
                    Operand::Const(code) => super::lower::inline_const(code),
                    _ => None,
                };
                if let Some(bits) = bits {
                    known.insert(reg, bits);
                }
            }
        }
    }
    writes
        .into_values()
        .filter(|sites| sites.iter().any(|site| *site != sites[0]))
        .flatten()
        .collect()
}

fn lds_step(state: &mut (bool, bool), op: LdsOp) -> bool {
    let (written, read) = *state;
    let (hazard, next) = match op {
        LdsOp::None => return false,
        LdsOp::Barrier => (false, (false, false)),
        LdsOp::Read => (written, (false, true)),
        LdsOp::Write => (read, (true, false)),
        LdsOp::Rewrite => (written || read, (true, false)),
        LdsOp::Atomic => (written || read, (true, true)),
    };
    *state = next;
    hazard
}

pub(super) fn lds_transitions<'a>(
    insts: &'a [Instruction], wave64: bool, entry: Option<(bool, bool)>, rewrites: &'a HashSet<usize>,
) -> impl Iterator<Item = usize> + 'a {
    entry.into_iter().flat_map(move |mut state| {
        insts.iter().enumerate().filter_map(move |(i, inst)| {
            lds_step(&mut state, lds_op(inst, wave64, rewrites)).then_some(i)
        })
    })
}

fn lds_inputs(cfg: &Cfg, wave64: bool, rewrites: &HashSet<usize>) -> Vec<(bool, bool)> {
    let n = cfg.blocks.len();
    let mut in_state = vec![(false, false); n];
    let mut hazard = false;
    let mut work: Vec<usize> = (0..n).collect();
    let mut in_work = vec![true; n];

    while let Some(b) = work.pop() {
        in_work[b] = false;
        let mut state = in_state[b];
        for inst in &cfg.blocks[b].insts {
            hazard |= lds_step(&mut state, lds_op(inst, wave64, rewrites));
        }
        let (written, read) = state;
        for s in cfg.successors(b) {
            let old = in_state[s];
            let next = (old.0 || written, old.1 || read);
            if next != old {
                in_state[s] = next;
                if !in_work[s] {
                    in_work[s] = true;
                    work.push(s);
                }
            }
        }
    }

    if hazard { in_state } else { Vec::new() }
}

pub(crate) fn has_nonuniform_barrier(cfg: &Cfg) -> bool {
    let n = cfg.blocks.len();
    if n <= 1 {
        return false;
    }
    let barrier_blocks: Vec<usize> = cfg
        .blocks
        .iter()
        .enumerate()
        .filter(|(_, b)| b.insts.iter().any(|i| i.name() == Some("s_barrier")))
        .map(|(idx, _)| idx)
        .collect();
    if barrier_blocks.is_empty() {
        return false;
    }

    let search = |start: usize, avoid: Option<usize>, hit: &dyn Fn(usize) -> bool| -> bool {
        let mut seen = vec![false; n];
        let mut stack = vec![start];
        seen[start] = true;
        while let Some(u) = stack.pop() {
            if Some(u) == avoid {
                continue;
            }
            if hit(u) {
                return true;
            }
            for v in cfg.successors(u) {
                if !seen[v] {
                    seen[v] = true;
                    stack.push(v);
                }
            }
        }
        false
    };
    let can_reach = |from: usize, target: usize| search(from, None, &|u| u == target);

    for (i, &b1) in barrier_blocks.iter().enumerate() {
        for &b2 in &barrier_blocks[i + 1..] {
            if !can_reach(b1, b2) && !can_reach(b2, b1) {
                return true;
            }
        }
    }

    let reaches_exit_avoiding = |start: usize, avoid: usize| {
        search(start, Some(avoid), &|u| matches!(cfg.blocks[u].term, Terminator::End))
    };

    for blk in &cfg.blocks {
        if let Terminator::Branch { cond_op, taken, not_taken } = blk.term
            && matches!(
                cond_op,
                Cond::Op("s_cbranch_execz" | "s_cbranch_execnz" | "s_cbranch_vccz" | "s_cbranch_vccnz")
            )
        {
            for &b in &barrier_blocks {
                if (can_reach(taken, b) && reaches_exit_avoiding(not_taken, b))
                    || (can_reach(not_taken, b) && reaches_exit_avoiding(taken, b))
                {
                    return true;
                }
            }
        }
    }
    false
}

pub(crate) fn is_ballot_producer(name: &str) -> bool {
    name.starts_with("v_cmp_")
        || name.starts_with("v_cmpx_")
        || name.contains("_co_")
        || name.starts_with("v_div_scale")
        || name.starts_with("v_mad_u64_u32")
        || name.starts_with("v_mad_i64_i32")
        || name == "s_wqm_b32"
        || name == "s_wqm_b64"
}

pub(super) fn is_safe_mask_b64_bitwise(name: &str) -> bool {
    matches!(
        name,
        "s_and_b64"
            | "s_or_b64"
            | "s_xor_b64"
            | "s_andn2_b64"
            | "s_orn2_b64"
            | "s_nand_b64"
            | "s_nor_b64"
            | "s_xnor_b64"
            | "s_not_b64"
            | "s_wqm_b64"
    ) || name.ends_with("_saveexec_b64")
        || name.ends_with("_wrexec_b64")
}

fn sop_dst(dst: &Option<Operand>) -> usize {
    match *dst {
        Some(Operand::Scalar { code, .. }) => usize::from(code & 0x7F),
        _ => 128,
    }
}

fn inline_srcs(fields: &Fields) -> &[Operand] {
    match fields {
        Fields::Sop { src, .. } => src.as_slice(),
        Fields::Valu(v) => v.src.as_slice(),
        _ => &[],
    }
}

fn literal(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c @ 128..=192) => Some(u32::from(c - 128)),
        Operand::Const(c @ 193..=208) => Some(0u32.wrapping_sub(u32::from(c - 192))),
        Operand::Literal(x) => Some(x),
        _ => None,
    }
}

fn is_wait(name: &str) -> bool {
    name == "s_nop" || name.starts_with("s_waitcnt")
}

fn is_filler(name: &str) -> bool {
    matches!(
        name,
        "s_waitcnt" | "s_waitcnt_vscnt" | "s_waitcnt_depctr" | "s_nop" | "v_nop" | "s_clause"
    )
}

fn plain_pick_cmp(v: &Valu, pick: usize, key: u8) -> bool {
    v.dpp.is_none()
        && v.sdwa.is_none()
        && v.abs == 0
        && v.neg == 0
        && v.src.len() >= 2
        && match (v.src[0], v.src[1]) {
            (Operand::Scalar { code, .. }, Operand::Vector { reg, .. })
            | (Operand::Vector { reg, .. }, Operand::Scalar { code, .. }) => {
                usize::from(code & 0x7F) == pick && reg == key
            }
            _ => false,
        }
}

pub(crate) fn is_scalar_uniform_vcmp(fields: &Fields, name: &str) -> bool {
    if !(name.starts_with("v_cmp_") || name.starts_with("v_cmpx_")) {
        return false;
    }
    if let Fields::Valu(v) = fields {
        v.dpp.is_none()
            && v.sdwa.is_none()
            && v.src.iter().all(|o| {
                !matches!(
                    o,
                    Operand::Vector { .. } | Operand::Attr { .. }
                )
            })
    } else {
        false
    }
}

pub(crate) fn non_exec_ballot_dst(fields: &Fields, name: &str) -> Option<u8> {
    if name.starts_with("v_cmpx_") {
        return None;
    }
    if name.starts_with("v_cmp_") {
        if let Fields::Valu(v) = fields {
            let code = match v.dst {
                Some(Operand::Scalar { code, .. }) => code,
                _ => 106,
            };
            return (code < 126).then_some(code);
        }
        return None;
    }
    if name.contains("_co_")
        || name.starts_with("v_div_scale")
        || name.starts_with("v_mad_u64_u32")
        || name.starts_with("v_mad_i64_i32")
    {
        if let Fields::Valu(v) = fields {
            let code = match v.carry {
                Some(Operand::Scalar { code, .. }) => code,
                None if name.contains("_co_") => 106,
                _ => return None,
            };
            return (code < 126).then_some(code);
        }
        return None;
    }
    if name == "s_wqm_b64"
        && let Fields::Sop {
            dst: Some(Operand::Scalar { code, .. }),
            ..
        } = fields
    {
        let c = code & 0x7F;
        return (c < 126).then_some(c);
    }
    None
}

fn compute_local_ballots(
    cfg: &Cfg,
    lane_regs: &HashMap<u8, LaneReg>,
    guards: Option<&HashSet<usize>>,
) -> HashSet<usize> {
    let mut input = vec![LiveScalars::default(); cfg.blocks.len()];
    let edges = cfg.liveness_edges();
    let mut spills = HashMap::<(u8, u8), u8>::new();
    let mut local_ballots = HashSet::new();
    loop {
        local_ballots.clear();
        let mut changed = false;
        for (b, blk) in cfg.blocks.iter().enumerate().rev() {
            let (mut need, killed) = blk.term.scalars(true);
            if guards.is_some_and(|g| g.contains(&b)) && blk.term.exec_edges().is_some() {
                need.regs = Sgprs::NONE;
            }
            if edges[b].is_empty() && matches!(blk.term, Terminator::IndirectJump { .. }) {
                need = LiveScalars::ALL;
            }
            for &s in &edges[b] {
                need = need.or(input.get(s).copied().unwrap_or(LiveScalars::ALL));
            }
            need.regs = need.regs.minus(killed.regs);
            for inst in blk.insts.iter().rev() {
                let name = inst.name().unwrap_or("");
                let fields = inst.fields(true);
                let e = Effects::of(inst, &fields, true);
                let after = need;
                need.regs = need.regs.minus(e.sgpr.def);
                need.scc = e.scc.read || (need.scc && !e.scc.write);
                if let Some(key) = pure_lane_slot(name, &fields, lane_regs)
                    && let Fields::Valu(v) = &fields
                {
                    let slot = spills.entry(key).or_default();
                    if name == "v_readlane_b32" {
                        if let Some(Operand::Scalar { code, .. }) = v.dst.filter(|_| e.sgpr.write.any()) {
                            let before = *slot;
                            *slot |= 1 << (code & 1);
                            if after.regs.has(usize::from(code)) {
                                *slot |= 4;
                            }
                            changed |= *slot != before;
                        }
                    } else if !matches!(v.src[0], Operand::Scalar { code, .. } if *slot & !(1 << (code & 1)) == 0) {
                        need.regs = need.regs.or(e.sgpr.read);
                    }
                    continue;
                }
                if guards.is_some() {
                    if (e.lanes.cross || e.lanes.quad || e.fence.message) && e.exec.masked {
                        need.regs = need.regs.or(e.exec.regs);
                    }
                    if name.starts_with("v_cmpx_") {
                        let local = !e.sgpr.write.overlaps(after.regs);
                        if local {
                            local_ballots.insert(inst.offset);
                        }
                        need.regs = need.regs.or(effects::operands(&fields, name).read);
                        if let Fields::Valu(v) = &fields {
                            if v.src.iter().any(|o| matches!(o, Operand::Const(251 | 252))) {
                                need.regs = need.regs.or(e.sgpr.read);
                            }
                        }
                        if !local && is_scalar_uniform_vcmp(&fields, name) {
                            need.regs = need.regs.or(e.exec.regs);
                        }
                        continue;
                    }
                    if let Fields::Sop { dst, src, .. } = &fields
                        && (is_safe_mask_b64_bitwise(name) || matches!(name, "s_mov_b64" | "s_cmov_b64" | "s_cselect_b64"))
                        && sop_dst(dst).is_multiple_of(2)
                        && src.iter().all(|o| !matches!(o, Operand::Const(251 | 252))
                            && !matches!(o, Operand::Scalar { code, .. } if !code.is_multiple_of(2)))
                        && !e.sgpr.write.overlaps(after.regs)
                        && !(e.scc.write && after.scc)
                    {
                        if name == "s_wqm_b64" {
                            local_ballots.insert(inst.offset);
                        }
                        continue;
                    }
                    if is_scalar_uniform_vcmp(&fields, name) && e.sgpr.write.overlaps(after.regs) {
                        need.regs = need.regs.or(e.exec.regs);
                    }
                }
                let wide = matches!(name, "s_mov_b64" | "s_cmov_b64" | "s_cselect_b64")
                    || (is_safe_mask_b64_bitwise(name) && !name.ends_with("exec_b64"));
                if (wide || name == "s_mov_b32") && let Fields::Sop { dst, src, .. } = &fields {
                    let d = sop_dst(dst);
                    let same_word = src.iter().all(|o| match *o {
                        Operand::Scalar { code, .. } => (usize::from(code) ^ d) & 1 == 0,
                        Operand::Const(251 | 252) => false,
                        _ => true,
                    });
                    if d < 126 && same_word && !(wide && d % 2 != 0)
                        && !e.sgpr.write.overlaps(after.regs)
                        && !(e.scc.write && after.scc)
                    {
                        if name == "s_wqm_b64" {
                            local_ballots.insert(inst.offset);
                        }
                        continue;
                    }
                }
                if let Some(d) = non_exec_ballot_dst(&fields, name) {
                    let pair = Sgprs::pair(d, true);
                    if d.is_multiple_of(2) && !pair.overlaps(after.regs) {
                        local_ballots.insert(inst.offset);
                    }
                    need.regs = need.regs.minus(pair);
                }
                let mut read = e.sgpr.read;
                if let Some(mask) = e.lanes.mask && mask.is_multiple_of(2) {
                    read = read.minus(e.lanes.mask_only);
                }
                need.regs = need.regs.or(read);
            }
            changed |= input[b] != need;
            input[b] = need;
        }
        if !changed {
            break;
        }
    }
    local_ballots
}

pub(super) fn writes_any_memory(inst: &Instruction, name: &str) -> bool {
    effects::memory(inst, &inst.fields(true), name).write.any()
}

fn is_full32_pure_valu(inst: &Instruction, name: &str) -> bool {
    if !matches!(inst.encoding, E::Vop1 | E::Vop2 | E::Vop3 | E::Vop3p) {
        return false;
    }
    if name.starts_with("v_cmp_")
        || name.starts_with("v_cmpx_")
        || name.starts_with("v_mbcnt_")
        || name.starts_with("v_permlane")
        || name.starts_with("v_movrel")
        || name.starts_with("v_swaprel")
        || name.starts_with("v_div_fmas_")
        || name.contains("_co_ci_")
        || name.contains("_fmac_")
        || name.contains("_mac_")
        || name.contains("dot2c")
        || name.contains("dot4c")
        || name.contains("dot8c")
        || matches!(
            name,
            "v_readlane_b32"
                | "v_readfirstlane_b32"
                | "v_writelane_b32"
                | "v_swap_b32"
                | "v_nop"
                | "v_cndmask_b32"
                | "v_fma_mixlo_f16"
                | "v_fma_mixhi_f16"
        )
    {
        return false;
    }
    !effects::half(name)
}

enum UniformWrite<'f> {
    Valu {
        reg: u8,
        srcs: &'f [Operand],
    },
    Load {
        reg: u8,
        dwords: u8,
        rsrc: Operand,
        soffset: Operand,
        addr: Option<Operand>,
    },
}

fn uniform_write<'f>(
    inst: &Instruction,
    name: &str,
    fields: &'f Fields,
) -> Option<UniformWrite<'f>> {
    if is_full32_pure_valu(inst, name) {
        let Fields::Valu(v) = fields else {
            return None;
        };
        return match v.dst {
            Some(Operand::Vector { reg, dwords })
                if dwords <= 1 && v.dpp.is_none() && v.sdwa.is_none() =>
            {
                Some(UniformWrite::Valu {
                    reg,
                    srcs: v.src.as_slice(),
                })
            }
            _ => None,
        };
    }
    if !matches!(inst.encoding, E::Mubuf | E::Mtbuf)
        || !name.contains("_load_")
        || name.contains("d16")
        || name.contains("_atomic_")
        || name.contains("_d16")
    {
        return None;
    }
    let Fields::Buffer {
        data: Some(Operand::Vector { reg, dwords }),
        addr,
        rsrc,
        soffset,
        offen,
        idxen,
        lds,
        tfe,
        cache,
        ..
    } = *fields
    else {
        return None;
    };
    (!lds && !tfe && !cache.glc && !cache.slc).then_some(UniformWrite::Load {
        reg,
        dwords: dwords.max(1),
        rsrc,
        soffset,
        addr: (offen || idxen).then_some(addr),
    })
}

fn compute_uniform_readfirstlanes(
    cfg: &Cfg,
    opts: &ShaderOptions,
    rq: &super::rayquery::Plan,
) -> HashSet<usize> {
    let mut out = HashSet::new();
    let exec_in = super::execflow::analyze(
        cfg,
        true,
        opts.stage == ShaderStage::Pixel,
        opts.dispatch_threads && opts.stage == ShaderStage::Compute,
        rq,
    );
    let pixel = opts.stage == ShaderStage::Pixel;
    for (b, blk) in cfg.blocks.iter().enumerate() {
        let mut st = exec_in.get(b).cloned();
        let mut uniform_v = [false; 256];
        for inst in &blk.insts {
            let name = inst.name().unwrap_or("");
            let fields = inst.fields(true);
            let is_all = st
                .as_ref()
                .is_some_and(|s| s.exec == super::execflow::ALL);
            if name == "v_readfirstlane_b32"
                && let Fields::Valu(v) = &fields
                && let Some(&Operand::Vector { reg, .. }) = v.src.first()
                && uniform_v[usize::from(reg)]
            {
                out.insert(inst.offset);
            }
            let vgpr_ok = |op: &Operand| match *op {
                Operand::Vector { reg, dwords } => (0..dwords.max(1)).all(|k| {
                    let idx = usize::from(reg) + usize::from(k);
                    idx < 256 && uniform_v[idx]
                }),
                Operand::Attr { .. } | Operand::Const(252) => false,
                _ => true,
            };
            let uniform = match uniform_write(inst, name, &fields) {
                Some(UniformWrite::Valu { reg, srcs }) => {
                    srcs.iter().all(vgpr_ok).then_some((reg, 1))
                }
                Some(UniformWrite::Load {
                    reg,
                    dwords,
                    rsrc,
                    soffset,
                    addr,
                }) => (matches!(rsrc, Operand::Scalar { .. })
                    && !matches!(
                        soffset,
                        Operand::Vector { .. } | Operand::Attr { .. } | Operand::Const(252)
                    )
                    && addr.is_none_or(|a| matches!(a, Operand::Vector { .. }) && vgpr_ok(&a)))
                .then_some((reg, dwords)),
                None => None,
            };
            if let Some((reg, dwords)) = uniform {
                for k in 0..dwords {
                    let r = usize::from(reg) + usize::from(k);
                    if r < 256 {
                        uniform_v[r] = is_all;
                    }
                }
            } else {
                for r in effects::vgprs(&fields, name).write.regs() {
                    uniform_v[usize::from(r)] = false;
                }
            }
            if let Some(s) = st.as_mut() {
                s.step(inst, true, pixel);
            }
        }
    }
    out
}

pub(crate) fn w64_inst_allows_pending_rfl(name: &str) -> bool {
    name == "v_readfirstlane_b32"
        || name == "s_nop"
        || name == "v_nop"
        || name.starts_with("s_waitcnt")
        || name == "s_clause"
}

fn compute_max_rfl_batch(cfg: &Cfg, uniform_rfl: &HashSet<usize>) -> u32 {
    let mut best = 1u32;
    for blk in &cfg.blocks {
        let mut pending = effects::Sgprs::NONE;
        for inst in &blk.insts {
            let name = inst.name().unwrap_or("");
            if !w64_inst_allows_pending_rfl(name) {
                pending = effects::Sgprs::NONE;
                continue;
            }
            let fields = inst.fields(true);
            let ops = effects::operands(&fields, name);
            if ops.read.0 & pending.0 != 0 || ops.write.has(126) || ops.write.has(127) {
                pending = effects::Sgprs::NONE;
            }
            if name == "v_readfirstlane_b32" && !uniform_rfl.contains(&inst.offset) {
                if let Fields::Valu(v) = &fields
                    && let Some(Operand::Scalar { code, .. }) = v.dst
                    && code != NULL
                    && code < 126
                {
                    pending = pending.or(effects::Sgprs::pair(code, false));
                    best = best.max(pending.0.count_ones());
                } else {
                    pending = effects::Sgprs::NONE;
                }
            } else {
                pending = pending.minus(ops.write);
            }
        }
    }
    best.min(8)
}

pub(crate) fn inst_yield_reason(
    inst: &Instruction,
    plan: &Wave64Plan,
    lane_regs: &HashMap<u8, LaneReg>,
    uniform_rfl: &HashSet<usize>,
    local_ballots: &HashSet<usize>,
    barriers_left_out: &HashSet<usize>,
) -> Option<&'static str> {
    let name = inst.name()?;
    if name == "s_barrier" {
        return (!barriers_left_out.contains(&inst.offset)).then_some(name);
    }
    if !plan.active {
        return None;
    }
    if plan.needs_lds_sync && classify_lds_op(inst, true) != LdsOp::None {
        return Some("lds");
    }
    cross_half_op(inst, name, lane_regs, uniform_rfl, local_ballots).any().then_some(name)
}

#[derive(Default)]
struct Exchange {
    ballot: bool,
    scalar: bool,
    xfer: bool,
}

impl Exchange {
    fn any(&self) -> bool {
        self.ballot || self.scalar || self.xfer
    }
}

fn cross_half_op(
    inst: &Instruction,
    name: &str,
    lane_regs: &HashMap<u8, LaneReg>,
    uniform_rfl: &HashSet<usize>,
    local_ballots: &HashSet<usize>,
) -> Exchange {
    Exchange {
        ballot: is_ballot_producer(name) && !local_ballots.contains(&inst.offset)
            && !is_scalar_uniform_vcmp(&inst.fields(true), name),
        scalar: (name == "v_readfirstlane_b32" && !uniform_rfl.contains(&inst.offset))
            || matches!(name, "ds_append" | "ds_consume"),
        xfer: inst.shifts_wave() || (name == "v_readlane_b32"
            && pure_lane_slot(name, &inst.fields(true), lane_regs).is_none()),
    }
}

fn region_is_coop_inlineable(region: &Region, block_yields: &[bool], loop_depth: usize) -> bool {
    region_has_no_exits(region, loop_depth) && !region_has_yield(region, block_yields)
}

pub(super) fn region_has_yield(region: &Region, block_yields: &[bool]) -> bool {
    region_any_block(region, &mut |b| block_yields[b])
}

pub(super) fn region_entry_block(region: &Region) -> Option<usize> {
    match region {
        Region::Block(b) | Region::End(b) => Some(*b),
        Region::If { header, .. } => Some(*header),
        Region::Seq(items) => items.iter().find_map(region_entry_block),
        Region::Loop(body) => region_entry_block(body),
        Region::Return
        | Region::Break
        | Region::Continue
        | Region::Exit(_)
        | Region::Dispatch(_) => None,
    }
}

fn region_has_no_exits(region: &Region, loop_depth: usize) -> bool {
    match region {
        Region::Block(_) => true,
        Region::End(_) | Region::Return => false,
        Region::Break | Region::Continue | Region::Exit(_) => loop_depth > 0,
        Region::Seq(items) | Region::Dispatch(items) => items
            .iter()
            .all(|item| region_has_no_exits(item, loop_depth)),
        Region::If {
            then_body,
            else_body,
            ..
        } => {
            region_has_no_exits(then_body, loop_depth)
                && else_body
                    .as_ref()
                    .is_none_or(|e| region_has_no_exits(e, loop_depth))
        }
        Region::Loop(body) => region_has_no_exits(body, loop_depth + 1),
    }
}

pub(super) fn region_any_block(r: &Region, f: &mut impl FnMut(usize) -> bool) -> bool {
    match r {
        Region::Block(b) | Region::End(b) => f(*b),
        Region::Return | Region::Break | Region::Continue | Region::Exit(_) => false,
        Region::Seq(v) | Region::Dispatch(v) => v.iter().any(|x| region_any_block(x, f)),
        Region::If {
            header,
            then_body,
            else_body,
            ..
        } => {
            f(*header)
                || region_any_block(then_body, f)
                || else_body.as_deref().is_some_and(|e| region_any_block(e, f))
        }
        Region::Loop(body) => region_any_block(body, f),
    }
}

fn active_barrier(inst: &Instruction, left_out: &HashSet<usize>) -> bool {
    inst.name() == Some("s_barrier") && !left_out.contains(&inst.offset)
}

fn region_is_empty(region: &Region) -> bool {
    match region {
        Region::Seq(items) => items.iter().all(region_is_empty),
        _ => false,
    }
}

pub(crate) fn extract_single_block_loop(body: &Region) -> Option<(usize, &'static str, bool)> {
    match body {
        Region::If {
            header,
            cond_op: Cond::Op(cond_op),
            then_body,
            else_body,
        } => match (then_body.as_ref(), else_body.as_deref()) {
            (Region::Continue, Some(Region::Break)) => Some((*header, cond_op, true)),
            (Region::Break, Some(Region::Continue)) => Some((*header, cond_op, false)),
            _ => None,
        },
        Region::Seq(items) if items.len() == 2 => {
            if let Region::If {
                header,
                cond_op: Cond::Op(cond_op),
                then_body,
                else_body: None,
            } = &items[0]
            {
                match (then_body.as_ref(), &items[1]) {
                    (Region::Continue, Region::Break) => Some((*header, cond_op, true)),
                    (Region::Break, Region::Continue) => Some((*header, cond_op, false)),
                    _ => None,
                }
            } else {
                None
            }
        }
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum HalfTaint {
    /// Identical value on both 32-lane half-warps (exact Wave64 value).
    Uniform,
    /// Per-half-warp 64-bit lane mask (`lo` exact on lanes 0..31, `hi` exact on lanes 32..63).
    Mask,
    /// Per-half-warp lane mask produced by a wave-uniform predicate (`pred ? EXEC_eid : 0`)
    /// under `exec_mask_id == eid`; all active lanes under any subset of `eid` share the same
    /// boolean outcome.
    UniformPredMask(u32),
    /// Per-half-warp 32-bit 0/1 boolean saved from `SCC` produced by a wave-uniform predicate
    /// masked with `EXEC` (`exec_mask_id == eid`): `0` whenever `my_word(EXEC_eid) == 0`,
    /// otherwise identical across both half-warps.
    UniformPredBool(u32),
    /// Lane mask written only on the `my_exec != 0` arm of an `EXEC`-zero `If` (or masked via
    /// `s_andn2_b64 dst, _, exec`) while `exec_mask_id` was `eid`; exact on every 1-bit of `eid`
    /// (and any subset of `eid`) and promoted to `Mask` when masked against a subset `EXEC`.
    MaskIfExec(u32),
    /// Lane-exact scalar inside an active equality-partitioned waterfall loop iteration.
    Waterfall,
    /// Divergent scalar across half-warps; must not be read and must be dead on region exit.
    Divergent,
}

impl HalfTaint {
    fn uniform_if(yes: bool) -> Self {
        if yes { Self::Uniform } else { Self::Divergent }
    }

    fn is_exact_mask(self) -> bool {
        matches!(self, Self::Uniform | Self::Mask | Self::UniformPredMask(_))
    }

    fn tracks_parity(self) -> bool {
        matches!(
            self,
            Self::Mask | Self::UniformPredMask(_) | Self::MaskIfExec(_)
        )
    }

    fn is_maskish(self) -> bool {
        self.is_exact_mask() || matches!(self, Self::MaskIfExec(_))
    }

    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Uniform, Self::Uniform) => Self::Uniform,
            (Self::UniformPredMask(a), Self::UniformPredMask(b)) if a != 0 && a == b => {
                Self::UniformPredMask(a)
            }
            (Self::UniformPredBool(a), Self::UniformPredBool(b)) if a != 0 && a == b => {
                Self::UniformPredBool(a)
            }
            (
                Self::Uniform | Self::Mask | Self::UniformPredMask(_),
                Self::Uniform | Self::Mask | Self::UniformPredMask(_),
            ) => Self::Mask,
            (Self::MaskIfExec(a), Self::MaskIfExec(b)) if a == b => Self::MaskIfExec(a),
            (Self::MaskIfExec(g), x) | (x, Self::MaskIfExec(g)) if x.is_exact_mask() => {
                Self::MaskIfExec(g)
            }
            (Self::Waterfall, Self::Waterfall) => Self::Waterfall,
            _ => Self::Divergent,
        }
    }

    fn combine_mask(self, other: Self) -> Option<Self> {
        match (self, other) {
            (Self::Uniform, Self::Uniform) => Some(Self::Uniform),
            (
                Self::Uniform | Self::Mask | Self::UniformPredMask(_),
                Self::Uniform | Self::Mask | Self::UniformPredMask(_),
            ) => Some(Self::Mask),
            (Self::MaskIfExec(a), Self::MaskIfExec(b)) if a == b => Some(Self::MaskIfExec(a)),
            (Self::MaskIfExec(g), x) | (x, Self::MaskIfExec(g)) if x.is_exact_mask() => {
                Some(Self::MaskIfExec(g))
            }
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SccTaint {
    Uniform,
    /// `SCC == (my_word(EXEC) != 0)` from a recorded `local_scc64` `EXEC`-writing op.
    MaskExecNz,
    /// `SCC == (B && my_word(EXEC_eid) != 0)` where `B` is wave-uniform.
    UniformPredNz(u32),
    /// `SCC == (my_word(s[reg:reg+1]) != 0)` from a 64-bit mask op at `inst_off` (not yet
    /// recorded in `local_scc64` until a loop branch consumes it).
    MaskPairNz { reg: u8, inst_off: usize },
    /// Pure function of the current equality-partitioned waterfall key (valid only inside
    /// a waterfall loop iteration; never allowed to drive a branch).
    Waterfall,
    Divergent,
}

impl SccTaint {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Uniform, Self::Uniform) => Self::Uniform,
            (Self::MaskExecNz, Self::MaskExecNz) => Self::MaskExecNz,
            (Self::UniformPredNz(a), Self::UniformPredNz(b)) if a != 0 && a == b => {
                Self::UniformPredNz(a)
            }
            (
                Self::MaskPairNz { reg: r1, inst_off: o1 },
                Self::MaskPairNz { reg: r2, inst_off: o2 },
            ) if r1 == r2 && o1 == o2 => Self::MaskPairNz { reg: r1, inst_off: o1 },
            (Self::Waterfall, Self::Waterfall) => Self::Waterfall,
            _ => Self::Divergent,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Word {
    taint: HalfTaint,
    /// Source word parity (`0` = low 32-bit word, `1` = high 32-bit word) for per-half-warp
    /// mask words temporarily moved/swapped through opposite-parity SGPRs.
    parity: u8,
    z_depth: u32,
    /// Copy-equivalence value ID (`0` = unknown/distinct, `> 0` = shared SSA identity copied
    /// through `s_mov_b64`/`s_mov_b32`/pure `v_writelane_b32`/`v_readlane_b32`).
    val_id: u32,
    /// True when 64-bit SGPR pair starting at `c` holds a wave-uniform all-0 or all-1 mask
    /// (`0x0` or `0xFFFF_FFFF_FFFF_FFFF`, e.g. from `s_cselect_b64 dst, -1, 0`).
    uniform_bool_mask: bool,
    /// True when 64-bit SGPR pair starting at `c` is provably non-zero in this half-warp's word.
    known_nz: bool,
    /// Known compile-time 32-bit literal value in SGPR `c` (survives diverged loops/branches
    /// when every exit/arm unconditionally assigns the exact same literal constant).
    const_val: Option<u32>,
    /// True when SGPR `c` is provably a uniform `0` or `1` boolean (e.g. from `s_mov_b32 dst, src_scc`),
    /// so `s_cmp_lg_i32/u32 c, 0` followed by `s_mov_b32 dst, src_scc` is an exact identity on `val_id[c]`.
    bool01: bool,
    /// `(mask_vid, old_vid)` recording that whenever the 64-bit mask identified by `mask_vid`
    /// is `0`, SGPR `c` equals `old_vid` (e.g., `s_andn2_b64 dst, src, exec` followed by
    /// `s_or_b64 dst, dst, v_cmp_res`), so skipping it when `mask == 0` preserves exact `Mask`.
    eq_when_zero: (u32, u32),
    /// `mask_vid` (`> 0`) recording that whenever the 64-bit mask identified by `mask_vid` is
    /// `0`, SGPR `c` is provably `0` (e.g., `v_cmp_*` under `EXEC == mask_vid`).
    zero_when_zero: u32,
}

impl Word {
    fn new(
        taint: HalfTaint,
        parity: u8,
        z_depth: u32,
        val_id: u32,
        const_val: Option<u32>,
    ) -> Self {
        Self {
            taint,
            parity,
            z_depth,
            val_id,
            const_val,
            bool01: matches!(const_val, Some(0 | 1)),
            uniform_bool_mask: false,
            known_nz: false,
            eq_when_zero: (0, 0),
            zero_when_zero: 0,
        }
    }

    fn same_value(self, other: Self) -> bool {
        self.val_id != 0 && self.val_id == other.val_id && self.parity == other.parity
    }

    fn join(mut self, other: Self, index: usize) -> Self {
        let mut taint = self.taint.join(other.taint);
        if taint.tracks_parity() {
            if self.taint == HalfTaint::Uniform {
                self.parity = other.parity;
            } else if other.taint != HalfTaint::Uniform && self.parity != other.parity {
                taint = HalfTaint::Divergent;
            }
        }
        if !taint.tracks_parity() {
            self.parity = (index & 1) as u8;
        }
        self.taint = taint;
        self.z_depth = if taint == HalfTaint::Divergent {
            0
        } else {
            self.z_depth.min(other.z_depth)
        };
        if taint == HalfTaint::Divergent || self.val_id != other.val_id {
            self.val_id = 0;
        }
        self.common(other);
        self
    }

    fn common(&mut self, other: Self) {
        self.uniform_bool_mask &= other.uniform_bool_mask;
        self.known_nz &= other.known_nz;
        self.bool01 &= other.bool01;
        if self.const_val != other.const_val {
            self.const_val = None;
        }
        if self.eq_when_zero != other.eq_when_zero {
            self.eq_when_zero = (0, 0);
        }
        if self.zero_when_zero != other.zero_when_zero {
            self.zero_when_zero = 0;
        }
    }

    fn converge(mut self, rest: impl Iterator<Item = Self>, depth: u32) -> Self {
        self.z_depth = self.z_depth.min(depth);
        for other in rest {
            self.taint = self.taint.join(other.taint);
            self.z_depth = self.z_depth.min(other.z_depth);
            self.common(other);
        }
        self
    }
}

#[derive(Clone, PartialEq, Eq)]
struct HalfStateData {
    words: [Word; 128],
    scc: SccTaint,
    /// When `scc == SccTaint::Uniform` was produced by `s_cmp_lg_i32/u32 s, 0` on a `bool01`
    /// SGPR `s`, records `val_id[s]` so `s_mov_b32 dst, src_scc` preserves `val_id[s]`.
    scc_bool_vid: u32,
    /// `(taint, source_word_parity, z_depth, val_id)` for pure `lane_regs` scalar spill slots.
    lanes: HashMap<(u8, u8), (HalfTaint, u8, u32, u32)>,
    /// Generation counter incremented on every `EXEC` write; tags `MaskIfExec(gen)`.
    exec_gen: u32,
    /// `val_id` representing the current `EXEC` mask (for VGPR uniformity subset tracking).
    exec_mask_id: u32,
    /// For each VGPR `r`, `0` if not wave-uniform, else the `exec_mask_id` under which `v[r]`
    /// was written with an identical value across all active lanes.
    vgpr_u_exec: [u32; 256],
    /// Per-exit states saved by an immediately preceding `Region::Loop` that used `Region::Exit(k)`:
    /// `(d_loop, diverged, exit_idx -> joined_state)` consumed by the following `Region::Dispatch`.
    pending_dispatch: Option<(u32, bool, HashMap<u32, HalfState>)>,
    /// Minimum `z_depth` required on `EXEC` (`s[126:127]`) after a half-warp early-exited via
    /// `s_cbranch_execz -> Return/End` in a barrier-free `LocalHalf` suffix. Any subsequent
    /// instruction that depends on `EXEC` must keep `z_depth[126..=127] >= exit_exec_depth` so
    /// the exited half-warp would provably have stayed `EXEC == 0` for the entire rest of the shader.
    exit_exec_depth: u32,
}

/// Heap-boxed so recursive `step_region` frames stay tiny even on deeply nested shaders.
#[derive(Clone, PartialEq, Eq)]
struct HalfState(Box<HalfStateData>);

impl std::ops::Deref for HalfState {
    type Target = HalfStateData;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for HalfState {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl HalfState {
    fn entry(exec_known_nz: bool) -> Self {
        let mut st = Self(Box::new(HalfStateData {
            words: std::array::from_fn(|c| {
                Word::new(HalfTaint::Uniform, (c & 1) as u8, 0, c as u32 + 1, None)
            }),
            scc: SccTaint::Uniform,
            scc_bool_vid: 0,
            lanes: HashMap::new(),
            exec_gen: 1,
            exec_mask_id: 127, // matches initial `val_id[126]`
            vgpr_u_exec: [0; 256],
            pending_dispatch: None,
            exit_exec_depth: 0,
        }));
        st.set_pair_nz(126, exec_known_nz);
        st
    }

    fn ensure_val_ids(&mut self, tracker: &mut HalfTracker) {
        for c in 0..128 {
            if self.words[c].val_id == 0 && self.words[c].taint.is_maskish() {
                self.words[c].val_id = tracker.fresh();
            }
        }
        for (t, _, _, v) in self.lanes.values_mut() {
            if *v == 0 && t.is_maskish() {
                *v = tracker.fresh();
            }
        }
    }

    fn join(&self, other: &Self, fallback_eid: u32) -> Self {
        let mut out = self.0.clone();
        out.pending_dispatch = None;
        out.exit_exec_depth = self.exit_exec_depth.max(other.exit_exec_depth);
        for (i, word) in out.words.iter_mut().enumerate() {
            *word = word.join(other.words[i], i);
        }
        out.lanes.clear();
        for (&k, &(t1, p1, z1, v1)) in &self.lanes {
            if let Some(&(t2, p2, z2, v2)) = other.lanes.get(&k) {
                let mut t = t1.join(t2);
                if t == HalfTaint::Mask && p1 != p2 {
                    t = HalfTaint::Divergent;
                }
                let vid = if v1 != 0 && v1 == v2 { v1 } else { 0 };
                out.lanes.insert(k, (t, p1, z1.min(z2), vid));
            } else {
                let t = t1.join(HalfTaint::Uniform);
                out.lanes.insert(k, (t, p1, 0, 0));
            }
        }
        for (&k, &(t2, p2, _, _)) in &other.lanes {
            if !self.lanes.contains_key(&k) {
                let t = HalfTaint::Uniform.join(t2);
                out.lanes.insert(k, (t, p2, 0, 0));
            }
        }
        for r in 0..256 {
            if self.vgpr_u_exec[r] == 0 || self.vgpr_u_exec[r] != other.vgpr_u_exec[r] {
                out.vgpr_u_exec[r] = 0;
            }
        }
        out.exec_gen = if self.exec_gen != 0 && self.exec_gen == other.exec_gen {
            self.exec_gen
        } else {
            0
        };
        out.exec_mask_id = if self.exec_mask_id != 0 && self.exec_mask_id == other.exec_mask_id {
            self.exec_mask_id
        } else {
            fallback_eid
        };
        out.scc = self.scc.join(other.scc);
        out.scc_bool_vid = if self.scc_bool_vid != 0 && self.scc_bool_vid == other.scc_bool_vid {
            self.scc_bool_vid
        } else {
            0
        };

        Self(out)
    }

    fn common_word(arms: &[&Self], c: usize, depth: u32) -> Option<Word> {
        let first = arms[0].words[c];
        let rest = arms[1..].iter().map(|s| s.words[c]);
        rest.clone()
            .all(|w| first.same_value(w))
            .then(|| first.converge(rest, depth))
    }

    fn op64_is_uniform_bool_mask(&self, op: &Operand) -> bool {
        match *op {
            Operand::Const(128 | 193) => true, // 0 or -1
            Operand::Scalar { code, dwords } => {
                let c = usize::from(code & 0x7F);
                c < 127
                    && self.words[c].taint == HalfTaint::Uniform
                    && self.words[c].uniform_bool_mask
                    && (dwords < 2
                        || (self.words[c + 1].taint == HalfTaint::Uniform
                            && self.words[c + 1].uniform_bool_mask))
            }
            _ => false,
        }
    }

    fn op64_known_nz(&self, op: &Operand) -> bool {
        match *op {
            Operand::Const(193) => true, // -1 (all 64 bits set)
            Operand::Scalar { code, .. } => {
                let c = usize::from(code & 0x7F);
                c < 127 && self.words[c].known_nz && self.words[c + 1].known_nz
            }
            _ => false,
        }
    }

    fn clamp_z_depth(&mut self, max_d: u32) {
        for z in self.zero_depths() {
            *z = (*z).min(max_d);
        }
    }

    fn zero_depths(&mut self) -> impl Iterator<Item = &mut u32> {
        self.0
            .words
            .iter_mut()
            .map(|w| &mut w.z_depth)
            .chain(self.0.lanes.values_mut().map(|(_, _, z, _)| z))
            .filter(|z| **z != u32::MAX)
    }

    /// Collapses `z_depth` after a diverged one-arm-exits branch or loop break/continue at
    /// `branch_d` back to `target_d`: registers provably zero for this branch (`>= branch_d`)
    /// clamp to `target_d`, while registers NOT provably zero for this branch (`< branch_d`)
    /// drop to `0` so they cannot falsely satisfy `>= target_d` in the fallthrough or backedge.
    fn collapse_diverged_depth(&mut self, branch_d: u32, target_d: u32) {
        for z in self.zero_depths() {
            *z = if *z >= branch_d { target_d } else { 0 };
        }
    }

    fn op64_taint(&self, op: &Operand) -> HalfTaint {
        match *op {
            Operand::Scalar { code, dwords } => {
                let c = usize::from(code & 0x7F);
                let word_t = |idx: usize| -> HalfTaint {
                    if idx >= 128 {
                        return HalfTaint::Uniform;
                    }
                    let t = self.words[idx].taint;
                    if t.tracks_parity() && self.words[idx].parity != (idx - c) as u8 {
                        HalfTaint::Divergent
                    } else {
                        t
                    }
                };
                let lo = word_t(c);
                if dwords >= 2 && c + 1 < 128 {
                    lo.join(word_t(c + 1))
                } else {
                    lo
                }
            }
            Operand::Const(251) => HalfTaint::uniform_if(self.vcc_uniform()),
            Operand::Const(252) => HalfTaint::uniform_if(
                self.words[126..]
                    .iter()
                    .all(|w| w.taint == HalfTaint::Uniform),
            ),
            Operand::Const(253) => HalfTaint::uniform_if(self.scc == SccTaint::Uniform),
            _ => HalfTaint::Uniform,
        }
    }

    fn op64_zdepth(&self, op: &Operand) -> u32 {
        match *op {
            Operand::Scalar { code, dwords } => {
                let c = usize::from(code & 0x7F);
                let lo = self.words[c].z_depth;
                if dwords >= 2 && c + 1 < 128 {
                    lo.min(self.words[c + 1].z_depth)
                } else {
                    lo
                }
            }
            Operand::Const(128) | Operand::Literal(0) => u32::MAX,
            _ => 0,
        }
    }

    fn op64_val_ids(&self, op: &Operand) -> (u32, u32) {
        match *op {
            Operand::Scalar { code, dwords } => {
                let c = usize::from(code & 0x7F);
                let lo = self.words[c].val_id;
                let hi = if dwords >= 2 && c + 1 < 128 {
                    self.words[c + 1].val_id
                } else {
                    0
                };
                (lo, hi)
            }
            _ => (0, 0),
        }
    }

    fn join_all(states: &[HalfState], fallback_eid: u32) -> HalfState {
        states[1..]
            .iter()
            .fold(states[0].clone(), |acc, s| acc.join(s, fallback_eid))
    }

    fn pair_z(&self, c: usize) -> u32 {
        self.words[c].z_depth.min(self.words[c + 1].z_depth)
    }

    fn exec_known_nz(&self) -> bool {
        self.words[126..].iter().all(|word| word.known_nz)
    }

    fn exec_guarded(arms: &[&Self], depth: u32) -> bool {
        arms.iter()
            .all(|s| s.exec_exact() && s.pair_z(126) >= depth)
    }

    fn join_exec(&mut self, arms: &[&Self], guarded: bool, depth: u32, tracker: &mut HalfTracker) {
        let first = arms[0];
        let same = arms.iter().all(|s| s.has_exec(first));
        let nz = same
            && (arms.iter().all(|s| s.exec_known_nz())
                || (self.has_exec(first) && self.exec_known_nz()));
        let taint = if same {
            [126, 127]
                .into_iter()
                .flat_map(|i| arms.iter().map(move |s| s.words[i].taint))
                .reduce(HalfTaint::join)
                .unwrap()
        } else if guarded {
            HalfTaint::Mask
        } else {
            HalfTaint::Divergent
        };
        for c in [126, 127] {
            let z = if same || guarded {
                arms.iter().fold(depth, |z, s| z.min(s.words[c].z_depth))
            } else {
                0
            };
            let id = if same { first.words[c].val_id } else { 0 };
            self.set_word(c, taint, (c & 1) as u8, z, id, None);
        }
        self.set_pair_nz(126, nz);
        self.exec_mask_id = if same {
            first.exec_mask_id
        } else if guarded {
            tracker.fresh()
        } else {
            0
        };
    }

    fn has_exec(&self, other: &Self) -> bool {
        [126, 127]
            .into_iter()
            .all(|c| self.words[c].val_id != 0 && self.words[c].val_id == other.words[c].val_id)
    }

    fn exec_exact(&self) -> bool {
        self.words[126].taint.is_exact_mask() && self.words[127].taint.is_exact_mask()
    }

    fn vcc_uniform(&self) -> bool {
        self.words[106].taint == HalfTaint::Uniform && self.words[107].taint == HalfTaint::Uniform
    }

    fn copies_pair(&self, c: usize, base: usize) -> bool {
        let (v0, v1) = (self.words[base].val_id, self.words[base + 1].val_id);
        v0 != 0 && v1 != 0 && self.words[c].val_id == v0 && self.words[c + 1].val_id == v1
    }

    fn sgprs_uniform(&self, code: u8, dwords: u8) -> bool {
        (0..dwords.max(1)).all(|k| {
            let c = usize::from(code.saturating_add(k));
            c >= 128 || self.words[c].taint == HalfTaint::Uniform
        })
    }

    fn vgprs_uniform(&self, tracker: &HalfTracker, reg: u8, dwords: u8) -> bool {
        (0..dwords.max(1)).all(|k| {
            let r = usize::from(reg) + usize::from(k);
            r < 256 && tracker.exec_is_subset_of(self.exec_mask_id, self.vgpr_u_exec[r])
        })
    }

    fn scalar_srcs_ok(&self, ops: &[Operand], allow_waterfall: bool) -> bool {
        ops.iter().all(|o| match *o {
            Operand::Scalar { code, dwords } => (0..dwords.max(1)).all(|k| {
                let c = usize::from(code.saturating_add(k));
                c >= 128
                    || match self.words[c].taint {
                        HalfTaint::Uniform => true,
                        HalfTaint::Waterfall => allow_waterfall,
                        _ => false,
                    }
            }),
            _ => true,
        })
    }

    fn copy_id(&mut self, c: usize, tracker: &mut HalfTracker) -> u32 {
        if self.words[c].val_id == 0
            && (self.words[c].taint.is_exact_mask()
                || matches!(self.words[c].taint, HalfTaint::UniformPredBool(_)))
        {
            self.words[c].val_id = tracker.fresh();
        }
        self.words[c].val_id
    }

    fn set_word(&mut self, c: usize, t: HalfTaint, parity: u8, z: u32, vid: u32, cv: Option<u32>) {
        self.words[c] = Word::new(t, parity, z, vid, cv);
    }

    fn clobber_word(&mut self, c: usize, t: HalfTaint, vid: u32) {
        self.set_word(c, t, (c & 1) as u8, 0, vid, None);
    }

    fn set_exec_words(&mut self, t: HalfTaint, z: u32) {
        for c in [126, 127] {
            self.set_word(c, t, (c & 1) as u8, z, self.words[c].val_id, None);
        }
    }

    fn invalidate_scc_pair(&mut self, c: usize) {
        if let SccTaint::MaskPairNz { reg, .. } = self.scc
            && (c == usize::from(reg) || c == usize::from(reg) + 1)
        {
            self.scc = SccTaint::Divergent;
        }
    }

    fn forget_scc(&mut self, w: &WriteLog) {
        if w.scc {
            self.scc = SccTaint::Divergent;
            self.scc_bool_vid = 0;
        } else if let SccTaint::MaskPairNz { reg, .. } = self.scc
            && w.sgpr.touches(usize::from(reg), 2)
        {
            self.scc = SccTaint::Divergent;
        }
    }

    fn forget_vgprs(&mut self, w: &WriteLog) {
        for r in w.vgpr.regs() {
            self.vgpr_u_exec[usize::from(r)] = 0;
        }
    }

    fn poison_lanes<'k>(&mut self, keys: impl IntoIterator<Item = &'k (u8, u8)>) {
        for &key in keys {
            self.lanes.insert(key, (HalfTaint::Divergent, 0, 0, 0));
        }
    }

    fn raise_pair(&mut self, c: usize, to: u32) {
        self.words[c].z_depth = self.words[c].z_depth.max(to);
        self.words[c + 1].z_depth = self.words[c + 1].z_depth.max(to);
    }

    fn raise_zero_depth(&mut self, base: usize, gate: u32, to: u32) {
        if self.pair_z(base) < gate {
            return;
        }
        self.raise_pair(base, to);
        for c in 0..125 {
            if self.copies_pair(c, base) && self.pair_z(c) >= gate {
                self.raise_pair(c, to);
            }
        }
    }

    fn set_pair_nz(&mut self, base: usize, nz: bool) {
        self.words[base].known_nz = nz;
        self.words[base + 1].known_nz = nz;
    }

    fn mark_nz(&mut self, base: usize) {
        self.set_pair_nz(base, true);
        if base != 126 && self.copies_pair(126, base) {
            self.set_pair_nz(126, true);
        }
        for c in 0..125 {
            if self.copies_pair(c, base) {
                self.set_pair_nz(c, true);
            }
        }
    }

    fn clear_nz(&mut self, base: usize) {
        self.set_pair_nz(base, false);
        if base != 126 && self.copies_pair(126, base) {
            self.set_pair_nz(126, false);
        }
    }
}

struct HalfTracker {
    next_id: u32,
    exec_parent: HashMap<u32, u32>,
}

impl HalfTracker {
    fn new() -> Self {
        Self {
            next_id: 256,
            exec_parent: Default::default(),
        }
    }

    fn fresh(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id = id.wrapping_add(1).max(256);
        id
    }

    fn narrow_exec(&mut self, state: &mut HalfState) {
        let prev = state.exec_mask_id;
        self.set_exec_mask_id(state, 0, 0);
        if prev != 0 {
            self.exec_parent.insert(state.exec_mask_id, prev);
        }
    }

    fn set_exec_mask_id(&mut self, state: &mut HalfState, new_lo_id: u32, new_hi_id: u32) {
        state.exec_gen = state.exec_gen.wrapping_add(1);
        let id = if new_lo_id != 0 { new_lo_id } else { self.fresh() };
        state.exec_mask_id = id;
        state.words[126].val_id = id;
        state.words[127].val_id = if new_hi_id != 0 { new_hi_id } else { self.fresh() };
    }

    fn if_exec_covers(&self, t: HalfTaint, eid: u32) -> bool {
        matches!(t, HalfTaint::MaskIfExec(e) if self.exec_is_subset_of(eid, e))
    }

    fn exact_under(&self, t: HalfTaint, eid: u32) -> bool {
        t.is_exact_mask() || self.if_exec_covers(t, eid)
    }

    fn exec_is_subset_of(&self, mut cur: u32, superset: u32) -> bool {
        if superset == 0 || cur == 0 {
            return false;
        }
        for _ in 0..32 {
            if cur == superset {
                return true;
            }
            let Some(&p) = self.exec_parent.get(&cur) else {
                return false;
            };
            cur = p;
        }
        false
    }
}

#[derive(Clone, Default)]
struct WriteLog {
    sgpr: Sgprs,
    vgpr: Vgprs,
    scc: bool,
    lanes: HashSet<(u8, u8)>,
}

impl WriteLog {
    fn scalars(&self) -> Sgprs {
        self.sgpr.minus(Sgprs::EXEC)
    }

    fn merge_from(&mut self, other: &Self) {
        self.sgpr = self.sgpr.or(other.sgpr);
        self.vgpr.union_with(other.vgpr);
        self.scc |= other.scc;
        self.lanes.extend(other.lanes.iter().copied());
    }
}

#[derive(Default, Clone)]
struct LocalHalfMeta {
    scc64: HashSet<usize>,
    guarded_waterfalls: HashSet<usize>,
    /// `Region::If` header block indices whose `s_cbranch_vccz`/`s_cbranch_vccnz` tests a
    /// per-half-warp `UniformPredMask` (must test `my_word(vcc) == 0` instead of `(lo|hi) == 0`).
    local_vcc_branches: HashSet<usize>,
}

#[derive(Default)]
struct ArmScan {
    w: Box<WriteLog>,
    scc64: HashSet<usize>,
    vcc_br: HashSet<usize>,
}

struct LoopRunCtx {
    entry_guard_depth: u32,
    diverged_exit: bool,
    /// 64-bit SGPR mask pair bases `r` (`s[r:r+1]`) tested by a diverged `MaskPairNz`
    /// loop exit/continue branch (`s_andn2_b64 s[r:r+1], s[r:r+1], exec` + `s_cbranch_scc0/1`).
    zero_mask_regs: Vec<u8>,
    break_states: Vec<HalfState>,
    exit_states: HashMap<u32, Vec<HalfState>>,
    cont_states: Vec<HalfState>,
    writes: Box<WriteLog>,
}

impl LoopRunCtx {
    fn add_zero_reg(&mut self, r: u8) {
        if !self.zero_mask_regs.contains(&r) {
            self.zero_mask_regs.push(r);
        }
    }

    fn note_zero_pairs(&mut self, min_d: u32, pair_z: impl Fn(usize) -> u32) {
        for r in (0..=126usize).step_by(2) {
            let zd = pair_z(r);
            if zd >= min_d && zd != u32::MAX {
                self.add_zero_reg(r as u8);
            }
        }
    }
}

type Continuation<'a> = (super::cfg::LiveScalars, &'a [bool]);

fn pure_lane_slot(
    name: &str,
    fields: &Fields,
    lane_regs: &HashMap<u8, LaneReg>,
) -> Option<(u8, u8)> {
    let Fields::Valu(v) = fields else {
        return None;
    };
    let reg = match (name, v.src.first(), v.dst) {
        ("v_readlane_b32", Some(&Operand::Vector { reg, .. }), _)
        | ("v_writelane_b32", _, Some(Operand::Vector { reg, .. })) => reg,
        _ => return None,
    };
    let lane = super::execflow::const_lane(v.src.get(1)?, true)?;
    lane_regs
        .get(&reg)
        .is_some_and(|lr| lr.pure)
        .then_some((reg, lane))
}

struct CoopLocalMeta {
    plan: Wave64Plan,
    live_in: Vec<super::cfg::LiveScalars>,
    lane_slot_idx: HashMap<(u8, u8), usize>,
    lane_live_in: Vec<Vec<bool>>,
    no_lanes_live: Vec<bool>,
}

impl CoopLocalMeta {
    fn entry(&self, b: usize) -> Continuation<'_> {
        (self.live_in[b], &self.lane_live_in[b])
    }

    fn on_return(&self) -> Continuation<'_> {
        (super::cfg::LiveScalars::default(), &self.no_lanes_live)
    }

    fn new(cfg: &Cfg, plan: Wave64Plan, lane_regs: &HashMap<u8, LaneReg>) -> Self {
        let (live_in, _) = cfg.compute_sgpr_liveness(true);
        let slot_of = |inst: &Instruction| {
            let name = inst.name().unwrap_or("");
            if !matches!(name, "v_readlane_b32" | "v_writelane_b32") {
                return None;
            }
            pure_lane_slot(name, &inst.fields(true), lane_regs)
                .map(|slot| (name == "v_writelane_b32", slot))
        };
        let mut lane_slot_idx: HashMap<(u8, u8), usize> = HashMap::new();
        for inst in cfg.blocks.iter().flat_map(|blk| &blk.insts) {
            if let Some((_, slot)) = slot_of(inst) {
                let next_i = lane_slot_idx.len();
                lane_slot_idx.entry(slot).or_insert(next_i);
            }
        }
        let n_blks = cfg.blocks.len();
        let n_lanes = lane_slot_idx.len();
        let mut lane_live_in = vec![vec![false; n_lanes]; n_blks];
        if n_lanes > 0 {
            let mut blk_use = vec![vec![false; n_lanes]; n_blks];
            let mut blk_def = vec![vec![false; n_lanes]; n_blks];
            for (bi, blk) in cfg.blocks.iter().enumerate() {
                for inst in &blk.insts {
                    if let Some((is_write, slot)) = slot_of(inst)
                        && let Some(&idx) = lane_slot_idx.get(&slot)
                    {
                        if is_write {
                            blk_def[bi][idx] = true;
                        } else if !blk_def[bi][idx] {
                            blk_use[bi][idx] = true;
                        }
                    }
                }
            }
            let succs: Vec<Vec<usize>> = (0..n_blks).map(|b| cfg.successors(b)).collect();
            let mut changed = true;
            while changed {
                changed = false;
                for bi in (0..n_blks).rev() {
                    let mut out_v = vec![false; n_lanes];
                    for &s in &succs[bi] {
                        if s < n_blks {
                            for k in 0..n_lanes {
                                out_v[k] |= lane_live_in[s][k];
                            }
                        }
                    }
                    let mut in_v = vec![false; n_lanes];
                    for k in 0..n_lanes {
                        in_v[k] = blk_use[bi][k] || (out_v[k] && !blk_def[bi][k]);
                    }
                    if in_v != lane_live_in[bi] {
                        lane_live_in[bi] = in_v;
                        changed = true;
                    }
                }
            }
        }
        Self {
            plan,
            live_in,
            lane_slot_idx,
            lane_live_in,
            no_lanes_live: vec![false; n_lanes],
        }
    }
}

#[derive(Clone, Copy)]
struct HalfWalk<'m> {
    yields: &'m [bool],
    meta: Option<&'m CoopLocalMeta>,
}

impl<'m> HalfWalk<'m> {
    fn at(self, region: &Region) -> Option<Continuation<'m>> {
        self.meta
            .and_then(|meta| region_entry_block(region).map(|b| meta.entry(b)))
    }

    fn after(self, rest: &[Region], cont: Option<Continuation<'m>>) -> Option<Continuation<'m>> {
        match rest.iter().find(|r| !region_is_empty(r)) {
            None => cont,
            Some(Region::Return) => self.meta.map(CoopLocalMeta::on_return),
            Some(next) => self.at(next),
        }
    }
}

struct CoopLocalEnv<'a> {
    cfg: &'a Cfg,
    meta: &'a CoopLocalMeta,
    lane_regs: &'a HashMap<u8, LaneReg>,
    uniform_rfl: &'a HashSet<usize>,
    exec_in: &'a [super::execflow::ExecState],
    allow_early_exit: bool,
    tracker: HalfTracker,
}

impl<'a> CoopLocalEnv<'a> {
    fn exit_reconverges(&self, state: &HalfState, next: Option<Continuation<'_>>) -> bool {
        let live = next.map_or(super::cfg::LiveScalars::ALL, |(live, _)| live);
        let live_lanes = next.map(|(_, lanes)| lanes);
        if live.scc && state.scc != SccTaint::Uniform {
            return false;
        }
        for c in 0..128 {
            if live.regs.has(c) && state.words[c].taint != HalfTaint::Uniform {
                return false;
            }
        }
        for (key, &(taint, _, _, _)) in &state.lanes {
            if taint != HalfTaint::Uniform {
                let Some(ll) = live_lanes else {
                    return false;
                };
                if let Some(&idx) = self.meta.lane_slot_idx.get(key)
                    && ll.get(idx).copied().unwrap_or(true)
                {
                    return false;
                }
            }
        }
        true
    }

    fn update_vgpr_uniformity(
        inst: &Instruction,
        name: &str,
        fields: &Fields,
        state: &mut HalfState,
        tracker: &HalfTracker,
        writes: &mut WriteLog,
    ) {
        let sgpr_ok = |op: &Operand| match *op {
            Operand::Scalar { code, dwords: n } => state.sgprs_uniform(code, n),
            Operand::Const(251) => state.vcc_uniform(),
            Operand::Const(252) | Operand::Vector { .. } | Operand::Attr { .. } => false,
            Operand::Const(253) => state.scc == SccTaint::Uniform,
            _ => true,
        };
        let vgpr_ok = |op: &Operand| match *op {
            Operand::Vector { reg, dwords } => state.vgprs_uniform(tracker, reg, dwords),
            _ => false,
        };
        if let Some(write) = uniform_write(inst, name, fields) {
            let (reg, dwords, uniform) = match write {
                UniformWrite::Valu { reg, srcs } => {
                    (reg, 1, srcs.iter().all(|o| vgpr_ok(o) || sgpr_ok(o)))
                }
                UniformWrite::Load {
                    reg,
                    dwords,
                    rsrc,
                    soffset,
                    addr,
                } => (
                    reg,
                    dwords,
                    matches!(rsrc, Operand::Scalar { .. })
                        && sgpr_ok(&rsrc)
                        && sgpr_ok(&soffset)
                        && addr.is_none_or(|a| vgpr_ok(&a)),
                ),
            };
            let exec = if uniform { state.exec_mask_id } else { 0 };
            for k in 0..dwords {
                let r = usize::from(reg) + usize::from(k);
                if r < 256 {
                    state.vgpr_u_exec[r] = exec;
                    writes.vgpr.add(r);
                }
            }
            return;
        }

        if name.starts_with("v_movrel") || name.starts_with("v_swaprel") {
            state.vgpr_u_exec.fill(0);
            writes.vgpr = Vgprs::ALL;
            return;
        }
        let mut clear_op = |op: &Operand| {
            if let Operand::Vector { reg, dwords } = *op {
                for k in 0..dwords.max(1) {
                    let r = usize::from(reg) + usize::from(k);
                    if r < 256 {
                        state.vgpr_u_exec[r] = 0;
                        writes.vgpr.add(r);
                    }
                }
            }
        };
        match fields {
            Fields::Valu(v) => {
                if let Some(d) = &v.dst {
                    clear_op(d);
                }
                if name == "v_swap_b32" {
                    for s in &v.src {
                        clear_op(s);
                    }
                }
            }
            Fields::Vintrp { dst, .. } => clear_op(dst),
            Fields::Ds { dst, .. } | Fields::Flat { dst, .. } => {
                if let Some(d) = dst {
                    clear_op(d);
                }
            }
            Fields::Buffer { data, .. } => {
                if let Some(d) = data {
                    clear_op(d);
                }
            }
            Fields::Image { data, .. } => clear_op(data),
            Fields::Sop { .. }
            | Fields::Sopp { .. }
            | Fields::Smem { .. }
            | Fields::Exp { .. } => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_inst(
        &mut self,
        inst: &Instruction,
        state: &mut HalfState,
        writes: &mut WriteLog,
        local_scc64: &mut HashSet<usize>,
        guard_depth: u32,
        allow_waterfall: bool,
        forbid_exec_write: bool,
    ) -> bool {
        let tracker = &mut self.tracker;
        let Some(name) = inst.name() else {
            return false;
        };
        if name == "s_barrier"
            || name.starts_with("s_sendmsg")
            || name.starts_with("s_movrel")
            || name.contains("_store_") && matches!(inst.encoding, E::Smem)
            || name.contains("_atomic_") && matches!(inst.encoding, E::Smem)
            || matches!(name, "ds_append" | "ds_consume" | "s_wqm_b32" | "s_wqm_b64")
        {
            return false;
        }
        if self.meta.plan.needs_lds_sync && classify_lds_op(inst, true) != LdsOp::None {
            return false;
        }

        let fields = inst.fields(true);
        let lane_slot = pure_lane_slot(name, &fields, self.lane_regs);
        let is_pure_salu = matches!(inst.encoding, E::Sop1 | E::Sop2 | E::Sopc | E::Sopk);

        // Any instruction whose effect depends on `EXEC` requires `EXEC` to be an exact mask
        // and, under `guard_depth > 0`, provably zero (`z_depth >= guard_depth`) on the skipped half.
        if !is_pure_salu && !matches!(inst.encoding, E::Sopp | E::Smem) && lane_slot.is_none() {
            if !state.exec_exact() {
                return false;
            }
            let req_depth = guard_depth.max(state.exit_exec_depth);
            if req_depth > 0 && state.pair_z(126) < req_depth {
                return false;
            }
        }

        // Reject `execz` constant reads; tainted `vccz`/`scc` const reads degrade pure SALU to
        // `Divergent` (rejected on non-SALU / `EXEC` writes).
        let mut const_tainted = false;
        let mut const_waterfall = false;
        let srcs = match &fields {
            Fields::Sop { src, .. } => src.as_slice(),
            Fields::Valu(v) => v.src.as_slice(),
            _ => &[],
        };
        for o in srcs {
            match *o {
                Operand::Const(252) => return false,
                Operand::Const(251) if !state.vcc_uniform() => const_tainted = true,
                Operand::Const(253) if state.scc == SccTaint::Waterfall && allow_waterfall => {
                    const_waterfall = true;
                }
                Operand::Const(253) if state.scc != SccTaint::Uniform => const_tainted = true,
                _ => {}
            }
        }
        if const_tainted && !is_pure_salu {
            return false;
        }

        // `v_readfirstlane_b32` outside waterfall loops is permitted if proven wave-uniform at
        // `EXEC == ALL` (`uniform_rfl`) OR if its source VGPR is proven wave-uniform across all
        // active lanes (`vgpr_u_exec`) and `my_exec != 0` on every reaching half (`exec_known_nz`).
        if name == "v_readfirstlane_b32" {
            let is_uniform_here = self.uniform_rfl.contains(&inst.offset)
                || (state.exec_known_nz()
                    && state.exec_mask_id != 0
                    && matches!(
                        &fields,
                        Fields::Valu(v)
                            if matches!(
                                v.src.first(),
                                Some(&Operand::Vector { reg, .. })
                                    if state.vgprs_uniform(tracker, reg, 1)
                            )
                    ));
            if !is_uniform_here {
                return false;
            }
            if let Fields::Valu(v) = &fields
                && let Some(Operand::Scalar { code, .. }) = v.dst
            {
                let c = usize::from(code);
                if c >= 126 {
                    return false;
                }
                let vid = tracker.fresh();
                state.set_word(c, HalfTaint::Uniform, (c & 1) as u8, 0, vid, None);
                state.invalidate_scc_pair(c);
                writes.sgpr.add(c);
            }
            return true;
        }

        if name == "v_readlane_b32" {
            let Some(slot) = lane_slot else {
                return false;
            };
            if let Fields::Valu(v) = &fields
                && let Some(Operand::Scalar { code, .. }) = v.dst
            {
                let c = usize::from(code);
                if c >= 126 {
                    return false;
                }
                let own = (c & 1) as u8;
                let entry = state.lanes.get(&slot).copied();
                let (t, parity, zd, vid) = entry.unwrap_or((HalfTaint::Uniform, own, 0, 0));
                if t == HalfTaint::Waterfall && !allow_waterfall {
                    return false;
                }
                let parity = if t.tracks_parity() { parity } else { own };
                state.set_word(c, t, parity, zd, vid, None);
                state.invalidate_scc_pair(c);
                writes.sgpr.add(c);
            }
            return true;
        }
        if name == "v_writelane_b32"
            && let Some((reg, lane)) = lane_slot
            && let Fields::Valu(v) = &fields
        {
            let entry = match v.src[0] {
                Operand::Scalar { code, .. } => {
                    let c = usize::from(code & 0x7F);
                    let vid = state.copy_id(c, tracker);
                    (state.words[c].taint, state.words[c].parity, state.words[c].z_depth, vid)
                }
                Operand::Const(128) | Operand::Literal(0) => (HalfTaint::Uniform, 0, u32::MAX, 0),
                _ => (HalfTaint::Uniform, 0, 0, 0),
            };
            state.lanes.insert((reg, lane), entry);
            writes.lanes.insert((reg, lane));
            state.vgpr_u_exec[usize::from(reg)] = 0;
            writes.vgpr.add(usize::from(reg));
            return true;
        }

        if name.starts_with("v_cmpx_") {
            if forbid_exec_write {
                return false;
            }
            let Fields::Valu(v) = &fields else {
                return false;
            };
            if !state.scalar_srcs_ok(&v.src, allow_waterfall) {
                return false;
            }
            let zd = state.pair_z(126);
            if guard_depth > 0 && zd < guard_depth {
                return false;
            }
            state.set_exec_words(HalfTaint::Mask, zd);
            tracker.narrow_exec(state);
            writes.sgpr = writes.sgpr.or(Sgprs::EXEC);
            return true;
        }

        if let Some(d) = non_exec_ballot_dst(&fields, name) {
            let Fields::Valu(v) = &fields else {
                return false;
            };
            let has_carry_in = effects::lane_mask(&fields, name).is_some();
            let data_n = if has_carry_in {
                v.src.len().min(2)
            } else {
                v.src.len()
            };
            if !state.scalar_srcs_ok(&v.src[..data_n], allow_waterfall) {
                return false;
            }
            if has_carry_in
                && let Some(op) = v.src.get(2)
                && !tracker.exact_under(state.op64_taint(op), state.exec_mask_id)
            {
                return false;
            }
            let is_cmp = name.starts_with("v_cmp_");
            let plain_cmp = is_cmp && v.dpp.is_none() && v.sdwa.is_none();
            let is_scalar_only = plain_cmp
                && v.src
                    .iter()
                    .all(|o| !matches!(o, Operand::Vector { .. } | Operand::Attr { .. }));
            let pred_uniform = plain_cmp
                && (is_scalar_only || state.exec_mask_id != 0)
                && v.src.iter().all(|o| match *o {
                    Operand::Attr { .. } => false,
                    Operand::Vector { reg, dwords } => state.vgprs_uniform(tracker, reg, dwords),
                    Operand::Scalar { code, dwords } => state.sgprs_uniform(code, dwords),
                    _ => true,
                });
            let out_t = if is_scalar_only
                && pred_uniform
                && state.words[126].taint == HalfTaint::Uniform
                && state.words[127].taint == HalfTaint::Uniform
            {
                HalfTaint::Uniform
            } else if pred_uniform && state.exec_mask_id != 0 {
                HalfTaint::UniformPredMask(state.exec_mask_id)
            } else {
                HalfTaint::Mask
            };
            let (zd, zwz) = if is_cmp {
                (state.pair_z(126), state.words[126].val_id)
            } else {
                (0, 0)
            };
            let dc = usize::from(d);
            for c in dc..(dc + 2).min(126) {
                state.set_word(c, out_t, (c - dc) as u8, zd, tracker.fresh(), None);
                state.words[c].zero_when_zero = zwz;
                state.invalidate_scc_pair(c);
                writes.sgpr.add(c);
            }
            Self::update_vgpr_uniformity(inst, name, &fields, state, tracker, writes);
            return true;
        }

        if effects::lane_mask(&fields, name).is_some()
            && let Fields::Valu(v) = &fields
        {
            let eid = state.exec_mask_id;
            let data_srcs = if name.starts_with("v_div_fmas_") {
                if !tracker.exact_under(state.words[106].taint, eid)
                    || !tracker.exact_under(state.words[107].taint, eid)
                {
                    return false;
                }
                v.src.as_slice()
            } else {
                if let Some(m) = v.src.get(2)
                    && !tracker.exact_under(state.op64_taint(m), eid)
                {
                    return false;
                }
                &v.src[..v.src.len().min(2)]
            };
            if !state.scalar_srcs_ok(data_srcs, allow_waterfall) {
                return false;
            }
            Self::update_vgpr_uniformity(inst, name, &fields, state, tracker, writes);
            return true;
        }

        if (matches!(name, "s_mov_b64" | "s_cmov_b64" | "s_cselect_b64")
            || is_safe_mask_b64_bitwise(name))
            && let Fields::Sop { dst, src, .. } = &fields
        {
            let dst_c = match *dst {
                Some(Operand::Scalar { code, .. }) => usize::from(code & 0x7F),
                _ => 128,
            };
            let is_saveexec = name.ends_with("_saveexec_b64");
            let is_wrexec = name.ends_with("_wrexec_b64");
            if (is_saveexec || is_wrexec || dst_c >= 126) && forbid_exec_write {
                return false;
            }
            if effects::reads_scc(&fields, name) && state.scc != SccTaint::Uniform {
                if dst_c >= 126 {
                    return false;
                }
                for c in dst_c..(dst_c + 2).min(126) {
                    state.clobber_word(c, HalfTaint::Divergent, 0);
                    state.invalidate_scc_pair(c);
                    writes.sgpr.add(c);
                }
                return true;
            }
            let is_exec_op =
                |op: &Operand| matches!(*op, Operand::Scalar { code, .. } if (code & 0x7F) == 126);
            let Some(s0) = src.first() else {
                return false;
            };

            if is_saveexec || is_wrexec {
                let old_t = state.words[126].taint.join(state.words[127].taint);
                let old_z = state.pair_z(126);
                let mut old_v = [state.words[126].val_id, state.words[127].val_id];
                if is_saveexec {
                    for v in &mut old_v {
                        if *v == 0 {
                            *v = tracker.fresh();
                        }
                    }
                }
                let s0_t = state.op64_taint(s0);
                let s0_z = state.op64_zdepth(s0);
                let narrows = matches!(
                    name,
                    "s_and_saveexec_b64" | "s_andn1_saveexec_b64" | "s_andn1_wrexec_b64"
                );
                let new_t = if is_saveexec
                    && narrows
                    && old_t.is_exact_mask()
                    && tracker.if_exec_covers(s0_t, state.exec_mask_id)
                {
                    HalfTaint::Mask
                } else {
                    match old_t.combine_mask(s0_t) {
                        Some(t) if !matches!(t, HalfTaint::MaskIfExec(_)) => t,
                        _ => return false,
                    }
                };
                let new_z = match name {
                    "s_and_saveexec_b64" => old_z.max(s0_z),
                    "s_andn1_saveexec_b64" | "s_andn1_wrexec_b64" => old_z,
                    "s_andn2_saveexec_b64" => s0_z,
                    "s_or_saveexec_b64" | "s_xor_saveexec_b64" => old_z.min(s0_z),
                    _ if is_wrexec => s0_z,
                    _ => 0,
                };
                let (dst_t, dst_z, dst_nz, dst_cv) = if is_saveexec {
                    (
                        old_t,
                        old_z,
                        state.exec_known_nz(),
                        [state.words[126].const_val, state.words[127].const_val],
                    )
                } else {
                    (new_t, new_z, false, [None; 2])
                };
                if narrows {
                    tracker.narrow_exec(state);
                } else {
                    tracker.set_exec_mask_id(state, 0, 0);
                }
                let dst_v = if is_saveexec {
                    old_v
                } else {
                    [state.words[126].val_id, state.words[127].val_id]
                };
                for (k, c) in (dst_c..(dst_c + 2).min(126)).enumerate() {
                    state.set_word(c, dst_t, (c & 1) as u8, dst_z, dst_v[k], dst_cv[k]);
                    state.words[c].known_nz = dst_nz;
                    writes.sgpr.add(c);
                }
                state.set_exec_words(new_t, new_z);
                writes.sgpr = writes.sgpr.or(Sgprs::EXEC);
                writes.scc = true;
                state.scc = if new_t == HalfTaint::Uniform {
                    SccTaint::Uniform
                } else {
                    local_scc64.insert(inst.offset);
                    SccTaint::MaskExecNz
                };
                return true;
            }

            let t0 = state.op64_taint(s0);
            let z0 = state.op64_zdepth(s0);
            let ubm0 = state.op64_is_uniform_bool_mask(s0);
            let nz0 = state.op64_known_nz(s0);
            let (mut s0_v0, mut s0_v1) = state.op64_val_ids(s0);
            if name == "s_mov_b64"
                && let Operand::Scalar { code, dwords } = *s0
            {
                let sc = usize::from(code & 0x7F);
                if sc < 127 && sc != dst_c && dwords >= 2 {
                    if s0_v0 == 0 {
                        s0_v0 = tracker.fresh();
                        state.words[sc].val_id = s0_v0;
                    }
                    if s0_v1 == 0 {
                        s0_v1 = tracker.fresh();
                        state.words[sc + 1].val_id = s0_v1;
                    }
                }
            }
            let cur_eid = state.exec_mask_id;
            let cur_exec_vid = state.words[126].val_id;
            let mut copy_ids = None;
            let mut res_ubm = false;
            let mut res_nz = false;
            let mut res_eq_zero = [(0, 0); 2];
            let mut res_zwz = [0; 2];
            let combined = |a: HalfTaint, b: HalfTaint| {
                a.combine_mask(b).filter(|&t| {
                    !matches!(t, HalfTaint::MaskIfExec(_)) || tracker.if_exec_covers(t, cur_eid)
                })
            };
            let res = match name {
                "s_mov_b64" => {
                    copy_ids = Some((s0_v0, s0_v1));
                    if t0.is_exact_mask()
                        || matches!(t0, HalfTaint::MaskIfExec(e) if e != 0 && dst_c < 126)
                    {
                        res_ubm = ubm0;
                        res_nz = nz0;
                        Some((t0, z0))
                    } else {
                        (t0 == HalfTaint::Waterfall && allow_waterfall && dst_c < 126)
                            .then_some((HalfTaint::Waterfall, 0))
                    }
                }
                "s_cmov_b64" => {
                    let pair = dst_c < 127;
                    let old_t = if pair {
                        state.words[dst_c].taint.join(state.words[dst_c + 1].taint)
                    } else {
                        HalfTaint::Uniform
                    };
                    let old_z = if pair { state.pair_z(dst_c) } else { 0 };
                    let old_ubm = pair
                        && state.words[dst_c].taint == HalfTaint::Uniform
                        && state.words[dst_c].uniform_bool_mask
                        && state.words[dst_c + 1].taint == HalfTaint::Uniform
                        && state.words[dst_c + 1].uniform_bool_mask;
                    let t = combined(old_t, t0);
                    res_ubm = t == Some(HalfTaint::Uniform) && old_ubm && ubm0;
                    t.map(|t| (t, old_z.min(z0)))
                }
                "s_cselect_b64" => {
                    let Some(s1) = src.get(1) else {
                        return false;
                    };
                    let t = combined(t0, state.op64_taint(s1));
                    res_ubm = t == Some(HalfTaint::Uniform)
                        && ubm0
                        && state.op64_is_uniform_bool_mask(s1);
                    t.map(|t| (t, z0.min(state.op64_zdepth(s1))))
                }
                "s_not_b64" if t0.is_exact_mask() => {
                    res_ubm = t0 == HalfTaint::Uniform && ubm0;
                    let t = if t0 == HalfTaint::Uniform {
                        t0
                    } else {
                        HalfTaint::Mask
                    };
                    Some((t, 0))
                }
                "s_not_b64" => tracker.if_exec_covers(t0, cur_eid).then_some((t0, 0)),
                _ => {
                    let Some(s1) = src.get(1) else {
                        return false;
                    };
                    let t1 = state.op64_taint(s1);
                    let z1 = state.op64_zdepth(s1);
                    let ubm1 = state.op64_is_uniform_bool_mask(s1);
                    let nz1 = state.op64_known_nz(s1);
                    let s0_is_cur = tracker.if_exec_covers(t0, cur_eid);
                    let s1_is_cur = tracker.if_exec_covers(t1, cur_eid);
                    let sanitized = match name {
                        "s_and_b64" | "s_nand_b64" => {
                            (s0_is_cur && is_exec_op(s1)) || (s1_is_cur && is_exec_op(s0))
                        }
                        "s_orn2_b64" => s0_is_cur && is_exec_op(s1),
                        "s_andn2_b64" => is_exec_op(s0) && s1_is_cur,
                        _ => false,
                    };
                    let upm_out: Option<u32> =
                        match name {
                            "s_and_b64" => match (t0, t1) {
                                (HalfTaint::UniformPredMask(e0), _) if ubm1 => Some(e0),
                                (_, HalfTaint::UniformPredMask(e1)) if ubm0 => Some(e1),
                                (HalfTaint::UniformPredMask(e0), _)
                                    if is_exec_op(s1) && tracker.exec_is_subset_of(cur_eid, e0) =>
                                {
                                    Some(cur_eid)
                                }
                                (_, HalfTaint::UniformPredMask(e1))
                                    if is_exec_op(s0) && tracker.exec_is_subset_of(cur_eid, e1) =>
                                {
                                    Some(cur_eid)
                                }
                                _ if cur_eid != 0
                                    && ((ubm0 && is_exec_op(s1)) || (ubm1 && is_exec_op(s0))) =>
                                {
                                    Some(cur_eid)
                                }
                                (
                                    HalfTaint::UniformPredMask(e0),
                                    HalfTaint::UniformPredMask(e1),
                                ) if e0 != 0 && e0 == e1 => Some(e0),
                                _ => None,
                            },
                            "s_andn2_b64" => match (t0, t1) {
                                (HalfTaint::UniformPredMask(e0), _) if ubm1 => Some(e0),
                                (_, HalfTaint::UniformPredMask(e1))
                                    if is_exec_op(s0) && tracker.exec_is_subset_of(cur_eid, e1) =>
                                {
                                    Some(cur_eid)
                                }
                                _ if cur_eid != 0 && is_exec_op(s0) && ubm1 => Some(cur_eid),
                                (
                                    HalfTaint::UniformPredMask(e0),
                                    HalfTaint::UniformPredMask(e1),
                                ) if e0 != 0 && e0 == e1 => Some(e0),
                                _ => None,
                            },
                            "s_or_b64" | "s_xor_b64" => match (t0, t1) {
                                (
                                    HalfTaint::UniformPredMask(e0),
                                    HalfTaint::UniformPredMask(e1),
                                ) if e0 != 0 && e0 == e1 => Some(e0),
                                _ => None,
                            },
                            _ => None,
                        };
                    let t = if sanitized {
                        HalfTaint::Mask
                    } else if let Some(eid) = upm_out {
                        HalfTaint::UniformPredMask(eid)
                    } else if name == "s_andn2_b64"
                        && dst_c < 126
                        && is_exec_op(s1)
                        && cur_eid != 0
                        && t1.is_exact_mask()
                        && !t0.is_exact_mask()
                    {
                        if s0_is_cur {
                            t0
                        } else {
                            HalfTaint::MaskIfExec(cur_eid)
                        }
                    } else if let Some(c) = combined(t0, t1) {
                        c
                    } else if dst_c < 126 {
                        HalfTaint::Divergent
                    } else {
                        return false;
                    };
                    res_ubm = t == HalfTaint::Uniform && ubm0 && ubm1;
                    res_nz = name == "s_or_b64" && (nz0 || nz1);
                    if tracker.exact_under(t, cur_eid) {
                        let op_eq = |op: &Operand| match *op {
                            Operand::Scalar { code, .. } if (code & 0x7F) < 127 => {
                                let sc = usize::from(code & 0x7F);
                                [state.words[sc].eq_when_zero, state.words[sc + 1].eq_when_zero]
                            }
                            _ => [(0, 0); 2],
                        };
                        let op_zwz = |op: &Operand| match *op {
                            Operand::Scalar { code, .. } if (code & 0x7F) == 126 => {
                                [cur_exec_vid; 2]
                            }
                            Operand::Scalar { code, .. } if (code & 0x7F) < 127 => {
                                let sc = usize::from(code & 0x7F);
                                [state.words[sc].zero_when_zero, state.words[sc + 1].zero_when_zero]
                            }
                            _ => [0; 2],
                        };
                        let (s0_z, s1_z) = (op_zwz(s0), op_zwz(s1));
                        let keyed = if matches!(name, "s_andn2_b64" | "s_or_b64" | "s_xor_b64")
                            && s1_z[0] != 0
                            && s1_z[0] == s1_z[1]
                            && tracker.exact_under(t0, cur_eid)
                        {
                            Some((s1_z[0], s0))
                        } else if matches!(name, "s_or_b64" | "s_xor_b64")
                            && s0_z[0] != 0
                            && s0_z[0] == s0_z[1]
                            && tracker.exact_under(t1, cur_eid)
                        {
                            Some((s0_z[0], s1))
                        } else {
                            None
                        };
                        if let Some((mvid, kept)) = keyed {
                            let eq = op_eq(kept);
                            let (v0, v1) = state.op64_val_ids(kept);
                            if eq[0].0 == mvid && eq[1].0 == mvid {
                                res_eq_zero = eq;
                            } else if v0 != 0 && v1 != 0 {
                                res_eq_zero = [(mvid, v0), (mvid, v1)];
                            }
                        }
                        res_zwz = std::array::from_fn(|k| match name {
                            "s_and_b64" if s0_z[k] != 0 => s0_z[k],
                            "s_and_b64" => s1_z[k],
                            "s_andn2_b64" => s0_z[k],
                            "s_or_b64" | "s_xor_b64" if s0_z[k] == s1_z[k] => s0_z[k],
                            _ => 0,
                        });
                    }
                    let z = match name {
                        "s_and_b64" => z0.max(z1),
                        "s_andn2_b64" => z0,
                        "s_or_b64" | "s_xor_b64" => z0.min(z1),
                        _ => 0,
                    };
                    Some((t, z))
                }
            };
            let (res_t, res_z) = match res {
                Some(r) => r,
                None if dst_c < 126 => (HalfTaint::Divergent, 0),
                None => return false,
            };
            let prev_exec_nz = state.exec_known_nz();
            if dst_c == 126 {
                if !res_t.is_exact_mask() {
                    return false;
                }

                let is_narrow = match name {
                    "s_and_b64" => is_exec_op(s0) || src.get(1).is_some_and(is_exec_op),
                    "s_andn2_b64" => is_exec_op(s0),
                    _ => false,
                };
                if is_narrow {
                    tracker.narrow_exec(state);
                } else {
                    let (v0, v1) = copy_ids.unwrap_or((0, 0));
                    tracker.set_exec_mask_id(state, v0, v1);
                }
            }
            let res_cv = if name != "s_mov_b64" {
                [None; 2]
            } else {
                match *s0 {
                    Operand::Const(128) | Operand::Literal(0) => [Some(0); 2],
                    Operand::Const(193) => [Some(0xFFFF_FFFF); 2],
                    Operand::Scalar { code, .. } if (code & 0x7F) < 127 => {
                        let sc = usize::from(code & 0x7F);
                        [state.words[sc].const_val, state.words[sc + 1].const_val]
                    }
                    _ => [None; 2],
                }
            };
            if dst_c < 127 {
                let vids = if dst_c < 126 {
                    let (v0, v1) = copy_ids.unwrap_or_else(|| (tracker.fresh(), tracker.fresh()));
                    if matches!(name, "s_and_b64" | "s_andn2_b64") && v0 != 0 {
                        let parent_vid = if s0_v0 != 0 {
                            s0_v0
                        } else if name == "s_and_b64" {
                            src.get(1).map_or(0, |s1| state.op64_val_ids(s1).0)
                        } else {
                            0
                        };
                        if parent_vid != 0 && parent_vid != v0 {
                            tracker.exec_parent.insert(v0, parent_vid);
                        }
                    }
                    [v0, v1]
                } else {
                    [state.words[126].val_id, state.words[127].val_id]
                };
                for (k, c) in [dst_c, dst_c + 1].into_iter().enumerate() {
                    state.set_word(c, res_t, (c & 1) as u8, res_z, vids[k], res_cv[k]);
                    state.words[c].uniform_bool_mask = res_ubm;
                    state.words[c].known_nz = res_nz;
                    state.words[c].eq_when_zero = res_eq_zero[k];
                    state.words[c].zero_when_zero = res_zwz[k];
                    writes.sgpr.add(c);
                }
            }
            if effects::writes_scc(name) {
                writes.scc = true;
                state.scc_bool_vid = 0;
                if res_t == HalfTaint::Uniform {
                    state.scc = SccTaint::Uniform;
                } else if dst_c < 126
                    && matches!(res_t, HalfTaint::UniformPredMask(eid) if eid != 0 && eid == cur_eid)
                {
                    local_scc64.insert(inst.offset);
                    state.scc = if prev_exec_nz {
                        SccTaint::Uniform
                    } else {
                        SccTaint::UniformPredNz(cur_eid)
                    };
                } else if dst_c == 126 {
                    local_scc64.insert(inst.offset);
                    state.scc = SccTaint::MaskExecNz;
                } else if dst_c < 125 && res_t.is_exact_mask() {
                    state.scc = SccTaint::MaskPairNz {
                        reg: dst_c as u8,
                        inst_off: inst.offset,
                    };
                } else {
                    state.scc = SccTaint::Divergent;
                }
            } else if dst_c < 127 {
                state.invalidate_scc_pair(dst_c);
                state.invalidate_scc_pair(dst_c + 1);
            }
            return true;
        }

        if name == "s_mov_b32"
            && let Fields::Sop { dst, src, .. } = &fields
        {
            let dst_c = match *dst {
                Some(Operand::Scalar { code, .. }) => usize::from(code & 0x7F),
                _ => 128,
            };
            if dst_c >= 126 {
                return false;
            }
            let own = (dst_c & 1) as u8;
            let src0 = src.first().copied();
            let (t, par, zd, vid, is_b01) = match src0 {
                Some(Operand::Const(253))
                    if matches!(state.scc, SccTaint::UniformPredNz(_) | SccTaint::MaskExecNz) =>
                {
                    let eid = match state.scc {
                        SccTaint::UniformPredNz(e) => e,
                        _ => state.exec_mask_id,
                    };
                    if eid != 0 {
                        let (zd, vid) = (state.pair_z(126), tracker.fresh());
                        (HalfTaint::UniformPredBool(eid), own, zd, vid, false)
                    } else {
                        (HalfTaint::Divergent, own, 0, 0, false)
                    }
                }
                Some(Operand::Const(253)) if state.scc == SccTaint::Uniform => {
                    let vid = if state.scc_bool_vid != 0 {
                        state.scc_bool_vid
                    } else {
                        tracker.fresh()
                    };
                    (HalfTaint::Uniform, own, 0, vid, true)
                }
                _ if const_tainted => (HalfTaint::Divergent, own, 0, 0, false),
                Some(Operand::Scalar { code, .. }) => {
                    let sc = usize::from(code & 0x7F);
                    let st = state.words[sc].taint;
                    let v = state.copy_id(sc, tracker);
                    let z = state.words[sc].z_depth;
                    match st {
                        HalfTaint::Uniform => (st, own, z, v, state.words[sc].bool01),
                        HalfTaint::UniformPredBool(_) => (st, own, z, v, false),
                        HalfTaint::Mask | HalfTaint::UniformPredMask(_) => {
                            (st, state.words[sc].parity, z, v, false)
                        }
                        HalfTaint::MaskIfExec(e) if e != 0 => (st, state.words[sc].parity, z, v, false),
                        HalfTaint::Waterfall if allow_waterfall => (st, own, 0, v, false),
                        _ => (HalfTaint::Divergent, own, 0, v, false),
                    }
                }
                Some(Operand::Const(128) | Operand::Literal(0)) => {
                    (HalfTaint::Uniform, own, u32::MAX, tracker.fresh(), true)
                }
                Some(Operand::Const(129) | Operand::Literal(1)) => {
                    (HalfTaint::Uniform, own, 0, tracker.fresh(), true)
                }
                _ => (HalfTaint::Uniform, own, 0, tracker.fresh(), false),
            };
            let cv = match src0 {
                _ if const_tainted => None,
                Some(Operand::Scalar { code, .. }) => state.words[usize::from(code & 0x7F)].const_val,
                Some(Operand::Literal(v)) => Some(v),
                Some(Operand::Const(k @ 128..=192)) => Some(u32::from(k - 128)),
                Some(Operand::Const(k @ 193..=208)) => Some((-(i32::from(k) - 192)) as u32),
                _ => None,
            };
            state.set_word(dst_c, t, par, zd, vid, cv);
            state.words[dst_c].bool01 = is_b01;
            state.invalidate_scc_pair(dst_c);
            writes.sgpr.add(dst_c);
            return true;
        }

        if matches!(name, "s_cmp_lg_i32" | "s_cmp_lg_u32")
            && !const_tainted
            && let Fields::Sop { src, .. } = &fields
            && src.len() >= 2
        {
            let is_zero = |o: &Operand| matches!(*o, Operand::Const(128) | Operand::Literal(0));
            let reg_of = |o: &Operand| match *o {
                Operand::Scalar { code, .. } => Some(usize::from(code & 0x7F)),
                _ => None,
            };
            let target_reg = if is_zero(&src[1]) {
                reg_of(&src[0])
            } else if is_zero(&src[0]) {
                reg_of(&src[1])
            } else {
                None
            };
            if let Some(c) = target_reg {
                if let HalfTaint::UniformPredBool(e) = state.words[c].taint
                    && e != 0
                    && tracker.exec_is_subset_of(state.exec_mask_id, e)
                {
                    state.scc = if state.exec_known_nz() && e == state.exec_mask_id {
                        SccTaint::Uniform
                    } else {
                        SccTaint::UniformPredNz(e)
                    };
                    state.scc_bool_vid = 0;
                    writes.scc = true;
                    return true;
                }
                if state.words[c].taint == HalfTaint::Uniform && state.words[c].bool01 {
                    if state.words[c].val_id == 0 {
                        state.words[c].val_id = tracker.fresh();
                    }
                    state.scc = SccTaint::Uniform;
                    state.scc_bool_vid = state.words[c].val_id;
                    writes.scc = true;
                    return true;
                }
            }
        }

        // General instruction: pure SALU propagates `Divergent` into `dst < 126`/`SCC`;
        // all memory/VALU/export/DS instructions reject any `Mask` or `Divergent` explicit SGPR.
        let ops = effects::operands(&fields, name);
        if ops.write.has(126) || ops.write.has(127) {
            return false;
        }
        let (scc_waterfall, scc_bad) = if effects::reads_scc(&fields, name) {
            match state.scc {
                SccTaint::Uniform => (false, false),
                SccTaint::Waterfall if allow_waterfall => (true, false),
                _ => (false, true),
            }
        } else {
            (false, false)
        };
        if scc_bad && !is_pure_salu {
            return false;
        }
        let mut any_waterfall = scc_waterfall || const_waterfall;
        let mut any_divergent = const_tainted || scc_bad;
        for c in ops.read.regs() {
            match state.words[c].taint {
                HalfTaint::Uniform => {}
                HalfTaint::Waterfall if allow_waterfall => any_waterfall = true,
                _ if is_pure_salu => any_divergent = true,
                _ => return false,
            }
        }
        let out_taint = if any_divergent {
            HalfTaint::Divergent
        } else if any_waterfall {
            HalfTaint::Waterfall
        } else {
            HalfTaint::Uniform
        };
        let movk_const = if name == "s_movk_i32"
            && !any_divergent
            && !any_waterfall
            && let Fields::Sop { imm: Some(imm), .. } = &fields
        {
            Some(i32::from(*imm as i16) as u32)
        } else {
            None
        };
        for c in ops.write.regs() {
            let vid = if any_divergent { 0 } else { tracker.fresh() };
            state.set_word(c, out_taint, (c & 1) as u8, 0, vid, movk_const);
            writes.sgpr.add(c);
        }
        if effects::writes_scc(name) {
            state.scc = if any_divergent {
                SccTaint::Divergent
            } else if any_waterfall {
                SccTaint::Waterfall
            } else {
                SccTaint::Uniform
            };
            state.scc_bool_vid = 0;
            writes.scc = true;
        } else {
            for c in ops.write.regs() {
                state.invalidate_scc_pair(c);
            }
        }
        Self::update_vgpr_uniformity(inst, name, &fields, state, tracker, writes);
        true
    }

    fn try_waterfall_loop(
        &mut self,
        body: &Region,
        state: &mut HalfState,
        writes: &mut WriteLog,
        meta: &mut LocalHalfMeta,
        guard_depth: u32,
    ) -> bool {
        let Some((blk_idx, cond_op, cont_when_true)) = extract_single_block_loop(body) else {
            return false;
        };
        if !state.exec_exact() {
            return false;
        }
        let exec_z = state.pair_z(126);
        if guard_depth > 0 && exec_z < guard_depth {
            return false;
        }
        let guarded = !state.exec_known_nz();
        let repeats_on_scc1 = (cond_op == "s_cbranch_scc1" && cont_when_true)
            || (cond_op == "s_cbranch_scc0" && !cont_when_true);
        if !repeats_on_scc1 {
            return false;
        }
        let insts = &self.cfg.blocks[blk_idx].insts;
        let Some(term_idx) = insts
            .iter()
            .rposition(|i| !is_wait(i.name().unwrap_or("")))
            .filter(|&k| insts[k].name() == Some("s_andn2_wrexec_b64"))
        else {
            return false;
        };
        let Fields::Sop {
            dst: Some(Operand::Scalar { code: rem_dst, .. }),
            src: rem_src,
            ..
        } = insts[term_idx].fields(true)
        else {
            return false;
        };
        let rem_c = usize::from(rem_dst & 0x7F);
        if !matches!(rem_src.first(), Some(Operand::Scalar { code, .. }) if usize::from(code & 0x7F) == rem_c)
            || rem_c >= 125
            || !state.words[rem_c].taint.is_exact_mask()
            || !state.words[rem_c + 1].taint.is_exact_mask()
        {
            return false;
        }
        let rem_z = state.pair_z(rem_c);
        if guard_depth > 0 && rem_z < guard_depth {
            return false;
        }
        // A guarded waterfall wraps the loop in `if (my_word(EXEC) != 0)`. If `s_rem` is not
        // provably equal to `EXEC`, a half-warp with `EXEC == 0` and `s_rem != 0` would wrongly
        // skip iterations 2+ that execute its remaining `s_rem` lanes in genuine Wave64.
        if guarded && !state.copies_pair(rem_c, 126) {
            return false;
        }

        // Fixpoint over iterations 1 and 2+: any SGPR/VGPR/lane written inside the loop becomes
        // loop-carried `Divergent`/non-uniform on subsequent iterations and must not be read as
        // `Uniform` or stale `Waterfall` before being overwritten.
        let mut all_writes = Box::<WriteLog>::default();
        let mut all_scc = HashSet::new();
        let mut converged = false;
        for pass in 0..8usize {
            let mut st = state.clone();
            st.set_pair_nz(126, true);
            if pass > 0 {
                for c in [126, 127] {
                    st.words[c].z_depth = exec_z.min(rem_z);
                    st.words[c].uniform_bool_mask = false;
                    st.words[c].const_val = None;
                }
                self.tracker.set_exec_mask_id(&mut st, 0, 0);
                st.scc = state.scc.join(SccTaint::Uniform);
                for c in all_writes.scalars().regs() {
                    st.clobber_word(c, HalfTaint::Divergent, 0);
                    st.invalidate_scc_pair(c);
                }
                st.poison_lanes(&all_writes.lanes);
                st.forget_vgprs(&all_writes);
            }
            let mut w = Box::<WriteLog>::default();
            let mut scc = HashSet::new();
            let mut i = 0usize;
            let mut captured_any = false;
            while i < term_idx {
                let inst = &insts[i];
                let name = inst.name().unwrap_or("");
                if name == "v_readfirstlane_b32" && !self.uniform_rfl.contains(&inst.offset) {
                    let Fields::Valu(v) = inst.fields(true) else {
                        return false;
                    };
                    let (Some(Operand::Scalar { code: sk, .. }), Some(&Operand::Vector { reg: vk, .. })) =
                        (v.dst, v.src.first())
                    else {
                        return false;
                    };
                    let sk_c = usize::from(sk);
                    let Some(j) = (i + 1..term_idx).find(|&j| !is_wait(insts[j].name().unwrap_or("")))
                    else {
                        return false;
                    };
                    let Fields::Valu(cv) = insts[j].fields(true) else {
                        return false;
                    };
                    if sk_c >= 126
                        || sk_c == rem_c
                        || sk_c == rem_c + 1
                        || !matches!(insts[j].name(), Some("v_cmpx_eq_i32" | "v_cmpx_eq_u32"))
                        || !plain_pick_cmp(&cv, sk_c, vk)
                    {
                        return false;
                    }
                    st.clobber_word(sk_c, HalfTaint::Waterfall, self.tracker.fresh());
                    st.invalidate_scc_pair(sk_c);
                    w.sgpr.add(sk_c);
                    for c in [126, 127] {
                        st.words[c].taint = HalfTaint::Mask;
                        st.words[c].uniform_bool_mask = false;
                        st.words[c].const_val = None;
                    }
                    self.tracker.narrow_exec(&mut st);
                    w.sgpr = w.sgpr.or(Sgprs::EXEC);
                    captured_any = true;
                    i = j + 1;
                    continue;
                }
                if !self.step_inst(inst, &mut st, &mut w, &mut scc, guard_depth, captured_any, true)
                    || w.sgpr.touches(rem_c, 2)
                {
                    return false;
                }
                i += 1;
            }
            if !captured_any {
                return false;
            }
            let grew = w.scalars().minus(all_writes.sgpr).any()
                || w.vgpr.minus(all_writes.vgpr) != Vgprs::NONE
                || w.lanes.iter().any(|key| !all_writes.lanes.contains(key));
            all_writes.merge_from(&w);
            all_scc.extend(scc);
            if !grew && pass > 0 {
                converged = true;
                break;
            }
        }
        if !converged {
            return false;
        }
        all_scc.insert(insts[term_idx].offset);
        meta.scc64.extend(all_scc);
        if guarded {
            meta.guarded_waterfalls.insert(blk_idx);
        }
        for c in all_writes.scalars().regs() {
            state.clobber_word(c, HalfTaint::Divergent, 0);
        }
        state.poison_lanes(&all_writes.lanes);
        state.forget_vgprs(&all_writes);
        writes.merge_from(&all_writes);
        self.tracker.set_exec_mask_id(state, 0, 0);
        let out_z = if guarded { exec_z.min(rem_z) } else { rem_z };
        for (c, exec_c) in [(rem_c, 126), (rem_c + 1, 127)] {
            let vid = state.words[exec_c].val_id;
            state.clobber_word(c, HalfTaint::Mask, vid);
            state.words[c].z_depth = out_z;
            writes.sgpr.add(c);
        }
        state.set_exec_words(HalfTaint::Mask, out_z);
        writes.sgpr = writes.sgpr.or(Sgprs::EXEC);
        state.scc = if guarded {
            SccTaint::Divergent
        } else {
            SccTaint::MaskExecNz
        };
        writes.scc = true;
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn try_xor_swap(
        &mut self,
        insts: &[Instruction],
        idx: usize,
        state: &mut HalfState,
        writes: &mut WriteLog,
        local_scc64: &mut HashSet<usize>,
        guard_depth: u32,
    ) -> Option<usize> {
        if idx + 2 >= insts.len() {
            return None;
        }
        let parse_xor = |inst: &Instruction| -> Option<(usize, usize, usize, usize)> {
            let width = match inst.name() {
                Some("s_xor_b32") => 1usize,
                Some("s_xor_b64") => 2usize,
                _ => return None,
            };
            if let Fields::Sop {
                dst: Some(Operand::Scalar { code: d, .. }),
                src,
                ..
            } = inst.fields(true)
                && let [
                    Operand::Scalar { code: s0, .. },
                    Operand::Scalar { code: s1, .. },
                ] = src.as_slice()
            {
                let (dc, c0, c1) = (
                    usize::from(d & 0x7F),
                    usize::from(s0 & 0x7F),
                    usize::from(s1 & 0x7F),
                );
                let max_base = 108 - (width - 1);
                let disjoint = c0.abs_diff(c1) >= width;
                if dc < max_base && c0 < max_base && c1 < max_base && disjoint && (dc == c0 || dc == c1) {
                    return Some((dc, c0, c1, width));
                }
            }
            None
        };
        let (d0, a, b, width) = parse_xor(&insts[idx])?;
        let same_pair = |u: usize, v: usize, w: usize| {
            w == width && ((u == a && v == b) || (u == b && v == a))
        };
        let touches_pair_or_scc = |inst: &Instruction| -> bool {
            let Some(name) = inst.name() else { return true };
            let fields = inst.fields(true);
            let ops = effects::operands(&fields, name);
            let words = |hit: &dyn Fn(usize) -> bool| (0..width).any(|o| hit(a + o) || hit(b + o));
            effects::reads_scc(&fields, name)
                || non_exec_ballot_dst(&fields, name)
                    .is_some_and(|bd| words(&|c| c == usize::from(bd) || c == usize::from(bd) + 1))
                || (words(&|c| c == 106 || c == 107)
                    && inline_srcs(&fields).contains(&Operand::Const(251)))
                || words(&|c| ops.read.has(c) || ops.write.has(c))
        };
        let find = |from: usize, want: &dyn Fn(usize) -> bool| -> Option<(usize, usize)> {
            let end = (from + 16).min(insts.len());
            for (j, inst) in insts.iter().enumerate().take(end).skip(from + 1) {
                if let Some((d, a1, b1, w1)) = parse_xor(inst)
                    && same_pair(a1, b1, w1)
                    && want(d)
                {
                    return Some((j, d));
                }
                if touches_pair_or_scc(inst) {
                    return None;
                }
            }
            None
        };
        let (k1, d1) = find(idx, &|d| d != d0)?;
        let (k2, _) = find(k1, &|d| d == d0)?;
        let mut st = state.clone();
        let mut w = Box::<WriteLog>::default();
        let mut scc = HashSet::new();
        for (_, inst) in insts.iter().enumerate().take(k2).skip(idx + 1).filter(|&(j, _)| j != k1) {
            if !self.step_inst(inst, &mut st, &mut w, &mut scc, guard_depth, false, false) {
                return None;
            }
        }
        *state = st;
        writes.merge_from(&w);
        local_scc64.extend(scc);

        let mut all_uniform = true;
        for off in 0..width {
            let (x, y) = (d0 + off, d1 + off);
            state.words.swap(x, y);
            for r in [x, y] {
                if width == 1 {
                    state.words[r].uniform_bool_mask = false;
                    state.words[r].known_nz = false;
                }
                if !state.words[r].taint.tracks_parity() {
                    state.words[r].parity = (r & 1) as u8;
                }
            }
            writes.sgpr.add(x);
            writes.sgpr.add(y);
            all_uniform &=
                state.words[x].taint == HalfTaint::Uniform && state.words[y].taint == HalfTaint::Uniform;
        }
        writes.scc = true;
        state.scc_bool_vid = 0;
        state.scc = if all_uniform {
            SccTaint::Uniform
        } else {
            SccTaint::Divergent
        };
        Some(k2 + 1)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_insts(
        &mut self,
        insts: &[Instruction],
        state: &mut HalfState,
        writes: &mut WriteLog,
        scc64: &mut HashSet<usize>,
        guard_depth: u32,
    ) -> bool {
        let mut idx = 0usize;
        while idx < insts.len() {
            if let Some(next) = self.try_xor_swap(insts, idx, state, writes, scc64, guard_depth) {
                idx = next;
            } else if self.step_inst(&insts[idx], state, writes, scc64, guard_depth, false, false) {
                idx += 1;
            } else {
                return false;
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn try_step_all_equal_if(
        &mut self,
        header: usize,
        cond_op: &Cond,
        then_body: &Region,
        else_body: &Region,
        state: &mut HalfState,
        writes: &mut WriteLog,
        meta: &mut LocalHalfMeta,
        guard_depth: u32,
    ) -> bool {
        if !matches!(cond_op, Cond::Op("s_cbranch_vccnz" | "s_cbranch_vccz"))
            || !region_has_no_exits(then_body, 0)
            || !region_has_no_exits(else_body, 0)
        {
            return false;
        }
        let insts = &self.cfg.blocks[header].insts;
        let last_real = |to: usize| insts[..to].iter().rposition(|i| !is_filler(i.name().unwrap_or("")));
        let Some(cmp_idx) = last_real(insts.len()) else {
            return false;
        };
        let Some(rfl_idx) = last_real(cmp_idx) else {
            return false;
        };
        let (Fields::Valu(cv), Fields::Valu(rv)) =
            (insts[cmp_idx].fields(true), insts[rfl_idx].fields(true))
        else {
            return false;
        };
        let (Some(Operand::Scalar { code, .. }), Some(&Operand::Vector { reg: v_key, .. })) =
            (rv.dst, rv.src.first())
        else {
            return false;
        };
        let s_pick = usize::from(code);
        if !matches!(insts[cmp_idx].name(), Some("v_cmp_ne_i32" | "v_cmp_ne_u32"))
            || insts[rfl_idx].name() != Some("v_readfirstlane_b32")
            || !matches!(cv.dst, Some(Operand::Scalar { code: 106, .. }))
            || s_pick >= 126
            || !plain_pick_cmp(&cv, s_pick, v_key)
        {
            return false;
        }

        let mut pre_st = state.clone();
        let mut pre_w = Box::<WriteLog>::default();
        let mut pre_scc = HashSet::new();
        if !self.step_insts(&insts[..rfl_idx], &mut pre_st, &mut pre_w, &mut pre_scc, guard_depth)
            || !pre_st.exec_exact()
        {
            return false;
        }
        let req_depth = guard_depth.max(pre_st.exit_exec_depth);
        if req_depth > 0 && pre_st.pair_z(126) < req_depth {
            return false;
        }
        pre_st.ensure_val_ids(&mut self.tracker);
        let (e0, e1) = (pre_st.words[126].val_id, pre_st.words[127].val_id);
        let mut saved_exec_pairs: Vec<usize> = (0..=124usize)
            .step_by(2)
            .filter(|&p| {
                p != s_pick
                    && p + 1 != s_pick
                    && pre_st.words[p].val_id == e0
                    && pre_st.words[p + 1].val_id == e1
                    && pre_st.words[p].parity == (p & 1) as u8
                    && pre_st.words[p + 1].parity == ((p + 1) & 1) as u8
            })
            .collect();

        let (all_eq_arm, mixed_arm) = if *cond_op == Cond::Op("s_cbranch_vccnz") {
            (else_body, then_body)
        } else {
            (then_body, else_body)
        };
        let mut scan = ArmScan::default();
        if !self.all_equal_region(all_eq_arm, true, &mut scan)
            || !self.all_equal_region(mixed_arm, false, &mut scan)
        {
            return false;
        }

        saved_exec_pairs.retain(|&p| !scan.w.sgpr.touches(p, 2));
        let step_blk_exec_ok = |b: usize, mut cur_ok: bool| -> bool {
            for inst in &self.cfg.blocks[b].insts {
                let name = inst.name().unwrap_or("");
                let fields = inst.fields(true);
                if name == "s_mov_b64"
                    && let Fields::Sop {
                        dst: Some(Operand::Scalar { code: 126, .. }),
                        src,
                        ..
                    } = &fields
                    && let Some(Operand::Scalar { code: sc, dwords: 2 }) = src.first()
                    && saved_exec_pairs.contains(&usize::from(sc & 0x7F))
                {
                    cur_ok = true;
                    continue;
                }
                let sw = effects::operands(&fields, name).write;
                if sw.has(126) || sw.has(127) {
                    cur_ok = false;
                }
            }
            cur_ok
        };
        fn arm_restores_exec(
            r: &Region,
            step_blk: &dyn Fn(usize, bool) -> bool,
            cur_ok: bool,
        ) -> Option<bool> {
            match r {
                Region::Block(b) => Some(step_blk(*b, cur_ok)),
                Region::Break | Region::Continue | Region::Exit(_) => None,
                Region::Return | Region::End(_) => Some(false),
                Region::Seq(items) => {
                    let mut ok = cur_ok;
                    for item in items {
                        ok = arm_restores_exec(item, step_blk, ok)?;
                    }
                    Some(ok)
                }
                Region::If {
                    header: h,
                    then_body: tb,
                    else_body: eb,
                    ..
                } => {
                    let h_ok = step_blk(*h, cur_ok);
                    let t = arm_restores_exec(tb, step_blk, h_ok);
                    let e = match eb.as_deref() {
                        Some(er) => arm_restores_exec(er, step_blk, h_ok),
                        None => Some(h_ok),
                    };
                    match (t, e) {
                        (Some(a), Some(b)) => Some(a && b),
                        (Some(a), None) | (None, Some(a)) => Some(a),
                        (None, None) => None,
                    }
                }
                Region::Loop(_) => Some(false),
                Region::Dispatch(arms) => {
                    let mut any = false;
                    let mut all_ok = true;
                    for a in arms {
                        if let Some(ok) = arm_restores_exec(a, step_blk, false) {
                            any = true;
                            all_ok &= ok;
                        }
                    }
                    any.then_some(all_ok)
                }
            }
        }
        if arm_restores_exec(all_eq_arm, &step_blk_exec_ok, true) != Some(true)
            || arm_restores_exec(mixed_arm, &step_blk_exec_ok, true) != Some(true)
        {
            return false;
        }

        let ArmScan {
            w: mut arm_w,
            scc64: arm_scc64,
            vcc_br: arm_vcc_br,
        } = scan;
        arm_w.sgpr.add(s_pick);
        arm_w.sgpr.add(106);
        arm_w.sgpr.add(107);
        for c in arm_w.scalars().regs() {
            pre_st.clobber_word(c, HalfTaint::Divergent, 0);
            pre_st.words[c].bool01 = false;
        }
        pre_st.forget_scc(&arm_w);
        pre_st.poison_lanes(&arm_w.lanes);
        pre_st.forget_vgprs(&arm_w);

        *state = pre_st;
        writes.merge_from(&pre_w);
        writes.merge_from(&arm_w);
        meta.scc64.extend(pre_scc);
        meta.scc64.extend(arm_scc64);
        meta.local_vcc_branches.insert(header);
        meta.local_vcc_branches.extend(arm_vcc_br);
        true
    }

    fn all_equal_region(&self, r: &Region, is_all_equal: bool, scan: &mut ArmScan) -> bool {
        match r {
            Region::Block(b) => self
                .all_equal_block(*b, is_all_equal, scan)
                .is_some_and(|p| p.is_none()),
            Region::Break | Region::Continue | Region::Exit(_) => true,
            Region::Return | Region::End(_) => false,
            Region::Seq(items) => {
                for (idx, item) in items.iter().enumerate() {
                    if let Region::If {
                        header,
                        cond_op: Cond::Op("s_cbranch_scc1"),
                        then_body,
                        else_body: None,
                    } = item
                        && matches!(then_body.as_ref(), Region::Break | Region::Exit(_))
                        && let Some(Some((s_res, v_src))) =
                            self.all_equal_block(*header, is_all_equal, scan)
                    {
                        let Some(next) = items.get(idx + 1).and_then(region_entry_block) else {
                            return false;
                        };
                        if !self.narrows_key(next, s_res, v_src) {
                            return false;
                        }
                        continue;
                    }
                    if !self.all_equal_region(item, is_all_equal, scan) {
                        return false;
                    }
                }
                true
            }
            Region::Dispatch(arms) => arms
                .iter()
                .all(|a| self.all_equal_region(a, is_all_equal, scan)),
            Region::Loop(body) => self.all_equal_region(body, is_all_equal, scan),
            Region::If {
                header,
                cond_op,
                then_body,
                else_body,
            } => {
                if matches!(*cond_op, Cond::Op("s_cbranch_vccz" | "s_cbranch_vccnz")) {
                    scan.vcc_br.insert(*header);
                }
                self.all_equal_block(*header, is_all_equal, scan) == Some(None)
                    && self.all_equal_region(then_body, is_all_equal, scan)
                    && else_body
                        .as_deref()
                        .is_none_or(|e| self.all_equal_region(e, is_all_equal, scan))
            }
        }
    }

    fn narrows_key(&self, b: usize, s_res: usize, v_src: u8) -> bool {
        for inst in &self.cfg.blocks[b].insts {
            let name = inst.name().unwrap_or("");
            let fields = inst.fields(true);
            if matches!(name, "v_cmpx_eq_i32" | "v_cmpx_eq_u32")
                && let Fields::Valu(v) = &fields
                && plain_pick_cmp(v, s_res, v_src)
            {
                return true;
            }
            let ops = effects::operands(&fields, name);
            if ops.read.has(s_res) || ops.write.has(s_res) {
                return false;
            }
        }
        false
    }

    fn all_equal_block(
        &self,
        b: usize,
        is_all_equal: bool,
        scan: &mut ArmScan,
    ) -> Option<Option<(usize, u8)>> {
        use super::reduce::Act;
        fn mark(op: &Operand, is_u: bool, w: &mut WriteLog, local_u: &mut [bool; 256]) {
            if let Operand::Vector { reg, dwords } = *op {
                for d in 0..dwords.max(1) {
                    let r = usize::from(reg) + usize::from(d);
                    if r < 256 {
                        w.vgpr.add(r);
                        local_u[r] = is_u;
                    }
                }
            }
        }
        let insts = &self.cfg.blocks[b].insts;
        let reds = super::reduce::plan(insts, true);
        let mut red_capture: HashMap<usize, (u32, u8)> = HashMap::new();
        for (&k, &act) in &reds {
            if let Act::Capture { slot, op, .. } = act {
                let Fields::Valu(v) = insts[k].fields(true) else {
                    return None;
                };
                let Some(&Operand::Vector { reg, .. }) = v.src.get(1) else {
                    return None;
                };
                red_capture.insert(slot, (op.identity(), reg));
            }
        }
        let mut local_u = [false; 256];
        let mut pending_red: Option<(usize, u32, u8, bool)> = None;
        for (k, inst) in insts.iter().enumerate() {
            let name = inst.name()?;
            if name == "s_barrier"
                || name.starts_with("s_sendmsg")
                || name.starts_with("s_movrel")
                || name.starts_with("s_wqm")
                || name.starts_with("s_call")
                || name.starts_with("s_setpc")
                || name.starts_with("s_swappc")
                || matches!(inst.encoding, E::Exp)
                || writes_any_memory(inst, name)
                || name.starts_with("ds_bpermute")
                || name.starts_with("ds_permute")
                || name.starts_with("ds_swizzle")
                || (self.meta.plan.needs_lds_sync && classify_lds_op(inst, true) != LdsOp::None)
                || matches!(
                    name,
                    "s_bcnt1_i32_b64"
                        | "s_ff1_i32_b64"
                        | "s_flbit_i32_b64"
                        | "s_bitcmp0_b64"
                        | "s_bitcmp1_b64"
                )
            {
                return None;
            }
            let fields = inst.fields(true);
            if inline_srcs(&fields).contains(&Operand::Const(252)) {
                return None;
            }
            let effects::Scalars { read: sr, write: sw, .. } = effects::operands(&fields, name);
            scan.w.sgpr = scan.w.sgpr.or(sw);
            if effects::writes_scc(name) {
                scan.w.scc = true;
                if name.ends_with("_b64") {
                    scan.scc64.insert(inst.offset);
                }
            }
            if let Some(&act) = reds.get(&k) {
                match act {
                    Act::Capture { reg, .. } => {
                        scan.w.vgpr.add(usize::from(reg));
                        local_u[usize::from(reg)] = false;
                    }
                    Act::Settle { reg, tmp, .. } => {
                        for r in [reg, tmp].map(usize::from) {
                            scan.w.vgpr.add(r);
                            local_u[r] = false;
                        }
                    }
                    Act::Fold { .. } => {}
                    Act::Read { slot, high } => {
                        let Fields::Valu(v) = &fields else {
                            return None;
                        };
                        let Some(Operand::Scalar { code, .. }) = v.dst else {
                            return None;
                        };
                        if high {
                            let &(ident, v_src) = red_capture.get(&slot)?;
                            if usize::from(code) >= 128 || pending_red.is_some() {
                                return None;
                            }
                            pending_red = Some((usize::from(code), ident, v_src, false));
                        }
                    }
                }
                continue;
            }

            if let Some((s_res, ident, _, ref mut cmp_seen)) = pending_red {
                if !*cmp_seen
                    && matches!(name, "s_cmp_eq_i32" | "s_cmp_eq_u32")
                    && let Fields::Sop { src, .. } = &fields
                    && src.len() >= 2
                {
                    let lit_eq = |o: &Operand| literal(o) == Some(ident);
                    let reg_eq = |o: &Operand| {
                        matches!(*o, Operand::Scalar { code, .. } if usize::from(code & 0x7F) == s_res)
                    };
                    if (reg_eq(&src[0]) && lit_eq(&src[1])) || (reg_eq(&src[1]) && lit_eq(&src[0]))
                    {
                        *cmp_seen = true;
                        continue;
                    }
                }
                if sr.has(s_res) || sw.has(s_res) || *cmp_seen && !is_filler(name) {
                    return None;
                }
            }

            if name == "v_readfirstlane_b32" {
                let Fields::Valu(v) = &fields else {
                    return None;
                };
                let Some(&Operand::Vector { reg, .. }) = v.src.first() else {
                    return None;
                };
                if !self.uniform_rfl.contains(&inst.offset)
                    && !(is_all_equal && local_u[usize::from(reg)])
                {
                    return None;
                }
                continue;
            }
            if matches!(name, "v_readlane_b32" | "v_writelane_b32") {
                let (r, lane) = pure_lane_slot(name, &fields, self.lane_regs)?;
                if name == "v_writelane_b32" {
                    scan.w.lanes.insert((r, lane));
                    scan.w.vgpr.add(usize::from(r));
                    local_u[usize::from(r)] = false;
                }
                continue;
            }
            if name.starts_with("v_permlane")
                && !reds.values().any(|a| matches!(a, Act::Settle { .. }))
            {
                return None;
            }
            match &fields {
                Fields::Valu(v) => {
                    if let Some(Dpp::Row { ctrl, .. }) = v.dpp
                        && ctrl > 0xFF
                        && !matches!(
                            ctrl,
                            0x101..=0x10F | 0x111..=0x11F | 0x121..=0x12F | 0x140 | 0x141 | 0x150..=0x16F
                        )
                    {
                        return None;
                    }
                    let is_u_write = is_all_equal
                        && name == "v_mov_b32"
                        && v.dpp.is_none()
                        && v.sdwa.is_none()
                        && matches!(
                            v.src.first(),
                            Some(Operand::Scalar { .. } | Operand::Const(_) | Operand::Literal(_))
                        );
                    if let Some(d) = &v.dst {
                        mark(d, is_u_write, &mut scan.w, &mut local_u);
                    }
                    if name == "v_swap_b32" {
                        for s in &v.src {
                            mark(s, false, &mut scan.w, &mut local_u);
                        }
                    }
                }
                Fields::Image { data, addr, .. } => {
                    let coords_u = is_all_equal
                        && addr.iter().all(|o| match *o {
                            Operand::Vector { reg, dwords } => (0..dwords.max(1)).all(|d| {
                                let r = usize::from(reg) + usize::from(d);
                                r < 256 && local_u[r]
                            }),
                            _ => true,
                        });
                    mark(data, coords_u, &mut scan.w, &mut local_u);
                }
                Fields::Buffer { data: Some(d), .. }
                | Fields::Flat { dst: Some(d), .. }
                | Fields::Ds { dst: Some(d), .. }
                | Fields::Vintrp { dst: d, .. } => mark(d, false, &mut scan.w, &mut local_u),
                _ => {}
            }
        }
        match pending_red {
            Some((s_res, _, v_src, true)) => Some(Some((s_res, v_src))),
            Some(_) => None,
            None => Some(None),
        }
    }

    /// A tail-duplicated `s_cbranch_execz` + inner `MaskPairNz` early-out diamond: `cfg.structure()` copied the merge suffix `R_tail` into both arms.
    #[allow(clippy::too_many_arguments)]
    fn try_step_tail_dup_execz_if(
        &mut self,
        then_is_zero: bool,
        then_body: &Region,
        else_body: &Region,
        state: &mut HalfState,
        writes: &mut WriteLog,
        meta: &mut LocalHalfMeta,
        guard_depth: u32,
    ) -> bool {
        fn flatten(r: &Region) -> &[Region] {
            match r {
                Region::Seq(v) => v.as_slice(),
                other => std::slice::from_ref(other),
            }
        }
        fn split_suffix<'a>(hay: &'a Region, suf: &Region) -> Option<&'a [Region]> {
            let h = flatten(hay);
            let s = flatten(suf);
            if !s.is_empty() && h.len() >= s.len() && h[h.len() - s.len()..] == *s {
                Some(&h[..h.len() - s.len()])
            } else {
                None
            }
        }

        let (zero_arm, nz_arm) = if then_is_zero {
            (then_body, else_body)
        } else {
            (else_body, then_body)
        };
        if region_is_empty(zero_arm) {
            return false;
        }
        let nz_items = flatten(nz_arm);
        let Some((last_item, prefix_items)) = nz_items.split_last() else {
            return false;
        };
        let Region::If {
            header: h2,
            cond_op: Cond::Op(op2),
            then_body: t2,
            else_body: e2,
        } = last_item
        else {
            return false;
        };
        if !matches!(*op2, "s_cbranch_scc0" | "s_cbranch_scc1") {
            return false;
        }
        let h2_then_is_zero = *op2 == "s_cbranch_scc0";
        let (stay_prefix, skip_arm_opt): (&[Region], Option<&Region>) = if !h2_then_is_zero {
            let Some(pref) = split_suffix(t2, zero_arm) else {
                return false;
            };
            (pref, e2.as_deref())
        } else {
            let Some(e2r) = e2.as_deref() else {
                return false;
            };
            let Some(pref) = split_suffix(e2r, zero_arm) else {
                return false;
            };
            (pref, Some(t2.as_ref()))
        };

        let d_next = guard_depth + 1;
        let exec_vid = state.words[126].val_id;
        if exec_vid == 0 || !state.exec_exact() {
            return false;
        }

        let mut nz_st = state.clone();
        nz_st.raise_zero_depth(126, guard_depth, d_next);

        nz_st.set_pair_nz(126, true);

        let mut tmp_meta = LocalHalfMeta::default();
        let mut p_w = Box::<WriteLog>::default();
        for item in prefix_items {
            if self.step_region(
                item,
                &mut nz_st,
                &mut p_w,
                &mut tmp_meta,
                d_next,
                false,
                None,
            ) != Some(false)
            {
                return false;
            }
        }
        if !self.step_insts(
            &self.cfg.blocks[*h2].insts,
            &mut nz_st,
            &mut p_w,
            &mut tmp_meta.scc64,
            d_next,
        ) {
            return false;
        }
        let SccTaint::MaskPairNz { reg: r, inst_off } = nz_st.scc else {
            return false;
        };
        let rc = usize::from(r);
        if rc >= 125 {
            return false;
        }
        if !state.words[rc].taint.is_exact_mask()
            || !state.words[rc + 1].taint.is_exact_mask()
            || state.pair_z(rc) < guard_depth
            || state.words[rc].val_id == 0
            || state.words[rc + 1].val_id == 0
            || nz_st.words[rc].eq_when_zero != (exec_vid, state.words[rc].val_id)
            || nz_st.words[rc + 1].eq_when_zero != (exec_vid, state.words[rc + 1].val_id)
            || nz_st.words[rc].val_id == 0
        {
            return false;
        }
        let nz_r_vid = nz_st.words[rc].val_id;
        tmp_meta.scc64.insert(inst_off);

        // Path 3: `skip` (`inner_exec != 0 && s[rc:rc+1] == 0`), skips `R_tail`.
        let mut skip_st = nz_st.clone();
        skip_st.raise_zero_depth(rc, 0, d_next);
        skip_st.set_pair_nz(rc, false);
        let mut skip_w = p_w.clone();
        if let Some(sk) = skip_arm_opt
            && self.step_region(
                sk,
                &mut skip_st,
                &mut skip_w,
                &mut tmp_meta,
                d_next,
                false,
                None,
            ) != Some(false)
        {
            return false;
        }

        // Path 2: `stay` (`inner_exec != 0 && s[rc:rc+1] != 0`), runs `stay_prefix` + `R_tail`.
        let mut stay_st = nz_st;
        stay_st.raise_zero_depth(rc, 0, d_next);
        stay_st.set_pair_nz(rc, true);
        let mut stay_w = p_w;
        for item in stay_prefix.iter().chain(std::iter::once(zero_arm)) {
            if self.step_region(
                item,
                &mut stay_st,
                &mut stay_w,
                &mut tmp_meta,
                d_next,
                false,
                None,
            ) != Some(false)
            {
                return false;
            }
        }

        // Path 1: `zero` (`inner_exec == 0`), runs `R_tail` directly; any half that skips
        // `R_tail` took Path 3 (`s[rc:rc+1] == 0`), so `s[rc:rc+1]` has `z_depth >= d_next`.
        let mut zero_st = state.clone();
        if zero_st.pair_z(126) >= guard_depth {
            zero_st.raise_pair(126, d_next);
        }
        zero_st.clear_nz(126);
        zero_st.raise_zero_depth(rc, 0, d_next);
        let mut zero_w = Box::<WriteLog>::default();
        if self.step_region(
            zero_arm,
            &mut zero_st,
            &mut zero_w,
            &mut tmp_meta,
            d_next,
            false,
            None,
        ) != Some(false)
        {
            return false;
        }

        meta.scc64.extend(tmp_meta.scc64);
        meta.guarded_waterfalls.extend(tmp_meta.guarded_waterfalls);
        meta.local_vcc_branches.extend(tmp_meta.local_vcc_branches);
        let arms = [&zero_st, &stay_st, &skip_st];
        let logs = [&zero_w, &stay_w, &skip_w];
        for w in logs {
            writes.merge_from(w);
        }

        let mut merged = state.clone();
        let guarded = HalfState::exec_guarded(&arms, d_next);
        merged.join_exec(&arms, guarded, guard_depth, &mut self.tracker);
        merged.exec_gen = self.tracker.fresh();

        for w in logs {
            merged.forget_vgprs(w);
        }
        let written = logs.iter().fold(Sgprs::NONE, |set, w| set.or(w.scalars()));
        for c in written.regs() {
            let own = (c & 1) as u8;
            if let Some(word) = HalfState::common_word(&arms, c, guard_depth) {
                merged.words[c] = word;
            } else if let Some(cv) = zero_st.words[c].const_val
                && arms.iter().all(|s| s.words[c].const_val == Some(cv))
            {
                let z = if cv == 0 { u32::MAX } else { 0 };
                merged.set_word(c, HalfTaint::Uniform, own, z, self.tracker.fresh(), Some(cv));
            } else {
                let jt = zero_st.words[c].taint.join(stay_st.words[c].taint).join(state.words[c].taint);
                if !skip_w.sgpr.has(c)
                    && state.words[c].val_id != 0
                    && stay_st.words[c].eq_when_zero == (nz_r_vid, state.words[c].val_id)
                    && zero_st.words[c].parity == own
                    && stay_st.words[c].parity == own
                    && state.words[c].parity == own
                    && jt.is_maskish()
                {
                    let t = if jt == HalfTaint::Uniform {
                        HalfTaint::Mask
                    } else {
                        jt
                    };
                    let z = zero_st.words[c].z_depth
                        .min(stay_st.words[c].z_depth)
                        .min(state.words[c].z_depth)
                        .min(guard_depth);
                    merged.set_word(c, t, own, z, 0, None);
                } else {
                    merged.set_word(c, HalfTaint::Divergent, own, 0, 0, None);
                }
            }
        }
        if logs.iter().any(|w| w.scc) {
            merged.scc = SccTaint::Divergent;
            merged.scc_bool_vid = 0;
        }
        for w in logs {
            merged.poison_lanes(&w.lanes);
        }
        *state = merged;
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn step_region(
        &mut self,
        region: &Region,
        state: &mut HalfState,
        writes: &mut WriteLog,
        meta: &mut LocalHalfMeta,
        guard_depth: u32,
        can_break_diverged: bool,
        loop_ctx: Option<&mut LoopRunCtx>,
    ) -> Option<bool> {
        match region {
            Region::Block(b) => {
                let insts = &self.cfg.blocks[*b].insts;
                self.step_insts(insts, state, writes, &mut meta.scc64, guard_depth)
                    .then_some(false)
            }
            Region::End(_) | Region::Return => {
                if !self.allow_early_exit || (loop_ctx.is_some() && guard_depth > 0) {
                    return None;
                }
                if let Region::End(b) = region {
                    let insts = &self.cfg.blocks[*b].insts;
                    if !self.step_insts(insts, state, writes, &mut meta.scc64, guard_depth)
                    {
                        return None;
                    }
                }
                Some(true)
            }
            Region::Break | Region::Exit(_) => {
                let lc = loop_ctx?;
                let mut bs = state.clone();
                if guard_depth > lc.entry_guard_depth {
                    if !can_break_diverged {
                        return None;
                    }
                    lc.diverged_exit = true;
                    bs.collapse_diverged_depth(guard_depth, lc.entry_guard_depth);
                }
                if let Region::Exit(e) = region {
                    lc.exit_states.entry(*e).or_default().push(bs.clone());
                }
                lc.break_states.push(bs);
                Some(true)
            }
            Region::Continue => {
                let lc = loop_ctx?;
                let mut cs = state.clone();
                if guard_depth > lc.entry_guard_depth {
                    lc.diverged_exit = true;
                    lc.note_zero_pairs(guard_depth, |r| state.pair_z(r));
                    cs.collapse_diverged_depth(guard_depth, lc.entry_guard_depth);
                }
                lc.cont_states.push(cs);
                Some(true)
            }
            Region::Seq(items) => {
                let mut lc = loop_ctx;
                for item in items {
                    let eff_guard = guard_depth.max(state.exit_exec_depth);
                    let ended = self.step_region(
                        item,
                        state,
                        writes,
                        meta,
                        eff_guard,
                        can_break_diverged,
                        lc.as_deref_mut(),
                    )?;
                    if ended {
                        return Some(true);
                    }
                }
                Some(false)
            }
            Region::Dispatch(arms) => {
                let mut lc = loop_ctx;
                let (arm_gd, was_div, exit_map) = match state.pending_dispatch.take() {
                    Some((d_disp, true, map)) => (d_disp, true, Some(map)),
                    Some((_, false, map)) => (guard_depth, false, Some(map)),
                    None => (guard_depth, false, None),
                };
                let mut fell: Vec<HalfState> = Vec::new();
                for (arm_idx, arm) in arms.iter().enumerate() {
                    let mut arm_st = match &exit_map {
                        Some(map) => match map.get(&(arm_idx as u32)) {
                            Some(es) => es.clone(),
                            None => continue,
                        },
                        None => state.clone(),
                    };
                    let mut arm_w = Box::<WriteLog>::default();
                    let ended = self.step_region(
                        arm,
                        &mut arm_st,
                        &mut arm_w,
                        meta,
                        arm_gd,
                        can_break_diverged,
                        lc.as_deref_mut(),
                    )?;
                    writes.merge_from(&arm_w);
                    if ended {
                        continue;
                    }
                    if was_div {
                        // Any SGPR/lane written inside a diverged Dispatch arm may differ
                        // from another arm executed by the partner half-warp.
                        for c in arm_w.scalars().regs() {
                            arm_st.clobber_word(c, HalfTaint::Divergent, 0);
                        }
                        if arm_w.scc {
                            arm_st.scc = SccTaint::Divergent;
                        }
                        arm_st.poison_lanes(&arm_w.lanes);
                        arm_st.clamp_z_depth(guard_depth);
                    }
                    fell.push(arm_st);
                }
                if fell.is_empty() {
                    return Some(true);
                }
                let joined = HalfState::join_all(&fell, self.tracker.fresh());
                if !was_div {
                    *state = joined;
                    return Some(false);
                }
                let mut merged = state.clone();
                for c in 0..128 {
                    merged.words[c] = merged.words[c].join(joined.words[c], c);
                }
                if merged.scc != joined.scc {
                    merged.scc = SccTaint::Divergent;
                }
                for r in 0..256 {
                    if merged.vgpr_u_exec[r] != joined.vgpr_u_exec[r] {
                        merged.vgpr_u_exec[r] = 0;
                    }
                }

                *state = merged;
                Some(false)
            }
            Region::If {
                header,
                cond_op,
                then_body,
                else_body,
            } => {
                if let Some(else_r) = else_body.as_deref()
                    && self.try_step_all_equal_if(
                        *header,
                        cond_op,
                        then_body,
                        else_r,
                        state,
                        writes,
                        meta,
                        guard_depth,
                    )
                {
                    return Some(false);
                }
                let header_insts = &self.cfg.blocks[*header].insts;
                if !self.step_insts(
                    header_insts,
                    state,
                    writes,
                    &mut meta.scc64,
                    guard_depth,
                ) {
                    return None;
                }
                enum BranchKind {
                    Uniform,
                    /// `mask_pair`: `None` for `EXEC` (or `vcc` uniform-pred mask), or
                    /// `Some((reg, inst_off))` for `SccTaint::MaskPairNz { reg, inst_off }`.
                    ExecZero {
                        is_vcc_pred: bool,
                        mask_pair: Option<(u8, usize)>,
                    },
                }
                let exec_zero = |is_vcc_pred, mask_pair| BranchKind::ExecZero {
                    is_vcc_pred,
                    mask_pair,
                };
                let pred_kind = |e0: u32| {
                    if state.exec_known_nz() && e0 == state.exec_mask_id {
                        BranchKind::Uniform
                    } else {
                        exec_zero(true, None)
                    }
                };
                let Cond::Op(op) = *cond_op else { return None };
                let then_is_zero = matches!(
                    op,
                    "s_cbranch_execz" | "s_cbranch_scc0" | "s_cbranch_vccz"
                );
                let kind = match op {
                    "s_cbranch_execz" | "s_cbranch_execnz" => exec_zero(false, None),
                    "s_cbranch_scc0" | "s_cbranch_scc1" => match state.scc {
                        SccTaint::Uniform => BranchKind::Uniform,
                        SccTaint::MaskExecNz => exec_zero(false, None),
                        SccTaint::UniformPredNz(e0)
                            if e0 != 0 && self.tracker.exec_is_subset_of(state.exec_mask_id, e0) =>
                        {
                            pred_kind(e0)
                        }
                        SccTaint::MaskPairNz { reg, inst_off } => {
                            exec_zero(false, Some((reg, inst_off)))
                        }
                        SccTaint::UniformPredNz(_) | SccTaint::Waterfall | SccTaint::Divergent => {
                            return None;
                        }
                    },
                    "s_cbranch_vccz" | "s_cbranch_vccnz" => {
                        if state.vcc_uniform() {
                            BranchKind::Uniform
                        } else if let (
                            HalfTaint::UniformPredMask(e0),
                            HalfTaint::UniformPredMask(e1),
                        ) = (state.words[106].taint, state.words[107].taint)
                            && e0 != 0
                            && e0 == e1
                            && self.tracker.exec_is_subset_of(state.exec_mask_id, e0)
                        {
                            meta.local_vcc_branches.insert(*header);
                            pred_kind(e0)
                        } else {
                            return None;
                        }
                    }
                    _ => return None,
                };

                let mut lc = loop_ctx;
                let BranchKind::ExecZero {
                    is_vcc_pred,
                    mask_pair,
                } = kind
                else {
                    let mut t_st = state.clone();
                    let mut t_w = Box::<WriteLog>::default();
                    let t_end = self.step_region(
                        then_body,
                        &mut t_st,
                        &mut t_w,
                        meta,
                        guard_depth,
                        can_break_diverged,
                        lc.as_deref_mut(),
                    )?;
                    let mut e_st = state.clone();
                    let mut e_w = Box::<WriteLog>::default();
                    let e_end = match else_body {
                        Some(eb) => self.step_region(
                            eb,
                            &mut e_st,
                            &mut e_w,
                            meta,
                            guard_depth,
                            can_break_diverged,
                            lc.as_deref_mut(),
                        )?,
                        None => false,
                    };
                    writes.merge_from(&t_w);
                    writes.merge_from(&e_w);
                    match (t_end, e_end) {
                        (true, true) => return Some(true),
                        (false, true) => *state = t_st,
                        (true, false) => *state = e_st,
                        (false, false) => *state = t_st.join(&e_st, self.tracker.fresh()),
                    }
                    return Some(false);
                };

                state.ensure_val_ids(&mut self.tracker);
                if mask_pair.is_none()
                    && !is_vcc_pred
                    && let Some(else_r) = else_body.as_deref()
                    && self.try_step_tail_dup_execz_if(
                        then_is_zero,
                        then_body,
                        else_r,
                        state,
                        writes,
                        meta,
                        guard_depth,
                    )
                {
                    return Some(false);
                }
                if let Some((_, inst_off)) = mask_pair {
                    meta.scc64.insert(inst_off);
                }
                let d_next = guard_depth + 1;
                let exec_nz_on_nz_arm = !is_vcc_pred
                    || (matches!(*cond_op, Cond::Op("s_cbranch_vccz" | "s_cbranch_vccnz"))
                        && matches!(
                            state.words[106].taint,
                            HalfTaint::UniformPredMask(e0) if e0 != 0 && e0 == state.exec_mask_id
                        ))
                    || (matches!(*cond_op, Cond::Op("s_cbranch_scc0" | "s_cbranch_scc1"))
                        && matches!(
                            state.scc,
                            SccTaint::UniformPredNz(e0) if e0 != 0 && e0 == state.exec_mask_id
                        ));
                let zero_reg = mask_pair.map_or(126, |(r, _)| usize::from(r));
                // Only advance `z_depth` to `d_next` if already `>= guard_depth`, preserving the
                // invariant that `z_depth >= d` implies zero on every enclosing diverged guard
                // `1..=d`.
                let prepare_arm = |st: &mut HalfState, is_nz: bool| {
                    if zero_reg != 126
                        && st.pair_z(zero_reg) >= guard_depth
                        && st.copies_pair(126, zero_reg)
                        && st.pair_z(126) >= guard_depth
                    {
                        st.raise_pair(126, d_next);
                    }
                    st.raise_zero_depth(zero_reg, guard_depth, d_next);
                    if !is_nz {
                        st.clear_nz(zero_reg);
                    } else if zero_reg != 126 || exec_nz_on_nz_arm {
                        st.mark_nz(zero_reg);
                    }
                };

                let zi = usize::from(!then_is_zero);
                let ni = 1 - zi;
                let bodies = [Some(&**then_body), else_body.as_deref()];
                let mut st = [state.clone(), state.clone()];
                prepare_arm(&mut st[zi], false);
                prepare_arm(&mut st[ni], true);
                let mut w = [Box::<WriteLog>::default(), Box::<WriteLog>::default()];
                let mut ends = [false; 2];
                let mut divs = [false; 2];
                let brk_before = lc.as_ref().map_or(0, |l| l.break_states.len());
                let cont_before = lc.as_ref().map_or(0, |l| l.cont_states.len());
                if let Some(b) = bodies[zi] {
                    ends[zi] = self.step_region(
                        b,
                        &mut st[zi],
                        &mut w[zi],
                        meta,
                        d_next,
                        true,
                        lc.as_deref_mut(),
                    )?;
                }
                let zero_brk = lc.as_ref().map_or(0, |l| l.break_states.len());
                let zero_cnt = lc.as_ref().map_or(0, |l| l.cont_states.len());
                divs[zi] = lc.as_ref().is_some_and(|l| {
                    d_next > l.entry_guard_depth
                        && (zero_brk > brk_before || zero_cnt > cont_before)
                });
                let zero_always_breaks = ends[zi]
                    && lc
                        .as_ref()
                        .is_none_or(|l| l.cont_states.len() == cont_before);
                if let Some(b) = bodies[ni] {
                    ends[ni] = self.step_region(
                        b,
                        &mut st[ni],
                        &mut w[ni],
                        meta,
                        d_next,
                        can_break_diverged && zero_always_breaks,
                        lc.as_deref_mut(),
                    )?;
                }
                divs[ni] = lc.as_ref().is_some_and(|l| {
                    d_next > l.entry_guard_depth
                        && (l.break_states.len() > zero_brk || l.cont_states.len() > zero_cnt)
                });
                let [mut t_st, mut e_st] = st;
                let [t_w, e_w] = w;
                let [t_had_div, e_had_div] = divs;
                let had_diverged_exit = t_had_div || e_had_div;
                if had_diverged_exit && let Some(l) = lc.as_deref_mut() {
                    l.add_zero_reg(zero_reg as u8);
                }
                writes.merge_from(&t_w);
                writes.merge_from(&e_w);

                match ends {
                    [true, true] => {
                        if lc.is_none() && (mask_pair.is_some() || is_vcc_pred) {
                            return None;
                        }
                        Some(true)
                    }
                    [true, false] | [false, true] => {
                        let exited_is_zero = ends[0] == then_is_zero;
                        let mut kept = if ends[0] { e_st } else { t_st };
                        let Some(l) = lc else {
                            // Early shader return on one arm: only sound when the exited arm is
                            // strictly the `EXEC == 0` arm; keep `d_next` alive via
                            // `exit_exec_depth` so `EXEC` stays 0 on the exited half.
                            if mask_pair.is_some() || is_vcc_pred || !exited_is_zero {
                                return None;
                            }
                            kept.exit_exec_depth = kept.exit_exec_depth.max(d_next);
                            *state = kept;
                            return Some(false);
                        };
                        let mut preserved_loop_mask = None;
                        if d_next > l.entry_guard_depth && l.diverged_exit {
                            if exited_is_zero
                                && let Some((r, _)) = mask_pair
                                && kept.pair_z(usize::from(r)) >= l.entry_guard_depth
                            {
                                preserved_loop_mask = Some(usize::from(r));
                            }
                            l.note_zero_pairs(d_next, |r| kept.pair_z(r));
                        }
                        kept.collapse_diverged_depth(d_next, guard_depth);
                        if let Some(rc) = preserved_loop_mask {
                            kept.raise_pair(rc, guard_depth);
                        }
                        *state = kept;
                        Some(false)
                    }
                    [false, false] => {
                        let guarded = HalfState::exec_guarded(&[&t_st, &e_st], d_next);
                        let mut merged = state.clone();
                        if had_diverged_exit {
                            if let Some(l) = lc {
                                l.note_zero_pairs(d_next, |r| t_st.pair_z(r).min(e_st.pair_z(r)));
                            }
                            if t_had_div {
                                t_st.collapse_diverged_depth(d_next, guard_depth);
                            }
                            if e_had_div {
                                e_st.collapse_diverged_depth(d_next, guard_depth);
                            }
                            for c in 0..126 {
                                merged.words[c].z_depth =
                                    t_st.words[c].z_depth.min(e_st.words[c].z_depth).min(guard_depth);
                            }
                            for (_, _, z, _) in merged.lanes.values_mut() {
                                if *z != u32::MAX {
                                    *z = 0;
                                }
                            }
                        }
                        let arms = [&t_st, &e_st];
                        merged.join_exec(&arms, guarded, guard_depth, &mut self.tracker);
                        merged.exec_gen =
                            if t_w.sgpr.or(e_w.sgpr).overlaps(Sgprs::EXEC) {
                                self.tracker.fresh()
                            } else {
                                state.exec_gen
                            };
                        for r in 0..256 {
                            if t_w.vgpr.has(r)
                                || e_w.vgpr.has(r)
                                || t_st.vgpr_u_exec[r] != e_st.vgpr_u_exec[r]
                            {
                                merged.vgpr_u_exec[r] = 0;
                            }
                        }

                        let zero_is_empty = bodies[zi].is_none_or(region_is_empty);
                        let (nz_st, nz_w, zero_w) = if then_is_zero {
                            (&e_st, &e_w, &t_w)
                        } else {
                            (&t_st, &t_w, &e_w)
                        };
                        let b_vid = state.words[zero_reg].val_id;
                        for c in t_w.scalars().or(e_w.scalars()).regs() {
                            let own = (c & 1) as u8;
                            if let Some(mut word) = HalfState::common_word(&arms, c, guard_depth) {
                                word.known_nz |= state.words[c].known_nz && word.val_id == state.words[c].val_id;
                                merged.words[c] = word;
                            } else if let Some(cv) = t_st.words[c].const_val
                                && t_st.words[c].const_val == e_st.words[c].const_val
                            {
                                let z = if cv == 0 { u32::MAX } else { 0 };
                                let vid = self.tracker.fresh();
                                merged.set_word(c, HalfTaint::Uniform, own, z, vid, Some(cv));
                            } else if !is_vcc_pred
                                && zero_is_empty
                                && !zero_w.sgpr.has(c)
                                && nz_w.sgpr.has(c)
                                && nz_st.words[c].taint.join(state.words[c].taint) != HalfTaint::Divergent
                                && nz_st.words[c].taint.is_maskish()
                                && state.words[c].taint.is_maskish()
                                && nz_st.words[c].parity == own
                                && state.words[c].parity == own
                                && state.words[c].val_id != 0
                                && b_vid != 0
                                && nz_st.words[c].eq_when_zero == (b_vid, state.words[c].val_id)
                            {
                                // Updated on `mask != 0` via ops that are identity when
                                // `mask == 0` (e.g. `s_andn2_b64` + `s_or_b64` with `v_cmp`):
                                // exact across all active lanes on both arms!
                                let jt = nz_st.words[c].taint.join(state.words[c].taint);
                                let t = if jt == HalfTaint::Uniform {
                                    HalfTaint::Mask
                                } else {
                                    jt
                                };
                                let z = nz_st.words[c].z_depth.min(state.words[c].z_depth).min(guard_depth);
                                merged.set_word(c, t, own, z, 0, None);
                            } else if mask_pair.is_none()
                                && !is_vcc_pred
                                && zero_is_empty
                                && !zero_w.sgpr.has(c)
                                && nz_w.sgpr.has(c)
                                && nz_st.words[c].taint.is_exact_mask()
                                && nz_st.words[c].parity == own
                                && merged.words[126].taint.is_exact_mask()
                                && merged.exec_mask_id != 0
                            {
                                // Computed inside `if (my_exec != 0)` only; exact on every
                                // 1-bit of `EXEC` and sanitizable by `s_and_b64`/`s_orn2_b64` with `EXEC`.
                                let eid = merged.exec_mask_id;
                                merged.set_word(c, HalfTaint::MaskIfExec(eid), own, 0, 0, None);
                            } else {
                                merged.set_word(c, HalfTaint::Divergent, own, 0, 0, None);
                            }
                        }
                        merged.forget_scc(&t_w);
                        merged.forget_scc(&e_w);
                        for &key in t_w.lanes.iter().chain(&e_w.lanes) {
                            let entry = match (t_st.lanes.get(&key), e_st.lanes.get(&key)) {
                                (Some(&(t1, p1, z1, v1)), Some(&(t2, p2, z2, v2)))
                                    if v1 != 0 && v1 == v2 && p1 == p2 =>
                                {
                                    (t1.join(t2), p1, z1.min(z2).min(guard_depth), v1)
                                }
                                _ => (HalfTaint::Divergent, 0, 0, 0),
                            };
                            merged.lanes.insert(key, entry);
                        }
                        *state = merged;
                        Some(false)
                    }
                }
            }
            Region::Loop(body) => {
                if self.try_waterfall_loop(body, state, writes, meta, guard_depth) {
                    return Some(false);
                }

                state.ensure_val_ids(&mut self.tracker);
                let pre_loop_id = self.tracker.next_id;
                let mut d_loop = guard_depth;
                let mut diverged = false;
                let mut seed_zero_regs: Vec<u8> = Vec::new();
                let mut pass_attempts = 0u32;
                let final_res = loop {
                    if pass_attempts >= 8 {
                        break None;
                    }
                    pass_attempts += 1;
                    let mut hdr = state.clone();
                    if diverged {
                        seed_zero_regs.retain(|&r| hdr.pair_z(usize::from(r)) >= guard_depth);
                        if seed_zero_regs.is_empty() {
                            break None;
                        }
                        for &r in &seed_zero_regs {
                            let rc = usize::from(r);
                            hdr.raise_pair(rc, d_loop);
                            hdr.set_pair_nz(rc, false);
                        }
                    }
                    let hdr_fallback_eid = self.tracker.fresh();
                    let mut converged = None;
                    let mut retry_with: Option<Vec<u8>> = None;
                    for _ in 0..16 {
                        let mut iter_st = hdr.clone();
                        let mut iter_meta = LocalHalfMeta::default();
                        let mut lc = LoopRunCtx {
                            entry_guard_depth: d_loop,
                            diverged_exit: diverged,
                            zero_mask_regs: Vec::new(),
                            break_states: Vec::new(),
                            exit_states: HashMap::new(),
                            cont_states: Vec::new(),
                            writes: Box::default(),
                        };
                        let mut body_w = Box::<WriteLog>::default();
                        let ended = self.step_region(
                            body,
                            &mut iter_st,
                            &mut body_w,
                            &mut iter_meta,
                            d_loop,
                            true,
                            Some(&mut lc),
                        )?;
                        lc.writes.merge_from(&body_w);
                        if !ended {
                            lc.cont_states.push(iter_st);
                        }
                        if lc.diverged_exit && !diverged {
                            diverged = true;
                            d_loop = guard_depth + 1;
                            lc.add_zero_reg(126);
                            retry_with = Some(lc.zero_mask_regs);
                            break;
                        }
                        let next_hdr = lc
                            .cont_states
                            .iter()
                            .fold(hdr.clone(), |acc, cs| acc.join(cs, hdr_fallback_eid));
                        if diverged {
                            let survived: Vec<u8> = seed_zero_regs
                                .iter()
                                .copied()
                                .filter(|&r| next_hdr.pair_z(usize::from(r)) >= d_loop)
                                .collect();
                            if survived.len() < seed_zero_regs.len() {
                                if !survived.is_empty() {
                                    retry_with = Some(survived);
                                }
                                break;
                            }
                        }
                        if next_hdr == hdr {
                            converged = Some((lc, iter_meta));
                            break;
                        }
                        hdr = next_hdr;
                    }
                    if let Some(res) = converged {
                        break Some(res);
                    }
                    let Some(next_seed) = retry_with else {
                        break None;
                    };
                    seed_zero_regs = next_seed;
                };
                let (lc, loop_meta) = final_res?;
                if lc.break_states.is_empty() {
                    return None;
                }
                meta.scc64.extend(loop_meta.scc64);
                meta.guarded_waterfalls.extend(loop_meta.guarded_waterfalls);
                meta.local_vcc_branches.extend(loop_meta.local_vcc_branches);
                writes.merge_from(&lc.writes);
                if diverged {
                    let mut out = state.clone();
                    let first = &lc.break_states[0];
                    let exits = || lc.break_states.iter().chain(&lc.cont_states);
                    for c in lc.writes.scalars().regs() {
                        if exits().all(|s| state.words[c].same_value(s.words[c]))
                        {
                            // Clobbered as a temp and restored to its exact loop-entry value
                            // on every break and continuation path; keep entry state intact.
                            continue;
                        }
                        let restored_pre_loop_exact = first.words[c].val_id < pre_loop_id
                            && lc.break_states.iter().all(|bs| {
                                first.words[c].same_value(bs.words[c]) && bs.words[c].taint.is_exact_mask()
                            });
                        if restored_pre_loop_exact {
                            out.words[c] = first.words[c].converge(
                                lc.break_states[1..].iter().map(|bs| bs.words[c]), guard_depth,
                            );
                        } else if let Some(cv) = first.words[c].const_val
                            && lc.break_states.iter().all(|bs| bs.words[c].const_val == Some(cv))
                        {
                            let z = if cv == 0 { u32::MAX } else { 0 };
                            let vid = self.tracker.fresh();
                            out.set_word(c, HalfTaint::Uniform, (c & 1) as u8, z, vid, Some(cv));
                        } else {
                            out.set_word(c, HalfTaint::Divergent, (c & 1) as u8, 0, 0, None);
                        }
                    }
                    out.forget_scc(&lc.writes);
                    out.poison_lanes(&lc.writes.lanes);
                    if lc.writes.sgpr.overlaps(Sgprs::EXEC) {
                        let exact = exits().all(|s| s.exec_exact() && s.pair_z(126) >= d_loop);
                        let (taint, depth) = if exact {
                            (HalfTaint::Mask, guard_depth)
                        } else {
                            (HalfTaint::Divergent, 0)
                        };
                        for c in [126, 127] {
                            out.set_word(c, taint, (c & 1) as u8, depth, 0, None);
                        }
                        out.exec_gen = self.tracker.fresh();
                        out.exec_mask_id = if exact { self.tracker.fresh() } else { 0 };
                    }
                    out.forget_vgprs(&lc.writes);
                    *state = out;
                } else {
                    let mut joined = HalfState::join_all(&lc.break_states, self.tracker.fresh());
                    joined.clamp_z_depth(guard_depth);
                    *state = joined;
                }
                if !lc.exit_states.is_empty() {
                    let exit_map = lc
                        .exit_states
                        .into_iter()
                        .map(|(k, states)| (k, HalfState::join_all(&states, self.tracker.fresh())))
                        .collect();
                    state.pending_dispatch = Some((d_loop, diverged, exit_map));
                }
                Some(false)
            }
        }
    }

    fn entry_state(&self, items: &[Region]) -> Option<HalfState> {
        let exec_known_nz = region_entry_block(items.first()?)
            .and_then(|b| self.exec_in.get(b))
            .is_some_and(|st| st.exec == super::execflow::ALL);
        Some(HalfState::entry(exec_known_nz))
    }

    fn find_local_half_prefix(
        &mut self,
        items: &[Region],
        block_yields: &[bool],
        cont_live: Option<Continuation<'_>>,
    ) -> Option<(usize, LocalHalfMeta)> {
        let mut st = self.entry_state(items)?;
        let mut w = Box::<WriteLog>::default();
        let mut meta = LocalHalfMeta::default();
        let mut seen_yield = false;
        let mut best = None;
        let walk = HalfWalk {
            yields: block_yields,
            meta: Some(self.meta),
        };
        for (idx, item) in items.iter().enumerate() {
            if !region_has_no_exits(item, 0)
                || self.step_region(item, &mut st, &mut w, &mut meta, 0, false, None) != Some(false)
            {
                break;
            }
            seen_yield |= region_has_yield(item, block_yields);
            if seen_yield && self.exit_reconverges(&st, walk.after(&items[idx + 1..], cont_live)) {
                best = Some((idx + 1, meta.clone()));
            }
        }
        best
    }

    fn check_local_half_suffix_with_exits(
        &mut self,
        items: &[Region],
        block_yields: &[bool],
    ) -> Option<LocalHalfMeta> {
        let mut st = self.entry_state(items)?;
        let mut w = Box::<WriteLog>::default();
        let mut meta = LocalHalfMeta::default();
        let mut seen_yield = false;
        for item in items {
            let guard = st.exit_exec_depth;
            let ended = self.step_region(item, &mut st, &mut w, &mut meta, guard, false, None)?;
            seen_yield |= region_has_yield(item, block_yields);
            if ended {
                break;
            }
        }
        seen_yield.then_some(meta)
    }
}

#[derive(Debug)]
pub(crate) struct CoopState {
    pub pc_var: u32,
    pub state_var: u32,
    pub yield_var: u32,
    pub switch_merge: u32,
    pub next_pc: u32,
    pub cases: Vec<(u32, u32)>,
    pub tmp_vars: [u32; 4],
}

#[derive(Debug, Default)]
pub(crate) struct Wave64Vars {
    pub plan: Wave64Plan,
    pub halves: bool,
    pub lanes_alone: bool,
    pub folded: bool,
    pub apart: bool,
    pub split_fences: bool,
    pub lds_in: Vec<(bool, bool)>,
    pub lds_rewrites: HashSet<usize>,
    pub coop: Option<CoopState>,
    pub uniform_readfirstlanes: HashSet<usize>,
    pub uniform_inputs: HashSet<usize>,
    pub local_ballots: HashSet<usize>,
    pub guards: HashSet<usize>,
    ping_var: Option<u32>,
    epoch_var: Option<u32>,
    sync_var: Option<u32>,
    ballot_var: Option<u32>,
    scalar_var: Option<u32>,
    xfer_var: Option<u32>,
    deferred_rfl_var: Option<u32>,
    deferred_rfl_stride: u32,
}

/// Whether a 64-lane wave of `stage` can be lowered as a pair of 32-lane waves. The code-address
/// analysis reads a wave that cannot as a native one (task.rs), so the two must agree.
pub(super) fn may_pair(stage: ShaderStage, has_harness: bool) -> bool {
    has_harness || matches!(stage, ShaderStage::Compute | ShaderStage::Mesh | ShaderStage::Amplification)
}

/// Whether one 32-lane subgroup may run both halves of each 64-lane wave of a compute program, lane n
/// holding the registers of lanes n and n + 32.
pub(super) fn foldable(cfg: &Cfg, opts: &ShaderOptions, rq: &super::rayquery::Plan) -> bool {
    let threads: u32 = opts.workgroup_size.iter().map(|t| (*t).max(1)).product();
    opts.target.fold_waves
        && opts.wave64
        && opts.target.wave64 == Wave64::Paired
        && opts.stage == ShaderStage::Compute
        && threads > 32
        && !rq.is_active()
        && opts.variants.is_none()
        && opts.harness.is_none()
        && opts.probe.is_none()
        && opts.card_check.is_none()
        && opts.card_range.is_none()
        && !(cfg.uses_dynamic_vgprs && opts.vgprs != 0 && cfg.max_vgpr > opts.vgprs)
        && !cfg.blocks.iter().flat_map(|b| &b.insts).any(|i| i.shifts_wave())
}

impl Wave64Vars {
    pub fn analyze(cfg: &Cfg, opts: &ShaderOptions, rq: &super::rayquery::Plan) -> Self {
        let mut vars = Self::default();
        let harness = opts.harness.is_some();
        if opts.nvk_ir() && opts.compute_ssa() {
            vars.uniform_inputs = uniform::analyze(cfg, opts, rq);
        }
        if opts.wave64 && opts.target.wave64 == Wave64::Paired && may_pair(opts.stage, harness) {
            if opts.stage == ShaderStage::Compute && !harness {
                vars.lds_rewrites = lds_rewrites(cfg, opts.wave64);
            }
            vars.lds_in = lds_inputs(cfg, opts.wave64, &vars.lds_rewrites);
            if !harness {
                vars.uniform_readfirstlanes = compute_uniform_readfirstlanes(cfg, opts, rq);
                vars.uniform_readfirstlanes.extend(cfg.blocks.iter().flat_map(|b| &b.insts)
                    .filter(|i| i.name() == Some("v_readfirstlane_b32") && vars.uniform_inputs.contains(&i.offset))
                    .map(|i| i.offset));
                let pair_fences = !vars.lds_in.is_empty();
                let threads: u32 = opts.workgroup_size.iter().map(|n| (*n).max(1)).product();
                let split_sync = opts.nvk_waves() && (64..=960).contains(&threads)
                    && threads.is_multiple_of(64) && !opts.dispatch_threads
                    && !cfg.uses_dynamic_vgprs;
                let split = if opts.stage != ShaderStage::Compute {
                    Err("not compute")
                } else if rq.is_active() {
                    Err("ray queries")
                } else if pair_fences && !split_sync {
                    Err("shared memory order")
                } else {
                    super::wave_plan::can_split(cfg, opts, &vars.uniform_readfirstlanes, pair_fences)
                };
                uniform_w64_census(|c| c.paired = split.err().unwrap_or("no"));
                vars.halves = split.is_ok();
                vars.split_fences = vars.halves && pair_fences;
                if !vars.halves && !pair_fences && !rq.is_active() && opts.stage == ShaderStage::Compute && opts.lane_flow() {
                    vars.lanes_alone = super::mask_views::waves_split(cfg, opts, &vars.uniform_readfirstlanes);
                    vars.halves = vars.lanes_alone;
                }
            }
        }
        vars
    }

    pub fn prepare(
        &mut self,
        cfg: &Cfg,
        opts: &ShaderOptions,
        wg: [u32; 3],
        lane_regs: &HashMap<u8, LaneReg>,
        rq_plan: &super::rayquery::Plan,
    ) {
        let has_harness = opts.harness.is_some();
        let wg = if self.folded { opts.workgroup_size } else { wg };
        let total_threads = wg[0].max(1).saturating_mul(wg[1].max(1)).saturating_mul(wg[2].max(1));
        let num_warps = total_threads.div_ceil(32).clamp(1, 32);
        let stage_ok = may_pair(opts.stage, has_harness);
        let has_s_barrier = cfg
            .blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| i.name() == Some("s_barrier")))
            || rq_plan
                .callback_insts()
                .any(|i| i.name() == Some("s_barrier"));
        if opts.stage == ShaderStage::Compute
            && opts.target.native_lanes()
            && !has_harness
            && cfg.uses_lds
            && !has_s_barrier
            && (2..=if opts.wave64 { 64 } else { 32 }).contains(&total_threads)
        {
            self.lds_in = lds_inputs(cfg, opts.wave64, &self.lds_rewrites);
        }
        let paired = opts.target.wave64 == Wave64::Paired;
        let is_paired_mesh_task = paired
            && matches!(opts.stage, ShaderStage::Mesh | ShaderStage::Amplification)
            && !has_harness
            && total_threads > 32;
        let is_paired_nonuniform_compute_bar = paired
            && opts.stage == ShaderStage::Compute
            && !has_harness
            && total_threads > 32
            && has_s_barrier
            && has_nonuniform_barrier(cfg);
        let active = paired && opts.wave64 && stage_ok && total_threads > 32;
        if !active && !(is_paired_mesh_task && has_s_barrier) && !is_paired_nonuniform_compute_bar {
            return;
        }
        let max_waves = total_threads.div_ceil(64).max(1);
        if self.folded {
            self.plan = Wave64Plan {
                active: true,
                coop_barrier: is_paired_nonuniform_compute_bar,
                independent_pairs: is_paired_nonuniform_compute_bar && opts.nvk_waves(),
                total_threads,
                num_warps: max_waves.min(32),
                max_waves,
                always_has_partner: true,
                scalar_stride: 1,
                reserved_lds_bytes: if is_paired_nonuniform_compute_bar { 6 * 4 } else { 0 },
                ..Wave64Plan::default()
            };
            return;
        }
        let tail = total_threads % 64;
        let always_has_partner = tail == 0 || tail > 32;

        let mut needs = Exchange {
            ballot: active && ((opts.dispatch_threads && opts.stage == ShaderStage::Compute)
                || rq_plan.has_any_callback()),
            ..Exchange::default()
        };
        let needs_lds_sync = active && !self.lds_in.is_empty();
        if active && !has_harness {
            self.local_ballots = compute_local_ballots(cfg, lane_regs, None);
        }

        if active {
            for inst in cfg
                .blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .chain(rq_plan.callback_insts())
            {
                let Some(name) = inst.name() else {
                    continue;
                };
                let op = cross_half_op(inst, name, lane_regs, &self.uniform_readfirstlanes, &self.local_ballots);
                needs.ballot |= op.ballot;
                needs.scalar |= op.scalar;
                needs.xfer |= op.xfer;
            }
        }

        let exchanges = needs.any() || needs_lds_sync;
        let coop_barrier = is_paired_nonuniform_compute_bar
            || (is_paired_mesh_task && (has_s_barrier || exchanges));
        let exchange_bytes = (if needs.ballot { max_waves * 4 * 4 } else { 0 })
            + (if needs.scalar { max_waves * 2 * 4 } else { 0 })
            + (if needs.xfer { max_waves * 128 * 4 } else { 0 });
        let vgpr_array_len = u32::from(cfg.max_vgpr.max(opts.vgprs).clamp(1, 256));
        let shared_vgpr_bytes = if opts.wave64
            && opts.vgprs != 0
            && opts.stage == ShaderStage::Compute
            && !has_harness
        {
            let rows = vgpr_array_len.saturating_sub(u32::from(opts.vgprs)).max(1);
            max_waves * rows * 32 * 4
        } else {
            0
        };
        let stage_limit = opts.target.lds_limits.compute;
        let guest_lds_bytes = opts
            .lds_bytes
            .div_ceil(4)
            .saturating_mul(4)
            .saturating_add(if cfg.uses_lds { 4 } else { 0 });
        let headroom = stage_limit
            .saturating_sub(guest_lds_bytes)
            .saturating_sub(shared_vgpr_bytes);
        let independent_pairs = active
            && opts.nvk_waves()
            && !rq_plan.is_active()
            && (exchanges || is_paired_nonuniform_compute_bar)
            && tail == 0
            && (2..=16).contains(&max_waves)
            && (max_waves < 16 || !exchanges || exchange_bytes + max_waves * 4 <= headroom);
        let sync_in_lds = if independent_pairs { max_waves == 16 } else { !coop_barrier };
        let needs_sync = exchanges && max_waves > 1 && sync_in_lds;
        let base_lds_bytes = exchange_bytes
            + (if needs_sync { max_waves * 4 } else { 0 })
            + (if coop_barrier && !independent_pairs { 6 * 4 } else { 0 });
        let scalar_stride = if active
            && !coop_barrier
            && !needs_sync
            && !has_harness
            && opts.probe.is_none()
            && opts.stage == ShaderStage::Compute
            && needs.scalar
            && !(cfg.uses_lds && opts.lds_bytes == 0)
        {
            let max_run = compute_max_rfl_batch(cfg, &self.uniform_readfirstlanes);
            if max_run >= 2 {
                let headroom = headroom.saturating_sub(base_lds_bytes);
                let per_slot_bytes = max_waves * 2 * 4;
                let max_slots = (1 + (headroom.min(4096) / per_slot_bytes.max(1))).min(8);
                let cap_pow2 = 1u32 << (31 - max_slots.leading_zeros());
                max_run.next_power_of_two().min(cap_pow2)
            } else {
                1
            }
        } else {
            1
        };
        let reserved_lds_bytes = base_lds_bytes
            + if needs.scalar {
                max_waves * 2 * (scalar_stride - 1) * 4
            } else {
                0
            };

        self.plan = Wave64Plan {
            active,
            coop_barrier,
            independent_pairs,
            total_threads,
            num_warps,
            max_waves,
            always_has_partner,
            exchanges,
            needs_lds_sync,
            needs_sync,
            scalar_stride,
            reserved_lds_bytes,
        };
    }

    pub fn active(&self) -> bool {
        self.plan.active
    }

    fn facts(&self) -> Self {
        Self {
            lds_in: self.lds_in.clone(),
            lds_rewrites: self.lds_rewrites.clone(),
            uniform_readfirstlanes: self.uniform_readfirstlanes.clone(),
            uniform_inputs: self.uniform_inputs.clone(),
            ..Self::default()
        }
    }

    pub fn folded(&self) -> Self {
        Self { folded: true, ..self.facts() }
    }

    pub fn without_meetings(&self) -> Self {
        Self { apart: true, ..self.facts() }
    }
}

impl<'a> LoweringCtx<'a> {
    pub(crate) fn w64_init_entry(&mut self) {
        if !self.w64.plan.active {
            return;
        }
        let u32_ty = self.b.ty_u32();
        let zero = self.b.const_u32(0);
        if self.w64.plan.independent_pairs {
            self.b.paired_waves = true;
        }
        if self.w64.plan.exchanges {
            self.w64.ping_var = Some(self.b.local_var_init(u32_ty, zero));
            if !self.w64.plan.named_pairs() {
                self.w64.epoch_var = Some(self.b.local_var_init(u32_ty, zero));
            }
        }
        if self.w64.plan.needs_sync {
            self.w64_init_pair_sync(u32_ty);
        }
    }

    fn w64_init_pair_sync(&mut self, u32_ty: u32) {
        let sync_var = self.w64_sync_var();
        let lid = self.load_local_invocation_index();
        let max_waves = self.b.const_u32(self.w64.plan.max_waves);
        let zero = self.b.const_u32(0);
        let bool_ty = self.b.ty_bool();
        let do_init = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[lid, max_waves]);
        self.w64_when(do_init, |ctx| {
            let ptr_ty = ctx.b.ty_ptr(SC_WORKGROUP, u32_ty);
            let p = ctx.b.access_chain(ptr_ty, sync_var, &[lid]);
            ctx.b.store_workgroup(p, zero);
        });
        self.workgroup_barrier();
        self.invalidate_cache();
    }

    fn w64_open(&mut self, cond: u32) -> u32 {
        let then_lbl = self.b.alloc_id();
        let merge_lbl = self.b.alloc_id();
        self.b.selection_merge(merge_lbl);
        self.b.branch_cond(cond, then_lbl, merge_lbl);
        self.b.label(then_lbl);
        merge_lbl
    }

    fn w64_close(&mut self, merge_lbl: u32) {
        self.b.branch(merge_lbl);
        self.b.label(merge_lbl);
    }

    fn w64_when<R>(&mut self, cond: u32, body: impl FnOnce(&mut Self) -> R) -> R {
        let merge_lbl = self.w64_open(cond);
        let res = body(self);
        self.w64_close(merge_lbl);
        res
    }

    pub(super) fn workgroup_barrier(&mut self) {
        let wg = self.b.const_u32(SCOPE_WORKGROUP);
        let sem = self.b.const_u32(MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_WORKGROUP_MEMORY);
        self.b.emit(OP_CONTROL_BARRIER, &[wg, wg, sem]);
    }

    pub(crate) fn w64_initial_exec_mask(&mut self) -> (u32, u32) {
        let total = match super::whole_waves(self.opts) {
            Some(_) => self.opts.workgroup_size.iter().map(|&t| t.max(1)).product(),
            None => self.w64.plan.total_threads,
        };
        if total.is_multiple_of(64) {
            let all = self.b.const_u32(0xFFFF_FFFF);
            return (all, all);
        }
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let v_wave = self.w64_wave_id();
        let c6 = self.b.const_u32(6);
        let base = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[v_wave, c6]);
        let total_c = self.b.const_u32(total);
        let rem = self.b.emit_res(OP_I_SUB, u32_ty, &[total_c, base]);
        let c0 = self.b.const_u32(0);
        let c1 = self.b.const_u32(1);
        let c32 = self.b.const_u32(32);
        let c64 = self.b.const_u32(64);
        let all = self.b.const_u32(0xFFFF_FFFF);

        let c31 = self.b.const_u32(31);
        let ge32 = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[rem, c32]);
        let lo_by = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[rem, c31]);
        let lo_sh = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[c1, lo_by]);
        let lo_part = self.b.emit_res(OP_I_SUB, u32_ty, &[lo_sh, c1]);
        let lo = self.b.select(u32_ty, ge32, all, lo_part);

        let ge64 = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[rem, c64]);
        let gt32 = self.b.emit_res(OP_U_GREATER_THAN, bool_ty, &[rem, c32]);
        let hi_cnt = self.b.emit_res(OP_I_SUB, u32_ty, &[rem, c32]);
        let hi_by = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[hi_cnt, c31]);
        let hi_sh = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[c1, hi_by]);
        let hi_part = self.b.emit_res(OP_I_SUB, u32_ty, &[hi_sh, c1]);
        let hi_partial = self.b.select(u32_ty, gt32, hi_part, c0);
        let hi = self.b.select(u32_ty, ge64, all, hi_partial);
        (lo, hi)
    }

    pub(super) fn warp_index(&mut self) -> u32 {
        if self.w64.folded {
            let half = self.w64_half_index();
            let wave = self.w64_wave_id();
            let word = self.b.ty_u32();
            let one = self.b.const_u32(1);
            let first = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, word, &[wave, one]);
            return self.b.emit_res(OP_BITWISE_OR, word, &[first, half]);
        }
        if self.opts.nvk_ir() && self.opts.stage == ShaderStage::Compute {
            return self.physical_subgroup();
        }
        let lid = self.load_local_invocation_index();
        let word = self.b.ty_u32();
        let five = self.b.const_u32(5);
        self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, word, &[lid, five])
    }

    pub(super) fn w64_half_index(&mut self) -> u32 {
        if self.w64.folded {
            let half = self.lane_half();
            return self.b.const_u32(half);
        }
        let warp = self.warp_index();
        let word = self.b.ty_u32();
        let one = self.b.const_u32(1);
        self.b.emit_res(OP_BITWISE_AND, word, &[warp, one])
    }

    pub(crate) fn w64_wave_id(&mut self) -> u32 {
        if self.w64.folded {
            if self.opts.nvk_ir() {
                return self.physical_subgroup();
            }
            let index = self.host_invocation_index();
            let word = self.b.ty_u32();
            let five = self.b.const_u32(5);
            return self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, word, &[index, five]);
        }
        let warp = self.warp_index();
        let word = self.b.ty_u32();
        let one = self.b.const_u32(1);
        self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, word, &[warp, one])
    }

    pub(crate) fn w64_lane_id(&mut self) -> u32 {
        let lid = self.load_local_invocation_index();
        let u32_ty = self.b.ty_u32();
        let c63 = self.b.const_u32(63);
        self.b.emit_res(OP_BITWISE_AND, u32_ty, &[lid, c63])
    }

    pub(crate) fn w64_lane_bit_from_mask(&mut self, lo: u32, hi: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let v_lane = self.w64_lane_id();
        let c32 = self.b.const_u32(32);
        let c31 = self.b.const_u32(31);
        let c1 = self.b.const_u32(1);
        let c0 = self.b.const_u32(0);
        let is_hi = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[v_lane, c32]);
        let word = self.b.select(u32_ty, is_hi, hi, lo);
        let bit_idx = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[v_lane, c31]);
        let bit = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[c1, bit_idx]);
        let masked = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[word, bit]);
        self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[masked, c0])
    }

    fn w64_wg_array(&mut self, len: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let arr_ty = self.b.ty_array(u32_ty, len.max(1));
        let ptr_ty = self.b.ty_ptr(SC_WORKGROUP, arr_ty);
        let id = self.b.global_var(ptr_ty, SC_WORKGROUP);
        self.b.add_interface_var(id);
        id
    }

    fn w64_lds_array(&mut self, slot: fn(&mut Wave64Vars) -> &mut Option<u32>, len: u32) -> u32 {
        let existing = *slot(&mut self.w64);
        if let Some(id) = existing {
            return id;
        }
        let id = self.w64_wg_array(len);
        *slot(&mut self.w64) = Some(id);
        id
    }

    fn w64_sync_var(&mut self) -> u32 {
        self.w64_lds_array(|w| &mut w.sync_var, self.w64.plan.max_waves)
    }

    fn w64_scalar_slot_base(&mut self, v_wave: u32, ping: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let c1 = self.b.const_u32(1);
        let w2 = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[v_wave, c1]);
        let pair = self.b.emit_res(OP_I_ADD, u32_ty, &[w2, ping]);
        let stride = self.w64.plan.scalar_stride.max(1);
        debug_assert!(stride.is_power_of_two());
        if stride <= 1 {
            pair
        } else {
            let sh = self.b.const_u32(stride.trailing_zeros());
            self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[pair, sh])
        }
    }

    fn w64_bump(
        &mut self,
        slot: fn(&mut Wave64Vars) -> &mut Option<u32>,
        op: u32,
        by: u32,
    ) -> (u32, u32) {
        let u32_ty = self.b.ty_u32();
        let existing = *slot(&mut self.w64);
        let var = match existing {
            Some(id) => id,
            None => {
                let zero = self.b.const_u32(0);
                let id = self.b.local_var_init(u32_ty, zero);
                *slot(&mut self.w64) = Some(id);
                id
            }
        };
        let cur = self.b.load(u32_ty, var);
        let by = self.b.const_u32(by);
        let next = self.b.emit_res(op, u32_ty, &[cur, by]);
        self.b.store(var, next);
        (cur, next)
    }

    fn w64_next_epoch(&mut self) -> u32 {
        if self.w64.plan.named_pairs() {
            return self.b.const_u32(0);
        }
        self.w64_bump(|w| &mut w.epoch_var, OP_I_ADD, 2).1
    }

    fn w64_advance_ping(&mut self) -> (u32, u32) {
        let (ping, _) = self.w64_bump(|w| &mut w.ping_var, OP_BITWISE_XOR, 1);
        (ping, self.w64_next_epoch())
    }

    fn w64_has_partner(&mut self, v_wave: u32) -> u32 {
        if self.w64.plan.always_has_partner {
            return self.b.const_bool(true);
        }
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let c6 = self.b.const_u32(6);
        let c32 = self.b.const_u32(32);
        let base = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[v_wave, c6]);
        let partner = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[base, c32]);
        let total = self.b.const_u32(self.w64.plan.total_threads);
        self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[partner, total])
    }

    pub(super) fn nvk_pair_fence(&mut self) {
        let ty = self.b.ty_void();
        self.b.emit_res(OP_NVK_PAIR_FENCE, ty, &[]);
    }

    fn w64_pair_sync(&mut self, v_wave: u32, target_epoch: u32) {
        let how = if self.w64.plan.named_pairs() {
            "named"
        } else if self.w64.plan.max_waves <= 1 || !self.w64.plan.needs_sync {
            "group"
        } else {
            "spin"
        };
        uniform_w64_census(|c| c.meetings.push((self.at, how)));
        self.halves_met = true;
        if self.w64.plan.named_pairs() {
            self.nvk_pair_fence();
            return;
        }
        // Single-wave workgroups and uniform prologue calls under `coop_barrier` (e.g.
        // `init_exec` before `lower_coop_state_machine` when `needs_sync == false`) synchronize
        // directly via a workgroup-uniform barrier without allocating `sync_var`.
        if self.w64.plan.max_waves <= 1 || !self.w64.plan.needs_sync {
            self.workgroup_barrier();
            self.invalidate_cache();
            return;
        }
        let void_ty = self.b.ty_void();
        let fn_id = self.get_or_emit_w64_pair_sync_fn();
        self.b.func_call(void_ty, fn_id, &[v_wave, target_epoch]);
    }

    fn get_or_emit_w64_pair_sync_fn(&mut self) -> u32 {
        if let Some(fn_id) = self.w64_pair_sync_fn {
            return fn_id;
        }
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        let void_ty = self.b.ty_void();
        let u32_ty = self.b.ty_u32();
        let i32_ty = self.b.ty_i32();
        let bool_ty = self.b.ty_bool();

        let saved_cache = std::mem::take(&mut self.cache);
        let (state, p) = self.b.begin_helper_function(
            "w64 pair sync",
            void_ty,
            &[u32_ty, u32_ty],
            FUNC_CONTROL_NONE,
        );
        let (v_wave, target_epoch) = (p[0], p[1]);

        let wg = self.b.const_u32(SCOPE_WORKGROUP);
        let sub = self.b.const_u32(SCOPE_SUBGROUP);
        let sem_ar = self
            .b
            .const_u32(MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_WORKGROUP_MEMORY);
        let sem_rel = self.b.const_u32(MEM_SEM_RELEASE | MEM_SEM_WORKGROUP_MEMORY);
        let sem_acq = self.b.const_u32(MEM_SEM_ACQUIRE | MEM_SEM_WORKGROUP_MEMORY);
        let c1 = self.b.const_u32(1);
        let zero_i = self.b.const_i32(0);

        self.b.emit(OP_CONTROL_BARRIER, &[sub, sub, sem_ar]);

        let elected = self.b.emit_res(OP_GROUP_NON_UNIFORM_ELECT, bool_ty, &[sub]);
        let do_sync = if self.w64.plan.always_has_partner {
            elected
        } else {
            let hp = self.w64_has_partner(v_wave);
            self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[elected, hp])
        };

        let merge_lbl = self.w64_open(do_sync);
        let sync_var = self.w64_sync_var();
        let ptr_ty = self.b.ty_ptr(SC_WORKGROUP, u32_ty);
        let sync_ptr = self.b.access_chain(ptr_ty, sync_var, &[v_wave]);
        let _old = self
            .b
            .emit_res(OP_ATOMIC_I_ADD, u32_ty, &[sync_ptr, wg, sem_rel, c1]);

        let c0 = self.b.const_u32(0);
        // Bounded safety spin cap (~4M iterations) prevents permanent GPU hangs
        // (`Xid 109 CTX SWITCH TIMEOUT`) if a pathological shader ever diverges
        // between half-warps despite static Wave64 uniformity.
        let spin_limit = self.b.const_u32(1 << 22);
        let spins_var = self.b.temp_var(u32_ty, c0);

        let spin_hdr = self.b.alloc_id();
        let spin_body = self.b.alloc_id();
        let spin_cont = self.b.alloc_id();
        let spin_merge = self.b.alloc_id();
        self.b.branch(spin_hdr);

        self.b.label(spin_hdr);
        let cur = self
            .b
            .emit_res(OP_ATOMIC_OR, u32_ty, &[sync_ptr, wg, sem_acq, c0]);
        let diff = self.b.emit_res(OP_I_SUB, u32_ty, &[cur, target_epoch]);
        let diff_i = self.b.bitcast(i32_ty, diff);
        let behind = self.b.emit_res(OP_S_LESS_THAN, bool_ty, &[diff_i, zero_i]);
        let spins = self.b.load(u32_ty, spins_var);
        let under_cap = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[spins, spin_limit]);
        let wait = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[behind, under_cap]);
        self.b.loop_merge(spin_merge, spin_cont);
        self.b.branch_cond(wait, spin_body, spin_merge);

        self.b.label(spin_body);
        let next_spins = self.b.emit_res(OP_I_ADD, u32_ty, &[spins, c1]);
        self.b.store(spins_var, next_spins);
        self.b.branch(spin_cont);

        self.b.label(spin_cont);
        self.b.branch(spin_hdr);

        self.b.label(spin_merge);
        self.w64_close(merge_lbl);
        self.b.emit(OP_CONTROL_BARRIER, &[sub, sub, sem_ar]);
        self.b.ret();

        let fn_id = self.b.end_helper_function(state);
        self.b.name(fn_id, "w64_pair_sync");
        self.invalidate_cache();
        self.cache = saved_cache;
        self.w64_pair_sync_fn = Some(fn_id);
        fn_id
    }

    /// Must be called at wave-uniform control flow (never inside `in_region` / `emit_guarded`)
    /// and before computing any SSA values that would live across a cooperative yield.
    pub(crate) fn w64_lds_sync(&mut self) {
        debug_assert!(!self.in_region, "w64_lds_sync called inside divergent EXEC region");
        self.w64_lds_written = false;
        self.w64_lds_read = false;
        if self.w64_yield_splits_blocks() {
            self.coop_sync_vals(&[]);
        } else if self.w64.plan.max_waves <= 1 {
            uniform_w64_census(|c| c.meetings.push((self.at, "group")));
            self.halves_met = true;
            self.workgroup_barrier();
            self.invalidate_cache();
        } else {
            let v_wave = self.w64_wave_id();
            let target_epoch = self.w64_next_epoch();
            self.w64_pair_sync(v_wave, target_epoch);
        }
    }

    pub(crate) fn w64_ballot(&mut self, eff_bool: u32) -> (u32, u32) {
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_BALLOT);
        let u32_ty = self.b.ty_u32();
        let uvec4_ty = self.b.ty_uvec4();
        let sub = self.b.const_u32(SCOPE_SUBGROUP);
        let hw_ballot = self
            .b
            .emit_res(OP_GROUP_NON_UNIFORM_BALLOT, uvec4_ty, &[sub, eff_bool]);
        let hw_lo = self.b.composite_extract(u32_ty, hw_ballot, 0);
        let c0 = self.b.const_u32(0);
        self.exchange_words(hw_lo, c0, self.b.project_masks && !self.w64_yield_splits_blocks())
    }

    pub(crate) fn w64_exchange_halves(&mut self, word: u32, absent: u32) -> (u32, u32) {
        self.exchange_words(word, absent, false)
    }

    fn exchange_words(&mut self, word: u32, absent: u32, local_ballot: bool) -> (u32, u32) {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let sub = self.b.const_u32(SCOPE_SUBGROUP);
        let v_wave = self.w64_wave_id();
        let c1 = self.b.const_u32(1);
        let c2 = self.b.const_u32(2);
        let is_hi = self.w64_half_index();

        let (ping, target_epoch) = self.w64_advance_ping();
        // base = v_wave * 4 + ping * 2
        let w4 = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[v_wave, c2]);
        let p2 = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[ping, c1]);
        let base = self.b.emit_res(OP_I_ADD, u32_ty, &[w4, p2]);
        let my_slot = self.b.emit_res(OP_I_ADD, u32_ty, &[base, is_hi]);

        let ballot_var = self.w64_lds_array(|w| &mut w.ballot_var, self.w64.plan.max_waves * 4);
        let ptr_ty = self.b.ty_ptr(SC_WORKGROUP, u32_ty);

        let elected = self.b.emit_res(OP_GROUP_NON_UNIFORM_ELECT, bool_ty, &[sub]);
        self.w64_when(elected, |ctx| {
            let p_mine = ctx.b.access_chain(ptr_ty, ballot_var, &[my_slot]);
            ctx.b.store_workgroup(p_mine, word);
            ctx.w64_without_partner(v_wave, |ctx| {
                let hi_slot = ctx.b.emit_res(OP_I_ADD, u32_ty, &[base, c1]);
                let p_hi = ctx.b.access_chain(ptr_ty, ballot_var, &[hi_slot]);
                ctx.b.store_workgroup(p_hi, absent);
            });
        });

        let base = self.w64_sync_keep(v_wave, target_epoch, &[base])[0];
        if local_ballot {
            let other = self.b.emit_res(OP_BITWISE_XOR, u32_ty, &[my_slot, c1]);
            let ptr = self.b.access_chain(ptr_ty, ballot_var, &[other]);
            let peer = self.b.load_workgroup(u32_ty, ptr);
            let upper = self.w64_upper_half(absent);
            return (self.b.select(u32_ty, upper, peer, word), self.b.select(u32_ty, upper, word, peer));
        }

        let p0 = self.b.access_chain(ptr_ty, ballot_var, &[base]);
        let hi_idx = self.b.emit_res(OP_I_ADD, u32_ty, &[base, c1]);
        let p1 = self.b.access_chain(ptr_ty, ballot_var, &[hi_idx]);
        let lo = self.b.load_workgroup(u32_ty, p0);
        let hi = self.b.load_workgroup(u32_ty, p1);
        (lo, hi)
    }

    pub(crate) fn w64_first_active_lane(&mut self, lo: u32, hi: u32) -> (u32, u32) {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let c0 = self.b.const_u32(0);
        let c32 = self.b.const_u32(32);
        let lo_nz = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[lo, c0]);
        let hi_nz = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[hi, c0]);
        let any = self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[lo_nz, hi_nz]);
        let lo_lsb = self.b.glsl(u32_ty, GLSL_FIND_I_LSB, &[lo]);
        let hi_lsb_raw = self.b.glsl(u32_ty, GLSL_FIND_I_LSB, &[hi]);
        let hi_lsb = self.b.emit_res(OP_I_ADD, u32_ty, &[hi_lsb_raw, c32]);
        let hi_or_0 = self.b.select(u32_ty, hi_nz, hi_lsb, c0);
        let first = self.b.select(u32_ty, lo_nz, lo_lsb, hi_or_0);
        (first, any)
    }

    pub(crate) fn w64_readfirstlane_uniform(&mut self, src0: u32) -> u32 {
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_BALLOT);
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let c0 = self.b.const_u32(0);
        let is_hi = self.w64_upper_half(c0);
        let exec_lo = self.read_sgpr(126);
        let exec_hi = self.read_sgpr(127);
        let my_exec = self.b.select(u32_ty, is_hi, exec_hi, exec_lo);
        let has_any = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[my_exec, c0]);
        let lsb = self.b.glsl(u32_ty, GLSL_FIND_I_LSB, &[my_exec]);
        let lane = self.b.select(u32_ty, has_any, lsb, c0);
        let scope = self.b.const_u32(SCOPE_SUBGROUP);
        self.b
            .emit_res(OP_GROUP_NON_UNIFORM_BROADCAST, u32_ty, &[scope, src0, lane])
    }

    /// Batched cross-half `v_readfirstlane_b32`: readfirstlanes under the same `EXEC` mask share
    /// one `w64_first_active_lane`, one `if (v_lane == first_lane)` branch, and one `w64_pair_sync`.
    pub(crate) fn w64_readfirstlane_batch(&mut self, srcs: &[u32]) -> Vec<u32> {
        debug_assert!(!srcs.is_empty() && srcs.len() <= self.w64.plan.scalar_stride.max(1) as usize);
        self.w64_first_lane_slots(false, |_| srcs.to_vec())
    }

    pub(crate) fn w64_readfirstlane(&mut self, src0: u32) -> u32 {
        self.w64_first_lane_slots(false, |_| vec![src0])[0]
    }

    pub(crate) fn w64_ds_append_consume(&mut self, atomic_op: u32, at: u32, lanes: u32) -> u32 {
        self.w64_first_lane_slots(true, |ctx| {
            ctx.invalidate_cache();
            let u32_ty = ctx.b.ty_u32();
            let wg = ctx.b.const_u32(SCOPE_WORKGROUP);
            let sem = ctx.b.const_u32(MEM_SEM_NONE);
            vec![ctx.lds_access(at, |ctx, lds_ptr| {
                ctx.b
                    .emit_res(atomic_op, u32_ty, &[lds_ptr, wg, sem, lanes])
            })]
        })[0]
    }

    fn w64_first_lane_slots(
        &mut self,
        atomic: bool,
        write: impl FnOnce(&mut Self) -> Vec<u32>,
    ) -> Vec<u32> {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let lo = self.read_sgpr(126);
        let hi = self.read_sgpr(127);
        let (first_lane, any) = self.w64_first_active_lane(lo, hi);
        let v_lane = self.w64_lane_id();
        let v_wave = self.w64_wave_id();
        let (ping, target_epoch) = self.w64_advance_ping();
        let base = self.w64_scalar_slot_base(v_wave, ping);
        let len = self.w64.plan.max_waves * 2 * self.w64.plan.scalar_stride.max(1);
        let scalar_var = self.w64_lds_array(|w| &mut w.scalar_var, len);
        let ptr_ty = self.b.ty_ptr(SC_WORKGROUP, u32_ty);

        let mut is_first = self.b.emit_res(OP_I_EQUAL, bool_ty, &[v_lane, first_lane]);
        if atomic {
            is_first = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[any, is_first]);
        }
        let vals = self.w64_when(is_first, |ctx| {
            let vals = write(ctx);
            for (j, &v) in vals.iter().enumerate() {
                let idx = ctx.w64_offset(base, j as u32);
                let p = ctx.b.access_chain(ptr_ty, scalar_var, &[idx]);
                ctx.b.store_workgroup(p, v);
            }
            vals
        });
        if atomic {
            self.invalidate_cache();
        }

        let base = self.w64_sync_keep(v_wave, target_epoch, &[base])[0];
        (0..vals.len())
            .map(|j| {
                let idx = self.w64_offset(base, j as u32);
                let p = self.b.access_chain(ptr_ty, scalar_var, &[idx]);
                self.b.load_workgroup(u32_ty, p)
            })
            .collect()
    }

    fn w64_offset(&mut self, base: u32, k: u32) -> u32 {
        if k == 0 {
            return base;
        }
        let u32_ty = self.b.ty_u32();
        let kc = self.b.const_u32(k);
        self.b.emit_res(OP_I_ADD, u32_ty, &[base, kc])
    }

    pub(crate) fn w64_shuffle(&mut self, val: u32, target_lane: u32) -> (u32, u32) {
        let u32_ty = self.b.ty_u32();
        let c0 = self.b.const_u32(0);
        let c6 = self.b.const_u32(6);
        let c7 = self.b.const_u32(7);
        let c32 = self.b.const_u32(32);
        let c63 = self.b.const_u32(63);
        let v_wave = self.w64_wave_id();
        let v_lane = self.w64_lane_id();
        let (ping, target_epoch) = self.w64_advance_ping();
        // base = v_wave * 128 + ping * 64
        let w128 = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[v_wave, c7]);
        let p64 = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[ping, c6]);
        let base = self.b.emit_res(OP_I_ADD, u32_ty, &[w128, p64]);
        let xfer_var = self.w64_lds_array(|w| &mut w.xfer_var, self.w64.plan.max_waves * 128);
        let ptr_ty = self.b.ty_ptr(SC_WORKGROUP, u32_ty);

        let w_idx = self.b.emit_res(OP_I_ADD, u32_ty, &[base, v_lane]);
        let w_ptr = self.b.access_chain(ptr_ty, xfer_var, &[w_idx]);
        self.b.store_workgroup(w_ptr, val);
        self.w64_without_partner(v_wave, |ctx| {
            let hi_lane = ctx.b.emit_res(OP_I_ADD, u32_ty, &[v_lane, c32]);
            let z_idx = ctx.b.emit_res(OP_I_ADD, u32_ty, &[base, hi_lane]);
            let z_ptr = ctx.b.access_chain(ptr_ty, xfer_var, &[z_idx]);
            ctx.b.store_workgroup(z_ptr, c0);
        });

        let kept = self.w64_sync_keep(v_wave, target_epoch, &[base, target_lane]);
        let (base, target_lane) = (kept[0], kept[1]);

        let clamped_lane = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[target_lane, c63]);
        let r_idx = self.b.emit_res(OP_I_ADD, u32_ty, &[base, clamped_lane]);
        let r_ptr = self.b.access_chain(ptr_ty, xfer_var, &[r_idx]);
        (self.b.load_workgroup(u32_ty, r_ptr), clamped_lane)
    }

    fn w64_without_partner(&mut self, v_wave: u32, fill: impl FnOnce(&mut Self)) {
        if self.w64.plan.always_has_partner {
            return;
        }
        let hp = self.w64_has_partner(v_wave);
        let fill_lbl = self.b.alloc_id();
        let merge_lbl = self.b.alloc_id();
        self.b.selection_merge(merge_lbl);
        self.b.branch_cond(hp, merge_lbl, fill_lbl);
        self.b.label(fill_lbl);
        fill(self);
        self.w64_close(merge_lbl);
    }

    fn w64_sync_keep(&mut self, v_wave: u32, target_epoch: u32, vals: &[u32]) -> Vec<u32> {
        if self.w64_yield_splits_blocks() {
            return self.coop_sync_vals(vals);
        }
        self.w64_pair_sync(v_wave, target_epoch);
        vals.to_vec()
    }

    fn coop_sync_vals(&mut self, vals: &[u32]) -> Vec<u32> {
        if self.w64_hoist.is_some() {
            return self.w64_hoist_yield(vals);
        }
        let u32_ty = self.b.ty_u32();
        let tmps = self.w64.coop.as_ref().expect("coop_sync_vals").tmp_vars;
        debug_assert!(vals.len() <= tmps.len());
        for (&v, &t) in vals.iter().zip(tmps.iter()) {
            self.b.store(t, v);
        }
        self.coop_yield(false);
        tmps[..vals.len()]
            .iter()
            .map(|&t| self.b.load(u32_ty, t))
            .collect()
    }

    pub(crate) fn coop_yield(&mut self, wait_barrier: bool) {
        assert_eq!(
            self.coop_inline_depth, 0,
            "coop_yield called inside an inline yield-free region"
        );
        self.close_fused_group();
        debug_assert!(
            !self.in_region,
            "coop_yield called inside a divergent lane region"
        );
        uniform_w64_census(|c| c.meetings.push((self.at, if wait_barrier { "yield for a barrier" } else { "yield" })));
        self.halves_met |= !wait_barrier;
        let coop = self.w64.coop.as_mut().expect("coop_yield requires coop_mode");
        let cont_pc = coop.next_pc;
        coop.next_pc += 1;
        let cont_lbl = self.b.alloc_id();
        coop.cases.push((cont_pc, cont_lbl));
        let pc_var = coop.pc_var;
        let state_var = coop.state_var;
        let yield_var = coop.yield_var;
        let switch_merge = coop.switch_merge;

        let pc_c = self.b.const_u32(cont_pc);
        let c_true = self.b.const_bool(true);
        self.b.store(pc_var, pc_c);
        self.b.store(yield_var, c_true);
        if wait_barrier {
            let c1 = self.b.const_u32(1);
            self.b.store(state_var, c1);
        }
        self.b.branch(switch_merge);

        self.b.label(cont_lbl);
        self.invalidate_cache();
    }

    fn coop_reserve_pc(&mut self) -> u32 {
        let coop = self.w64.coop.as_mut().expect("coop active");
        let pc = coop.next_pc;
        coop.next_pc += 1;
        pc
    }

    fn coop_begin_case(&mut self, pc: u32) {
        let lbl = self.b.alloc_id();
        self.w64
            .coop
            .as_mut()
            .expect("coop active")
            .cases
            .push((pc, lbl));
        self.b.label(lbl);
        self.invalidate_cache();
    }

    fn coop_goto(&mut self, pc: u32) {
        let coop = self.w64.coop.as_ref().expect("coop active");
        let (pc_var, switch_merge) = (coop.pc_var, coop.switch_merge);
        self.b.store(pc_var, pc);
        self.b.branch(switch_merge);
    }

    fn coop_jump_pc(&mut self, pc: u32) {
        let pc_c = self.b.const_u32(pc);
        self.coop_goto(pc_c);
    }

    fn coop_branch(&mut self, cond: u32, taken: u32, not_taken: u32) {
        let u32_ty = self.b.ty_u32();
        let tc = self.b.const_u32(taken);
        let fc = self.b.const_u32(not_taken);
        let next = self.b.select(u32_ty, cond, tc, fc);
        self.coop_goto(next);
    }

    fn coop_finish_warp(&mut self) {
        let (pc_var, state_var, yield_var, switch_merge) = {
            let coop = self.w64.coop.as_ref().expect("coop active");
            (coop.pc_var, coop.state_var, coop.yield_var, coop.switch_merge)
        };
        let end_pc = self.b.const_u32(u32::MAX);
        let c2 = self.b.const_u32(2);
        let c_true = self.b.const_bool(true);
        self.b.store(pc_var, end_pc);
        self.b.store(state_var, c2);
        self.b.store(yield_var, c_true);
        self.b.branch(switch_merge);
    }

    fn coop_inline(
        &mut self,
        items: &[Region],
        half: Option<&LocalHalfMeta>,
    ) -> Result<bool, SpirvError> {
        self.coop_inline_depth += 1;
        let res = self.lower_w64_run(items, half);
        self.coop_inline_depth -= 1;
        res
    }

    fn lower_coop_region(
        &mut self,
        region: &Region,
        walk: HalfWalk<'_>,
        cont_live: Option<Continuation<'_>>,
        coop_loops: &mut Vec<(u32, u32, bool)>,
    ) -> Result<bool, SpirvError> {
        let single = std::slice::from_ref(region);
        if region_is_coop_inlineable(region, walk.yields, 0) {
            return self.coop_inline(single, None);
        }
        if !matches!(region, Region::Seq(_))
            && let Some((_, half)) = self.w64_half_run(walk, single, cont_live, false)
        {
            return self.coop_inline(single, Some(&half));
        }
        match region {
            Region::Block(b) => {
                self.lower_block_body(&self.cfg.blocks[*b])?;
                Ok(false)
            }
            Region::End(b) => {
                self.lower_block_body(&self.cfg.blocks[*b])?;
                self.coop_finish_warp();
                Ok(true)
            }
            Region::Return => {
                self.coop_finish_warp();
                Ok(true)
            }
            Region::Seq(items) => {
                let mut i = 0usize;
                while i < items.len() {
                    if let Some((len, half)) =
                        self.w64_half_run(walk, &items[i..], cont_live, false)
                    {
                        if self.coop_inline(&items[i..i + len], Some(&half))? {
                            return Ok(true);
                        }
                        i += len;
                        continue;
                    }
                    let next_live = walk.after(&items[i + 1..], cont_live);
                    if self.lower_coop_region(&items[i], walk, next_live, coop_loops)? {
                        return Ok(true);
                    }
                    i += 1;
                }
                Ok(false)
            }
            Region::If {
                header,
                cond_op,
                then_body,
                else_body,
            } => {
                self.lower_block_body(&self.cfg.blocks[*header])?;
                let cond = self.eval_branch_cond(cond_op);
                let then_pc = self.coop_reserve_pc();
                let merge_pc = self.coop_reserve_pc();
                let else_pc = else_body.as_ref().map(|_| self.coop_reserve_pc());
                self.coop_branch(cond, then_pc, else_pc.unwrap_or(merge_pc));
                let arms: Vec<(u32, &Region)> = std::iter::once((then_pc, &**then_body))
                    .chain(else_pc.zip(else_body.as_deref()))
                    .collect();
                self.lower_coop_arms(
                    &arms,
                    merge_pc,
                    else_pc.is_some(),
                    walk,
                    cont_live,
                    coop_loops,
                )
            }
            Region::Loop(body) => {
                let hdr_pc = self.coop_reserve_pc();
                let merge_pc = self.coop_reserve_pc();
                self.coop_jump_pc(hdr_pc);
                self.coop_begin_case(hdr_pc);
                coop_loops.push((merge_pc, hdr_pc, false));
                if !self.lower_coop_region(body, walk, walk.at(body), coop_loops)? {
                    self.coop_jump_pc(hdr_pc);
                }
                let (_, _, broke) = coop_loops.pop().unwrap_or((merge_pc, hdr_pc, true));
                if broke {
                    self.coop_begin_case(merge_pc);
                    Ok(false)
                } else {
                    Ok(true)
                }
            }
            Region::Break => {
                let top = coop_loops
                    .last_mut()
                    .ok_or_else(|| SpirvError::Lowering("coop break outside loop".into()))?;
                top.2 = true;
                let merge_pc = top.0;
                self.coop_jump_pc(merge_pc);
                Ok(true)
            }
            Region::Continue => {
                let hdr_pc = coop_loops
                    .last()
                    .ok_or_else(|| SpirvError::Lowering("coop continue outside loop".into()))?
                    .1;
                self.coop_jump_pc(hdr_pc);
                Ok(true)
            }
            Region::Exit(i) => {
                let var = self.exit_var();
                let v = self.b.const_u32(*i);
                self.b.store(var, v);
                let top = coop_loops
                    .last_mut()
                    .ok_or_else(|| SpirvError::Lowering("coop exit outside loop".into()))?;
                top.2 = true;
                let merge_pc = top.0;
                self.coop_jump_pc(merge_pc);
                Ok(true)
            }
            Region::Dispatch(arms) => {
                if arms.len() <= 1 {
                    return match arms.first() {
                        None => Ok(false),
                        Some(arm) => self.lower_coop_region(arm, walk, cont_live, coop_loops),
                    };
                }
                let var = self.exit_var();
                let u32_ty = self.b.ty_u32();
                let bool_ty = self.b.ty_bool();
                let sel = self.b.load(u32_ty, var);
                let arm_pcs: Vec<u32> = (0..arms.len()).map(|_| self.coop_reserve_pc()).collect();
                let merge_pc = self.coop_reserve_pc();
                let mut next = self.b.const_u32(*arm_pcs.last().unwrap());
                for (i, &pc) in arm_pcs.iter().enumerate().rev().skip(1) {
                    let k = self.b.const_u32(i as u32);
                    let eq = self.b.emit_res(OP_I_EQUAL, bool_ty, &[sel, k]);
                    let pc_c = self.b.const_u32(pc);
                    next = self.b.select(u32_ty, eq, pc_c, next);
                }
                self.coop_goto(next);
                let arms: Vec<(u32, &Region)> = arm_pcs.into_iter().zip(arms).collect();
                self.lower_coop_arms(&arms, merge_pc, true, walk, cont_live, coop_loops)
            }
        }
    }

    fn lower_coop_arms(
        &mut self,
        arms: &[(u32, &Region)],
        merge_pc: u32,
        exhaustive: bool,
        walk: HalfWalk<'_>,
        cont_live: Option<Continuation<'_>>,
        coop_loops: &mut Vec<(u32, u32, bool)>,
    ) -> Result<bool, SpirvError> {
        let mut all_ended = exhaustive;
        for &(pc, arm) in arms {
            self.coop_begin_case(pc);
            if !self.lower_coop_region(arm, walk, cont_live, coop_loops)? {
                all_ended = false;
                self.coop_jump_pc(merge_pc);
            }
        }
        if !all_ended {
            self.coop_begin_case(merge_pc);
        }
        Ok(all_ended)
    }

    /// With `maxPreferredMeshWorkGroupInvocations == 32`, multi-subgroup Mesh/Task workgroups run their subgroups serially between
    /// workgroup barriers: spin-waiting between warps deadlocks and non-uniform `OpControlBarrier(Workgroup)` is miscompiled.
    pub(crate) fn lower_coop_state_machine(&mut self) -> Result<(), SpirvError> {
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let ptr_wg_u32 = self.b.ty_ptr(SC_WORKGROUP, u32_ty);
        let c0 = self.b.const_u32(0);
        let c1 = self.b.const_u32(1);
        let c2 = self.b.const_u32(2);
        let c3 = self.b.const_u32(3);
        let c4 = self.b.const_u32(4);
        let c5 = self.b.const_u32(5);
        let end_pc = self.b.const_u32(u32::MAX);
        let wg = self.b.const_u32(SCOPE_WORKGROUP);
        let sub = self.b.const_u32(SCOPE_SUBGROUP);
        let sem_ar = self
            .b
            .const_u32(MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_WORKGROUP_MEMORY);
        let sem_rel = self.b.const_u32(MEM_SEM_RELEASE | MEM_SEM_WORKGROUP_MEMORY);

        // Non-NGG Mesh shaders may issue `s_sendmsg(GS_ALLOC_REQ)` from a single wave inside the
        // switch. Emit `OpSetMeshOutputsEXT` uniformly at entry and default-cull all primitives so
        // only primitives actually exported by `exp prim` are rasterized.
        self.init_mesh_outputs_uniform();

        // 3-slot LDS status ring (`24` bytes = 6 u32s): for each slot `s in 0..3`,
        // `coop_mask_var[2*s]` holds the 32-bit `alive` warp mask and `coop_mask_var[2*s + 1]`
        // holds the 32-bit `at_barrier` warp mask. Slot `cur` is read-only, `nxt` is atomic-OR
        // written, and `clr` is zeroed by lane 0.
        let coop_mask_var = self.w64_wg_array(6);
        let c_false = self.b.const_bool(false);
        let c_true = self.b.const_bool(true);
        let pc_var = self.b.local_var_init(u32_ty, c0);
        let state_var = self.b.local_var_init(u32_ty, c0); // 0=READY, 1=BARRIER, 2=DONE
        let yield_var = self.b.local_var_init(bool_ty, c_false);
        let step_var = self.b.local_var_init(u32_ty, c0);
        let tmp_vars = [
            self.b.local_var_init(u32_ty, c0),
            self.b.local_var_init(u32_ty, c0),
            self.b.local_var_init(u32_ty, c0),
            self.b.local_var_init(u32_ty, c0),
        ];
        self.pc_var = Some(pc_var);

        let num_warps = self.w64.plan.num_warps.clamp(1, 32);
        let all_alive_val = if num_warps >= 32 {
            u32::MAX
        } else {
            (1u32 << num_warps) - 1
        };
        let all_alive_c = self.b.const_u32(all_alive_val);
        let lid_entry = self.host_invocation_index();
        let is_lane0 = self.b.emit_res(OP_I_EQUAL, bool_ty, &[lid_entry, c0]);
        let init_merge = self.w64_open(is_lane0);
        let slots: Vec<u32> = [c0, c1, c2, c3, c4, c5]
            .iter()
            .map(|&k| self.b.access_chain(ptr_wg_u32, coop_mask_var, &[k]))
            .collect();
        for (k, p) in slots.into_iter().enumerate() {
            self.b
                .store_workgroup(p, if k == 0 { all_alive_c } else { c0 });
        }
        self.w64_close(init_merge);
        self.b.emit(OP_CONTROL_BARRIER, &[wg, wg, sem_ar]);
        self.invalidate_cache();

        let loop_hdr = self.b.alloc_id();
        let loop_body = self.b.alloc_id();
        let loop_cont = self.b.alloc_id();
        let loop_merge = self.b.alloc_id();
        self.b.branch(loop_hdr);

        self.b.label(loop_hdr);
        self.invalidate_cache();
        let cur_step = self.b.load(u32_ty, step_var);
        let cur_base = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[cur_step, c1]);
        let cur_alive_ptr = self.b.access_chain(ptr_wg_u32, coop_mask_var, &[cur_base]);
        let alive = self.b.load_workgroup(u32_ty, cur_alive_ptr);
        let keep = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[alive, c0]);
        self.b.loop_merge(loop_merge, loop_cont);
        self.b.branch_cond(keep, loop_body, loop_merge);

        self.b.label(loop_body);
        let cur_bar_idx = self.b.emit_res(OP_I_ADD, u32_ty, &[cur_base, c1]);
        let cur_bar_ptr = self.b.access_chain(ptr_wg_u32, coop_mask_var, &[cur_bar_idx]);
        let at_bar = self.b.load_workgroup(u32_ty, cur_bar_ptr);
        let all_at_bar = self.b.emit_res(OP_I_EQUAL, bool_ty, &[at_bar, alive]);
        let st_in = self.b.load(u32_ty, state_var);
        let is_bar = self.b.emit_res(OP_I_EQUAL, bool_ty, &[st_in, c1]);
        let release = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[is_bar, all_at_bar]);
        let st_run = self.b.select(u32_ty, release, c0, st_in);
        self.b.store(state_var, st_run);
        let can_run = self.b.emit_res(OP_I_EQUAL, bool_ty, &[st_run, c0]);

        let run_merge = self.w64_open(can_run);
        self.invalidate_cache();
        self.b.store(yield_var, c_false);
        let inner_hdr = self.b.alloc_id();
        let inner_body = self.b.alloc_id();
        let inner_cont = self.b.alloc_id();
        let inner_merge = self.b.alloc_id();
        self.b.branch(inner_hdr);

        self.b.label(inner_hdr);
        self.invalidate_cache();
        let yielded = self.b.load(bool_ty, yield_var);
        let not_yielded = self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[yielded]);
        let st_inner = self.b.load(u32_ty, state_var);
        let is_ready = self.b.emit_res(OP_I_EQUAL, bool_ty, &[st_inner, c0]);
        let inner_keep = self
            .b
            .emit_res(OP_LOGICAL_AND, bool_ty, &[not_yielded, is_ready]);
        self.b.loop_merge(inner_merge, inner_cont);
        self.b.branch_cond(inner_keep, inner_body, inner_merge);

        self.b.label(inner_body);
        self.invalidate_cache();
        self.end_spent_machine(pc_var, end_pc);
        let cur_pc = self.b.load(u32_ty, pc_var);
        let switch_merge = self.b.alloc_id();
        let default_lbl = self.b.alloc_id();
        self.b.selection_merge(switch_merge);

        let prefix = self.b.take_body();
        let n_blocks = self.cfg.blocks.len();
        let structured = self.cfg.structure().ok();
        self.w64.coop = Some(CoopState {
            pc_var,
            state_var,
            yield_var,
            switch_merge,
            next_pc: if structured.is_some() { 1 } else { n_blocks as u32 },
            cases: Vec::with_capacity(if structured.is_some() { 16 } else { n_blocks * 2 }),
            tmp_vars,
        });

        if let Some(root_region) = structured {
            let block_yields = self.w64_block_yields();
            let local_meta = (self.w64.active() && !self.w64.folded && self.harness.is_none())
                .then(|| CoopLocalMeta::new(self.cfg, self.w64.plan, &self.lane_regs));
            let walk = HalfWalk {
                yields: &block_yields,
                meta: local_meta.as_ref(),
            };
            let root_live = local_meta.as_ref().map(CoopLocalMeta::on_return);
            self.coop_begin_case(0);
            if !self.lower_coop_region(&root_region, walk, root_live, &mut Vec::new())? {
                self.coop_finish_warp();
            }
        } else {
            for blk_idx in 0..n_blocks {
                self.coop_begin_case(blk_idx as u32);
                self.lower_block_body(&self.cfg.blocks[blk_idx])?;
                match &self.cfg.blocks[blk_idx].term {
                    Terminator::Jump(target) => self.coop_jump_pc(*target as u32),
                    Terminator::Branch {
                        cond_op,
                        taken,
                        not_taken,
                    } => {
                        let cond = self.eval_branch_cond(cond_op);
                        self.coop_branch(cond, *taken as u32, *not_taken as u32);
                    }
                    Terminator::Call {
                        dst_sgpr,
                        target,
                        ret_block,
                    } => {
                        let ret_c = self.b.const_u32(*ret_block as u32);
                        self.write_sgpr(*dst_sgpr, ret_c);
                        self.write_sgpr(dst_sgpr.saturating_add(1), c0);
                        self.coop_jump_pc(*target as u32);
                    }
                    Terminator::IndirectJump { src_sgpr } => {
                        let dst = self.read_sgpr(*src_sgpr);
                        self.coop_goto(dst);
                    }
                    Terminator::End => self.coop_finish_warp(),
                }
            }
        }

        let coop = self.w64.coop.take().expect("coop active");
        let cases_body = self.b.take_body();
        self.b.put_body(prefix);
        self.b.switch(cur_pc, default_lbl, &coop.cases);
        self.b.append_body(&cases_body);

        self.b.label(default_lbl);
        self.b.store(pc_var, end_pc);
        self.b.store(state_var, c2);
        self.b.store(yield_var, c_true);
        self.b.branch(switch_merge);

        self.b.label(switch_merge);
        self.b.branch(inner_cont);

        self.b.label(inner_cont);
        self.b.branch(inner_hdr);

        self.b.label(inner_merge);
        self.w64_close(run_merge);
        self.invalidate_cache();
        let step_now = self.b.load(u32_ty, step_var);
        let step_p1 = self.b.emit_res(OP_I_ADD, u32_ty, &[step_now, c1]);
        let step_is2 = self.b.emit_res(OP_I_EQUAL, bool_ty, &[step_now, c2]);
        let nxt = self.b.select(u32_ty, step_is2, c0, step_p1);
        let nxt_p1 = self.b.emit_res(OP_I_ADD, u32_ty, &[nxt, c1]);
        let nxt_is2 = self.b.emit_res(OP_I_EQUAL, bool_ty, &[nxt, c2]);
        let clr = self.b.select(u32_ty, nxt_is2, c0, nxt_p1);

        let st_after = self.b.load(u32_ty, state_var);
        let not_done = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[st_after, c2]);
        let elected = self.b.emit_res(OP_GROUP_NON_UNIFORM_ELECT, bool_ty, &[sub]);
        let do_rep = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[elected, not_done]);
        let rep_merge = self.w64_open(do_rep);
        let lid_rep = self.host_invocation_index();
        let wid = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[lid_rep, c5]);
        let warp_bit = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[c1, wid]);
        let nxt_base = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[nxt, c1]);
        let nxt_alive_ptr = self.b.access_chain(ptr_wg_u32, coop_mask_var, &[nxt_base]);
        let _old_a = self
            .b
            .emit_res(OP_ATOMIC_OR, u32_ty, &[nxt_alive_ptr, wg, sem_rel, warp_bit]);
        let is_bar_after = self.b.emit_res(OP_I_EQUAL, bool_ty, &[st_after, c1]);
        self.w64_when(is_bar_after, |ctx| {
            let nxt_bar_idx = ctx.b.emit_res(OP_I_ADD, u32_ty, &[nxt_base, c1]);
            let nxt_bar_ptr = ctx
                .b
                .access_chain(ptr_wg_u32, coop_mask_var, &[nxt_bar_idx]);
            ctx.b
                .emit_res(OP_ATOMIC_OR, u32_ty, &[nxt_bar_ptr, wg, sem_rel, warp_bit]);
        });
        self.w64_close(rep_merge);

        let lid_clr = self.host_invocation_index();
        let do_clr = self.b.emit_res(OP_I_EQUAL, bool_ty, &[lid_clr, c0]);
        let clr_merge = self.w64_open(do_clr);
        let clr_base = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[clr, c1]);
        let clr_bar_idx = self.b.emit_res(OP_I_ADD, u32_ty, &[clr_base, c1]);
        let clr_alive_ptr = self.b.access_chain(ptr_wg_u32, coop_mask_var, &[clr_base]);
        let clr_bar_ptr = self.b.access_chain(ptr_wg_u32, coop_mask_var, &[clr_bar_idx]);
        self.b.store_workgroup(clr_alive_ptr, c0);
        self.b.store_workgroup(clr_bar_ptr, c0);
        self.b.branch(clr_merge);
        self.b.label(clr_merge);

        self.b.store(step_var, nxt);
        self.b.emit(OP_CONTROL_BARRIER, &[wg, wg, sem_ar]);
        self.b.branch(loop_cont);

        self.b.label(loop_cont);
        self.b.branch(loop_hdr);

        self.b.label(loop_merge);
        self.invalidate_cache();
        self.emit_epilogue_return();
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub(crate) struct DeferredRflCtx {
    pub var: u32,
    pub stride: u32,
    pub slots: HashMap<usize, u32>,
}

enum UniformPostArm {
    Plain(Option<Region>),
    DeferredRfl {
        region: Region,
        entries: Vec<(usize, u8)>,
    },
}

impl UniformPostArm {
    fn deferred(&self) -> Option<&[(usize, u8)]> {
        match self {
            UniformPostArm::DeferredRfl { entries, .. } => Some(entries.as_slice()),
            UniformPostArm::Plain(_) => None,
        }
    }
}

enum UniformStep {
    Run {
        start: usize,
        len: usize,
        half: Option<LocalHalfMeta>,
    },
    TopIf {
        idx: usize,
        then_local: Option<LocalHalfMeta>,
        else_local: Option<LocalHalfMeta>,
    },
    SplitBarrierIf {
        idx: usize,
        t_pre: Option<Region>,
        e_pre: Option<Region>,
        t_post: UniformPostArm,
        e_post: UniformPostArm,
    },
    /// Depth-0 `If` whose arms hold cross-half yields but no `s_barrier`: arms run under
    /// wave-uniform predicates and every yield's barrier is hoisted to top level (see
    /// `HoistNode`).
    HoistedYieldIf {
        idx: usize,
        then_nodes: Vec<HoistNode>,
        else_nodes: Option<Vec<HoistNode>>,
    },
}

/// Why the hoisting is exact. Outside `w64_local_half` every invocation of a virtual
/// Wave64 holds the same scalar state (SGPRs, SCC, the full 64-bit `EXEC`/`VCC`), so every
/// branch the arm takes (`s_cbranch_execz`/`execnz` test the whole 64-bit `EXEC`, `vccz`/`vccnz`
/// the whole `VCC`, `scc0`/`scc1` the replicated SCC) is taken by both 32-lane halves alike: the
/// arm's control flow is wave-uniform. It is not workgroup-uniform (another wave can skip the
/// arm), which is why an `OpControlBarrier` may not sit inside it on `Wave64::Paired` mesh/task stages.
/// - the barrier is in workgroup-uniform control flow: no exits, no loop around a yield (a
///   `Loop` holding one refuses the plan) and no `s_barrier` in the arm, so every invocation
///   of the workgroup meets the same sequence of hoisted barriers;
/// - a wave that does not take the path runs none of the arm's instructions, as on the console
///   (`s_cbranch_execz` skips the arm when its `EXEC` is zero): its registers, LDS and memory are
///   untouched, it only waits at the barriers;
enum HoistNode {
    Run(Vec<Region>, Option<LocalHalfMeta>),
    Block(usize),
    /// A nested `If` holding yields: its header runs under the open predicates and its
    /// condition becomes one more predicate level.
    If {
        header: usize,
        cond_op: Cond,
        then_nodes: Vec<HoistNode>,
        else_nodes: Option<Vec<HoistNode>>,
    },
    Loop(Vec<HoistNode>, Option<super::loop_cap::LoopLimit>),
    Break,
    Continue,
    Exit(u32),
    Dispatch(Vec<Vec<HoistNode>>),
}

impl HoistNode {
    fn arms(&self) -> Vec<&[HoistNode]> {
        match self {
            HoistNode::If {
                then_nodes,
                else_nodes,
                ..
            } => std::iter::once(then_nodes.as_slice())
                .chain(else_nodes.as_deref())
                .collect(),
            HoistNode::Dispatch(arms) => arms.iter().map(Vec::as_slice).collect(),
            _ => Vec::new(),
        }
    }

    /// True when the node can leave the rest of the innermost hoisted loop's iteration
    /// (`Break`/`Continue`/`Exit`, or an `If`/`Dispatch` holding one outside a nested hoisted loop).
    fn escapes(&self) -> bool {
        matches!(
            self,
            HoistNode::Break | HoistNode::Continue | HoistNode::Exit(_)
        ) || self
            .arms()
            .iter()
            .any(|arm| arm.iter().any(HoistNode::escapes))
    }

    fn loop_depth(nodes: &[HoistNode]) -> u32 {
        nodes
            .iter()
            .map(HoistNode::max_loop_depth)
            .max()
            .unwrap_or(0)
    }

    fn max_loop_depth(&self) -> u32 {
        match self {
            HoistNode::Loop(body, _) => 1 + HoistNode::loop_depth(body),
            _ => self
                .arms()
                .into_iter()
                .map(HoistNode::loop_depth)
                .max()
                .unwrap_or(0),
        }
    }
}

struct HoistLevel {
    var: u32,
    negate: bool,
    merge: u32,
}

struct HoistLoop {
    active: u32,
    run: u32,
}

#[derive(Default)]
pub(crate) struct HoistCtx {
    levels: Vec<HoistLevel>,
    loops: Vec<HoistLoop>,
    tmp_vars: Vec<u32>,
    yields: u32,
}

pub(crate) struct UniformW64Plan {
    items: Vec<Region>,
    steps: Vec<UniformStep>,
    max_deferred_slots: u32,
}

impl UniformW64Plan {
    pub(super) fn exact_mesh<'a>(
        &self,
        cfg: &'a Cfg,
        mesh: &super::task::PairedMesh,
    ) -> Option<(usize, super::task::MeshPlan<'a>)> {
        let idx = self.steps.iter().find_map(|step| {
            let UniformStep::SplitBarrierIf { idx, .. } = step else { return None };
            let Region::If { header, .. } = self.items[*idx] else { return None };
            (cfg.blocks[header].insts.last()?.offset == mesh.compare).then_some(*idx)
        })?;
        Some((idx, super::task::MeshPlan {
            counts: Some(super::exact::Counts::Exact(mesh.indices)),
            group: None,
            exports: super::task::mesh_exports(cfg, &self.items)?,
        }))
    }
}

enum MaskedItem {
    Barrier {
        block: usize,
        inst_idx: usize,
    },
    InstSlice {
        block: usize,
        start: usize,
        end: usize,
        first_in_block: bool,
    },
    ExitBranch {
        header: usize,
        inst_start: usize,
        cond_op: Cond,
        exit_on_true: bool,
    },
    IfSuffix {
        header: usize,
        inst_start: usize,
        cond_op: Cond,
        then_body: Region,
        else_body: Option<Region>,
    },
    Region(Region),
}

impl MaskedItem {
    fn entry_block(&self) -> Option<Option<usize>> {
        match self {
            MaskedItem::Barrier { block, inst_idx } => Some((*inst_idx == 0).then_some(*block)),
            MaskedItem::InstSlice {
                block,
                start,
                first_in_block,
                ..
            } => Some((*first_in_block && *start == 0).then_some(*block)),
            MaskedItem::ExitBranch {
                header, inst_start, ..
            }
            | MaskedItem::IfSuffix {
                header, inst_start, ..
            } => Some((*inst_start == 0).then_some(*header)),
            MaskedItem::Region(r) => region_entry_block(r).map(Some),
        }
    }
}

pub(crate) struct MaskedComputePlan {
    items: Vec<MaskedItem>,
    post: usize,
    has_exit: bool,
}

pub(super) fn region_has_active_barrier(cfg: &Cfg, region: &Region, left_out: &HashSet<usize>) -> bool {
    region_any_block(region, &mut |b| {
        cfg.blocks[b].insts.iter().any(|i| active_barrier(i, left_out))
    })
}

fn is_single_active_barrier_block(cfg: &Cfg, b: usize, left_out: &HashSet<usize>) -> bool {
    let insts = &cfg.blocks[b].insts;
    insts.len() == 1 && active_barrier(&insts[0], left_out)
}

fn region_vec_to_opt(mut items: Vec<Region>) -> Option<Region> {
    items.retain(|r| !region_is_empty(r));
    match items.len() {
        0 => None,
        1 => Some(items.pop().unwrap()),
        _ => Some(Region::Seq(items)),
    }
}

fn split_region_at_single_barrier(
    cfg: &Cfg,
    region: &Region,
    left_out: &HashSet<usize>,
) -> Option<(Option<Region>, Option<Region>)> {
    match region {
        Region::Block(b) if is_single_active_barrier_block(cfg, *b, left_out) => {
            Some((None, None))
        }
        Region::Seq(items) => {
            let mut found: Option<(usize, Option<Region>, Option<Region>)> = None;
            for (idx, item) in items.iter().enumerate() {
                if !region_has_active_barrier(cfg, item, left_out) {
                    continue;
                }
                if found.is_some() {
                    return None;
                }
                let (sub_pre, sub_post) = split_region_at_single_barrier(cfg, item, left_out)?;
                found = Some((idx, sub_pre, sub_post));
            }
            let (idx, sub_pre, sub_post) = found?;
            let mut pre = items[..idx].to_vec();
            if let Some(sp) = sub_pre {
                pre.push(sp);
            }
            let mut post = Vec::new();
            if let Some(sp) = sub_post {
                post.push(sp);
            }
            post.extend_from_slice(&items[idx + 1..]);
            Some((region_vec_to_opt(pre), region_vec_to_opt(post)))
        }
        _ => None,
    }
}

/// Checks whether `arm` (a post-barrier arm of a `SplitBarrierIf`) contains ONLY non-uniform
struct DeferredRfl<'c, 'l> {
    ctx: &'c LoweringCtx<'l>,
    max_slots: usize,
    entries: Vec<(usize, u8)>,
}

impl DeferredRfl<'_, '_> {
    fn block(&mut self, b: usize, deferred_sgpr: &mut Sgprs, written_before: &mut Sgprs) -> bool {
        let blk = &self.ctx.cfg.blocks[b];
        for inst in &blk.insts {
            let Some(name) = inst.name() else {
                return false;
            };
            let yields = self.ctx.w64_yield_reason(inst).is_some();
            let deferred = yields && name == "v_readfirstlane_b32";
            if yields && !deferred {
                return false;
            }
            let fields = inst.fields(true);
            let e = Effects::of(inst, &fields, true);
            if e.live_sgprs().or(e.sgpr.write).overlaps(*deferred_sgpr) {
                return false;
            }
            if deferred {
                let Fields::Valu(v) = &fields else {
                    return false;
                };
                let Some(Operand::Scalar { code, .. }) = v.dst else {
                    return false;
                };
                let c = usize::from(code);
                if c >= 106 || deferred_sgpr.has(c) || written_before.has(c) || self.entries.len() >= self.max_slots {
                    return false;
                }
                *deferred_sgpr = deferred_sgpr.or(Sgprs::pair(code, false));
                self.entries.push((inst.offset, c as u8));
            } else {
                *written_before = written_before.or(e.sgpr.write);
            }
        }
        true
    }

    fn region(&mut self, r: &Region, deferred_sgpr: &mut Sgprs, written_before: &mut Sgprs) -> bool {
        match r {
            Region::Block(b) => self.block(*b, deferred_sgpr, written_before),
            Region::Seq(items) => items.iter().all(|it| self.region(it, deferred_sgpr, written_before)),
            Region::If {
                header,
                then_body,
                else_body,
                ..
            } => {
                if !self.block(*header, deferred_sgpr, written_before) {
                    return false;
                }
                let mut t_def = *deferred_sgpr;
                let mut t_wb = *written_before;
                if !self.region(then_body, &mut t_def, &mut t_wb) {
                    return false;
                }
                let mut e_def = *deferred_sgpr;
                let mut e_wb = *written_before;
                if let Some(eb) = else_body
                    && !self.region(eb, &mut e_def, &mut e_wb)
                {
                    return false;
                }
                *deferred_sgpr = t_def.or(e_def);
                *written_before = t_wb.or(e_wb);
                true
            }
            _ => false,
        }
    }

    /// `v_readfirstlane_b32` yields whose destination SGPRs are never read afterwards inside `arm`
    /// (so syncing them at the workgroup-uniform `If` merge is 100% equivalent).
    fn of(mut self, arm: &Region) -> Option<Vec<(usize, u8)>> {
        (self.region(arm, &mut Sgprs::default(), &mut Sgprs::default()) && !self.entries.is_empty()).then_some(self.entries)
    }
}

impl<'a> LoweringCtx<'a> {
    fn w64_deferred_rfl_var(&mut self, stride: u32) -> u32 {
        if self.w64.deferred_rfl_var.is_none() {
            self.w64.deferred_rfl_stride = stride.max(1);
        }
        debug_assert!(self.w64.deferred_rfl_stride >= stride);
        let len = self.w64.plan.max_waves.saturating_mul(stride.max(1)).max(1);
        self.w64_lds_array(|w| &mut w.deferred_rfl_var, len)
    }

    /// Deferred post-merge `v_readfirstlane_b32`: writes lane `first_lane(EXEC)`'s `src0` to LDS
    /// without issuing a barrier; the barrier and cross-half reload happen at the uniform `If` merge.
    pub(crate) fn w64_readfirstlane_deferred(&mut self, inst_offset: usize, src0: u32) -> Option<u32> {
        let (var, stride, slot) = {
            let def = self.w64_deferred_rfl.as_ref()?;
            let &slot = def.slots.get(&inst_offset)?;
            (def.var, def.stride, slot)
        };
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let ptr_ty = self.b.ty_ptr(SC_WORKGROUP, u32_ty);
        let lo = self.read_sgpr(126);
        let hi = self.read_sgpr(127);
        let (first_lane, any) = self.w64_first_active_lane(lo, hi);
        let v_lane = self.w64_lane_id();
        let v_wave = self.w64_wave_id();
        let stride_c = self.b.const_u32(stride);
        let slot_c = self.b.const_u32(slot);
        let base = self.b.emit_res(OP_I_MUL, u32_ty, &[v_wave, stride_c]);
        let idx = self.b.emit_res(OP_I_ADD, u32_ty, &[base, slot_c]);
        let is_first = self.b.emit_res(OP_I_EQUAL, bool_ty, &[v_lane, first_lane]);
        let do_write = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[is_first, any]);
        self.w64_when(do_write, |ctx| {
            let p = ctx.b.access_chain(ptr_ty, var, &[idx]);
            ctx.b.store_workgroup(p, src0);
        });
        Some(src0)
    }

    pub(crate) fn plan_uniform_w64_mesh(&self) -> Option<UniformW64Plan> {
        let refuse = |why: &'static str| uniform_w64_census(|c| c.refused = why);
        if !self.w64.plan.coop_barrier
            || self.opts.target.wave64 != Wave64::Paired
            || !matches!(self.opts.stage, ShaderStage::Mesh | ShaderStage::Amplification)
            || self.harness.is_some()
            || self.w64.plan.needs_lds_sync
        {
            refuse(if self.w64.plan.needs_lds_sync {
                "needs_lds_sync"
            } else {
                "not a paired-wave64 mesh/task coop_barrier program"
            });
            return None;
        }
        let Ok(root_region) = self.cfg.structure() else {
            refuse("no structured region tree");
            return None;
        };
        let items: Vec<Region> = match root_region {
            Region::Seq(v) => v,
            other => vec![other],
        };
        if items.is_empty() {
            refuse("empty region list");
            return None;
        }
        let block_yields = self.w64_block_yields();
        let local_meta = (self.w64.active() && !self.w64.folded)
            .then(|| CoopLocalMeta::new(self.cfg, self.w64.plan, &self.lane_regs));
        let walk = HalfWalk {
            yields: &block_yields,
            meta: local_meta.as_ref(),
        };
        let root_cont_live = local_meta.as_ref().map(CoopLocalMeta::on_return);
        // Reuse the 6 u32s (24 bytes) already reserved for `coop_mask_var`.
        let max_deferred = (6 / self.w64.plan.max_waves.max(1)).max(1) as usize;
        let inline = |r: &Region| region_is_coop_inlineable(r, &block_yields, 0);

        let mut steps = Vec::new();
        let mut max_deferred_slots = 0u32;
        let mut i = 0usize;
        while i < items.len() {
            let is_last = i + 1 == items.len();
            let next_live = walk.after(&items[i + 1..], root_cont_live);

            if let Some((len, half)) = self.w64_half_run(walk, &items[i..], root_cont_live, false) {
                steps.push(UniformStep::Run {
                    start: i,
                    len,
                    half: Some(half),
                });
                i += len;
                continue;
            }

            if inline(&items[i])
                || matches!(items[i], Region::Block(_))
                || (is_last && matches!(items[i], Region::End(_) | Region::Return))
            {
                steps.push(UniformStep::Run {
                    start: i,
                    len: 1,
                    half: None,
                });
                i += 1;
                continue;
            }

            if let Region::If {
                cond_op,
                then_body,
                else_body,
                ..
            } = &items[i]
            {
                let then_no_exit = region_has_no_exits(then_body, 0);
                let else_no_exit = else_body
                    .as_deref()
                    .is_none_or(|e| region_has_no_exits(e, 0));
                if then_no_exit && else_no_exit {
                    let classify_arm = |arm: &Region| -> Option<Option<LocalHalfMeta>> {
                        if inline(arm) {
                            return Some(None);
                        }
                        self.w64_half_run(walk, std::slice::from_ref(arm), next_live, false)
                            .map(|(_, half)| Some(half))
                    };
                    if let Some(then_local) = classify_arm(then_body) {
                        let else_ok = match else_body.as_deref() {
                            None => Some(None),
                            Some(eb) => classify_arm(eb),
                        };
                        if let Some(else_local) = else_ok {
                            steps.push(UniformStep::TopIf {
                                idx: i,
                                then_local,
                                else_local,
                            });
                            i += 1;
                            continue;
                        }
                    }

                    if let Some(else_r) = else_body.as_deref()
                        && matches!(*cond_op, Cond::Op("s_cbranch_scc0" | "s_cbranch_scc1"))
                        && let Some((t_pre, t_post_opt)) =
                            split_region_at_single_barrier(self.cfg, then_body, &self.barriers_left_out)
                        && let Some((e_pre, e_post_opt)) =
                            split_region_at_single_barrier(self.cfg, else_r, &self.barriers_left_out)
                        && t_pre.as_ref().is_none_or(inline)
                        && e_pre.as_ref().is_none_or(inline)
                    {
                        let classify_post = |post_opt: Option<Region>| -> Option<UniformPostArm> {
                            match post_opt {
                                None => Some(UniformPostArm::Plain(None)),
                                Some(r) if inline(&r) => Some(UniformPostArm::Plain(Some(r))),
                                Some(r) => {
                                    let entries = DeferredRfl {
                                        ctx: self,
                                        max_slots: max_deferred,
                                        entries: Vec::new(),
                                    }
                                    .of(&r)?;
                                    Some(UniformPostArm::DeferredRfl { region: r, entries })
                                }
                            }
                        };
                        if let (Some(t_post), Some(e_post)) =
                            (classify_post(t_post_opt), classify_post(e_post_opt))
                        {
                            let t_def = t_post.deferred().map_or(0, <[_]>::len);
                            let e_def = e_post.deferred().map_or(0, <[_]>::len);
                            if t_def == 0 || e_def == 0 {
                                max_deferred_slots = max_deferred_slots.max((t_def + e_def) as u32);
                                steps.push(UniformStep::SplitBarrierIf {
                                    idx: i,
                                    t_pre,
                                    e_pre,
                                    t_post,
                                    e_post,
                                });
                                i += 1;
                                continue;
                            }
                        }
                    }
                }
            }

            if let Region::If {
                then_body,
                else_body,
                ..
            } = &items[i]
                && region_has_no_exits(&items[i], 0)
                && !region_has_active_barrier(self.cfg, then_body, &self.barriers_left_out)
                && else_body
                    .as_deref()
                    .is_none_or(|e| !region_has_active_barrier(self.cfg, e, &self.barriers_left_out))
                && let Some(then_nodes) = self.plan_hoisted_arm(then_body, walk, next_live, false)
            {
                let else_nodes = match else_body.as_deref() {
                    None => Some(None),
                    Some(e) => self.plan_hoisted_arm(e, walk, next_live, false).map(Some),
                };
                if let Some(else_nodes) = else_nodes {
                    steps.push(UniformStep::HoistedYieldIf {
                        idx: i,
                        then_nodes,
                        else_nodes,
                    });
                    i += 1;
                    continue;
                }
            }

            uniform_w64_census(|c| {
                let yields = |r: &Region, out: &mut Vec<(usize, &'static str)>| {
                    region_any_block(r, &mut |b| {
                        for inst in &self.cfg.blocks[b].insts {
                            if let Some(why) = self.w64_yield_reason(inst) {
                                out.push((inst.offset, why));
                            }
                        }
                        false
                    });
                };
                c.refused = match &items[i] {
                    Region::If {
                        cond_op,
                        then_body,
                        else_body,
                        ..
                    } => {
                        c.refused_cond = cond_op.name().into_owned();
                        yields(then_body, &mut c.refused_arm_yields);
                        if let Some(e) = else_body.as_deref() {
                            yields(e, &mut c.refused_arm_yields);
                        }
                        let mut shape: std::collections::BTreeMap<String, usize> = Default::default();
                        fn walk(
                            r: &Region,
                            depth: u32,
                            in_loop: bool,
                            by: &[bool],
                            shape: &mut std::collections::BTreeMap<String, usize>,
                        ) {
                            let mut hit = |b: usize, d: u32| {
                                if by[b] {
                                    let k = if in_loop { "loop".to_string() } else if d == 0 { "top".to_string() } else { format!("if{d}") };
                                    *shape.entry(k).or_default() += 1;
                                }
                            };
                            match r {
                                Region::Block(b) | Region::End(b) => hit(*b, depth),
                                Region::Seq(v) | Region::Dispatch(v) => v.iter().for_each(|x| walk(x, depth, in_loop, by, shape)),
                                Region::If { header, then_body, else_body, .. } => {
                                    hit(*header, depth);
                                    walk(then_body, depth + 1, in_loop, by, shape);
                                    if let Some(e) = else_body.as_deref() {
                                        walk(e, depth + 1, in_loop, by, shape);
                                    }
                                }
                                Region::Loop(body) => walk(body, depth, true, by, shape),
                                _ => {}
                            }
                        }
                        walk(then_body, 0, false, &block_yields, &mut shape);
                        if let Some(e) = else_body.as_deref() {
                            walk(e, 0, false, &block_yields, &mut shape);
                        }
                        c.refused_arm_shape = shape.iter().map(|(k, n)| format!("{k}:{n}")).collect::<Vec<_>>().join(",");
                        let barrier_in_arm = c.refused_arm_yields.iter().any(|y| y.1 == "s_barrier");
                        if !region_has_no_exits(&items[i], 0) {
                            "top-level If with an exit in an arm"
                        } else if barrier_in_arm {
                            "top-level If with an s_barrier in an arm, not a balanced split"
                        } else {
                            "top-level If with a cross-half yield in an arm, neither half-local nor hoistable"
                        }
                    }
                    Region::Loop(_) => "top-level Loop with a yield inside",
                    Region::Dispatch(_) => "top-level Dispatch region",
                    Region::End(_) | Region::Return => "End/Return before the last item",
                    _ => "other top-level region with a yield",
                };
            });
            return None;
        }

        // Hoisted loops keep one u32 per wave in LDS; with the deferred-RFL slots it must fit in
        // the 6 u32s `coop_barrier` reserves (`reserved_lds_bytes`), which this plan does not
        // otherwise use.
        let max_hoist_loop_depth = steps
            .iter()
            .map(|st| match st {
                UniformStep::HoistedYieldIf {
                    then_nodes,
                    else_nodes,
                    ..
                } => HoistNode::loop_depth(then_nodes)
                    .max(else_nodes.as_deref().map_or(0, HoistNode::loop_depth)),
                _ => 0,
            })
            .max()
            .unwrap_or(0);
        let waves = self.w64.plan.max_waves.max(1);
        if max_hoist_loop_depth > 0 && waves * (max_hoist_loop_depth + max_deferred_slots) > 6 {
            refuse("hoisted loop flags do not fit the reserved LDS");
            return None;
        }

        Some(UniformW64Plan {
            items,
            steps,
            max_deferred_slots,
        })
    }

    fn plan_hoisted_arm(
        &self,
        region: &Region,
        walk: HalfWalk<'_>,
        cont_live: Option<Continuation<'_>>,
        in_loop: bool,
    ) -> Option<Vec<HoistNode>> {
        let single = std::slice::from_ref(region);
        if region_is_coop_inlineable(region, walk.yields, 0) {
            return Some(vec![HoistNode::Run(single.to_vec(), None)]);
        }
        if !matches!(region, Region::Seq(_))
            && let Some((_, half)) = self.w64_half_run(walk, single, cont_live, false)
        {
            return Some(vec![HoistNode::Run(single.to_vec(), Some(half))]);
        }
        match region {
            Region::Block(b) => Some(vec![HoistNode::Block(*b)]),
            Region::Seq(items) => {
                let mut nodes = Vec::new();
                let mut i = 0usize;
                while i < items.len() {
                    if let Some((len, half)) =
                        self.w64_half_run(walk, &items[i..], cont_live, false)
                    {
                        nodes.push(HoistNode::Run(items[i..i + len].to_vec(), Some(half)));
                        i += len;
                        continue;
                    }
                    let next_live = walk.after(&items[i + 1..], cont_live);
                    nodes.extend(self.plan_hoisted_arm(&items[i], walk, next_live, in_loop)?);
                    i += 1;
                }
                Some(nodes)
            }
            Region::If {
                header,
                cond_op,
                then_body,
                else_body,
            } => {
                let then_nodes = self.plan_hoisted_arm(then_body, walk, cont_live, in_loop)?;
                let else_nodes = match else_body.as_deref() {
                    None => None,
                    Some(e) => Some(self.plan_hoisted_arm(e, walk, cont_live, in_loop)?),
                };
                Some(vec![HoistNode::If {
                    header: *header,
                    cond_op: *cond_op,
                    then_nodes,
                    else_nodes,
                }])
            }
            Region::Loop(body) => {
                let nodes = self.plan_hoisted_arm(body, walk, walk.at(body), true)?;
                Some(vec![HoistNode::Loop(nodes, self.grouped_limit(body))])
            }
            Region::Break if in_loop => Some(vec![HoistNode::Break]),
            Region::Continue if in_loop => Some(vec![HoistNode::Continue]),
            Region::Exit(k) if in_loop => Some(vec![HoistNode::Exit(*k)]),
            Region::Dispatch(arms) => {
                let planned = arms
                    .iter()
                    .map(|arm| self.plan_hoisted_arm(arm, walk, cont_live, in_loop))
                    .collect::<Option<Vec<_>>>()?;
                Some(vec![HoistNode::Dispatch(planned)])
            }
            Region::End(_)
            | Region::Return
            | Region::Break
            | Region::Continue
            | Region::Exit(_) => None,
        }
    }

    pub(crate) fn w64_hoist_yield(&mut self, vals: &[u32]) -> Vec<u32> {
        assert_eq!(
            self.coop_inline_depth, 0,
            "hoisted yield inside an inline yield-free region"
        );
        assert!(!self.in_region, "hoisted yield inside a divergent EXEC region");
        self.close_fused_group();
        let u32_ty = self.b.ty_u32();
        uniform_w64_census(|c| c.meetings.push((self.at, "hoist")));
        self.halves_met = true;
        let mut hoist = self.w64_hoist.take().expect("w64_hoist_yield requires a hoisted arm");
        while hoist.tmp_vars.len() < vals.len() {
            hoist.tmp_vars.push(self.b.local_var(u32_ty));
        }
        for (&v, &t) in vals.iter().zip(hoist.tmp_vars.iter()) {
            self.b.store(t, v);
        }
        self.w64_hoist_close(&hoist);
        self.w64_lds_written = false;
        self.w64_lds_read = false;
        self.workgroup_barrier();
        self.w64_hoist_reopen(&mut hoist);
        hoist.yields += 1;
        let out = hoist.tmp_vars[..vals.len()]
            .iter()
            .map(|&t| self.b.load(u32_ty, t))
            .collect();
        self.w64_hoist = Some(hoist);
        self.invalidate_cache();
        out
    }

    fn w64_hoist_pred(&mut self, var: u32, negate: bool) -> u32 {
        let bool_ty = self.b.ty_bool();
        let p = self.b.load(bool_ty, var);
        if negate {
            self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[p])
        } else {
            p
        }
    }

    fn w64_hoist_close(&mut self, hoist: &HoistCtx) {
        for level in hoist.levels.iter().rev() {
            self.w64_close(level.merge);
        }
    }

    fn w64_hoist_reopen(&mut self, hoist: &mut HoistCtx) {
        for level in &mut hoist.levels {
            let p = self.w64_hoist_pred(level.var, level.negate);
            level.merge = self.w64_open(p);
        }
    }

    fn lower_hoisted_level(
        &mut self,
        var: u32,
        negate: bool,
        nodes: &[HoistNode],
    ) -> Result<(), SpirvError> {
        let p = self.w64_hoist_pred(var, negate);
        let merge = self.w64_open(p);
        self.invalidate_cache();
        let hoist = self.w64_hoist.as_mut().expect("hoisted arm");
        hoist.levels.push(HoistLevel { var, negate, merge });
        let res = self.lower_hoisted_nodes(nodes);
        let hoist = self.w64_hoist.as_mut().expect("hoisted arm");
        let level = hoist.levels.pop().expect("hoisted level");
        res?;
        self.w64_close(level.merge);
        self.invalidate_cache();
        Ok(())
    }

    fn lower_hoisted_arms(
        &mut self,
        var: u32,
        then_nodes: &[HoistNode],
        else_nodes: Option<&[HoistNode]>,
    ) -> Result<(), SpirvError> {
        self.lower_hoisted_level(var, false, then_nodes)?;
        if let Some(e) = else_nodes {
            self.lower_hoisted_level(var, true, e)?;
        }
        Ok(())
    }

    fn lower_hoisted_if_header(&mut self, header: usize, cond_op: &Cond) -> Result<u32, SpirvError> {
        self.lower_block_body(&self.cfg.blocks[header])?;
        let cond = self.eval_branch_cond_in_block(cond_op, Some(header));
        let bool_ty = self.b.ty_bool();
        // Initialized so a hoisted loop's entry predicate (an AND over the open levels) never
        // reads an undefined value.
        let f = self.b.const_bool(false);
        let var = self.b.local_var_init(bool_ty, f);
        self.b.store(var, cond);
        Ok(var)
    }

    fn w64_hoist_resplit(&mut self) {
        let mut hoist = self.w64_hoist.take().expect("hoisted arm");
        self.w64_hoist_close(&hoist);
        self.w64_hoist_reopen(&mut hoist);
        self.w64_hoist = Some(hoist);
        self.invalidate_cache();
    }

    fn lower_hoisted_loop(
        &mut self,
        body: &[HoistNode],
        limit: Option<super::loop_cap::LoopLimit>,
    ) -> Result<(), SpirvError> {
        let bool_ty = self.b.ty_bool();
        let u32_ty = self.b.ty_u32();
        let c_false = self.b.const_bool(false);
        let c_true = self.b.const_bool(true);
        let c0 = self.b.const_u32(0);
        let c1 = self.b.const_u32(1);
        let wg = self.b.const_u32(SCOPE_WORKGROUP);
        let sem_ar = self
            .b
            .const_u32(MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_WORKGROUP_MEMORY);
        let waves = self.w64.plan.max_waves.max(1);
        // One slot array per nesting depth: every wave reads an inner loop's slots after its
        // last barrier, and a fast wave can reach the outer loop's write before a slow wave has
        // read them (no barrier in between when the outer body yielded earlier).
        let depth = self.w64_hoist.as_ref().map_or(0, |h| h.loops.len());
        while self.w64_hoist_flags.len() <= depth {
            let v = self.w64_wg_array(waves);
            self.w64_hoist_flags.push(v);
        }
        let flags = self.w64_hoist_flags[depth];
        let ptr_wg_u32 = self.b.ty_ptr(SC_WORKGROUP, u32_ty);

        let mut hoist = self.w64_hoist.take().expect("hoisted arm");
        self.w64_hoist_close(&hoist);
        let mut entry = c_true;
        for level in &hoist.levels {
            let p = self.w64_hoist_pred(level.var, level.negate);
            entry = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[entry, p]);
        }
        let active = self.b.local_var_init(bool_ty, c_false);
        let run = self.b.local_var_init(bool_ty, c_false);
        self.b.store(active, entry);
        let outer_levels = std::mem::take(&mut hoist.levels);
        hoist.loops.push(HoistLoop { active, run });
        let yields_before = hoist.yields;
        self.w64_hoist = Some(hoist);
        self.invalidate_cache();

        let header = self.b.alloc_id();
        let body_lbl = self.b.alloc_id();
        let cont = self.b.alloc_id();
        let merge = self.b.alloc_id();
        self.b.branch(header);
        self.b.label(header);
        self.b.loop_merge(merge, cont);
        self.b.branch(body_lbl);
        self.b.label(body_lbl);
        self.loops.push((merge, cont, false));
        let a = self.b.load(bool_ty, active);
        self.b.store(run, a);
        let res = self.lower_hoisted_level(run, false, body);
        if res.is_err() {
            self.loops.pop();
        }
        res?;

        let mut hoist = self.w64_hoist.take().expect("hoisted arm");
        let emitted_barrier = hoist.yields != yields_before;
        hoist.loops.pop();
        hoist.levels = outer_levels;
        self.w64_hoist = Some(hoist);
        if !emitted_barrier {
            self.b.emit(OP_CONTROL_BARRIER, &[wg, wg, sem_ar]);
        }
        let v_lane = self.w64_lane_id();
        let is_first = self.b.emit_res(OP_I_EQUAL, bool_ty, &[v_lane, c0]);
        self.w64_when(is_first, |ctx| {
            let v_wave = ctx.w64_wave_id();
            let a = ctx.b.load(bool_ty, active);
            let bit = ctx.b.select(u32_ty, a, c1, c0);
            let p = ctx.b.access_chain(ptr_wg_u32, flags, &[v_wave]);
            ctx.b.store_workgroup(p, bit);
        });
        self.b.emit(OP_CONTROL_BARRIER, &[wg, wg, sem_ar]);
        let mut any = c_false;
        for w in 0..waves {
            let wc = self.b.const_u32(w);
            let p = self.b.access_chain(ptr_wg_u32, flags, &[wc]);
            let v = self.b.load_workgroup(u32_ty, p);
            let nz = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[v, c0]);
            any = self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[any, nz]);
        }
        self.loops.pop();
        let (within, turn) = self.within_limit(any, limit);
        self.report_ended_loop(any, turn.as_ref());
        self.b.branch_cond(within, cont, merge);
        self.b.label(cont);
        self.b.branch(header);
        self.b.label(merge);

        let mut hoist = self.w64_hoist.take().expect("hoisted arm");
        self.w64_hoist_reopen(&mut hoist);
        self.w64_hoist = Some(hoist);
        self.invalidate_cache();
        Ok(())
    }

    fn lower_hoisted_nodes(&mut self, nodes: &[HoistNode]) -> Result<(), SpirvError> {
        for (k, node) in nodes.iter().enumerate() {
            self.lower_hoisted_node(node)?;
            if node.escapes() && k + 1 < nodes.len() {
                self.w64_hoist_resplit();
            }
        }
        Ok(())
    }

    fn lower_hoisted_node(&mut self, node: &HoistNode) -> Result<(), SpirvError> {
        match node {
            HoistNode::Run(items, half) => {
                if self.coop_inline(items, half.as_ref())? {
                    return Err(SpirvError::Lowering(
                        "exit inside a hoisted Wave64 arm".into(),
                    ));
                }
            }
            HoistNode::Block(b) => self.lower_block_body(&self.cfg.blocks[*b])?,
            HoistNode::If {
                header,
                cond_op,
                then_nodes,
                else_nodes,
            } => {
                let var = self.lower_hoisted_if_header(*header, cond_op)?;
                self.lower_hoisted_arms(var, then_nodes, else_nodes.as_deref())?;
            }
            HoistNode::Loop(body, limit) => self.lower_hoisted_loop(body, *limit)?,
            HoistNode::Break | HoistNode::Continue | HoistNode::Exit(_) => {
                if let HoistNode::Exit(k) = node {
                    let var = self.exit_var();
                    let v = self.b.const_u32(*k);
                    self.b.store(var, v);
                }
                let hoist = self.w64_hoist.as_ref().expect("hoisted arm");
                let lp = hoist.loops.last().ok_or_else(|| {
                    SpirvError::Lowering("hoisted break outside a hoisted loop".into())
                })?;
                let (active, run) = (lp.active, lp.run);
                let c_false = self.b.const_bool(false);
                if matches!(node, HoistNode::Break | HoistNode::Exit(_)) {
                    self.b.store(active, c_false);
                }
                self.b.store(run, c_false);
            }
            HoistNode::Dispatch(arms) => {
                if !arms.is_empty() {
                    let var = self.exit_var();
                    let u32_ty = self.b.ty_u32();
                    let bool_ty = self.b.ty_bool();
                    let sel = self.b.load(u32_ty, var);
                    let f = self.b.const_bool(false);
                    let last = arms.len() - 1;
                    let mut pred_vars = Vec::with_capacity(arms.len());
                    for (k, arm) in arms.iter().enumerate() {
                        if arm.is_empty() {
                            pred_vars.push(None);
                            continue;
                        }
                        let pv = self.b.local_var_init(bool_ty, f);
                        let kc = self.b.const_u32(k as u32);
                        let cond = if k == last {
                            self.b
                                .emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[sel, kc])
                        } else {
                            self.b.emit_res(OP_I_EQUAL, bool_ty, &[sel, kc])
                        };
                        self.b.store(pv, cond);
                        pred_vars.push(Some(pv));
                    }
                    for (pv, arm) in pred_vars.into_iter().zip(arms.iter()) {
                        if let Some(pv) = pv {
                            self.lower_hoisted_level(pv, false, arm)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn lower_uniform_w64_mesh(
        &mut self,
        plan: &UniformW64Plan,
        mut mesh: Option<(usize, super::task::MeshPlan<'_>)>,
    ) -> Result<(), SpirvError> {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let ptr_wg_u32 = self.b.ty_ptr(SC_WORKGROUP, u32_ty);
        let wg = self.b.const_u32(SCOPE_WORKGROUP);
        let sem_ar = self
            .b
            .const_u32(MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_WORKGROUP_MEMORY);
        let c0 = self.b.const_u32(0);

        // Non-NGG Mesh shaders may issue `s_sendmsg(GS_ALLOC_REQ)` from a single wave inside a
        // divergent branch. Emit `OpSetMeshOutputsEXT` uniformly at entry and default-cull all
        // primitives so only exported primitives are rasterized.
        self.init_mesh_outputs_uniform();

        for step in &plan.steps {
            match step {
                UniformStep::Run { start, len, half } => {
                    if self.lower_w64_run(&plan.items[*start..*start + *len], half.as_ref())? {
                        return Ok(());
                    }
                }
                UniformStep::TopIf {
                    idx,
                    then_local,
                    else_local,
                } => {
                    let Region::If {
                        header,
                        cond_op,
                        then_body,
                        else_body,
                    } = &plan.items[*idx]
                    else {
                        unreachable!();
                    };
                    self.lower_block_body(&self.cfg.blocks[*header])?;
                    let cond = self.eval_branch_cond_in_block(cond_op, Some(*header));
                    let arms = [
                        Some((&**then_body, then_local)),
                        else_body.as_deref().map(|e| (e, else_local)),
                    ];
                    let (merge_lbl, _) = self.w64_arms(cond, arms, |ctx, (arm, half)| {
                        ctx.lower_w64_run(std::slice::from_ref(arm), half.as_ref())
                    })?;
                    self.b.label(merge_lbl);
                    self.invalidate_cache();
                }
                UniformStep::HoistedYieldIf {
                    idx,
                    then_nodes,
                    else_nodes,
                } => {
                    let Region::If {
                        header, cond_op, ..
                    } = &plan.items[*idx]
                    else {
                        unreachable!();
                    };
                    // The header runs at top level like `TopIf`'s (its own yields, e.g. the
                    // `v_cmpx` ballot, are plain workgroup barriers there); the arms are hoisted.
                    debug_assert!(self.w64_hoist.is_none());
                    let var = self.lower_hoisted_if_header(*header, cond_op)?;
                    self.w64_hoist = Some(HoistCtx::default());
                    let res = self.lower_hoisted_arms(var, then_nodes, else_nodes.as_deref());
                    let hoist = self.w64_hoist.take().expect("hoisted arm");
                    res?;
                    uniform_w64_census(|c| {
                        c.hoisted_ifs += 1;
                        c.hoisted_yields += hoist.yields;
                    });
                }
                UniformStep::SplitBarrierIf {
                    idx,
                    t_pre,
                    e_pre,
                    t_post,
                    e_post,
                } => {
                    let Region::If {
                        header, cond_op, ..
                    } = &plan.items[*idx]
                    else {
                        unreachable!();
                    };
                    self.lower_block_body(&self.cfg.blocks[*header])?;
                    if let Some((_, mesh)) = mesh.take_if(|(at, _)| at == idx) {
                        self.export_paired_ngg(mesh)?;
                        self.emit_epilogue_return();
                        return Ok(());
                    }
                    let cond = self.eval_branch_cond_in_block(cond_op, Some(*header));

                    let stride = plan.max_deferred_slots.max(1);
                    let deferred_info = t_post
                        .deferred()
                        .map(|entries| (true, entries))
                        .or_else(|| e_post.deferred().map(|entries| (false, entries)))
                        .map(|(on_then, entries)| {
                            (on_then, entries, self.w64_deferred_rfl_var(stride))
                        });

                    if t_pre.is_some() || e_pre.is_some() {
                        let (pre_merge, _) =
                            self.w64_arms(cond, [t_pre.as_ref(), e_pre.as_ref()], |ctx, r| {
                                ctx.lower_region(r).map(|_| false)
                            })?;
                        self.b.label(pre_merge);
                        self.invalidate_cache();
                    }

                    // If either post-barrier arm defers `v_readfirstlane_b32`, seed LDS slots
                    // right before the hoisted barrier (after Phase 1 writes to `dst_sgpr`) so
                    // skipped post-barrier reads preserve prior values with zero extra barrier.
                    if let Some((_, entries, var)) = deferred_info {
                        let v_lane = self.w64_lane_id();
                        let is_l0 = self.b.emit_res(OP_I_EQUAL, bool_ty, &[v_lane, c0]);
                        let seed_merge = self.w64_open(is_l0);
                        let v_wave = self.w64_wave_id();
                        let stride_c = self.b.const_u32(stride);
                        let base = self.b.emit_res(OP_I_MUL, u32_ty, &[v_wave, stride_c]);
                        for (k, &(_, dst_sgpr)) in entries.iter().enumerate() {
                            let old_val = self.read_sgpr(dst_sgpr);
                            let kc = self.b.const_u32(k as u32);
                            let idx_id = self.b.emit_res(OP_I_ADD, u32_ty, &[base, kc]);
                            let p = self.b.access_chain(ptr_wg_u32, var, &[idx_id]);
                            self.b.store_workgroup(p, old_val);
                        }
                        self.w64_close(seed_merge);
                    }

                    self.w64_lds_written = false;
                    self.w64_lds_read = false;
                    self.b.emit(OP_CONTROL_BARRIER, &[wg, wg, sem_ar]);
                    self.invalidate_cache();

                    let post = [t_post, e_post]
                        .map(|arm| (!matches!(arm, UniformPostArm::Plain(None))).then_some(arm));
                    if post.iter().any(Option::is_some) {
                        let (post_merge, _) = self.w64_arms(cond, post, |ctx, arm| {
                            match arm {
                                UniformPostArm::Plain(region) => {
                                    if let Some(r) = region {
                                        ctx.lower_region(r)?;
                                    }
                                }
                                UniformPostArm::DeferredRfl { region, entries } => {
                                    let var = ctx.w64_deferred_rfl_var(stride);
                                    let slots = entries
                                        .iter()
                                        .enumerate()
                                        .map(|(k, &(off, _))| (off, k as u32))
                                        .collect();
                                    let prev = ctx.w64_deferred_rfl.replace(DeferredRflCtx {
                                        var,
                                        stride,
                                        slots,
                                    });
                                    let res = ctx.lower_region(region);
                                    ctx.w64_deferred_rfl = prev;
                                    res?;
                                }
                            }
                            Ok(false)
                        })?;
                        self.b.label(post_merge);
                        self.invalidate_cache();
                    }

                    if let Some((on_then, entries, var)) = deferred_info {
                        self.b.emit(OP_CONTROL_BARRIER, &[wg, wg, sem_ar]);
                        self.invalidate_cache();
                        let take_arm = if on_then {
                            cond
                        } else {
                            self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[cond])
                        };
                        let rd_merge = self.w64_open(take_arm);
                        self.invalidate_cache();
                        let v_wave = self.w64_wave_id();
                        let stride_c = self.b.const_u32(stride);
                        let base = self.b.emit_res(OP_I_MUL, u32_ty, &[v_wave, stride_c]);
                        for (k, &(_, dst_sgpr)) in entries.iter().enumerate() {
                            let kc = self.b.const_u32(k as u32);
                            let idx_id = self.b.emit_res(OP_I_ADD, u32_ty, &[base, kc]);
                            let p = self.b.access_chain(ptr_wg_u32, var, &[idx_id]);
                            let val = self.b.load_workgroup(u32_ty, p);
                            self.write_sgpr(dst_sgpr, val);
                        }
                        self.w64_close(rd_merge);
                        self.invalidate_cache();
                    }
                }
            }
        }
        self.emit_epilogue_return();
        Ok(())
    }

    fn w64_arms<A>(
        &mut self,
        cond: u32,
        arms: [Option<A>; 2],
        mut lower: impl FnMut(&mut Self, A) -> Result<bool, SpirvError>,
    ) -> Result<(u32, bool), SpirvError> {
        let merge_lbl = self.b.alloc_id();
        let then_lbl = arms[0].is_some().then(|| self.b.alloc_id());
        let else_lbl = arms[1].is_some().then(|| self.b.alloc_id());
        self.b.selection_merge(merge_lbl);
        self.b.branch_cond(
            cond,
            then_lbl.unwrap_or(merge_lbl),
            else_lbl.unwrap_or(merge_lbl),
        );
        let mut ended = [false; 2];
        for (k, (arm, lbl)) in arms.into_iter().zip([then_lbl, else_lbl]).enumerate() {
            if let (Some(arm), Some(lbl)) = (arm, lbl) {
                self.b.label(lbl);
                self.invalidate_cache();
                ended[k] = lower(self, arm)?;
                if !ended[k] {
                    self.b.branch(merge_lbl);
                }
            }
        }
        Ok((merge_lbl, ended[0] && ended[1]))
    }

    pub(crate) fn plan_masked_w64_compute(&self) -> Option<MaskedComputePlan> {
        if !self.w64.plan.coop_barrier
            || self.opts.target.wave64 != Wave64::Paired
            || self.opts.stage != ShaderStage::Compute
            || self.opts.dispatch_threads
            || self.harness.is_some()
        {
            return None;
        }
        let w64 = &self.w64.plan;
        let sync_bytes = if w64.active && w64.max_waves > 1 && !w64.independent_pairs && w64.exchanges {
            w64.max_waves * 4
        } else {
            0
        };
        let lds_cap = 32 * 1024;
        if self.opts.lds_bytes + w64.reserved_lds_bytes + sync_bytes > lds_cap {
            return None;
        }
        let root_region = self.cfg.structure().ok()?;
        let mut work: Vec<Region> = match root_region {
            Region::Seq(v) => v,
            other => vec![other],
        };
        let split_block_barriers = |b: usize, out: &mut Vec<MaskedItem>| -> usize {
            let insts = &self.cfg.blocks[b].insts;
            let mut seg_start = 0usize;
            for (k, inst) in insts.iter().enumerate() {
                if active_barrier(inst, &self.barriers_left_out) {
                    if k > seg_start {
                        out.push(MaskedItem::InstSlice {
                            block: b,
                            start: seg_start,
                            end: k,
                            first_in_block: seg_start == 0,
                        });
                    }
                    out.push(MaskedItem::Barrier {
                        block: b,
                        inst_idx: k,
                    });
                    seg_start = k + 1;
                }
            }
            seg_start
        };
        let mut flat: Vec<MaskedItem> = Vec::new();
        let mut i = 0usize;
        while i < work.len() {
            let r = work[i].clone();
            i += 1;
            if let Region::Seq(sub) = r {
                work.splice(i..i, sub);
                continue;
            }
            if let Region::Block(b) = r {
                let tail_start = split_block_barriers(b, &mut flat);
                if tail_start > 0 {
                    let len = self.cfg.blocks[b].insts.len();
                    if tail_start < len {
                        flat.push(MaskedItem::InstSlice {
                            block: b,
                            start: tail_start,
                            end: len,
                            first_in_block: false,
                        });
                    }
                    continue;
                }
            }
            if let Region::If {
                header,
                cond_op,
                then_body,
                else_body,
            } = &r
            {
                let inst_start = split_block_barriers(*header, &mut flat);
                let rest_trivial_exit = work[i..]
                    .iter()
                    .all(|x| region_is_empty(x) || self.region_is_trivial_exit(x));
                let arm_is_exit = |arm: &Region| {
                    self.region_is_trivial_exit(arm)
                        || (rest_trivial_exit && region_is_empty(arm))
                };
                let then_exit = arm_is_exit(then_body);
                let else_exit = match else_body.as_deref() {
                    Some(e) => arm_is_exit(e),
                    None => rest_trivial_exit,
                };
                let other_has_bar = |arm: Option<&Region>| {
                    arm.is_some_and(|a| region_has_active_barrier(self.cfg, a, &self.barriers_left_out))
                };
                let tail_has_bar = work[i..]
                    .iter()
                    .any(|x| region_has_active_barrier(self.cfg, x, &self.barriers_left_out));
                if then_exit && !else_exit && (other_has_bar(else_body.as_deref()) || tail_has_bar)
                {
                    flat.push(MaskedItem::ExitBranch {
                        header: *header,
                        inst_start,
                        cond_op: *cond_op,
                        exit_on_true: true,
                    });
                    if let Some(eb) = else_body.as_deref() {
                        work.insert(i, eb.clone());
                    }
                    continue;
                }
                if else_exit && !then_exit && (other_has_bar(Some(then_body)) || tail_has_bar) {
                    flat.push(MaskedItem::ExitBranch {
                        header: *header,
                        inst_start,
                        cond_op: *cond_op,
                        exit_on_true: false,
                    });
                    work.insert(i, (**then_body).clone());
                    continue;
                }
                if inst_start > 0 {
                    flat.push(MaskedItem::IfSuffix {
                        header: *header,
                        inst_start,
                        cond_op: *cond_op,
                        then_body: (**then_body).clone(),
                        else_body: else_body.as_deref().cloned(),
                    });
                    continue;
                }
            }
            flat.push(MaskedItem::Region(r));
        }

        let last_barrier = flat
            .iter()
            .rposition(|it| matches!(it, MaskedItem::Barrier { .. }))?;
        let bars = |r: &Region| region_has_active_barrier(self.cfg, r, &self.barriers_left_out);
        let mut has_exit = false;
        for (k, item) in flat.iter_mut().enumerate() {
            let pre = k <= last_barrier;
            let unsafe_arm = |arm: &Region| bars(arm) || (pre && !region_has_no_exits(arm, 0));
            match item {
                MaskedItem::Barrier { .. } if !pre => return None,
                MaskedItem::ExitBranch { .. } if pre => has_exit = true,
                &mut MaskedItem::ExitBranch {
                    header,
                    inst_start,
                    cond_op,
                    exit_on_true,
                } => {
                    let (then_body, else_body) = if exit_on_true {
                        (Region::Return, None)
                    } else {
                        (Region::Seq(Vec::new()), Some(Region::Return))
                    };
                    *item = MaskedItem::IfSuffix {
                        header,
                        inst_start,
                        cond_op,
                        then_body,
                        else_body,
                    };
                }
                MaskedItem::IfSuffix {
                    then_body,
                    else_body,
                    ..
                } => {
                    if unsafe_arm(then_body) || else_body.as_ref().is_some_and(unsafe_arm) {
                        return None;
                    }
                }
                MaskedItem::Region(r) => {
                    if unsafe_arm(r) {
                        return None;
                    }
                }
                MaskedItem::Barrier { .. } | MaskedItem::InstSlice { .. } => {}
            }
        }
        Some(MaskedComputePlan {
            items: flat,
            post: last_barrier + 1,
            has_exit,
        })
    }

    fn lower_block_inst_slice(
        &mut self,
        block: usize,
        start: usize,
        end: usize,
        first_in_block: bool,
    ) -> Result<(), SpirvError> {
        let blk = &self.cfg.blocks[block];
        self.last_block = Some(blk.id);
        if start >= end {
            return Ok(());
        }
        if self.w64.folded {
            return self.lower_folded_block(blk, start..end);
        }
        if first_in_block && start == 0 {
            let sub = super::cfg::BasicBlock {
                id: blk.id,
                offset: blk.offset,
                insts: blk.insts[..end].to_vec(),
                term: blk.term.clone(),
            };
            self.lower_block_body(&sub)
        } else {
            for si in &blk.insts[start..end] {
                self.exec_all = false;
                self.lower_inst(si)?;
            }
            Ok(())
        }
    }

    fn lower_masked_header(
        &mut self,
        header: usize,
        inst_start: usize,
        cond_op: &Cond,
    ) -> Result<u32, SpirvError> {
        let h_len = self.cfg.blocks[header].insts.len();
        self.lower_block_inst_slice(header, inst_start, h_len, inst_start == 0)?;
        Ok(self.eval_branch_cond_in_block(cond_op, Some(header)))
    }

    fn lower_masked_item(
        &mut self,
        item: &MaskedItem,
        walk: HalfWalk<'_>,
        cont_live: Option<Continuation<'_>>,
        after_has_code: bool,
    ) -> Result<bool, SpirvError> {
        match item {
            MaskedItem::InstSlice {
                block,
                start,
                end,
                first_in_block,
            } => {
                self.lower_block_inst_slice(*block, *start, *end, *first_in_block)?;
                Ok(false)
            }
            MaskedItem::IfSuffix {
                header,
                inst_start,
                cond_op,
                then_body,
                else_body,
            } => {
                let cond = self.lower_masked_header(*header, *inst_start, cond_op)?;
                let arms = [Some(then_body), else_body.as_ref()];
                let (merge_lbl, ended) = self.w64_arms(cond, arms, |ctx, arm| {
                    ctx.lower_region_local_half_rec(arm, walk, cont_live, after_has_code)
                })?;
                self.b.label(merge_lbl);
                if ended {
                    self.b.emit(OP_UNREACHABLE, &[]);
                    return Ok(true);
                }
                self.invalidate_cache();
                Ok(false)
            }
            MaskedItem::Region(r) => {
                self.lower_region_local_half_rec(r, walk, cont_live, after_has_code)
            }
            MaskedItem::Barrier { .. } | MaskedItem::ExitBranch { .. } => unreachable!(),
        }
    }

    pub(crate) fn lower_masked_w64_compute(
        &mut self,
        plan: &MaskedComputePlan,
    ) -> Result<(), SpirvError> {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let wg = self.b.const_u32(SCOPE_WORKGROUP);
        let sem_ar = self
            .b
            .const_u32(MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_WORKGROUP_MEMORY);

        let w64 = &self.w64.plan;
        if w64.active && w64.max_waves > 1 && !w64.independent_pairs && !w64.needs_sync && w64.exchanges {
            self.w64.plan.needs_sync = true;
            self.w64_init_pair_sync(u32_ty);
        }

        let block_yields = self.w64_block_yields();
        let local_meta = (self.w64.active() && !self.w64.folded)
            .then(|| CoopLocalMeta::new(self.cfg, self.w64.plan, &self.lane_regs));
        let walk = HalfWalk {
            yields: &block_yields,
            meta: local_meta.as_ref(),
        };
        let entry_after = |from: usize| {
            plan.items[from..]
                .iter()
                .find_map(MaskedItem::entry_block)
                .flatten()
        };

        let cf = self.b.const_bool(false);
        let exited_var = self.b.local_var_init(bool_ty, cf);
        let mut guard_active = false;

        // Keep `coop_barrier = true` through `pre_steps` so `loop_turn_impl` breaks out of guarded
        // loops rather than emitting `OpReturn` before trailing top-level workgroup barriers.
        let prev_coop = self.w64.plan.coop_barrier;
        let res: Result<(), SpirvError> = (|| {
            let run_guarded = |ctx: &mut Self,
                               guard: bool,
                               f: &mut dyn FnMut(&mut Self) -> Result<(), SpirvError>|
             -> Result<(), SpirvError> {
                if !guard {
                    return f(ctx);
                }
                let ex = ctx.b.load(bool_ty, exited_var);
                let alive = ctx.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[ex]);
                let merge_lbl = ctx.w64_open(alive);
                ctx.invalidate_cache();
                f(ctx)?;
                ctx.w64_close(merge_lbl);
                ctx.invalidate_cache();
                Ok(())
            };
            for (k, item) in plan.items[..plan.post].iter().enumerate() {
                match item {
                    MaskedItem::Barrier { .. } => {
                        self.w64_lds_written = false;
                        self.w64_lds_read = false;
                        self.b.emit(OP_CONTROL_BARRIER, &[wg, wg, sem_ar]);
                        self.invalidate_cache();
                    }
                    MaskedItem::ExitBranch {
                        header,
                        inst_start,
                        cond_op,
                        exit_on_true,
                    } => {
                        run_guarded(self, guard_active, &mut |ctx| {
                            let cond = ctx.lower_masked_header(*header, *inst_start, cond_op)?;
                            let did_exit = if *exit_on_true {
                                cond
                            } else {
                                ctx.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[cond])
                            };
                            let cur = ctx.b.load(bool_ty, exited_var);
                            let next = ctx.b.emit_res(OP_LOGICAL_OR, bool_ty, &[cur, did_exit]);
                            ctx.b.store(exited_var, next);
                            Ok(())
                        })?;
                        guard_active = true;
                    }
                    _ => {
                        let cl = local_meta
                            .as_ref()
                            .and_then(|lm| entry_after(k + 1).map(|b| lm.entry(b)));
                        run_guarded(self, guard_active, &mut |ctx| {
                            ctx.lower_masked_item(item, walk, cl, true).map(|_| ())
                        })?;
                    }
                }
            }
            if plan.has_exit {
                let ex = self.b.load(bool_ty, exited_var);
                let cont_lbl = self.w64_open(ex);
                self.emit_epilogue_return();
                self.b.label(cont_lbl);
                self.invalidate_cache();
            }
            self.w64.plan.coop_barrier = false;
            for (k, item) in plan.items.iter().enumerate().skip(plan.post) {
                let after_has_code = plan.items[k + 1..].iter().any(|x| match x {
                    MaskedItem::Region(r) => !region_is_empty(r) && !self.region_is_trivial_exit(r),
                    MaskedItem::InstSlice { start, end, .. } => start < end,
                    _ => true,
                });
                let cl = local_meta.as_ref().map(|lm| {
                    entry_after(k + 1).map_or_else(|| lm.on_return(), |b| lm.entry(b))
                });
                if self.lower_masked_item(item, walk, cl, after_has_code)? {
                    return Ok(());
                }
            }
            self.emit_epilogue_return();
            Ok(())
        })();
        self.w64.plan.coop_barrier = prev_coop;
        res
    }

    pub(crate) fn lower_structured_paired_w64(
        &mut self,
        region: &Region,
    ) -> Result<bool, SpirvError> {
        if self.w64.folded {
            return self.lower_region(region);
        }
        if self.b.project_masks && self.opts.nvk_waves() && !self.cfg.uses_dynamic_vgprs
            && !self.coherent && self.opts.variants.is_none()
            && (self.opts.vgprs == 0 || self.cfg.max_vgpr <= self.opts.vgprs)
        {
            let mut candidates = self.warp_candidates(region);
            loop {
                let ballots = compute_local_ballots(self.cfg, &self.lane_regs, Some(&self.w64.guards));
                let mut removed = false;
                candidates.retain(|(header, votes)| {
                    if votes.iter().all(|at| ballots.contains(at)) {
                        true
                    } else {
                        removed |= self.w64.guards.remove(header);
                        false
                    }
                });
                if !removed {
                    self.w64.local_ballots = ballots;
                    break;
                }
            }
        }
        let block_yields = self.w64_block_yields();
        if !region_has_yield(region, &block_yields) {
            return self.lower_region(region);
        }
        let local_meta = CoopLocalMeta::new(self.cfg, self.w64.plan, &self.lane_regs);
        let walk = HalfWalk {
            yields: &block_yields,
            meta: Some(&local_meta),
        };
        self.lower_region_local_half_rec(region, walk, Some(local_meta.on_return()), false)
    }

    fn region_is_trivial_exit(&self, r: &Region) -> bool {
        match r {
            Region::Return => true,
            Region::End(b) => self.cfg.blocks[*b].insts.is_empty(),
            Region::Seq(v) => !v.is_empty() && v.iter().all(|x| self.region_is_trivial_exit(x)),
            _ => false,
        }
    }

    fn w64_yield_reason(&self, inst: &Instruction) -> Option<&'static str> {
        if self.w64.folded {
            return active_barrier(inst, &self.barriers_left_out).then_some("s_barrier");
        }
        inst_yield_reason(
            inst,
            &self.w64.plan,
            &self.lane_regs,
            &self.w64.uniform_readfirstlanes,
            &self.w64.local_ballots,
            &self.barriers_left_out,
        )
    }

    pub(super) fn w64_block_yields(&self) -> Vec<bool> {
        self.cfg
            .blocks
            .iter()
            .map(|blk| {
                blk.insts
                    .iter()
                    .any(|inst| self.w64_yield_reason(inst).is_some())
            })
            .collect()
    }

    fn w64_half_run(
        &self,
        walk: HalfWalk<'_>,
        items: &[Region],
        cont_live: Option<Continuation<'_>>,
        suffix: bool,
    ) -> Option<(usize, LocalHalfMeta)> {
        let meta = walk.meta?;
        if !items.iter().any(|r| region_has_yield(r, walk.yields)) {
            return None;
        }
        let mut env = CoopLocalEnv {
            cfg: self.cfg,
            meta,
            lane_regs: &self.lane_regs,
            uniform_rfl: &self.w64.uniform_readfirstlanes,
            exec_in: &self.exec_in,
            allow_early_exit: false,
            tracker: HalfTracker::new(),
        };
        let mut exits = CoopLocalEnv {
            allow_early_exit: true,
            tracker: HalfTracker::new(),
            ..env
        };
        if suffix
            && !items
                .iter()
                .any(|r| region_has_active_barrier(self.cfg, r, &self.barriers_left_out))
            && let Some(half) = exits.check_local_half_suffix_with_exits(items, walk.yields)
        {
            return Some((items.len(), half));
        }
        env.find_local_half_prefix(items, walk.yields, cont_live)
    }

    fn lower_w64_run(
        &mut self,
        items: &[Region],
        half: Option<&LocalHalfMeta>,
    ) -> Result<bool, SpirvError> {
        let saved = half.map(|meta| {
            (
                std::mem::replace(&mut self.w64_local_half, true),
                std::mem::replace(&mut self.w64_local_scc64, meta.scc64.clone()),
                std::mem::replace(
                    &mut self.w64_guarded_waterfalls,
                    meta.guarded_waterfalls.clone(),
                ),
                std::mem::replace(
                    &mut self.w64_local_vcc_branches,
                    meta.local_vcc_branches.clone(),
                ),
            )
        });
        let mut res = Ok(false);
        for item in items {
            res = self.lower_region(item);
            if !matches!(res, Ok(false)) {
                break;
            }
        }
        if let Some((local_half, scc64, waterfalls, vcc_branches)) = saved {
            self.w64_local_half = local_half;
            self.w64_local_scc64 = scc64;
            self.w64_guarded_waterfalls = waterfalls;
            self.w64_local_vcc_branches = vcc_branches;
        }
        res
    }

    fn lower_region_local_half_rec(
        &mut self,
        region: &Region,
        walk: HalfWalk<'_>,
        cont_live: Option<Continuation<'_>>,
        after_has_code: bool,
    ) -> Result<bool, SpirvError> {
        if walk.meta.is_none() || !region_has_yield(region, walk.yields) {
            return self.lower_region(region);
        }
        let single = std::slice::from_ref(region);
        if matches!(region, Region::If { .. } | Region::Loop(_))
            && let Some((_, half)) = self.w64_half_run(walk, single, cont_live, !after_has_code)
        {
            return self.lower_w64_run(single, Some(&half));
        }
        match region {
            Region::Seq(items) => {
                let mut i = 0usize;
                while i < items.len() {
                    if let Some((len, half)) =
                        self.w64_half_run(walk, &items[i..], cont_live, !after_has_code)
                    {
                        if self.lower_w64_run(&items[i..i + len], Some(&half))? {
                            return Ok(true);
                        }
                        i += len;
                        continue;
                    }
                    let rest_has_code = after_has_code
                        || items[i + 1..]
                            .iter()
                            .any(|r| !region_is_empty(r) && !self.region_is_trivial_exit(r));
                    let next_live = walk.after(&items[i + 1..], cont_live);
                    if self.lower_region_local_half_rec(
                        &items[i],
                        walk,
                        next_live,
                        rest_has_code,
                    )? {
                        return Ok(true);
                    }
                    i += 1;
                }
                Ok(false)
            }
            Region::If {
                header,
                cond_op,
                then_body,
                else_body,
            } => {
                self.lower_block_body(&self.cfg.blocks[*header])?;
                let then_empty = self.region_is_empty(then_body);
                let else_empty = else_body
                    .as_deref()
                    .is_none_or(|er| self.region_is_empty(er));
                if then_empty && else_empty {
                    return Ok(false);
                }
                if self.w64.guards.contains(header)
                    && let Some((arm, active)) = self.lane_domain(*header, then_body, else_body.as_deref())
                {
                    return self.emit_lanes(arm, active, crate::gfx10::effects::Vgprs::NONE);
                }
                let _tally = super::op_tally::branch(*cond_op);
                let cond = self.eval_branch_cond_in_block(cond_op, Some(*header));
                self.lower_if_arms(
                    cond,
                    then_empty,
                    else_empty,
                    |ctx| {
                        ctx.lower_region_local_half_rec(then_body, walk, cont_live, after_has_code)
                    },
                    |ctx| {
                        ctx.lower_region_local_half_rec(
                            else_body.as_deref().expect("checked non-empty"),
                            walk,
                            cont_live,
                            after_has_code,
                        )
                    },
                )
            }
            Region::Loop(body) => {
                let body_cont_live = walk.at(body);
                self.lower_loop_with(body, |ctx| {
                    ctx.lower_region_local_half_rec(body, walk, body_cont_live, true)
                })
            }
            _ => self.lower_region(region),
        }
    }
}

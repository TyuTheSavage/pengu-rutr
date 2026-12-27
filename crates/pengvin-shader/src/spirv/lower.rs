
mod waterfall;
mod folded;
mod gather;
mod lane_path;
mod uniform;
mod lanes;
mod threads;
mod mask_ops;

use crate::spirv::cfg::Cond;
use std::collections::{BTreeMap, HashMap, HashSet};

use crate::gfx10::effects::{self, Effects, Sgprs};
use crate::gfx10::{Encoding, Fields, Instruction, NULL, Operand};
use crate::native::export_slots;

pub(crate) fn inline_const(code: u8) -> Option<u32> {
    crate::gfx10::inline(code, 32).map(|n| n as u32)
}

use super::builder::{Builder, StructKind};
use super::cfg::{BasicBlock, Cfg, CfgPlan, Region, SmRegion, SmTail};
use super::exact::Counts;
use super::ops::*;
use super::pcrel::CodeReads;
use super::{CompiledShader, MeshTopology, ShaderOptions, ShaderStage, SpirvError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum RegKey {
    S(u8),
    V(u8),
    M(u8),
    Upper(u8),
    Scc,
    ExecLane,
    UpperExec,
}

#[derive(Clone, Copy)]
pub(crate) struct CachedSBufferVSharp {
    pub base_lo: u32,
    pub hi16: u32,
    pub unstrided: u32,
    pub scaled_lo: u32,
    pub scaled_hi: u32,
    pub limit_lo: u32,
}

#[derive(Clone, Copy)]
pub(crate) enum TableCbvSlot {
    Native { desc_var: u32 },
    Software { base_var: u32, limit_var: u32 },
}

/// The registers a region wrote, so the dominator cache drops what the region changed.
#[derive(Default, Clone, Copy)]
pub(crate) struct WrittenRegs {
    sgpr: [u64; 2],
    mask: [u64; 2],
    vgpr: [u64; 4],
    upper: [u64; 4],
    scc: bool,
}

impl WrittenRegs {
    #[inline]
    pub(crate) fn set_sgpr(&mut self, code: u8) {
        let idx = usize::from(code & 0x7F);
        self.sgpr[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    pub(crate) fn set_mask(&mut self, code: u8) {
        self.mask[usize::from(code >> 6 & 1)] |= 1u64 << (code & 63);
    }

    #[inline]
    pub(crate) fn has_mask(&self, code: u8) -> bool {
        self.mask[usize::from(code >> 6 & 1)] >> (code & 63) & 1 != 0
    }

    #[inline]
    pub(crate) fn has_sgpr(&self, code: u8) -> bool {
        let idx = usize::from(code & 0x7F);
        (self.sgpr[idx >> 6] >> (idx & 63)) & 1 != 0
    }

    #[inline]
    pub(crate) fn set_vgpr(&mut self, reg: u8) {
        let idx = usize::from(reg);
        self.vgpr[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    pub(crate) fn has_vgpr(&self, reg: u8) -> bool {
        let idx = usize::from(reg);
        (self.vgpr[idx >> 6] >> (idx & 63)) & 1 != 0
    }

    #[inline]
    fn set_upper(&mut self, reg: u8) {
        self.upper[usize::from(reg >> 6)] |= 1u64 << (reg & 63);
    }

    fn has_upper(&self, reg: u8) -> bool {
        self.upper[usize::from(reg >> 6)] >> (reg & 63) & 1 != 0
    }

    #[inline]
    pub(crate) fn set_all_vgprs(&mut self) {
        self.upper = [!0; 4];
        self.vgpr = [u64::MAX; 4];
    }

    #[inline]
    pub(crate) fn set_scc(&mut self) {
        self.scc = true;
    }

    #[inline]
    pub(crate) fn union_with(&mut self, other: &WrittenRegs) {
        self.sgpr[0] |= other.sgpr[0];
        self.sgpr[1] |= other.sgpr[1];
        self.mask[0] |= other.mask[0];
        self.mask[1] |= other.mask[1];
        self.vgpr[0] |= other.vgpr[0];
        self.vgpr[1] |= other.vgpr[1];
        self.vgpr[2] |= other.vgpr[2];
        self.vgpr[3] |= other.vgpr[3];
        for (word, other) in self.upper.iter_mut().zip(other.upper) {
            *word |= other;
        }
        self.scc |= other.scc;
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum LaneBoolMode {
    FullBallot,
    LocalOnly,
    RegionPhiOnly,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum SaluMask {
    #[default]
    Scalar,
    Cache,
    Elide,
}

#[derive(Clone, Copy, Default)]
struct MaskStep {
    dst: Option<u8>,
    salu: SaluMask,
    scalar: Sgprs,
    live: Sgprs,
}

impl MaskStep {
    fn mode(self, wave64: bool, region: Option<&Self>) -> LaneBoolMode {
        let Some(c) = self.dst else { return LaneBoolMode::FullBallot };
        let pair = Sgprs::pair(c, wave64);
        if self.scalar.overlaps(pair) {
            LaneBoolMode::FullBallot
        } else if self.live.overlaps(pair) && region.is_some_and(|end| end.live.overlaps(pair)) {
            LaneBoolMode::RegionPhiOnly
        } else {
            LaneBoolMode::LocalOnly
        }
    }
}

fn lane_mask_reg(code: usize, wave64: bool) -> bool {
    code < 108 && (!wave64 || code < 107)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SaluBoolKind {
    Mov,
    Not,
    And,
    Or,
    Xor,
    AndN2,
    OrN2,
    Nand,
    Nor,
    Xnor,
}

impl SaluBoolKind {
    pub(crate) fn writes_scc(self) -> bool {
        !matches!(self, Self::Mov)
    }

    pub(crate) fn is_unary(self) -> bool {
        matches!(self, Self::Mov | Self::Not)
    }
}

pub(crate) fn classify_salu_bool(name: &str, wave64: bool) -> Option<SaluBoolKind> {
    let base = if wave64 {
        name.strip_suffix("_b64")?
    } else {
        name.strip_suffix("_b32")?
    };
    match base {
        "s_mov" => Some(SaluBoolKind::Mov),
        "s_not" => Some(SaluBoolKind::Not),
        "s_and" => Some(SaluBoolKind::And),
        "s_or" => Some(SaluBoolKind::Or),
        "s_xor" => Some(SaluBoolKind::Xor),
        "s_andn2" => Some(SaluBoolKind::AndN2),
        "s_orn2" => Some(SaluBoolKind::OrN2),
        "s_nand" => Some(SaluBoolKind::Nand),
        "s_nor" => Some(SaluBoolKind::Nor),
        "s_xnor" => Some(SaluBoolKind::Xnor),
        _ => None,
    }
}

fn operand_has_lane_bool(
    op: &Operand,
    avail: Sgprs,
    wave64: bool,
    can_use_exec_bit: bool,
) -> Option<bool> {
    // Returns `Some(uses_cache)` where `uses_cache` is true if this operand is a cached SGPR or EXEC.
    match *op {
        Operand::Scalar { code, .. } if code == 126 && can_use_exec_bit => Some(true),
        Operand::Scalar { code, .. } if lane_mask_reg(usize::from(code), wave64) => {
            avail.has(usize::from(code)).then_some(true)
        }
        Operand::Const(128) | Operand::Const(193) | Operand::Literal(0) => Some(false),
        Operand::Literal(u32::MAX) if !wave64 => Some(false),
        _ => None,
    }
}

fn salu_bool_dst_and_srcs(
    inst: &Instruction,
    wave64: bool,
) -> Option<(SaluBoolKind, u8, Operand, Option<Operand>)> {
    let name = inst.name()?;
    let kind = classify_salu_bool(name, wave64)?;
    let Fields::Sop { dst, src, .. } = inst.fields(wave64) else {
        return None;
    };
    let Some(Operand::Scalar { code, .. }) = dst else {
        return None;
    };
    if code == NULL || !lane_mask_reg(usize::from(code), wave64) {
        return None;
    }
    let s0 = src.first().copied()?;
    let s1 = if kind.is_unary() {
        None
    } else {
        Some(src.get(1).copied()?)
    };
    Some((kind, code, s0, s1))
}

struct MeshGrid {
    group: u32,
    start: u32,
    join: u32,
}

pub(crate) struct LoweringCtx<'a> {
    pub b: Builder,
    pub cfg: &'a Cfg,
    pub opts: &'a ShaderOptions,
    pub wave64: bool,

    sgpr_vars: [Option<u32>; 128],
    vertex_origins: [Option<u32>; 128],
    tracks_vertex_origin: [bool; 128],
    vgpr_vars: [Option<u32>; 256],
    pub(super) vgpr_array_var: Option<u32>,
    vgpr_array_len: u32,
    scc_var: u32,

    pub(super) cache: HashMap<RegKey, u32>,
    pub(super) mbcnt_low: Option<(u32, u32, u32)>,
    /// The translation flushes f32 denormal outputs itself: the host cannot declare
    /// `DenormFlushToZero` for f32 alone and has no probed partial hardware FTZ.
    pub(super) flush_f32: bool,
    /// The translation flushes dirty f32 inputs via `fp_clean` whenever `DenormFlushToZero` is not
    /// declared. Under probed partial hardware FTZ this stays enabled so preserving ops
    /// (`min`/`max`/`med3`/`floor`/`ceil`/`fract`) and any driver constant-folding to algebraic
    /// identities (`* 1.0`, `- 0.0`, `fma`) can never see or forward a denormal input.
    pub(super) flush_f32_inputs: bool,
    pub(super) card_math: bool,
    pub(super) exact_at: HashSet<usize>,
    pub(super) steps: bool,
    pub(super) half_floats: HashMap<u32, [Option<u32>; 2]>,
    pub(super) extends_signs: bool,
    pub(super) fp_clean: super::fp_clean::FpClean,
    pub(super) flushed_f32: HashMap<(u32, u32), u32>,
    pub(super) flush_alias: HashMap<u32, u32>,
    /// Fused results written unsettled, each owed its FLT_MIN decision when the group closes.
    pub(super) fused_group: Vec<super::valu::PendingFused>,
    pub(super) fused_any: Option<u32>,
    pub(super) fused_grouping: bool,
    pub(crate) nvidia_shapes: bool,
    pub(super) compact_lanes: bool,
    written_track: Vec<WrittenRegs>,
    pub(crate) sbuffer_vsharp_cache: HashMap<[u32; 3], CachedSBufferVSharp>,
    pub(super) inline_gather_format: bool,
    pub(super) loop_format: Option<([usize; 2], u8, super::mem::TypedVSharp)>,
    pub(super) loop_xor: Option<(usize, u8)>,
    pub(super) tsharp_cache: HashMap<[u32; 3], [u32; 2]>,
    pub(super) tsharps: super::tsharp::Tsharps,
    /// The card's word beside the console's, for a register that holds a moved word of a loaded T#, or a word of a
    /// loaded buffer descriptor.
    pub(super) card_words: [Option<u32>; 128],

    subgroup_local_id_var: Option<u32>,
    workgroup_id_var: Option<u32>,
    mesh_grid: Option<MeshGrid>,
    local_invocation_id_var: Option<u32>,
    local_invocation_index_var: Option<u32>,
    lds_var: Option<u32>,
    pub lds_dwords: u32,
    s45_material: bool,
    material_table: Option<u32>,
    s46_raymarch: bool,
    s83_bloom: bool,
    s49_injection: bool,
    s28_exposure: Option<[u32; 7]>,
    gather_entry: Option<gather::Entry>,
    gather: Option<Box<gather::Gather>>,
    pub(super) lds_sink: bool,
    pub(super) lds_bounded: bool,
    pub(super) tree_key: Option<u32>,
    pub(super) child_secondary: Option<u32>,
    pub(super) child_root: Option<[u32; 5]>,
    pub(super) raw_reflections: Option<&'static super::raw_reflections::Edits>,
    pub(super) raw_pixel: Option<u32>,
    pub(super) tree_near: Option<u32>,
    scratch_var: Option<u32>,
    scratch_dwords: u32,

    pub(crate) ps_plan: super::psin::PsPlan,
    opaque_exports: bool,
    ps_color_outputs: BTreeMap<(u8, u8), u32>,
    ps_depth_out: Option<u32>,
    ps_stencil_out: Option<u32>,
    ps_sample_mask_out: Option<u32>,
    vs_pos_out: Option<u32>,
    vs_clip_out: Option<u32>,
    vs_cull_out: Option<u32>,
    vs_param_outputs: BTreeMap<u8, u32>,
    mesh_stream: Option<(super::MeshStream, super::mesh_stream::Place)>,
    mesh_pos_out: Option<u32>,
    mesh_prim_indices_out: Option<u32>,
    mesh_cull_prim_out: Option<u32>,
    mesh_draw_out: Option<(u32, u32)>,
    mesh_param_outputs: BTreeMap<u8, u32>,
    mesh_outputs_set: bool,
    subgroup_id_var: Option<u32>,
    shared_vgpr_var: Option<u32>,
    frag_coord_var: Option<u32>,
    pub(crate) barriers_left_out: HashSet<usize>,
    pub(crate) resource_barrier_memory: u32,
    pub(crate) ray_nodes_fn: Option<u32>,
    pub(crate) formatted_load_x_fn: [Option<u32>; 3],
    pub(crate) turns_fn: Option<u32>,
    num_workgroups_var: Option<u32>,

    pub uses_raw_desc: bool,
    pub uses_bvh64: bool,
    pub uses_demote: bool,

    pub(crate) pc_var: Option<u32>,
    pub(crate) loops: Vec<(u32, u32, bool)>,
    pub(crate) exit_var: Option<u32>,
    pub(super) loop_spending: super::loop_cap::LoopSpending,
    pub(crate) lane_gate: Option<u32>,
    pub(crate) lane_regs: HashMap<u8, super::execflow::LaneReg>,
    pub(super) saved_lane_reads: HashSet<usize>,
    lane_slots: HashMap<(u8, u8), u32>,
    pub(crate) reductions: HashMap<usize, super::reduce::Reduction>,
    pub(crate) lane_live: Option<(u32, u32)>,
    pub(super) selected_addend: Option<(usize, u32)>,
    pub(super) scalar_cache_only: bool,
    pub(super) nvk_loads: super::nvk::Loads,
    pub(super) apart: effects::Sgprs,
    pub(super) coherent: bool,
    pub(super) software_only: bool,
    pub(crate) at: u32,
    pub(crate) valu_name: &'static str,
    pub(crate) exec_in: Vec<super::execflow::ExecState>,
    pub(super) vgpr_live_in: Vec<effects::Vgprs>,
    vgpr_live_out: Vec<effects::Vgprs>,
    vgpr_obs_out: Vec<effects::Vgprs>,
    sgpr_live_in: Vec<super::cfg::LiveScalars>,
    lane_domains: Vec<lanes::Active>,
    thread_masks: Option<std::rc::Rc<super::thread_masks::ThreadMasks>>,
    here: Vec<usize>,
    follow: Option<usize>,
    thread_loops: Vec<threads::ThreadLoop>,
    mask_views: Option<std::rc::Rc<super::mask_views::MaskViews>>,
    mask_vars: [Option<u32>; 128],
    mask_slots: HashMap<(u8, u8), u32>,
    region_masks: Vec<(u8, bool)>,
    cursor: Option<usize>,
    sgpr_live_out: Vec<super::cfg::LiveScalars>,
    pub(super) scalar_triples: HashSet<(usize, usize)>,
    pub(super) checked_images: HashSet<usize>,

    unmasked_vgprs: Option<[u64; 4]>,
    pub(crate) exec_all: bool,
    /// EXEC is the one the pixels started with: only helpers are off.
    pub(super) exec_live: bool,
    covered_exports: HashSet<usize>,
    pub(super) entry_quads: bool,
    pub(crate) exec_nonempty: bool,
    pub(crate) in_region: bool,
    region_ballots: HashMap<u32, (u32, u8, bool)>,
    pub(crate) region_pending: BTreeMap<u8, (u32, u8, bool, bool)>,
    region_local_killed: Vec<u8>,
    pub(crate) lane_bool_cache: HashMap<u8, u32>,
    pub(crate) lane_bool_pass_active: bool,
    pub(crate) cur_lane_bool_mode: LaneBoolMode,
    pub(super) salu_mask: SaluMask,
    pub(crate) active_subgroup_mask: Option<(u32, u32)>,
    pub(super) native_lane_predicates: bool,
    region_coop_vars: Vec<(u32, u32)>,
    region_coop_pred_vars: Vec<u32>,
    region_unmapped: Option<u8>,
    pub(super) literal_samplers: HashMap<usize, super::execflow::Sampler>,
    pub(crate) indexed_literal_samplers: Vec<([u32; 4], bool, u32)>,
    pub(super) indexed_img_load_fns: HashMap<(u8, bool, bool, Option<bool>, bool), u32>,
    pub(crate) indexed_img_store_fns: HashMap<(u32, bool, bool, bool), u32>,
    pub(super) indexed_img_resinfo_fns: HashMap<(u8, bool, Option<bool>, bool), u32>,
    pub(crate) fused_tiny_fn: Option<u32>,
    pub(crate) fma_odd_fn: Option<u32>,
    pub(crate) log2_fn: Option<u32>,
    pub(crate) quads: bool,

    pub fmt_table_var: Option<u32>,
    pub texel_table_var: [Option<u32>; 2],
    pub norm_inv_var: Option<u32>,
    pub norm_scale_var: Option<u32>,
    pub card_fmt_var: [Option<u32>; 2],
    pub typed_fmt_var: Option<u32>,
    pub(super) guarded_formats: Vec<super::mem::GuardedFormat>,
    pub(super) block_index_windows: HashMap<(u32, [u32; 4], Option<u8>, usize), super::mem::MeshIndexWindow>,
    half_rounds: HashMap<usize, super::rounding::Rounds>,
    pub(crate) half_by_variable: bool,
    round_half_var: Option<u32>,
    pub(crate) harness: Option<super::harness::State>,

    pub(super) code: &'a CodeReads,
    code_var: Option<u32>,
    pub(super) code_space: bool,
    pub(crate) plan: &'a super::task::Plan,
    pub(super) space: super::task::Space,
    task: super::task::Vars,
    pub(crate) table_cbv: super::table_cbv::TableCbvPlan,
    pub(super) table_views: super::table_cbv::Views,
    pub(super) addresses: HashMap<usize, super::offsets::Address>,
    pub(super) steady_loads: HashSet<usize>,
    pub(super) sampled_loads: HashSet<usize>,
    pub(super) even_buffers: HashMap<usize, super::origins::Even>,
    pub(super) descriptor_loads: HashSet<usize>,
    pub(super) whole_images: HashSet<usize>,
    pub(super) cells: super::cells::Cells,
    pub(super) known_strides: HashMap<usize, u32>,
    pub(super) roots: super::roots::Chosen,
    pub(super) mirror: super::mirror::Plan,
    pub(super) mirror_buffers: super::mirror::buffers::Buffers,
    pub(super) cube_vars: HashMap<u16, [u32; 3]>,
    pub(super) tag_vars: HashMap<super::mirror::Place, u32>,
    pub(super) lane_scalars: bool,
    pub(super) address_facts: HashMap<usize, super::offsets::Address>,
    pub(super) windowed: HashSet<u32>,
    pub(crate) table_cbv_slots: Vec<TableCbvSlot>,
    pub(crate) buffer_modes: HashMap<usize, super::buffer_modes::KnownModes>,

    pub(crate) w64_pair_sync_fn: Option<u32>,
    pub(crate) w64: super::wave64::Wave64Vars,
    pub(crate) pending_rfl: Vec<(u8, u32)>,
    pub(crate) coop_inline_depth: u32,
    pub(crate) w64_local_half: bool,
    /// The flat `LocalSize` the group was given (`super::flat_local_size`), if any.
    pub(crate) flat_lanes: Option<u32>,
    /// The wave plan (`super::wave_plan`) runs this 64-lane program as two 32-lane subgroups:
    /// the lowering is `Wave64::Native`'s, but a subgroup is 32 lanes, not 64.
    pub(crate) wave_halves: bool,

    pub(crate) rq: &'a super::rayquery::Plan,
    pub(crate) rq_vars: Vec<Option<u32>>,
    pub(crate) rq_inited_vars: Vec<Option<u32>>,
    pub(crate) rq_merge_sel_vars: Vec<Option<u32>>,
    pub(crate) rq_merged_attr_vars: HashMap<(usize, super::rayquery::AttrKind), [u32; 4]>,
    pub(crate) rq_cur_block: Option<usize>,
    pub(crate) rq_cb_orig_block: Option<usize>,
    pub(crate) rq_cb_commit_capture: Option<(u8, usize, bool, u32)>,
    pub(crate) rq_cb_cand_tri_var: Option<u32>,
    pub(super) sun: Option<super::sun_alpha::SunTrace>,
    pub(crate) w64_local_scc64: HashSet<usize>,
    pub(crate) w64_guarded_waterfalls: HashSet<usize>,
    pub(crate) w64_local_vcc_branches: HashSet<usize>,
    pub(crate) w64_deferred_rfl: Option<super::wave64::DeferredRflCtx>,
    pub(crate) w64_hoist: Option<super::wave64::HoistCtx>,
    pub(crate) w64_hoist_flags: Vec<u32>,
    pub(crate) w64_lds_written: bool,
    pub(crate) w64_lds_read: bool,
    pub(crate) last_block: Option<usize>,
    pub(crate) halves_met: bool,
    half: Option<u8>,
    other_half: folded::Lanes,
    writes_mask: bool,
    misplaced: Option<(u32, &'static str)>,
}

/// A no-LDS group can span two CUs on RADV and a barrier wait leaves stale CU L0/K$ lines (GFX12 defaults to CU scope):
/// classes that may carry data between waves take device cache scope (`RAW_DESC_FLAG_COHERENT` / `Volatile`).
fn resource_barrier_memory(cfg: &Cfg, opts: &ShaderOptions, workgroup: [u32; 3]) -> u32 {
    let wave = if opts.wave64 { 64 } else { 32 };
    if opts.stage != ShaderStage::Compute || cfg.uses_lds || workgroup.iter().product::<u32>() <= wave {
        return 0;
    }
    let (mut reads, mut writes, mut barrier) = (0, 0, false);
    for inst in cfg.blocks.iter().flat_map(|block| &block.insts) {
        let Some(name) = inst.name() else { continue };
        barrier |= name == "s_barrier";
        let access = match inst.encoding {
            Encoding::Mubuf => name.strip_prefix("buffer_"),
            Encoding::Mtbuf => name.strip_prefix("tbuffer_"),
            Encoding::Smem => name.strip_prefix("s_buffer_"),
            Encoding::Global => name.strip_prefix("global_"),
            Encoding::Flat => name.strip_prefix("flat_"),
            Encoding::Mimg => name.strip_prefix("image_"),
            _ => None,
        };
        if let Some(access) = access {
            let memory = if inst.encoding == Encoding::Mimg { MEM_SEM_IMAGE_MEMORY } else { MEM_SEM_UNIFORM_MEMORY };
            let atomic = access.starts_with("atomic_");
            if atomic || access == "load" || access.starts_with("load_") { reads |= memory; }
            if atomic || access == "store" || access.starts_with("store_") { writes |= memory; }
        }
    }
    if barrier { reads & writes } else { 0 }
}

// S36 (`ps_light_proxy_conservative`, `db2a82ce`): trimmed GFX10 program bytes.
const S36_LIGHT_PROXY_PS_LEN: usize = 5976;
const S36_LIGHT_PROXY_PS_SHA256: [u8; 32] = [
    0x50, 0x11, 0xeb, 0x75, 0x80, 0x85, 0x65, 0x6e, 0x10, 0xfe, 0x66, 0xa6, 0x5e, 0x7e, 0x3d, 0xf6,
    0x63, 0xa0, 0x17, 0xab, 0x10, 0xec, 0xfa, 0xd7, 0x52, 0xa1, 0x93, 0x71, 0x57, 0x32, 0x90, 0x2a,
];

fn is_s36_light_proxy_ps(
    program: &[u8],
    opts: &ShaderOptions,
    native_lanes: bool,
) -> bool {
    native_lanes
        && (opts.target.fast_shaders
            || (opts.target.automatic_shaders && opts.target.gfx == super::HostGfx::Gfx10_3))
        && opts.stage == ShaderStage::Pixel
        && opts.wave64
        && matches!(
            opts.target.gfx,
            super::HostGfx::Gfx10_3 | super::HostGfx::Gfx11 | super::HostGfx::Gfx12
        )
        && !opts.target.nvidia_shapes
        && program.len() == S36_LIGHT_PROXY_PS_LEN
        && {
            use sha2::Digest;
            sha2::Sha256::digest(program)[..] == S36_LIGHT_PROXY_PS_SHA256
        }
}

struct ComputeProgram {
    len: usize,
    sha256: [u8; 32],
    workgroup_size: [u32; 3],
    rsrc2: u32,
    vgprs: u16,
    lds_bytes: u32,
    user_sgprs: u8,
    cbvs: &'static [(u32, u32, u8)],
}

impl ComputeProgram {
    fn is(&self, program: &[u8], opts: &ShaderOptions) -> bool {
        use sha2::Digest;

        opts.variants.is_none()
            && self.matches_abi(program, opts)
            && sha2::Sha256::digest(program)[..] == self.sha256
    }

    fn matches_abi(&self, program: &[u8], opts: &ShaderOptions) -> bool {
        use crate::native::{ResourceType, RootType, UsedResource};

        program.len() == self.len
            && opts.stage == ShaderStage::Compute
            && opts.workgroup_size == self.workgroup_size
            && opts.compute_rsrc2 == self.rsrc2
            && opts.vgprs == self.vgprs
            && opts.lds_bytes == self.lds_bytes
            && opts.scratch_bytes == 0
            && opts.user_sgpr_count == self.user_sgprs
            && opts.user_sgpr_base == 0
            && opts.float_mode == 0xc0
            && opts.entry_point == "main"
            && !opts.dispatch_threads
            && !opts.full_buffers
            && opts.table_cbvs.len() == self.cbvs.len()
            && opts.table_cbvs.iter().zip(self.cbvs).all(|(used, &(table_offset_dwords, lower_bound, slot))| {
                *used
                    == UsedResource {
                        kind: ResourceType::Cbv,
                        root: RootType::Table,
                        table_offset_dwords,
                        lower_bound,
                        stride: 0,
                        dwords: 4,
                        user_data: 4 + slot,
                        slot,
                    }
            })
    }
}

// CS_ScreenProbes_Inject (ea6671fd). Only this program has the three
// consecutive LDS reads and register assignments used by load_probe_record.
const S49_INJECTION: ComputeProgram = ComputeProgram {
    len: 7808,
    sha256: [
        0x64, 0xe2, 0x59, 0x16, 0xae, 0x02, 0x0a, 0x1f, 0x27, 0x20, 0xd0, 0xe2, 0x53, 0x2c, 0x8c, 0x6a,
        0xca, 0x8b, 0xfc, 0xd9, 0x3e, 0xe9, 0x64, 0xc7, 0x7d, 0xe5, 0x71, 0x18, 0x27, 0x94, 0xf8, 0x7b,
    ],
    workgroup_size: [8, 8, 1],
    rsrc2: 0x30890,
    vgprs: 64,
    lds_bytes: 3072,
    user_sgprs: 8,
    cbvs: &[(984, 11, 0), (128, 19, 1), (136, 0, 1), (144, 3, 1)],
};

// CS_BloomDownsampleKaris (7c125902). Only this program has the LDS address proof below.
const S83_BLOOM: ComputeProgram = ComputeProgram {
    len: 1408,
    sha256: [
        0x45, 0xf0, 0x0b, 0xc2, 0xf5, 0x73, 0x55, 0xb8, 0x26, 0xae, 0x0f, 0x73, 0x7d, 0xfd, 0xac, 0x4b,
        0x7a, 0xc3, 0xed, 0x2b, 0x8c, 0x93, 0xd6, 0x07, 0x0d, 0x29, 0x77, 0xb7, 0xb9, 0x64, 0xf2, 0x19,
    ],
    workgroup_size: [16, 16, 1],
    rsrc2: 0x80d8c,
    vgprs: 64,
    lds_bytes: 8192,
    user_sgprs: 6,
    cbvs: &[(32, 20, 1)],
};

pub(super) fn is_s45_material(program: &[u8], opts: &ShaderOptions) -> bool {
    use sha2::{Digest, Sha256};

    const SHA256: [u8; 32] = [
        0xaf, 0x5c, 0x80, 0x36, 0x6b, 0xdb, 0xfe, 0x97, 0x20, 0xe4, 0x34, 0x94, 0x25, 0xad, 0xad, 0x3b,
        0xcf, 0x33, 0x57, 0xdb, 0x68, 0x9a, 0x81, 0x98, 0x02, 0xaa, 0x93, 0x10, 0xb1, 0xab, 0x04, 0xe1,
    ];
    !opts.target.automatic_shaders
        && s45_material_options(opts)
        && program.len() == 14528
        && Sha256::digest(program)[..] == SHA256
}

/// What the material translation asks of its options. Under Auto it stays out: it is not timed there.
pub(super) fn s45_material_options(opts: &ShaderOptions) -> bool {
    use crate::native::{ResourceType, RootType, UsedResource};

    opts.target.fast_shaders
        && opts.stage == ShaderStage::Compute
        && opts.workgroup_size == [64, 1, 1]
        && opts.compute_rsrc2 == 0x194
        && opts.vgprs == 72
        && opts.lds_bytes == 0
        && opts.scratch_bytes == 0
        && opts.user_sgpr_count == 10
        && opts.user_sgpr_base == 0
        && opts.float_mode == 0xc0
        && opts.entry_point == "main"
        && !opts.dispatch_threads
        && !opts.full_buffers
        && opts.variants.is_none()
        && opts.wave64
        && opts.harness.is_none()
        && opts.probe.is_none()
        && opts.card_range.is_none()
        && opts.card_check.is_none()
        && (opts.target.nvk_ir && opts.compute_ssa()
            || opts.target.native_lanes() && matches!(opts.target.gfx, super::HostGfx::Gfx11 | super::HostGfx::Gfx12))
        && opts.table_cbvs.as_slice()
            == [(1376, 15, 0), (1392, 6, 0), (1416, 11, 0), (1424, 5, 0), (64, 0, 1)].map(
                |(table_offset_dwords, lower_bound, slot)| UsedResource {
                    kind: ResourceType::Cbv,
                    root: RootType::Table,
                    table_offset_dwords,
                    lower_bound,
                    stride: 0,
                    dwords: 4,
                    user_data: 4 + slot,
                    slot,
                },
            )
}

// CS_ReconstructRaymarchClassifiedNoAlpha (5633f1ab), including both offset tables.
const S46_RAYMARCH: ComputeProgram = ComputeProgram {
    len: 13376,
    sha256: [
        0xb0, 0xb9, 0x53, 0x9a, 0x12, 0xdc, 0xb4, 0x3f, 0x36, 0x51, 0xfa, 0xeb, 0xb7, 0xe3, 0x99, 0x16,
        0xe3, 0xf1, 0x16, 0x6f, 0x36, 0xec, 0x3a, 0xef, 0x2a, 0x59, 0x27, 0x89, 0xd4, 0x08, 0x25, 0x30,
    ],
    workgroup_size: [8, 8, 1],
    rsrc2: 0x2088e,
    vgprs: 96,
    lds_bytes: 2048,
    user_sgprs: 7,
    cbvs: &[(792, 10, 0), (808, 11, 0), (824, 13, 0), (208, 18, 1), (216, 0, 1)],
};

// CS_ComputeLuminanceBilateralGrid (c70680dd). The offsets, dead temporaries
// and 64x64 tile bounds used by preload_s28_exposure are specific to this ABI.
const S28_GRID: ComputeProgram = ComputeProgram {
    len: 4864,
    sha256: [
        0x69, 0xa0, 0x97, 0xdb, 0x0c, 0xb1, 0xfe, 0xde, 0xf5, 0xab, 0x02, 0xc3, 0xc9, 0xc8, 0x01, 0xd0,
        0xab, 0xf4, 0x4f, 0x08, 0xc0, 0x7b, 0xc0, 0x68, 0x53, 0x15, 0x65, 0x91, 0xae, 0xe0, 0xd3, 0x70,
    ],
    workgroup_size: [8, 8, 1],
    rsrc2: 0x80d8c,
    vgprs: 128,
    lds_bytes: 8192,
    user_sgprs: 6,
    cbvs: &[(32, 5, 1)],
};

fn is_s28_grid(program: &[u8], opts: &ShaderOptions) -> bool {
    opts.target.fast_shaders
        && fast_lds_ray_nodes(&opts.target)
        && matches!(opts.target.gfx, super::HostGfx::Gfx10_3 | super::HostGfx::Gfx12)
        && opts.target.native_lanes()
        && !opts.target.nvidia_shapes
        && opts.wave64
        && opts.harness.is_none()
        && opts.probe.is_none()
        && opts.card_range.is_none()
        && opts.card_check.is_none()
        && S28_GRID.is(program, opts)
}

// None of the three fast LDS compute programs contains a BVH instruction.
// RayNodes::Native stays excluded so non-Structures AMD targets remain unchanged,
// while NVIDIA uses Lowered for console BVH and Structures for host RT.
pub(super) fn fast_lds_ray_nodes(target: &super::Target) -> bool {
    target.ray_nodes == super::RayNodes::Structures
        || (target.nvidia_shapes && target.ray_nodes == super::RayNodes::Lowered)
}

pub(super) fn clean_lanes(
    opts: &ShaderOptions,
    wave_halves: bool,
    plain_build: bool,
    rq_active: bool,
) -> bool {
    !wave_halves
        && plain_build
        && !rq_active
        && opts.card_check.is_none()
        && opts.card_range.is_none()
}

pub(super) fn fast_lds_gates(
    target: &super::Target,
    clean_lanes: bool,
    plain_wave32: bool,
    w64_paired: bool,
    quad_derivatives: bool,
) -> (bool, bool) {
    if !clean_lanes {
        return (false, false);
    }
    let native_amd = target.native_lanes() && !target.nvidia_shapes;
    let wave32 = (native_amd || target.nvidia_shapes) && plain_wave32;
    // Paired wave64 mbcnt(-1) uses LocalInvocationIndex & 63, so bloom's i <= 255 bound still holds.
    let bloom = (native_amd || (target.nvidia_shapes && w64_paired)) && !quad_derivatives;
    (wave32, bloom)
}

pub(crate) fn first_user_sgpr(opts: &ShaderOptions) -> u8 {
    if opts.stage == ShaderStage::Mesh && opts.ngg_es_verts != 0 { 8 } else { 0 }
}

pub(crate) fn lower_program<'a>(
    cfg: &'a Cfg,
    opts: &'a ShaderOptions,
    plan: &'a super::task::Plan,
    rq: &'a super::rayquery::Plan,
    flat: Option<u32>,
    mut w64: super::wave64::Wave64Vars,
    paired_mesh: Option<super::task::PairedMesh>,
) -> Result<CompiledShader, SpirvError> {
    let wave_halves = w64.halves;
    let code = &plan.code;
    let vgpr_count = cfg.max_vgpr.max(opts.vgprs).clamp(1, 256);
    let harness = match opts.harness {
        Some(mode) => Some(super::harness::State::new(&plan.program, opts.wave64, vgpr_count, mode)?),
        None => None,
    };
    let stream = opts.target.mesh_via_compute && opts.stage == ShaderStage::Mesh && harness.is_none();
    if opts.target.mesh_via_compute && opts.stage == ShaderStage::Amplification && harness.is_none() {
        return Err(SpirvError::Lowering("mesh streams do not support amplification programs".into()));
    }
    let exec_model = match opts.stage {
        _ if harness.is_some() || stream => EXEC_MODEL_GL_COMPUTE,
        ShaderStage::Compute => EXEC_MODEL_GL_COMPUTE,
        ShaderStage::Vertex => EXEC_MODEL_VERTEX,
        ShaderStage::Pixel => EXEC_MODEL_FRAGMENT,
        ShaderStage::Mesh => EXEC_MODEL_MESH_EXT,
        ShaderStage::Amplification => EXEC_MODEL_TASK_EXT,
        ShaderStage::Geometry => EXEC_MODEL_GEOMETRY,
        ShaderStage::Hull => EXEC_MODEL_TESS_CONTROL,
        ShaderStage::Domain => EXEC_MODEL_TESS_EVAL,
    };

    let mut b = Builder::new(exec_model, &opts.entry_point);
    if opts.target.addresses == super::Addresses::Direct && opts.harness.is_none() {
        b.address_bits = Some(Vec::new());
    }
    if opts.target.wave64 == super::Wave64::Paired {
        b.enable_vulkan_memory_model();
    }
    b.add_capability(CAP_SIGNED_ZERO_INF_NAN_PRESERVE);
    for width in [16, 32, 64] {
        b.add_execution_mode(EXEC_MODE_SIGNED_ZERO_INF_NAN_PRESERVE, &[width]);
    }
    // The console runs f32 with denormals flushed and keeps those of halves and doubles. A host
    // that cannot take the mode for f32 alone gets the flush in the translation (`flush_f32`).
    if opts.target.declares_f32_flush() {
        b.add_capability(CAP_DENORM_FLUSH_TO_ZERO);
        b.add_execution_mode(EXEC_MODE_DENORM_FLUSH_TO_ZERO, &[32]);
    }
    let (by_host, half_rounds) =
        super::rounding::execution(cfg, opts.float_mode, opts.target.rounds_halves_toward_zero);
    if by_host {
        b.add_capability(CAP_ROUNDING_MODE_RTZ);
        for width in [16, 64] {
            b.add_execution_mode(EXEC_MODE_ROUNDING_MODE_RTZ, &[width]);
        }
    }

    let wg = if harness.is_some() {
        [if opts.wave64 { 64 } else { 32 }, 1, 1]
    } else if let Some(lanes) = flat {
        [lanes, 1, 1]
    } else {
        [
            opts.workgroup_size[0].max(1),
            opts.workgroup_size[1].max(1),
            opts.workgroup_size[2].max(1),
        ]
    };
    let promote_registers = opts.target.native_lanes()
        && cfg.modifies_exec
        && !cfg.uses_dynamic_vgprs
        && (opts.stage != ShaderStage::Compute
            || !cfg.uses_lds
            || opts.wave64 && wg.iter().copied().try_fold(1u32, u32::checked_mul) == Some(64))
        && vgpr_count >= 32
        && harness.is_none()
        && opts.probe.is_none();
    let pixel_ssa = opts.nvk_pixel() && !cfg.uses_dynamic_vgprs;
    let ray_lanes = rq.is_active() && opts.ray_lanes() && !cfg.uses_dynamic_vgprs;
    let register_ssa = opts.compute_ssa() || opts.nvk_mesh() || pixel_ssa || ray_lanes;
    if register_ssa {
        b.reuse_inputs = opts.nvk_resources();
        b.own_ir = b.reuse_inputs && opts.target.nvk_features.has(super::NvkFeatures::NIR_MODULES);
        if b.own_ir {
            b.enable_dominator_cse();
        } else {
            b.enable_register_ssa();
        }
        b.project_masks = cfg.modifies_exec
            && if rq.is_active() {
                ray_lanes
            } else {
                pixel_ssa || opts.nvk_ir()
                    && (!opts.wave64 || wg.into_iter().product::<u32>().is_multiple_of(32))
            };
    } else if opts.target.nvidia_shapes || promote_registers {
        b.enable_dominator_cse();
        b.preserve_loop_vars =
            !opts.target.nvidia_shapes && opts.stage == ShaderStage::Pixel && opts.wave64;
    }
    b.constant_phis = opts.target.constant_phi_as_select;
    let quad_derivatives = super::quad_derivatives(cfg, opts, wg);
    match opts.stage {
        _ if harness.is_some() || stream => {
            b.add_execution_mode(EXEC_MODE_LOCAL_SIZE, &wg);
        }
        ShaderStage::Compute => {
            b.add_execution_mode(EXEC_MODE_LOCAL_SIZE, &wg);
            if let Some((capability, mode)) = quad_derivatives {
                b.add_capability(capability);
                b.add_extension("SPV_KHR_compute_shader_derivatives");
                b.add_execution_mode(mode, &[]);
            }
        }
        ShaderStage::Pixel => {
            b.add_execution_mode(EXEC_MODE_ORIGIN_UPPER_LEFT, &[]);
            if opts.db_shader_control & DEPTH_BEFORE_SHADER != 0 {
                b.add_execution_mode(EXEC_MODE_EARLY_FRAGMENT_TESTS, &[]);
            }
        }
        ShaderStage::Mesh => {
            b.add_capability(CAP_MESH_SHADING_EXT);
            b.add_extension("SPV_EXT_mesh_shader");
            b.add_execution_mode(EXEC_MODE_LOCAL_SIZE, &wg);
            let max_v = opts.mesh_max_vertices.clamp(1, 256);
            let max_p = opts.mesh_max_primitives.clamp(1, 256);
            b.add_execution_mode(EXEC_MODE_OUTPUT_VERTICES, &[max_v]);
            b.add_execution_mode(EXEC_MODE_OUTPUT_PRIMITIVES_EXT, &[max_p]);
            let topo = match opts.mesh_topology {
                MeshTopology::Points => EXEC_MODE_OUTPUT_POINTS,
                MeshTopology::Lines => EXEC_MODE_OUTPUT_LINES_EXT,
                MeshTopology::Triangles => EXEC_MODE_OUTPUT_TRIANGLES_EXT,
            };
            b.add_execution_mode(topo, &[]);
        }
        ShaderStage::Amplification => {
            b.add_capability(CAP_MESH_SHADING_EXT);
            b.add_extension("SPV_EXT_mesh_shader");
            b.add_execution_mode(EXEC_MODE_LOCAL_SIZE, &wg);
        }
        ShaderStage::Geometry => {
            b.add_capability(CAP_GEOMETRY);
            b.add_execution_mode(EXEC_MODE_INPUT_POINTS, &[]);
            b.add_execution_mode(EXEC_MODE_OUTPUT_TRIANGLE_STRIP, &[]);
            b.add_execution_mode(EXEC_MODE_OUTPUT_VERTICES, &[3]);
            b.add_execution_mode(EXEC_MODE_INVOCATIONS, &[1]);
        }
        ShaderStage::Hull => {
            b.add_capability(CAP_TESSELLATION);
            b.add_execution_mode(EXEC_MODE_OUTPUT_VERTICES, &[3]);
        }
        ShaderStage::Domain => {
            b.add_capability(CAP_TESSELLATION);
            b.add_execution_mode(EXEC_MODE_TRIANGLES, &[]);
            b.add_execution_mode(EXEC_MODE_SPACING_EQUAL, &[]);
            b.add_execution_mode(EXEC_MODE_VERTEX_ORDER_CW, &[]);
        }
        ShaderStage::Vertex => {}
    }

    let plain_build = harness.is_none() && opts.probe.is_none();
    let clean_lanes = clean_lanes(opts, wave_halves, plain_build, rq.is_active());
    let native_lanes = opts.target.native_lanes() && clean_lanes;
    let native_amd = native_lanes && opts.target.gfx != super::HostGfx::Gfx11;
    let native_gfx12 = native_amd && opts.target.gfx == super::HostGfx::Gfx12;
    let plain_wave32 = !opts.wave64 && quad_derivatives.is_none();
    let multi_mimg_compute = opts.stage == ShaderStage::Compute
        && plain_wave32
        && cfg
            .blocks
            .iter()
            .flat_map(|block| &block.insts)
            .filter(|inst| inst.encoding == Encoding::Mimg)
            .nth(1)
            .is_some();
    let nvidia_shapes = opts.target.nvidia_shapes && plain_build;
    let scc_var = {
        let bool_ty = b.ty_bool();
        let const_false = b.const_bool(false);
        b.register(bool_ty, Some(const_false))
    };

    let mut lane_regs: HashMap<u8, super::execflow::LaneReg> =
        if opts.target.wave64 == super::Wave64::Paired || !super::every_lane_on_host(opts) {
            super::execflow::lane_regs(cfg, opts.wave64)
                .into_iter()
                .filter(|&(reg, _)| !(opts.wave64 && opts.vgprs != 0 && u16::from(reg) >= opts.vgprs))
                .collect()
        } else {
            HashMap::new()
        };
    if rq.is_active() {
        for r in rq.written_vgprs(opts.wave64) {
            lane_regs.remove(&r);
        }
    }
    w64.prepare(cfg, opts, wg, &lane_regs, rq);

    let lds_limits = opts.target.lds_limits;
    let max_lds_bytes: u32 = match opts.stage {
        ShaderStage::Mesh if !stream => lds_limits.mesh,
        ShaderStage::Amplification => lds_limits
            .task
            .saturating_sub(4 * (opts.payload_bytes.div_ceil(4) + 1) + super::task::LAUNCH_BYTES)
            .max(4),
        _ => lds_limits.compute,
    }
    .saturating_sub(w64.plan.reserved_lds_bytes)
    .max(4);
    let lds_dwords = if cfg.uses_lds {
        let bytes = if opts.lds_bytes > 0 {
            opts.lds_bytes.min(max_lds_bytes)
        } else {
            max_lds_bytes
        };
        bytes.div_ceil(4).clamp(1, max_lds_bytes / 4)
    } else {
        0
    };

    let scratch_dwords = if cfg.uses_scratch {
        let bytes = if opts.scratch_bytes > 0 {
            opts.scratch_bytes
        } else {
            4096
        };
        bytes.div_ceil(4).clamp(1, 16384)
    } else {
        0
    };

    let mut tracks_vertex_origin = [false; 128];
    if opts.vertex_buffer_extents.0 && opts.stage == ShaderStage::Vertex && harness.is_none() {
        for inst in cfg.blocks.iter().flat_map(|b| &b.insts) {
            if inst.name().is_some_and(super::mem::vertex_buffer_load)
                && let Fields::Buffer { rsrc: Operand::Scalar { code, .. }, idxen: true, lds: false, .. } = inst.fields(opts.wave64)
            {
                for k in 0..4 {
                    tracks_vertex_origin[usize::from(code.saturating_add(k) & 0x7f)] = true;
                }
            }
        }
    }

    let first_user_sgpr = first_user_sgpr(opts);
    let roots = super::roots::choose(cfg, opts, first_user_sgpr);
    let mut table_cbv = super::table_cbv::analyze(cfg, opts, first_user_sgpr);
    table_cbv.leave(&roots.sites);
    let origins = if opts.target.card_windows || opts.target.joined_images || opts.target.card_cells { super::origins::analyze(cfg, opts, first_user_sgpr) } else { Default::default() };
    let cells = if opts.target.card_cells && harness.is_none() { super::cells::find(cfg, opts, &origins.descriptors) } else { Default::default() };
    let table_cbv_slots = Vec::with_capacity(table_cbv.slot_count);
    let tsharps = if opts.target.moves_tsharp_words() && harness.is_none() {
        rq.tsharps.clone().unwrap_or_else(|| super::tsharp::find(cfg, opts.wave64))
    } else {
        super::tsharp::Tsharps::default()
    };

    let fast_lds = opts.target.fast_shaders
        && fast_lds_ray_nodes(&opts.target)
        && (opts.target.gfx != super::HostGfx::Gfx11 || opts.target.nvidia_shapes);
    let (fast_lds_wave32, fast_lds_bloom) = fast_lds_gates(
        &opts.target,
        clean_lanes,
        plain_wave32,
        w64.active(),
        quad_derivatives.is_some(),
    );

    let card_math = opts.card_math() && opts.target.elides_arithmetic_f32_flush() && harness.is_none();
    let mirror = if opts.texture_mirror() && opts.harness.is_none() {
        super::mirror::plan(cfg, opts.wave64, opts.buffer_mirror())
    } else {
        super::mirror::Plan::default()
    };
    let mirror_buffers = if opts.buffer_mirror() { super::mirror::buffers::plan(cfg, opts.wave64, &mirror.tags.views) } else { Default::default() };
    let mut ctx = LoweringCtx {
        b,
        cfg,
        opts,
        wave64: opts.wave64,
        sgpr_vars: [None; 128],
        vertex_origins: [None; 128],
        tracks_vertex_origin,
        vgpr_vars: [None; 256],
        vgpr_array_var: None,
        vgpr_array_len: u32::from(vgpr_count),
        scc_var,
        cache: HashMap::new(),
        mbcnt_low: None,
        flush_f32: !opts.target.elides_arithmetic_f32_flush(),
        flush_f32_inputs: !opts.target.declares_f32_flush() && !card_math,
        card_math,
        exact_at: HashSet::new(),
        steps: false,
        half_floats: HashMap::new(),
        extends_signs: opts.target.split_utof && (!card_math || super::card_math::extends_signs(cfg, opts.wave64)),
        fp_clean: super::fp_clean::FpClean::default(),
        flushed_f32: HashMap::new(),
        flush_alias: HashMap::new(),
        fused_group: Vec::new(),
        fused_any: None,
        fused_grouping: false,
        nvidia_shapes,
        compact_lanes: nvidia_shapes || register_ssa,
        written_track: Vec::new(),
        sbuffer_vsharp_cache: HashMap::new(),
        tsharp_cache: HashMap::new(),
        tsharps,
        card_words: [None; 128],
        loop_format: None,
        loop_xor: None,
        inline_gather_format: native_amd && multi_mimg_compute,
        subgroup_local_id_var: None,
        workgroup_id_var: None,
        mesh_grid: None,
        local_invocation_id_var: None,
        local_invocation_index_var: None,
        lds_var: None,
        lds_dwords,
        s28_exposure: None,
        gather_entry: None,
        gather: None,
        s45_material: (native_lanes && !nvidia_shapes && !wave_halves || wave_halves && opts.target.nvk_ir)
            && is_s45_material(&plan.program, opts),
        material_table: None,
        s46_raymarch: fast_lds_wave32 && lds_dwords == 512 && S46_RAYMARCH.is(&plan.program, opts),
        s83_bloom: fast_lds && fast_lds_bloom && lds_dwords == 2048 && opts.wave64 && S83_BLOOM.is(&plan.program, opts),
        s49_injection: fast_lds && fast_lds_wave32 && lds_dwords == 768 && S49_INJECTION.is(&plan.program, opts),
        lds_sink: if opts.null_window() {
            lds_dwords.max(1).next_multiple_of(4) + 4 <= max_lds_bytes / 4
        } else {
            lds_dwords.max(1) < max_lds_bytes / 4
        },
        lds_bounded: false,
        tree_key: None,
        child_secondary: None,
        child_root: None,
        raw_reflections: opts
            .raw_reflections
            .then(|| super::raw_reflections::edits(super::program_id(&plan.program), &plan.program))
            .flatten(),
        raw_pixel: None,
        tree_near: None,
        scratch_var: None,
        scratch_dwords,
        ps_plan: super::psin::PsPlan::default(),
        opaque_exports: false,
        ps_color_outputs: BTreeMap::new(),
        ps_depth_out: None,
        ps_stencil_out: None,
        ps_sample_mask_out: None,
        vs_pos_out: None,
        vs_clip_out: None,
        vs_cull_out: None,
        vs_param_outputs: BTreeMap::new(),
        mesh_stream: None,
        mesh_pos_out: None,
        mesh_prim_indices_out: None,
        mesh_cull_prim_out: None,
        mesh_draw_out: None,
        mesh_param_outputs: BTreeMap::new(),
        mesh_outputs_set: false,
        subgroup_id_var: None,
        shared_vgpr_var: None,
        frag_coord_var: None,
        barriers_left_out: if opts.stage == ShaderStage::Mesh { cfg.barriers_left_out() } else { HashSet::new() },
        resource_barrier_memory: resource_barrier_memory(cfg, opts, wg),
        ray_nodes_fn: None,
        formatted_load_x_fn: [None; 3],
        turns_fn: None,
        num_workgroups_var: None,
        uses_raw_desc: false,
        uses_bvh64: false,
        uses_demote: false,
        pc_var: None,
        loops: Vec::new(),
        exit_var: None,
        loop_spending: Default::default(),
        lane_gate: None,
        saved_lane_reads: if opts.nvk_ir() && !opts.wave64 && !rq.is_active() {
            super::execflow::saved_lane_reads(cfg, &lane_regs)
        } else {
            HashSet::new()
        },
        lane_regs,
        lane_slots: HashMap::new(),
        reductions: HashMap::new(),
        lane_live: None,
        selected_addend: None,
        apart: effects::Sgprs::NONE,
        nvk_loads: if opts.nvk_constants() && opts.nvk_pixel() && !rq.is_active() {
            super::nvk::Loads::BoundedOnly
        } else {
            super::nvk::Loads::analyze(cfg, opts.nvk_ir() && !rq.is_active(), stream)
        },
        scalar_cache_only: !cfg.blocks.iter().any(|b| {
            b.insts.iter().any(|i| {
                i.name()
                    .is_some_and(|n| n.starts_with("s_dcache_inv") || n == "s_gl1_inv")
            })
        }),
        coherent: false,
        software_only: false,
        at: 0,
        valu_name: "",
        exec_in: Vec::new(),
        vgpr_live_in: Vec::new(),
        vgpr_live_out: Vec::new(),
        vgpr_obs_out: Vec::new(),
        sgpr_live_in: Vec::new(),
        lane_domains: Vec::new(),
        thread_masks: None,
        here: Vec::new(),
        follow: None,
        thread_loops: Vec::new(),
        mask_views: None,
        mask_vars: [None; 128],
        mask_slots: HashMap::new(),
        region_masks: Vec::new(),
        cursor: None,
        sgpr_live_out: Vec::new(),
        scalar_triples: HashSet::new(),
        checked_images: HashSet::new(),

        unmasked_vgprs: None,
        in_region: false,
        region_ballots: HashMap::new(),
        region_pending: BTreeMap::new(),
        region_local_killed: Vec::new(),
        lane_bool_cache: HashMap::new(),
        lane_bool_pass_active: false,
        cur_lane_bool_mode: LaneBoolMode::FullBallot,
        salu_mask: SaluMask::Scalar,
        active_subgroup_mask: None,
        native_lane_predicates: native_lanes
            && (opts.target.gfx != super::HostGfx::Gfx11
                || opts.stage == ShaderStage::Pixel && opts.native_rdna3())
            && match opts.stage {
                ShaderStage::Pixel => true,
                ShaderStage::Mesh => opts.wave64 && super::every_lane_on_host(opts),
                ShaderStage::Compute if plain_wave32 => {
                    !cfg.uses_dynamic_vgprs
                        && wg.iter().copied().try_fold(1u32, u32::checked_mul) == Some(32)
                        && (!cfg.uses_lds
                            || opts.target.ray_nodes == super::RayNodes::Native
                                && cfg
                                    .blocks
                                    .iter()
                                    .flat_map(|block| &block.insts)
                                    .any(|inst| inst.name() == Some("image_bvh64_intersect_ray")))
                }
                _ => false,
            },
        region_coop_vars: Vec::new(),
        region_coop_pred_vars: Vec::new(),
        region_unmapped: None,
        literal_samplers: match opts.target.descriptors {
            super::Descriptors::Indexed => super::execflow::samplers::<108>(cfg, opts.wave64),
            super::Descriptors::Raw if opts.target.gfx.gfx10() => HashMap::new(),
            super::Descriptors::Raw => super::execflow::samplers::<0>(cfg, opts.wave64),
        },
        indexed_literal_samplers: Vec::new(),
        indexed_img_load_fns: HashMap::new(),
        indexed_img_store_fns: HashMap::new(),
        indexed_img_resinfo_fns: HashMap::new(),
        fused_tiny_fn: None,
        fma_odd_fn: None,
        log2_fn: None,
        quads: opts.stage == ShaderStage::Pixel || quad_derivatives.is_some(),
        exec_all: false,
        exec_live: false,
        covered_exports: HashSet::new(),
        entry_quads: false,
        exec_nonempty: false,
        fmt_table_var: None,
        texel_table_var: [None; 2],
        norm_inv_var: None,
        norm_scale_var: None,
        card_fmt_var: [None; 2],
        typed_fmt_var: None,
        guarded_formats: Vec::new(),
        block_index_windows: HashMap::new(),
        half_by_variable: half_rounds.values().any(|&r| r == super::rounding::Rounds::ByVariable),
        half_rounds,
        round_half_var: None,
        harness,
        code,
        code_var: None,
        code_space: false,
        plan,
        space: super::task::Space::Memory,
        task: super::task::Vars::new(opts),
        table_cbv,
        roots,
        table_views: if opts.trusts_views() { super::table_cbv::views(cfg, opts, first_user_sgpr) } else { Default::default() },
        addresses: if opts.target.card_windows { super::offsets::analyze(cfg, opts.wave64) } else { HashMap::new() },
        steady_loads: origins.steady,
        sampled_loads: origins.sampled,
        even_buffers: origins.even,
        descriptor_loads: origins.descriptors,
        whole_images: origins.images,
        cells,
        known_strides: if opts.target.card_windows { origins.strides } else { HashMap::new() },
        mirror,
        mirror_buffers,
        cube_vars: HashMap::new(),
        tag_vars: HashMap::new(),
        lane_scalars: false,
        address_facts: if opts.null_window() { super::offsets::analyze(cfg, opts.wave64) } else { HashMap::new() },
        windowed: HashSet::new(),
        table_cbv_slots,
        buffer_modes: if opts.stage == ShaderStage::Mesh
            && opts.compact_buffer_ops()
            && opts.wave64
            && opts.target.native_lanes()
            && !opts.target.nvidia_shapes
            && !opts.full_buffers
            && !opts.strip_custom_ext_for_validation
            && plain_build
            && opts.card_check.is_none()
            && opts.card_range.is_none()
            && quad_derivatives.is_none()
            && !rq.is_active()
            && !cfg.uses_dynamic_vgprs
        {
            super::buffer_modes::analyze_mesh(cfg)
        } else {
            super::buffer_modes::analyze(cfg, opts.wave64)
        },
        w64_pair_sync_fn: None,
        w64_lds_written: false,
        w64_lds_read: false,
        w64,
        pending_rfl: Vec::new(),
        coop_inline_depth: 0,
        w64_local_half: false,
        flat_lanes: flat,
        wave_halves,
        w64_local_scc64: HashSet::new(),
        w64_guarded_waterfalls: HashSet::new(),
        w64_local_vcc_branches: HashSet::new(),
        w64_deferred_rfl: None,
        w64_hoist: None,
        w64_hoist_flags: Vec::new(),
        rq,
        rq_vars: Vec::new(),
        rq_inited_vars: Vec::new(),
        rq_merge_sel_vars: Vec::new(),
        rq_merged_attr_vars: HashMap::new(),
        rq_cur_block: None,
        rq_cb_orig_block: None,
        rq_cb_commit_capture: None,
        rq_cb_cand_tri_var: None,
        sun: opts
            .sun_alpha
            .then(|| super::sun_alpha::SunTrace::of(cfg.blocks.iter().flat_map(|block| &block.insts), opts.wave64, opts.sun_alpha_full))
            .flatten(),
        last_block: None,
        halves_met: false,
        half: None,
        other_half: folded::Lanes::default(),
        writes_mask: false,
        misplaced: None,
    };

    if ctx.table_cbv.slot_count > 0 {
        let native = ctx.native_buffers();
        if native {
            let uvec4_ty = ctx.b.ty_uvec4();
            let zero_desc = ctx.b.const_null(uvec4_ty);
            for _ in 0..ctx.table_cbv.slot_count {
                let desc_var = ctx.b.local_var_init(uvec4_ty, zero_desc);
                ctx.table_cbv_slots.push(TableCbvSlot::Native { desc_var });
            }
        } else {
            let u64_ty = ctx.b.ty_u64();
            let u32_ty = ctx.b.ty_u32();
            let zero64 = ctx.b.const_u64(0);
            let zero32 = ctx.b.const_u32(0);
            for _ in 0..ctx.table_cbv.slot_count {
                let base_var = ctx.b.local_var_init(u64_ty, zero64);
                let limit_var = ctx.b.local_var_init(u32_ty, zero32);
                ctx.table_cbv_slots.push(TableCbvSlot::Software { base_var, limit_var });
            }
        }
    }

    if cfg.uses_dynamic_vgprs {
        let u32_ty = ctx.b.ty_u32();
        let arr_ty = ctx.b.ty_array(u32_ty, ctx.vgpr_array_len);
        let zero_arr = ctx.b.const_null(arr_ty);
        ctx.vgpr_array_var = Some(ctx.b.local_var_init(arr_ty, zero_arr));
        if ctx.w64.folded {
            ctx.other_half.vgpr_array = Some(ctx.b.local_var_init(arr_ty, zero_arr));
        }
    }

    let entry_label = ctx.b.alloc_id();
    ctx.b.enter_entry_block(entry_label);

    let masked_plan = ctx.plan_masked_w64_compute();
    if ctx.w64.plan.independent_pairs && masked_plan.is_none() {
        ctx.w64.plan.coop_barrier = false;
    }
    ctx.w64_init_entry();

    let native_lanes = plain_build
        && opts.target.native_lanes()
        && !ctx.wave_halves
        && !ctx.w64.active()
        && !ctx.rq.is_active();
    let s36_pixel_direct_returns = is_s36_light_proxy_ps(&plan.program, opts, native_lanes);
    let nvidia_compute_returns = ctx.compact_lanes
        && plain_build
        && opts.stage == ShaderStage::Compute
        && (!ctx.w64.active() || ctx.w64.folded)
        && !ctx.rq.is_active();
    let stream_layout = stream.then(|| super::MeshStream::new(&plan.program, opts)).transpose()?;
    let plan = (!ctx.w64.plan.coop_barrier).then(|| {
        if (native_lanes && opts.stage == ShaderStage::Compute)
            || nvidia_compute_returns
            || ctx.w64.plan.independent_pairs
            || s36_pixel_direct_returns
        {
            cfg.plan_with_returns()
        } else {
            match cfg.plan() {
                CfgPlan::StateMachine if pixel_ssa => cfg.plan_with_returns(),
                plan => plan,
            }
        }
    });
    if cfg.modifies_exec
        && (opts.lane_flow() || opts.nvk_threads() && opts.variants.is_none() && plain_build)
        && !ctx.w64.active()
        && !ctx.rq.is_active()
        && !stream
    {
        ctx.mask_views = super::mask_views::analyze(cfg, opts.wave64, &ctx.lane_regs, &super::mask_views::Lanes {
            pixel: opts.stage == ShaderStage::Pixel,
            quads: ctx.quads,
            shared_from: if opts.wave64 && opts.vgprs != 0 { opts.vgprs } else { 256 },
            tree: match &plan {
                Some(CfgPlan::Structured(tree)) => Some(tree),
                _ => None,
            },
        }).map(std::rc::Rc::new);
    }
    let mesh = match &plan {
        Some(CfgPlan::Structured(Region::Seq(items)))
            if !stream && native_lanes && ctx.ngg() && ctx.wave64 && !ctx.nvidia_shapes =>
        {
            super::task::mesh_plan(cfg, items, opts)
        }
        _ => None,
    };
    let paired_mesh = paired_mesh.filter(|_| plan.is_none());
    let exact_mesh = matches!(mesh.as_ref().and_then(|p| p.counts), Some(Counts::Exact(_)));
    if opts.mesh_draws && (!opts.supports_mesh_draws() || opts.mesh_statistics
        || opts.mesh_rows && opts.target.quad_mask_word
        || opts.stage != ShaderStage::Pixel && (opts.stage != ShaderStage::Mesh || mesh.is_none()))
    {
        return Err(SpirvError::Lowering("unsupported mesh multi-draw".into()));
    }
    if opts.dispatch_rows {
        return Err(SpirvError::Lowering("a table of dispatches is for the lane translator".into()));
    }
    if opts.mesh_table || opts.row_param.is_some() {
        return Err(SpirvError::Lowering("a table of meshes is for recoded programs".into()));
    }
    if opts.mesh_rows && (mesh.as_ref().is_none_or(|plan| !opts.supports_mesh_grid(plan))
        || opts.target.uniform_mesh_outputs || opts.mesh_statistics || ctx.harness.is_some())
    {
        return Err(SpirvError::Lowering("unsupported mesh grid".into()));
    }
    let pixel_draw = (opts.mesh_draws && opts.stage == ShaderStage::Pixel
        && cfg.live_in_sgprs[super::MATERIAL_WORDS].iter().any(|&read| read))
        .then(|| ctx.begin_pixel_draw());
    if ctx.harness.is_some() {
        ctx.harness_init();
    } else {
        if let Some(layout) = stream_layout {
            let word = ctx.b.ty_u32();
            let id = ctx.load_workgroup_id();
            let group = ctx.b.composite_extract(word, id, 0);
            let place = layout.open(&mut ctx.b, group);
            ctx.mesh_stream = Some((layout, place));
        }
        ctx.init_stage_inputs(exact_mesh, pixel_draw.map(|(row, _)| row))?;
        if ctx.ngg() && !exact_mesh && paired_mesh.is_none() {
            ctx.init_ngg_outputs();
        }
        if super::task::fed_mesh(opts) {
            ctx.skip_unlaunched();
        }
        ctx.start_masks();
    }
    if cfg.modifies_exec {
        ctx.exec_in = super::execflow::analyze_with_masks(
            cfg,
            opts.wave64,
            opts.stage == ShaderStage::Pixel,
            (opts.dispatch_threads && opts.stage == ShaderStage::Compute)
                || super::whole_waves(opts).is_some(),
            ctx.rq,
            ctx.native_readfirstlane() || opts.nvk_ir() && opts.compute_ssa(),
        );
        ctx.opaque_exports = native_lanes
            && opts.opaque_gbuffer()
            && super::execflow::preserves_pixel_coverage(cfg, &ctx.exec_in, opts.wave64);
        if opts.stage == ShaderStage::Pixel && opts.target.pixels.early_depth && !ctx.rq.is_active() {
            ctx.covered_exports = super::ps_coverage::covered_exports(cfg, opts.wave64);
        }
    }
    if cfg.modifies_exec && opts.lane_flow() && !ctx.w64.folded && !ctx.rq.is_active() {
        ctx.thread_masks = super::thread_masks::analyze(cfg, &super::thread_masks::Facts {
            wave64: opts.wave64,
            pixel: opts.stage == ShaderStage::Pixel,
            starts_full: ctx.exec_in.first().is_some_and(|s| s.exec == super::execflow::ALL),
            lane_regs: &ctx.lane_regs,
            shared_from: if opts.wave64 && opts.vgprs != 0 { opts.vgprs } else { 256 },
            views: ctx.mask_views.as_deref(),
        }).map(std::rc::Rc::new);
    }
    if cfg.modifies_exec && opts.nvk_threads() && !ctx.rq.is_active() {
        ctx.thread_masks = super::thread_masks::analyze(cfg, &super::thread_masks::Facts {
            wave64: opts.wave64,
            pixel: opts.stage == ShaderStage::Pixel,
            starts_full: ctx.exec_in.first().is_some_and(|s| s.exec == super::execflow::ALL),
            lane_regs: &ctx.lane_regs,
            shared_from: if opts.wave64 && opts.vgprs != 0 { opts.vgprs } else { 256 },
            views: ctx.mask_views.as_deref(),
        }).map(std::rc::Rc::new);
    }
    let has_omod = !ctx.flush_f32_inputs
        && cfg.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|i| matches!(i.fields(opts.wave64), Fields::Valu(v) if v.omod != 0))
        });
    if card_math {
        ctx.exact_at = super::exact_math::offsets(cfg, &ctx.exec_in, opts.wave64, opts.stage == ShaderStage::Pixel);
    }
    if ctx.flush_f32_inputs || has_omod || card_math && super::card_math::has_steps(cfg) {
        ctx.fp_clean = super::fp_clean::analyze(
            cfg,
            &ctx.exec_in,
            opts,
            ctx.harness.is_some(),
            ctx.rq,
            !ctx.ps_plan.centroid_selects.is_empty(),
        );
    }
    if ctx.can_clobber_dead_vgprs() && !s36_pixel_direct_returns {
        ctx.vgpr_live_in = super::execflow::vgpr_live_in(
            cfg,
            &ctx.exec_in,
            opts.wave64,
            opts.stage == ShaderStage::Pixel,
            ctx.rq,
        );
    }
    // `compute_block_unmasked_vgprs` asks which VGPRs are live out of a block.
    if ctx.compact_lanes {
        let vgpr_out = cfg.vgpr_live_out(
            opts.wave64,
            opts.stage == ShaderStage::Pixel,
            &ctx.exec_in,
            ctx.rq,
        );
        if cfg.modifies_exec && !cfg.uses_dynamic_vgprs {
            ctx.vgpr_obs_out = cfg.compute_vgpr_inactive_obs(
                opts.wave64,
                opts.stage == ShaderStage::Pixel,
                &ctx.exec_in,
                &vgpr_out,
                ctx.rq,
            );
        }
        ctx.vgpr_live_out = vgpr_out;
    }
    if (ctx.compact_lanes || ctx.amd_lane_elision() || ctx.b.project_masks) && (!ctx.rq.is_active() || ray_lanes) {
        (ctx.sgpr_live_in, ctx.sgpr_live_out) = cfg.sgpr_liveness_with_rays(opts.wave64, ctx.rq);
    }

    if native_gfx12
        && opts.stage == ShaderStage::Pixel
        && !nvidia_shapes
        && !cfg.uses_dynamic_vgprs
        && opts.variants.is_none()
        && ctx.native_buffers()
    {
        ctx.plan_scalar_triples();
    }

    if opts.target.gfx == super::HostGfx::Gfx10_1 && opts.target.descriptors == super::Descriptors::Raw {
        ctx.plan_checked_images();
    }

    if opts.target.uniform_mesh_outputs {
        ctx.init_mesh_outputs_uniform();
    }

    if let Some(plan) = plan {
        match plan {
            CfgPlan::SingleBlock => {
                ctx.lower_block_body(&cfg.blocks[0])?;
                ctx.emit_epilogue_return();
            }
            CfgPlan::Structured(region) => {
                if nvidia_compute_returns {
                    ctx.gather_entry = gather::entry(cfg, &region, &ctx.table_cbv, opts);
                }
                let ended = match (mesh, &region) {
                    (Some(plan), Region::Seq(items)) => ctx.lower_ngg_mesh(items, plan)?,
                    _ if opts.stage == ShaderStage::Compute
                        && ctx.w64.active()
                        && !ctx.rq.is_active()
                        && ctx.harness.is_none()
                        && ctx.opts.probe.is_none() =>
                    {
                        ctx.lower_structured_paired_w64(&region)?
                    }
                    _ => ctx.lower_region(&region)?,
                };
                if !ended {
                    ctx.emit_epilogue_return();
                }
            }
            CfgPlan::StateMachine => {
                ctx.lower_state_machine()?;
            }
        }
    } else {
        if ctx.rq.is_active() {
            return Err(SpirvError::Lowering(
                "ray queries under Wave64::Paired with coop_barrier are not supported yet (#996)"
                    .into(),
            ));
        }
        let uniform_plan = ctx.plan_uniform_w64_mesh();
        let mesh = uniform_plan.as_ref().and_then(|p| p.exact_mesh(cfg, paired_mesh.as_ref()?));
        if paired_mesh.is_some() && mesh.is_none() {
            ctx.init_ngg_outputs();
        }
        if let Some(uniform_plan) = uniform_plan {
            super::wave64::uniform_w64_census(|c| c.path = "uniform_w64");
            ctx.lower_uniform_w64_mesh(&uniform_plan, mesh)?;
        } else if let Some(masked_plan) = masked_plan {
            super::wave64::uniform_w64_census(|c| {
                c.path = "masked_w64_compute";
                c.refused = "";
            });
            ctx.lower_masked_w64_compute(&masked_plan)?;
        } else {
            super::wave64::uniform_w64_census(|c| c.path = "coop_state_machine");
            ctx.lower_coop_state_machine()?;
        }
    }

    if let Some((_, end)) = pixel_draw {
        ctx.b.label(end);
        ctx.b.ret();
    }
    ctx.keeps_halves_apart()?;
    let uses_raw_desc = ctx.uses_raw_desc;
    let uses_bvh64 = ctx.uses_bvh64;
    let uses_demote = ctx.uses_demote;
    let lds_dwords_final = ctx.lds_dwords;
    let harness_points = ctx.harness.as_ref().map(|h| h.points.clone()).unwrap_or_default();
    let indexed_lit_raw = std::mem::take(&mut ctx.indexed_literal_samplers);
    let words = if opts.stage == ShaderStage::Amplification && ctx.harness.is_none() {
        let body = ctx.b.take_body();
        ctx.invalidate_cache();
        // the prologue and epilogue are the wrapper's, which has no prelude
        ctx.b.set_hoisting(false);
        let lane = ctx.load_local_invocation_index();
        ctx.task.prologue(&mut ctx.b, lane);
        let before = ctx.b.take_body();
        let lane = ctx.load_local_invocation_index();
        ctx.task.epilogue(&mut ctx.b, lane);
        let after = ctx.b.take_body();
        ctx.b.set_hoisting(true);
        ctx.b.put_body(body);
        finished(ctx.b.build(entry_label, Some((before, after))), opts)?
    } else {
        finished(ctx.b.build(entry_label, None), opts)?
    };
    // the value word of each spec constant, found in the finished module: the passes in `finish`
    // drop words ahead of the types, so no offset taken while emitting would still hold
    let ids: Vec<u32> = indexed_lit_raw.iter().map(|&(_, _, id)| id).collect();
    let value_at = crate::ir::nir::specialized_words(&words, &ids);
    let literal_samplers = indexed_lit_raw
        .into_iter()
        .map(|(ssharp, compare, id)| super::LiteralSamplerSlot { ssharp, compare, word_offset: value_at[&id] })
        .collect();

    Ok(CompiledShader {
        stage: opts.stage,
        words,
        entry_point: opts.entry_point.clone(),
        workgroup_size: wg,
        lds_dwords: lds_dwords_final,
        uses_raw_desc,
        uses_bvh64,
        uses_demote,
        wave64: opts.wave64,
        harness_points,
        literal_samplers,
    })
}

fn finished(module: crate::ir::Module, opts: &ShaderOptions) -> Result<Vec<u32>, SpirvError> {
    if opts.target.nir && !opts.strip_custom_ext_for_validation {
        crate::ir::nir::write(&module).map_err(|why| SpirvError::Lowering(format!("NIR: {why}")))
    } else {
        Ok(crate::ir::spirv::write(module))
    }
}

const DEPTH_BEFORE_SHADER: u32 = 1 << 12;
const KILL_ENABLE: u32 = 1 << 6;

#[derive(Clone, Copy)]
struct DispatchPc {
    var: u32,
    current: u32,
    end: u32,
}

fn single_entry_block(region: &Region) -> Option<usize> {
    match region {
        Region::Block(b) | Region::End(b) => Some(*b),
        Region::If { header, .. } => Some(*header),
        Region::Seq(items) => items.first().and_then(single_entry_block),
        Region::Loop(body) => single_entry_block(body),
        Region::Dispatch(_) | Region::Break | Region::Continue | Region::Return | Region::Exit(_) => None,
    }
}

fn word_tag(read_only: bool) -> u32 {
    if read_only { 4 | READ_ONLY_BLOCK } else { 4 }
}

fn sgpr_writes<'i>(insts: impl IntoIterator<Item = &'i Instruction>) -> Option<Sgprs> {
    let mut writes = Sgprs::NONE;
    for inst in insts {
        let name = inst.name()?;
        if name.starts_with("s_movrel") || name.starts_with("s_set_gpr_idx") {
            return None;
        }
        writes = writes.or(effects::operands(&inst.fields(false), name).write);
    }
    Some(writes)
}

pub(super) fn collect_region_blocks(region: &Region, out: &mut Vec<usize>) {
    match region {
        Region::Block(b) | Region::End(b) => out.push(*b),
        Region::If { header, then_body, else_body, .. } => {
            out.push(*header);
            collect_region_blocks(then_body, out);
            if let Some(eb) = else_body {
                collect_region_blocks(eb, out);
            }
        }
        Region::Seq(items) | Region::Dispatch(items) => {
            for item in items {
                collect_region_blocks(item, out);
            }
        }
        Region::Loop(body) => collect_region_blocks(body, out),
        Region::Break | Region::Continue | Region::Return | Region::Exit(_) => {}
    }
}

pub(super) fn inst_writes_any_vgpr(inst: &Instruction, wave64: bool, needed: &[bool; 256]) -> bool {
    let v = effects::vgprs(&inst.fields(wave64), inst.name().unwrap_or(""));
    v.relative || v.write.regs().any(|r| needed[usize::from(r)])
}

fn inst_modifies_exec(inst: &Instruction, wave64: bool) -> bool {
    let name = inst.name().unwrap_or("");
    effects::exec(inst, &inst.fields(wave64), name, wave64).write
}

pub(crate) fn hoist_output_exports(
    insts: &[Instruction],
    wave64: bool,
    mesh_outputs_set: bool,
) -> Option<Vec<Instruction>> {
    let has_hoistable = insts.iter().any(|i| {
        i.encoding == Encoding::Exp
            && matches!(i.fields(wave64), Fields::Exp { target: 12..=14 | 32..=63, .. })
    });
    if !has_hoistable || insts.len() < 2 {
        return None;
    }
    let mut out = insts.to_vec();
    let mut moved = false;
    for idx in 1..out.len() {
        if out[idx].encoding != Encoding::Exp {
            continue;
        }
        let Fields::Exp { target, src, .. } = out[idx].fields(wave64) else {
            continue;
        };
        if !matches!(target, 12..=14 | 32..=63) {
            continue;
        }
        let mut needed = [false; 256];
        for op in src.iter().flatten() {
            if let Operand::Vector { reg, dwords } = *op {
                for k in 0..dwords.max(1) {
                    let r = usize::from(reg) + usize::from(k);
                    if r < 256 {
                        needed[r] = true;
                    }
                }
            }
        }
        let mut dest = idx;
        while dest > 0 {
            let prev = &out[dest - 1];
            let prev_name = prev.name().unwrap_or("");
            let is_barrier = prev_name == "s_barrier"
                || prev_name == "s_endpgm"
                || (!mesh_outputs_set && prev_name.starts_with("s_sendmsg"))
                || inst_modifies_exec(prev, wave64)
                || inst_writes_any_vgpr(prev, wave64, &needed)
                || (prev.encoding == Encoding::Exp
                    && matches!(prev.fields(wave64), Fields::Exp { target: t, .. } if t == target));
            if is_barrier {
                break;
            }
            dest -= 1;
        }
        if dest < idx {
            let exp_inst = out.remove(idx);
            out.insert(dest, exp_inst);
            moved = true;
        }
    }
    moved.then_some(out)
}

impl<'a> LoweringCtx<'a> {
    pub fn invalidate_cache(&mut self) {
        debug_assert!(
            self.pending_rfl.is_empty(),
            "pending_rfl must be flushed before crossing a block boundary"
        );
        self.cache.clear();
        self.mbcnt_low = None;
        self.clear_value_caches();
        self.active_subgroup_mask = None;
    }

    fn clear_value_caches(&mut self) {
        self.sbuffer_vsharp_cache.clear();
        self.block_index_windows.clear();
        self.flushed_f32.clear();
    }

    fn enter_dom_arm(&mut self, saved: Option<&HashMap<RegKey, u32>>) {
        if let Some(s) = saved {
            self.cache = s.clone();
            self.clear_value_caches();
            self.push_written_track();
        } else {
            self.invalidate_cache();
        }
    }

    fn leave_dom(&mut self, saved: Option<HashMap<RegKey, u32>>, written: Option<WrittenRegs>) {
        if let Some(s) = saved {
            self.restore_dom_cache(s, &written.unwrap_or_default());
        } else {
            self.invalidate_cache();
        }
    }

    #[inline]
    pub(crate) fn amd_lane_elision(&self) -> bool {
        self.opts.target.gfx == super::HostGfx::Gfx10_3
            && self.opts.target.native_lanes()
            && !self.wave_halves
            && self.harness.is_none()
            && self.opts.probe.is_none()
    }

    #[inline]
    pub(crate) fn lane_bool_elision_enabled(&self) -> bool {
        (self.compact_lanes || self.amd_lane_elision())
            && !self.lane_masks()
            && self.harness.is_none()
            && self.opts.probe.is_none()
            && !self.rq.is_active()
            && !(self.w64.active() && self.w64_yield_splits_blocks())
    }

    #[inline]
    pub(crate) fn can_use_exec_lane_bool(&self) -> bool {
        self.cfg.modifies_exec
            || (self.opts.stage != ShaderStage::Pixel
                && !self.opts.dispatch_threads
                && super::whole_waves(self.opts).is_none())
    }

    #[inline]
    pub(crate) fn w64_yield_splits_blocks(&self) -> bool {
        self.w64.coop.is_some() || self.w64_hoist.is_some()
    }

    #[inline]
    pub(crate) fn can_propagate_dom_cache(&self) -> bool {
        self.compact_lanes && !self.w64_yield_splits_blocks()
    }

    #[inline]
    pub(crate) fn push_written_track(&mut self) {
        self.written_track.push(WrittenRegs::default());
    }

    #[inline]
    pub(crate) fn pop_written_track(&mut self) -> WrittenRegs {
        let w = self.written_track.pop().unwrap_or_default();
        if let Some(parent) = self.written_track.last_mut() {
            parent.union_with(&w);
        }
        w
    }

    pub(crate) fn restore_dom_cache(&mut self, mut saved: HashMap<RegKey, u32>, written: &WrittenRegs) {
        let exec_written = written.has_sgpr(126) || written.has_sgpr(127);
        saved.retain(|k, _| match *k {
            RegKey::S(c) => !written.has_sgpr(c),
            RegKey::V(r) => !written.has_vgpr(r),
            RegKey::M(c) => !written.has_mask(c),
            RegKey::Upper(r) => !written.has_upper(r),
            RegKey::Scc => !written.scc,
            RegKey::ExecLane | RegKey::UpperExec => !exec_written,
        });
        self.cache = saved;
        self.clear_value_caches();
    }

    pub(crate) fn half_rounds(&self) -> super::rounding::Rounds {
        self.half_rounds_at(self.at as usize)
    }

    pub(crate) fn half_rounds_at(&self, offset: usize) -> super::rounding::Rounds {
        self.half_rounds.get(&offset).copied().unwrap_or(super::rounding::Rounds::Host)
    }

    pub(crate) fn round_half_var(&mut self) -> u32 {
        if let Some(v) = self.round_half_var {
            return v;
        }
        let u32_ty = self.b.ty_u32();
        let start = self.b.const_u32(u32::from(self.opts.float_mode >> 2 & 3));
        let v = self.b.local_var_init(u32_ty, start);
        self.round_half_var = Some(v);
        v
    }

    pub(crate) fn emit_epilogue_return(&mut self) {
        if self.harness.is_some() {
            self.harness_finish();
            return;
        }
        self.b.ret();
    }

    pub fn sgpr_var(&mut self, code: u8) -> u32 {
        let idx = (code & 0x7F) as usize;
        if let Some(id) = self.sgpr_vars[idx] {
            return id;
        }
        let u32_ty = self.b.ty_u32();
        let init = if code == 126 || (code == 127 && self.wave64) {
            self.b.const_u32(0xFFFF_FFFF)
        } else {
            self.b.const_u32(0)
        };
        let id = self.b.register(u32_ty, Some(init));
        self.sgpr_vars[idx] = Some(id);
        id
    }

    pub fn read_sgpr(&mut self, code: u8) -> u32 {
        if code == NULL {
            return self.b.const_u32(0);
        }
        if code == 127 && !self.wave64 {
            return self.b.const_u32(0);
        }
        let c = code & 0x7F;
        if !self.pending_rfl.is_empty() && self.pending_rfl.iter().any(|&(d, _)| d == c) {
            self.flush_pending_rfl();
        }
        if c >= 126 && self.lane_masks() {
            return self.exec_word(c);
        }
        let key = RegKey::S(c);
        if let Some(&v) = self.cache.get(&key) {
            return v;
        }
        let var = self.sgpr_var(code);
        let u32_ty = self.b.ty_u32();
        let val = self.b.read_register(u32_ty, var);
        self.cache.insert(key, val);
        val
    }

    pub fn write_sgpr(&mut self, code: u8, val: u32) {
        if self.sgpr_is_void(code) {
            return;
        }
        let c = code & 0x7F;
        if c >= 126 && self.lane_masks() {
            if c == 126 {
                let high = self.b.const_u32(0);
                let bit = self.mask_from_words(val, high);
                self.write_mask(126, bit);
            }
            return;
        }
        if !self.pending_rfl.is_empty() {
            if c >= 126 {
                self.flush_pending_rfl();
            } else {
                self.pending_rfl.retain(|&(d, _)| d != c);
            }
        }
        if self.in_region {
            match self.region_ballots.get(&val) {
                Some(&(var, half, is_local)) => {
                    self.region_pending.insert(c, (var, half, is_local, false));
                }
                None => self.region_unmapped = Some(code),
            }
        }
        if self.w64.folded && !self.in_region {
            self.forget_halves(c);
        }
        self.forget_lane_bool(c);
        self.track_written(|w| w.set_sgpr(c));
        let var = self.sgpr_var(code);
        self.b.write_register(var, val);
        self.cache.insert(RegKey::S(c), val);
        for plan in &mut self.guarded_formats {
            if plan.word == c {
                plan.value = None;
            }
        }
        if c >= 126 {
            self.cache.remove(&if self.w64.folded && c == 127 { RegKey::UpperExec } else { RegKey::ExecLane });
        }
        if self.tracks_vertex_origin[usize::from(c)] {
            let zero = self.b.const_u64(0);
            let origin = self.vertex_origin_var(code);
            self.b.store(origin, zero);
        }
    }

    fn sgpr_is_void(&self, code: u8) -> bool {
        code == NULL || code > 127 || (code == 127 && !self.wave64)
    }

    fn forget_lane_bool(&mut self, c: u8) {
        self.lane_bool_cache.remove(&c);
        if self.wave64 && c > 0 {
            self.lane_bool_cache.remove(&(c - 1));
        }
    }

    fn track_written(&mut self, mark: impl FnOnce(&mut WrittenRegs)) {
        if let Some(top) = self.written_track.last_mut() {
            mark(top);
        }
    }

    fn drop_cached_vgprs(&mut self) {
        self.track_written(WrittenRegs::set_all_vgprs);
        self.cache.retain(|k, _| !matches!(k, RegKey::V(_) | RegKey::Upper(_)));
    }

    pub(crate) fn defer_w64_readfirstlane(&mut self, code: u8, src0: u32) -> bool {
        if self.in_region
            || self.w64_yield_splits_blocks()
            || self.harness.is_some()
            || self.opts.probe.is_some()
            || self.rq_cb_commit_capture.is_some()
            || self.rq_cb_orig_block.is_some()
            || self.rq_cur_block.is_none()
            || self.w64.plan.scalar_stride <= 1
            || code == NULL
            || code >= 126
        {
            return false;
        }
        let c = code & 0x7F;
        if self.tracks_vertex_origin[usize::from(c)] {
            return false;
        }
        self.pending_rfl.retain(|&(d, _)| d != c);
        if self.pending_rfl.len() >= self.w64.plan.scalar_stride as usize {
            self.flush_pending_rfl();
        }
        self.cache.remove(&RegKey::S(c));
        self.track_written(|w| w.set_sgpr(c));
        self.pending_rfl.push((c, src0));
        true
    }

    pub(crate) fn flush_pending_rfl(&mut self) {
        if self.pending_rfl.is_empty() {
            return;
        }
        self.close_fused_group();
        let pending = std::mem::take(&mut self.pending_rfl);
        let _tally = super::op_tally::op("v_readfirstlane_b32");
        if pending.len() == 1 {
            let (code, src0) = pending[0];
            let val = self.w64_readfirstlane(src0);
            self.write_sgpr(code, val);
        } else {
            let srcs: Vec<u32> = pending.iter().map(|&(_, s)| s).collect();
            let vals = self.w64_readfirstlane_batch(&srcs);
            for (&(code, _), val) in pending.iter().zip(vals) {
                self.write_sgpr(code, val);
            }
        }
    }

    pub(crate) fn vertex_table_pointer(&mut self) -> u32 {
        let base = self.opts.user_sgpr_base;
        let [lo, hi] = [base, base + 1].map(|word| self.push_word(word));
        self.pack_u64(lo, hi)
    }

    fn push_word(&mut self, word: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let pc_var = self.b.push_constants_var();
        let ptr_ty = self.b.ty_ptr(SC_PUSH_CONSTANT, u32_ty);
        let c0 = self.b.const_u32(0);
        let at = self.b.const_u32(word);
        let ptr = self.b.access_chain(ptr_ty, pc_var, &[c0, at]);
        self.b.load(u32_ty, ptr)
    }

    fn vertex_origin_var(&mut self, code: u8) -> u32 {
        let index = usize::from(code & 0x7f);
        if let Some(id) = self.vertex_origins[index] {
            return id;
        }
        let ty = self.b.ty_u64();
        let zero = self.b.const_u64(0);
        let var = self.b.local_var_init(ty, zero);
        self.vertex_origins[index] = Some(var);
        var
    }

    pub(crate) fn vertex_sgpr_loaded_word(&mut self, code: u8, base: u32, k: usize) {
        if self.tracks_vertex_origin[usize::from(code & 0x7f)] && code != NULL {
            let address = self.word_address(base, k);
            let var = self.vertex_origin_var(code);
            self.b.store(var, address);
        }
    }

    pub(crate) fn vertex_sgpr_origin(&mut self, code: u8) -> u32 {
        let ty = self.b.ty_u64();
        let var = self.vertex_origin_var(code);
        self.b.load(ty, var)
    }

    pub(crate) fn vertex_extent_load(&mut self, address: u32) -> u32 {
        let ty = self.b.ty_u32();
        let ptr = self.title_ptr(address, ty, 4, 4);
        self.b.load_aligned(ty, ptr, 4)
    }

    pub fn read_sgpr64(&mut self, code: u8) -> u32 {
        let lo = self.read_sgpr(code);
        let hi = self.read_sgpr(code.saturating_add(1));
        self.pack_u64(lo, hi)
    }

    pub fn write_sgpr64(&mut self, code: u8, val_u64: u32) {
        let (lo, hi) = self.unpack_u64(val_u64);
        self.write_sgpr(code, lo);
        self.write_sgpr(code.saturating_add(1), hi);
    }

    pub fn read_scc(&mut self) -> u32 {
        if let Some(&v) = self.cache.get(&RegKey::Scc) {
            return v;
        }
        let bool_ty = self.b.ty_bool();
        let val = self.b.read_register(bool_ty, self.scc_var);
        self.cache.insert(RegKey::Scc, val);
        val
    }

    pub fn write_scc(&mut self, val_bool: u32) {
        self.track_written(WrittenRegs::set_scc);
        self.b.write_register(self.scc_var, val_bool);
        self.cache.insert(RegKey::Scc, val_bool);
    }

    pub(super) fn can_clobber_dead_vgprs(&self) -> bool {
        self.harness.is_none()
            && !self.cfg.uses_dynamic_vgprs
            && self.opts.probe.is_none()
    }

    fn invariant_format(&mut self, body: &Region) -> Option<([usize; 2], u8, super::mem::TypedVSharp)> {
        if self.opts.stage != ShaderStage::Compute
            || !matches!(self.opts.target.gfx, super::HostGfx::Gfx10_3 | super::HostGfx::Gfx12)
            || !self.opts.target.native_lanes()
            || self.wave64
            || !self.native_buffers()
            || self.quads
            || self.rq.is_active()
            || self.cfg.uses_dynamic_vgprs
            || self.harness.is_some()
            || self.opts.probe.is_some()
            || self.opts.card_check.is_some()
            || self.opts.card_range.is_some()
        {
            return None;
        }
        let head = &self.cfg.blocks[single_entry_block(body)?];
        let pair = head
            .insts
            .windows(2)
            .find(|pair| pair.iter().all(|i| i.name() == Some("buffer_load_format_xyz")))?;
        let resource = |inst: &Instruction| match inst.fields(false) {
            Fields::Buffer {
                rsrc: Operand::Scalar { code: r @ 0..=100, dwords: 4 },
                soffset: Operand::Const(128),
                offset: 0,
                offen: false,
                idxen: true,
                format: None,
                lds: false,
                tfe: false,
                cache,
                ..
            } if cache == Default::default() && self.buffer_modes.get(&inst.offset).is_none_or(|m| m.format.is_none()) => Some(r),
            _ => None,
        };
        let r = resource(&pair[0])?;
        if resource(&pair[1])? != r {
            return None;
        }
        let sites = [pair[0].offset, pair[1].offset];
        if sites.iter().any(|&site| self.mirror_buffers.fetches.contains(&site)) || r % 4 != 0 || self.cfg.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            i.name() == Some("buffer_load_format_xyz") && !sites.contains(&i.offset)
        }) {
            return None;
        }
        let mut blocks = Vec::new();
        collect_region_blocks(body, &mut blocks);
        let cfg = self.cfg;
        let writes = sgpr_writes(blocks.iter().flat_map(|&block| &cfg.blocks[block].insts))?;
        if writes.touches(usize::from(r), 4) {
            return None;
        }
        let word = self.read_sgpr(r + 3);
        Some((sites, r, self.native_typed_vsharp(word, None, false, 3)))
    }

    fn loop_xor_test(&self, body: &Region) -> Option<(usize, u8)> {
        if !self.native_lane_predicates || self.opts.stage != ShaderStage::Pixel || self.wave64 || self.nvidia_shapes {
            return None;
        }
        let Region::Seq(parts) = body else { return None };
        let [prefix @ .., test, Region::Block(step), Region::Continue] = parts.as_slice() else { return None };
        let Region::If { header, cond_op: Cond::Op("s_cbranch_scc0"), then_body, else_body: Some(exit) } = test else {
            return None;
        };
        if !self.region_is_empty(then_body) || !matches!(**exit, Region::Break) {
            return None;
        }
        let blocks = &self.cfg.blocks;
        let cmp = blocks[*header].insts.last()?;
        if !matches!(cmp.name(), Some("s_cmp_eq_i32" | "s_cmp_eq_u32")) {
            return None;
        }
        let Fields::Sop { src, .. } = cmp.fields(false) else { return None };
        let [Operand::Scalar { code: a @ 0..=105, .. }, Operand::Scalar { code: b @ 0..=105, .. }] = src[..] else {
            return None;
        };
        let (Region::Block(head) | Region::If { header: head, .. }) = prefix.first()? else { return None };
        let first = &blocks[*head].insts;
        let xor = first.iter().rposition(|i| i.name() == Some("s_xor_b32"))?;
        let Fields::Sop { dst: Some(result), src: args, .. } = first[xor].fields(false) else { return None };
        let Operand::Scalar { code: dst @ 0..=105, .. } = result else { return None };
        if dst == a || dst == b || (args != src && args[..] != [src[1], src[0]]) {
            return None;
        }
        let carry = blocks[*step].insts.first()?;
        if carry.name()? != "s_mov_b32" || !matches!(carry.fields(false),
            Fields::Sop { dst: Some(reg), src: value, .. } if src.contains(&reg) && value == [result])
        {
            return None;
        }
        let mut ids = Vec::new();
        for part in prefix {
            collect_region_blocks(part, &mut ids);
        }
        ids.push(*header);
        let rest = ids[1..].iter().flat_map(|&id| &blocks[id].insts);
        let writes = sgpr_writes(first[xor + 1..].iter().chain(rest))?;
        [a, b, dst].iter().all(|&r| !writes.has(usize::from(r))).then_some((cmp.offset, dst))
    }

    pub(crate) fn clobber_dead_loop_vgprs(&mut self, body: &Region) {
        if !self.can_clobber_dead_vgprs() {
            return;
        }
        let Some(head) = single_entry_block(body) else {
            return;
        };
        let Some(&live) = self.vgpr_live_in.get(head) else {
            return;
        };
        let mut blocks = Vec::new();
        collect_region_blocks(body, &mut blocks);
        let mut touched = effects::Vgprs::default();
        let wave64 = self.wave64;
        for b in blocks {
            for inst in &self.cfg.blocks[b].insts {
                let fields = inst.fields(wave64);
                let mut add = |op: &Operand| {
                    if let Operand::Vector { reg, dwords } = *op {
                        for k in 0..dwords.max(1) {
                            if let Some(r) = reg.checked_add(k) {
                                touched.insert(r);
                            }
                        }
                    }
                };
                match &fields {
                    Fields::Valu(v) => {
                        if let Some(d) = &v.dst {
                            add(d);
                        }
                    }
                    Fields::Vintrp { dst, .. } => add(dst),
                    Fields::Ds { dst: Some(d), .. } | Fields::Flat { dst: Some(d), .. } => add(d),
                    Fields::Buffer { data: Some(d), .. } => add(d),
                    Fields::Image { data, .. } => add(data),
                    _ => {}
                }
            }
        }
        let u32_ty = self.b.ty_u32();
        let mut clobber = None;
        for reg in (0..self.cfg.max_vgpr.min(256)).map(|r| r as u8) {
            if !touched.contains(reg)
                || live.contains(reg)
                || self.is_shared_vgpr(reg)
                || self.lane_regs.contains_key(&reg)
            {
                continue;
            }
            // NVIDIA can merge distinct live values when masked writes share an undefined input.
            let value = *clobber.get_or_insert_with(|| {
                if self.opts.target.nvidia_shapes {
                    self.b.const_u32(0)
                } else {
                    self.b.undef(u32_ty)
                }
            });
            let var = self.vgpr_var(reg);
            self.b.write_register(var, value);
            if self.w64.folded {
                self.each_half(|ctx| {
                    let var = ctx.vgpr_var(reg);
                    ctx.b.write_register(var, value);
                });
            }
        }
    }

    pub(super) fn vgpr_var(&mut self, reg: u8) -> u32 {
        let idx = reg as usize;
        if let Some(id) = self.vgpr_vars[idx] {
            return id;
        }
        let u32_ty = self.b.ty_u32();
        let live_entry = !self.can_clobber_dead_vgprs()
            || self.vgpr_live_in.first().is_none_or(|s| s.contains(reg));
        let init = live_entry.then(|| self.b.const_u32(0));
        let id = self.b.register(u32_ty, init);
        self.vgpr_vars[idx] = Some(id);
        id
    }

    pub fn read_vgpr(&mut self, reg: u8) -> u32 {
        if let Some(ptr) = self.shared_vgpr_slot(reg) {
            let u32_ty = self.b.ty_u32();
            return self.b.load(u32_ty, ptr);
        }
        let key = self.vgpr_key(reg);
        if let Some(&v) = self.cache.get(&key) {
            return v;
        }
        let u32_ty = self.b.ty_u32();
        let val = if let Some(arr) = self.vgpr_array_var {
            let ptr = self.vgpr_array_slot(arr, reg);
            self.b.load(u32_ty, ptr)
        } else {
            let var = self.vgpr_var(reg);
            self.b.read_register(u32_ty, var)
        };
        self.cache.insert(key, val);
        val
    }

    fn vgpr_array_slot(&mut self, arr: u32, reg: u8) -> u32 {
        let u32_ty = self.b.ty_u32();
        let clamped = (u32::from(reg)).min(self.vgpr_array_len.saturating_sub(1));
        let idx_c = self.b.const_u32(clamped);
        let ptr_ty = self.b.ty_ptr(SC_FUNCTION, u32_ty);
        self.b.access_chain(ptr_ty, arr, &[idx_c])
    }

    pub fn write_vgpr_raw(&mut self, reg: u8, val: u32) {
        let key = self.vgpr_key(reg);
        self.track_written(|w| match key {
            RegKey::Upper(reg) => w.set_upper(reg),
            _ => w.set_vgpr(reg),
        });
        if let Some(arr) = self.vgpr_array_var {
            let ptr = self.vgpr_array_slot(arr, reg);
            self.b.store(ptr, val);
        } else {
            let var = self.vgpr_var(reg);
            self.b.write_register(var, val);
        }
        self.cache.insert(key, val);
    }

    #[inline]
    pub(super) fn vgpr_is_unmasked(&self, reg: u8) -> bool {
        self.unmasked_vgprs.is_some_and(|bits| {
            let idx = usize::from(reg);
            (bits[idx >> 6] >> (idx & 63)) & 1 != 0
        })
    }

    pub fn write_vgpr(&mut self, reg: u8, val: u32) {
        if let Some(ptr) = self.shared_vgpr_slot(reg) {
            self.store_shared_vgpr(ptr, val);
            return;
        }
        if self.is_shared_vgpr(reg) && !self.w64.folded {
            self.write_shared_vgpr(reg, val);
            return;
        }
        if (!self.cfg.modifies_exec || self.exec_all || self.whole_quads_hold() || self.vgpr_is_unmasked(reg))
            && self.lane_gate.is_none()
        {
            self.write_vgpr_raw(reg, val);
            return;
        }
        let old = self.read_vgpr(reg);
        let mut active = self.exec_active();
        if let Some(gate) = self.lane_gate {
            let bool_ty = self.b.ty_bool();
            active = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[active, gate]);
        }
        let u32_ty = self.b.ty_u32();
        let merged = self.b.select(u32_ty, active, val, old);
        self.write_vgpr_raw(reg, merged);
    }

    pub(crate) fn is_shared_vgpr(&self, reg: u8) -> bool {
        self.wave64 && self.opts.vgprs != 0 && u16::from(reg) >= self.opts.vgprs
    }

    fn shared_in_memory(&self) -> bool {
        self.wave64
            && self.opts.vgprs != 0
            && self.opts.stage == ShaderStage::Compute
            && self.harness.is_none()
            && !self.w64.folded
    }

    fn shared_vgpr_rows(&self) -> u32 {
        (self.vgpr_array_len.max(u32::from(self.opts.vgprs) + 1)) - u32::from(self.opts.vgprs)
    }

    fn shared_vgpr_slot(&mut self, reg: u8) -> Option<u32> {
        if !self.shared_in_memory() || !self.is_shared_vgpr(reg) {
            return None;
        }
        let rows = self.shared_vgpr_rows();
        let which = (u32::from(reg) - u32::from(self.opts.vgprs)).min(rows - 1);
        let which = self.b.const_u32(which);
        Some(self.shared_vgpr_row(which))
    }

    fn shared_vgpr_row(&mut self, which: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let regs = self.shared_vgpr_rows();
        let var = match self.shared_vgpr_var {
            Some(v) => v,
            None => {
                let threads = self.group_lanes();
                let waves = threads.div_ceil(64);
                let arr_ty = self.b.ty_array(u32_ty, waves * regs * 32);
                let ptr_ty = self.b.ty_ptr(SC_WORKGROUP, arr_ty);
                let v = self.b.global_var(ptr_ty, SC_WORKGROUP);
                self.b.name(v, "shared_vgprs");
                self.b.add_interface_var(v);
                self.shared_vgpr_var = Some(v);
                v
            }
        };
        let wave = self.subgroup_id();
        let lane = self.subgroup_local_id();
        let c31 = self.b.const_u32(31);
        let c32 = self.b.const_u32(32);
        let regs_c = self.b.const_u32(regs);
        let row = self.b.emit_res(OP_I_MUL, u32_ty, &[wave, regs_c]);
        let row = self.b.emit_res(OP_I_ADD, u32_ty, &[row, which]);
        let row = self.b.emit_res(OP_I_MUL, u32_ty, &[row, c32]);
        let column = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[lane, c31]);
        let idx = self.b.emit_res(OP_I_ADD, u32_ty, &[row, column]);
        let ptr_ty = self.b.ty_ptr(SC_WORKGROUP, u32_ty);
        self.b.access_chain(ptr_ty, var, &[idx])
    }

    fn writing_lanes(&mut self) -> Option<u32> {
        let bool_ty = self.b.ty_bool();
        let mut active = (self.cfg.modifies_exec && !self.exec_all).then(|| self.exec_active());
        if let Some(gate) = self.lane_gate {
            active = Some(match active {
                Some(on) => self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[on, gate]),
                None => gate,
            });
        }
        active
    }

    fn store_shared_vgpr(&mut self, ptr: u32, val: u32) {
        let active = self.writing_lanes();
        self.store_shared_vgpr_from(ptr, val, active);
    }

    fn store_shared_vgpr_from(&mut self, ptr: u32, val: u32, active: Option<u32>) {
        let bool_ty = self.b.ty_bool();
        let lane = self.subgroup_local_id();
        let c32 = self.b.const_u32(32);
        let high = self
            .b
            .emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[lane, c32]);
        let low = self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[high]);
        for half in [low, high] {
            let writes = match active {
                Some(on) => self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[on, half]),
                None => half,
            };
            self.if_then(writes, |ctx| ctx.b.store(ptr, val));
            let scope = self.b.const_u32(SCOPE_SUBGROUP);
            let sem = self
                .b
                .const_u32(MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_WORKGROUP_MEMORY);
            self.b.emit(OP_MEMORY_BARRIER, &[scope, sem]);
        }
        self.invalidate_cache();
    }

    fn write_shared_vgpr(&mut self, reg: u8, val: u32) {
        let active = self.writing_lanes();
        let old = self.read_vgpr(reg);
        let merged = self.mirror_shared_write(val, old, active);
        self.write_vgpr_raw(reg, merged);
    }

    fn mirror_shared_write(&mut self, val: u32, old: u32, active: Option<u32>) -> u32 {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_SHUFFLE);
        let zero = self.b.const_u32(0);
        let one = self.b.const_u32(1);
        let writes = active.map_or(one, |on| self.b.select(u32_ty, on, one, zero));
        let lane = self.subgroup_local_id();
        let c31 = self.b.const_u32(31);
        let c32 = self.b.const_u32(32);
        let low = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[lane, c31]);
        let high = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[lane, c32]);
        let scope = self.b.const_u32(SCOPE_SUBGROUP);
        let [low_val, low_on, high_val, high_on] =
            [(val, low), (writes, low), (val, high), (writes, high)].map(|(x, from)| {
                self.b
                    .emit_res(OP_GROUP_NON_UNIFORM_SHUFFLE, u32_ty, &[scope, x, from])
            });
        let low_on = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[low_on, zero]);
        let high_on = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[high_on, zero]);
        let kept = self.b.select(u32_ty, low_on, low_val, old);
        self.b.select(u32_ty, high_on, high_val, kept)
    }

    pub(crate) fn write_shared_lane(&mut self, reg: u8, target_lane: u32, val: u32) {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let lane = self.subgroup_local_id();
        if let Some(ptr) = self.shared_vgpr_slot(reg) {
            let is_target = self.b.emit_res(OP_I_EQUAL, bool_ty, &[lane, target_lane]);
            self.store_shared_vgpr_from(ptr, val, Some(is_target));
            return;
        }
        let c31 = self.b.const_u32(31);
        let column = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[lane, c31]);
        let target_column = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[target_lane, c31]);
        let hit = self.b.emit_res(OP_I_EQUAL, bool_ty, &[column, target_column]);
        let old = self.read_vgpr(reg);
        let res = self.b.select(u32_ty, hit, val, old);
        self.write_vgpr_raw(reg, res);
    }

    fn dynamic_vgpr_ptr(&mut self, base_reg: u8, offset_u32: u32) -> (u32, u32, u32) {
        let arr = self.vgpr_array_var.expect("relative moves allocate a VGPR array");
        let bool_ty = self.b.ty_bool();
        let u32_ty = self.b.ty_u32();
        let base_c = self.b.const_u32(u32::from(base_reg));
        let limit = self.b.const_u32(self.vgpr_array_len.saturating_sub(u32::from(base_reg)));
        let inside = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[offset_u32, limit]);
        let idx = self.b.emit_res(OP_I_ADD, u32_ty, &[base_c, offset_u32]);
        let zero = self.b.const_u32(0);
        let idx = self.b.select(u32_ty, inside, idx, zero);
        let ptr_ty = self.b.ty_ptr(SC_FUNCTION, u32_ty);
        (self.b.access_chain(ptr_ty, arr, &[idx]), inside, idx)
    }

    fn relative_reaches_shared(&self) -> bool {
        self.wave64 && self.opts.vgprs != 0 && self.vgpr_array_len > u32::from(self.opts.vgprs)
    }

    fn relative_shared(&mut self, inside: u32, idx: u32) -> (u32, u32) {
        let bool_ty = self.b.ty_bool();
        let u32_ty = self.b.ty_u32();
        let base = self.b.const_u32(u32::from(self.opts.vgprs));
        let past = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[idx, base]);
        let shared = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[inside, past]);
        let from_base = self.b.emit_res(OP_I_SUB, u32_ty, &[idx, base]);
        let zero = self.b.const_u32(0);
        (shared, self.b.select(u32_ty, shared, from_base, zero))
    }

    fn load_dynamic(&mut self, ptr: u32, inside: u32, idx: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let private = self.b.load(u32_ty, ptr);
        if !self.relative_reaches_shared() || !self.shared_in_memory() {
            return private;
        }
        let (shared, which) = self.relative_shared(inside, idx);
        let slot = self.shared_vgpr_row(which);
        let row = self.b.load(u32_ty, slot);
        self.b.select(u32_ty, shared, row, private)
    }

    pub fn read_vgpr_dynamic(&mut self, base_reg: u8, offset_u32: u32) -> u32 {
        let (ptr, inside, idx) = self.dynamic_vgpr_ptr(base_reg, offset_u32);
        self.load_dynamic(ptr, inside, idx)
    }

    pub fn write_vgpr_dynamic(&mut self, base_reg: u8, offset_u32: u32, val: u32) {
        let (ptr, inside, idx) = self.dynamic_vgpr_ptr(base_reg, offset_u32);
        self.store_dynamic(ptr, inside, idx, val);
    }

    fn store_dynamic(&mut self, ptr: u32, inside: u32, idx: u32, val: u32) {
        if !self.relative_reaches_shared() {
            self.store_relative_vgpr(ptr, inside, val);
            return;
        }
        let bool_ty = self.b.ty_bool();
        let u32_ty = self.b.ty_u32();
        let (shared, which) = self.relative_shared(inside, idx);
        let lanes = self.writing_lanes();
        let writes_shared = match lanes {
            Some(on) => self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[on, shared]),
            None => shared,
        };
        if self.shared_in_memory() {
            let private = self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[shared]);
            let private = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[inside, private]);
            self.store_relative_vgpr(ptr, private, val);
            let slot = self.shared_vgpr_row(which);
            self.store_shared_vgpr_from(slot, val, Some(writes_shared));
            return;
        }
        let old = self.b.load(u32_ty, ptr);
        let mirrored = self.mirror_shared_write(val, old, Some(writes_shared));
        let mut active = inside;
        if let Some(on) = lanes {
            active = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[active, on]);
        }
        let private = self.b.select(u32_ty, active, val, old);
        let merged = self.b.select(u32_ty, shared, mirrored, private);
        self.b.store(ptr, merged);
        self.drop_cached_vgprs();
    }

    fn store_relative_vgpr(&mut self, ptr: u32, inside: u32, val: u32) {
        let bool_ty = self.b.ty_bool();
        let u32_ty = self.b.ty_u32();
        let mut active = inside;
        if self.cfg.modifies_exec && !self.exec_all {
            let exec = self.exec_active();
            active = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[active, exec]);
        }
        if let Some(gate) = self.lane_gate {
            active = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[active, gate]);
        }
        let old = self.b.load(u32_ty, ptr);
        let merged = self.b.select(u32_ty, active, val, old);
        self.b.store(ptr, merged);
        self.drop_cached_vgprs();
    }

    pub fn swap_vgprs_dynamic(&mut self, dst: u8, dst_offset: u32, src: u8, src_offset: u32) {
        let (a, a_inside, a_idx) = self.dynamic_vgpr_ptr(dst, dst_offset);
        let (b, b_inside, b_idx) = self.dynamic_vgpr_ptr(src, src_offset);
        let bool_ty = self.b.ty_bool();
        let inside = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[a_inside, b_inside]);
        let a_val = self.load_dynamic(a, a_inside, a_idx);
        let b_val = self.load_dynamic(b, b_inside, b_idx);
        self.store_dynamic(a, inside, a_idx, b_val);
        self.store_dynamic(b, inside, b_idx, a_val);
    }

    pub fn pack_u64(&mut self, lo: u32, hi: u32) -> u32 {
        let u64_ty = self.b.ty_u64();
        let uvec2_ty = self.b.ty_uvec2();
        let pair = self.b.composite_construct(uvec2_ty, &[lo, hi]);
        self.b.bitcast(u64_ty, pair)
    }

    pub fn unpack_u64(&mut self, val_u64: u32) -> (u32, u32) {
        let u32_ty = self.b.ty_u32();
        let uvec2_ty = self.b.ty_uvec2();
        let pair = self.b.bitcast(uvec2_ty, val_u64);
        let lo = self.b.composite_extract(u32_ty, pair, 0);
        let hi = self.b.composite_extract(u32_ty, pair, 1);
        (lo, hi)
    }

    pub fn hw_subgroup_local_id(&mut self) -> u32 {
        let var = if let Some(v) = self.subgroup_local_id_var {
            v
        } else {
            self.b.add_capability(CAP_GROUP_NON_UNIFORM);
            let u32_ty = self.b.ty_u32();
            let v = self.builtin_input(u32_ty, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID);
            if self.opts.stage == ShaderStage::Pixel && self.harness.is_none() {
                self.b.decorate(v, DEC_FLAT, &[]);
            }
            self.subgroup_local_id_var = Some(v);
            v
        };
        let u32_ty = self.b.ty_u32();
        self.b.load(u32_ty, var)
    }

    pub fn subgroup_local_id(&mut self) -> u32 {
        if self.w64.active() {
            return self.w64_lane_id();
        }
        self.hw_subgroup_local_id()
    }

    pub(super) fn plain_scalar_load(&self, offset: usize) -> bool {
        !self.code.reads(offset)
            && self.plan.space(offset) == super::task::Space::Memory
            && !self.table_cbv.desc_loads.contains_key(&offset)
            && !self.table_cbv.buffer_loads.contains_key(&offset)
            && self.task.meshlet.as_ref().is_none_or(|m| m.words(offset).is_none())
    }

    pub(super) fn title_space(&self) -> bool {
        self.space == super::task::Space::Memory && !self.code_space
    }

    fn cache_single_exec_lane(&mut self) {
        let lo = self.read_sgpr(126);
        let hi = self.read_sgpr(127);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_BALLOT);
        let mask = self.pack_u64(lo, hi);
        let one = self.b.const_u64(1);
        let u64_ty = self.b.ty_u64();
        let below = self.b.emit_res(OP_I_SUB, u64_ty, &[mask, one]);
        let (lo, hi) = self.unpack_u64(below);
        let zero = self.b.const_u32(0);
        let ty = self.b.ty_uvec4();
        let bits = self.b.composite_construct(ty, &[lo, hi, zero, zero]);
        let scope = self.b.const_u32(SCOPE_SUBGROUP);
        let ty = self.b.ty_u32();
        let first = self.b.emit_res(
            OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
            ty,
            &[scope, GROUP_OPERATION_REDUCE, bits],
        );
        let lane = self.subgroup_local_id();
        let ty = self.b.ty_bool();
        let active = self.b.emit_res(OP_I_EQUAL, ty, &[lane, first]);
        self.cache.insert(RegKey::ExecLane, active);
    }

    pub fn exec_active(&mut self) -> u32 {
        if !self.cfg.modifies_exec || self.exec_all {
            return self.b.const_bool(true);
        }
        if self.lane_masks() {
            return self.known_mask(126);
        }
        let key = if self.w64.folded && self.lane_half() == 1 { RegKey::UpperExec } else { RegKey::ExecLane };
        if let Some(&v) = self.cache.get(&key) {
            return v;
        }
        let lo = self.read_sgpr(126);
        let hi = if self.wave64 {
            self.read_sgpr(127)
        } else {
            self.b.const_u32(0)
        };
        let v = self.lane_bit_from_mask(lo, hi);
        self.cache.insert(key, v);
        v
    }

    fn alloc_region_coop_var_pair(&mut self, idx: usize) -> (u32, u32) {
        if let Some(&pair) = self.region_coop_vars.get(idx) {
            return pair;
        }
        let u32_ty = self.b.ty_u32();
        let zero = self.b.const_u32(0);
        let pair = (
            self.b.local_var_init(u32_ty, zero),
            self.b.local_var_init(u32_ty, zero),
        );
        self.region_coop_vars.push(pair);
        pair
    }

    fn alloc_region_coop_pred_var(&mut self, idx: usize) -> u32 {
        if let Some(&var) = self.region_coop_pred_vars.get(idx) {
            return var;
        }
        let bool_ty = self.b.ty_bool();
        let f = self.b.const_bool(false);
        let var = self.b.local_var_init(bool_ty, f);
        self.region_coop_pred_vars.push(var);
        var
    }

    fn exec_masked(&mut self, pred: u32, mask_exec: bool) -> u32 {
        if !mask_exec || !self.cfg.modifies_exec {
            return pred;
        }
        let bool_ty = self.b.ty_bool();
        let act = self.exec_active();
        self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[pred, act])
    }

    fn region_ballot(&mut self, pred: u32, is_local: bool, remask: bool) -> (u32, u32) {
        if !self.w64.active() {
            return self.ballot_lane_bool(pred, !(self.compact_lanes || self.amd_lane_elision()) && remask);
        }
        if self.w64.folded {
            let eff = self.exec_masked(pred, !self.compact_lanes && remask);
            let word = self.half_ballot(eff);
            return (word, word);
        }
        if is_local {
            return self.ballot_w64_local(pred, true);
        }
        let eff = self.exec_masked(pred, true);
        self.w64_ballot(eff)
    }

    pub(super) fn w64_upper_half(&mut self, zero: u32) -> u32 {
        let bool_ty = self.b.ty_bool();
        let hi_bit = if self.opts.target.half_by_bit {
            let word = self.b.ty_u32();
            let lane = self.load_local_invocation_index();
            let bit = self.b.const_u32(32);
            self.b.emit_res(OP_BITWISE_AND, word, &[lane, bit])
        } else {
            self.w64_half_index()
        };
        let upper = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[hi_bit, zero]);
        if self.b.project_masks {
            self.b.upper_half.insert(upper);
        }
        upper
    }

    fn w64_local_word(&mut self, lo: u32, hi: u32, zero: u32) -> u32 {
        if self.w64.folded {
            return if self.lane_half() == 1 { hi } else { lo };
        }
        let u32_ty = self.b.ty_u32();
        let is_hi = self.w64_upper_half(zero);
        self.b.select(u32_ty, is_hi, hi, lo)
    }

    fn deferred_ballot(&mut self, pred: u32, pair: bool, is_local: bool) -> (u32, u32) {
        let u32_ty = self.b.ty_u32();
        let zero = self.b.const_u32(0);
        let lo = self.b.emit_res(OP_COPY_OBJECT, u32_ty, &[zero]);
        let hi = if pair {
            self.b.emit_res(OP_COPY_OBJECT, u32_ty, &[zero])
        } else {
            zero
        };
        self.region_ballots.insert(lo, (pred, 0, is_local));
        if pair {
            self.region_ballots.insert(hi, (pred, 1, is_local));
        }
        (lo, hi)
    }

    pub(crate) fn ballot_w64_local(&mut self, pred_bool: u32, mask_exec: bool) -> (u32, u32) {
        let u32_ty = self.b.ty_u32();
        let eff = self.exec_masked(pred_bool, mask_exec);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_BALLOT);
        let uvec4_ty = self.b.ty_uvec4();
        let scope = self.b.const_u32(SCOPE_SUBGROUP);
        let ballot = self
            .b
            .emit_res(OP_GROUP_NON_UNIFORM_BALLOT, uvec4_ty, &[scope, eff]);
        let hw_lo = self.b.composite_extract(u32_ty, ballot, 0);
        let zero = self.b.const_u32(0);
        let is_hi = self.w64_upper_half(zero);
        let lo = self.b.select(u32_ty, is_hi, zero, hw_lo);
        let hi = self.b.select(u32_ty, is_hi, hw_lo, zero);
        (lo, hi)
    }

    pub fn ballot_lane_bool(&mut self, pred_bool: u32, mask_exec: bool) -> (u32, u32) {
        let u32_ty = self.b.ty_u32();
        if self.w64.folded {
            if self.in_region && mask_exec {
                return self.deferred_ballot(pred_bool, true, false);
            }
            let eff = self.exec_masked(pred_bool, mask_exec);
            let word = self.half_ballot(eff);
            return (word, word);
        }
        if self.w64.active() {
            let is_local =
                self.w64_local_half || self.w64.local_ballots.contains(&(self.at as usize));
            if self.in_region && mask_exec {
                return self.deferred_ballot(pred_bool, true, is_local);
            }
            if is_local {
                return self.ballot_w64_local(pred_bool, mask_exec);
            }
            let eff = self.exec_masked(pred_bool, mask_exec);
            return self.w64_ballot(eff);
        }
        if (self.compact_lanes || self.amd_lane_elision()) && self.in_region && mask_exec {
            return self.deferred_ballot(pred_bool, self.wave64, false);
        }
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_BALLOT);
        let eff = self.exec_masked(pred_bool, mask_exec);
        let uvec4_ty = self.b.ty_uvec4();
        let scope = self.b.const_u32(SCOPE_SUBGROUP);
        let ballot = self
            .b
            .emit_res(OP_GROUP_NON_UNIFORM_BALLOT, uvec4_ty, &[scope, eff]);
        let lo = self.b.composite_extract(u32_ty, ballot, 0);
        let hi = if self.wave64 {
            self.b.composite_extract(u32_ty, ballot, 1)
        } else {
            self.b.const_u32(0)
        };
        if self.in_region && mask_exec {
            self.region_ballots.insert(lo, (pred_bool, 0, false));
            if self.wave64 {
                self.region_ballots.insert(hi, (pred_bool, 1, false));
            }
        }
        (lo, hi)
    }

    fn set_lane_bool(&mut self, c: u8, pred: u32) {
        if self.wave64 && c > 0 {
            self.lane_bool_cache.remove(&(c - 1));
        }
        if self.wave64 {
            self.lane_bool_cache.remove(&(c.saturating_add(1) & 0x7F));
        }
        self.lane_bool_cache.insert(c, pred);
    }

    pub(crate) fn write_lane_mask(&mut self, code: u8, pred_bool: u32, is_scalar_uniform: bool) {
        if self.sgpr_is_void(code) {
            return;
        }
        if self.w64.folded && self.half.is_none() && is_scalar_uniform {
            self.write_uniform_mask(code, pred_bool);
            return;
        }
        let c = code & 0x7F;
        let bool_ty = self.b.ty_bool();
        if self.lane_masks() {
            if self.in_region {
                let word = self.mask_op_at(self.at as usize).word != [false; 2];
                self.write_mask(c, pred_bool);
                self.region_masks.retain(|&(code, _)| code != c);
                self.region_masks.push((c, word));
                return;
            }
            let active = self.exec_active();
            let yes = self.b.const_bool(true);
            let bit = if active == yes {
                pred_bool
            } else {
                self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[pred_bool, active])
            };
            self.define_mask(c, bit);
            return;
        }
        let eff_for_cache = |ctx: &mut Self| -> u32 {
            if ctx.in_region || !ctx.cfg.modifies_exec || ctx.exec_all {
                pred_bool
            } else {
                let act = ctx.exec_active();
                ctx.b.emit_res(OP_LOGICAL_AND, bool_ty, &[pred_bool, act])
            }
        };
        if self.compact_lanes || self.amd_lane_elision() {
            match self.cur_lane_bool_mode {
                LaneBoolMode::LocalOnly => {
                    let eff = eff_for_cache(self);
                    if self.in_region {
                        self.region_pending.remove(&c);
                        self.region_local_killed.push(c);
                        if self.wave64 {
                            let c1 = c.saturating_add(1) & 0x7F;
                            self.region_pending.remove(&c1);
                            self.region_local_killed.push(c1);
                        }
                    }
                    self.set_lane_bool(c, eff);
                    return;
                }
                LaneBoolMode::RegionPhiOnly if self.in_region => {
                    self.region_pending.insert(c, (pred_bool, 0, true, true));
                    if self.wave64 {
                        self.region_pending
                            .insert(c.saturating_add(1) & 0x7F, (pred_bool, 1, true, true));
                    }
                    self.set_lane_bool(c, pred_bool);
                    return;
                }
                _ => {}
            }
        }
        let u32_ty = self.b.ty_u32();
        let (lo, hi) = if is_scalar_uniform {
            let zero = self.b.const_u32(0);
            let exec_lo = self.read_sgpr(126);
            let exec_hi = if self.wave64 {
                self.read_sgpr(127)
            } else {
                zero
            };
            (
                self.b.select(u32_ty, pred_bool, exec_lo, zero),
                self.b.select(u32_ty, pred_bool, exec_hi, zero),
            )
        } else {
            self.ballot_lane_bool(pred_bool, true)
        };
        self.write_mask_words(code, lo, hi);
        if self.lane_bool_pass_active {
            let eff = eff_for_cache(self);
            self.lane_bool_cache.insert(c, eff);
        }
    }

    pub fn lane_bit_from_mask(&mut self, lo: u32, hi: u32) -> u32 {
        if self.w64.lanes_alone {
            return self.w64_lane_bit_from_mask(lo, hi);
        }
        let (lo, hi) = if self.w64.active() {
            if !self.b.project_masks && !self.w64.folded {
                return self.w64_lane_bit_from_mask(lo, hi);
            }
            let zero = self.b.const_u32(0);
            (self.w64_local_word(lo, hi, zero), zero)
        } else {
            (lo, hi)
        };
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_BALLOT);
        let uvec4_ty = self.b.ty_uvec4();
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let hi = if self.wave64 && !(self.opts.nvk_pixel() || self.wave_halves && self.b.project_masks) { hi } else { zero };
        let mask = self.b.composite_construct(uvec4_ty, &[lo, hi, zero, zero]);
        let scope = self.b.const_u32(SCOPE_SUBGROUP);
        self.b
            .emit_res(OP_GROUP_NON_UNIFORM_INVERSE_BALLOT, bool_ty, &[scope, mask])
    }

    pub(crate) fn exec_bit_of_lane(&mut self, index: u32, within_half: bool) -> Option<u32> {
        if !self.cfg.modifies_exec || self.exec_all {
            return None;
        }
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let lo = self.read_sgpr(126);
        let c31 = self.b.const_u32(31);
        let word = if self.wave64 {
            let hi = self.read_sgpr(127);
            if within_half && self.w64.folded {
                self.w64_local_word(lo, hi, 0)
            } else {
                let c32 = self.b.const_u32(32);
                let upper = if within_half && self.w64.active() {
                    let v_lane = self.w64_lane_id();
                    self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[v_lane, c32])
                } else {
                    self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[index, c32])
                };
                self.b.select(u32_ty, upper, hi, lo)
            }
        } else {
            lo
        };
        let shift = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[index, c31]);
        let bit = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[word, shift]);
        let one = self.b.const_u32(1);
        let bit = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[bit, one]);
        let zero = self.b.const_u32(0);
        Some(self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[bit, zero]))
    }

    pub fn emit_guarded<F>(&mut self, body: F)
    where
        F: FnOnce(&mut Self),
    {
        if !self.cfg.modifies_exec || self.exec_all {
            body(self);
            return;
        }
        let active = self.exec_active();
        let then_lbl = self.b.alloc_id();
        let merge_lbl = self.b.alloc_id();
        let saved = self.can_propagate_dom_cache().then(|| self.cache.clone());
        self.b.selection_merge_lanes(merge_lbl);
        self.b.branch_cond(active, then_lbl, merge_lbl);
        self.b.label(then_lbl);
        self.enter_dom_arm(saved.as_ref());
        body(self);
        self.b.branch(merge_lbl);
        self.b.label(merge_lbl);
        let written = saved.is_some().then(|| self.pop_written_track());
        self.leave_dom(saved, written);
    }

    pub fn read_op_u32(&mut self, op: &Operand) -> u32 {
        match *op {
            Operand::Scalar { code, .. } => self.read_sgpr(code),
            Operand::Vector { reg, .. } => self.read_vgpr(reg),
            Operand::Literal(x) => self.b.const_u32(x),
            Operand::Const(c @ 251..=253) => {
                let flag = match c {
                    251 => self.is_reg_mask_zero(106),
                    252 => self.is_reg_mask_zero(126),
                    _ => self.read_scc(),
                };
                let u32_ty = self.b.ty_u32();
                let one = self.b.const_u32(1);
                let zero = self.b.const_u32(0);
                self.b.select(u32_ty, flag, one, zero)
            }
            Operand::Const(c) => self.b.const_u32(inline_const(c).unwrap_or(0)),
            Operand::Attr { .. } => self.b.const_u32(0),
        }
    }

    pub fn read_op_u64(&mut self, op: &Operand) -> u32 {
        match *op {
            Operand::Scalar { code, dwords } => {
                if dwords >= 2 {
                    self.read_sgpr64(code)
                } else {
                    let lo = self.read_sgpr(code);
                    let zero = self.b.const_u32(0);
                    self.pack_u64(lo, zero)
                }
            }
            Operand::Vector { reg, dwords } => {
                let lo = self.read_vgpr(reg);
                let hi = if dwords >= 2 {
                    self.read_vgpr(reg.saturating_add(1))
                } else {
                    self.b.const_u32(0)
                };
                self.pack_u64(lo, hi)
            }
            Operand::Literal(x) => {
                // GFX10 64-bit literal: zero-extended for integer/mask, shifted for f64 (handled separately for f64)
                self.b.const_u64(u64::from(x))
            }
            Operand::Const(c) => match crate::gfx10::inline(c, 64) {
                Some(v) => self.b.const_u64(v),
                None => {
                    let lo = self.read_op_u32(op);
                    let u64_ty = self.b.ty_u64();
                    self.b.emit_res(OP_U_CONVERT, u64_ty, &[lo])
                }
            },
            Operand::Attr { .. } => self.b.const_u64(0),
        }
    }

    pub fn read_op_i64(&mut self, op: &Operand) -> u32 {
        match *op {
            Operand::Literal(x) => self.b.const_u64(i64::from(x as i32) as u64),
            _ => self.read_op_u64(op),
        }
    }

    /// Reads an operand as a 64-bit float (`f64`): GFX10 32-bit literal occupies the HIGH 32 bits of f64!
    pub fn read_op_f64(&mut self, op: &Operand) -> u32 {
        let f64_ty = self.b.ty_f64();
        match *op {
            Operand::Literal(x) => {
                let bits = u64::from(x) << 32;
                self.b.const_f64_bits(bits)
            }
            _ => {
                let u = self.read_op_u64(op);
                self.b.bitcast(f64_ty, u)
            }
        }
    }

    pub fn read_op_u16(&mut self, op: &Operand, high_half: bool) -> u32 {
        let u16_ty = self.b.ty_u16();
        let u32_ty = self.b.ty_u32();
        match *op {
            Operand::Const(c) => {
                let word = crate::gfx10::inline(c, 16).unwrap_or_default();
                self.b.const_u16((word >> if high_half { 16 } else { 0 }) as u16)
            }
            Operand::Literal(x) => {
                let h = if high_half { (x >> 16) as u16 } else { x as u16 };
                self.b.const_u16(h)
            }
            _ => {
                let v = self.read_op_u32(op);
                let shifted = if high_half {
                    let c16 = self.b.const_u32(16);
                    self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[v, c16])
                } else {
                    v
                };
                self.b.emit_res(OP_U_CONVERT, u16_ty, &[shifted])
            }
        }
    }

    pub(crate) fn is_reg_mask_zero_local(&mut self, base_sgpr: u8) -> u32 {
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let lo = self.read_sgpr(base_sgpr);
        let hi = self.read_sgpr(base_sgpr.saturating_add(1));
        let my_word = self.w64_local_word(lo, hi, zero);
        self.b.emit_res(OP_I_EQUAL, bool_ty, &[my_word, zero])
    }

    pub fn is_reg_mask_zero(&mut self, base_sgpr: u8) -> u32 {
        let bool_ty = self.b.ty_bool();
        let u32_ty = self.b.ty_u32();
        if self.w64_local_half && self.w64.active() && base_sgpr == 126 {
            return self.is_reg_mask_zero_local(126);
        }
        if base_sgpr == 126 && self.lane_masks() {
            return self.no_lane(126);
        }
        let mut v = self.read_sgpr(base_sgpr);
        if self.wave64 && !(self.wave_halves && self.opts.nvk_ir() && !self.w64.lanes_alone) {
            let hi = self.read_sgpr(base_sgpr.saturating_add(1));
            v = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[v, hi]);
        }
        let zero = self.b.const_u32(0);
        self.b.emit_res(OP_I_EQUAL, bool_ty, &[v, zero])
    }

    pub(crate) fn scc_from_u64_nz(&mut self, res: u32) -> u32 {
        let bool_ty = self.b.ty_bool();
        if self.w64_local_half
            && self.w64.active()
            && self.w64_local_scc64.contains(&(self.at as usize))
        {
            let zero = self.b.const_u32(0);
            let (lo, hi) = self.unpack_u64(res);
            let my_word = self.w64_local_word(lo, hi, zero);
            self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[my_word, zero])
        } else {
            let zero64 = self.b.const_u64(0);
            self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[res, zero64])
        }
    }

    pub(crate) fn frag_coord(&mut self) -> u32 {
        if let Some(v) = self.frag_coord_var {
            return v;
        }
        let vec4_ty = self.b.ty_vec4_f32();
        let v = self.builtin_input(vec4_ty, BUILTIN_FRAG_COORD);
        self.frag_coord_var = Some(v);
        v
    }

    fn demote_hidden_quad_pixels(&mut self) {
        let u32_ty = self.b.ty_u32();
        let f32_ty = self.b.ty_f32();
        let bool_ty = self.b.ty_bool();
        let vec4_ty = self.b.ty_vec4_f32();
        let var = self.frag_coord();
        let fc = self.b.load(vec4_ty, var);
        let one = self.b.const_u32(1);
        let mut at = [0u32; 2];
        for (c, out) in at.iter_mut().enumerate() {
            let f = self.b.composite_extract(f32_ty, fc, c as u32);
            let u = self.b.emit_res(OP_CONVERT_F_TO_U, u32_ty, &[f]);
            *out = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[u, one]);
        }
        let row = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[at[1], one]);
        let pixel = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[at[0], row]);
        let pc_var = self.b.push_constants_var();
        self.b.add_interface_var(pc_var);
        let hidden = self.push_word(super::QUAD_HIDDEN);
        let bits = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[hidden, pixel]);
        let bit = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[bits, one]);
        let zero = self.b.const_u32(0);
        let dead = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[bit, zero]);
        self.demote_if(dead);
    }

    fn demote_if(&mut self, dead: u32) {
        let demote_lbl = self.b.alloc_id();
        let cont_lbl = self.b.alloc_id();
        self.b.selection_merge(cont_lbl);
        self.b.branch_cond(dead, demote_lbl, cont_lbl);
        self.b.label(demote_lbl);
        self.b.add_capability(CAP_DEMOTE_TO_HELPER_INVOCATION);
        self.b.emit(OP_DEMOTE_TO_HELPER_INVOCATION, &[]);
        self.uses_demote = true;
        self.b.branch(cont_lbl);
        self.b.label(cont_lbl);
        self.invalidate_cache();
    }

    fn init_exec(&mut self) {
        if self.opts.stage == ShaderStage::Pixel && self.opts.target.quad_mask_word && !self.opts.no_hidden_pixels {
            self.demote_hidden_quad_pixels();
        }
        let bool_ty = self.b.ty_bool();
        let (lo, hi) = if self.opts.stage == ShaderStage::Compute
            && !self.opts.target.gfx.gfx10()
            && self.opts.target.native_lanes()
            && !self.opts.target.nvidia_shapes
            && self.opts.harness.is_none()
            && !self.opts.dispatch_threads
            && super::full_compute_waves(self.opts.workgroup_size)
        {
            let full = self.b.const_u32(u32::MAX);
            (full, if self.wave64 { full } else { self.b.const_u32(0) })
        } else if self.w64.active()
            && !(self.opts.dispatch_threads && self.opts.stage == ShaderStage::Compute)
        {
            self.w64_initial_exec_mask()
        } else if self.w64.folded {
            self.folded_dispatch_exec()
        } else {
            let live = if self.opts.stage == ShaderStage::Pixel {
                self.b.add_capability(CAP_DEMOTE_TO_HELPER_INVOCATION);
                let helper = self.b.emit_res(OP_IS_HELPER_INVOCATION_EXT, bool_ty, &[]);
                self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[helper])
            } else if let Some(live) = self.dispatch_threads_live() {
                live
            } else {
                self.b.const_bool(true)
            };
            let live = if super::whole_waves(self.opts).is_some() {
                let index = self.load_local_invocation_index();
                let threads = self.b.const_u32(self.group_lanes());
                let launched = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[index, threads]);
                self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[live, launched])
            } else {
                live
            };
            if self.lane_masks() {
                self.write_mask(126, live);
                if self.lane_regs.values().all(|r| r.pure) {
                    return;
                }
                self.mask_words(live)
            } else {
                self.ballot_lane_bool(live, false)
            }
        };
        if !self.lane_masks() {
            self.write_sgpr(126, lo);
            if self.wave64 {
                self.write_sgpr(127, hi);
            }
        }
        if self.lane_regs.values().any(|r| !r.pure) {
            let u32_ty = self.b.ty_u32();
            let zero = self.b.const_u32(0);
            let lo_var = self.b.local_var_init(u32_ty, zero);
            let hi_var = self.b.local_var_init(u32_ty, zero);
            self.b.store(lo_var, lo);
            self.b.store(hi_var, hi);
            self.lane_live = Some((lo_var, hi_var));
        }
    }

    pub(crate) fn lane_live_bit(&mut self, lane: u8) -> u32 {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let (lo, hi) = match self.lane_live {
            Some((lo_var, hi_var)) => {
                let lo = self.b.load(u32_ty, lo_var);
                let hi = self.b.load(u32_ty, hi_var);
                (lo, hi)
            }
            None => {
                let t = self.b.const_bool(true);
                self.ballot_lane_bool(t, false)
            }
        };
        let word = if lane < 32 { lo } else { hi };
        let bit = self.b.const_u32(1u32 << (lane & 31));
        let masked = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[word, bit]);
        let zero = self.b.const_u32(0);
        self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[masked, zero])
    }

    pub(crate) fn lane_slot(&mut self, reg: u8, lane: u8) -> u32 {
        if let Some(&v) = self.lane_slots.get(&(reg, lane)) {
            return v;
        }
        let u32_ty = self.b.ty_u32();
        let zero = self.b.const_u32(0);
        let v = self.b.local_var_init(u32_ty, zero);
        self.lane_slots.insert((reg, lane), v);
        v
    }

    fn dispatch_threads_live(&mut self) -> Option<u32> {
        if self.opts.stage != ShaderStage::Compute || !self.opts.dispatch_threads {
            return None;
        }
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let pc_var = self.b.push_constants_var();
        self.b.add_interface_var(pc_var);
        let ptr_ty = self.b.ty_ptr(SC_PUSH_CONSTANT, u32_ty);
        let c0 = self.b.const_u32(0);
        let group = self.load_workgroup_id();
        let thread = self.load_local_invocation_id();
        let mut live = None;
        for c in 0..3u32 {
            let size = self.opts.workgroup_size[c as usize];
            if size <= 1 {
                continue;
            }
            let at = self.b.const_u32(super::DISPATCH_THREADS + c);
            let ptr = self.b.access_chain(ptr_ty, pc_var, &[c0, at]);
            let count = self.b.load(u32_ty, ptr);
            let g = self.b.composite_extract(u32_ty, group, c);
            let t = self.b.composite_extract(u32_ty, thread, c);
            let size = self.b.const_u32(size);
            let first = self.b.emit_res(OP_I_MUL, u32_ty, &[g, size]);
            let at = self.b.emit_res(OP_I_ADD, u32_ty, &[first, t]);
            let within = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[at, count]);
            live = Some(match live {
                Some(l) => self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[l, within]),
                None => within,
            });
        }
        let live = live?;
        let barrier = self
            .cfg
            .blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| i.name() == Some("s_barrier")));
        if !barrier && !self.w64.active() {
            self.b.add_capability(CAP_GROUP_NON_UNIFORM);
            self.b.add_capability(CAP_GROUP_NON_UNIFORM_VOTE);
            let scope = self.b.const_u32(SCOPE_SUBGROUP);
            let any = self.b.emit_res(OP_GROUP_NON_UNIFORM_ANY, bool_ty, &[scope, live]);
            self.return_where(any, false);
        }
        Some(live)
    }

    pub fn phys_ptr(&mut self, addr_u64: u32, elem_ty: u32, tag: u32) -> u32 {
        if self.space != super::task::Space::Memory {
            return self.task.pointer(&mut self.b, self.space, addr_u64);
        }
        let addr_u64 = if self.harness.is_some() {
            self.harness_fence(addr_u64)
        } else {
            self.title_va(addr_u64, u64::from(tag & 0xfff))
        };
        self.card_ptr(addr_u64, elem_ty, tag)
    }

    pub(super) fn word_address(&mut self, addr_u64: u32, k: usize) -> u32 {
        if k == 0 {
            addr_u64
        } else {
            let u64_ty = self.b.ty_u64();
            let off = self.b.const_u64(4 * k as u64);
            self.b.emit_res(OP_I_ADD, u64_ty, &[addr_u64, off])
        }
    }

    pub(super) fn byte_addressed_data(&self) -> bool {
        self.opts.target.addresses == super::Addresses::Direct && self.reads_cannot_fault()
    }

    pub(super) fn load_data_scalar(&mut self, at: u32, ty: u32, bytes: u32) -> u32 {
        if !self.byte_addressed_data() || bytes == 1 {
            let ptr = self.card_ptr(at, ty, bytes);
            return self.memory_load(ty, ptr, bytes);
        }
        if bytes == 4 && self.nvk_loads() {
            return self.nvk_words(at, 1, false)[0];
        }
        let align = self.b.alignment(at);
        if align >= bytes {
            let ptr = self.card_ptr(at, ty, bytes);
            return self.memory_load(ty, ptr, align);
        }
        if bytes == 4 && align == 1 && !self.coherent {
            return self.window_words(at, 1)[0];
        }
        self.split_data(at, ty, bytes, align)
    }

    fn split_data(&mut self, at: u32, ty: u32, bytes: u32, align: u32) -> u32 {
        let elem = if align == 2 { self.b.ty_u16() } else { self.b.ty_u8() };
        let packed = self.b.ty_vec(elem, bytes / align);
        let ptr = self.card_ptr(at, packed, align);
        let value = self.memory_load(packed, ptr, align);
        self.b.bitcast(ty, value)
    }

    fn window_words(&mut self, at: u32, count: usize) -> Vec<u32> {
        let word = self.b.ty_u32();
        let wide = self.b.ty_u64();
        let mask = self.b.const_u64(!3);
        let base = self.b.emit_res(OP_BITWISE_AND, wide, &[at, mask]);
        let end = self.b.const_u64((4 * count - 1) as u64);
        let last = self.b.emit_res(OP_I_ADD, wide, &[at, end]);
        let tail = self.b.emit_res(OP_BITWISE_AND, wide, &[last, mask]);
        let low = self.b.emit_res(OP_U_CONVERT, word, &[at]);
        let three = self.b.const_u32(3);
        let byte = self.b.emit_res(OP_BITWISE_AND, word, &[low, three]);
        let shift = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, word, &[byte, three]);
        let ptr = self.card_ptr(base, word, 4);
        let mut lo = self.memory_load(word, ptr, 4);
        let mut result = Vec::with_capacity(count);
        for k in 1..=count {
            let next = if k == count { tail } else { self.word_address(base, k) };
            let ptr = self.card_ptr(next, word, 4);
            let hi = self.memory_load(word, ptr, 4);
            let pair = self.pack_u64(lo, hi);
            let value = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, wide, &[pair, shift]);
            result.push(self.b.emit_res(OP_U_CONVERT, word, &[value]));
            lo = hi;
        }
        result
    }

    pub(super) fn load_data_half(&mut self, addr: u32) -> u32 {
        if !self.byte_addressed_data() {
            return self.phys_load_u16(addr);
        }
        let at = self.title_va(addr, 2);
        let ty = self.b.ty_u16();
        self.load_data_scalar(at, ty, 2)
    }

    pub(super) fn load_data_word(&mut self, addr: u32) -> u32 {
        if !self.byte_addressed_data() {
            return self.phys_load_u32(addr);
        }
        let at = self.title_va(addr, 4);
        let ty = self.b.ty_u32();
        self.load_data_scalar(at, ty, 4)
    }

    pub(super) fn load_data_words(&mut self, addr: u32, count: usize) -> Vec<u32> {
        if !self.byte_addressed_data() {
            return self.load_words(addr, count, false);
        }
        let base = self.span_base(addr, count);
        if self.nvk_loads() {
            return self.nvk_words(base, count, false);
        }
        let align = self.b.alignment(base);
        let word = self.b.ty_u32();
        if align < 4 {
            if !self.coherent && (align == 1 || count > 1) {
                return self.window_words(base, count);
            }
            return (0..count).map(|k| {
                let at = self.word_address(base, k);
                self.split_data(at, word, 4, align)
            }).collect();
        }
        let mut words = Vec::with_capacity(count);
        for (k, n) in Self::word_chunks(count) {
            let (ptr, ty) = self.words_ptr(base, k, n, 4);
            let value = self.memory_load(ty, ptr, if n == 3 { align.min(8) } else { align });
            for i in 0..n {
                words.push(if n == 1 { value } else { self.b.composite_extract(word, value, i as u32) });
            }
        }
        words
    }

    pub(super) fn store_data_bytes(&mut self, addr: u32, vals: &[u32], bytes: u32) {
        let base = self.title_va(addr, u64::from(bytes) * vals.len() as u64);
        let byte = self.b.ty_u8();
        let packed = self.b.ty_vec(byte, bytes);
        for (k, &val) in vals.iter().enumerate() {
            let at = self.word_address(base, k);
            let ptr = self.card_ptr(at, packed, 1);
            let value = self.b.bitcast(packed, val);
            self.memory_store(ptr, value, 1);
        }
    }

    fn span_base(&mut self, addr_u64: u32, count: usize) -> u32 {
        let bytes = 4 * count as u64;
        if self.harness.is_some() {
            return self.harness_span(addr_u64, bytes);
        }
        self.title_va(addr_u64, bytes)
    }

    pub(super) fn words_ptr(&mut self, base: u32, k: usize, n: usize, tag: u32) -> (u32, u32) {
        let u32_ty = self.b.ty_u32();
        let ty = if n == 1 { u32_ty } else { self.b.ty_vec(u32_ty, n as u32) };
        let at = self.word_address(base, k);
        (self.card_ptr(at, ty, tag), ty)
    }

    fn load_word_ptr(&mut self, ty: u32, ptr: u32, read_only: bool) -> u32 {
        if read_only { self.b.load_aligned(ty, ptr, 4) } else { self.memory_load(ty, ptr, 4) }
    }

    /// `addr` if its first word is kept and all `n` end by `end`, else `otherwise`.
    pub(super) fn vector_load_address(&mut self, addr: u32, n: usize, first: u32, end: u32, otherwise: u32) -> u32 {
        let u64_ty = self.b.ty_u64();
        let bool_ty = self.b.ty_bool();
        let load = if n == 1 {
            first
        } else {
            let bytes = self.b.const_u64(4 * n as u64);
            let last = self.b.emit_res(OP_I_SUB, u64_ty, &[end, bytes]);
            let fits = self.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[addr, last]);
            self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[first, fits])
        };
        self.b.select(u64_ty, load, addr, otherwise)
    }

    pub(super) fn load_word_chunks(&mut self, base: u32, count: usize, tag: u32, read_only: bool) -> Vec<u32> {
        if read_only && self.nvk_loads() {
            return self.nvk_words(base, count, true);
        }
        let u32_ty = self.b.ty_u32();
        let mut words = Vec::with_capacity(count);
        for (k, n) in Self::word_chunks(count) {
            let (ptr, ty) = self.words_ptr(base, k, n, tag);
            let value = self.load_word_ptr(ty, ptr, read_only);
            for j in 0..n {
                let word = if n == 1 { value } else { self.b.composite_extract(u32_ty, value, j as u32) };
                words.push(word);
            }
        }
        words
    }

    pub(super) fn word_chunks(count: usize) -> impl Iterator<Item = (usize, usize)> {
        (0..count).step_by(4).map(move |k| (k, (count - k).min(4)))
    }

    pub(crate) fn store_table_cbv(&mut self, slot: usize, words: &[u32]) {
        if !self.title_space() || words.len() < 3 {
            return;
        }
        let Some(&cbv_slot) = self.table_cbv_slots.get(slot) else {
            return;
        };
        let vkey = [words[0], words[1], words[2]];

        match cbv_slot {
            TableCbvSlot::Native { desc_var } => {
                let desc = self.native_scalar_vsharp(vkey[0], vkey[1], vkey[2]);
                self.b.store(desc_var, desc);
            }
            TableCbvSlot::Software { base_var, limit_var } => {
                let vsharp = self.decode_sbuffer_vsharp(vkey);
                let u32_ty = self.b.ty_u32();
                let u64_ty = self.b.ty_u64();
                let bool_ty = self.b.ty_bool();
                let bytes = self.b.emit_res(OP_U_CONVERT, u64_ty, &[vkey[2]]);
                let strided_bytes = self.pack_u64(vsharp.scaled_lo, vsharp.scaled_hi);
                let mut limit64 = self.b.select(u64_ty, vsharp.unstrided, bytes, strided_bytes);
                let most = self.b.const_u64(0xFFFF_FFFC);
                let base_va = self.pack_u64(vsharp.base_lo, vsharp.hi16);
                let (stored_base, in_arena) = if self.reads_cannot_fault() {
                    let (arena, arena_size) = self.arena_and_size();
                    let zero64 = self.b.const_u64(0);
                    let in_arena = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[base_va, arena_size]);
                    let room = self.b.emit_res(OP_I_SUB, u64_ty, &[arena_size, base_va]);
                    // On NVIDIA a 64-bit select of (size - base) or zero can return
                    // zero even for an in-range base. Clamp first, then mask the
                    // 32-bit length. No load uses the wrapped room of an invalid base.
                    limit64 = self.b.glsl(u64_ty, GLSL_U_MIN, &[limit64, room]);
                    let base_off = self.b.select(u64_ty, in_arena, base_va, zero64);
                    (self.b.emit_res(OP_I_ADD, u64_ty, &[arena, base_off]), Some(in_arena))
                } else {
                    if self.harness.is_some()
                        && let Some((start, end)) = self.harness_window()
                    {
                        let zero64 = self.b.const_u64(0);
                        let ge_start =
                            self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[base_va, start]);
                        let lt_end = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[base_va, end]);
                        let in_space = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[ge_start, lt_end]);
                        let room = self.b.emit_res(OP_I_SUB, u64_ty, &[end, base_va]);
                        let avail = self.b.select(u64_ty, in_space, room, zero64);
                        limit64 = self.b.glsl(u64_ty, GLSL_U_MIN, &[limit64, avail]);
                    }
                    (base_va, None)
                };
                let clamped64 = self.b.glsl(u64_ty, GLSL_U_MIN, &[limit64, most]);
                let valid_bytes = self.b.emit_res(OP_U_CONVERT, u32_ty, &[clamped64]);
                let valid_bytes = if let Some(inside) = in_arena {
                    let zero = self.b.const_u32(0);
                    self.b.select(u32_ty, inside, valid_bytes, zero)
                } else {
                    valid_bytes
                };
                self.b.store(base_var, stored_base);
                self.b.store(limit_var, valid_bytes);
            }
        }
    }

    pub(crate) fn load_table_cbv_words(
        &mut self,
        slot: usize,
        imm_aligned: u32,
        dwords: u8,
    ) -> Option<Vec<u32>> {
        if !self.title_space() {
            return None;
        }
        let cbv_slot = *self.table_cbv_slots.get(slot)?;
        let end_bytes = imm_aligned.checked_add(4 * u32::from(dwords))?;

        match cbv_slot {
            TableCbvSlot::Native { desc_var } => {
                let uvec4_ty = self.b.ty_uvec4();
                let desc = self.b.load(uvec4_ty, desc_var);
                let zero = self.b.const_u32(0);
                let soff = self.b.const_u32(imm_aligned);
                let mut flags = RAW_DESC_DIM_BUFFER | RAW_DESC_FLAG_SCALAR;
                if self.coherent {
                    flags |= RAW_DESC_FLAG_COHERENT;
                }
                let mut out = Vec::with_capacity(usize::from(dwords));
                for first in (0..usize::from(dwords)).step_by(4) {
                    let n = (usize::from(dwords) - first).min(4);
                    out.extend(self.native_load(flags, desc, [zero, soff, zero], 4 * first as u32, n));
                }
                Some(out)
            }
            TableCbvSlot::Software { base_var, limit_var } => {
                let read_only = self.scalar_cache_only && !self.coherent;
                let no_fault = self.reads_cannot_fault();
                if no_fault
                    && let Some(cache) = &self.gather
                    && let Some(words) = cache.load(&mut self.b, read_only, slot, imm_aligned / 4, dwords)
                {
                    return Some(words);
                }
                let u32_ty = self.b.ty_u32();
                let u64_ty = self.b.ty_u64();
                let bool_ty = self.b.ty_bool();
                let zero = self.b.const_u32(0);
                let base = self.b.load(u64_ty, base_var);
                let valid_bytes = self.b.load(u32_ty, limit_var);
                if read_only && self.nvk_bounded_loads() {
                    let offset = self.b.const_u64(u64::from(imm_aligned));
                    let limit = self.b.emit_res(OP_U_CONVERT, u64_ty, &[valid_bytes]);
                    return Some(self.nvk_bounded_words(base, offset, limit, usize::from(dwords)));
                }
                let tag = word_tag(read_only);
                let first = if imm_aligned == 0 {
                    base
                } else {
                    let delta = self.b.const_u64(u64::from(imm_aligned));
                    self.b.emit_res(OP_I_ADD, u64_ty, &[base, delta])
                };

                if no_fault && self.opts.target.nvidia_shapes {
                    let (arena, size) = self.arena_and_size();
                    let end = self.b.emit_res(OP_I_ADD, u64_ty, &[arena, size]);
                    let mut out = Vec::with_capacity(usize::from(dwords));
                    for (k, n) in Self::word_chunks(usize::from(dwords)) {
                        let addr = self.word_address(first, k);
                        let valid: Vec<u32> = (k..k + n)
                            .map(|k| {
                                let end = self.b.const_u32(imm_aligned + 4 * (k as u32 + 1));
                                self.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[end, valid_bytes])
                            })
                            .collect();
                        let at = self.vector_load_address(addr, n, valid[0], end, arena);
                        let words = self.load_word_chunks(at, n, tag, read_only);
                        out.extend(words.into_iter().zip(valid).map(|(word, valid)| self.b.select(u32_ty, valid, word, zero)));
                    }
                    return Some(out);
                }

                if no_fault {
                    let (arena, _) = self.arena_and_size();
                    let mut out = Vec::with_capacity(usize::from(dwords));
                    for k in 0..u32::from(dwords) {
                        let addr = self.word_address(first, k as usize);
                        let end = self.b.const_u32(imm_aligned + 4 * (k + 1));
                        let valid =
                            self.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[end, valid_bytes]);
                        let at = self.b.select(u64_ty, valid, addr, arena);
                        let ptr = self.card_ptr(at, u32_ty, tag);
                        let raw = self.load_word_ptr(u32_ty, ptr, read_only);
                        out.push(self.b.select(u32_ty, valid, raw, zero));
                    }
                    return Some(out);
                }

                let load_word = |ctx: &mut Self, at| {
                    let at = ctx.memory_va(at, 4);
                    let ptr = ctx.card_ptr(at, u32_ty, tag);
                    ctx.load_word_ptr(u32_ty, ptr, read_only)
                };
                let guarded_word = |ctx: &mut Self, addr, end_u32| {
                    let end = ctx.b.const_u32(end_u32);
                    let valid = ctx.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[end, valid_bytes]);
                    let before = ctx.b.current_label();
                    let read = ctx.b.alloc_id();
                    let done = ctx.b.alloc_id();
                    ctx.b.selection_merge(done);
                    ctx.b.branch_cond(valid, read, done);
                    ctx.b.label(read);
                    let raw = load_word(ctx, addr);
                    ctx.b.branch(done);
                    ctx.b.label(done);
                    ctx.b.phi(u32_ty, &[(zero, before), (raw, read)])
                };

                if dwords == 1 {
                    return Some(vec![guarded_word(self, first, end_bytes)]);
                }

                let end_all = self.b.const_u32(end_bytes);
                let whole = self.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[end_all, valid_bytes]);
                let wide_lbl = self.b.alloc_id();
                let partial_lbl = self.b.alloc_id();
                let done_lbl = self.b.alloc_id();
                self.b.selection_merge(done_lbl);
                self.b.branch_cond(whole, wide_lbl, partial_lbl);

                self.b.label(wide_lbl);
                let wide_base = self.memory_va(first, 4 * u64::from(dwords));
                let wide_vals = self.load_word_chunks(wide_base, usize::from(dwords), tag, read_only);
                let wide_end = self.b.current_label();
                self.b.branch(done_lbl);

                self.b.label(partial_lbl);
                let mut partial_vals = Vec::with_capacity(usize::from(dwords));
                for k in 0..u32::from(dwords - 1) {
                    let addr = self.word_address(first, k as usize);
                    partial_vals.push(guarded_word(self, addr, imm_aligned + 4 * (k + 1)));
                }
                partial_vals.push(zero);
                let partial_end = self.b.current_label();
                self.b.branch(done_lbl);

                self.b.label(done_lbl);
                let out = (0..usize::from(dwords))
                    .map(|k| self.b.phi(u32_ty, &[(wide_vals[k], wide_end), (partial_vals[k], partial_end)]))
                    .collect();
                Some(out)
            }
        }
    }

    pub(crate) fn load_words(&mut self, addr_u64: u32, count: usize, scalar: bool) -> Vec<u32> {
        if count < 2 || self.space != super::task::Space::Memory || self.code_space {
            return (0..count)
                .map(|k| {
                    let at = self.word_address(addr_u64, k);
                    if scalar { self.scalar_load_u32(at) } else { self.phys_load_u32(at) }
                })
                .collect();
        }
        let read_only = scalar && self.scalar_cache_only && !self.coherent;
        let tag = word_tag(read_only);
        let base = self.span_base(addr_u64, count);
        self.load_word_chunks(base, count, tag, read_only)
    }

    pub(crate) fn store_words(&mut self, addr_u64: u32, vals: &[u32]) {
        if vals.len() < 2 || self.space != super::task::Space::Memory {
            for (k, &val) in vals.iter().enumerate() {
                let at = self.word_address(addr_u64, k);
                self.phys_store_u32(at, val);
            }
            return;
        }
        let base = self.span_base(addr_u64, vals.len());
        for (k, n) in Self::word_chunks(vals.len()) {
            let (ptr, ty) = self.words_ptr(base, k, n, 4);
            let value = if n == 1 { vals[k] } else { self.b.composite_construct(ty, &vals[k..k + n]) };
            self.memory_store(ptr, value, 4);
        }
    }

    pub fn phys_load_u8(&mut self, addr_u64: u32) -> u32 {
        let u8_ty = self.b.ty_u8();
        self.phys_load_narrow(addr_u64, u8_ty, 1)
    }

    pub fn phys_load_u16(&mut self, addr_u64: u32) -> u32 {
        let u16_ty = self.b.ty_u16();
        self.phys_load_narrow(addr_u64, u16_ty, 2)
    }

    fn phys_load_narrow(&mut self, addr_u64: u32, ty: u32, bytes: u32) -> u32 {
        let v = if self.space != super::task::Space::Memory {
            self.task.load(&mut self.b, self.space, addr_u64, bytes, false)
        } else if self.code_space {
            self.code_load(addr_u64, bytes, false)
        } else {
            let ptr = self.phys_ptr(addr_u64, ty, bytes);
            return self.memory_load(ty, ptr, bytes);
        };
        self.b.emit_res(OP_U_CONVERT, ty, &[v])
    }

    pub fn phys_load_u32(&mut self, addr_u64: u32) -> u32 {
        if self.code_space {
            return self.code_load(addr_u64, 4, false);
        }
        if self.space != super::task::Space::Memory {
            return self.task.load(&mut self.b, self.space, addr_u64, 4, false);
        }
        let u32_ty = self.b.ty_u32();
        let ptr = self.phys_ptr(addr_u64, u32_ty, 4);
        self.memory_load(u32_ty, ptr, 4)
    }

    pub(super) fn memory_load(&mut self, ty: u32, ptr: u32, align: u32) -> u32 {
        if self.coherent {
            self.b.load_coherent(ty, ptr, align)
        } else {
            self.b.load_aligned(ty, ptr, align)
        }
    }

    fn memory_store(&mut self, ptr: u32, val: u32, align: u32) {
        if self.coherent {
            self.b.store_coherent(ptr, val, align);
        } else {
            self.b.store_aligned(ptr, val, align);
        }
    }

    fn code_array(&mut self) -> u32 {
        if let Some(v) = self.code_var {
            return v;
        }
        let code = self.code;
        let u32_ty = self.b.ty_u32();
        let vec_ty = self.b.ty_vec(u32_ty, 4);
        let elems: Vec<u32> = code
            .words
            .chunks(4)
            .map(|c| {
                let w: Vec<u32> = (0..4)
                    .map(|k| self.b.const_u32(c.get(k).copied().unwrap_or(0)))
                    .collect();
                self.b.const_composite(vec_ty, &w)
            })
            .collect();
        let arr_ty = self.b.ty_array(vec_ty, elems.len() as u32);
        let init = self.b.const_composite(arr_ty, &elems);
        let v = self.b.local_var_init(arr_ty, init);
        self.code_var = Some(v);
        v
    }

    fn code_dword(&mut self, idx: u32) -> u32 {
        let var = self.code_array();
        let u32_ty = self.b.ty_u32();
        let last = self.b.const_u32(self.code.words.len() as u32 - 1);
        let i = self.b.glsl(u32_ty, GLSL_U_MIN, &[idx, last]);
        let vec_ty = self.b.ty_vec(u32_ty, 4);
        let two = self.b.const_u32(2);
        let three = self.b.const_u32(3);
        let row = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[i, two]);
        let lane = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[i, three]);
        let ptr_ty = self.b.ty_ptr(SC_FUNCTION, vec_ty);
        let ptr = self.b.access_chain(ptr_ty, var, &[row]);
        let quad = self.b.load(vec_ty, ptr);
        self.b.emit_res(OP_VECTOR_EXTRACT_DYNAMIC, u32_ty, &[quad, lane])
    }

    /// The table's dword `word` (a signed 64-bit dword index from the table's base), or 0 where
    /// that dword is not one of the table's.
    fn code_dword_or_zero(&mut self, word: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let count = self.b.const_u64(self.code.words.len() as u64);
        let inside = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[word, count]);
        let idx = self.b.emit_res(OP_U_CONVERT, u32_ty, &[word]);
        let value = self.code_dword(idx);
        let zero = self.b.const_u32(0);
        self.b.select(u32_ty, inside, value, zero)
    }

    /// The `bytes` bytes of the program's code at `addr_u64`, zero-extended. A load proven to lie
    /// inside the program is read with one check of its offset ([`Self::code_load_inside`]). One
    /// whose index nothing bounds is read byte for byte: each byte is the program's where the
    /// program has one at its address, and 0 where it has none, so a load that lies across the
    /// table's first or last byte still reads the bytes on the inside.
    fn code_load(&mut self, addr_u64: u32, bytes: u32, scalar: bool) -> u32 {
        if !self.code.may_read_beside(self.at as usize) {
            return self.code_load_inside(addr_u64, bytes, scalar);
        }
        let u32_ty = self.b.ty_u32();
        let u64_ty = self.b.ty_u64();
        let zero = self.b.const_u32(0);
        let base = self.b.const_u64(self.code.base as u64);
        let rel = self.b.emit_res(OP_I_SUB, u64_ty, &[addr_u64, base]);
        // The dword the first byte is in, counted from the table's base: negative just below it,
        // so the dword after one that ends at the base is the table's first.
        let two64 = self.b.const_u64(2);
        let word = self.b.emit_res(OP_SHIFT_RIGHT_ARITHMETIC, u64_ty, &[rel, two64]);
        let lo = self.code_dword_or_zero(word);
        let value = if scalar {
            lo
        } else {
            let three = self.b.const_u32(3);
            let one64 = self.b.const_u64(1);
            let c31 = self.b.const_u32(31);
            let rel32 = self.b.emit_res(OP_U_CONVERT, u32_ty, &[rel]);
            let byte = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[rel32, three]);
            let sh = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[byte, three]);
            let next = self.b.emit_res(OP_I_ADD, u64_ty, &[word, one64]);
            let hi = self.code_dword_or_zero(next);
            self.join_code_words(lo, hi, byte, sh, c31, zero)
        };
        self.mask_code_bytes(value, bytes)
    }

    fn join_code_words(&mut self, lo: u32, hi: u32, byte: u32, sh: u32, c31: u32, zero: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let lo_part = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[lo, sh]);
        let neg = self.b.emit_res(OP_I_SUB, u32_ty, &[zero, sh]);
        let back = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[neg, c31]);
        let hi_part = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[hi, back]);
        let joined = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[lo_part, hi_part]);
        let whole = self.b.emit_res(OP_I_EQUAL, bool_ty, &[byte, zero]);
        self.b.select(u32_ty, whole, lo, joined)
    }

    fn mask_code_bytes(&mut self, value: u32, bytes: u32) -> u32 {
        if bytes >= 4 {
            return value;
        }
        let u32_ty = self.b.ty_u32();
        let mask = self.b.const_u32((1u32 << (8 * bytes)) - 1);
        self.b.emit_res(OP_BITWISE_AND, u32_ty, &[value, mask])
    }

    /// [`Self::code_load`] of a load the analysis proved inside the program: the whole load is
    /// the program's bytes, kept under one check of its offset.
    fn code_load_inside(&mut self, addr_u64: u32, bytes: u32, scalar: bool) -> u32 {
        let u32_ty = self.b.ty_u32();
        let u64_ty = self.b.ty_u64();
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let base = self.b.const_u64(self.code.base as u64);
        let rel = self.b.emit_res(OP_I_SUB, u64_ty, &[addr_u64, base]);
        let rel = if scalar {
            let dword = self.b.const_u64(!3);
            self.b.emit_res(OP_BITWISE_AND, u64_ty, &[rel, dword])
        } else {
            rel
        };
        let span = 4 * self.code.words.len() as u64;
        let last = self.b.const_u64(span - u64::from(bytes));
        let inside = self.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[rel, last]);
        let rel32 = self.b.emit_res(OP_U_CONVERT, u32_ty, &[rel]);
        let two = self.b.const_u32(2);
        let idx = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[rel32, two]);
        let lo = self.code_dword(idx);
        let value = if scalar {
            lo
        } else {
            let three = self.b.const_u32(3);
            let one = self.b.const_u32(1);
            let c31 = self.b.const_u32(31);
            let byte = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[rel32, three]);
            let sh = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[byte, three]);
            let next = self.b.emit_res(OP_I_ADD, u32_ty, &[idx, one]);
            let hi = self.code_dword(next);
            self.join_code_words(lo, hi, byte, sh, c31, zero)
        };
        let value = self.mask_code_bytes(value, bytes);
        self.b.select(u32_ty, inside, value, zero)
    }

    pub fn scalar_load_u32(&mut self, addr_u64: u32) -> u32 {
        if self.code_space {
            return self.code_load(addr_u64, 4, true);
        }
        if self.space != super::task::Space::Memory {
            return self.task.load(&mut self.b, self.space, addr_u64, 4, true);
        }
        if !self.scalar_cache_only || self.coherent {
            return self.phys_load_u32(addr_u64);
        }
        let u32_ty = self.b.ty_u32();
        if self.nvk_loads() {
            let at = self.title_va(addr_u64, 4);
            return self.nvk_words(at, 1, true)[0];
        }
        let ptr = self.phys_ptr(addr_u64, u32_ty, 4 | READ_ONLY_BLOCK);
        self.b.load_aligned(u32_ty, ptr, 4)
    }

    /// Whether a load of title memory can be made whatever its address: the arena takes any.
    pub(super) fn reads_cannot_fault(&self) -> bool {
        self.opts.target.addresses != super::Addresses::Identity
            && self.harness.is_none()
            && self.title_space()
    }

    pub fn phys_store_u8(&mut self, addr_u64: u32, val_u8: u32) {
        let u8_ty = self.b.ty_u8();
        self.phys_store_narrow(addr_u64, u8_ty, 1, val_u8);
    }

    pub fn phys_store_u16(&mut self, addr_u64: u32, val_u16: u32) {
        let u16_ty = self.b.ty_u16();
        self.phys_store_narrow(addr_u64, u16_ty, 2, val_u16);
    }

    fn phys_store_narrow(&mut self, addr_u64: u32, ty: u32, bytes: u32, val: u32) {
        if self.space != super::task::Space::Memory {
            let u32_ty = self.b.ty_u32();
            let v = self.b.emit_res(OP_U_CONVERT, u32_ty, &[val]);
            self.task.store(&mut self.b, self.space, addr_u64, bytes, v);
            return;
        }
        let ptr = self.phys_ptr(addr_u64, ty, bytes);
        self.memory_store(ptr, val, bytes);
    }

    pub fn phys_store_u32(&mut self, addr_u64: u32, val_u32: u32) {
        if self.space != super::task::Space::Memory {
            self.task.store(&mut self.b, self.space, addr_u64, 4, val_u32);
            return;
        }
        let u32_ty = self.b.ty_u32();
        let ptr = self.phys_ptr(addr_u64, u32_ty, 4);
        self.memory_store(ptr, val_u32, 4);
    }

    pub fn lds_var(&mut self) -> u32 {
        if let Some(id) = self.lds_var {
            return id;
        }
        let dwords = self.lds_dwords.max(1);
        self.lds_dwords = dwords;
        let u32_ty = self.b.ty_u32();
        let sink = if self.opts.null_window() && dwords.is_multiple_of(4) { 4 } else { 1 };
        let arr_ty = self.b.ty_array(u32_ty, dwords + if self.lds_sink { sink } else { 0 });
        let ptr_ty = self.b.ty_ptr(SC_WORKGROUP, arr_ty);
        let id = self.b.global_var(ptr_ty, SC_WORKGROUP);
        self.b.name(id, "lds");
        self.b.add_interface_var(id);
        self.lds_var = Some(id);
        id
    }

    // The three reads share EXEC and have no intervening users. Compare
    // both byte bases at once. For record i they are 12*i and 1024+8*i.
    // At i=127 they are 1524 and 2040. At i=128 the second is 2048.
    // Even for arbitrary bases passing this test, 2047+536 is below
    // 3072. Otherwise preserve the per-word bounds and zero results.
    fn load_probe_record(&mut self) {
        let u = self.b.ty_u32();
        let boolean = self.b.ty_bool();
        let a = self.read_vgpr(14);
        let b = self.read_vgpr(15);
        let bases = self.b.emit_res(OP_BITWISE_OR, u, &[a, b]);
        let limit = self.b.const_u32(2048);
        let inside = self.b.emit_res(OP_U_LESS_THAN, boolean, &[bases, limit]);
        let addresses = [(a, 20), (a, 24), (a, 28), (b, 532), (b, 536)].map(|(base, offset)| {
            let offset = self.b.const_u32(offset);
            self.b.emit_res(OP_I_ADD, u, &[base, offset])
        });
        let fast = self.b.alloc_id();
        let checked = self.b.alloc_id();
        let merge = self.b.alloc_id();
        self.b.selection_merge_lanes(merge);
        self.b.branch_cond(inside, fast, checked);
        self.b.label(fast);
        let lds = self.lds_var();
        let ptr = self.b.ty_ptr(SC_WORKGROUP, u);
        let shift = self.b.const_u32(2);
        let direct = addresses.map(|addr| {
            let index = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u, &[addr, shift]);
            let p = self.b.access_chain(ptr, lds, &[index]);
            self.b.load(u, p)
        });
        self.b.branch(merge);
        self.b.label(checked);
        let guarded = addresses.map(|addr| self.lds_load(addr));
        let checked_end = self.b.current_label();
        self.b.branch(merge);
        self.b.label(merge);
        let values = [0, 1, 2, 3, 4]
            .map(|i| self.b.phi(u, &[(direct[i], fast), (guarded[i], checked_end)]));
        for (reg, value) in [16, 17, 14, 20, 21].into_iter().zip(values) {
            self.write_vgpr(reg, value);
        }
    }

    fn lds_unchecked(&self) -> bool {
        // S83 forms i = (LocalInvocationIndex & 0xc0) + mbcnt(-1).
        // Each wave64 lane therefore has i <= 255 regardless of its XY.
        // All addresses are aligned. Maximum starting byte by PC range:
        //   018c..01a4 stores           5128 + 12*i <= 8188
        //   01c4..01dc first RGB tile   2256 + 12*i <= 5316
        //   01f4..021c second RGB tile  5116 + 12*i <= 8176
        //   0254..028c weights          1092 +  4*i <= 2112
        // Keep 01e4 and 0224..024c checked. Those would need a tighter
        // bound from the active XY mask and a specific subgroup mapping.
        self.s83_bloom
            && matches!(self.at, 0x18c..=0x1a4 | 0x1c4..=0x1dc | 0x1f4..=0x21c | 0x254..=0x28c)
    }

    fn lds_slot(&mut self, byte_addr: u32) -> (u32, u32) {
        debug_assert!(self.lds_sink);
        let lds = self.lds_var();
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let c2 = self.b.const_u32(2);
        let dword_idx = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[byte_addr, c2]);
        if self.lds_unchecked() {
            let ptr_ty = self.b.ty_ptr(SC_WORKGROUP, u32_ty);
            return (self.b.access_chain(ptr_ty, lds, &[dword_idx]), self.b.const_bool(true));
        }
        if self.lds_bounded {
            let ptr_ty = self.b.ty_ptr(SC_WORKGROUP, u32_ty);
            return (self.b.access_chain(ptr_ty, lds, &[dword_idx]), self.b.const_bool(true));
        }
        let total = self.b.const_u32(self.lds_dwords);
        let inside = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[dword_idx, total]);
        let outside_idx = self.b.const_u32(self.lds_dwords);
        let idx = self.b.select(u32_ty, inside, dword_idx, outside_idx);
        let ptr_ty = self.b.ty_ptr(SC_WORKGROUP, u32_ty);
        (self.b.access_chain(ptr_ty, lds, &[idx]), inside)
    }

    pub fn lds_load(&mut self, byte_addr: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        if !self.lds_sink {
            return self.lds_access(byte_addr, |ctx, ptr| ctx.b.load(u32_ty, ptr));
        }
        let (ptr, inside) = self.lds_slot(byte_addr);
        let v = self.b.load(u32_ty, ptr);
        let zero = self.b.const_u32(0);
        self.b.select(u32_ty, inside, v, zero)
    }

    pub fn lds_access<F>(&mut self, byte_addr: u32, body: F) -> u32
    where
        F: FnOnce(&mut Self, u32) -> u32,
    {
        let u32_ty = self.b.ty_u32();
        let zero = self.b.const_u32(0);
        if self.lds_sink || self.lds_bounded {
            let (ptr, inside) = self.lds_slot(byte_addr);
            let old = body(self, ptr);
            return self.b.select(u32_ty, inside, old, zero);
        }
        let lds = self.lds_var();
        let c2 = self.b.const_u32(2);
        let dword_idx = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[byte_addr, c2]);
        let ptr_ty = self.b.ty_ptr(SC_WORKGROUP, u32_ty);
        if self.lds_unchecked() {
            let ptr = self.b.access_chain(ptr_ty, lds, &[dword_idx]);
            return body(self, ptr);
        }
        let bool_ty = self.b.ty_bool();
        let total = self.b.const_u32(self.lds_dwords);
        let inside = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[dword_idx, total]);
        let before_lbl = self.b.current_label();
        let then_lbl = self.b.alloc_id();
        let merge_lbl = self.b.alloc_id();
        self.b.selection_merge(merge_lbl);
        self.b.branch_cond(inside, then_lbl, merge_lbl);
        self.b.label(then_lbl);
        self.invalidate_cache();
        let ptr = self.b.access_chain(ptr_ty, lds, &[dword_idx]);
        let old = body(self, ptr);
        let then_end = self.b.current_label();
        self.b.branch(merge_lbl);
        self.b.label(merge_lbl);
        self.invalidate_cache();
        self.b.phi(u32_ty, &[(old, then_end), (zero, before_lbl)])
    }

    pub fn scratch_var(&mut self) -> u32 {
        if let Some(id) = self.scratch_var {
            return id;
        }
        let dwords = self.scratch_dwords.max(256);
        self.scratch_dwords = dwords;
        let u32_ty = self.b.ty_u32();
        let arr_ty = self.b.ty_array(u32_ty, dwords);
        let zero = self.b.const_null(arr_ty);
        let id = self.b.local_var_init(arr_ty, zero);
        self.scratch_var = Some(id);
        id
    }

    pub fn scratch_elem_ptr(&mut self, byte_addr: u32) -> u32 {
        let sc = self.scratch_var();
        let u32_ty = self.b.ty_u32();
        let c2 = self.b.const_u32(2);
        let dword_idx = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[byte_addr, c2]);
        let max_idx = self.b.const_u32(self.scratch_dwords.saturating_sub(1));
        let clamped = self.b.glsl(u32_ty, GLSL_U_MIN, &[dword_idx, max_idx]);
        let ptr_ty = self.b.ty_ptr(SC_FUNCTION, u32_ty);
        self.b.access_chain(ptr_ty, sc, &[clamped])
    }

    fn init_stage_inputs(&mut self, exact_mesh: bool, pixel_row: Option<u32>) -> Result<(), SpirvError> {
        self.init_exec();
        let pc_var = self.b.push_constants_var();
        self.b.add_interface_var(pc_var);

        let u32_ty = self.b.ty_u32();
        let ptr_pc_u32 = self.b.ty_ptr(SC_PUSH_CONSTANT, u32_ty);
        let c0 = self.b.const_u32(0);

        let mesh_row = if self.opts.mesh_rows {
            Some(self.begin_mesh_grid(exact_mesh))
        } else if self.opts.mesh_draws && self.opts.stage == ShaderStage::Mesh {
            Some(self.mesh_draw_row())
        } else {
            pixel_row
        };

        let varying = if self.opts.mesh_draws { super::MATERIAL_WORDS } else { super::MESH_ROW_WORDS };
        let mut sys_sgprs: [Option<u8>; 4] = [None; 4];
        if matches!(self.opts.stage, ShaderStage::Compute | ShaderStage::Amplification) {
            let rsrc2 = self.opts.compute_rsrc2;
            let user_cnt = if rsrc2 != 0 {
                ((rsrc2 >> 1) & 0x1F) as u8
            } else {
                self.opts.user_sgpr_count
            };
            let mut next = user_cnt;
            if rsrc2 != 0 {
                for (slot, bit) in [7u32, 8, 9, 10].into_iter().enumerate() {
                    if (rsrc2 >> bit) & 1 != 0 {
                        sys_sgprs[slot] = Some(next);
                        next = next.saturating_add(1);
                    }
                }
            }
        }

        let base = self.opts.user_sgpr_base;
        let count = u32::from(self.opts.user_sgpr_count).min(64u32.saturating_sub(base));
        let first: u8 = if self.ngg() { 8 } else { 0 };
        for s in 0..count as u8 {
            let reg = first + s;
            if usize::from(reg) >= self.cfg.live_in_sgprs.len()
                || !self.cfg.live_in_sgprs[usize::from(reg)]
                || sys_sgprs.contains(&Some(reg))
            {
                continue;
            }
            let dword = if self.opts.stage == ShaderStage::Amplification {
                match super::task::amplification_user(reg) {
                    super::task::User::Push(d) => Some(d),
                    super::task::User::Zero => None,
                    super::task::User::Group => continue,
                }
            } else if super::task::mesh_payload_dword(self.opts, s) {
                None
            } else {
                Some(base + u32::from(s))
            };
            let val = match dword {
                Some(d) => {
                    let idx_c = if let Some(row) = mesh_row && varying.contains(&(d as usize)) {
                        let field = self.b.const_u32(d - varying.start as u32);
                        self.b.emit_res(OP_I_ADD, u32_ty, &[field, row])
                    } else {
                        self.b.const_u32(d)
                    };
                    let ptr = self.b.access_chain(ptr_pc_u32, pc_var, &[c0, idx_c]);
                    self.b.load(u32_ty, ptr)
                }
                None => c0,
            };
            self.write_sgpr(reg, val);
        }

        match self.opts.stage {
            ShaderStage::Compute => {
                if sys_sgprs[0].is_some() || sys_sgprs[1].is_some() || sys_sgprs[2].is_some() {
                    let wg_id = self.load_workgroup_id();
                    for (comp, slot) in sys_sgprs[0..3].iter().enumerate() {
                        if let Some(s) = *slot {
                            let v = self.b.composite_extract(u32_ty, wg_id, comp as u32);
                            self.write_sgpr(s, v);
                        }
                    }
                }
                if let Some(s) = sys_sgprs[3] {
                    self.write_wave_info(s);
                }
                self.write_local_ids();
            }
            ShaderStage::Vertex => {
                // The console's vertex ABI: v0 the vertex index, v3 the instance index without the draw's offsets,
                // s2 the vertex offset and s3 the start instance; Vulkan's indices include them.
                let draw_param = |ctx: &mut Self, builtin: u32| -> u32 {
                    ctx.b.add_capability(CAP_DRAW_PARAMETERS);
                    let i32_ty = ctx.b.ty_i32();
                    let var = ctx.builtin_input(i32_ty, builtin);
                    let v = ctx.b.load(i32_ty, var);
                    let u32_ty = ctx.b.ty_u32();
                    ctx.b.bitcast(u32_ty, v)
                };
                let params = [
                    (BUILTIN_BASE_VERTEX, BUILTIN_VERTEX_INDEX, 2, 0),
                    (BUILTIN_BASE_INSTANCE, BUILTIN_INSTANCE_INDEX, 3, 3),
                ];
                for (base_builtin, index_builtin, sgpr, vgpr) in params {
                    let offset_live = self.cfg.live_in_sgprs[usize::from(sgpr)];
                    let index_read = self.cfg.read_vgprs[usize::from(vgpr)];
                    if !offset_live && !index_read {
                        continue;
                    }
                    let base = draw_param(self, base_builtin);
                    if offset_live {
                        self.write_sgpr(sgpr, base);
                    }
                    if index_read {
                        let index = draw_param(self, index_builtin);
                        let raw = self.b.emit_res(OP_I_SUB, u32_ty, &[index, base]);
                        self.write_vgpr_raw(vgpr, raw);
                    }
                }
            }
            ShaderStage::Pixel => self.init_ps_system_vgprs()?,
            ShaderStage::Mesh if self.ngg() => self.init_ngg_mesh(),
            ShaderStage::Amplification => {
                let group = self.linear_group();
                if let Some(s) = sys_sgprs[0] {
                    self.write_sgpr(s, group);
                }
                for s in sys_sgprs[1..3].iter().flatten() {
                    self.write_sgpr(*s, c0);
                }
                let first_group = 4u8;
                if u32::from(first_group) < count && self.cfg.live_in_sgprs[usize::from(first_group)] {
                    self.write_sgpr(first_group, group);
                }
                if let Some(s) = sys_sgprs[3] {
                    self.write_wave_info(s);
                }
                self.write_local_ids();
            }
            ShaderStage::Mesh => {
                let lid_idx = self.load_local_invocation_index();
                if self.cfg.read_vgprs[0] {
                    self.write_vgpr_raw(0, lid_idx);
                }
                if self.cfg.read_vgprs[5] {
                    let wg = self.load_workgroup_id();
                    let gx = self.b.composite_extract(u32_ty, wg, 0);
                    self.write_vgpr_raw(5, gx);
                }
                if self.cfg.live_in_sgprs[3] {
                    let shift = self.b.const_u32(if self.wave64 { 6 } else { 5 });
                    let wave_idx = self
                        .b
                        .emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[lid_idx, shift]);
                    let c24 = self.b.const_u32(24);
                    let packed = self
                        .b
                        .emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[wave_idx, c24]);
                    let old_s3 = self.read_sgpr(3);
                    let mask = self.b.const_u32(0xF0FF_FFFF);
                    let cleared = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[old_s3, mask]);
                    let merged = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[cleared, packed]);
                    self.write_sgpr(3, merged);
                }
            }
            ShaderStage::Geometry | ShaderStage::Hull | ShaderStage::Domain => {}
        }
        Ok(())
    }

    fn write_wave_info(&mut self, s: u8) {
        let u32_ty = self.b.ty_u32();
        let lanes = if self.wave64 { 64 } else { 32 };
        let wave_idx = if self.wave64 { self.w64_wave_id() } else { self.warp_index() };
        let threads = self.group_lanes();
        let waves = self.b.const_u32(threads.div_ceil(lanes) & 0x3f);
        let c6 = self.b.const_u32(6);
        let c20 = self.b.const_u32(20);
        let c5 = self.b.const_u32(5);
        let packed = self.b.emit_res(OP_BITFIELD_INSERT, u32_ty, &[waves, wave_idx, c6, c6]);
        let packed = self.b.emit_res(OP_BITFIELD_INSERT, u32_ty, &[packed, wave_idx, c20, c5]);
        self.write_sgpr(s, packed);
    }

    fn write_local_ids(&mut self) {
        if self.w64.folded && self.half.is_none() {
            self.each_half(Self::write_local_ids);
            return;
        }
        if !(self.cfg.read_vgprs[0] || self.cfg.read_vgprs[1] || self.cfg.read_vgprs[2]) {
            return;
        }
        let u32_ty = self.b.ty_u32();
        let lid = self.load_local_invocation_id();
        for c in 0..3u8 {
            if self.cfg.read_vgprs[c as usize] {
                let comp = self.b.composite_extract(u32_ty, lid, u32::from(c));
                self.write_vgpr_raw(c, comp);
            }
        }
    }

    fn begin_pixel_draw(&mut self) -> (u32, u32) {
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_BALLOT);
        self.b.add_capability(CAP_QUAD_CONTROL_KHR);
        self.b.add_extension("SPV_KHR_maximal_reconvergence");
        self.b.add_extension("SPV_KHR_quad_control");
        self.b.add_execution_mode(EXEC_MODE_MAXIMALLY_RECONVERGES_KHR, &[]);
        self.b.add_execution_mode(EXEC_MODE_QUAD_DERIVATIVES_KHR, &[]);
        self.b.add_execution_mode(EXEC_MODE_REQUIRE_FULL_QUADS_KHR, &[]);
        let ty = self.b.ty_u32();
        let boolean = self.b.ty_bool();
        self.b.add_capability(CAP_MESH_SHADING_EXT);
        self.b.add_extension("SPV_EXT_mesh_shader");
        let input = self.builtin_input(ty, BUILTIN_PRIMITIVE_ID);
        self.b.decorate(input, DEC_PER_PRIMITIVE_EXT, &[]);
        self.b.decorate(input, DEC_FLAT, &[]);
        let material = self.b.load(ty, input);
        let zero = self.b.const_u32(0);
        let one = self.b.const_u32(1);
        let limit = self.b.const_u32(super::MATERIAL_DRAW_COUNT);
        let before = self.b.current_label();
        let header = self.b.alloc_id();
        let check = self.b.alloc_id();
        let body = self.b.alloc_id();
        let step = self.b.alloc_id();
        let end = self.b.alloc_id();
        let next = self.b.alloc_id();
        self.b.branch(header);
        self.b.label(header);
        let attempt = self.b.phi(ty, &[(zero, before), (next, step)]);
        let valid = self.b.emit_res(OP_U_LESS_THAN, boolean, &[attempt, limit]);
        self.b.loop_merge(end, step);
        self.b.branch_cond(valid, check, end);
        self.b.label(check);
        let scope = self.b.const_u32(SCOPE_SUBGROUP);
        let row = self.b.emit_res(OP_GROUP_NON_UNIFORM_BROADCAST_FIRST, ty, &[scope, material]);
        let selected = self.b.emit_res(OP_I_EQUAL, boolean, &[material, row]);
        self.b.selection_merge_lanes(body);
        self.b.branch_cond(selected, body, step);
        self.b.label(step);
        self.b.define(OP_I_ADD, ty, next, &[attempt, one]);
        self.b.branch(header);
        self.b.label(body);
        (row, end)
    }

    fn mesh_draw_row(&mut self) -> u32 {
        let ty = self.b.ty_u32();
        self.b.add_capability(CAP_DRAW_PARAMETERS);
        let input = self.builtin_input(ty, BUILTIN_DRAW_INDEX);
        let draw = self.b.load(ty, input);
        let start = self.b.const_u32(super::MATERIAL_WORDS.start as u32);
        let stride = self.b.const_u32(super::MATERIAL_WORDS.len() as u32);
        let offset = self.b.emit_res(OP_I_MUL, ty, &[draw, stride]);
        let row = self.b.emit_res(OP_I_ADD, ty, &[start, offset]);
        self.material_output(row);
        row
    }

    fn material_output(&mut self, row: u32) {
        let ty = self.b.ty_u32();
        let indices = self.b.ty_array(ty, self.max_primitives());
        let output = self.builtin_var(SC_OUTPUT, indices, BUILTIN_PRIMITIVE_ID);
        self.b.decorate(output, DEC_PER_PRIMITIVE_EXT, &[]);
        self.mesh_draw_out = Some((output, row));
    }

    fn store_mesh_draw(&mut self, primitive: u32) {
        let Some((output, row)) = self.mesh_draw_out else { return };
        let ty = self.b.ty_u32();
        let ptr = self.b.ty_ptr(SC_OUTPUT, ty);
        let at = self.b.access_chain(ptr, output, &[primitive]);
        self.b.store(at, row);
    }

    fn begin_mesh_grid(&mut self, exact: bool) -> u32 {
        use super::{MATERIAL_DRAW_COUNT, MATERIAL_PREFIX, MESH_ROW_COUNT, MESH_ROW_PREFIX, material_row, mesh_row};
        let material = self.opts.mesh_draws;
        let (prefix, count) = if material {
            (MATERIAL_PREFIX, MATERIAL_DRAW_COUNT)
        } else {
            (MESH_ROW_PREFIX, MESH_ROW_COUNT)
        };
        let row_start = |i| if material { material_row(i).start as u32 } else { mesh_row(i).start as u32 };
        let ty = self.b.ty_u32();
        let boolean = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let [lo, hi] = [prefix.start, prefix.start + 1].map(|word| self.push_word(word as u32));
        let address = self.pack_u64(lo, hi);
        let blocks = [0, 4].map(|j| {
            let (p, vec) = self.words_ptr(address, j, 4, 16 | READ_ONLY_BLOCK);
            self.b.load_aligned(vec, p, 16)
        });
        let linear = self.linear_group();
        let last = count - 1;
        let total = self.b.composite_extract(ty, blocks[last as usize / 4], last % 4);
        let live = self.b.emit_res(OP_U_LESS_THAN, boolean, &[linear, total]);
        let start = self.b.current_label();
        let body = self.b.alloc_id();
        let join = self.b.alloc_id();
        if exact {
            self.b.selection_merge(join);
            self.b.branch_cond(live, body, join);
        } else {
            self.set_ngg_limits(Some(live));
            self.b.selection_merge(body);
            self.b.branch_cond(live, body, join);
            self.b.label(join);
            self.b.ret();
        }
        self.b.label(body);
        let mut base = zero;
        let mut row = self.b.const_u32(row_start(0));
        for j in 0..last {
            let end = self.b.composite_extract(ty, blocks[j as usize / 4], j % 4);
            let past = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, boolean, &[linear, end]);
            let at = self.b.const_u32(row_start(j + 1));
            row = self.b.select(ty, past, at, row);
            base = self.b.select(ty, past, end, base);
        }
        let group = self.b.emit_res(OP_I_SUB, ty, &[linear, base]);
        self.mesh_grid = Some(MeshGrid { group, start, join });
        if material {
            self.material_output(row);
        }
        row
    }

    fn linear_group(&mut self) -> u32 {
        let u32_ty = self.b.ty_u32();
        let id = self.load_workgroup_id();
        let n = self.num_workgroups();
        let x = self.b.composite_extract(u32_ty, id, 0);
        let y = self.b.composite_extract(u32_ty, id, 1);
        let z = self.b.composite_extract(u32_ty, id, 2);
        let nx = self.b.composite_extract(u32_ty, n, 0);
        let ny = self.b.composite_extract(u32_ty, n, 1);
        let zy = self.b.emit_res(OP_I_MUL, u32_ty, &[z, ny]);
        let row = self.b.emit_res(OP_I_ADD, u32_ty, &[zy, y]);
        let rows = self.b.emit_res(OP_I_MUL, u32_ty, &[row, nx]);
        self.b.emit_res(OP_I_ADD, u32_ty, &[rows, x])
    }

    fn skip_unlaunched(&mut self) {
        let bool_ty = self.b.ty_bool();
        let group = self.linear_group();
        let count = self.task.launched(&mut self.b);
        let over = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[group, count]);
        self.return_where(over, true);
    }

    fn return_where(&mut self, cond: u32, leaves: bool) {
        let body = self.b.alloc_id();
        let leave = self.b.alloc_id();
        self.b.selection_merge(body);
        if leaves {
            self.b.branch_cond(cond, leave, body);
        } else {
            self.b.branch_cond(cond, body, leave);
        }
        self.b.label(leave);
        self.b.ret();
        self.b.label(body);
        self.invalidate_cache();
    }

    fn load_workgroup_id(&mut self) -> u32 {
        let uvec3_ty = self.b.ty_uvec3();
        let var = self.builtin_once(self.workgroup_id_var, uvec3_ty, BUILTIN_WORKGROUP_ID);
        self.workgroup_id_var = Some(var);
        self.b.load(uvec3_ty, var)
    }

    pub(super) fn group_words(&mut self) -> [u32; 3] {
        if matches!(self.opts.stage, ShaderStage::Pixel | ShaderStage::Vertex) {
            return [self.b.const_u32(0); 3];
        }
        let group = self.load_workgroup_id();
        let word = self.b.ty_u32();
        std::array::from_fn(|k| self.b.composite_extract(word, group, k as u32))
    }

    fn load_local_invocation_id(&mut self) -> u32 {
        if self.flat_lanes.is_some() {
            let u32_ty = self.b.ty_u32();
            let index = self.load_local_invocation_index();
            let [x, y, _] = self.opts.workgroup_size.map(|t| t.max(1));
            let cx = self.b.const_u32(x);
            let cxy = self.b.const_u32(x * y);
            let cy = self.b.const_u32(y);
            let lx = self.b.emit_res(OP_U_MOD, u32_ty, &[index, cx]);
            let row = self.b.emit_res(OP_U_DIV, u32_ty, &[index, cx]);
            let ly = self.b.emit_res(OP_U_MOD, u32_ty, &[row, cy]);
            let lz = self.b.emit_res(OP_U_DIV, u32_ty, &[index, cxy]);
            let uvec3_ty = self.b.ty_uvec3();
            return self.b.composite_construct(uvec3_ty, &[lx, ly, lz]);
        }
        let uvec3_ty = self.b.ty_uvec3();
        let var = self.builtin_once(self.local_invocation_id_var, uvec3_ty, BUILTIN_LOCAL_INVOCATION_ID);
        self.local_invocation_id_var = Some(var);
        self.b.load(uvec3_ty, var)
    }

    pub fn load_local_invocation_index(&mut self) -> u32 {
        let index = self.host_invocation_index();
        if self.w64.folded { self.folded_index(index) } else { index }
    }

    pub(super) fn host_invocation_index(&mut self) -> u32 {
        let u32_ty = self.b.ty_u32();
        let var = self.builtin_once(self.local_invocation_index_var, u32_ty, BUILTIN_LOCAL_INVOCATION_INDEX);
        self.local_invocation_index_var = Some(var);
        self.b.load(u32_ty, var)
    }

    fn max_vertices(&self) -> u32 {
        self.opts.mesh_max_vertices.clamp(1, 256)
    }

    fn max_primitives(&self) -> u32 {
        self.opts.mesh_max_primitives.clamp(1, 256)
    }

    fn group_lanes(&self) -> u32 {
        self.opts.workgroup_size.iter().map(|&t| t.max(1)).product()
    }

    fn ngg(&self) -> bool {
        self.opts.stage == ShaderStage::Mesh && self.opts.ngg_es_verts != 0
    }

    fn builtin_var(&mut self, class: u32, ty: u32, builtin: u32) -> u32 {
        let ptr_ty = self.b.ty_ptr(class, ty);
        let v = self.b.global_var(ptr_ty, class);
        self.b.decorate(v, DEC_BUILTIN, &[builtin]);
        self.b.add_interface_var(v);
        v
    }

    fn builtin_input(&mut self, ty: u32, builtin: u32) -> u32 {
        self.builtin_var(SC_INPUT, ty, builtin)
    }

    fn builtin_once(&mut self, var: Option<u32>, ty: u32, builtin: u32) -> u32 {
        var.unwrap_or_else(|| self.builtin_input(ty, builtin))
    }

    fn subgroup_id(&mut self) -> u32 {
        if self.w64.active() {
            return self.w64_wave_id();
        }
        self.physical_subgroup()
    }

    pub(super) fn physical_subgroup(&mut self) -> u32 {
        let u32_ty = self.b.ty_u32();
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        let var = self.builtin_once(self.subgroup_id_var, u32_ty, BUILTIN_SUBGROUP_ID);
        self.subgroup_id_var = Some(var);
        self.b.load(u32_ty, var)
    }

    fn num_workgroups(&mut self) -> u32 {
        let uvec3_ty = self.b.ty_uvec3();
        let var = self.builtin_once(self.num_workgroups_var, uvec3_ty, BUILTIN_NUM_WORKGROUPS);
        self.num_workgroups_var = Some(var);
        self.b.load(uvec3_ty, var)
    }

    fn mesh_lane(&mut self, max: u32) -> u32 {
        let lane = self.load_local_invocation_index();
        if self.ngg() {
            return lane;
        }
        let u32_ty = self.b.ty_u32();
        let last = self.b.const_u32(max.clamp(1, 256) - 1);
        self.b.glsl(u32_ty, GLSL_U_MIN, &[lane, last])
    }

    fn stage_distances(&self) -> Result<Option<(u32, u32)>, SpirvError> {
        if self.opts.vs_pos_format == 0 {
            return Ok(None);
        }
        crate::native::clip_distances(self.opts.vs_pos_format, self.opts.vs_clip_cntl)
            .map(Some)
            .map_err(|e| SpirvError::Lowering(e.to_string()))
    }

    fn mesh_distances(&self) -> (u32, u32) {
        if !self.ngg() {
            return (0, 0);
        }
        self.stage_distances().ok().flatten().unwrap_or((0, 0))
    }

    fn vs_distance_var(&mut self, cull: bool, len: u32) -> u32 {
        let slot = if cull { self.vs_cull_out } else { self.vs_clip_out };
        if let Some(v) = slot {
            return v;
        }
        let (cap, builtin) = if cull {
            (CAP_CULL_DISTANCE, BUILTIN_CULL_DISTANCE)
        } else {
            (CAP_CLIP_DISTANCE, BUILTIN_CLIP_DISTANCE)
        };
        self.b.add_capability(cap);
        let f32_ty = self.b.ty_f32();
        let arr_ty = self.b.ty_array(f32_ty, len);
        let v = self.builtin_var(SC_OUTPUT, arr_ty, builtin);
        if cull {
            self.vs_cull_out = Some(v);
        } else {
            self.vs_clip_out = Some(v);
        }
        v
    }

    fn mesh_vertex_block(&mut self) -> u32 {
        if let Some(v) = self.mesh_pos_out {
            return v;
        }
        let max_v = self.max_vertices();
        let f32_ty = self.b.ty_f32();
        let vec4_ty = self.b.ty_vec4_f32();
        let (clip, cull) = self.mesh_distances();
        let mut members = vec![vec4_ty];
        if clip > 0 {
            self.b.add_capability(CAP_CLIP_DISTANCE);
            members.push(self.b.ty_array(f32_ty, clip));
        }
        if cull > 0 {
            self.b.add_capability(CAP_CULL_DISTANCE);
            members.push(self.b.ty_array(f32_ty, cull));
        }
        let blk_ty = self.b.ty_struct(members, StructKind::MeshVertexBlock);
        self.b.decorate(blk_ty, DEC_BLOCK, &[]);
        self.b.member_decorate(blk_ty, 0, DEC_BUILTIN, &[BUILTIN_POSITION]);
        if clip > 0 {
            self.b.member_decorate(blk_ty, 1, DEC_BUILTIN, &[BUILTIN_CLIP_DISTANCE]);
        }
        if cull > 0 {
            let at = if clip > 0 { 2 } else { 1 };
            self.b.member_decorate(blk_ty, at, DEC_BUILTIN, &[BUILTIN_CULL_DISTANCE]);
        }
        let arr_ty = self.b.ty_array(blk_ty, max_v);
        let ptr_ty = self.b.ty_ptr(SC_OUTPUT, arr_ty);
        let v = self.b.global_var(ptr_ty, SC_OUTPUT);
        self.b.add_interface_var(v);
        self.mesh_pos_out = Some(v);
        v
    }

    fn mesh_prim_vars(&mut self) -> (u32, u32) {
        let max_p = self.max_primitives();
        let indices = match self.mesh_prim_indices_out {
            Some(v) => v,
            None => {
                let elem = self.mesh_prim_index_type();
                let builtin = match self.opts.mesh_topology {
                    MeshTopology::Triangles => BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT,
                    MeshTopology::Lines => BUILTIN_PRIMITIVE_LINE_INDICES_EXT,
                    MeshTopology::Points => BUILTIN_PRIMITIVE_POINT_INDICES_EXT,
                };
                let arr_ty = self.b.ty_array(elem, max_p);
                let v = self.builtin_var(SC_OUTPUT, arr_ty, builtin);
                self.mesh_prim_indices_out = Some(v);
                v
            }
        };
        let cull = match self.mesh_cull_prim_out {
            Some(v) => v,
            None => {
                let bool_ty = self.b.ty_bool();
                let arr_ty = self.b.ty_array(bool_ty, max_p);
                let v = self.builtin_var(SC_OUTPUT, arr_ty, BUILTIN_CULL_PRIMITIVE_EXT);
                self.b.decorate(v, DEC_PER_PRIMITIVE_EXT, &[]);
                self.mesh_cull_prim_out = Some(v);
                v
            }
        };
        (indices, cull)
    }

    fn mesh_prim_index_type(&mut self) -> u32 {
        match self.opts.mesh_topology {
            MeshTopology::Triangles => self.b.ty_uvec3(),
            MeshTopology::Lines => self.b.ty_uvec2(),
            MeshTopology::Points => self.b.ty_u32(),
        }
    }

    fn fill_exec(&mut self) {
        let all = self.b.const_u32(u32::MAX);
        self.write_sgpr(126, all);
        self.write_sgpr(127, all);
    }

    fn set_ngg_counts(&mut self, exports: &[super::task::ExportGuard<'_>; 2]) -> [u32; 2] {
        self.fill_exec();
        let values = exports.each_ref().map(|guard| self.read_op_u32(&guard.count));
        let counts = if self.opts.target.gfx == super::HostGfx::Gfx11 {
            values
        } else {
            let ty = self.b.ty_u32();
            let scope = self.b.const_u32(SCOPE_SUBGROUP);
            self.b.add_capability(CAP_GROUP_NON_UNIFORM_SHUFFLE);
            let x = match &self.mesh_grid {
                Some(grid) => grid.group,
                None => {
                    let group = self.load_workgroup_id();
                    self.b.composite_extract(ty, group, 0)
                }
            };
            let mask = self.b.const_u32(31);
            let src = self.b.emit_res(OP_BITWISE_AND, ty, &[x, mask]);
            values.map(|v| self.b.emit_res(OP_GROUP_NON_UNIFORM_SHUFFLE, ty, &[scope, v, src]))
        };
        let counts = if let Some(grid) = self.mesh_grid.take() {
            let last = self.b.current_label();
            let ty = self.b.ty_u32();
            let zero = self.b.const_u32(0);
            self.b.branch(grid.join);
            self.b.label(grid.join);
            self.invalidate_cache();
            if let Some((output, row)) = self.mesh_draw_out {
                let row = self.b.phi(ty, &[(zero, grid.start), (row, last)]);
                self.mesh_draw_out = Some((output, row));
            }
            counts.map(|v| self.b.phi(ty, &[(zero, grid.start), (v, last)]))
        } else {
            counts
        };
        let sizes = if self.opts.native_rdna2_or_3() && self.wave64 && self.scalar_cache_only && !self.coherent {
            counts.map(|n| self.b.workgroup_uniform_u32(n))
        } else {
            counts
        };
        self.b.emit(OP_SET_MESH_OUTPUTS_EXT, &sizes);
        self.mesh_outputs_set = true;
        counts
    }

    fn emit_ngg_triangle(&mut self, vertices: u32, lane: u32, inputs: [Operand; 3]) {
        let ty = self.b.ty_u32();
        let one = self.b.const_u32(1);
        let last = self.b.emit_res(OP_I_SUB, ty, &[vertices, one]);
        let triangle = inputs.map(|input| {
            let index = self.read_op_u32(&input);
            self.b.glsl(ty, GLSL_U_MIN, &[last, index])
        });
        let (indices, cull) = self.mesh_prim_vars();
        let elem = self.mesh_prim_index_type();
        let value = self.b.composite_construct(elem, &triangle);
        let elem_ptr = self.b.ty_ptr(SC_OUTPUT, elem);
        let at = self.b.access_chain(elem_ptr, indices, &[lane]);
        self.b.store(at, value);
        let no = self.b.const_bool(false);
        let bool_ty = self.b.ty_bool();
        let bool_ptr = self.b.ty_ptr(SC_OUTPUT, bool_ty);
        let flag = self.b.access_chain(bool_ptr, cull, &[lane]);
        self.b.store(flag, no);
        self.store_mesh_draw(lane);
    }

    fn ngg_count_slots(&mut self) -> [u32; 2] {
        let ty = self.b.ty_u32();
        let lds = self.lds_var();
        let ptr = self.b.ty_ptr(SC_WORKGROUP, ty);
        [1, 0].map(|i| {
            let index = self.b.const_u32(i);
            self.b.access_chain(ptr, lds, &[index])
        })
    }

    fn share_ngg_counts(&mut self, regs: [u8; 2]) {
        let ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let wave = self.subgroup_id();
        let sender = self.b.emit_res(OP_I_EQUAL, bool_ty, &[wave, zero]);
        let lane = self.subgroup_local_id();
        let leader = self.b.emit_res(OP_I_EQUAL, bool_ty, &[lane, zero]);
        let write = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[sender, leader]);
        let slots = self.ngg_count_slots();
        let values = regs.map(|r| self.read_sgpr(r));
        self.if_then(write, |ctx| {
            for i in 0..2 {
                ctx.b.store(slots[i], values[i]);
            }
        });
        self.workgroup_barrier();
        for i in 0..2 {
            let shared = self.b.load(ty, slots[i]);
            let count = self.b.select(ty, sender, values[i], shared);
            self.write_sgpr(regs[i], count);
        }
        self.fill_exec();
    }

    fn lower_ngg_mesh(
        &mut self,
        mut rest: &[Region],
        plan: super::task::MeshPlan<'_>,
    ) -> Result<bool, SpirvError> {
        if let Some(group) = plan.group {
            self.lower_block_body(&self.cfg.blocks[0])?;
            for inst in group {
                self.lower_inst(inst)?;
            }
            rest = &rest[1..];
        }
        rest = &rest[..rest.len() - 3 - usize::from(plan.counts.is_some())];
        if matches!(plan.counts, Some(Counts::Exact(_))) && self.scalar_cache_only && !self.coherent {
            self.task.meshlet = self.meshlet_header(rest);
            self.task.triangle = self.triangle_load(rest);
        }
        if self.opts.native_rdna3() && self.native_buffers() && self.wave64
            && !self.w64.active() && !self.wave_halves && !self.quads && !self.coherent
            && self.scalar_cache_only && self.resource_barrier_memory == 0 && !self.rq.is_active()
        {
            self.task.pending_ids = rest.iter().find_map(|item| {
                let Region::If { header, cond_op: Cond::Op("s_cbranch_execz"), then_body, else_body: Some(_), .. } = item else {
                    return None;
                };
                if !self.region_is_empty(then_body) {
                    return None;
                }
                let start = header + 1;
                Some((start, self.index_plan(start)?))
            });
        }
        for item in rest {
            if self.lower_region(item)? {
                return Ok(true);
            }
        }
        self.task.meshlet = None;
        self.task.triangle = None;
        self.task.ids = Default::default();
        self.task.pending_ids = None;

        let counts = match plan.counts {
            Some(Counts::Exact(_)) => Some(self.set_ngg_counts(&plan.exports)),
            Some(Counts::Shared(regs)) => {
                self.share_ngg_counts(regs);
                None
            }
            None => None,
        };
        self.export_ngg_mesh(plan, counts)?;
        Ok(false)
    }

    pub(super) fn export_paired_ngg(&mut self, plan: super::task::MeshPlan<'_>) -> Result<(), SpirvError> {
        // The group broadcast uses LDS word 2. The exact proof excludes LDS
        // until the count exchange, and mesh_exports excludes it from both
        // remaining bodies, so words 0 and 1 belong to the exchange alone.
        let ty = self.b.ty_u32();
        let slots = self.ngg_count_slots();
        let lane = self.load_local_invocation_index();
        let zero = self.b.const_u32(0);
        let bool_ty = self.b.ty_bool();
        let sender = self.b.emit_res(OP_I_EQUAL, bool_ty, &[lane, zero]);
        self.if_then(sender, |ctx| {
            for (slot, guard) in slots.into_iter().zip(&plan.exports) {
                let value = ctx.read_op_u32(&guard.count);
                ctx.b.store_workgroup(slot, value);
            }
        });
        self.workgroup_barrier();
        let counts = slots.map(|slot| self.b.load_workgroup(ty, slot));
        self.fill_exec();
        self.b.emit(OP_SET_MESH_OUTPUTS_EXT, &counts);
        self.mesh_outputs_set = true;
        self.export_ngg_mesh(plan, Some(counts))
    }

    fn export_ngg_mesh(
        &mut self,
        plan: super::task::MeshPlan<'_>,
        counts: Option<[u32; 2]>,
    ) -> Result<(), SpirvError> {
        let bool_ty = self.b.ty_bool();
        for (i, guard) in plan.exports.iter().enumerate() {
            let (count, lane) = match counts {
                Some(pair) => (pair[i], self.load_local_invocation_index()),
                None => (self.read_op_u32(&guard.count), self.read_op_u32(&guard.lane)),
            };
            let mut emit = self.b.emit_res(OP_S_GREATER_THAN, bool_ty, &[count, lane]);
            if i == 0 && counts.is_none() {
                let exec = self.exec_active();
                emit = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[exec, emit]);
            }
            self.lower_all_lanes_where(emit, |ctx| {
                if let (1, Some([vertices, _]), Some(Counts::Exact(indices))) = (i, counts, plan.counts) {
                    ctx.emit_ngg_triangle(vertices, lane, indices);
                } else {
                    for inst in guard.body {
                        ctx.lower_inst(inst)?;
                    }
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    fn lower_all_lanes_where<T>(
        &mut self,
        cond: u32,
        body: impl FnOnce(&mut Self) -> Result<T, SpirvError>,
    ) -> Result<(T, u32), SpirvError> {
        let body_lbl = self.b.alloc_id();
        let merge = self.b.alloc_id();
        self.b.selection_merge_lanes(merge);
        self.b.branch_cond(cond, body_lbl, merge);
        self.b.label(body_lbl);
        self.exec_all = true;
        let value = body(self)?;
        self.exec_all = false;
        let end = self.b.current_label();
        self.b.branch(merge);
        self.b.label(merge);
        self.invalidate_cache();
        Ok((value, end))
    }

    fn init_ngg_mesh(&mut self) {
        let u32_ty = self.b.ty_u32();
        if self.cfg.live_in_sgprs[3] {
            let wave = self.subgroup_id();
            let c24 = self.b.const_u32(24);
            let info = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[wave, c24]);
            self.write_sgpr(3, info);
        }
        if self.cfg.read_vgprs[5] {
            let group = if self.mesh_stream.is_some() {
                let id = self.load_workgroup_id();
                let x = self.b.composite_extract(u32_ty, id, 0);
                let first = super::mesh_stream::push(&mut self.b, super::STREAM_FIRST_GROUP);
                self.b.emit_res(OP_I_ADD, u32_ty, &[x, first])
            } else if let Some(grid) = &self.mesh_grid {
                grid.group
            } else {
                self.linear_group()
            };
            let step = self.b.const_u32(self.opts.ngg_es_verts);
            let vertex = self.b.emit_res(OP_I_MUL, u32_ty, &[group, step]);
            self.write_vgpr_raw(5, vertex);
        }
    }

    fn set_ngg_limits(&mut self, live: Option<u32>) {
        let limits = [self.max_vertices(), self.max_primitives()].map(|max| {
            let limit = self.b.const_u32(max);
            let Some(live) = live else { return limit };
            let ty = self.b.ty_u32();
            let zero = self.b.const_u32(0);
            self.b.select(ty, live, limit, zero)
        });
        self.b.emit(OP_SET_MESH_OUTPUTS_EXT, &limits);
        self.mesh_outputs_set = true;
    }

    fn init_ngg_outputs(&mut self) {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let prims = self.max_primitives();
        if let Some((layout, group)) = self.mesh_stream {
            self.mesh_outputs_set = true;
            let lane = self.load_local_invocation_index();
            let lanes = self.group_lanes();
            let culled = self.b.const_u32(1 << 31);
            for start in (0..prims).step_by(lanes as usize) {
                let offset = self.b.const_u32(start);
                let index = self.b.emit_res(OP_I_ADD, u32_ty, &[lane, offset]);
                self.stream_lane(index, prims, |ctx| {
                    layout.store_packed(&mut ctx.b, group, index, culled);
                });
            }
            return;
        }
        let max_p = self.b.const_u32(prims);
        if !self.mesh_outputs_set {
            self.set_ngg_limits(None);
        }
        self.mesh_vertex_block();
        let (indices, cull) = self.mesh_prim_vars();
        let lane = self.load_local_invocation_index();
        let elem = self.mesh_prim_index_type();
        let zero = self.b.const_null(elem);
        let elem_ptr = self.b.ty_ptr(SC_OUTPUT, elem);
        let yes = self.b.const_bool(true);
        let bool_ptr = self.b.ty_ptr(SC_OUTPUT, bool_ty);
        let lanes = if self.harness.is_some() {
            if self.wave64 { 64 } else { 32 }
        } else {
            self.group_lanes()
        };
        let last = self.b.const_u32(prims - 1);
        let mut base = 0;
        while base < prims {
            let slot = if base == 0 {
                lane
            } else {
                let off = self.b.const_u32(base);
                self.b.emit_res(OP_I_ADD, u32_ty, &[lane, off])
            };
            let at = if base + lanes <= prims {
                slot
            } else {
                let inside = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[slot, max_p]);
                self.b.select(u32_ty, inside, slot, last)
            };
            let index = self.b.access_chain(elem_ptr, indices, &[at]);
            self.b.store(index, zero);
            let culled = self.b.access_chain(bool_ptr, cull, &[at]);
            self.b.store(culled, yes);
            base += lanes;
        }
    }

    /// True when the merged program running ([`super::VARIANT`]) is one of `mask`. A word past
    /// the last program is none of them, so a merged object dispatched with a wrong word runs
    /// only the shared instructions instead of shifting past 31.
    fn variant_in(&mut self, mask: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let variant = self.push_word(super::VARIANT);
        let c0 = self.b.const_u32(0);
        let programs = self.b.const_u32(crate::merge::MAX_PROGRAMS as u32);
        let known = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[variant, programs]);
        let mask = self.b.const_u32(mask);
        let by = self.b.emit_res(OP_SELECT, u32_ty, &[known, variant, c0]);
        let shifted = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[mask, by]);
        let one = self.b.const_u32(1);
        let bit = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[shifted, one]);
        let set = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[bit, c0]);
        self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[known, set])
    }

    pub(crate) fn eval_branch_cond(&mut self, cond_op: &Cond) -> u32 {
        self.eval_branch_cond_in_block(cond_op, None)
    }

    pub(crate) fn eval_branch_cond_in_block(&mut self, cond_op: &Cond, header: Option<usize>) -> u32 {
        let bool_ty = self.b.ty_bool();
        let local_vcc = self.w64_local_half
            && self.w64.active()
            && header.is_some_and(|b| self.w64_local_vcc_branches.contains(&b));
        let op = match *cond_op {
            Cond::Op(op) => op,
            Cond::Variant(mask) => return self.variant_in(mask),
            Cond::Guarded(mask, inner) => {
                let active = self.variant_in(mask);
                let branch = self.eval_branch_cond_in_block(&Cond::Op(inner), header);
                return self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[active, branch]);
            }
        };
        if let Some(split) = self.split_here() {
            let bit = self.split_test(&split);
            let leaves = matches!(op, "s_cbranch_execz" | "s_cbranch_vccz" | "s_cbranch_scc0");
            return if leaves { self.flag_logic("not", bit, bit) } else { bit };
        }
        match op {
            "s_cbranch_scc0" => {
                let scc = self.read_scc();
                self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[scc])
            }
            "s_cbranch_scc1" => self.read_scc(),
            "s_cbranch_vccz" | "s_cbranch_vccnz" => {
                let z = if local_vcc {
                    self.is_reg_mask_zero_local(106)
                } else if self.tests_lanes() {
                    self.no_lane(106)
                } else {
                    self.is_reg_mask_zero(106)
                };
                if op == "s_cbranch_vccz" {
                    z
                } else {
                    self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[z])
                }
            }
            "s_cbranch_execz" => self.is_reg_mask_zero(126),
            "s_cbranch_execnz" => {
                let z = self.is_reg_mask_zero(126);
                self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[z])
            }
            _ => self.b.const_bool(false),
        }
    }

    fn block_is_empty(&self, blk_id: usize) -> bool {
        if self.harness.is_some()
            || self.opts.probe.is_some()
            || self.rq.by_header.contains_key(&blk_id)
            || self.rq.merged_by_block.contains_key(&blk_id)
        {
            return false;
        }
        self.cfg.blocks[blk_id].insts.is_empty()
    }

    pub(crate) fn region_is_empty(&self, region: &Region) -> bool {
        match region {
            Region::Block(b) => self.block_is_empty(*b),
            Region::Seq(items) => items.iter().all(|r| self.region_is_empty(r)),
            _ => false,
        }
    }

    fn sm_region_is_empty(&self, region: &SmRegion) -> bool {
        let SmRegion { blocks, tail } = region;
        matches!(tail, SmTail::MergeBreak) && blocks.iter().all(|&b| self.block_is_empty(b))
    }

    pub(crate) fn lower_region(&mut self, region: &Region) -> Result<bool, SpirvError> {
        if let Region::If {
            header,
            cond_op: Cond::Op("s_cbranch_execz"),
            then_body,
            else_body: Some(body),
        } = region
            && matches!(&**then_body, Region::Seq(items) if items.is_empty())
            && let Some(plan) = self.guarded_format(*header, body)
        {
            self.guarded_formats.push(plan);
            let result = self.lower_region_body(region);
            self.guarded_formats.pop();
            return result;
        }
        self.lower_region_body(region)
    }

    fn compact_buffers(&self) -> bool {
        self.opts.compact_buffer_ops()
            && self.opts.target.native_lanes()
            && self.harness.is_none()
            && self.opts.probe.is_none()
            && !self.w64.active()
            && !self.rq.is_active()
            && !self.nvidia_shapes
            && self.opts.card_check.is_none()
            && self.opts.card_range.is_none()
            && !self.opts.full_buffers
            && self.scalar_cache_only
    }

    fn lower_region_body(&mut self, region: &Region) -> Result<bool, SpirvError> {
        match region {
            Region::Block(b) => {
                self.lower_block_body(&self.cfg.blocks[*b])?;
                Ok(false)
            }
            Region::End(b) => {
                self.lower_block_body(&self.cfg.blocks[*b])?;
                self.emit_epilogue_return();
                Ok(true)
            }
            Region::Seq(items) => {
                let enabled = self.opts.stage == ShaderStage::Mesh
                    && self.wave64
                    && self.cfg.modifies_exec
                    && self.compact_buffers()
                    && !self.coherent
                    && !self.cfg.uses_dynamic_vgprs;
                let mut rest = items.as_slice();
                let after = self.follow;
                while let Some((first, tail)) = rest.split_first() {
                    self.follow = match tail.first() {
                        Some(next) => single_entry_block(next),
                        None => after,
                    };
                    if enabled
                        && rest.len() > 1
                        && let Some((n, group)) = self.coupled_branches(rest)
                    {
                        self.lower_region(&group)?;
                        rest = &rest[n..];
                    } else {
                        if self.lower_region(first)? {
                            self.follow = after;
                            return Ok(true);
                        }
                        rest = tail;
                    }
                }
                self.follow = after;
                Ok(false)
            }
            Region::Loop(body) => {
                if let Some(plan) = self.waterfall(body) {
                    let ended = self.lower_waterfall(plan)?;
                    self.here.clear();
                    return Ok(ended);
                }
                let after = self.follow;
                self.enter_thread_loop(body);
                let ended = self.lower_loop_with(body, |ctx| {
                    ctx.follow = None;
                    ctx.lower_region(body)
                })?;
                self.leave_thread_loop();
                self.follow = after;
                Ok(ended)
            }
            Region::Break => {
                self.exit_thread_loop();
                self.break_loop("break outside a loop")
            }
            Region::Continue => {
                self.repeat_thread_loop();
                let cont = self
                    .loops
                    .last()
                    .ok_or_else(|| SpirvError::Lowering("continue outside a loop".into()))?
                    .1;
                self.b.branch(cont);
                Ok(true)
            }
            Region::Return => {
                self.emit_epilogue_return();
                Ok(true)
            }
            Region::Exit(i) => {
                self.exit_thread_loop();
                let var = self.exit_var();
                let v = self.b.const_u32(*i);
                self.b.store(var, v);
                self.break_loop("loop exit outside a loop")
            }
            Region::Dispatch(arms) => {
                let _tally = super::op_tally::structure(super::op_tally::OUTSIDE, "dispatch");
                let var = self.exit_var();
                let u32_ty = self.b.ty_u32();
                let sel = self.b.load(u32_ty, var);
                self.here.clear();
                self.lower_dispatch(sel, arms, 0)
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
                if let Some(mut source) = self.task.triangle
                    && source.header == *header
                    && source.value.is_none()
                {
                    source.value = Some(self.read_triangle_word(source));
                    self.task.triangle = Some(source);
                }
                if matches!(self.opts.stage, ShaderStage::Mesh | ShaderStage::Compute)
                    && self.compact_buffers()
                    && self.selected_addend.is_none()
                    && matches!(*cond_op, Cond::Op("s_cbranch_scc0" | "s_cbranch_scc1"))
                    && let Some(other) = else_body.as_deref()
                    && let Some((site, a, b)) = self.load_addends(then_body, other)
                {
                    let cond = self.eval_branch_cond(cond_op);
                    let ty = self.b.ty_u32();
                    let a = self.b.const_u32(a);
                    let b = self.b.const_u32(b);
                    self.selected_addend = Some((site, self.b.select(ty, cond, a, b)));
                    let result = self.lower_region(then_body);
                    self.selected_addend = None;
                    return result;
                }
                if self.split_here().is_some() {
                    let cond = self.eval_branch_cond(cond_op);
                    return self.lower_threads_if(*header, cond, then_body, else_body.as_deref());
                }
                if let Some(exit) = self.mask_views.as_ref().and_then(|v| v.flat(*header)) {
                    let skips = matches!(self.cfg.blocks[*header].term, super::cfg::Terminator::Branch { taken, .. } if taken == exit);
                    return match (skips, else_body.as_deref()) {
                        (false, _) => self.lower_region(then_body),
                        (true, Some(body)) => self.lower_region(body),
                        (true, None) => Ok(false),
                    };
                }
                if let Some((arm, active)) = self.lane_domain(*header, then_body, else_body.as_deref()) {
                    let idle = self.skipped_lanes(*header, arm);
                    return self.emit_lanes(arm, active, idle);
                }
                if let Some(path) = self.lane_path(*header, then_body, else_body.as_deref()) {
                    return self.lower_lane_path(&path);
                }
                let lane_arm = match (*cond_op, then_body.as_ref(), else_body.as_deref()) {
                    (Cond::Op("s_cbranch_execz"), Region::Seq(skip), Some(Region::Block(b))) if skip.is_empty() => Some(*b),
                    (Cond::Op("s_cbranch_execnz"), Region::Block(b), None) => Some(*b),
                    _ => None,
                };
                if let Some(b) = lane_arm
                    && (self.opts.target.native_lanes() || self.compact_lanes)
                    && (self.opts.stage == ShaderStage::Compute || self.lane_masks() && !self.quads)
                    && self.can_clobber_dead_vgprs()
                    && !self.w64.active()
                    && !self.rq.is_active()
                    && self.exec_in.get(b).is_some_and(|s| s.exec != super::execflow::ALL)
                    && super::execflow::empty_on_zero(&self.cfg.blocks[b].insts, self.wave64, self.quads)
                {
                    if self.opts.target.native_lanes()
                        && !self.wave_halves
                        && self.exec_in[b].exec_at_most_one()
                        && !self.cache.contains_key(&RegKey::ExecLane)
                        && self.cfg.blocks[b].insts.iter().any(|i| i.name().is_some_and(|n| n.starts_with("buffer_atomic_")))
                    {
                        self.cache_single_exec_lane();
                    }
                    self.lower_block_body(&self.cfg.blocks[b])?;
                    return Ok(false);
                }
                let _tally = super::op_tally::branch(*cond_op);
                let cond = self.eval_branch_cond(cond_op);
                if self.thread_masks.is_some() {
                    return self.lower_threads_if(*header, cond, then_body, else_body.as_deref());
                }
                self.lower_if_arms(
                    cond,
                    then_empty,
                    else_empty,
                    |ctx| ctx.lower_region(then_body),
                    |ctx| ctx.lower_region(else_body.as_deref().expect("checked non-empty")),
                )
            }
        }
    }

    fn break_loop(&mut self, outside: &str) -> Result<bool, SpirvError> {
        let top = self
            .loops
            .last_mut()
            .ok_or_else(|| SpirvError::Lowering(outside.into()))?;
        top.2 = true;
        let merge = top.0;
        self.b.branch(merge);
        Ok(true)
    }

    // One wave covers a tile. The first pixel is in bounds iff at least
    // one lane in one of the 8x8 iterations samples the read-only inputs.
    // Keep the original instructions so descriptor handling stays identical.
    fn preload_s28_exposure(&mut self) -> Result<(), SpirvError> {
        let u = self.b.ty_u32();
        let flag = self.b.ty_bool();
        let shift = self.b.const_u32(6);
        let [x, y] = [(6, 26), (7, 27)].map(|(reg, bound)| {
            let group = self.read_sgpr(reg);
            let limit = self.read_sgpr(bound);
            let first = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u, &[group, shift]);
            self.b.emit_res(OP_U_LESS_THAN, flag, &[first, limit])
        });
        let active = self.b.emit_res(OP_LOGICAL_AND, flag, &[x, y]);
        let before = self.b.current_label();
        let load = self.b.alloc_id();
        let end = self.b.alloc_id();
        self.b.selection_merge(end);
        self.b.branch_cond(active, load, end);
        self.b.label(load);

        // v11:18 and s28:31 are dead on entry. Fetch texels 2 and 3 and
        // the exposure scalar once before the loop reuses these registers.
        // The first guest EXEC update (0xf0) is inside the loop.
        let saved = std::mem::replace(&mut self.exec_all, true);
        for inst in self.cfg.blocks.iter().flat_map(|b| &b.insts) {
            if matches!(inst.offset, 0x134 | 0x138 | 0x140 | 0x148 | 0x4a8 | 0x4ac | 0x4b0 | 0x4bc) {
                self.lower_inst(inst)?;
            }
        }
        self.exec_all = saved;
        let exposure = [
            self.read_vgpr(13), self.read_vgpr(14), self.read_vgpr(15),
            self.read_vgpr(16), self.read_vgpr(17), self.read_vgpr(18),
            self.read_sgpr(28),
        ];
        let after = self.b.current_label();
        self.b.branch(end);
        self.b.label(end);
        self.invalidate_cache();
        let zero = self.b.const_u32(0);
        self.s28_exposure = Some(exposure.map(|value| {
            self.b.phi(u, &[(zero, before), (value, after)])
        }));
        Ok(())
    }

    pub(crate) fn lower_loop_with(
        &mut self,
        body: &Region,
        lower_body: impl FnOnce(&mut Self) -> Result<bool, SpirvError>,
    ) -> Result<bool, SpirvError> {
        let _tally = super::op_tally::structure(super::op_tally::OUTSIDE, "loop");
        let wf_guard_merge = if self.w64_local_half
            && self.w64.active()
            && super::wave64::extract_single_block_loop(body)
                .is_some_and(|(b, _, _)| self.w64_guarded_waterfalls.contains(&b))
        {
            let my_exec_z = self.is_reg_mask_zero(126);
            let wf_body = self.b.alloc_id();
            let wf_merge = self.b.alloc_id();
            self.b.selection_merge(wf_merge);
            self.b.branch_cond(my_exec_z, wf_merge, wf_body);
            self.b.label(wf_body);
            self.invalidate_cache();
            Some(wf_merge)
        } else {
            None
        };
        if self.loops.is_empty() && is_s28_grid(&self.plan.program, self.opts) {
            self.preload_s28_exposure()?;
        }
        let preload_gather = self.loops.is_empty() && self.gather_entry.is_some();
        if preload_gather {
            self.gather = self.gather_constants(body).map(Box::new);
        }
        let outer_format = self.loop_format;
        self.loop_format = self.invariant_format(body);
        let outer_xor = self.loop_xor;
        self.loop_xor = self.loop_xor_test(body);
        let limit = self.loop_limit(body);
        let header = self.b.alloc_id();
        let entry = self.b.alloc_id();
        let cont = self.b.alloc_id();
        let merge = self.b.alloc_id();
        self.b.branch(header);
        self.b.label(header);
        self.invalidate_cache();
        if self.harness.is_some() {
            let ok = self.harness_tick();
            self.b.loop_merge(merge, cont);
            self.b.branch_cond(ok, entry, merge);
        } else if let Some(limit) = limit {
            self.cap_structured_loop(limit, body, [entry, merge, cont]);
            self.b.branch(merge);
        } else {
            self.b.loop_merge(merge, cont);
            self.b.branch(entry);
        }
        self.b.label(entry);
        if limit.is_some() {
            self.invalidate_cache();
        }
        self.loops.push((merge, cont, false));
        self.clobber_dead_loop_vgprs(body);
        let body_res = lower_body(self);
        self.loop_xor = outer_xor;
        self.loop_format = outer_format;
        if preload_gather {
            self.gather = None;
        }
        let ended = body_res?;
        if !ended {
            self.b.branch(cont);
        }
        let (_, _, broke) = self.loops.pop().unwrap_or((merge, cont, true));
        self.b.label(cont);
        self.invalidate_cache();
        self.b.branch(header);
        self.b.label(merge);
        self.invalidate_cache();
        if let Some(wf_merge) = wf_guard_merge {
            self.b.branch(wf_merge);
            self.b.label(wf_merge);
            self.invalidate_cache();
        }
        if broke {
            Ok(false)
        } else if self.harness.is_some() || limit.is_some() {
            self.emit_epilogue_return();
            Ok(true)
        } else {
            self.b.unreachable();
            Ok(true)
        }
    }

    fn lower_dom_arm(
        &mut self,
        lbl: u32,
        merge_lbl: u32,
        saved: Option<&HashMap<RegKey, u32>>,
        lower_arm: impl FnOnce(&mut Self, u32) -> Result<bool, SpirvError>,
    ) -> Result<(bool, Option<WrittenRegs>), SpirvError> {
        self.b.label(lbl);
        self.enter_dom_arm(saved);
        let res = lower_arm(self, merge_lbl);
        let written = saved.is_some().then(|| self.pop_written_track());
        let ended = res?;
        if !ended {
            self.b.branch(merge_lbl);
        }
        Ok((ended, written))
    }

    pub(crate) fn lower_if_arms(
        &mut self,
        cond: u32,
        then_empty: bool,
        else_empty: bool,
        lower_then: impl FnOnce(&mut Self) -> Result<bool, SpirvError>,
        lower_else: impl FnOnce(&mut Self) -> Result<bool, SpirvError>,
    ) -> Result<bool, SpirvError> {
        self.lower_arms(cond, then_empty, else_empty, true, |ctx, _| lower_then(ctx), |ctx, _| lower_else(ctx))
    }

    fn lower_arms(
        &mut self,
        cond: u32,
        then_empty: bool,
        else_empty: bool,
        may_end: bool,
        lower_then: impl FnOnce(&mut Self, u32) -> Result<bool, SpirvError>,
        lower_else: impl FnOnce(&mut Self, u32) -> Result<bool, SpirvError>,
    ) -> Result<bool, SpirvError> {
        let saved = self.can_propagate_dom_cache().then(|| self.cache.clone());
        let merge_lbl = self.b.alloc_id();
        if then_empty {
            let else_lbl = self.b.alloc_id();
            self.b.selection_merge(merge_lbl);
            self.b.branch_cond(cond, merge_lbl, else_lbl);
            let (_, else_written) = self.lower_dom_arm(else_lbl, merge_lbl, saved.as_ref(), lower_else)?;
            self.b.label(merge_lbl);
            self.leave_dom(saved, else_written);
            return Ok(false);
        }
        let then_lbl = self.b.alloc_id();
        if else_empty {
            self.b.selection_merge(merge_lbl);
            self.b.branch_cond(cond, then_lbl, merge_lbl);
            let (_, then_written) = self.lower_dom_arm(then_lbl, merge_lbl, saved.as_ref(), lower_then)?;
            self.b.label(merge_lbl);
            self.leave_dom(saved, then_written);
            return Ok(false);
        }
        let else_lbl = self.b.alloc_id();
        self.b.selection_merge(merge_lbl);
        self.b.branch_cond(cond, then_lbl, else_lbl);
        let (then_ended, then_written) = self.lower_dom_arm(then_lbl, merge_lbl, saved.as_ref(), lower_then)?;
        let (else_ended, else_written) = self.lower_dom_arm(else_lbl, merge_lbl, saved.as_ref(), lower_else)?;
        self.b.label(merge_lbl);
        if may_end && then_ended && else_ended {
            self.b.unreachable();
            self.invalidate_cache();
            return Ok(true);
        }
        let mut written = then_written.unwrap_or_default();
        if let Some(ew) = else_written {
            written.union_with(&ew);
        }
        self.leave_dom(saved, Some(written));
        Ok(false)
    }

    pub(crate) fn exit_var(&mut self) -> u32 {
        if let Some(v) = self.exit_var {
            return v;
        }
        let u32_ty = self.b.ty_u32();
        let zero = self.b.const_u32(0);
        let v = self.b.local_var_init(u32_ty, zero);
        self.exit_var = Some(v);
        v
    }

    fn lower_dispatch(&mut self, sel: u32, arms: &[Region], at: u32) -> Result<bool, SpirvError> {
        let Some((arm, rest)) = arms.split_first() else {
            return Ok(false);
        };
        if rest.is_empty() {
            return self.lower_region(arm);
        }
        let bool_ty = self.b.ty_bool();
        let k = self.b.const_u32(at);
        let cond = self.b.emit_res(OP_I_EQUAL, bool_ty, &[sel, k]);
        let merge = self.b.alloc_id();
        let then_lbl = self.b.alloc_id();
        let else_lbl = self.b.alloc_id();
        self.b.selection_merge(merge);
        self.b.branch_cond(cond, then_lbl, else_lbl);
        self.b.label(then_lbl);
        self.invalidate_cache();
        let then_ended = self.lower_region(arm)?;
        if !then_ended {
            self.b.branch(merge);
        }
        self.b.label(else_lbl);
        self.invalidate_cache();
        let else_ended = self.lower_dispatch(sel, rest, at + 1)?;
        if !else_ended {
            self.b.branch(merge);
        }
        self.b.label(merge);
        self.invalidate_cache();
        if then_ended && else_ended {
            self.b.unreachable();
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn emit_sm_region(
        &mut self,
        region: &SmRegion,
        pc_var: u32,
        case_exit_lbl: u32,
        merge_break_lbl: Option<u32>,
    ) -> Result<(), SpirvError> {
        let SmRegion { blocks, tail } = region;
        for &b in blocks {
            self.lower_block_body(&self.cfg.blocks[b])?;
        }
        let next = match tail {
            SmTail::DispatchJump(next_pc) => self.b.const_u32(*next_pc),
            SmTail::DispatchBranch {
                cond_op,
                taken,
                not_taken,
            } => {
                let cond = self.eval_branch_cond(cond_op);
                let tc = self.b.const_u32(*taken);
                let fc = self.b.const_u32(*not_taken);
                let u32_ty = self.b.ty_u32();
                self.b.select(u32_ty, cond, tc, fc)
            }
            SmTail::DispatchCall {
                dst_sgpr,
                target,
                ret_pc,
            } => {
                let ret_c = self.b.const_u32(*ret_pc);
                let z = self.b.const_u32(0);
                self.write_sgpr(*dst_sgpr, ret_c);
                self.write_sgpr(dst_sgpr.saturating_add(1), z);
                self.b.const_u32(*target)
            }
            SmTail::DispatchIndirect { src_sgpr } => self.read_sgpr(*src_sgpr),
            SmTail::MergeBreak => {
                self.b.branch(merge_break_lbl.unwrap_or(case_exit_lbl));
                return Ok(());
            }
            SmTail::InlineIf {
                cond_op,
                invert_cond,
                then_region,
                else_region,
                cont,
            } => {
                let then_empty = self.sm_region_is_empty(then_region);
                let else_empty = else_region
                    .as_deref()
                    .is_none_or(|er| self.sm_region_is_empty(er));
                if !(then_empty && else_empty) {
                    let mut cond = self.eval_branch_cond(cond_op);
                    if *invert_cond {
                        let bool_ty = self.b.ty_bool();
                        cond = self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[cond]);
                    }
                    self.lower_arms(
                        cond,
                        then_empty,
                        else_empty,
                        false,
                        |ctx, merge| {
                            ctx.emit_sm_region(then_region, pc_var, case_exit_lbl, Some(merge))?;
                            Ok(true)
                        },
                        |ctx, merge| {
                            let else_r = else_region.as_deref().expect("checked non-empty");
                            ctx.emit_sm_region(else_r, pc_var, case_exit_lbl, Some(merge))?;
                            Ok(true)
                        },
                    )?;
                }
                return self.emit_sm_region(cont, pc_var, case_exit_lbl, merge_break_lbl);
            }
        };
        self.b.store(pc_var, next);
        self.b.branch(case_exit_lbl);
        Ok(())
    }

    fn pc_cases(
        &mut self,
        regions: &[SmRegion],
        pc: DispatchPc,
        label: Option<u32>,
        next: u32,
    ) -> Result<(), SpirvError> {
        let merge = self.b.alloc_id();
        let default = self.b.alloc_id();
        let cases: Vec<_> = regions.iter().map(|r| (r.pc(), self.b.alloc_id())).collect();
        if let Some(label) = label {
            self.b.label(label);
        }
        self.b.selection_merge(merge);
        self.b.switch(pc.current, default, &cases);
        for (body, (_, label)) in regions.iter().zip(cases) {
            self.b.label(label);
            self.invalidate_cache();
            self.emit_sm_region(body, pc.var, merge, None)?;
        }
        self.close_pc_switch(default, merge, next, pc);
        Ok(())
    }

    fn close_pc_switch(&mut self, default_lbl: u32, merge: u32, next: u32, pc: DispatchPc) {
        self.b.label(default_lbl);
        self.b.store(pc.var, pc.end);
        self.b.branch(merge);
        self.b.label(merge);
        self.b.branch(next);
    }

    fn lower_state_machine(&mut self) -> Result<(), SpirvError> {
        let _tally = super::op_tally::structure(super::op_tally::OUTSIDE, "state machine");
        let plan = self.cfg.plan_state_machine();
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let c0 = self.b.const_u32(0);
        let pc_var = self.b.local_var_init(u32_ty, c0);
        self.pc_var = Some(pc_var);

        let n_blocks = self.cfg.blocks.len() as u32;
        let n_blocks_c = self.b.const_u32(n_blocks);
        let end_pc = self.b.const_u32(u32::MAX);

        let loop_hdr = self.b.alloc_id();
        let loop_body = self.b.alloc_id();
        let loop_cont = self.b.alloc_id();
        let loop_merge = self.b.alloc_id();

        self.b.branch(loop_hdr);

        self.b.label(loop_hdr);
        self.invalidate_cache();
        let cur_pc = self.b.load(u32_ty, pc_var);
        let keep = self
            .b
            .emit_res(OP_U_LESS_THAN, bool_ty, &[cur_pc, n_blocks_c]);
        let keep = if self.harness.is_some() {
            let ok = self.harness_tick();
            self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[keep, ok])
        } else {
            keep
        };
        let limit = self.machine_limit(self.cfg);
        let (within, turn) = self.within_limit(keep, limit);
        self.b.loop_merge(loop_merge, loop_cont);
        self.b.branch_cond(within, loop_body, loop_merge);

        self.b.label(loop_body);
        let pc = DispatchPc { var: pc_var, current: cur_pc, end: end_pc };
        if plan.len() <= 64 {
            self.pc_cases(&plan, pc, None, loop_cont)?;
        } else {
            let shift = self.b.const_u32(6);
            let bucket = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[cur_pc, shift]);
            let merge = self.b.alloc_id();
            let default = self.b.alloc_id();
            let groups = plan.chunk_by(|a, b| a.pc() >> 6 == b.pc() >> 6);
            let cases: Vec<_> = groups.clone().map(|group| (group[0].pc() >> 6, self.b.alloc_id())).collect();
            self.b.selection_merge(merge);
            self.b.switch(bucket, default, &cases);
            for (group, (_, label)) in groups.zip(cases) {
                self.pc_cases(group, pc, Some(label), merge)?;
            }
            self.close_pc_switch(default, merge, loop_cont, pc);
        }

        self.b.label(loop_cont);
        self.b.branch(loop_hdr);

        self.b.label(loop_merge);
        self.invalidate_cache();
        self.report_ended_loop(keep, turn.as_ref());
        self.emit_epilogue_return();

        Ok(())
    }

    fn compute_block_unmasked_vgprs(
        &self,
        blk: &BasicBlock,
        insts: &[Instruction],
        exec_state_in: Option<&super::execflow::ExecState>,
        reductions: &HashMap<usize, super::reduce::Act>,
    ) -> Option<Vec<[u64; 4]>> {
        if !self.compact_lanes
            || !self.cfg.modifies_exec
            || self.cfg.uses_dynamic_vgprs
            || self.harness.is_some()
            || self.opts.probe.is_some()
            || insts.is_empty()
            || self.cfg.blocks.get(blk.id).is_none_or(|whole| whole.insts.len() != insts.len())
        {
            return None;
        }
        if let Some(threads) = &self.thread_masks {
            return Some(insts.iter().map(|inst| threads.unmasked(inst.offset).0).collect());
        }
        let pixel = self.opts.stage == ShaderStage::Pixel;
        let mut exec_all_at = vec![false; insts.len()];
        if let Some(st_in) = exec_state_in {
            let mut st = st_in.clone();
            for (k, inst) in insts.iter().enumerate() {
                exec_all_at[k] = st.exec == super::execflow::ALL;
                st.step(inst, self.wave64, pixel);
            }
        }
        use effects::Vgprs;
        let mut live = self.vgpr_live_out.get(blk.id).copied().unwrap_or(Vgprs::ALL);
        let mut obs = self.vgpr_obs_out.get(blk.id).copied().unwrap_or(live);
        let mut out = vec![[0u64; 4]; insts.len()];
        for k in (0..insts.len()).rev() {
            out[k] = Vgprs::ALL.minus(obs).0;
            let inst = &insts[k];
            let fields = inst.fields(self.wave64);
            let e = Effects::of(inst, &fields, self.wave64);
            if e.exec.unmasks() {
                obs = obs.or(live);
            }
            let (read, def) = e.vgpr.live(true);
            obs = if exec_all_at[k] { obs.minus(def) } else { obs };
            live = live.minus(def).or(def.and(obs)).or(read);
            if reductions.contains_key(&k) || e.cross_lane(pixel) {
                obs = obs.or(read);
            }
        }
        Some(out)
    }

    fn branchless_lane_region_saved_vgprs(
        &self,
        insts: &[Instruction],
        plan: &super::execflow::RegionPlan,
        unmasked: Option<&[[u64; 4]]>,
    ) -> Option<Vec<u8>> {
        if !self.compact_lanes
            || self.harness.is_some()
            || self.opts.probe.is_some()
            || self.vgpr_array_var.is_some()
            || self.lane_gate.is_some()
        {
            return None;
        }
        const MAX_SAVED_VGPRS: usize = 24;
        let coop_splits = self.w64.active() && self.w64_yield_splits_blocks();
        // When paired wave64 yields can split blocks (`coop_yield` / `w64_hoist_yield`), any
        // hoisted instruction (including `Sop1` ballot producers such as `s_wqm_b32`/`s_wqm_b64`)
        // could split blocks mid-region and break dominance of saved pre-region VGPRs.
        if coop_splits && !plan.hoisted.is_empty() {
            return None;
        }
        // `plan.hoisted` may contain cross-lane or VGPR-writing ops (`ds_swizzle`, `ds_bpermute`,
        // independent DPP, `v_readlane`, `v_permlane*`, etc.); only plain SALU/SMEM hoists can
        // safely execute inside the unmasked deferred-select span `i..plan.end`.
        for &h in &plan.hoisted {
            match insts[h].encoding {
                Encoding::Sop1
                | Encoding::Sop2
                | Encoding::Sopc
                | Encoding::Sopk
                | Encoding::Sopp
                | Encoding::Smem => {}
                _ => return None,
            }
        }
        let mut written_mask = [0u64; 4];
        let mut last_write_unmasked = [0u64; 4];
        for &r in &plan.region {
            let inst = &insts[r];
            let fields = inst.fields(self.wave64);
            let e = Effects::of(inst, &fields, self.wave64);
            match inst.encoding {
                Encoding::Vintrp => {}
                Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc | Encoding::Vop3 | Encoding::Vop3p => {
                    if e.vgpr.relative || e.lanes.cross || !matches!(fields, Fields::Valu(_)) {
                        return None;
                    }
                }
                _ => return None,
            }
            if coop_splits && e.sgpr.write.any() {
                return None;
            }
            let unm = unmasked.and_then(|t| t.get(r));
            let mut mark_v = |v: usize| -> bool {
                if v < 256 {
                    if self.is_shared_vgpr(v as u8) {
                        return false;
                    }
                    written_mask[v >> 6] |= 1u64 << (v & 63);
                    let is_unm = unm.is_some_and(|b| (b[v >> 6] >> (v & 63)) & 1 != 0);
                    if is_unm {
                        last_write_unmasked[v >> 6] |= 1u64 << (v & 63);
                    } else {
                        last_write_unmasked[v >> 6] &= !(1u64 << (v & 63));
                    }
                }
                true
            };
            for v in e.vgpr.write.regs() {
                if !mark_v(usize::from(v)) {
                    return None;
                }
            }
        }
        let mut saved = Vec::new();
        for word in 0..4 {
            let mut need = written_mask[word] & !last_write_unmasked[word];
            while need != 0 {
                let bit = need.trailing_zeros() as usize;
                saved.push((word * 64 + bit) as u8);
                need &= need - 1;
            }
        }
        if saved.len() > MAX_SAVED_VGPRS {
            return None;
        }
        Some(saved)
    }

    fn compute_block_sgpr_mask_uses(
        &self,
        blk: &BasicBlock,
        insts: &[Instruction],
    ) -> Option<Vec<MaskStep>> {
        if !self.lane_bool_elision_enabled() {
            return None;
        }
        // Paired-compute `lower_block_inst_slice` passes a truncated prefix of `blk.insts`
        // with the full block's `id` and `term`; skip elision when live-out does not match
        // the slice boundary.
        if self
            .cfg
            .blocks
            .get(blk.id)
            .is_none_or(|orig| orig.insts.len() != blk.insts.len())
        {
            return None;
        }
        let wave64 = self.wave64;
        let can_use_exec = self.can_use_exec_lane_bool();
        let mut steps = vec![MaskStep::default(); insts.len()];
        let mut avail = Sgprs::NONE;
        for (inst, step) in insts.iter().zip(&mut steps) {
            let name = inst.name().unwrap_or("");
            if name.starts_with("s_movrel") || name.starts_with("s_set_gpr_idx") {
                avail = Sgprs::NONE;
                continue;
            }
            let fields = inst.fields(wave64);
            if matches!(fields, Fields::Valu(_)) {
                step.dst = super::wave64::non_exec_ballot_dst(&fields, name)
                    .filter(|&c| lane_mask_reg(usize::from(c), wave64));
            }
            let mut claim = step.dst;
            if let Some((_, dst, s0, s1)) = salu_bool_dst_and_srcs(inst, wave64)
                && let Some(u0) = operand_has_lane_bool(&s0, avail, wave64, can_use_exec)
                && let Some(u1) = match s1 {
                    Some(op) => operand_has_lane_bool(&op, avail, wave64, can_use_exec),
                    None => Some(false),
                }
                && (u0 || u1)
            {
                step.salu = SaluMask::Cache;
                claim = Some(dst);
            }
            avail = avail.update_masks(effects::sgprs(&fields, name, wave64).write, claim, wave64);
        }

        let out = self.sgpr_live_out.get(blk.id).copied().unwrap_or_else(|| {
            if matches!(blk.term, super::cfg::Terminator::End) {
                super::cfg::LiveScalars::default()
            } else {
                super::cfg::LiveScalars::ALL
            }
        });
        let after = out.or(blk.term.scalars(wave64).0);
        let mut scalar = after.regs;
        let mut live = scalar;
        let mut scc = after.scc;
        let mut pairs = Sgprs::NONE;
        for (inst, step) in insts.iter().zip(&mut steps).rev() {
            let name = inst.name().unwrap_or("");
            let fields = inst.fields(wave64);
            let e = Effects::of(inst, &fields, wave64);
            let written = e.sgpr.write;
            if wave64 {
                let partial = Sgprs(pairs.0 & (written.0 ^ (written.0 >> 1)));
                scalar = scalar.or(partial).or(Sgprs(partial.0 << 1));
                live = live.or(scalar);
                pairs = pairs.minus(partial);
            }
            step.scalar = scalar;
            step.live = live;
            if name.starts_with("s_movrel") || name.starts_with("s_set_gpr_idx") {
                scalar = super::cfg::LiveScalars::ALL.regs;
                live = scalar;
                pairs = Sgprs::NONE;
                scc = true;
                continue;
            }
            if step.salu == SaluMask::Cache
                && let Some((kind, dst, s0, s1)) = salu_bool_dst_and_srcs(inst, wave64)
            {
                let dst_pair = Sgprs::pair(dst, wave64);
                if !scalar.overlaps(dst_pair) && !(kind.writes_scc() && scc) {
                    step.salu = SaluMask::Elide;
                } else if !pairs.has(usize::from(dst)) {
                    step.salu = SaluMask::Scalar;
                }
                pairs = pairs.minus(dst_pair);
                live = live.minus(dst_pair);
                if step.salu != SaluMask::Scalar {
                    for op in std::iter::once(s0).chain(s1) {
                        if let Operand::Scalar { code, .. } = op {
                            let src = Sgprs::pair(code, wave64);
                            if code == 126 {
                                scalar = scalar.or(src);
                            } else {
                                pairs = pairs.or(Sgprs::pair(code, false));
                            }
                            live = live.or(src);
                        }
                    }
                }
                if step.salu == SaluMask::Elide {
                    continue;
                }
            } else {
                pairs = pairs.minus(written);
            }
            if let Some(c) = e.lanes.mask.filter(|&c| lane_mask_reg(usize::from(c), wave64)) {
                pairs = pairs.or(Sgprs::pair(c, false));
            }
            let read = e.live_sgprs();
            scalar = scalar.minus(e.sgpr.def).or(read.minus(e.lanes.mask_only));
            live = live.minus(e.sgpr.def).or(read);
            scc = e.scc.read || (scc && !e.scc.write);
        }
        Some(steps)
    }

    // Images read through a run-time slot load need a type check: that slot may not hold an image.
    fn plan_checked_images(&mut self) {
        enum Op {
            Image(usize, usize),
            Write(usize),
            Load(usize, usize),
        }
        // Decode every instruction once; the data flow below replays these.
        let mut loads = 0;
        let mut ops: Vec<Vec<Op>> = Vec::with_capacity(self.cfg.blocks.len());
        for block in &self.cfg.blocks {
            let mut block_ops = Vec::new();
            for inst in &block.insts {
                let fields = inst.fields(self.wave64);
                let name = inst.name().unwrap_or("");
                if let Fields::Image { rsrc: Operand::Scalar { code, dwords: 8 }, r128: false, .. } = fields
                    && usize::from(code) + 8 <= 128
                {
                    block_ops.push(Op::Image(inst.offset, usize::from(code)));
                }
                block_ops.extend(effects::operands(&fields, name).write.regs().map(Op::Write));
                if let Fields::Smem {
                    data: Some(Operand::Scalar { code, dwords: dwords @ (8 | 16) }),
                    soffset: Operand::Scalar { code: soffset, .. },
                    ..
                } = fields
                    && name.starts_with("s_load_")
                    && soffset != NULL
                {
                    // Only the aligned halves of the load are tagged, so a T# must start at one.
                    for half in (0..usize::from(dwords)).step_by(8) {
                        block_ops.push(Op::Load(usize::from(code) + half, loads));
                        loads += 1;
                    }
                }
            }
            ops.push(block_ops);
        }
        if loads == 0 {
            return;
        }
        // Per SGPR, the set of load halves that can be in it; sets only grow at merges.
        let words = loads.div_ceil(64);
        let replay = |state: &mut [u64], block_ops: &[Op], found: &mut Vec<usize>| {
            for op in block_ops {
                match *op {
                    Op::Image(offset, first) => {
                        let shared = (0..words).any(|w| {
                            (first..first + 8).fold(!0u64, |acc, r| acc & state[r * words + w]) != 0
                        });
                        if shared {
                            found.push(offset);
                        }
                    }
                    Op::Write(r) => state[r * words..(r + 1) * words].fill(0),
                    Op::Load(at, id) => {
                        for r in at..(at + 8).min(128) {
                            state[r * words..(r + 1) * words].fill(0);
                            state[r * words + id / 64] = 1 << (id % 64);
                        }
                    }
                }
            }
        };
        let count = self.cfg.blocks.len();
        let mut entry = vec![0u64; count * 128 * words];
        let mut queued = vec![true; count];
        let mut work: Vec<usize> = (0..count).rev().collect();
        let mut scratch = Vec::new();
        while let Some(b) = work.pop() {
            queued[b] = false;
            let mut state = entry[b * 128 * words..(b + 1) * 128 * words].to_vec();
            scratch.clear();
            replay(&mut state, &ops[b], &mut scratch);
            for s in self.cfg.successors(b) {
                let target = &mut entry[s * 128 * words..(s + 1) * 128 * words];
                let mut grew = false;
                for (t, v) in target.iter_mut().zip(&state) {
                    grew |= *v & !*t != 0;
                    *t |= v;
                }
                if grew && !queued[s] {
                    queued[s] = true;
                    work.push(s);
                }
            }
        }
        let mut found = Vec::new();
        for (b, block_ops) in ops.iter().enumerate() {
            let mut state = entry[b * 128 * words..(b + 1) * 128 * words].to_vec();
            replay(&mut state, block_ops, &mut found);
        }
        self.checked_images.extend(found);
    }

    fn plan_scalar_triples(&mut self) {
        use super::cfg::Terminator;
        let candidate = |i: &Instruction| {
            matches!(
                i.name(),
                Some("s_buffer_load_dwordx4" | "s_buffer_load_dwordx8" | "s_buffer_load_dwordx16")
            )
        };
        let blocks = &self.cfg.blocks;
        if !blocks.iter().any(|b| b.insts.iter().any(candidate))
            || blocks.iter().any(|b| {
                matches!(b.term, Terminator::Call { .. } | Terminator::IndirectJump { .. })
            })
        {
            return;
        }
        let (_, live_out) = self.cfg.compute_sgpr_liveness(self.wave64);
        for (block, out) in blocks.iter().zip(live_out) {
            let mut live = out.regs;
            let Some(start) = block.insts.iter().position(candidate) else { continue };
            for inst in block.insts[start..].iter().rev() {
                let fields = inst.fields(self.wave64);
                if let Fields::Smem {
                    data: Some(Operand::Scalar { code, dwords }), cache, ..
                } = fields
                    && candidate(inst)
                    && cache == Default::default()
                    && usize::from(code) + usize::from(dwords) <= 106
                    && self.plain_scalar_load(inst.offset)
                {
                    for first in (0..usize::from(dwords)).step_by(4) {
                        let dst = usize::from(code) + first;
                        if (live.0 >> dst) & 15 == 7 {
                            self.scalar_triples.insert((inst.offset, first));
                        }
                    }
                }
                let e = Effects::of(inst, &fields, self.wave64);
                let written = if inst.name().is_some_and(|name| name.starts_with("s_movrel")) {
                    e.sgpr.write.minus(effects::Sgprs::ALLOCATABLE)
                } else {
                    e.sgpr.write
                };
                live = live.minus(written).or(e.live_sgprs());
            }
        }
    }

    fn delay_texture_loads(&self, insts: &[Instruction]) -> Option<Vec<Instruction>> {
        let descriptor = |i: &Instruction| match i.fields(false) {
            Fields::Smem {
                data: Some(Operand::Scalar { code: dst @ 0..=100, dwords: 8 }),
                base: Operand::Scalar { code: base @ 0..=104, dwords: 2 },
                soffset: Operand::Scalar { code: NULL, .. },
                cache,
                ..
            } if cache == Default::default() && self.plain_scalar_load(i.offset) => Some((base, dst)),
            _ => None,
        };
        let mut out = None;
        let mut previous = None;
        for (to, load) in insts.iter().enumerate() {
            if load.name() != Some("s_load_dwordx8") {
                continue;
            }
            let Some(from) = previous.replace(to) else { continue };
            let Some((base, dst)) = descriptor(&insts[from]) else { continue };
            let Some((next, reused)) = descriptor(load) else { continue };
            if base != next || dst.abs_diff(reused) < 8 || (base <= dst + 7 && dst <= base + 1) {
                continue;
            }
            let mut read = Sgprs::NONE;
            let mut written = Sgprs::NONE;
            let mut sampled = false;
            let independent = insts[from + 1..to].iter().all(|i| {
                let Some(name) = i.name() else { return false };
                let fields = i.fields(false);
                match (name, &fields) {
                    ("s_mov_b32" | "s_waitcnt", _) => {}
                    ("v_rcp_f32" | "v_subrev_f32" | "v_mul_f32" | "v_fma_f32", Fields::Valu(v))
                        if matches!(v.dst, Some(Operand::Vector { .. })) && v.carry.is_none() => {}
                    ("image_sample_lz", Fields::Image {
                        rsrc: Operand::Scalar { code, dwords: 8 }, tfe: false, lwe: false, cache, ..
                    }) if !sampled && *code == reused && *cache == Default::default() => sampled = true,
                    _ => return false,
                }
                let regs = effects::sgprs(&fields, name, false);
                read = read.or(regs.read);
                written = written.or(regs.write);
                true
            });
            let dst = usize::from(dst);
            let base = usize::from(base);
            if independent
                && sampled
                && !read.or(written).touches(dst, 8)
                && !written.touches(base, 2)
            {
                out.get_or_insert_with(|| insts.to_vec())[from..to].rotate_left(1);
            }
        }
        out
    }

    fn read_wave_headers(
        &mut self,
        insts: &[Instruction],
        i: usize,
        reductions: &HashMap<usize, super::reduce::Act>,
    ) -> Result<Option<usize>, SpirvError> {
        if insts[i].name() != Some("buffer_load_format_x") {
            return Ok(None);
        }
        let load = |inst: &Instruction| {
            if inst.name()? != "buffer_load_format_x"
                || !self.plain_scalar_load(inst.offset)
                || self.mirror_buffers.fetches.contains(&inst.offset)
                || self.rq.attr_loads.contains_key(&(0, inst.offset))
            {
                return None;
            }
            let Fields::Buffer {
                data: Some(Operand::Vector { reg: dst, dwords: 1 }),
                addr: Operand::Vector { reg: index, dwords: 1 },
                rsrc: Operand::Scalar { code, dwords: 4 },
                soffset: Operand::Const(128),
                offset: 0, offen: false, idxen: true, format: None, lds: false, tfe: false, cache,
            } = inst.fields(self.wave64) else { return None };
            if code > 102 || cache.glc || cache.slc || cache.dlc || self.is_shared_vgpr(index) || self.is_shared_vgpr(dst) {
                return None;
            }
            Some((index, dst, code + 3))
        };
        let Some((index, dst, flags)) = load(&insts[i]) else { return Ok(None) };
        let Some(source) = insts[..i].iter().rposition(|inst| inst.name() != Some("s_waitcnt")) else {
            return Ok(None);
        };
        let mov = &insts[source];
        if mov.encoding != Encoding::Vop1 || mov.name() != Some("v_mov_b32")
            || !matches!(mov.fields(self.wave64), Fields::Valu(v)
                if v.dst == Some(Operand::Vector { reg: index, dwords: 1 })
                && v.sdwa.is_none() && v.dpp.is_none()
                && matches!(v.src.as_slice(), [Operand::Scalar { code: 0..=105, .. } | Operand::Const(128..=208)]))
        {
            return Ok(None);
        }
        let next = i + 1 + usize::from(insts.get(i + 1).and_then(Instruction::name) == Some("s_waitcnt"));
        let chained = insts.get(next).and_then(load).filter(|&(addr, out, _)| addr == dst && out != dst);
        let end = if chained.is_some() { next + 1 } else { i + 1 };
        if (source..end).any(|k| reductions.contains_key(&k)) {
            return Ok(None);
        }
        self.close_fused_group();
        self.flush_pending_rfl();
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_BALLOT);
        let word = self.b.ty_u32();
        let boolean = self.b.ty_bool();
        let scope = self.b.const_u32(SCOPE_SUBGROUP);
        let zero = self.b.const_u32(0);
        let tid_bit = self.b.const_u32(1 << 23);
        let mut modes = self.read_sgpr(flags);
        if let Some((_, _, second)) = chained {
            let other = self.read_sgpr(second);
            modes = self.b.emit_res(OP_BITWISE_OR, word, &[modes, other]);
        }
        let tid = self.b.emit_res(OP_BITWISE_AND, word, &[modes, tid_bit]);
        let per_lane = self.b.emit_res(OP_I_NOT_EQUAL, boolean, &[tid, zero]);
        let first = self.b.emit_res(OP_GROUP_NON_UNIFORM_ELECT, boolean, &[scope]);
        let fetch = self.b.emit_res(OP_LOGICAL_OR, boolean, &[per_lane, first]);
        let start = self.b.current_label();
        let (mut results, done) = self.lower_all_lanes_where(fetch, |ctx| {
            for inst in &insts[i..end] {
                ctx.lower_inst(inst)?;
            }
            Ok([Some(dst), chained.map(|(_, out, _)| out)].map(|reg| reg.map(|r| (r, ctx.read_vgpr(r)))))
        })?;
        for (_, value) in results.iter_mut().flatten() {
            *value = self.b.phi(word, &[(*value, done), (zero, start)]);
        }
        for (reg, mine) in results.into_iter().flatten() {
            let shared = self.b.emit_res(OP_GROUP_NON_UNIFORM_BROADCAST_FIRST, word, &[scope, mine]);
            let value = self.b.select(word, per_lane, mine, shared);
            self.write_vgpr_raw(reg, value);
        }
        Ok(Some(end))
    }

    fn set_inst_modes(&mut self, step: Option<&MaskStep>) {
        let step = step.copied().unwrap_or_default();
        self.cur_lane_bool_mode = step.mode(self.wave64, None);
        self.salu_mask = step.salu;
    }

    fn mark_fine(&mut self, fine: bool, inst: &Instruction) {
        if fine {
            let at = inst.offset as u32;
            self.harness_mark(at, at);
        }
    }

    pub(crate) fn lower_block_body(&mut self, blk: &BasicBlock) -> Result<(), SpirvError> {
        self.lower_block_with_active_lanes(blk, false)
    }

    fn lower_block_with_active_lanes(&mut self, blk: &BasicBlock, active: bool) -> Result<(), SpirvError> {
        let _tally = super::op_tally::op(super::op_tally::OUTSIDE);
        self.keeps_halves_apart()?;
        self.last_block = Some(blk.id);
        self.here = vec![blk.id];
        if self.w64.folded {
            return self.lower_folded_block(blk, 0..blk.insts.len());
        }
        if let Some(&qidx) = self.rq.by_header.get(&blk.id) {
            let _tally = super::op_tally::structure(super::op_tally::OUTSIDE, "ray query");
            self.emit_ray_query(qidx)?;
            return Ok(());
        }
        if let Some((_, plan)) = self.task.pending_ids.take_if(|(start, _)| *start == blk.id) {
            self.task.ids = self.load_mesh_ids(plan);
        }
        self.emit_rq_merge_snapshot(blk.id);
        let prev_rq_block = self.rq_cur_block.replace(blk.id);
        if self.w64.plan.needs_lds_sync {
            let (w, r) = self.w64.lds_in.get(blk.id).copied().unwrap_or((false, false));
            self.w64_lds_written = w;
            self.w64_lds_read = r;
        }
        let mut state = self.exec_in.get(blk.id).cloned();
        let pixel = self.opts.stage == ShaderStage::Pixel;
        let hoisted = if self.nvidia_shapes {
            let uniform_mesh_outputs = self.opts.stage == ShaderStage::Mesh
                && !self.ngg()
                && self.mesh_outputs_set;
            hoist_output_exports(&blk.insts, self.wave64, uniform_mesh_outputs)
        } else if pixel
            && self.native_lane_predicates
            && !self.wave64
            && self.scalar_cache_only
            && !self.coherent
            && !self.cfg.uses_dynamic_vgprs
        {
            self.delay_texture_loads(&blk.insts)
        } else {
            None
        };
        let insts: &[Instruction] = hoisted.as_deref().unwrap_or(&blk.insts);
        let fine = self.harness_fine(blk);
        let reductions = super::reduce::plan(insts, self.wave64);
        let unmasked = self.compute_block_unmasked_vgprs(blk, insts, state.as_ref(), &reductions);
        let steps = self.compute_block_sgpr_mask_uses(blk, insts);
        let masks = steps.as_deref();
        self.lane_bool_cache.clear();
        self.lane_bool_pass_active = masks.is_some();
        self.set_inst_modes(None);
        let wave64 = self.wave64;
        let step = |state: &mut Option<super::execflow::ExecState>, done: &[Instruction]| {
            if let Some(s) = state {
                for inst in done {
                    s.step(inst, wave64, pixel);
                }
            }
        };
        let each_probe = match self.opts.probe {
            Some(super::Probe::Compute(p)) if !matches!(p.group, super::ProbeGroup::X(_))
                && self.harness.is_none() && self.opts.stage == ShaderStage::Compute => Some(p),
            _ => None,
        };
        let uniform = self.opts.nvk_ir() && self.opts.compute_ssa() && !self.in_region
            && self.lane_gate.is_none() && !self.rq.is_active() && !self.coherent && !self.w64_local_half
            && !self.cfg.uses_dynamic_vgprs && !fine && each_probe.is_none() && self.opts.variants.is_none();
        let headers = blk.id == 0 && self.opts.share_wave_headers()
            && !self.wave_halves && !self.w64.active() && !self.in_region && self.lane_gate.is_none()
            && !self.rq.is_active() && !self.coherent
            && !self.software_only && !self.cfg.uses_dynamic_vgprs
            && self.resource_barrier_memory & MEM_SEM_UNIFORM_MEMORY == 0;
        self.reductions.clear();
        let pair_fences = self.wave_halves && self.opts.nvk_ir() && self.w64.split_fences;
        let entry = self.w64.lds_in.get(blk.id).copied()
            .filter(|_| self.opts.target.native_lanes() || pair_fences);
        let rewrites = self.w64.lds_rewrites.clone();
        let mut fences = super::wave64::lds_transitions(insts, wave64, entry, &rewrites);
        let mut fence = fences.next().unwrap_or(insts.len());
        let mut i = 0;
        while i < insts.len() {
            if i == fence {
                self.close_fused_group();
                self.flush_pending_rfl();
                if pair_fences {
                    super::wave64::uniform_w64_census(|c| c.meetings.push((insts[i].offset as u32, "split")));
                    if self.opts.workgroup_size.iter().map(|&x| x.max(1)).product::<u32>() == 64 {
                        self.workgroup_barrier();
                    } else {
                        self.nvk_pair_fence();
                    }
                    self.invalidate_cache();
                } else {
                    let sub = self.b.const_u32(SCOPE_SUBGROUP);
                    let sem = self.b.const_u32(MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_WORKGROUP_MEMORY);
                    self.b.emit(OP_CONTROL_BARRIER, &[sub, sub, sem]);
                }
                fence = fences.next().unwrap_or(insts.len());
            }
            self.cursor = Some(insts[i].offset);
            self.exec_nonempty = state.as_ref().is_some_and(|s| s.exec_nonempty());
            let all = active || state.as_ref().is_some_and(|s| s.exec == super::execflow::ALL)
                || self.thread_masks.as_ref().is_some_and(|t| t.full(insts[i].offset))
                || self.lane_domains.iter().rev().any(|set| set.contains(&(blk.id, insts[i].offset)));
            if self.opts.target.nvk_blocks && uniform && insts[i].encoding == Encoding::Mubuf
                && !(i..fence.min(i + 16)).any(|k| reductions.contains_key(&k))
            {
                self.exec_all = all;
                let mut done = self.texel_stream(&insts[i..fence.min(i + 16)])?;
                if done == 0 {
                    done = self.nvk_buffer_rows(&insts[i..fence], None);
                }
                self.exec_all = false;
                if done != 0 {
                    step(&mut state, &insts[i..i + done]);
                    i += done;
                    continue;
                }
            }
            if uniform && (self.exec_nonempty || all || !self.cfg.modifies_exec && !self.opts.dispatch_threads
                && super::whole_waves(self.opts).is_none()) && insts[i].name() == Some("v_mov_b32")
            {
                let done = self.uniform_run(&insts[i..fence], all || !self.cfg.modifies_exec)?;
                if done != 0 {
                    step(&mut state, &insts[i..i + done]);
                    i += done;
                    continue;
                }
            }
            if headers && (!self.cfg.modifies_exec || all)
                && let Some(end) = self.read_wave_headers(&insts[..fence], i, &reductions)?
            {
                step(&mut state, &insts[i..end]);
                i = end;
                continue;
            }
            if self.cfg.modifies_exec
                && !all
                && let Some(plan) = super::execflow::plan_region(
                    &insts[..fence],
                    i,
                    self.wave64,
                    self.quads,
                    self.w64.plan.needs_lds_sync,
                    self.w64.active(),
                    self.w64.active() || self.compact_lanes || self.amd_lane_elision(),
                )
                && !(i..plan.end).any(|k| reductions.contains_key(&k))
                && !each_probe.is_some_and(|p| insts[i..plan.end].iter().any(|inst| inst.offset == p.after as usize))
            {
                self.close_fused_group();
                self.flush_pending_rfl();
                if let Some(saved_regs) =
                    self.branchless_lane_region_saved_vgprs(insts, &plan, unmasked.as_deref())
                {
                    let active = (!saved_regs.is_empty()).then(|| self.exec_active());
                    let saved_vals: Vec<(u8, u32)> = saved_regs
                        .into_iter()
                        .map(|reg| (reg, self.read_vgpr(reg)))
                        .collect();
                    for (k, inst) in insts.iter().enumerate().take(plan.end).skip(i) {
                        self.exec_all = false;
                        self.unmasked_vgprs = Some([!0u64; 4]);
                        self.fused_grouping = true;
                        self.set_inst_modes(masks.map(|m| &m[k]));
                        let r = self.lower_inst(inst);
                        self.set_inst_modes(None);
                        self.fused_grouping = false;
                        self.unmasked_vgprs = None;
                        r?;
                        step(&mut state, std::slice::from_ref(inst));
                    }
                    self.close_fused_group();
                    self.flush_pending_rfl();
                    if let Some(active) = active {
                        let u32_ty = self.b.ty_u32();
                        for (reg, old) in saved_vals {
                            let new = self.read_vgpr(reg);
                            if new != old {
                                let merged = self.b.select(u32_ty, active, new, old);
                                self.write_vgpr_raw(reg, merged);
                            }
                        }
                    }
                    self.mark_fine(fine, &insts[plan.end - 1]);
                    i = plan.end;
                    continue;
                }
                self.unmasked_vgprs = None;
                self.lower_region_divergent(insts, &plan, masks)?;
                step(&mut state, &insts[i..plan.end]);
                self.mark_fine(fine, &insts[plan.end - 1]);
                i = plan.end;
                continue;
            }
            self.exec_all = all;
            self.exec_live = state.as_ref().is_some_and(|s| s.exec == super::execflow::LIVE);
            self.entry_quads = insts[i].encoding == Encoding::Mimg
                && self.native_lane_predicates
                && self.opts.hardware_pixel_quads()
                && !self.uses_demote
                && state.as_ref().is_some_and(|s| s.exec == super::execflow::LIVE);
            self.unmasked_vgprs = if all {
                None
            } else {
                unmasked.as_ref().map(|t| t[i])
            };
            let reduction = reductions.get(&i).copied();
            if reduction.is_some() {
                self.close_fused_group();
                self.flush_pending_rfl();
            }
            self.fused_grouping = reduction.is_none();
            self.set_inst_modes(masks.map(|m| &m[i]));
            let r = self.lower_with_reductions(&insts[i], reduction);
            self.set_inst_modes(None);
            self.fused_grouping = false;
            self.exec_all = false;
            self.exec_live = false;
            self.entry_quads = false;
            self.exec_live = false;
            self.unmasked_vgprs = None;
            r?;
            if let Some(probe) = each_probe.filter(|p| p.after as usize == insts[i].offset) {
                self.close_fused_group();
                self.flush_pending_rfl();
                self.probe(&probe);
            }
            self.mark_fine(fine, &insts[i]);
            step(&mut state, &insts[i..i + 1]);
            i += 1;
        }
        self.exec_nonempty = false;
        self.cursor = None;
        self.close_fused_group();
        self.flush_pending_rfl();
        self.lane_bool_cache.clear();
        self.lane_bool_pass_active = false;
        self.set_inst_modes(None);
        if self.harness.is_some() {
            self.harness_trace(blk);
        }
        self.rq_cur_block = prev_rq_block;
        Ok(())
    }

    fn lower_region_divergent(
        &mut self,
        insts: &[Instruction],
        plan: &super::execflow::RegionPlan,
        masks: Option<&[MaskStep]>,
    ) -> Result<(), SpirvError> {
        for &h in &plan.hoisted {
            self.salu_mask = masks.map_or(SaluMask::Scalar, |m| m[h].salu);
            let r = self.lower_inst(&insts[h]);
            self.salu_mask = SaluMask::Scalar;
            r?;
        }
        self.flush_pending_rfl();
        let _tally = super::op_tally::structure(super::op_tally::OUTSIDE, "exec region");
        let open = self.w64.folded && self.exec_all;
        let active = self.exec_active();
        let then_lbl = self.b.alloc_id();
        let merge_lbl = self.b.alloc_id();
        let head_lbl = self.b.current_label();
        let saved = (!open && self.can_propagate_dom_cache()).then(|| self.cache.clone());
        let saved_lane_bools = self.lane_bool_cache.clone();
        self.region_local_killed.clear();
        let idle = self.idle_vgprs(insts, plan);
        let skip_lbl = if self.lane_masks() || idle != effects::Vgprs::NONE { self.b.alloc_id() } else { merge_lbl };
        if !open {
            self.b.selection_merge_lanes(merge_lbl);
            self.b.branch_cond(active, then_lbl, skip_lbl);
            self.b.label(then_lbl);
            self.enter_dom_arm(saved.as_ref());
        }
        self.in_region = true;
        self.exec_all = true;
        let mut last_write = [None; 128];
        if let Some(steps) = masks {
            for &r in &plan.region {
                if let Some(c) = steps[r].dst {
                    for reg in Sgprs::pair(c, self.wave64).regs() {
                        last_write[reg] = Some(r);
                    }
                }
            }
        }
        let mut result = Ok(());
        let mut streams = Vec::new();
        let mut next = 0;
        for (slot, &r) in plan.region.iter().enumerate() {
            if r < next {
                continue;
            }
            if self.opts.target.nvk_blocks && insts[r].encoding == Encoding::Mubuf {
                if self.opts.nvk_resources() && self.opts.target.texel_windows && self.lane_gate.is_none()
                    && !self.cfg.uses_dynamic_vgprs && self.opts.variants.is_none() && !self.rq.is_active()
                    && !self.coherent && !self.w64_local_half
                    && insts[r].name().is_some_and(|n| n.contains("_format_"))
                {
                    let mut take = plan.region[slot..].iter().copied().peekable();
                    let end = (r..plan.end.min(r + 16)).find(|&k| {
                        if take.next_if_eq(&k).is_some() {
                            return false;
                        }
                        !matches!(insts[k].name(), Some("s_clause" | "s_waitcnt" | "s_nop" | "v_nop"))
                    }).unwrap_or(plan.end.min(r + 16));
                    self.nvk_drain_rows(&mut streams, &[]);
                    match self.texel_stream(&insts[r..end]) {
                        Ok(0) => {}
                        Ok(done) => {
                            next = r + done;
                            continue;
                        }
                        Err(e) => {
                            result = Err(e);
                            break;
                        }
                    }
                }
                let count = plan.region[slot..].iter().take(16).enumerate()
                    .take_while(|(i, k)| r + i == **k).count();
                let done = self.nvk_buffer_rows(&insts[r..r + count], Some(&mut streams));
                if done != 0 {
                    next = r + done;
                    continue;
                }
            }
            self.nvk_drain_rows(&mut streams, &insts[r..=r]);
            self.fused_grouping = true;
            if let Some(steps) = masks {
                let step = steps[r];
                let last = step.dst.is_some_and(|c| {
                    Sgprs::pair(c, self.wave64).regs().all(|reg| last_write[reg] == Some(r))
                });
                self.cur_lane_bool_mode = step.mode(self.wave64, last.then(|| &steps[plan.end - 1]));
            }
            result = self.lower_inst(&insts[r]);
            self.cur_lane_bool_mode = LaneBoolMode::FullBallot;
            self.fused_grouping = false;
            if result.is_err() {
                break;
            }
        }
        self.nvk_drain_rows(&mut streams, &[]);
        self.close_fused_group();
        self.in_region = false;
        self.exec_all = false;
        self.region_ballots.clear();
        let then_written = saved.is_some().then(|| self.pop_written_track());
        result?;
        if let Some(code) = self.region_unmapped.take() {
            return Err(SpirvError::Lowering(format!(
                "s{code} written inside a divergent region by an instruction that is not a lane mask"
            )));
        }
        let pending = std::mem::take(&mut self.region_pending);
        let killed = std::mem::take(&mut self.region_local_killed);
        let remask = !self.native_lane_predicates
            || pending.contains_key(&126)
            || pending.contains_key(&127);
        let bool_ty = self.b.ty_bool();
        let mut unique_preds: Vec<u32> = Vec::new();
        for &(pred_val, _, _, _) in pending.values() {
            if !unique_preds.contains(&pred_val) {
                unique_preds.push(pred_val);
            }
        }
        let tail_lbl = self.b.current_label();
        let region_masks = std::mem::take(&mut self.region_masks);
        if !open {
            self.b.branch(merge_lbl);
            let mut written = then_written;
            if skip_lbl != merge_lbl {
                self.b.label(skip_lbl);
                self.enter_dom_arm(saved.as_ref());
                self.drop_vgprs(idle);
                let off = self.b.const_bool(false);
                for &(code, _) in &region_masks {
                    self.write_mask(code, off);
                }
                self.b.branch(merge_lbl);
                if saved.is_some() {
                    let skipped = self.pop_written_track();
                    if let Some(w) = &mut written {
                        w.union_with(&skipped);
                    }
                }
            }
            self.b.label(merge_lbl);
            self.leave_dom(saved, written);
        }
        for (code, word) in region_masks {
            if word {
                let bit = self.read_mask(code);
                let (low, high) = self.mask_words(bit);
                self.write_sgpr(code, low);
                if self.wave64 {
                    self.write_sgpr(code.saturating_add(1), high);
                }
            }
        }
        self.lane_bool_cache = saved_lane_bools;
        for c in killed.into_iter().chain(pending.keys().copied()) {
            self.forget_lane_bool(c);
        }
        let skipped = self.b.const_bool(false);
        let skip_from = if skip_lbl == merge_lbl { head_lbl } else { skip_lbl };
        let merged: Vec<(u32, u32)> = unique_preds
            .iter()
            .map(|&pred_val| {
                (
                    pred_val,
                    if open { pred_val } else { self.b.phi(bool_ty, &[(pred_val, tail_lbl), (skipped, skip_from)]) },
                )
            })
            .collect();
        let any_coop_yield = self.w64.active()
            && !self.w64.folded
            && self.w64_yield_splits_blocks()
            && pending.values().any(|&(_, _, is_local, bool_only)| !bool_only && !is_local);
        if any_coop_yield {
            // Spill merged predicates into pooled `Function` vars so cooperative yields inside
            // `w64_ballot` never leave SSA values live across switch-case boundaries.
            let mut pred_spill: HashMap<u32, u32> = HashMap::new();
            for (idx, &(pred_val, phi_val)) in merged.iter().enumerate() {
                let var = self.alloc_region_coop_pred_var(idx);
                self.b.store(var, phi_val);
                pred_spill.insert(pred_val, var);
            }
            let u32_ty = self.b.ty_u32();
            let mut ballots: HashMap<(u32, bool), (u32, u32)> = HashMap::new();
            let mut coop_var_idx = 0usize;
            for (code, (pred_val, half, is_local, _)) in pending {
                let (lo_var, hi_var) = match ballots.get(&(pred_val, is_local)) {
                    Some(&vars) => vars,
                    None => {
                        let pred = self.b.load(bool_ty, pred_spill[&pred_val]);
                        let (lo, hi) = self.region_ballot(pred, is_local, remask);
                        let (lv, hv) = self.alloc_region_coop_var_pair(coop_var_idx);
                        coop_var_idx += 1;
                        self.b.store(lv, lo);
                        self.b.store(hv, hi);
                        ballots.insert((pred_val, is_local), (lv, hv));
                        (lv, hv)
                    }
                };
                let val = self.b.load(u32_ty, if half == 0 { lo_var } else { hi_var });
                self.write_sgpr(code, val);
            }
            return Ok(());
        }
        let mut ballots: HashMap<(u32, bool), (u32, u32)> = HashMap::new();
        let mut cache_after_writes: Vec<(u8, u32)> = Vec::new();
        let cache_eligible = masks.is_some();
        for (&code, &(pred_val, half, is_local, bool_only)) in &pending {
            let pred = merged
                .iter()
                .find(|&&(v, _)| v == pred_val)
                .map_or(skipped, |&(_, p)| p);
            if cache_eligible && half == 0 {
                let complete_pair = !self.wave64
                    || matches!(
                        pending.get(&code.saturating_add(1)),
                        Some(&(p2, 1, _, _)) if p2 == pred_val
                    );
                if complete_pair {
                    cache_after_writes.push((code, pred));
                }
            }
            if bool_only || self.w64.folded && self.half != Some(half) {
                continue;
            }
            let (lo, hi) = match ballots.get(&(pred_val, is_local)) {
                Some(&b) => b,
                None => {
                    let b = self.region_ballot(pred, is_local, remask);
                    ballots.insert((pred_val, is_local), b);
                    b
                }
            };
            self.writes_mask = true;
            self.write_sgpr(code, if half == 0 { lo } else { hi });
            self.writes_mask = false;
        }
        // Populate `lane_bool_cache` only after all scalar writes complete so writing the
        // high half of a wave64 pair does not immediately evict the pair's low-half entry.
        for (code, pred) in cache_after_writes {
            self.lane_bool_cache.insert(code, pred);
        }
        Ok(())
    }

    pub(crate) fn lower_inst(&mut self, inst: &Instruction) -> Result<(), SpirvError> {
        let name = inst.name().ok_or_else(|| SpirvError::UnsupportedOpcode {
            offset: inst.offset,
            opcode: format!("{:?}:{:#x}", inst.encoding, inst.opcode),
        })?;
        let _tally = super::op_tally::op(name);
        let fields = inst.fields(self.wave64);
        if !self.fused_group.is_empty() && self.fused_group_must_close(name, &fields) {
            self.close_fused_group();
        }
        if !self.pending_rfl.is_empty()
            && !super::wave64::w64_inst_allows_pending_rfl(name)
        {
            self.flush_pending_rfl();
        }
        self.at = inst.offset as u32;
        self.cursor = self.cursor.map(|_| inst.offset);
        self.valu_name = name;
        if !self.mirror.tags.moves.is_empty() {
            self.move_tags(inst);
        }
        self.code_space = self.code.reads(inst.offset);
        self.space = if self.harness.is_some() {
            super::task::Space::Memory
        } else {
            self.plan.space(inst.offset)
        };
        self.raw_reflections();
        self.sun_cone();
        if self.opts.child_fade && self.opts.stage == super::ShaderStage::Compute {
            super::tree_child::fade(self);
        }
        if self.opts.tree_fade && self.opts.stage == super::ShaderStage::Compute {
            super::tree::fade(self);
        }
        if self.rq_cb_commit_capture.is_some() {
            self.flush_pending_rfl();
            self.rq_capture_callback_commit(inst.offset);
        }
        let lowered = if let Some(orig_blk) = self.rq_cb_orig_block.or(self.rq_cur_block)
            && let Some(&al) = self.rq.attr_loads.get(&(orig_blk, inst.offset))
        {
            self.flush_pending_rfl();
            self.emit_rq_attr_load(&fields, al)
        } else {
            self.lower_fields(inst, name, &fields)
        };
        if lowered.is_ok() {
            self.rebuild_masks(inst.offset);
        }
        self.code_space = false;
        self.space = super::task::Space::Memory;
        if let Some(super::Probe::Compute(probe)) = self.opts.probe
            && matches!(probe.group, super::ProbeGroup::X(_))
            && self.harness.is_none()
            && self.opts.stage == ShaderStage::Compute
            && probe.after as usize == inst.offset
        {
            self.flush_pending_rfl();
            self.probe(&probe);
        }
        lowered
    }

    fn atomic_add(&mut self, ptr: u32, value: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let scope = self.b.const_u32(SCOPE_DEVICE);
        let order = self.b.const_u32(MEM_SEM_NONE);
        self.b.emit_res(OP_ATOMIC_I_ADD, u32_ty, &[ptr, scope, order, value])
    }

    fn probe(&mut self, probe: &super::ComputeProbe) {
        let u32_ty = self.b.ty_u32();
        let u64_ty = self.b.ty_u64();
        let bool_ty = self.b.ty_bool();
        let id = self.load_workgroup_id();
        let x = self.b.composite_extract(u32_ty, id, 0);
        let lane = self.load_local_invocation_index();
        let mine = match probe.group {
            super::ProbeGroup::X(group) => {
                let group = self.b.const_u32(group);
                self.b.emit_res(OP_I_EQUAL, bool_ty, &[x, group])
            }
            super::ProbeGroup::Each(_) | super::ProbeGroup::LiveX => {
                let zero = self.b.const_u32(0);
                let first = self.b.emit_res(OP_I_EQUAL, bool_ty, &[lane, zero]);
                let active = self.exec_active();
                self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[first, active])
            }
        };
        let (mine, live) = if matches!(probe.group, super::ProbeGroup::LiveX) {
            let address = [super::LIVE_PROBE_ADDRESS, super::LIVE_PROBE_ADDRESS + 1].map(|w| self.push_word(w));
            let zero = self.b.const_u32(0);
            let ring = self.pack_u64(address[0], address[1]);
            let null = self.b.const_u64(0);
            let armed = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[ring, null]);
            let limit = self.b.const_u32(super::LIVE_PROBE_GROUPS);
            let bounded = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[x, limit]);
            let y = self.b.composite_extract(u32_ty, id, 1);
            let z = self.b.composite_extract(u32_ty, id, 2);
            let yz = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[y, z]);
            let first_slice = self.b.emit_res(OP_I_EQUAL, bool_ty, &[yz, zero]);
            let selected = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[first_slice, bounded]);
            let armed = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[armed, selected]);
            (self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[armed, mine]), Some(ring))
        } else {
            (mine, None)
        };
        let mut values = Vec::new();
        if matches!(probe.group, super::ProbeGroup::X(_)) {
            values.push(lane);
        } else if live.is_some() {
            let dims = self.num_workgroups();
            values.extend((0..3).map(|i| self.b.composite_extract(u32_ty, dims, i)));
        }
        for reg in probe.regs.iter().flatten() {
            values.push(match *reg {
                super::ProbeReg::Scalar(code) => self.read_sgpr(code),
                super::ProbeReg::Vector(reg) => self.read_vgpr(reg),
            });
        }
        let hit = self.b.alloc_id();
        let on = self.b.alloc_id();
        self.b.selection_merge(on);
        self.b.branch_cond(mine, hit, on);
        self.b.label(hit);
        let stride_log = self.b.const_u32(6);
        let one = self.b.const_u32(1);
        let (slot, first) = match probe.group {
            super::ProbeGroup::X(_) => {
                let ring = self.b.const_u64(probe.ring);
                let count = self.title_word(ring);
                let seen = self.atomic_add(count, one);
                let kept = self.b.const_u32(super::PROBE_KEPT - 1);
                let slot = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[seen, kept]);
                (slot, self.b.const_u64(probe.ring + 16))
            }
            super::ProbeGroup::Each([width, height, _]) => {
                let y = self.b.composite_extract(u32_ty, id, 1);
                let z = self.b.composite_extract(u32_ty, id, 2);
                let height = self.b.const_u32(height);
                let plane = self.b.emit_res(OP_I_MUL, u32_ty, &[z, height]);
                let row = self.b.emit_res(OP_I_ADD, u32_ty, &[plane, y]);
                let width = self.b.const_u32(width);
                let row = self.b.emit_res(OP_I_MUL, u32_ty, &[row, width]);
                let slot = self.b.emit_res(OP_I_ADD, u32_ty, &[row, x]);
                (slot, self.b.const_u64(probe.ring))
            }
            super::ProbeGroup::LiveX => (x, live.unwrap()),
        };
        let shifted = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[slot, stride_log]);
        let offset = self.b.emit_res(OP_U_CONVERT, u64_ty, &[shifted]);
        let entry = self.b.emit_res(OP_I_ADD, u64_ty, &[first, offset]);
        let records = !matches!(probe.group, super::ProbeGroup::X(_));
        let done = if records {
            let visits = self.card_word(entry);
            let count = if live.is_some() {
                self.atomic_add(visits, one)
            } else {
                let count = self.b.load_aligned(u32_ty, visits, 4);
                let more = self.b.emit_res(OP_I_ADD, u32_ty, &[count, one]);
                self.b.store_aligned(visits, more, 4);
                count
            };
            let zero = self.b.const_u32(0);
            let first = self.b.emit_res(OP_I_EQUAL, bool_ty, &[count, zero]);
            let save = self.b.alloc_id();
            let done = self.b.alloc_id();
            self.b.selection_merge(done);
            self.b.branch_cond(first, save, done);
            self.b.label(save);
            Some(done)
        } else {
            None
        };
        for (k, v) in values.into_iter().enumerate() {
            let off = self.b.const_u64(4 * (k as u64 + u64::from(done.is_some())));
            let address = self.b.emit_res(OP_I_ADD, u64_ty, &[entry, off]);
            let to = if records { self.card_word(address) } else { self.title_word(address) };
            self.b.store_aligned(to, v, 4);
        }
        if let Some(done) = done {
            self.b.branch(done);
            self.b.label(done);
        }
        self.b.branch(on);
        self.b.label(on);
        self.invalidate_cache();
    }

    // s13 starts at zero and stops at 17 or 25. s15 is masked to one bit
    // and selects the pattern in each table. The first 17 (x, y) pairs
    // start at program offset 0x3288 and the extra eight at 0x3208.
    // The pinned program only contains offsets in -2..=2. Pack eight
    // signed nibbles per word so the search needs no code-buffer loads.
    fn s46_offset(&mut self, pc: usize) {
        let extra = pc >= 0x444;
        let y = matches!(pc, 0x408 | 0x44c);
        let (base, count) = if extra { (0x3208, 8) } else { (0x3288, 17) };
        let u = self.b.ty_u32();
        let flag = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let parity = self.read_sgpr(15);
        let even = self.b.emit_res(OP_I_EQUAL, flag, &[parity, zero]);
        // s18 receives x and s17 receives y. Read only the low four bits
        // of each little-endian i32 and sign-extend after selecting a tap.
        let mut word = |start: usize| {
            let pair = [0, 1].map(|p| {
                let mut packed = 0;
                for i in start..(start + 8).min(count) {
                    let at = base + (p * count + i) * 8 + usize::from(y) * 4;
                    packed |= u32::from(self.plan.program[at] & 15) << (4 * (i - start));
                }
                self.b.const_u32(packed)
            });
            self.b.select(u, even, pair[0], pair[1])
        };
        let lo = word(0);
        let rest = (!extra).then(|| (word(8), word(16)));
        let tap = self.read_sgpr(13);
        let (packed, index) = if let Some((hi, last)) = rest {
            let eight = self.b.const_u32(8);
            let sixteen = self.b.const_u32(16);
            let first = self.b.emit_res(OP_U_LESS_THAN, flag, &[tap, eight]);
            let end = self.b.emit_res(OP_I_EQUAL, flag, &[tap, sixteen]);
            let prefix = self.b.select(u, first, lo, hi);
            (self.b.select(u, end, last, prefix), tap)
        } else {
            let start = self.b.const_u32(17);
            (lo, self.b.emit_res(OP_I_SUB, u, &[tap, start]))
        };
        let mask = self.b.const_u32(7);
        let two = self.b.const_u32(2);
        let four = self.b.const_u32(4);
        let nibble = self.b.emit_res(OP_BITWISE_AND, u, &[index, mask]);
        let shift = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u, &[nibble, two]);
        let value = self.b.emit_res(OP_BITFIELD_S_EXTRACT, u, &[packed, shift, four]);
        self.write_sgpr(if y { 17 } else { 18 }, value);
    }

    fn classify_material(&mut self, dst: u8) {
        let table = match self.material_table {
            Some(table) => table,
            None => {
                let ty = self.b.ty_u32();
                let entries = [
                    0, 1, 4, 2, 64, 16, 128, 8, 0x1000, 0x200, 0x4000, 0x8000, 0x18000, 5, 0x8001, 0x18001,
                    3, 0x1001, 12, 44, 10, 0x422, 0x622, 0x240, 0x8040, 0x8200, 0x21000, 0x21010, 0x40000, 0x2020, 0, 0,
                ].map(|value| self.b.const_u32(value));
                let table = self.const_table(ty, &entries);
                self.material_table = Some(table);
                table
            }
        };
        let index = self.read_vgpr(11);
        let flags = self.table_entry(table, index);
        self.write_vgpr_raw(dst, flags);
    }

    fn reduce_material_quad(&mut self) {
        let u = self.b.ty_u32();
        let mask = self.read_vgpr(8);
        let present = self.read_vgpr(33);
        let eight = self.b.const_u32(8);
        let byte = self.b.const_u32(255);
        let flag = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u, &[present, eight]);
        let packed = self.b.emit_res(OP_BITWISE_OR, u, &[flag, mask]);
        let across = self.quad_op(OP_GROUP_NON_UNIFORM_QUAD_SWAP, packed, 0);
        let row = self.b.emit_res(OP_BITWISE_OR, u, &[packed, across]);
        let down = self.quad_op(OP_GROUP_NON_UNIFORM_QUAD_SWAP, row, 1);
        let quad = self.b.emit_res(OP_BITWISE_OR, u, &[row, down]);
        let row_mask = self.b.emit_res(OP_BITWISE_AND, u, &[row, byte]);
        let any = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u, &[quad, eight]);
        let bits = self.b.emit_res(OP_BITWISE_AND, u, &[quad, byte]);
        self.write_vgpr_raw(8, row_mask);
        self.write_vgpr_raw(33, any);
        self.write_vgpr_raw(68, bits);
    }

    fn coherent_access(&self, glc: bool, dlc_load: bool, uniform_access: bool) -> bool {
        glc || dlc_load || (self.resource_barrier_memory & MEM_SEM_UNIFORM_MEMORY != 0 && uniform_access)
    }

    fn with_coherent(
        &mut self,
        coherent: bool,
        lower: impl FnOnce(&mut Self) -> Result<(), SpirvError>,
    ) -> Result<(), SpirvError> {
        self.coherent = coherent;
        let r = lower(self);
        self.coherent = false;
        r
    }

    fn lower_fields(
        &mut self,
        inst: &Instruction,
        name: &'static str,
        fields: &Fields,
    ) -> Result<(), SpirvError> {
        if self.s45_material {
            match inst.offset {
                0x84 | 0x1a4 | 0x2fa0 | 0x2fc0 | 0x2fd0 => return Ok(()),
                0x88 => {
                    let xy = self.read_vgpr(3);
                    self.write_vgpr_raw(4, xy);
                    return Ok(());
                }
                0x1a8 => {
                    let empty = self.is_reg_mask_zero(106);
                    self.write_scc(empty);
                    return Ok(());
                }
                0x520 | 0xb50 if self.wave_halves => {
                    self.classify_material(if inst.offset == 0x520 { 4 } else { 25 });
                    return Ok(());
                }
                0x2fb8 => {
                    self.reduce_material_quad();
                    return Ok(());
                }
                _ => {}
            }
        }
        if self.s46_raymarch && self.code_space
            && matches!(inst.offset, 0x400 | 0x408 | 0x444 | 0x44c)
        {
            self.s46_offset(inst.offset);
            return Ok(());
        }
        if let Some(exposure) = self.s28_exposure {
            match inst.offset {
                0x140 | 0x148 => {
                    let start = if inst.offset == 0x140 { 0 } else { 3 };
                    for (i, &value) in exposure[start..start + 3].iter().enumerate() {
                        self.write_vgpr(13 + (start + i) as u8, value);
                    }
                    return Ok(());
                }
                0x4a8 | 0x4ac | 0x4b0 => return Ok(()),
                0x4bc => {
                    self.write_sgpr(28, exposure[6]);
                    return Ok(());
                }
                _ => {}
            }
        }
        match (&inst.encoding, fields) {
            (
                Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopc | Encoding::Sopk,
                Fields::Sop { dst, src, imm },
            ) => self.lower_salu(inst, name, *dst, src, *imm),
            (Encoding::Sopp, Fields::Sopp { imm }) => self.lower_sopp(inst, name, *imm),
            (
                Encoding::Smem,
                Fields::Smem {
                    data,
                    base,
                    offset,
                    soffset,
                    cache,
                },
            ) => {
                if let Some(Operand::Scalar { code, dwords }) = data
                    && let Some(words) = self.task.ids.words(inst.offset)
                        .or_else(|| self.task.meshlet.as_ref().and_then(|m| m.words(inst.offset)))
                {
                    for (k, value) in words.into_iter().take(usize::from(*dwords)).enumerate() {
                        self.write_sgpr(*code + k as u8, value);
                    }
                    return Ok(());
                }
                let coherent = self.coherent_access(
                    cache.glc,
                    false,
                    name.starts_with("s_buffer_load_") || name.starts_with("s_buffer_store_"),
                );
                let r = self.with_coherent(coherent, |ctx| ctx.lower_smem(inst, name, *data, *base, *offset, *soffset));
                if r.is_ok() && !self.in_region && !self.guarded_formats.is_empty() {
                    self.prepare_guarded_format(inst.offset);
                }
                r
            }
            (
                Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc | Encoding::Vop3 | Encoding::Vop3p,
                Fields::Valu(v),
            ) => {
                if name.starts_with("v_interp_") && self.harness.is_some() {
                    self.harness_interp(name, fields);
                    Ok(())
                } else if name.starts_with("v_interp_") {
                    self.lower_interp(inst, name, fields)
                } else {
                    let r = self.lower_valu(inst, name, v);
                    self.lane_gate = None;
                    r
                }
            }
            (Encoding::Vintrp, Fields::Vintrp { .. }) if self.harness.is_some() => {
                self.harness_interp(name, fields);
                Ok(())
            }
            (Encoding::Vintrp, Fields::Vintrp { .. }) => self.lower_interp(inst, name, fields),
            (Encoding::Ds, _) if self.s49_injection && matches!(inst.offset, 0x16b8 | 0x16c0 | 0x16c8) => {
                if inst.offset == 0x16b8 {
                    self.load_probe_record();
                }
                Ok(())
            }
            (
                Encoding::Ds,
                Fields::Ds {
                    dst,
                    addr,
                    data,
                    offset0,
                    offset1,
                    gds,
                },
            ) => self.lower_ds(inst, name, *dst, *addr, data, *offset0, *offset1, *gds),
            (
                Encoding::Mubuf | Encoding::Mtbuf,
                Fields::Buffer {
                    data,
                    addr,
                    rsrc,
                    soffset,
                    offset,
                    offen,
                    idxen,
                    format,
                    lds,
                    cache,
                    ..
                },
            ) => {
                let index = self.task.ids.transform.filter(|(site, _)| *site == inst.offset).map(|(_, value)| value)
                    .or_else(|| self.task.triangle.filter(|t| t.site == inst.offset).and_then(|t| t.value));
                if let (Some(value), Some(Operand::Vector { reg, .. })) = (index, *data)
                {
                    self.write_vgpr(reg, value);
                    return Ok(());
                }
                let load = name.starts_with("buffer_load_") || name.starts_with("tbuffer_load_");
                let coherent = self.coherent_access(
                    cache.glc,
                    cache.dlc && load,
                    load || name.starts_with("buffer_store_") || name.starts_with("tbuffer_store_"),
                );
                self.with_coherent(coherent, |ctx| {
                    ctx.lower_buffer(
                        inst, name, *data, *addr, *rsrc, *soffset, *offset, *offen, *idxen, *format, *lds,
                    )
                })
            }
            (Encoding::Mimg, Fields::Image { op, cache, .. }) => {
                let coherent = matches!(op, crate::gfx10::ImageOp::Load { .. } | crate::gfx10::ImageOp::Store { .. })
                    && (cache.glc || self.resource_barrier_memory & MEM_SEM_IMAGE_MEMORY != 0);
                self.with_coherent(coherent, |ctx| ctx.lower_image(inst, name, fields))
            }
            (
                Encoding::Flat | Encoding::Global | Encoding::Scratch,
                Fields::Flat {
                    dst,
                    addr,
                    data,
                    saddr,
                    offset,
                    lds,
                    cache,
                },
            ) => {
                let load = name.starts_with("global_load_") || name.starts_with("flat_load_");
                let coherent = self.coherent_access(
                    cache.glc,
                    cache.dlc && load,
                    load || name.starts_with("global_store_") || name.starts_with("flat_store_"),
                );
                self.with_coherent(coherent, |ctx| {
                    ctx.lower_flat(inst, name, *dst, *addr, *data, *saddr, *offset, *lds)
                })
            }
            (Encoding::Exp, Fields::Exp { target, src, .. }) if self.harness.is_some() => {
                self.harness_export(*target, *src);
                Ok(())
            }
            (
                Encoding::Exp,
                Fields::Exp {
                    target,
                    src,
                    compr,
                    done,
                    ..
                },
            ) => self.lower_exp(inst, *target, *src, *compr, *done),
            _ => Err(SpirvError::UnsupportedOpcode {
                offset: inst.offset,
                opcode: name.to_string(),
            }),
        }
    }

    pub(crate) fn init_mesh_outputs_uniform(&mut self) {
        if self.opts.stage != ShaderStage::Mesh
            || self.ngg()
            || self.mesh_outputs_set
            || self.harness.is_some()
        {
            return;
        }
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let c0 = self.b.const_u32(0);
        self.set_ngg_limits(None);
        let max_p = self.b.const_u32(self.max_primitives());
        self.mesh_vertex_block();
        let (indices, cull) = self.mesh_prim_vars();
        let elem = self.mesh_prim_index_type();
        let zero_elem = self.b.const_null(elem);
        let elem_ptr = self.b.ty_ptr(SC_OUTPUT, elem);
        let bool_ptr = self.b.ty_ptr(SC_OUTPUT, bool_ty);
        let yes = self.b.const_bool(true);
        let idx_var = self.b.local_var_init(u32_ty, c0);
        let lid_init = self.load_local_invocation_index();
        self.b.store(idx_var, lid_init);
        let wg_threads = self
            .opts
            .workgroup_size[0]
            .max(1)
            .saturating_mul(self.opts.workgroup_size[1].max(1))
            .saturating_mul(self.opts.workgroup_size[2].max(1));
        let step_t = self.b.const_u32(wg_threads.max(1));
        let i_hdr = self.b.alloc_id();
        let i_body = self.b.alloc_id();
        let i_cont = self.b.alloc_id();
        let i_merge = self.b.alloc_id();
        self.b.branch(i_hdr);
        self.b.label(i_hdr);
        let cur_i = self.b.load(u32_ty, idx_var);
        let in_b = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[cur_i, max_p]);
        self.b.loop_merge(i_merge, i_cont);
        self.b.branch_cond(in_b, i_body, i_merge);
        self.b.label(i_body);
        let p_idx = self.b.access_chain(elem_ptr, indices, &[cur_i]);
        self.b.store(p_idx, zero_elem);
        let p_cull = self.b.access_chain(bool_ptr, cull, &[cur_i]);
        self.b.store(p_cull, yes);
        self.b.branch(i_cont);
        self.b.label(i_cont);
        let next_i = self.b.emit_res(OP_I_ADD, u32_ty, &[cur_i, step_t]);
        self.b.store(idx_var, next_i);
        self.b.branch(i_hdr);
        self.b.label(i_merge);
        let wg = self.b.const_u32(SCOPE_WORKGROUP);
        let sem = self
            .b
            .const_u32(MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_WORKGROUP_MEMORY);
        self.b.emit(OP_CONTROL_BARRIER, &[wg, wg, sem]);
        self.invalidate_cache();
    }

    pub fn emit_mesh_set_outputs(&mut self) {
        if self.opts.stage != ShaderStage::Mesh
            || self.ngg()
            || (self.opts.target.uniform_mesh_outputs && self.mesh_outputs_set)
            || self.harness.is_some()
        {
            return;
        }
        let m0 = self.read_sgpr(124);
        let u32_ty = self.b.ty_u32();
        let mask12 = self.b.const_u32(0xFFF);
        let verts = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[m0, mask12]);
        let c12 = self.b.const_u32(12);
        let shifted = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[m0, c12]);
        let prims = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[shifted, mask12]);
        let max_v = self.b.const_u32(self.max_vertices());
        let max_p = self.b.const_u32(self.max_primitives());
        let verts_c = self.b.glsl(u32_ty, GLSL_U_MIN, &[verts, max_v]);
        let prims_c = self.b.glsl(u32_ty, GLSL_U_MIN, &[prims, max_p]);
        self.b.emit(OP_SET_MESH_OUTPUTS_EXT, &[verts_c, prims_c]);
        self.mesh_outputs_set = true;
    }

    fn vs_store_output(&mut self, loc: u32, half: bool, val: u32) {
        let key = loc as u8;
        let var = if let Some(&v) = self.vs_param_outputs.get(&key) {
            v
        } else {
            let vec4_ty = self.output_vec4(half);
            let v = self.location_output(vec4_ty, loc);
            self.vs_param_outputs.insert(key, v);
            v
        };
        self.emit_guarded(|ctx| ctx.b.store(var, val));
    }

    fn store_guarded(&mut self, stores: Vec<(u32, u32)>) {
        self.emit_guarded(|ctx| {
            for (ptr, value) in stores {
                ctx.b.store(ptr, value);
            }
        });
    }

    fn location_output(&mut self, ty: u32, loc: u32) -> u32 {
        let ptr_ty = self.b.ty_ptr(SC_OUTPUT, ty);
        let v = self.b.global_var(ptr_ty, SC_OUTPUT);
        self.b.decorate(v, DEC_LOCATION, &[loc]);
        self.b.add_interface_var(v);
        v
    }

    fn output_vec4(&mut self, half: bool) -> u32 {
        if half {
            let f16_ty = self.b.ty_f16();
            self.b.ty_vec(f16_ty, 4)
        } else {
            self.b.ty_vec4_f32()
        }
    }
    fn mesh_store_output(&mut self, loc: u32, per_primitive: bool, half: bool, val: u32) {
        let max = if per_primitive { self.max_primitives() } else { self.max_vertices() };
        let vec4_ty = self.output_vec4(half);
        let key = loc as u8;
        let var = if let Some(&v) = self.mesh_param_outputs.get(&key) {
            v
        } else {
            let arr_ty = self.b.ty_array(vec4_ty, max);
            let v = self.location_output(arr_ty, loc);
            if per_primitive {
                self.b.decorate(v, DEC_PER_PRIMITIVE_EXT, &[]);
            }
            self.mesh_param_outputs.insert(key, v);
            v
        };
        let idx = self.mesh_lane(max);
        if self.opts.target.native_lanes()
            && let Some(masks) = self.opts.pixel_reads.0
            && let Some(bit) = 1u64.checked_shl(loc)
            && masks.iter().any(|mask| mask & bit == 0)
        {
            let scalar = if half { self.b.ty_f16() } else { self.b.ty_f32() };
            let ptr_ty = self.b.ty_ptr(SC_OUTPUT, scalar);
            self.emit_guarded(|ctx| {
                for (component, mask) in masks.into_iter().enumerate() {
                    if mask & bit != 0 {
                        let c = ctx.b.const_u32(component as u32);
                        let ptr = ctx.b.access_chain(ptr_ty, var, &[idx, c]);
                        let value = ctx.b.composite_extract(scalar, val, component as u32);
                        ctx.b.store(ptr, value);
                    }
                }
            });
            return;
        }
        let ptr_ty = self.b.ty_ptr(SC_OUTPUT, vec4_ty);
        let ptr = self.b.access_chain(ptr_ty, var, &[idx]);
        self.emit_guarded(|ctx| ctx.b.store(ptr, val));
    }

    fn extract_exp_vec4(&mut self, src: [Option<Operand>; 4], compr: bool) -> u32 {
        let f32_ty = self.b.ty_f32();
        let vec2_ty = self.b.ty_vec2_f32();
        let vec4_ty = self.b.ty_vec4_f32();
        let zero_f = self.b.const_f32(0.0);

        if compr {
            let lo_u = src[0].or(src[1]).map(|o| self.read_op_u32(&o));
            let hi_u = src[2].or(src[3]).map(|o| self.read_op_u32(&o));
            let [[x, y], [z, w]] = [lo_u, hi_u].map(|half| match half {
                Some(u) => {
                    let pair = self.b.glsl(vec2_ty, GLSL_UNPACK_HALF_2X16, &[u]);
                    [0, 1].map(|c| self.b.composite_extract(f32_ty, pair, c))
                }
                None => [zero_f; 2],
            });
            self.b.composite_construct(vec4_ty, &[x, y, z, w])
        } else {
            let mut elems = [zero_f; 4];
            for (c, s) in src.iter().enumerate() {
                if let Some(op) = s {
                    let u = self.read_op_u32(op);
                    elems[c] = self.b.bitcast(f32_ty, u);
                }
            }
            self.b.composite_construct(vec4_ty, &elems)
        }
    }

    fn rect_corner(&mut self, position: u32) -> u32 {
        let (f32_ty, bool_ty) = (self.b.ty_f32(), self.b.ty_bool());
        let [x, y, z, w] = [0, 1, 2, 3].map(|c| self.b.composite_extract(f32_ty, position, c));
        let hidden = [x, y, z, w].map(|v| {
            let u32_ty = self.b.ty_u32();
            let bits = self.b.bitcast(u32_ty, v);
            self.nan_bits(bits)
        });
        let hidden = hidden.into_iter().reduce(|a, b| self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[a, b])).unwrap();
        let low = self.b.emit_res(OP_F_NEGATE, f32_ty, &[w]);
        let [x, y] = [x, y].map(|v| {
            let over = self.b.emit_res(OP_F_ORD_GREATER_THAN, bool_ty, &[v, w]);
            let v = self.b.select(f32_ty, over, w, v);
            let under = self.b.emit_res(OP_F_ORD_LESS_THAN, bool_ty, &[v, low]);
            self.b.select(f32_ty, under, low, v)
        });
        let (zero, behind) = (self.b.const_f32(0.0), self.b.const_f32(-1.0));
        let corner = [(x, zero), (y, zero), (z, zero), (w, behind)].map(|(v, away)| self.b.select(f32_ty, hidden, away, v));
        let vec4_ty = self.b.ty_vec4_f32();
        self.b.composite_construct(vec4_ty, &corner)
    }

    fn pixel_export(&mut self, src: [Option<Operand>; 4], compr: bool, nibble: u32, kind: u8) -> (u32, u32) {
        let u32_ty = self.b.ty_u32();
        let i32_ty = self.b.ty_i32();
        let f32_ty = self.b.ty_f32();
        let zero = self.b.const_u32(0);
        let mut raw = [zero; 4];
        if compr {
            let vec2_ty = self.b.ty_vec2_f32();
            for half in 0..2 {
                let Some(op) = src[2 * half].or(src[2 * half + 1]) else {
                    continue;
                };
                let word = self.read_op_u32(&op);
                let pair = match (kind, nibble) {
                    (0, 4) if let Some(pair) = self.held_pair(word) => pair,
                    (0, _) => {
                        let f = match nibble {
                            5 => GLSL_UNPACK_UNORM_2X16,
                            6 => GLSL_UNPACK_SNORM_2X16,
                            _ => GLSL_UNPACK_HALF_2X16,
                        };
                        let v = self.b.glsl(vec2_ty, f, &[word]);
                        let a = self.b.composite_extract(f32_ty, v, 0);
                        let b = self.b.composite_extract(f32_ty, v, 1);
                        [self.b.bitcast(u32_ty, a), self.b.bitcast(u32_ty, b)]
                    }
                    _ => {
                        let c0 = self.b.const_u32(0);
                        let c16 = self.b.const_u32(16);
                        let op = if nibble == 8 || kind == 2 { OP_BITFIELD_S_EXTRACT } else { OP_BITFIELD_U_EXTRACT };
                        [c0, c16].map(|at| self.b.emit_res(op, u32_ty, &[word, at, c16]))
                    }
                };
                raw[2 * half] = pair[0];
                raw[2 * half + 1] = pair[1];
            }
        } else {
            for (c, s) in src.iter().enumerate() {
                if let Some(op) = s {
                    raw[c] = self.read_op_u32(op);
                }
            }
        }
        match kind {
            1 => {
                let ty = self.b.ty_uvec4();
                (ty, self.b.composite_construct(ty, &raw))
            }
            _ => {
                let (ty, elem) = if kind == 2 { (self.b.ty_ivec4(), i32_ty) } else { (self.b.ty_vec4_f32(), f32_ty) };
                let elems = raw.map(|r| self.b.bitcast(elem, r));
                (ty, self.b.composite_construct(ty, &elems))
            }
        }
    }

    fn stream_lane(&mut self, lane: u32, limit: u32, write: impl FnOnce(&mut Self)) {
        let ty = self.b.ty_bool();
        let end = self.b.const_u32(limit);
        let valid = self.b.emit_res(OP_U_LESS_THAN, ty, &[lane, end]);
        self.if_then(valid, write);
    }

    fn if_then(&mut self, cond: u32, body: impl FnOnce(&mut Self)) {
        let then = self.b.alloc_id();
        let merge = self.b.alloc_id();
        self.b.selection_merge(merge);
        self.b.branch_cond(cond, then, merge);
        self.b.label(then);
        body(self);
        self.b.branch(merge);
        self.b.label(merge);
    }

    fn export_pixel(&mut self, covered: bool, store: impl FnOnce(&mut Self)) {
        if covered {
            store(self);
        } else {
            self.emit_guarded(store);
        }
    }

    fn lower_exp(
        &mut self,
        inst: &Instruction,
        target: u8,
        src: [Option<Operand>; 4],
        compr: bool,
        done: bool,
    ) -> Result<(), SpirvError> {
        if let Some((layout, group)) = self.mesh_stream {
            if target >= 32 && layout.slot(target).is_none() {
                return Ok(());
            }
            let lane = self.load_local_invocation_index();
            let limit = if target == 20 { layout.primitives } else { layout.lanes() };
            let value = match target {
                20 => match src[0] {
                    Some(op) => self.read_op_u32(&op),
                    None => return Ok(()),
                },
                12..=14 | 32..=63 => self.extract_exp_vec4(src, compr && !matches!(target, 13 | 14)),
                _ => return Ok(()),
            };
            self.emit_guarded(|ctx| {
                ctx.stream_lane(lane, limit, |ctx| {
                    if target == 20 {
                        return layout.store_packed(&mut ctx.b, group, lane, value);
                    }
                    let Some(ptr) = layout.pointer(&mut ctx.b, group, lane, target) else { return };
                    if matches!(target, 13 | 14) && src.iter().any(Option::is_none) {
                        let float = ctx.b.ty_f32();
                        let ty = ctx.b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, float);
                        for (c, op) in src.iter().enumerate() {
                            if op.is_some() {
                                let index = ctx.b.const_u32(c as u32);
                                let at = ctx.b.access_chain(ty, ptr, &[index]);
                                let component = ctx.b.composite_extract(float, value, c as u32);
                                ctx.b.store_aligned(at, component, 4);
                            }
                        }
                    } else {
                        ctx.b.store_aligned(ptr, value, 16);
                    }
                });
            });
            return Ok(());
        }
        let covered = self.opaque_exports || self.covered_exports.contains(&inst.offset);
        if self.opts.stage == ShaderStage::Pixel
            && done
            && self.cfg.modifies_exec
            && !covered
            && !(self.opts.no_hidden_pixels && self.exec_live)
            // KILL_ENABLE alone cannot prove coverage: a partial EXEC suppresses the color store.
            && (!self.exec_all || self.opts.db_shader_control == 0 || self.opts.db_shader_control & KILL_ENABLE != 0)
        {
            let active = self.exec_active();
            let bool_ty = self.b.ty_bool();
            let dead = self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[active]);
            self.demote_if(dead);
        }

        match (self.opts.stage, target) {
            (ShaderStage::Pixel, 0..=7) => {
                let dual = self.opts.ps_dual_source && target <= 1;
                let slot = if dual {
                    0
                } else if self.opts.ps_col_format != 0 && self.opts.ps_shader_mask != 0 {
                    export_slots(self.opts.ps_col_format, self.opts.ps_shader_mask)[target as usize]
                        .unwrap_or(target)
                } else {
                    target
                };
                let nibble = (self.opts.ps_col_format >> (4 * u32::from(target))) & 0xf;
                let kind = self.opts.ps_output_kinds[usize::from(slot & 7)];
                let (ty, val) = self.pixel_export(src, compr, nibble, kind);
                let index = if dual { target } else { 0 };
                let var = if let Some(&v) = self.ps_color_outputs.get(&(slot, index)) {
                    v
                } else {
                    let v = self.location_output(ty, u32::from(slot));
                    if dual {
                        self.b.decorate(v, DEC_INDEX, &[u32::from(index)]);
                    }
                    self.ps_color_outputs.insert((slot, index), v);
                    v
                };
                self.export_pixel(covered, |ctx| ctx.b.store(var, val));
            }
            (ShaderStage::Pixel, 8) => {
                let f32_ty = self.b.ty_f32();
                let i32_ty = self.b.ty_i32();
                if let Some(op) = src[0] {
                    let z_u = self.read_op_u32(&op);
                    let z_f = self.b.bitcast(f32_ty, z_u);
                    let var = if let Some(v) = self.ps_depth_out {
                        v
                    } else {
                        self.b.add_execution_mode(EXEC_MODE_DEPTH_REPLACING, &[]);
                        // DB_SHADER_CONTROL.CONSERVATIVE_Z_EXPORT constrains an actual Z export.
                        match (self.opts.db_shader_control >> 13) & 3 {
                            1 => self.b.add_execution_mode(EXEC_MODE_DEPTH_LESS, &[]),
                            2 => self.b.add_execution_mode(EXEC_MODE_DEPTH_GREATER, &[]),
                            _ => {}
                        }
                        let v = self.builtin_var(SC_OUTPUT, f32_ty, BUILTIN_FRAG_DEPTH);
                        self.ps_depth_out = Some(v);
                        v
                    };
                    self.export_pixel(covered, |ctx| ctx.b.store(var, z_f));
                }
                if let Some(op) = src[1] && self.opts.target.stencil_export {
                    let st_u = self.read_op_u32(&op);
                    let st_i = self.b.bitcast(i32_ty, st_u);
                    let var = if let Some(v) = self.ps_stencil_out {
                        v
                    } else {
                        self.b.add_capability(CAP_STENCIL_EXPORT_EXT);
                        self.b.add_extension("SPV_EXT_shader_stencil_export");
                        self.b.add_execution_mode(EXEC_MODE_STENCIL_REF_REPLACING_EXT, &[]);
                        let v = self.builtin_var(SC_OUTPUT, i32_ty, BUILTIN_FRAG_STENCIL_REF_EXT);
                        self.ps_stencil_out = Some(v);
                        v
                    };
                    self.export_pixel(covered, |ctx| ctx.b.store(var, st_i));
                }
                if let Some(op) = src[2] {
                    let sm_u = self.read_op_u32(&op);
                    let sm_i = self.b.bitcast(i32_ty, sm_u);
                    let var = if let Some(v) = self.ps_sample_mask_out {
                        v
                    } else {
                        let arr_ty = self.b.ty_array(i32_ty, 1);
                        let v = self.builtin_var(SC_OUTPUT, arr_ty, BUILTIN_SAMPLE_MASK);
                        self.ps_sample_mask_out = Some(v);
                        v
                    };
                    let ptr_ty = self.b.ty_ptr(SC_OUTPUT, i32_ty);
                    let c0 = self.b.const_u32(0);
                    let ptr = self.b.access_chain(ptr_ty, var, &[c0]);
                    self.export_pixel(covered, |ctx| ctx.b.store(ptr, sm_i));
                }
            }
            (_, 9) => {}
            (ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::Domain, 12) => {
                let val = self.extract_exp_vec4(src, compr);
                let val = if self.opts.fills_rect { self.rect_corner(val) } else { val };
                let var = if let Some(v) = self.vs_pos_out {
                    v
                } else {
                    let vec4_ty = self.b.ty_vec4_f32();
                    let v = self.builtin_var(SC_OUTPUT, vec4_ty, BUILTIN_POSITION);
                    self.vs_pos_out = Some(v);
                    v
                };
                self.emit_guarded(|ctx| ctx.b.store(var, val));
            }
            (ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::Domain, 13 | 14)
                if self.opts.vs_pos_format != 0 =>
            {
                let (clip, cull) = self.stage_distances()?.unwrap_or((0, 0));
                let f32_ty = self.b.ty_f32();
                let ptr_ty = self.b.ty_ptr(SC_OUTPUT, f32_ty);
                let first = if target == 13 { 0u32 } else { 4 };
                let mut stores = Vec::new();
                for (c, s) in src.iter().enumerate() {
                    let k = first + c as u32;
                    let Some(op) = s else { continue };
                    let Some((is_cull, at)) = distance_slot(k, clip, cull) else { continue };
                    let var = self.vs_distance_var(is_cull, if is_cull { cull } else { clip });
                    let u = self.read_op_u32(op);
                    let f = self.b.bitcast(f32_ty, u);
                    let a = self.b.const_u32(at);
                    let ptr = self.b.access_chain(ptr_ty, var, &[a]);
                    stores.push((ptr, f));
                }
                self.store_guarded(stores);
            }
            (ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::Domain, 13 | 14) => {
                let f32_ty = self.b.ty_f32();
                let var = if let Some(v) = self.vs_clip_out {
                    v
                } else {
                    self.b.add_capability(CAP_CLIP_DISTANCE);
                    let arr_ty = self.b.ty_array(f32_ty, 8);
                    let v = self.builtin_var(SC_OUTPUT, arr_ty, BUILTIN_CLIP_DISTANCE);
                    self.vs_clip_out = Some(v);
                    v
                };
                let base_idx = if target == 13 { 0u32 } else { 4u32 };
                let ptr_ty = self.b.ty_ptr(SC_OUTPUT, f32_ty);
                for (c, s) in src.iter().enumerate() {
                    if let Some(op) = s {
                        let u = self.read_op_u32(op);
                        let f = self.b.bitcast(f32_ty, u);
                        let idx_c = self.b.const_u32(base_idx + c as u32);
                        let ptr = self.b.access_chain(ptr_ty, var, &[idx_c]);
                        self.emit_guarded(|ctx| ctx.b.store(ptr, f));
                    }
                }
            }
            (ShaderStage::Vertex | ShaderStage::Geometry | ShaderStage::Domain | ShaderStage::Mesh, 32..=63) => {
                let places = param_places(self.opts, target - 32);
                if places.iter().any(|p| p.read) {
                    let val = self.extract_exp_vec4(src, compr);
                    let narrow = self.opts.target.storage_input_output16;
                    let mut halves = None;
                    for place in places.into_iter().filter(|p| p.read) {
                        let stored = match place.half {
                            None => val,
                            Some(high) => {
                                let (lows, highs) = *halves.get_or_insert_with(|| unpack_halves(&mut self.b, val, narrow));
                                if high { highs } else { lows }
                            }
                        };
                        let half = narrow && place.half.is_some();
                        if self.opts.stage == ShaderStage::Mesh {
                            self.mesh_store_output(place.location, place.per_primitive, half, stored);
                        } else {
                            self.vs_store_output(place.location, half, stored);
                        }
                    }
                }
            }
            (ShaderStage::Mesh, 12) => {
                let val = self.extract_exp_vec4(src, compr);
                let max_v = self.max_vertices();
                let var = self.mesh_vertex_block();
                let idx = self.mesh_lane(max_v);
                let c0 = self.b.const_u32(0);
                let vec4_ty = self.b.ty_vec4_f32();
                let ptr_ty = self.b.ty_ptr(SC_OUTPUT, vec4_ty);
                let ptr = self.b.access_chain(ptr_ty, var, &[idx, c0]);
                self.emit_guarded(|ctx| ctx.b.store(ptr, val));
            }
            (ShaderStage::Mesh, 13 | 14) => {
                let (clip, cull) = self.mesh_distances();
                if clip + cull > 0 {
                    let var = self.mesh_vertex_block();
                    let max_v = self.max_vertices();
                    let idx = self.mesh_lane(max_v);
                    let f32_ty = self.b.ty_f32();
                    let ptr_ty = self.b.ty_ptr(SC_OUTPUT, f32_ty);
                    let first = if target == 13 { 0u32 } else { 4 };
                    let mut stores = Vec::new();
                    for (c, s) in src.iter().enumerate() {
                        let k = first + c as u32;
                        let Some(op) = s else { continue };
                        let Some((is_cull, at)) = distance_slot(k, clip, cull) else { continue };
                        let member = 1 + u32::from(is_cull && clip > 0);
                        let u = self.read_op_u32(op);
                        let f = self.b.bitcast(f32_ty, u);
                        let m = self.b.const_u32(member);
                        let a = self.b.const_u32(at);
                        let ptr = self.b.access_chain(ptr_ty, var, &[idx, m, a]);
                        stores.push((ptr, f));
                    }
                    self.store_guarded(stores);
                }
            }
            (ShaderStage::Mesh, 20) => {
                if let Some(op) = src[0] {
                    let prim_word = self.read_op_u32(&op);
                    let max_p = self.max_primitives();
                    let u32_ty = self.b.ty_u32();
                    let bool_ty = self.b.ty_bool();
                    let mask9 = self.b.const_u32(0x1FF);
                    let c10 = self.b.const_u32(10);
                    let c20 = self.b.const_u32(20);
                    let i0 = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[prim_word, mask9]);
                    let s1 = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[prim_word, c10]);
                    let i1 = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[s1, mask9]);
                    let s2 = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[prim_word, c20]);
                    let i2 = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[s2, mask9]);
                    let idx = self.mesh_lane(max_p);
                    let (indices, cull) = self.mesh_prim_vars();
                    let elem = self.mesh_prim_index_type();
                    let value = match self.opts.mesh_topology {
                        MeshTopology::Triangles => self.b.composite_construct(elem, &[i0, i1, i2]),
                        MeshTopology::Lines => self.b.composite_construct(elem, &[i0, i1]),
                        MeshTopology::Points => i0,
                    };
                    let elem_ptr = self.b.ty_ptr(SC_OUTPUT, elem);
                    let at = self.b.access_chain(elem_ptr, indices, &[idx]);
                    let c31 = self.b.const_u32(31);
                    let cull_bit = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[prim_word, c31]);
                    let c0 = self.b.const_u32(0);
                    let is_culled = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[cull_bit, c0]);
                    let bool_ptr = self.b.ty_ptr(SC_OUTPUT, bool_ty);
                    let cull_at = self.b.access_chain(bool_ptr, cull, &[idx]);
                    self.emit_guarded(|ctx| {
                        ctx.b.store(at, value);
                        ctx.b.store(cull_at, is_culled);
                        ctx.store_mesh_draw(idx);
                    });
                }
            }
            _ => {}
        }

        Ok(())
    }
}

fn distance_slot(k: u32, clip: u32, cull: u32) -> Option<(bool, u32)> {
    if k < clip {
        Some((false, k))
    } else if k < clip + cull {
        Some((true, k - clip))
    } else {
        None
    }
}

pub(crate) struct ParamPlace {
    pub(crate) location: u32,
    pub(crate) per_primitive: bool,
    pub(crate) half: Option<bool>,
    pub(crate) read: bool,
}

fn pixel_link(opts: &ShaderOptions) -> Option<super::psin::Linked> {
    let producer = matches!(
        opts.stage,
        ShaderStage::Vertex | ShaderStage::Mesh | ShaderStage::Geometry | ShaderStage::Domain
    );
    (producer && super::psin::wants_link(&opts.ps_input_cntl, opts.ps_in_control, &opts.ps_input_splits))
        .then(|| super::psin::linked(&opts.ps_input_cntl, opts.ps_in_control, &opts.ps_input_splits))
}

pub(crate) fn param_places(opts: &ShaderOptions, param: u8) -> Vec<ParamPlace> {
    let link = pixel_link(opts);
    let whole = match &link {
        Some(l) if opts.stage == ShaderStage::Mesh => {
            let first_prim = (opts.vs_out_config >> 1 & 0x1f) as u8 + 1;
            let prim_exports = opts.vs_out_config >> 8 & 0x1f;
            if prim_exports > 0 && param >= first_prim {
                let k = u32::from(param - first_prim);
                (k < prim_exports.min(l.prims)).then_some((l.prim_at + k, true))
            } else {
                (u32::from(param) < l.prim_at).then_some((u32::from(param), false))
            }
        }
        Some(l) => (u32::from(param) < l.prim_at).then_some((u32::from(param), false)),
        None => Some((u32::from(param), false)),
    };
    let Some((location, per_primitive)) = whole else {
        return Vec::new();
    };
    let mut places = vec![(location, per_primitive, None)];
    if let Some(l) = link.as_ref().filter(|_| !per_primitive) {
        if let Some(&[lo, hi]) = l.halves.get(&param) {
            places.extend([(lo, false, Some(false)), (hi, false, Some(true))]);
        }
        places.extend(l.splits.iter().filter(|((p, _), _)| *p == param).map(|(_, &loc)| (loc, false, None)));
        for [lo, hi] in l.half_splits.iter().filter(|((p, _), _)| *p == param).map(|(_, locs)| locs) {
            places.extend([(*lo, false, Some(false)), (*hi, false, Some(true))]);
        }
    }
    places
        .into_iter()
        .map(|(location, per_primitive, half)| ParamPlace {
            location,
            per_primitive,
            half,
            read: opts.pixel_reads.0.is_none_or(|reads| reads.iter().any(|mask| mask.checked_shr(location).is_none_or(|bits| bits & 1 != 0))),
        })
        .collect()
}

pub(crate) fn written_locations(code: &[u8], opts: &ShaderOptions) -> Option<[u64; 4]> {
    let cfg = Cfg::build(code, opts.wave64, opts.vgprs).ok()?;
    let mut mask = 0u64;
    for inst in cfg.blocks.iter().flat_map(|b| &b.insts) {
        if inst.encoding != Encoding::Exp {
            continue;
        }
        if let Fields::Exp { target: target @ 32..=63, .. } = inst.fields(opts.wave64) {
            for place in param_places(opts, target - 32) {
                mask |= 1u64.checked_shl(place.location)?;
            }
        }
    }
    Some([mask; 4])
}

pub(super) fn unpack_halves(b: &mut Builder, val: u32, narrow: bool) -> (u32, u32) {
    if narrow {
        b.add_capability(CAP_STORAGE_INPUT_OUTPUT_16);
    }
    let f32_ty = b.ty_f32();
    let u32_ty = b.ty_u32();
    let f16_ty = b.ty_f16();
    let pair_ty = b.ty_vec(f16_ty, 2);
    let vec4_ty = b.ty_vec(f16_ty, 4);
    let mut lows = [0u32; 4];
    let mut highs = [0u32; 4];
    for c in 0..4 {
        let f = b.composite_extract(f32_ty, val, c as u32);
        let bits = b.bitcast(u32_ty, f);
        let pair = b.bitcast(pair_ty, bits);
        lows[c] = b.composite_extract(f16_ty, pair, 0);
        highs[c] = b.composite_extract(f16_ty, pair, 1);
    }
    let lo = b.composite_construct(vec4_ty, &lows);
    let hi = b.composite_construct(vec4_ty, &highs);
    if narrow {
        return (lo, hi);
    }
    let wide = b.ty_vec(f32_ty, 4);
    (b.emit_res(OP_F_CONVERT, wide, &[lo]), b.emit_res(OP_F_CONVERT, wide, &[hi]))
}

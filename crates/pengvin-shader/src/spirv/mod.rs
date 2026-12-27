mod masked_exits;
pub(crate) mod c2;
mod card_math;
mod exact_math;
pub use c2::{SUN_BIAS_WORD, SUN_INSET, sun_caster_program, sun_mask_program};
mod cells;
pub(crate) mod cfg;
pub use cfg::BarrierPaths;
mod addresses;
mod check;
mod exact;
mod execflow;
mod float_mode;
mod fp_clean;
mod fuse_waterfalls;
pub mod fsr4;
pub mod ftz_probe;
pub use float_mode::{FloatModeRoute, unsupported_float_mode};
pub(crate) mod facts;
mod mask_views;
mod mirror;
mod nvk;
mod offsets;
mod origins;
mod harness;
mod image;
mod image_indexed;
pub mod indexed_abi;
pub mod texel;
mod loop_cap;
pub use loop_cap::{LOOP_CAP_HEAD, LOOP_CAP_KEPT, LOOP_CAP_WORDS, LoopCap};
mod lower;
pub(crate) use lower::{first_user_sgpr, param_places};
pub(crate) mod raw_reflections;
pub(crate) mod sun_alpha;
pub(crate) mod tree;
pub(crate) mod tree_child;
pub use sun_alpha::sun_trace;
pub use raw_reflections::{FRAME_WORD as RAW_REFLECTION_FRAME, varies as raw_reflection_program};
pub use tree_child::{CHILD_CULL, CHILD_HASH, CHILD_PROBES, CHILD_SLOTS, child_cull};
pub use tree::{PACKED_PROBES, PACKED_SLOTS, TREE_CULL, TREE_FADE_WORD, tree_cull};
mod mem;
pub mod merged;
use mem::CARD_CHECK_SCALAR_LOAD;
pub(crate) use addresses::TITLE_HIGH_WORD;
pub(crate) use mem::{format_bytes, format_channels};
pub use mem::{
    CARD_CHECK_HEAD, CARD_CHECK_KEPT, CARD_CHECK_KINDS, CARD_CHECK_RECORD, CARD_FORMATS_GFX12,
    card_format_candidates, gfx11_buffer_format,
};
pub mod op_tally;
pub(crate) use crate::ir::ops;
use crate::ir::builder;
mod pcrel;
mod ps_coverage;
pub use ps_coverage::PixelPaths;
pub(crate) mod psin;
pub use psin::{PixelIo, pixel_io};
pub(crate) mod rayquery;
pub use rayquery::{RayRegs, RayWalk, rayquery_walks};
mod ray_nodes;
mod reduce;
mod resolve;
pub use resolve::resolves_hits;
pub mod rect_gs;
mod rounding;
mod rt_census;
pub use rt_census::{Lift, ProgramCensus, Site, Totals, Verdict, rt_census};
pub use rounding::{HalfRounding, follows as follows_half_rounding, rounds_by_mode};
pub(crate) mod roots;
pub use roots::{BINDINGS as ROOT_BINDINGS, Source as RootSource, MOST_CONSTANT_BYTES, PER_KIND as ROOTS_PER_KIND, Root, SET as ROOT_SET, SHIFTS as ROOT_SHIFTS, roots};
mod salu;
mod shape;
pub use shape::{SpirvShape, spirv_shape};
mod table_cbv;
pub(crate) use mem::gfx10_format_entry;
pub use table_cbv::{root_views, table_cbv_resources, table_views};
#[doc(hidden)]
pub use mirror::census as mirror_census;
mod target;
pub use target::{Addresses, DenormIndependence, Descriptors, LdsLimits, NvkFeatures, RayNodes, Target, Wave64, WholeWaves};
mod buffer_modes;
pub use buffer_modes::census as buffer_modes_census;
pub(crate) mod mesh_stream;
pub(crate) use mesh_stream::writes_memory;
pub use mesh_stream::{MeshStream, STREAM_ADDRESS, STREAM_BASE, STREAM_FIRST_GROUP, STREAM_INDEXED, STREAM_RECORD, STREAM_STEP};
mod task;
#[cfg(test)]
mod tests;
pub mod tsharp;
mod thread_masks;
mod turns;
mod valu;
pub(crate) mod wave64;
mod wave_plan;

use crate::ShaderError;
use crate::native::{HwStage, NativeProgram, StageIo};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderStage {
    Compute,
    Vertex,
    Pixel,
    Mesh,
    Amplification,
    Geometry,
    Hull,
    Domain,
}

impl From<HwStage> for ShaderStage {
    fn from(s: HwStage) -> Self {
        match s {
            HwStage::Cs => ShaderStage::Compute,
            HwStage::Vs | HwStage::Ls | HwStage::Es => ShaderStage::Vertex,
            HwStage::Ps => ShaderStage::Pixel,
            HwStage::Ms => ShaderStage::Mesh,
            HwStage::As => ShaderStage::Amplification,
            HwStage::Gs => ShaderStage::Geometry,
            HwStage::Hs => ShaderStage::Hull,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MeshTopology {
    Points,
    Lines,
    #[default]
    Triangles,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum HostGfx {
    #[default]
    Gfx10_3,
    Gfx11,
    Gfx12,
    Gfx10_1,
}

impl HostGfx {
    pub fn gfx10(self) -> bool {
        matches!(self, Self::Gfx10_1 | Self::Gfx10_3)
    }

    pub fn from_version(version: u32) -> Option<Self> {
        match version {
            0x0a01 => Some(Self::Gfx10_1),
            0x0a03 => Some(Self::Gfx10_3),
            0x0b00 | 0x0b05 | 0x0b07 => Some(Self::Gfx11),
            0x0c00 => Some(Self::Gfx12),
            _ => None,
        }
    }

    pub fn title_tsharp(self, mut t: [u32; 8]) -> [u32; 8] {
        if self != Self::Gfx12 {
            return t;
        }
        let base = t[1] >> 25 & 31;
        let last = t[3] >> 15 & 31;
        let moved = t[3] >> 12 & 7 | (base >> 4) << 3 | (last >> 4) << 4;
        t[1] = t[1] & !(31 << 25) | moved << 25;
        t[3] = t[3] & !(0xff << 12) | (base & 15) << 12 | (last & 15) << 16;
        t
    }

    pub fn host_tsharp(self, mut t: [u32; 8]) -> [u32; 8] {
        if self != Self::Gfx12 {
            return t;
        }
        let moved = t[1] >> 25 & 31;
        let base = t[3] >> 12 & 15 | (moved >> 3 & 1) << 4;
        let last = t[3] >> 16 & 15 | (moved >> 4 & 1) << 4;
        t[1] = t[1] & !(31 << 25) | base << 25;
        t[3] = t[3] & !(0xff << 12) | (moved & 7) << 12 | last << 15;
        t
    }
}

pub const DISPATCH_THREADS: u32 = 32;
pub const DISPATCH_TABLE: u32 = 32;

pub struct DispatchRow;

impl DispatchRow {
    pub const WORDS: usize = 16;
    pub const USERS: usize = 14;
    pub const COLUMNS: usize = 14;
    pub const LINES: usize = 15;
}

pub struct DispatchCell;

impl DispatchCell {
    pub const WORDS: usize = 2;
    pub const BYTES: u32 = 4 * Self::WORDS as u32;
    pub const LINE: u32 = 64 / Self::BYTES;
}

pub const QUAD_HIDDEN: u32 = 63;
pub const PIXEL_OFFSETS: u32 = 32;
pub const MESH_OFFSET: u32 = PIXEL_OFFSETS + 1;

#[derive(Clone, Copy, Debug, Hash)]
pub struct MeshOffset {
    first: usize,
    next: usize,
    pub bytes: u32,
}

impl MeshOffset {
    pub fn for_program(code: &[u8]) -> Option<Self> {
        let mut first = (0, 0);
        let mut next = (0, 0);
        for (i, pair) in code.as_chunks::<4>().0.windows(2).enumerate().rev() {
            let op = u32::from_le_bytes(pair[0]) >> 18;
            let load = u32::from_le_bytes(pair[1]);
            if !matches!(op, 0x3d08 | 0x3d09) || load & !0x1fc != 0xfa00_0000 {
                continue;
            }
            let bytes = load & 0x1fc;
            if !(80..320).contains(&bytes) {
                continue;
            }
            if bytes == 280 && first.1 != 0 {
                return Some(Self {
                    first: first.0,
                    next: if next.1 == first.1 + 4 { next.0 } else { usize::MAX },
                    bytes: first.1,
                });
            }
            next = first;
            first = (i * 4, bytes);
        }
        None
    }

    pub(crate) fn delta(self, site: usize, offset: i32) -> Option<u32> {
        let delta = if site == self.first { 0 } else if site == self.next { 4 } else { return None };
        (offset as u32 == self.bytes + delta).then_some(delta)
    }
}

#[derive(Clone, Copy, Debug, Hash)]
pub struct PixelOffsets {
    base: u32,
    pub word: u32,
}

impl PixelOffsets {
    fn load(first: u32, second: u32) -> Option<(u32, u32)> {
        let index = second >> 5 & 15;
        (matches!(first >> 18, 0x3d02 | 0x3d03) && second & !0x1e0 == 0xfa00_0000 && index != 0)
            .then_some((first & 63, index))
    }

    pub fn for_program(code: &[u8]) -> Option<Self> {
        if code.len() < 4096 {
            return None;
        }
        let mut loads = code
            .as_chunks::<4>()
            .0
            .windows(2)
            .filter_map(|pair| Self::load(u32::from_le_bytes(pair[0]), u32::from_le_bytes(pair[1])));
        let (base, first) = loads.next()?;
        let mut offsets = Self { base, word: first };
        let mut shift = 4;
        for (source, index) in loads {
            if source == base && offsets.slot(index).is_none() {
                offsets.word |= index << shift;
                shift += 4;
                if shift == 32 {
                    break;
                }
            }
        }
        Some(offsets)
    }

    fn slot(self, index: u32) -> Option<u32> {
        (0..8).find(|i| (self.word >> (4 * i)) & 15 == index)
    }

    pub(crate) fn shift(self, inst: &crate::gfx10::Instruction, offset: i32) -> Option<u32> {
        let &[first, second] = inst.words.as_slice() else { return None };
        let (base, index) = Self::load(first, second)?;
        if base != self.base || offset as u32 != index << 5 {
            return None;
        }
        self.slot(index).map(|i| 4 * i)
    }
}

pub const MESH_ROW_WORDS: std::ops::Range<usize> = 9..15;
mod mesh_abi;
pub use mesh_abi::{MESH_GROUPS, MESH_ROW_COUNT};
pub const MESH_SHAPE: u32 = 5;
pub const MESH_SHAPE_WORD: u32 = 32 - MESH_SHAPE;
pub const CULL_AHEAD: u32 = 1;
pub const CULL_BEHIND: u32 = 2;
pub const CULL_SMALL: u32 = 4;
pub const CULL_OUTSIDE: u32 = 8;
pub const MATERIAL_DRAW_COUNT: u32 = 6;
pub const MATERIAL_WORDS: std::ops::Range<usize> = 8..17;

pub const fn material_row(index: u32) -> std::ops::Range<usize> {
    let offset = (MATERIAL_WORDS.end - MATERIAL_WORDS.start) * index as usize;
    MATERIAL_WORDS.start + offset..MATERIAL_WORDS.end + offset
}

pub const fn mesh_row(index: u32) -> std::ops::Range<usize> {
    let offset = 8 * index as usize;
    MESH_ROW_WORDS.start + offset..MESH_ROW_WORDS.end + offset
}

pub const MESH_ROW_PREFIX: std::ops::Range<usize> = mesh_row(1).end..mesh_row(1).end + 2;
pub const MATERIAL_PREFIX: std::ops::Range<usize> = QUAD_HIDDEN as usize - 1..QUAD_HIDDEN as usize + 1;

const _: () = {
    assert!(material_row(MATERIAL_DRAW_COUNT - 1).end <= MATERIAL_PREFIX.start);
    assert!(MATERIAL_DRAW_COUNT > 0 && MATERIAL_DRAW_COUNT <= MESH_ROW_COUNT);
    assert!(mesh_row(1).start >= 17);
    assert!(MESH_ROW_PREFIX.end <= mesh_row(2).start);
    assert!(mesh_row(MESH_ROW_COUNT - 1).end <= QUAD_HIDDEN as usize);
};

/// The push-constant word that names which program of a merged compute program runs.
pub const VARIANT: u32 = 35;

/// The programs merged into one compute program: per console offset, the bit mask of the
/// programs an instruction belongs to. Unlisted instructions belong to all of them. Bit `n` is
/// the program that runs when push-constant word [`VARIANT`] holds `n`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Variants(pub std::sync::Arc<[(u32, u32)]>);

impl Variants {
    pub fn mask(&self, offset: usize) -> Option<u32> {
        let at = u32::try_from(offset).ok()?;
        self.0.binary_search_by_key(&at, |&(o, _)| o).ok().map(|k| self.0[k].1)
    }
}

pub const ORDER: u32 = 40;
pub const ORDER_WORDS: usize = 5;
pub const ORDER_WINDOW: u32 = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Order {
    Keys,
    Body,
}

pub const PROBE_REGS: usize = 12;
pub const PROBE_KEPT: u32 = 1 << 16;
pub const LIVE_PROBE_ADDRESS: u32 = 36;
pub const LIVE_PROBE_GROUPS: u32 = 65_532;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProbeReg {
    Scalar(u8),
    Vector(u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProbeGroup {
    X(u32),
    Each([u32; 3]),
    LiveX,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ComputeProbe {
    pub ring: u64,
    pub after: u32,
    pub group: ProbeGroup,
    pub regs: [Option<ProbeReg>; PROBE_REGS],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Probe {
    Compute(ComputeProbe),
}

pub fn read_by_pixel(producer: &mut ShaderOptions, cntl: &[u32], in_control: u32, vs_out_config: u32, splits: &[(u8, u8)]) {
    if psin::wants_link(cntl, in_control, splits) {
        producer.ps_input_cntl = cntl.to_vec();
        producer.ps_in_control = in_control;
        producer.vs_out_config = vs_out_config;
        producer.ps_input_splits = splits.to_vec();
    }
}

pub fn pixel_link_wanted(cntl: &[u32], in_control: u32, splits: &[(u8, u8)]) -> bool {
    psin::wants_link(cntl, in_control, splits)
}

pub fn pixel_splits(code: &[u8], cntl: &[u32], in_control: u32, opts: &ShaderOptions) -> Vec<(u8, u8)> {
    psin::splits_wanted(cfg::Cfg::build(code, opts.wave64, 0), cntl, in_control, opts)
}

pub fn checked_pixel_splits(
    code: &[u8],
    cntl: &[u32],
    in_control: u32,
    opts: &ShaderOptions,
) -> Result<Vec<(u8, u8)>, crate::ShaderError> {
    let inputs = crate::native::checked_interpolation(code, cntl, in_control, opts.wave64)?;
    if !psin::may_split(&inputs, opts.ps_input_addr) {
        return Ok(Vec::new());
    }
    let cfg = cfg::Cfg::from_decoded(inputs.instructions, code.len(), opts.wave64, 0);
    Ok(psin::splits_wanted(cfg, cntl, in_control, opts))
}

pub use psin::unlinked_reads;

pub fn pixel_reads(code: &[u8], opts: &ShaderOptions) -> Option<[u64; 4]> {
    psin::reads(code, opts).map(|(mask, _)| mask)
}

/// A location mask alone cannot distinguish flat reads from interpolated ones.
pub fn rect_interpolates_all(code: &[u8], opts: &ShaderOptions) -> bool {
    psin::reads(code, opts).is_some_and(|(_, interpolated_only)| interpolated_only)
}

pub fn written_outputs(code: &[u8], opts: &ShaderOptions) -> Option<[u64; 4]> {
    lower::written_locations(code, opts)
}

pub fn graph_refusals() -> (u64, String) {
    crate::ir::graph::refusals()
}

pub fn stores(code: &[u8]) -> bool {
    crate::gfx10::decode(code).map_or(true, |insts| insts.iter().any(mesh_stream::writes_memory))
}

pub fn program_id(code: &[u8]) -> u32 {
    code.iter().fold(0x811c_9dc5u32, |h, &b| (h ^ u32::from(b)).wrapping_mul(0x0100_0193))
}
pub const AMPLIFICATION_TABLE: u32 = task::TABLE_DWORD;

#[derive(Debug, Clone, Copy, Default)]
pub struct HashedVertexExtents(pub bool);

impl std::hash::Hash for HashedVertexExtents {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        if self.0 {
            state.write(b"pengvin-ia-exact-byte-extents-v1");
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HashedPixelReads(pub Option<[u64; 4]>);

impl std::hash::Hash for HashedPixelReads {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        if let Some(reads) = self.0 {
            if reads == [reads[0]; 4] {
                state.write(b"pengvin-pixel-reads-v1");
                state.write(&reads[0].to_le_bytes());
            } else {
                state.write(b"pengvin-pixel-channels-v1");
                for mask in reads {
                    state.write(&mask.to_le_bytes());
                }
            }
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HashedTableCbvs(pub Vec<crate::native::UsedResource>);

impl std::ops::Deref for HashedTableCbvs {
    type Target = Vec<crate::native::UsedResource>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for HashedTableCbvs {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl From<Vec<crate::native::UsedResource>> for HashedTableCbvs {
    fn from(v: Vec<crate::native::UsedResource>) -> Self {
        Self(v)
    }
}

impl std::hash::Hash for HashedTableCbvs {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        if !self.0.is_empty() {
            state.write(b"pengvin-table-cbv-v1");
            self.0.hash(state);
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct StageInputs {
    pub wave64: bool,
    pub vgprs: u16,
    pub float_mode: u8,
    pub user_sgprs: u8,
    pub lds_bytes: u32,
    pub threads: [u32; 3],
    pub mesh_limits: [u32; 2],
    pub compute_rsrc2: u32,
    pub ps_input_addr: u32,
    pub ps_in_control: u32,
    pub ps_col_format: u32,
    pub ps_shader_mask: u32,
    pub ps_z_format: u32,
    pub db_shader_control: u32,
    pub vs_pos_format: u32,
    pub vs_clip_cntl: u32,
    pub user_sgpr_base: u8,
    pub vertex_buffer_extents: bool,
    pub ps_output_kinds: [u8; 8],
    pub ps_normalized: u8,
    pub ps_unused_channels: u32,
    pub ngg_es_verts: u32,
    pub payload_bytes: u32,
    pub mesh_topology: MeshTopology,
    pub mesh_statistics: bool,
    pub mesh_rows: bool,
    pub mesh_table: bool,
    pub row_param: Option<u8>,
    pub mesh_draws: bool,
    pub ps_input_cntl: Vec<u32>,
    pub ps_input_splits: Vec<(u8, u8)>,
    pub vs_out_config: u32,
    pub dispatch_threads: bool,
    pub ps_per_sample: bool,
    pub ps_dual_source: bool,
    pub no_hidden_pixels: bool,
    pub table_cbvs: Vec<crate::native::UsedResource>,
    pub table_views: Vec<crate::native::UsedResource>,
    pub pixel_offsets: Option<PixelOffsets>,
    pub mesh_offset: Option<MeshOffset>,
    pub raw_reflections: bool,
    pub mip_bias: i16,
}

impl StageInputs {
    pub fn for_pipeline<C>(program: &NativeProgram<C>) -> Self {
        let mut input = Self {
            user_sgprs: 30,
            threads: [1; 3],
            table_cbvs: table_cbv_resources(&program.used),
            ..Self::default()
        };
        if let StageIo::Ms(mesh) = &program.io {
            input.ngg_es_verts = mesh.threads;
        }
        input.read(program)
    }

    fn read<C>(mut self, program: &NativeProgram<C>) -> Self {
        self.wave64 = program.wave64;
        self.vgprs = program.vgprs;
        self.float_mode = program.float_mode;
        let compute = match &program.io {
            StageIo::Cs(cs) => Some(cs),
            StageIo::As(task) => {
                self.payload_bytes = task.payload_bytes;
                Some(&task.cs)
            }
            StageIo::Ps { input_addr, db_shader_control, cb_shader_mask, per_sample, formats, .. } => {
                self.ps_input_addr = *input_addr;
                self.db_shader_control = *db_shader_control;
                self.ps_per_sample = *per_sample;
                if let Some(f) = formats {
                    self.ps_col_format = f.col;
                    self.ps_z_format = f.z;
                    // With the formats, the mask routes compacted exports (`export_slots`): export
                    // k to the k-th enabled target. Without them each export keeps its own target.
                    self.ps_shader_mask = *cb_shader_mask;
                }
                None
            }
            StageIo::Ms(ms) => {
                self.threads = [ms.threads, 1, 1];
                self.lds_bytes = ms.lds_bytes;
                self.mesh_limits = [ms.max_vertices, ms.max_primitives];
                self.vs_clip_cntl = ms.clip_cntl;
                None
            }
            StageIo::Vs { .. } | StageIo::None => None,
        };
        if let Some(cs) = compute {
            self.threads = cs.threads;
            self.lds_bytes = cs.lds_bytes();
            self.user_sgprs = cs.user_sgprs();
            self.compute_rsrc2 = cs.rsrc2;
        }
        self
    }

    pub fn into_options(self, stage: HwStage) -> ShaderOptions {
        ShaderOptions {
            stage: stage.into(),
            wave64: self.wave64,
            vgprs: self.vgprs,
            float_mode: self.float_mode,
            workgroup_size: self.threads.map(|n| n.max(1)),
            lds_bytes: self.lds_bytes,
            user_sgpr_count: self.user_sgprs.min(32),
            compute_rsrc2: self.compute_rsrc2,
            ps_input_addr: self.ps_input_addr,
            ps_in_control: self.ps_in_control,
            ps_col_format: self.ps_col_format,
            ps_shader_mask: self.ps_shader_mask,
            ps_z_format: self.ps_z_format,
            db_shader_control: self.db_shader_control,
            ps_per_sample: self.ps_per_sample,
            ps_dual_source: self.ps_dual_source,
            no_hidden_pixels: self.no_hidden_pixels,
            vs_clip_cntl: self.vs_clip_cntl,
            vs_pos_format: self.vs_pos_format,
            mesh_max_vertices: self.mesh_limits[0].clamp(1, 256),
            mesh_max_primitives: self.mesh_limits[1].clamp(1, 256),
            user_sgpr_base: u32::from(self.user_sgpr_base),
            vertex_buffer_extents: HashedVertexExtents(self.vertex_buffer_extents),
            ps_output_kinds: self.ps_output_kinds,
            ps_normalized: self.ps_normalized,
            ps_unused_channels: self.ps_unused_channels,
            material_word: None,
            ngg_es_verts: self.ngg_es_verts,
            payload_bytes: self.payload_bytes,
            dispatch_threads: self.dispatch_threads,
            ps_input_cntl: self.ps_input_cntl,
            ps_input_splits: self.ps_input_splits,
            vs_out_config: self.vs_out_config,
            mesh_statistics: self.mesh_statistics,
            mesh_rows: self.mesh_rows,
            mesh_table: self.mesh_table,
            row_param: self.row_param,
            mesh_draws: self.mesh_draws,
            mesh_topology: self.mesh_topology,
            table_cbvs: self.table_cbvs.into(),
            table_views: self.table_views,
            pixel_offsets: self.pixel_offsets,
            mesh_offset: self.mesh_offset,
            raw_reflections: self.raw_reflections,
            ..ShaderOptions::default()
        }
    }
}

/// Rows of [`ShaderOptions::rq_living_tops`], a power of two.
pub const LIVING_TOPS: u32 = 256;

#[derive(Debug, Clone)]
pub struct ShaderOptions {
    /// Resolve the third sun cascade through its own depth descriptor.
    pub separate_sun_depth: bool,
    /// Match caster overlap and receiver bias on the extended fourth sun cascade.
    pub long_sun_depth: bool,
    /// Blend the packed tree billboard at its near edge when mesh range is extended.
    pub tree_fade: bool,
    pub child_fade: bool,
    /// Alpha-test the leaves the sun shadow rays meet, as the PS5 Pro does (`sun_alpha`).
    pub sun_alpha: bool,
    /// That test reads the texture at its full size, not at the size of the sun's cone. For shadows nothing blurs, where
    /// the cone's many rays make the softness.
    pub sun_alpha_full: bool,
    pub raw_reflections: bool,
    pub order: Option<Order>,
    pub stage: ShaderStage,
    pub target: Target,
    pub wave64: bool,
    pub vgprs: u16,
    pub workgroup_size: [u32; 3],
    pub lds_bytes: u32,
    pub scratch_bytes: u32,
    pub user_sgpr_count: u8,
    pub user_sgpr_base: u32,
    pub ps_output_kinds: [u8; 8],
    pub ps_normalized: u8,
    pub ps_unused_channels: u32,
    pub material_word: Option<crate::lane::MaterialValue>,
    pub compute_rsrc2: u32,
    pub ps_input_addr: u32,
    pub ps_in_control: u32,
    pub ps_input_cntl: Vec<u32>,
    pub ps_input_splits: Vec<(u8, u8)>,
    pub vs_out_config: u32,
    pub ps_col_format: u32,
    pub ps_shader_mask: u32,
    pub ps_z_format: u32,
    pub db_shader_control: u32,
    pub ps_baryc_cntl: u32,
    pub ps_per_sample: bool,
    /// The pipeline blends with a second source (D3D12 `SRC1_*` factors): export 1 is that source,
    /// declared at Location 0 Index 1 as Vulkan dual-source blending reads it, not at Location 1.
    pub ps_dual_source: bool,
    /// The draw's quad mask hides no pixel, so a pixel stage need not look for one.
    pub no_hidden_pixels: bool,
    pub fills_rect: bool,
    pub vs_clip_cntl: u32,
    pub vs_pos_format: u32,
    pub mesh_max_vertices: u32,
    pub mesh_max_primitives: u32,
    pub mesh_topology: MeshTopology,
    pub mesh_statistics: bool,
    pub mesh_rows: bool,
    pub mesh_table: bool,
    pub row_param: Option<u8>,
    pub mesh_draws: bool,
    pub dispatch_rows: bool,
    pub ngg_es_verts: u32,
    pub payload_bytes: u32,
    pub dispatch_threads: bool,
    pub float_mode: u8,
    pub entry_point: String,
    pub strip_custom_ext_for_validation: bool,
    pub harness: Option<crate::harness::Mode>,
    pub probe: Option<Probe>,
    /// Console buffer formats (bit `n`: `GFX10_FORMAT` n) whose typed loads, then stores, the card does itself, by index alone on GFX12 or GFX11 with `gfx11_native_buffers`;
    /// 0: none, every such access is translated in full.
    pub card_formats: [u128; 2],
    /// Every buffer access translated in full on a GFX12 host too, none on the card's own buffer
    /// instructions (`native_buffers`): the reference the card tests hold those instructions to.
    pub full_buffers: bool,
    pub gfx115_buffers: bool,
    pub card_missed: Option<u64>,
    pub card_range: Option<(u32, u32)>,
    pub card_check: Option<u64>,
    pub card_check_program: u32,
    pub card_check_takes: bool,
    pub vertex_buffer_extents: HashedVertexExtents,
    pub table_cbvs: HashedTableCbvs,
    pub table_views: Vec<crate::native::UsedResource>,
    /// `Some(0)` forces translated ray queries down the miss path without reading a TLAS or counter.
    pub rq_null_tlas_counter: Option<u64>,
    /// A ray-tracing part's switch: the word's address and the part's bit. While the bit is set, this
    /// program's ray queries see no TLAS, so its rays miss; the host flips it live, with no new build.
    pub rq_part_off: Option<(u64, u32)>,
    /// Where the host lists the [`LIVING_TOPS`] top-level structures that live, for structures outside the title's memory: its
    /// address of one then holds the structure's address and row in the list, and rays miss where the two differ.
    pub rq_living_tops: Option<u64>,
    pub loop_cap: Option<LoopCap>,
    /// Opt-in fast lighting: set compile-time `FORCE_OPAQUE` on ray queries so the driver folds out
    /// candidate alpha-test callbacks and non-opaque traversal branches.
    pub rq_force_opaque: bool,
    /// Opt-in fast lighting: optional maximum ray distance (f32 bits) clamped at ray query init
    /// while preserving original tmax on miss so distant sky/environment fallbacks trigger cleanly.
    pub rq_tmax_cap: Option<u32>,
    /// Opt-in fast lighting: select the lower-cost final gather shader variant (2 probes, 1-tap bent
    /// normal, single-mip rough probe reflection).
    pub fast_lighting_gather: bool,
    /// Opt-in fast lighting: select the lower-cost reflection ray-binning variant (64 m primary cap,
    /// skip far-TLAS continuation walk, cap alpha-test retries and Walk 7 range).
    pub fast_lighting_ray_binning: bool,
    /// Set when the code is several compute programs merged into one.
    pub variants: Option<Variants>,
    pub pixel_offsets: Option<PixelOffsets>,
    pub mesh_offset: Option<MeshOffset>,
    pub pixel_reads: HashedPixelReads,
}

impl std::hash::Hash for ShaderOptions {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let Self {
            stage,
            target,
            wave64,
            vgprs,
            workgroup_size,
            lds_bytes,
            scratch_bytes,
            user_sgpr_count,
            user_sgpr_base,
            ps_output_kinds,
            ps_normalized,
            ps_unused_channels,
            material_word,
            compute_rsrc2,
            ps_input_addr,
            ps_in_control,
            ps_input_cntl,
            ps_input_splits,
            vs_out_config,
            ps_col_format,
            ps_shader_mask,
            ps_z_format,
            db_shader_control,
            ps_baryc_cntl,
            ps_per_sample,
            ps_dual_source,
            no_hidden_pixels,
            fills_rect,
            vs_clip_cntl,
            vs_pos_format,
            mesh_max_vertices,
            mesh_max_primitives,
            mesh_topology,
            mesh_statistics,
            mesh_rows,
            mesh_table,
            row_param,
            mesh_draws,
            dispatch_rows,
            ngg_es_verts,
            payload_bytes,
            dispatch_threads,
            float_mode,
            entry_point,
            strip_custom_ext_for_validation,
            harness,
            probe,
            card_formats,
            full_buffers,
            gfx115_buffers,
            card_missed,
            card_range,
            card_check,
            card_check_program,
            card_check_takes,
            vertex_buffer_extents,
            table_cbvs,
            table_views,
            rq_null_tlas_counter,
            rq_part_off,
            rq_living_tops,
            loop_cap,
            rq_force_opaque,
            rq_tmax_cap,
            fast_lighting_gather,
            fast_lighting_ray_binning,
            variants,
            pixel_offsets,
            mesh_offset,
            pixel_reads,
            separate_sun_depth,
            long_sun_depth,
            tree_fade,
            child_fade,
            sun_alpha,
            sun_alpha_full,
            raw_reflections,
            order,
        } = self;
        if let Some(order) = order {
            state.write(b"pengvin-lane-order-v2");
            std::hash::Hash::hash(order, state);
        }
        if let Some(offsets) = pixel_offsets {
            state.write(b"pengvin-pixel-offsets-v1");
            std::hash::Hash::hash(offsets, state);
        }
        if let Some(offset) = mesh_offset {
            state.write(b"pengvin-mesh-offset-v1");
            std::hash::Hash::hash(offset, state);
        }
        if *raw_reflections {
            state.write(b"raw-reflections-v1");
        }
        if *sun_alpha {
            state.write(b"sun-alpha-v1");
        }
        if *sun_alpha_full {
            state.write(b"sun-alpha-full-v1");
        }
        if *child_fade {
            state.write(b"tree-linked-child-endpoints-v2");
        }
        if *tree_fade {
            state.write(b"tree-billboard-handoff-v9");
            state.write_u32(PACKED_SLOTS);
            state.write_u32(PACKED_PROBES);
        }
        if *long_sun_depth {
            state.write(b"sun-c3-handoff-v5");
        }
        if *separate_sun_depth {
            state.write(b"sun-depth-8192-v3");
        }
        let Target {
            gfx,
            nir: _,
            recode: _,
            card_formats: _,
            descriptors: _,
            addresses: _,
            wave64: _,
            ray_nodes: _,
            compute_derivative_groups,
            pack_half_not_rtz,
            native_mix_f16,
            storage_input_output16,
            rounds_halves_toward_zero,
            fragment_barycentric,
            gfx11_native_buffers,
            gfx11_mix_flushes_denormals,
            stencil_export: _,
            lds_limits: _,
            mesh_via_compute,
            rdna1_compact_streams: _,
            rdna1_box_unroll: _,
            rdna1_box_keys: _,
            uniform_mesh_outputs: _,
            guarded_lane_shuffle: _,
            widen_rcp_f16: _,
            nvidia_shapes: _,
            nvidia_sm: _,
            nvidia_tuning: _,
            shared_loads: _,
            compute_ssa: _,
            nvk_ir: _,
            nvk_constants: _,
            nvk_blocks: _,
            nvk_vectors: _,
            nvk_texel_slots: _,
            nvk_features: _,
            texel_windows: _,
            card_windows: _,
            joined_images: _,
            card_cells: _,
            flat_images: _,
            short_stores: _,
            lane_textures: _,
            turns: _,
            log2: _,
            flushes_f32_denormals: _,
            keeps_f32_denormals: _,
            denorm_independence: _,
            partial_hw_f32_flush: _,
            keeps_nan_payloads: _,
            split_utof: _,
            f2i_sat: _,
            rtz_f32: _,
            abs_as_select: _,
            constant_phi_as_select: _,
            view_facts: _,
            root_buffers: _,
            half_by_bit: _,
            pixels,
            fold_waves: _,
            card_math: _,
            quad_mask_word,
            ray_traversal_primitive_culling: _,
            fast_shaders,
            automatic_shaders,
            lane_flow: _,
            lane_ir: _,
            whole_waves,
            lone_lanes: _,
            image_handles: _,
            ray_lanes: _,
            ray_triangles,
        } = target;
        if *mesh_via_compute
            && (*stage == ShaderStage::Mesh
                || *stage == ShaderStage::Pixel && (!target.nvk_ir || psin::primitive_count(*ps_in_control) != 0))
        {
            state.write(b"mesh-stream-v2");
        }
        if *stage == ShaderStage::Mesh && pixel_reads.0.is_some() && target.compact_mesh_streams() {
            state.write(b"pengvin-compact-mesh-stream-v1");
        }
        std::hash::Hash::hash(stage, state);
        std::hash::Hash::hash(compute_derivative_groups, state);
        std::hash::Hash::hash(wave64, state);
        std::hash::Hash::hash(vgprs, state);
        std::hash::Hash::hash(workgroup_size, state);
        std::hash::Hash::hash(lds_bytes, state);
        std::hash::Hash::hash(scratch_bytes, state);
        std::hash::Hash::hash(user_sgpr_count, state);
        std::hash::Hash::hash(user_sgpr_base, state);
        std::hash::Hash::hash(ps_output_kinds, state);
        if let Some(value) = material_word {
            state.write(b"pengvin-material-word-v2");
            std::hash::Hash::hash(value, state);
        }
        if *ps_unused_channels != 0 {
            state.write(b"pengvin-ps-unused-v1");
            state.write_u32(*ps_unused_channels);
        }
        if target.lane_ir && *ps_normalized != 0 {
            state.write(b"pengvin-ps-normalized-v1");
            state.write_u8(*ps_normalized);
        }
        std::hash::Hash::hash(compute_rsrc2, state);
        std::hash::Hash::hash(ps_input_addr, state);
        std::hash::Hash::hash(ps_in_control, state);
        std::hash::Hash::hash(ps_input_cntl, state);
        std::hash::Hash::hash(ps_input_splits, state);
        std::hash::Hash::hash(vs_out_config, state);
        std::hash::Hash::hash(ps_col_format, state);
        std::hash::Hash::hash(ps_shader_mask, state);
        std::hash::Hash::hash(ps_z_format, state);
        std::hash::Hash::hash(db_shader_control, state);
        // The slot of the quad-mask variant's flag (deleted by #1795 D35), so that every key on a host
        // that sets the mask on the card is the one its unmasked translation had.
        std::hash::Hash::hash(&false, state);
        std::hash::Hash::hash(ps_baryc_cntl, state);
        std::hash::Hash::hash(ps_per_sample, state);
        std::hash::Hash::hash(vs_clip_cntl, state);
        std::hash::Hash::hash(vs_pos_format, state);
        std::hash::Hash::hash(mesh_max_vertices, state);
        std::hash::Hash::hash(mesh_max_primitives, state);
        std::hash::Hash::hash(mesh_topology, state);
        if *mesh_rows {
            state.write(b"pengvin-mesh-grid-v2");
        }
        if *mesh_table {
            state.write(b"pengvin-mesh-table-v1");
        }
        if let Some(param) = row_param {
            state.write(b"pengvin-row-param-v1");
            std::hash::Hash::hash(param, state);
        }
        if *mesh_draws {
            state.write(b"pengvin-mesh-materials-v1");
        }
        if *dispatch_rows {
            state.write(b"pengvin-dispatch-rows-v1");
        }
        if *mesh_statistics {
            state.write(b"pengvin-mesh-statistics-v1");
        }
        std::hash::Hash::hash(ngg_es_verts, state);
        std::hash::Hash::hash(payload_bytes, state);
        std::hash::Hash::hash(dispatch_threads, state);
        std::hash::Hash::hash(gfx, state);
        std::hash::Hash::hash(pack_half_not_rtz, state);
        std::hash::Hash::hash(native_mix_f16, state);
        if !storage_input_output16 {
            state.write(b"wide-half-interface-v1");
        }
        std::hash::Hash::hash(float_mode, state);
        std::hash::Hash::hash(rounds_halves_toward_zero, state);
        std::hash::Hash::hash(fragment_barycentric, state);
        std::hash::Hash::hash(entry_point, state);
        std::hash::Hash::hash(strip_custom_ext_for_validation, state);
        std::hash::Hash::hash(harness, state);
        std::hash::Hash::hash(probe, state);
        std::hash::Hash::hash(card_formats, state);
        std::hash::Hash::hash(full_buffers, state);
        if *gfx115_buffers {
            state.write(b"pengvin-gfx1151-vsharp-v1");
        }
        std::hash::Hash::hash(gfx11_native_buffers, state);
        std::hash::Hash::hash(gfx11_mix_flushes_denormals, state);
        std::hash::Hash::hash(card_missed, state);
        std::hash::Hash::hash(card_range, state);
        std::hash::Hash::hash(card_check, state);
        std::hash::Hash::hash(card_check_program, state);
        std::hash::Hash::hash(card_check_takes, state);
        std::hash::Hash::hash(vertex_buffer_extents, state);
        std::hash::Hash::hash(table_cbvs, state);
        std::hash::Hash::hash(pixel_reads, state);
        target.hash_seams(state);
        target.hash_extra_facts(state);
        target.hash_nvidia_shapes(state);
        target.hash_lone_lanes(state);
        if *stage == ShaderStage::Compute && !*wave64 {
            target.hash_shared_loads(state);
        }
        let mut features = *target;
        if *stage != ShaderStage::Compute {
            features.nvidia_tuning &= !(1 << 8 | 1 << 14);
        }
        if *stage != ShaderStage::Mesh {
            features.nvidia_tuning &= !(1 << crate::lane::LEAN_MESHES | 1 << crate::lane::PLIED_MESHES);
        }
        if *stage != ShaderStage::Pixel {
            features.nvidia_tuning &= !(1 << 6 | 1 << 7 | 1 << 22 | 1 << 23);
        }
        if *ps_unused_channels == 0 {
            features.nvidia_tuning &= !(1 << 17);
        }
        if table_views.is_empty() {
            features.nvidia_tuning &= !(1 << 18);
        }
        if material_word.is_none() {
            features.nvidia_tuning &= !(1 << 20);
        }
        features.hash_nvk_features(state);
        target.hash_lane_textures(state);
        if self.compute_ssa() {
            state.write(b"pengvin-compute-ssa-v1");
        }
        if self.nvk_ir() {
            state.write(b"pengvin-nvk-ir-v2");
            if self.target.nvk_blocks {
                state.write(b"pengvin-nvk-block-reads-v2");
            }
            if !self.wave64 {
                state.write(b"pengvin-nvk-lane-masks-v4");
            }
        }
        if self.nvk_pixel() {
            state.write(b"pengvin-nvk-pixel-predicates-v3");
        }
        if self.nvk_vectors() {
            state.write(b"pengvin-nvk-vectors-v3");
        }
        if self.nvk_resources() {
            state.write(b"pengvin-nvk-resource-flow-v1");
        }
        if self.nvk_constants() {
            state.write(b"pengvin-nvk-warp-constants-v2");
        }
        if self.nvk_views() {
            state.write(b"pengvin-nvk-table-views-v2");
            if self.target.texel_windows {
                if self.target.nvk_texel_slots {
                    state.write(b"pengvin-nvk-texel-slots-v1");
                } else {
                    state.write(b"pengvin-nvk-texel-windows-v4");
                }
            }
            std::hash::Hash::hash(table_views, state);
        }
        if target.joined_images {
            state.write(b"pengvin-joined-images-v1");
        }
        if target.card_cells {
            state.write(b"pengvin-card-cells-v1");
        }
        if target.flat_images {
            state.write(b"pengvin-flat-images-v1");
        }
        if target.card_windows {
            state.write(b"pengvin-card-windows-v1");
            std::hash::Hash::hash(table_views, state);
        }
        if self.knows_views() && !self.nvk_views() {
            if self.target.view_facts {
                state.write(b"pengvin-view-facts-v1");
            }
            if self.root_buffers() {
                state.write(b"pengvin-root-buffers-v1");
            }
            std::hash::Hash::hash(table_views, state);
        }
        if target.lane_ir && whole_waves.has(*stage) {
            state.write(b"pengvin-whole-waves-v1");
        }
        if target.lane_ir {
            state.write(b"pengvin-lane");
            state.write(&crate::lane::VERSION.to_le_bytes());
            state.write(&[u8::from(target.image_handles)]);
            if crate::lane::module(self) {
                state.write(&crate::ir::nir::NUMBERED_VERSION.to_le_bytes());
            }
            std::hash::Hash::hash(table_views, state);
        }
        if target.nvk_ir && rq_part_off.is_some() {
            state.write(b"pengvin-nvk-rt-pages-v1");
        }
        if target.nvk_ir && self.compute_ssa() && *wave64 && *compute_rsrc2 == 0x194 && *vgprs == 72 {
            state.write(b"pengvin-nvk-material-class-v1");
        }
        if self.ray_lanes() {
            state.write(b"pengvin-ray-lanes-v1");
        }
        if self.nvk_mesh() {
            state.write(b"pengvin-nvk-mesh-v3");
        }
        if self.nvk_waves() {
            state.write(b"pengvin-nvk-waves-v4");
        }
        if self.lane_flow() {
            state.write(b"pengvin-lane-flow-v1");
        }
        target.hash_partial_hw_f32_flush(state);
        target.hash_f2i_sat(state);
        target.hash_nir(state);
        target.hash_recode(state);
        target.hash_abs_as_select(state);
        if target.abs_as_select && target.lane_ir {
            state.write(b"pengvin-lane-abs-as-select-v1");
        }
        if self.card_math() {
            target.hash_card_math(state);
        }
        target.hash_short_stores(state);
        target.hash_constant_phi_as_select(state);
        target.hash_half_by_bit(state);
        if self.wave64 && self.stage == ShaderStage::Compute {
            target.hash_fold_waves(state);
        }
        target.hash_rtz_f32(state);
        target.hash_ray_traversal_primitive_culling(state);
        if target.rdna1_boxes() {
            if target.rdna1_box_keys {
                state.write(b"pengvin-rdna1-box-keys-v1");
            }
            if target.rdna1_box_unroll {
                state.write(b"pengvin-rdna1-box-unroll-v1");
            }
        }
        if *quad_mask_word && *stage == ShaderStage::Pixel {
            state.write(b"pengvin-quad-mask-word-v1");
        }
        if !*fast_shaders {
            state.write(b"pengvin-fast-shaders-off-v1");
            if self.native_rdna2_or_3() {
                state.write(b"pengvin-rdna2-native-auto-v1");
            }
            if *automatic_shaders
                && *stage == ShaderStage::Pixel
                && target.gfx == HostGfx::Gfx10_3
                && *wave64
            {
                state.write(b"pengvin-s36-rdna2-auto-v1");
            }
        }
        // Auto and On translate this one program apart, so they may not share its key.
        if *automatic_shaders && lower::s45_material_options(self) {
            state.write(b"pengvin-s45-on-only-v1");
        }
        if let Some(va) = rq_null_tlas_counter {
            state.write(b"pengvin-rq-null-tlas-v1");
            std::hash::Hash::hash(va, state);
        }
        if let Some(part) = rq_part_off {
            state.write(b"pengvin-rq-part-off-v1");
            std::hash::Hash::hash(part, state);
        }
        if *ray_triangles && *stage == ShaderStage::Compute {
            state.write(b"pengvin-ray-triangles-v1");
        }
        if let Some(list) = rq_living_tops {
            state.write(b"pengvin-rq-living-tops-v2");
            std::hash::Hash::hash(list, state);
        }

        if let Some(cap) = loop_cap {
            state.write(b"pengvin-loop-cap-v1");
            std::hash::Hash::hash(cap, state);
        }
        // Only when set: every key made without fast-lighting opaque rays stays as it was.
        if *rq_force_opaque {
            state.write(b"pengvin-rq-force-opaque-v1");
        }
        // Only when set: every key made without fast-lighting ray distance cap stays as it was.
        if let Some(cap) = rq_tmax_cap {
            state.write(b"pengvin-rq-tmax-cap-v1");
            std::hash::Hash::hash(cap, state);
        }
        // Only when set: every key made without fast-lighting gather stays as it was.
        if *fast_lighting_gather {
            state.write(b"pengvin-fast-lighting-gather-v1");
        }
        // Only when set: every key made without fast-lighting ray binning stays as it was.
        if *fast_lighting_ray_binning {
            state.write(b"pengvin-fast-lighting-ray-binning-v1");
        }
        // Only when set: every key made without dual-source blending stays as it was.
        if *ps_dual_source {
            state.write(b"pengvin-ps-dual-source-v1");
        }
        if *no_hidden_pixels {
            state.write(b"pengvin-ps-no-hidden-pixels-v1");
        }
        if *fills_rect {
            state.write(b"pengvin-vs-fills-rect-v1");
        }
        if *stage == ShaderStage::Pixel {
            PixelPaths::hash(*pixels, state);
        }
        if let Some(v) = variants {
            state.write(b"pengvin-variants-v1");
            std::hash::Hash::hash(v, state);
        }
        if self.native_rdna3() {
            state.write(b"pengvin-rdna3-render-v1");
        }
    }
}

impl Default for ShaderOptions {
    fn default() -> Self {
        Self {
            separate_sun_depth: false,
            long_sun_depth: false,
            tree_fade: false,
            child_fade: false,
            sun_alpha: false,
            sun_alpha_full: false,
            raw_reflections: false,
            order: None,
            stage: ShaderStage::Compute,
            target: Target::default(),
            wave64: true,
            vgprs: 0,
            workgroup_size: [64, 1, 1],
            lds_bytes: 0,
            scratch_bytes: 0,
            user_sgpr_count: 16,
            user_sgpr_base: 0,
            vertex_buffer_extents: HashedVertexExtents(false),
            ps_output_kinds: [0; 8],
            ps_normalized: 0,
            ps_unused_channels: 0,
            material_word: None,
            compute_rsrc2: 0,
            ps_input_addr: 0,
            ps_in_control: 0,
            ps_input_cntl: Vec::new(),
            ps_input_splits: Vec::new(),
            vs_out_config: 0,
            ps_col_format: 0,
            ps_shader_mask: 0,
            ps_z_format: 0,
            db_shader_control: 0,
            ps_baryc_cntl: 0,
            ps_per_sample: false,
            ps_dual_source: false,
            no_hidden_pixels: false,
            fills_rect: false,
            vs_clip_cntl: 0,
            vs_pos_format: 0,
            mesh_max_vertices: 256,
            mesh_max_primitives: 256,
            mesh_topology: MeshTopology::Triangles,
            mesh_statistics: false,
            mesh_rows: false,
            mesh_table: false,
            row_param: None,
            mesh_draws: false,
            dispatch_rows: false,
            ngg_es_verts: 0,
            payload_bytes: 0,
            dispatch_threads: false,
            float_mode: crate::native::FLOAT_MODE,
            entry_point: "main".to_string(),
            strip_custom_ext_for_validation: false,
            harness: None,
            probe: None,
            card_formats: [0; 2],
            full_buffers: false,
            gfx115_buffers: false,
            card_missed: None,
            card_range: None,
            card_check: None,
            card_check_program: 0,
            card_check_takes: false,
            table_cbvs: HashedTableCbvs::default(),
            table_views: Vec::new(),
            rq_null_tlas_counter: None,
            rq_part_off: None,
            rq_living_tops: None,
            loop_cap: None,
            rq_force_opaque: false,
            rq_tmax_cap: None,
            fast_lighting_gather: false,
            fast_lighting_ray_binning: false,
            variants: None,
            pixel_offsets: None,
            mesh_offset: None,
            pixel_reads: HashedPixelReads::default(),
        }
    }
}

impl ShaderOptions {
    fn nvk_material(&self, code: &[u8]) -> bool {
        self.target.nvk_ir && self.target.wave64 == Wave64::Paired && lower::is_s45_material(code, self)
    }

    fn compute_ssa(&self) -> bool {
        self.target.compute_ssa
            && self.stage == ShaderStage::Compute
            && self.harness.is_none()
            && self.probe.is_none()
    }

    fn nvk_pixel(&self) -> bool {
        self.target.nvk_ir
            && self.target.compute_ssa
            && self.target.wave64 == Wave64::Paired
            && self.target.descriptors == Descriptors::Indexed
            && self.stage == ShaderStage::Pixel
            && self.harness.is_none()
            && self.probe.is_none()
            && self.card_check.is_none()
            && self.card_range.is_none()
    }

    fn nvk_vectors(&self) -> bool {
        self.target.nvk_vectors && self.nvk_constants()
    }

    fn nvk_resources(&self) -> bool {
        self.target.nvk_texel_slots && self.nvk_vectors()
    }

    fn nvk_constants(&self) -> bool {
        self.target.nvk_constants && (self.nvk_ir() || self.nvk_pixel())
            && self.target.addresses == Addresses::Direct && !self.strip_custom_ext_for_validation
    }

    fn knows_views(&self) -> bool {
        self.nvk_views()
            || (self.target.view_facts || self.target.root_buffers)
                && !self.table_views.is_empty()
                && self.target.descriptors == Descriptors::Indexed
                && self.harness.is_none()
                && self.card_check.is_none()
                && self.card_range.is_none()
                && self.variants.is_none()
    }

    fn trusts_views(&self) -> bool {
        self.nvk_views() || self.target.view_facts && self.knows_views()
    }

    pub fn texture_mirror(&self) -> bool {
        self.target.nvk_features.has(NvkFeatures::TEXTURE_MIRROR)
            && self.target.descriptors == Descriptors::Indexed
            && self.target.addresses == Addresses::Direct
            && !self.strip_custom_ext_for_validation
    }

    fn buffer_mirror(&self) -> bool {
        self.texture_mirror() && self.target.nvk_features.has(NvkFeatures::BUFFER_MIRROR)
    }

    pub(crate) fn null_window(&self) -> bool {
        self.nvk_constants() && self.target.nvk_features.has(NvkFeatures::NULL_WINDOW)
    }

    fn constant_buffers(&self) -> bool {
        self.null_window() && self.target.nvk_features.has(NvkFeatures::CONSTANT_BUFFERS)
    }

    fn nvk_views(&self) -> bool {
        !self.table_views.is_empty()
            && self.target.nvk_ir
            && (self.nvk_pixel() || self.compute_ssa() || self.target.mesh_via_compute && self.nvk_mesh())
            && self.target.descriptors == Descriptors::Indexed
            && self.card_check.is_none()
            && self.target.addresses == Addresses::Direct
            && self.variants.is_none()
            && self.card_range.is_none()
    }

    fn nvk_mesh(&self) -> bool {
        self.target.compute_ssa
            && self.target.nvk_ir
            && self.target.wave64 == Wave64::Paired
            && self.stage == ShaderStage::Mesh
            && self.wave64
            && self.workgroup_size == [128, 1, 1]
            && self.ngg_es_verts != 0
            && self.payload_bytes == 0
            && self.harness.is_none()
            && self.probe.is_none()
            && self.card_check.is_none()
    }

    fn nvk_waves(&self) -> bool {
        self.target.nvk_ir
            && self.compute_ssa()
            && self.wave64
            && self.target.wave64 == Wave64::Paired
            && self.card_check.is_none()
            && !self.strip_custom_ext_for_validation
    }

    fn lane_flow(&self) -> bool {
        self.target.lane_flow
            && (self.target.nvidia_shapes || self.nvk_ir() || self.nvk_pixel())
            && self.harness.is_none()
            && self.probe.is_none()
            && self.card_check.is_none()
            && self.card_range.is_none()
            && self.variants.is_none()
    }

    fn card_math(&self) -> bool {
        self.target.card_math && (self.target.nvidia_shapes || self.stage == ShaderStage::Pixel)
    }

    fn ray_lanes(&self) -> bool {
        self.target.ray_lanes
            && self.stage == ShaderStage::Compute
            && !self.wave64
            && self.harness.is_none()
            && self.probe.is_none()
            && self.card_check.is_none()
            && self.card_range.is_none()
    }

    fn nvk_threads(&self) -> bool {
        self.target.nvk_features.has(NvkFeatures::WAVE_PHASES)
            && self.stage != ShaderStage::Mesh
            && (self.nvk_ir() || self.nvk_pixel())
    }

    fn nvk_ir(&self) -> bool {
        self.target.nvk_ir
            && (self.compute_ssa() || self.target.mesh_via_compute && self.nvk_mesh())
            && self.card_check.is_none()
            && self.target.addresses == Addresses::Direct
            && self.target.descriptors == Descriptors::Indexed
            && !self.strip_custom_ext_for_validation
    }

    fn native_rdna3(&self) -> bool {
        self.target.gfx == HostGfx::Gfx11
            && self.target.gfx11_native_buffers
            && self.target.native_lanes()
            && self.target.fast_shaders
            && !self.target.nvidia_shapes
            && matches!(self.stage, ShaderStage::Mesh | ShaderStage::Pixel | ShaderStage::Compute)
            && self.harness.is_none()
            && self.probe.is_none()
            && self.card_check.is_none()
            && self.card_range.is_none()
            && mem::native_buffers_allowed(self)
    }

    fn native_rdna2_or_3(&self) -> bool {
        self.native_rdna3()
            || (self.target.gfx == HostGfx::Gfx10_3
                && self.target.native_lanes()
                && (self.target.fast_shaders || self.target.automatic_shaders)
                && !self.target.nvidia_shapes
                && matches!(self.stage, ShaderStage::Mesh | ShaderStage::Pixel | ShaderStage::Compute)
                && self.harness.is_none()
                && self.probe.is_none()
                && self.card_check.is_none()
                && self.card_range.is_none()
                && mem::native_buffers_allowed(self))
    }

    fn supports_mesh_draws(&self) -> bool {
        self.native_rdna3() || (self.target.fast_shaders && self.native_rdna2_or_3())
    }

    fn supports_mesh_grid(&self, plan: &task::MeshPlan<'_>) -> bool {
        match self.target.gfx {
            HostGfx::Gfx10_1 => false,
            HostGfx::Gfx10_3 | HostGfx::Gfx12 => matches!(plan.counts, Some(exact::Counts::Exact(_))),
            HostGfx::Gfx11 => self.native_rdna3(),
        }
    }

    fn share_wave_headers(&self) -> bool {
        self.stage == ShaderStage::Compute
            && self.native_rdna2_or_3()
            && !self.dispatch_threads
            && self.variants.is_none()
            && whole_waves(self).is_none()
    }

    fn hardware_pixel_quads(&self) -> bool {
        self.stage == ShaderStage::Pixel && self.native_rdna2_or_3() && !self.target.quad_mask_word
    }

    fn opaque_gbuffer(&self) -> bool {
        self.hardware_pixel_quads()
            && self.db_shader_control == 0x10
            && matches!(self.ps_col_format, 0x44444 | 0x444444)
            && self.ps_z_format == 0
            && !self.ps_per_sample
            && !self.ps_dual_source
    }

    fn compact_buffer_ops(&self) -> bool {
        self.target.gfx != HostGfx::Gfx11 || self.stage == ShaderStage::Mesh && self.native_rdna3()
    }

    pub fn from_native(prog: &NativeProgram) -> Self {
        StageInputs {
            user_sgprs: 16,
            threads: [64, 1, 1],
            mesh_limits: [256; 2],
            mesh_topology: match &prog.io {
                StageIo::Ms(ms) if ms.topology == 1 => MeshTopology::Lines,
                _ => MeshTopology::Triangles,
            },
            ..StageInputs::default()
        }
        .read(prog)
        .into_options(prog.stage)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiteralSamplerSlot {
    pub ssharp: [u32; 4],
    pub compare: bool,
    pub word_offset: usize,
}

#[derive(Debug, Clone)]
pub struct CompiledShader {
    pub stage: ShaderStage,
    pub words: Vec<u32>,
    pub entry_point: String,
    pub workgroup_size: [u32; 3],
    pub lds_dwords: u32,
    pub uses_raw_desc: bool,
    pub uses_bvh64: bool,
    pub uses_demote: bool,
    pub wave64: bool,
    pub harness_points: Vec<(u32, u32)>,
    pub literal_samplers: Vec<LiteralSamplerSlot>,
}

impl CompiledShader {
    pub fn as_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for &w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SpirvError {
    #[error(transparent)]
    Shader(#[from] ShaderError),
    #[error("unsupported GFX10 instruction at {offset:#x}: {opcode}")]
    UnsupportedOpcode { offset: usize, opcode: String },
    #[error("SPIR-V lowering error: {0}")]
    Lowering(String),
    #[error("the halves of a 64-lane wave meet")]
    HalvesMeet,
    #[error("GFX10 code at {offset:#x}: refused address: {reason}")]
    CodeAddress { offset: usize, reason: String },
}

fn compute_derivative_mode([linear, _]: [bool; 2], [x, y, z]: [u32; 3]) -> Option<(u32, u32)> {
    use ops::*;
    (linear && x * y * z % 4 == 0).then_some((
        CAP_COMPUTE_DERIVATIVE_GROUP_LINEAR_KHR,
        EXEC_MODE_DERIVATIVE_GROUP_LINEAR_KHR,
    ))
}

pub(crate) fn quad_derivatives(
    cfg: &cfg::Cfg,
    options: &ShaderOptions,
    local_size: [u32; 3],
) -> Option<(u32, u32)> {
    if options.stage != ShaderStage::Compute || options.harness.is_some() || !execflow::derives_from_quads(cfg) {
        return None;
    }
    compute_derivative_mode(options.target.compute_derivative_groups, local_size)
}

pub(crate) fn whole_waves(options: &ShaderOptions) -> Option<u32> {
    let lanes = if options.wave64 { 64 } else { 32 };
    let threads: u32 = options.workgroup_size.iter().map(|&t| t.max(1)).product();
    (options.stage == ShaderStage::Compute && options.harness.is_none() && !threads.is_multiple_of(lanes))
        .then(|| threads.div_ceil(lanes) * lanes)
}

pub(crate) fn flat_local_size(options: &ShaderOptions) -> Option<u32> {
    if let Some(lanes) = whole_waves(options) {
        return Some(lanes);
    }
    if options.stage == ShaderStage::Compute
        && options.harness.is_none()
        && options.target.wave64 == Wave64::Paired
    {
        let [x, y, z] = options.workgroup_size.map(|t| t.max(1));
        if y > 1 || z > 1 || !x.is_multiple_of(32) {
            let threads = x.saturating_mul(y).saturating_mul(z);
            return Some(threads.div_ceil(32) * 32);
        }
    }
    None
}

pub(crate) fn local_id_maxima(options: &ShaderOptions) -> [u32; 3] {
    let [x, y, z] = options.workgroup_size.map(|t| t.max(1));
    let z = flat_local_size(options).map_or(z - 1, |n| (n.max(1) - 1) / x.saturating_mul(y));
    [x - 1, y - 1, z]
}

pub(crate) fn every_lane_on_host(options: &ShaderOptions) -> bool {
    let lanes = if options.wave64 { 64 } else { 32 };
    let threads: u32 = options.workgroup_size.iter().map(|&t| t.max(1)).product();
    options.harness.is_none()
        && match options.stage {
            ShaderStage::Compute => true,
            ShaderStage::Mesh => threads.is_multiple_of(lanes),
            _ => false,
        }
}

fn grid_reads_only(cfg: &cfg::Cfg, wave64: bool) -> bool {
    cfg.blocks.iter().flat_map(|b| &b.insts).all(|i| {
        i.name().is_some_and(|n| !n.contains("store") && !n.contains("atomic"))
            && !matches!(i.fields(wave64), crate::gfx10::Fields::Ds { gds: true, .. })
    })
}

pub fn mesh_grid_pixel_supported(code: &[u8], opts: &ShaderOptions) -> bool {
    use crate::gfx10::{Dpp, Fields};
    if opts.stage != ShaderStage::Pixel || !opts.supports_mesh_draws()
        || opts.user_sgpr_base != 0 || usize::from(opts.user_sgpr_count) > MATERIAL_WORDS.end
    {
        return false;
    }
    let Ok((cfg, _)) = lifted(code, opts) else { return false };
    grid_reads_only(&cfg, opts.wave64) && cfg.blocks.iter().flat_map(|b| &b.insts).all(|i| {
        if i.name().is_none_or(|n| n.contains("lane") || n.starts_with("v_mbcnt") || n.contains("bvh")) {
            return false;
        }
        match i.fields(opts.wave64) {
            Fields::Ds { .. } | Fields::Buffer { .. } => false,
            Fields::Valu(v) => matches!(v.dpp,
                None | Some(Dpp::Row { ctrl: 0..=255, row_mask: 15, bank_mask: 15, .. })),
            _ => true,
        }
    })
}

pub fn mesh_grid_supported(code: &[u8], opts: &ShaderOptions) -> bool {
    if opts.stage != ShaderStage::Mesh || !opts.wave64
        || !opts.target.native_lanes() || opts.target.uniform_mesh_outputs || opts.target.nvidia_shapes
        || opts.mesh_statistics || opts.harness.is_some() || opts.probe.is_some()
        || opts.ngg_es_verts == 0 || opts.payload_bytes != 0 || opts.user_sgpr_base != 0
        || !(10..=17).contains(&opts.user_sgpr_count)
    {
        return false;
    }
    let Ok((cfg, _)) = lifted(code, opts) else { return false };
    if !grid_reads_only(&cfg, opts.wave64) {
        return false;
    }
    let cfg::CfgPlan::Structured(cfg::Region::Seq(seq)) = cfg.plan() else { return false };
    task::mesh_plan(&cfg, &seq, opts).is_some_and(|plan| opts.supports_mesh_grid(&plan))
}

pub fn translate_gfx10_to_spirv(
    code: &[u8],
    options: &ShaderOptions,
) -> Result<CompiledShader, SpirvError> {
    emit(code, options, None)
}

pub struct Decoded {
    dependencies: crate::dependencies::Trace,
    code: Box<[u8]>,
    wave64: bool,
    vgprs: u16,
    cfg: cfg::Cfg,
}

pub fn translate_variant(
    code: &[u8],
    options: &ShaderOptions,
    previous: &mut Option<Box<Decoded>>,
) -> Result<CompiledShader, SpirvError> {
    emit(code, options, Some(previous))
}

fn emit(
    code: &[u8],
    options: &ShaderOptions,
    previous: Option<&mut Option<Box<Decoded>>>,
) -> Result<CompiledShader, SpirvError> {
    if let Some(seam) = options.target.unported() {
        return Err(SpirvError::Lowering(format!("the target asks for {seam}, which is not ported yet")));
    }
    float_mode::refuse_start(code, options.float_mode)?;
    if options.target.lane_ir && !options.strip_custom_ext_for_validation
        && !options.target.whole_waves.has(options.stage)
    {
        match crate::lane::translate(code, options) {
            Ok(made) => return Ok(made),
            Err(why) if crate::lane::module(options)
                && !task::amplified(options)
                && !(options.stage == ShaderStage::Mesh && options.nvk_ir()) =>
            {
                return Err(SpirvError::Lowering(why.0));
            }
            Err(_) => {
                if crate::lane::title_closes() {
                    return Err(SpirvError::Lowering("the title is closing".into()));
                }
            }
        }
    }
    if options.order.is_some() {
        return Err(SpirvError::Lowering("only a program told lane by lane can change its order".into()));
    }
    let (cfg, rq_plan, paired_mesh) = lift(code, options, previous)?;
    let plan = task::analyze(&cfg, code, options)?;
    // The group keeps `Paired`'s flat shape; the lowering is the one for a host's own waves.
    let flat = flat_local_size(options);
    let halves;
    let mut wave = wave64::Wave64Vars::analyze(&cfg, options, &rq_plan);
    wave.halves |= options.nvk_material(code);
    if (!wave.halves || wave.split_fences) && wave64::foldable(&cfg, options, &rq_plan) {
        if !wave.halves {
            let apart = wave.without_meetings();
            match lower::lower_program(&cfg, options, &plan, &rq_plan, flat, apart, None) {
                Err(SpirvError::HalvesMeet) => {}
                done => return done,
            }
        }
        let threads: u32 = options.workgroup_size.iter().map(|&t| t.max(1)).product();
        let lanes = Some(threads.div_ceil(64) * 32);
        wave64::uniform_w64_census(|c| {
            c.meetings.clear();
            c.path = "folded";
        });
        match lower::lower_program(&cfg, options, &plan, &rq_plan, lanes, wave.folded(), None) {
            Ok(done) => return Ok(done),
            Err(why) => wave64::uniform_w64_census(|c| {
                c.meetings.clear();
                c.path = "";
                c.unfolded = why.to_string();
            }),
        }
    }
    let options = if wave.halves {
        halves = ShaderOptions {
            target: Target { wave64: Wave64::Native, ..options.target },
            ..options.clone()
        };
        &halves
    } else {
        options
    };
    lower::lower_program(&cfg, options, &plan, &rq_plan, flat, wave, paired_mesh)
}

pub(crate) fn halves_cut(cfg: &cfg::Cfg, float_mode: u8) -> std::collections::HashSet<usize> {
    rounding::by_instruction(cfg, float_mode)
        .into_iter()
        .filter(|&(_, how)| how == rounding::Rounds::TowardZero)
        .map(|(at, _)| at)
        .collect()
}

pub(crate) fn lifted(code: &[u8], options: &ShaderOptions) -> Result<(cfg::Cfg, rayquery::Plan), SpirvError> {
    let (cfg, plan, _) = lift(code, options, None)?;
    Ok((cfg.into_owned(), plan))
}

fn lift<'a>(
    code: &[u8],
    options: &ShaderOptions,
    previous: Option<&'a mut Option<Box<Decoded>>>,
) -> Result<(std::borrow::Cow<'a, cfg::Cfg>, rayquery::Plan, Option<task::PairedMesh>), SpirvError> {
    use std::borrow::Cow;
    let (wave64, vgprs) = (options.wave64, options.vgprs);
    let mut cfg = if options.nvk_material(code) {
        let mut list = crate::gfx10::decode(code)?;
        list.retain(|inst| !matches!(inst.offset, 0x23c..0x520 | 0x86c..0xb50));
        for inst in &mut list {
            if matches!(inst.offset, 0x520 | 0xb50) {
                inst.words[0] = (inst.words[0] & !511) | (256 + 11);
            }
        }
        Cow::Owned(cfg::Cfg::from_decoded(list, code.len(), wave64, vgprs)?)
    } else if let Some(slot) = previous.filter(|_| code.len() <= 256 << 10 && options.variants.is_none()) {
        let recording = crate::dependencies::Recording::start();
        if !slot.as_ref().is_some_and(|d| d.wave64 == wave64 && d.vgprs == vgprs && &*d.code == code) {
            let cfg = cfg::Cfg::build(code, wave64, vgprs)?;
            *slot = Some(Box::new(Decoded {
                code: code.into(),
                wave64,
                vgprs,
                cfg,
                dependencies: recording.finish(),
            }));
        } else {
            drop(recording);
        }
        let decoded = slot.as_ref().unwrap();
        decoded.dependencies.replay();
        Cow::Borrowed(&decoded.cfg)
    } else {
        Cow::Owned(cfg::Cfg::build(code, wave64, vgprs)?)
    };
    if options.target.lane_ir {
        for (b, term) in crate::gfx10::blocks::endless(cfg.blocks.iter().map(|b| &b.term)) {
            cfg.to_mut().blocks[b].term = term;
        }
    }
    if let Some(variants) = &options.variants {
        if options.wave64 || options.stage != ShaderStage::Compute {
            return Err(SpirvError::Lowering("merged programs are wave32 compute only".into()));
        }
        if options.target.nvidia_shapes {
            cfg.to_mut().guard_variants_structured(variants, options.harness.is_none())?;
        } else {
            cfg.to_mut().guard_variants(variants)?;
        }
    }
    float_mode::refuse(code, &cfg)?;
    let mut paired_mesh = None;
    if options.target.wave64 == Wave64::Paired
        && options.wave64
        && options.harness.is_none()
        && matches!(options.stage, ShaderStage::Mesh | ShaderStage::Amplification)
    {
        let left_out = if options.stage == ShaderStage::Mesh {
            paired_mesh = task::paired_mesh(&cfg, options);
            cfg.barriers_left_out()
        } else {
            std::collections::HashSet::new()
        };
        cfg.to_mut().split_paired_w64_blocks(&left_out);
    }
    if !cfg.modifies_exec && ((options.dispatch_threads && options.stage == ShaderStage::Compute) || whole_waves(options).is_some()) {
        cfg.to_mut().modifies_exec = true;
    }
    let rq_plan = if options.target.ray_nodes == RayNodes::Structures
        && options.stage == ShaderStage::Compute
        && options.harness.is_none()
    {
        let mut rq = rayquery::analyze(&cfg, options.wave64);
        if !rq.unrewritten_hit_loads.is_empty() {
            let first = &rq.unrewritten_hit_loads[0].2;
            return Err(SpirvError::Lowering(format!(
                "rayquery: {} unrewritten post-hit load(s) in {:08x} (first: {first})",
                rq.unrewritten_hit_loads.len(),
                program_id(code),
            )));
        }
        if rq.is_active() && options.variants.is_some() {
            return Err(SpirvError::Lowering("merged programs make no ray queries".into()));
        }
        if rq.is_active() {
            rq.share_gather_stacks(&cfg, code, options);
            if options.target.moves_tsharp_words() {
                rq.follow_tsharps(&cfg, options.wave64);
            }
            rq.apply_to_cfg(cfg.to_mut(), options.wave64);
        }
        rq
    } else {
        rayquery::Plan::default()
    };
    if options.texture_mirror() && options.harness.is_none() && options.variants.is_none() {
        mirror::open(&mut cfg, options.wave64);
    }
    if !rq_plan.is_active() {
        fuse_waterfalls::fuse(&mut cfg, options);
        masked_exits::simplify(&mut cfg, options);
    }
    Ok((cfg, rq_plan, paired_mesh))
}

#[doc(hidden)]
pub use wave64::UniformW64Census;

#[doc(hidden)]
pub fn uniform_w64_census(
    code: &[u8],
    options: &ShaderOptions,
) -> (Result<CompiledShader, SpirvError>, UniformW64Census) {
    wave64::UNIFORM_W64_CENSUS.with(|c| *c.borrow_mut() = Some(UniformW64Census::default()));
    let out = translate_gfx10_to_spirv(code, options);
    let census = wave64::UNIFORM_W64_CENSUS
        .with(|c| c.borrow_mut().take())
        .unwrap_or_default();
    (out, census)
}

#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
pub struct ControlFlowShape {
    pub plan: &'static str,
    pub blocks: usize,
    pub dispatch_entries: usize,
    pub back_edges: usize,
    pub calls: bool,
    pub indirect: bool,
    pub modifies_exec: bool,
}

#[doc(hidden)]
pub fn half_rounding(code: &[u8], wave64: bool, float_mode: u8) -> Result<HalfRounding, SpirvError> {
    Ok(rounding::of(&cfg::Cfg::build(code, wave64, 0)?, float_mode))
}

pub fn half_results(code: &[u8], wave64: bool, float_mode: u8) -> Result<Vec<(usize, &'static str, Option<u8>)>, SpirvError> {
    Ok(rounding::rounded(&cfg::Cfg::build(code, wave64, 0)?, float_mode))
}

pub fn control_flow_shape(code: &[u8], wave64: bool) -> Result<ControlFlowShape, SpirvError> {
    let cfg = cfg::Cfg::build(code, wave64, 0)?;
    let mut back_edges = 0;
    let mut calls = false;
    let mut indirect = false;
    for b in &cfg.blocks {
        match b.term {
            cfg::Terminator::Jump(t) => back_edges += usize::from(t <= b.id),
            cfg::Terminator::Branch { taken, not_taken, .. } => {
                back_edges += usize::from(taken <= b.id) + usize::from(not_taken <= b.id && not_taken != taken);
            }
            cfg::Terminator::Call { .. } => calls = true,
            cfg::Terminator::IndirectJump { .. } => indirect = true,
            cfg::Terminator::End => {}
        }
    }
    let (plan, dispatch_entries) = match cfg.plan() {
        cfg::CfgPlan::SingleBlock => ("single", 0),
        cfg::CfgPlan::Structured(_) => ("structured", 0),
        cfg::CfgPlan::StateMachine => (
            cfg.structure().err().unwrap_or("state_machine"),
            cfg.plan_state_machine().len(),
        ),
    };
    Ok(ControlFlowShape {
        plan,
        blocks: cfg.blocks.len(),
        dispatch_entries,
        back_edges,
        calls,
        indirect,
        modifies_exec: cfg.modifies_exec,
    })
}

#[doc(hidden)]
pub fn barrier_shape(code: &[u8], wave64: bool, stage: ShaderStage) -> Result<(BarrierPaths, BarrierPaths), SpirvError> {
    let cfg = cfg::Cfg::build(code, wave64, 0)?;
    let console = cfg.barrier_paths(&std::collections::HashSet::new());
    let left_out = if stage == ShaderStage::Mesh { cfg.barriers_left_out() } else { Default::default() };
    Ok((console, cfg.barrier_paths(&left_out)))
}

pub fn full_compute_waves([x, y, z]: [u32; 3]) -> bool {
    let threads = x.saturating_mul(y).saturating_mul(z);
    threads != 0 && threads.is_multiple_of(64)
}

pub fn is_nir(words: &[u32]) -> bool {
    matches!(words, [crate::ir::nir::MAGIC, ..])
}

pub fn is_numbered(words: &[u32]) -> bool {
    matches!(words, [crate::ir::nir::MAGIC, crate::ir::nir::NUMBERED_VERSION, ..])
}

pub fn is_module(words: &[u32]) -> bool {
    matches!(words, [ops::SPIRV_MAGIC | crate::ir::nir::MAGIC, _, _, _, _, ..]) || crate::recode::is_module(words)
}

pub fn has_control_barrier(words: &[u32]) -> bool {
    use crate::ir::nir;
    match words {
        &[nir::MAGIC, _, _, _, facts, ..] => facts & nir::HAS_BARRIER != 0,
        &[crate::recode::MAGIC, _, _, _, facts, ..] => facts & crate::recode::HAS_BARRIER != 0,
        [ops::SPIRV_MAGIC, _, _, _, _, body @ ..] => {
            let mut rest = body;
            while let Some(&head) = rest.first() {
                if head & 0xffff == ops::OP_CONTROL_BARRIER {
                    return true;
                }
                rest = rest.get((head >> 16).max(1) as usize..).unwrap_or(&[]);
            }
            false
        }
        _ => false,
    }
}

pub fn independent_lanes(words: &[u32]) -> bool {
    use crate::ir::nir;
    use ops::*;
    if let &[nir::MAGIC, _, _, _, facts, ..] = words {
        return facts & nir::LANES_APART != 0;
    }
    let [SPIRV_MAGIC, _, _, _, _, body @ ..] = words else { return false };
    let mut instructions = body;
    let mut whole = false;
    let mut glsl = None;
    let mut raw = None;
    while let Some(&inst) = instructions.first() {
        let count = (inst >> 16) as usize;
        let Some((op, rest)) = instructions.split_at_checked(count) else { return false };
        if count == 0 {
            return false;
        }
        match (inst & 0xffff, op) {
            (OP_EXT_INST_IMPORT, [_, id, name @ ..]) => {
                let bytes = name.iter().flat_map(|word| word.to_le_bytes()).take_while(|&b| b != 0);
                if bytes.clone().eq(crate::ir::spirv::RAW_DESC.bytes()) {
                    raw = Some(*id);
                } else if bytes.eq("GLSL.std.450".bytes()) {
                    glsl = Some(*id);
                } else {
                    return false;
                }
            }
            (OP_EXT_INST, [_, _, _, set, _, ..]) if glsl == Some(*set) => {}
            (OP_EXT_INST, [_, _, _, set, op, ..])
                if raw == Some(*set) && !matches!(crate::ir::spirv::raw_desc(*op), OP_UAV_ATOMIC | OP_BUFFER_ATOMIC) => {}
            (OP_CAPABILITY, [_, CAP_SHADER | CAP_FLOAT16 | CAP_FLOAT64 | CAP_INT64 | CAP_INT16 | CAP_INT8
                | CAP_STORAGE_BUFFER_16BIT_ACCESS | CAP_STORAGE_BUFFER_8BIT_ACCESS | CAP_DENORM_FLUSH_TO_ZERO
                | CAP_SIGNED_ZERO_INF_NAN_PRESERVE | CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES]) => {}
            (OP_EXT_INST | OP_CAPABILITY | OP_CONTROL_BARRIER..=242 | 259..=271 | 318..=319 | 333..=366, _) => return false,
            (OP_DECORATE, [_, _, DEC_BUILTIN, 36..=41 | 4416..=4420])
            | (OP_MEMBER_DECORATE, [_, _, _, DEC_BUILTIN, 36..=41 | 4416..=4420]) => return false,
            (OP_EXECUTION_MODE, [_, _, EXEC_MODE_LOCAL_SIZE, x, y, z]) => {
                whole = full_compute_waves([*x, *y, *z]);
            }
            _ => {}
        }
        instructions = rest;
    }
    whole
}

#[doc(hidden)]
pub fn compute_group_splits(code: &[u8], wave64: bool, rsrc2: u32) -> Result<Vec<(usize, &'static str)>, SpirvError> {
    let cfg = cfg::Cfg::build(code, wave64, 0)?;
    let user = ((rsrc2 >> 1) & 0x1F) as usize;
    let groups = (7..10).filter(|bit| rsrc2 >> bit & 1 != 0).count();
    let mut uniform = [false; 128];
    for c in uniform.iter_mut().take(user + groups) {
        *c = true;
    }
    Ok(cfg.group_splits(wave64, &uniform))
}

#[doc(hidden)]
pub fn region_reads(code: &[u8], wave64: bool, stage: ShaderStage, dispatch_threads: bool) -> Result<Vec<(usize, String, usize, String, u8)>, SpirvError> {
    let cfg = cfg::Cfg::build(code, wave64, 0)?;
    let quads = stage == ShaderStage::Pixel || (stage == ShaderStage::Compute && execflow::derives_from_quads(&cfg));
    Ok(execflow::region_reads(&cfg, wave64, stage == ShaderStage::Pixel, quads, dispatch_threads && stage == ShaderStage::Compute))
}

#[doc(hidden)]
pub fn whole_wave_reductions(code: &[u8], wave64: bool) -> Result<Vec<usize>, SpirvError> {
    let cfg = cfg::Cfg::build(code, wave64, 0)?;
    let mut at = Vec::new();
    for b in &cfg.blocks {
        for (i, act) in reduce::plan(&b.insts, wave64) {
            if matches!(act, reduce::Act::Capture { .. }) {
                at.push(b.insts[i].offset);
            }
        }
    }
    at.sort_unstable();
    Ok(at)
}

pub fn live_in_sgprs(code: &[u8], wave64: bool) -> Result<Vec<u8>, SpirvError> {
    let cfg = cfg::Cfg::build(code, wave64, 0)?;
    Ok((0..106u8).filter(|&s| cfg.live_in_sgprs[s as usize]).collect())
}

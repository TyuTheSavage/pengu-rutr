//! Structures built into the title's structure memory live in place in the identity-mapped host buffers, named by their card address;
//! only prebuilt/rehydrated ones live in `AsSlabPool` and resolve on the TLAS build's own list via `PrepKernel::RemapInstances`.
//! A structure follows its memory, never a resource: a buffer resource going away ends it only when it owned the memory (`buffer_destroyed`).

pub(crate) mod blocks;
pub use blocks::{note_backing, note_free};
pub mod kernels;
pub mod parts;
pub mod pool;
pub mod types;
pub mod gone;
pub mod hidden;
pub(crate) mod remap;
mod near;
mod steps;
mod switches;
mod tops;

pub use tops::told_instances;

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use pengvin_probe::Mutex;
use std::time::{Duration, Instant};

use crate::d3d12x::descriptors::handle_views::TITLE_SPACE;
use crate::d3d12x::rq_null_tlas::{self, LivingTop};
use crate::d3d12x::{list, sync};
use crate::object::This;
use crate::um::to_gpu_va;
use crate::vk::context::VkContext;
use crate::vk::ffi::*;
use crate::vk::trail;

use kernels::{
    CopyDwordsArgs, DecodeMeshletIbArgs, DecodeQuant24Args, EXTREMES_THREADS, HostRtPipelines, PrepKernel, VertexExtremesArgs,
    RemapInstancesArgs,
};
use pool::{
    AsSlabPool, BlasEntry, BlasHistory, CompactedSizeRing, CompactedSizeSlot,
    DeviceRing, OwnedAs, PinnedResources, QueryPoolRing, RemapTableBuf, RemapTablePool,
    Retirement, Slice, Tlas, create_as_in_block, create_as_in_place, create_as_in_pool, make_scratch_ring,
    make_staging_ring,
};
pub use gone::{Freed, Gone, Held, Hider, Holds, Order, When};
pub use types::{
    D3D12_AS_TYPE_BOTTOM_LEVEL, D3D12_AS_TYPE_TOP_LEVEL, D3D12_BUILD_FLAG_PERFORM_UPDATE,
    D3D12_COPY_MODE_CLONE, D3D12_COPY_MODE_COMPACT, D3D12_ELEMENTS_LAYOUT_ARRAY,
    D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS, D3D12_POSTBUILD_COMPACTED_SIZE,
    D3D12_POSTBUILD_CURRENT_SIZE, D3D12_POSTBUILD_SERIALIZATION, MESHLET_FLIP_WINDING_BIT,
    OwnedBuild, OwnedGeometry, ROCKSTAR_MESHLET_IFMT, ROCKSTAR_QUANT24_VFMT, XboxBatchedBuildDesc2,
    XboxBuildDesc, XboxBuildInputs, XboxGeometryDesc, XboxPostbuildDesc, XboxPrebuildInfo,
    align_prebuild_sizes, read_batched_desc2, read_build_desc, read_geometries, read_inputs,
};
use types::{
    aabbs, build_info, build_range, copy_info, instances, triangle_primitive_count, triangles,
    triangles_data, vk_build_flags, vk_geometry_flags, vk_index_type, vk_vertex_format,
    vk_vertex_min_stride,
};

pub const MAX_BLAS_BATCH: usize = 256;
const SCRATCH_BATCH_BUDGET: u64 = 16 << 20;
const STATS_LOG_INTERVAL: Duration = Duration::from_secs(10);

/// A lifted walk reads nothing in the console's nodes and the console's walk nothing in the host's structures: the two never mix.
pub(crate) fn ray_nodes(stands_in: bool, had: pengvin_shader::RayNodes) -> pengvin_shader::RayNodes {
    if stands_in { pengvin_shader::RayNodes::Structures } else { had }
}

/// One answer per process, read by the builder boundary, [`ray_nodes`] and the barriers' access bits; made by whoever asks first.
pub(crate) struct Decision(OnceLock<bool>);

impl Decision {
    pub(crate) const fn new() -> Self {
        Self(OnceLock::new())
    }

    pub(crate) fn settle(&self, decide: impl FnOnce() -> bool) -> bool {
        *self.0.get_or_init(decide)
    }

    /// Made "the console's" if none was yet, for whoever binds the title's imports before the host was asked.
    pub(crate) fn settle_on_the_console(&self) -> bool {
        self.settle(|| false)
    }

    pub(crate) fn get(&self) -> Option<bool> {
        self.0.get().copied()
    }
}

static STANDS_IN: Decision = Decision::new();

pub fn probe() -> bool {
    STANDS_IN.settle(|| {
        VkContext::global().is_ok_and(|ctx| {
            let host = ctx.host();
            if let Some(why) = host.host_rt_refusal() {
                tracing::info!("host_rt: the console's BVH and its walks stay, the host's structures do not stand in: {why}");
            }
            host.host_rt()
        })
    })
}

/// [`probe`]'s answer without asking the host (false until asked); never opens the device, so CPU-only tests stay without one.
pub fn active() -> bool {
    STANDS_IN.get().unwrap_or(false)
}

/// Settles an unasked process on the console's builder: a later [`probe`] must not move the programs to the host's structures.
pub fn settled_for_the_registry() -> bool {
    STANDS_IN.settle_on_the_console()
}

pub fn ray_nodes_now(had: pengvin_shader::RayNodes) -> pengvin_shader::RayNodes {
    ray_nodes(active(), had)
}

pub fn ray_lanes_now() -> bool {
    active() && switches::LANE_MASKS.on()
}

pub fn ray_triangles_now() -> bool {
    active()
        && switches::ONLY_TRIANGLES.on()
        && VkContext::global().is_ok_and(|ctx| ctx.extensions.ray_traversal_primitive_culling)
}

#[derive(Default, Debug, Clone, Copy)]
pub struct HostRtStatsSnapshot {
    pub prebuild_calls: u64,
    pub blas_builds: u64,
    pub blas_updates: u64,
    pub blas_rehydrates: u64,
    pub tlas_builds: u64,
    pub copies: u64,
    pub compact_blas: CompactionTally,
    pub compact_tlas: CompactionTally,
    pub vk_blas_calls: u64,
    pub quant24_dispatches: u64,
    pub meshlet_dispatches: u64,
    pub refits_skipped: u64,
    pub transform_copies: u64,
    pub postbuild_queries: u64,
    pub failures: u64,
    pub oversized_builds: u64,
    pub unknown_update_sources: u64,
    pub update_flag_mismatches: u64,
    pub live_blases: usize,
    pub in_place_blases: usize,
    pub redirected_blases: usize,
    pub left_blases: usize,
    pub left_slab_bytes: u64,
    pub left_ever: u64,
    pub left_freed: u64,
    pub left_built_over: u64,
    pub left_named: u64,
    pub hidden_blases: u64,
    pub hidden_no_view: u64,
    pub hidden_rebuilt: u64,
    pub hidden_same_back: u64,
    pub hidden_others_back: u64,
    pub hidden_same_shown: u64,
    pub placed_block: u64,
    pub placed_identity: u64,
    pub placed_pool: u64,
    pub straddle: u64,
    pub blocks_made: u64,
    pub blocks_refused: u64,
    pub blocks_retired: u64,
    pub block_notes_lost: u64,
    pub live_tlases: usize,
    pub live_as_bytes: u64,
    pub compact_src_live_bytes: u64,
    pub slab_count: usize,
    pub slab_bytes: u64,
    pub scratch: pool::RingStats,
    pub scratch_kept: u64,
    pub staging: pool::RingStats,
    pub missing_structures: u64,
    pub masked_unbuilt: u64,
    pub first_missing: Option<MissingStructure>,
    pub presents: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MissingStructure {
    pub tlas_va: u64,
    pub instances: u32,
    pub first_index: u32,
    pub first_blas_va: u64,
    pub gone: Option<Gone>,
    pub order: Option<Order>,
    pub buffer_now: bool,
    pub shown_now: bool,
    pub pages: Option<hidden::Seen>,
}

#[derive(Default, Debug)]
struct MissingTally {
    missing: u64,
    masked_unbuilt: u64,
    left_named: u64,
    first: Option<MissingStructure>,
}

impl MissingTally {
    fn add(
        &mut self,
        tail: remap::Tail,
        gone: impl FnOnce(u64) -> Option<gone::Kept>,
        now: impl FnOnce(u64) -> (bool, bool, Option<hidden::Seen>),
    ) -> Option<(MissingStructure, bool)> {
        let s = tail.stats;
        self.masked_unbuilt += u64::from(s.misses.saturating_sub(s.missing));
        self.left_named += u64::from(s.left_named);
        let (first_index, first_blas_va) = s.first_missing?;
        self.missing += u64::from(s.missing);
        let kept = gone(first_blas_va);
        let (buffer_now, shown_now, pages) = now(first_blas_va);
        let m = MissingStructure {
            tlas_va: tail.tlas_va,
            instances: s.missing,
            first_index,
            first_blas_va,
            gone: kept.map(|kept| kept.gone),
            order: kept.map(|kept| Order {
                built: kept.built,
                noted: kept.when,
                recorded: tail.recorded,
                filled: tail.filled,
                given: tail.given,
                waited_us: tail.waited_us,
                held: tail.held,
            }),
            buffer_now,
            shown_now,
            pages,
        };
        let first = self.first.is_none();
        if first {
            self.first = Some(m);
        }
        Some((m, first))
    }
}

#[derive(Default)]
struct Stats {
    blas_builds: Count,
    blas_updates: Count,
    blas_rehydrates: Count,
    left_ever: Count,
    left_freed: Count,
    left_built_over: Count,
    tlas_builds: Count,
    copies: Count,
    compact_blas: CompactionTally,
    compact_tlas: CompactionTally,
    vk_blas_calls: Count,
    quant24_dispatches: Count,
    meshlet_dispatches: Count,
    refits_skipped: Count,
    transform_copies: Count,
    postbuild_queries: Count,
    failures: AtomicU64,
    oversized_builds: Count,
    unknown_update_sources: Count,
    update_flag_mismatches: Count,
    placed_block: Count,
    placed_identity: Count,
    placed_pool: Count,
    straddle: Count,
    blocks_made: Count,
    blocks_refused: Count,
    blocks_retired: Count,
    scratch_kept: Count,
}

#[derive(Default)]
struct Count(AtomicU64);

impl Count {
    fn add(&self, n: u64) {
        if pengvin_probe::ON {
            self.0.fetch_add(n, Ordering::Relaxed);
        }
    }

    fn get(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactOutcome {
    NotAllowed,
    SizeUnknown,
    NotSmaller,
    Shrunk,
}

/// `src_bytes - dst_bytes` is what compaction saved in the copies alone; it says nothing about the source being freed.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompactionTally {
    pub requests: u64,
    pub not_allowed: u64,
    pub size_unknown: u64,
    pub not_smaller: u64,
    pub shrunk: u64,
    pub src_bytes: u64,
    pub dst_bytes: u64,
}

impl CompactionTally {
    pub fn record(&mut self, outcome: CompactOutcome, src_size: u64, dst_size: u64) {
        if !pengvin_probe::ON {
            return;
        }
        self.requests += 1;
        self.src_bytes += src_size;
        self.dst_bytes += dst_size;
        match outcome {
            CompactOutcome::NotAllowed => self.not_allowed += 1,
            CompactOutcome::SizeUnknown => self.size_unknown += 1,
            CompactOutcome::NotSmaller => self.not_smaller += 1,
            CompactOutcome::Shrunk => self.shrunk += 1,
        }
    }

    pub fn kept(&self) -> u64 {
        self.not_allowed + self.size_unknown + self.not_smaller
    }

    pub fn saved_bytes(&self) -> u64 {
        self.src_bytes.saturating_sub(self.dst_bytes)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct PrebuildKey {
    pub is_tlas: bool,
    pub num_descs: u32,
    pub prim_total: u64,
    pub vk_flags: VkFlags,
    transformed: Vec<u32>,
}

impl PrebuildKey {
    fn blas(geometries: &[VkAccelerationStructureGeometryKHR], counts: &[u32], vk_flags: VkFlags) -> Self {
        let mut transformed = Vec::new();
        for (i, g) in geometries.iter().enumerate() {
            // Only triangles initialise this union member.
            if g.geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR
                && unsafe { g.geometry.triangles.transformData.deviceAddress != 0 }
            {
                transformed.push(i as u32);
            }
        }
        Self {
            is_tlas: false,
            num_descs: geometries.len() as u32,
            prim_total: counts.iter().map(|&c| u64::from(c)).sum(),
            vk_flags,
            transformed,
        }
    }

    fn tlas(count: u32, vk_flags: VkFlags) -> Self {
        Self {
            is_tlas: true,
            num_descs: count,
            prim_total: u64::from(count),
            vk_flags,
            transformed: Vec::new(),
        }
    }
}

#[derive(Default, Debug)]
pub(crate) struct PrebuildBudgetTracker {
    prebuilds: HashMap<PrebuildKey, XboxPrebuildInfo>,
    buffers: BTreeMap<u64, u64>,
}

impl PrebuildBudgetTracker {
    pub(crate) fn record_prebuild(&mut self, key: PrebuildKey, info: XboxPrebuildInfo) {
        self.prebuilds.insert(key, info);
    }

    pub(crate) fn note_buffer(&mut self, start: u64, len: u64) {
        if start != 0 && len != 0 {
            self.buffers.insert(start, len);
        }
    }

    pub(crate) fn release_range(&mut self, start: u64, len: u64) {
        take_range(&mut self.buffers, start, len);
    }

    fn buffer_containing(&self, va: u64) -> Option<(u64, u64)> {
        let (&start, &len) = self.buffers.range(..=va).next_back()?;
        (va < start.saturating_add(len)).then_some((start, len))
    }

    fn lookup_prebuild(&self, key: &PrebuildKey) -> Option<XboxPrebuildInfo> {
        if let Some(&info) = self.prebuilds.get(key) {
            return Some(info);
        }
        if key.is_tlas {
            // The title typically queries prebuild for a TLAS's max instance count and
            // builds with `num_inst <= max_instances`.
            return self
                .prebuilds
                .iter()
                .filter(|(k, _)| {
                    k.is_tlas && k.vk_flags == key.vk_flags && k.num_descs >= key.num_descs
                })
                .min_by_key(|(k, _)| k.num_descs)
                .map(|(_, &info)| info);
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn check_build(
        &self,
        key: &PrebuildKey,
        is_update: bool,
        dest_va: u64,
        needed_as: u64,
        dest_bytes: u64,
        scratch_va: u64,
        needed_scratch: u64,
        check_dest_bounds: bool,
    ) -> Result<(), String> {
        let kind = level_name(key.is_tlas);
        if let Some(told) = self.lookup_prebuild(key) {
            if needed_as > told.result_data_max_size {
                return Err(format!(
                    "{kind} build at {dest_va:#x} needs {needed_as}B > prebuild budget {}B (descs={} prims={} flags={:#x})",
                    told.result_data_max_size, key.num_descs, key.prim_total, key.vk_flags
                ));
            }
            let told_scratch = if is_update {
                told.update_scratch_data_size
            } else {
                told.scratch_data_size
            };
            if needed_scratch > told_scratch {
                return Err(format!(
                    "{kind} {} at {dest_va:#x} needs {needed_scratch}B scratch > prebuild budget {told_scratch}B (descs={} prims={} flags={:#x})",
                    if is_update { "update" } else { "build" },
                    key.num_descs,
                    key.prim_total,
                    key.vk_flags
                ));
            }
        }
        if check_dest_bounds {
            self.within_buffer(kind, "dest", dest_va, dest_bytes)?;
        }
        self.within_buffer(kind, "scratch", scratch_va, needed_scratch)
    }

    fn within_buffer(&self, kind: &str, what: &str, at: u64, bytes: u64) -> Result<(), String> {
        if at != 0
            && let Some((b_start, b_len)) = self.buffer_containing(at)
        {
            let b_end = b_start.saturating_add(b_len);
            if at.saturating_add(bytes) > b_end {
                return Err(format!(
                    "{kind} {what} {at:#x} + {bytes}B exceeds buffer [{b_start:#x}, {b_end:#x})"
                ));
            }
        }
        Ok(())
    }
}

fn level_name(is_tlas: bool) -> &'static str {
    if is_tlas { "TLAS" } else { "BLAS" }
}

/// `Ok(true)`: in-place update reusing `src`; `Ok(false)`: dest disjoint from src;
/// `Err`: in-place exceeds `src_size` or out-of-place overlaps `src` (VUID-vkCmdBuildAccelerationStructuresKHR-pInfos-03668).
pub(crate) fn validate_update_placement(
    is_tlas: bool,
    dest_va: u64,
    src_key: u64,
    src_size: u64,
    needed_as: u64,
) -> Result<bool, String> {
    let kind = level_name(is_tlas);
    if dest_va == src_key {
        if src_size >= needed_as {
            return Ok(true);
        }
        return Err(format!(
            "{kind} in-place UPDATE at {dest_va:#x} needs {needed_as}B > source AS size {src_size}B (VUID-03668)"
        ));
    }
    let src_end = src_key.saturating_add(src_size);
    let dst_end = dest_va.saturating_add(needed_as);
    if dest_va < src_end && src_key < dst_end {
        return Err(format!(
            "{kind} out-of-place UPDATE dest [{dest_va:#x}, {dst_end:#x}) overlaps source [{src_key:#x}, {src_end:#x}) (VUID-03668)"
        ));
    }
    Ok(false)
}

/// Verifies an `UPDATE` request has a known, updatable source; never silently falls back to `BUILD`.
pub(crate) fn check_update_source(
    is_tlas: bool,
    wants_update: bool,
    src_key: u64,
    src_vk_flags: Option<VkFlags>,
) -> Result<bool, String> {
    if !wants_update {
        return Ok(false);
    }
    let kind = level_name(is_tlas);
    match src_vk_flags {
        None => Err(format!(
            "{kind} UPDATE requested for unknown source {src_key:#x}"
        )),
        Some(f) if (f & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) == 0 => Err(format!(
            "{kind} UPDATE requested for source {src_key:#x} built without ALLOW_UPDATE (vk_flags={f:#x})"
        )),
        Some(_) => Ok(true),
    }
}

/// `display.ray_tracing` as the menu last set it.
static RAY_TRACING: parts::MenuChoice = parts::MenuChoice::unset();

/// Rays see the whole scene (on) or what stands near the camera (off) from the next TLAS build.
pub fn set_ray_tracing(on: bool) {
    RAY_TRACING.set(u32::from(on));
}

/// `display.load_ray_tracing` at launch: off, rehydrations are skipped and rays stay off whatever the menu says.
pub fn ray_tracing_loaded() -> bool {
    crate::settings::settings().load_ray_tracing
}

pub(crate) fn ray_tracing() -> bool {
    ray_tracing_loaded() && RAY_TRACING.or_launch(|| u32::from(crate::settings::settings().ray_tracing)) != 0
}

fn skips_refit(rays: bool, wants_update: bool, source_va: u64, dest_va: u64, updatable: bool) -> bool {
    !rays && wants_update && updatable && (source_va == 0 || source_va == dest_va)
}

/// An update keeps the source's instance count, so only a source built with the same `ray_tracing()` (or not yet seen) can be updated.
fn tlas_updates_from(built: Option<bool>, rays: bool) -> bool {
    built.is_none_or(|was| was == rays)
}

/// How much of the pooled structures one TLAS build moves between the card and system memory.
const MOVE_STEP: u64 = 64 << 20;

/// The pooled structures `(va, bytes, in_ram, on_card)` to move next, each toward the card or system memory as `on_card` wants.
/// At least one moves, so one larger than `step` still goes.
fn to_move(pooled: impl IntoIterator<Item = (u64, u64, bool, bool)>, step: u64) -> Vec<u64> {
    let (mut picked, mut bytes) = (Vec::new(), 0);
    for (va, size, in_ram, on_card) in pooled {
        if in_ram != on_card {
            continue;
        }
        if !picked.is_empty() && bytes + size > step {
            break;
        }
        bytes += size;
        picked.push(va);
    }
    picked
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum GeometryLayout {
    Triangles {
        primitives: u32,
        flags: VkFlags,
        format: VkFormat,
        vertices: u32,
        index_type: u32,
        transformed: bool,
        decoded: bool,
    },
    Aabbs { primitives: u32, flags: VkFlags },
}

/// An update has to keep every triangle as active as it was, and only the card knows which vertices a decode made NaN:
/// a structure of decoded positions is built again.
fn refits(old: &[GeometryLayout], new: &[GeometryLayout]) -> bool {
    old == new && !new.iter().any(|g| matches!(g, GeometryLayout::Triangles { decoded: true, .. }))
}

/// What a structure and all that are updated or copied from it have in common.
struct BlasLayout {
    geometries: Box<[GeometryLayout]>,
    /// The meshlet geometries' decoded indices, once an update decoded them: an update never changes them.
    indices: OnceLock<KeptIndices>,
}

struct KeptIndices {
    at: Vec<u64>,
    held: Arc<Slice>,
    /// The list that decodes them went to the card. One the title drops leaves them undecoded.
    sent: Arc<AtomicBool>,
}

#[derive(Clone)]
enum UpdateLayout {
    Fixed,
    Blas(Arc<BlasLayout>),
    Tlas(u32),
}

impl OwnedAs {
    fn with_layout(mut self, layout: UpdateLayout) -> Arc<Self> {
        self.layout = layout;
        Arc::new(self)
    }
}

/// What the builds of the last [`STATS_LOG_INTERVAL`] came to, in every build of ours, for a host with records.
#[derive(Default)]
struct Pace {
    since: Option<Instant>,
    frames: u32,
    builds: u32,
    updates: u32,
    tops: u32,
    top_updates: u32,
    compactions: u32,
    from_bytes: u64,
    to_bytes: u64,
    in_place: u32,
    tops_in_place: u32,
    shared_copies: u32,
    indices_kept: u32,
    indices_decoded: u32,
}

/// A structure the card was asked to measure, to be moved into one of its compacted size.
struct Measured {
    va: u64,
    structure: Weak<OwnedAs>,
    asked: u64,
}

/// A structure copied into one of its compacted size, which takes its place once the card has run the copy.
struct Compacted {
    va: u64,
    from: Weak<OwnedAs>,
    to: Arc<OwnedAs>,
    /// The list with the copy went to the card. One the title drops leaves `to` unwritten.
    sent: Arc<AtomicBool>,
    list: Arc<()>,
}

/// The top trees by title address. Those that live in the title's memory are also kept as `(address, bytes)` in the
/// same order, for the overlap check every in-place update makes.
#[derive(Default)]
struct Tops {
    all: BTreeMap<u64, Tlas>,
    in_place: Vec<(u64, u64)>,
}

impl Tops {
    fn insert(&mut self, va: u64, top: Tlas) {
        let at = self.in_place.binary_search_by_key(&va, |&(va, _)| va);
        match (at, top.as_obj.is_in_place()) {
            (Ok(at), true) => self.in_place[at].1 = top.as_obj.size,
            (Ok(at), false) => {
                self.in_place.remove(at);
            }
            (Err(at), true) => self.in_place.insert(at, (va, top.as_obj.size)),
            (Err(_), false) => {}
        }
        self.all.insert(va, top);
    }

    fn remove(&mut self, va: u64) -> Option<Tlas> {
        let top = self.all.remove(&va)?;
        if let Ok(at) = self.in_place.binary_search_by_key(&va, |&(va, _)| va) {
            self.in_place.remove(at);
        }
        Some(top)
    }
}

impl std::ops::Deref for Tops {
    type Target = BTreeMap<u64, Tlas>;

    fn deref(&self) -> &Self::Target {
        &self.all
    }
}

const ROOMY_CARD: u64 = 11 << 30;

fn card_bytes(ctx: &VkContext) -> u64 {
    let memory = &ctx.memory_properties;
    let heaps = memory.memoryHeaps.iter().take(memory.memoryHeapCount as usize);
    heaps.filter(|heap| heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT != 0).map(|heap| heap.size).max().unwrap_or(0)
}

/// A smaller structure has nothing to give back.
const COMPACT_FLOOR: u64 = 4 << 10;
const COMPACT_STEP: u64 = 8 << 20;
const COMPACT_STEP_BEHIND: u64 = 24 << 20;
const COMPACT_STEP_PRESSED: u64 = 128 << 20;
/// Presents to wait after a build before its size is looked for: its list is behind by then.
const COMPACT_AFTER: u64 = 3;
const COMPACT_LOOKS: usize = 512;

impl Pace {
    fn bottom(&mut self, update: bool) {
        *(if update { &mut self.updates } else { &mut self.builds }) += 1;
    }

    fn top(&mut self, update: bool) {
        *(if update { &mut self.top_updates } else { &mut self.tops }) += 1;
    }

    fn compacted(&mut self, outcome: CompactOutcome, from: u64, to: u64) {
        self.compactions += u32::from(outcome == CompactOutcome::Shrunk);
        self.from_bytes += from;
        self.to_bytes += to;
    }
}

struct Device {
    ctx: &'static VkContext,
    scratch_align: u64,
    position_fetch: bool,
    /// See [`HostRtEngine::records`].
    records: bool,
    /// The card has memory to spare for structures made for tracing: NVIDIA's are half as large again.
    roomy: bool,
    budgets: Option<Arc<Mutex<PrebuildBudgetTracker>>>,
    calls: Count,
}

pub struct HostRtEngine {
    device: Arc<Device>,
    in_place_mode: bool,
    title_memory: bool,
    /// NVIDIA with shared memory: every structure is pooled, and a top tree's title address holds its record.
    records: bool,
    pace: Pace,
    /// Top trees that ended, and the list that ended them: rays of that list, or of any queue before it, may still read them.
    outlived: Vec<(Arc<()>, Arc<OwnedAs>)>,
    /// While a build the title waits for is recorded: what it makes, not to be found before the card is done.
    unshown: Option<Vec<(u64, Arc<OwnedAs>)>>,
    pipelines: HostRtPipelines,
    as_pool: AsSlabPool,
    /// Where pooled structures wait while ray tracing is off.
    as_pool_ram: AsSlabPool,
    /// Where still objects' structures are built, to leave whole blocks free once compacted out of it.
    as_pool_young: AsSlabPool,
    index_pool: AsSlabPool,
    measured: VecDeque<Measured>,
    compacted: Vec<Compacted>,
    compacted_at: u64,
    flags_said: HashSet<(u32, bool, bool)>,
    settled: Option<(bool, u64)>,
    near: near::Near,
    tops: HashMap<u64, tops::Kept>,
    tops_said: tops::Said,
    tops_aged: u64,
    scratch: DeviceRing,
    staging: DeviceRing,
    decode_tables: DeviceRing,
    compacted_sizes: CompactedSizeRing,
    bounds: CompactedSizeRing,
    bounds_one: Option<CompactedSizeSlot>,
    query_pools: QueryPoolRing,
    blases: BTreeMap<u64, BlasEntry>,
    tlases: Tops,
    compact_sources: HashMap<usize, Weak<OwnedAs>>,
    retirement: Retirement,
    blocks: blocks::Blocks<Arc<blocks::BlockBuf>>,
    block_refusals_said: HashSet<&'static str>,
    block_overflow_said: bool,
    block_host_said: bool,
    sub: u64,
    stats: Stats,
    remap: Arc<Remap>,
    remap_pool: RemapTablePool,
    missing: MissingTally,
    unplaced_said: bool,
    postbuild_failure_said: bool,
    gones: gone::Gones,
    last_log: Option<Instant>,
}

impl HostRtEngine {
    pub fn new(ctx: &'static VkContext) -> Result<Self, String> {
        let mut budgets = PrebuildBudgetTracker::default();
        if let Some(active) = BUDGETS.get() {
            budgets.buffers = active.lock().unwrap_or_else(|e| e.into_inner()).buffers.clone();
        }
        Self::with_budgets(ctx, Arc::new(Mutex::new(budgets)), false)
    }

    fn with_budgets(
        ctx: &'static VkContext,
        budgets: Arc<Mutex<PrebuildBudgetTracker>>,
        title_memory: bool,
    ) -> Result<Self, String> {
        if !ctx.extensions.acceleration_structure {
            return Err("VK_KHR_acceleration_structure not enabled on VkContext".into());
        }
        let pipelines = HostRtPipelines::new(ctx)?;
        let device = Arc::new(Device::new(ctx, Some(budgets)));
        let records = device.records;
        Ok(Self {
            device,
            in_place_mode: crate::um::identity_type().is_some(),
            title_memory,
            records,
            pace: Pace::default(),
            outlived: Vec::new(),
            unshown: None,
            pipelines,
            as_pool: AsSlabPool::new(ctx),
            as_pool_ram: AsSlabPool::in_ram(ctx),
            as_pool_young: AsSlabPool::new(ctx),
            index_pool: AsSlabPool::of_inputs(ctx),
            measured: VecDeque::new(),
            compacted: Vec::new(),
            compacted_at: 0,
            flags_said: HashSet::new(),
            settled: Some((true, 0)),
            near: near::Near::default(),
            tops: HashMap::new(),
            tops_said: tops::Said::default(),
            tops_aged: 0,
            scratch: make_scratch_ring(ctx),
            staging: make_staging_ring(ctx),
            decode_tables: DeviceRing::decode_tables(ctx),
            compacted_sizes: CompactedSizeRing::new(ctx),
            bounds: CompactedSizeRing::new(ctx),
            bounds_one: None,
            query_pools: QueryPoolRing::new(ctx),
            blases: BTreeMap::new(),
            tlases: Tops::default(),
            compact_sources: HashMap::new(),
            retirement: Retirement::default(),
            blocks: blocks::Blocks::default(),
            block_refusals_said: HashSet::new(),
            block_overflow_said: false,
            block_host_said: false,
            sub: 0,
            stats: Stats::default(),
            remap: Arc::default(),
            remap_pool: RemapTablePool::default(),
            missing: MissingTally::default(),
            unplaced_said: false,
            postbuild_failure_said: false,
            gones: gone::Gones::default(),
            last_log: None,
        })
    }

    pub fn lookup_tlas(&self, console_va: u64) -> Option<Arc<OwnedAs>> {
        self.tlases.get(&console_va).map(|t| Arc::clone(&t.as_obj))
    }

    pub fn stats(&self) -> HostRtStatsSnapshot {
        let (slab_count, slab_bytes) = self.as_pool.stats();
        let (mut in_place_blases, mut redirected_blases) = (0usize, 0usize);
        let (mut left_blases, mut left_slab_bytes) = (0usize, 0u64);
        for (&va, e) in &self.blases {
            let in_place = e.as_obj.is_in_place();
            in_place_blases += usize::from(in_place);
            redirected_blases += usize::from(e.as_obj.bda != va);
            if e.left {
                left_blases += 1;
                if !in_place {
                    left_slab_bytes += e.as_obj.size;
                }
            }
        }
        let live_as_bytes =
            self.blases.values().map(|e| e.as_obj.size).sum::<u64>() + self.tlases.values().map(|t| t.as_obj.size).sum::<u64>();
        let compact_src_live_bytes = self
            .compact_sources
            .values()
            .filter_map(Weak::upgrade)
            .map(|a| a.size)
            .sum();
        let hid = HIDDEN.with(|hidden| hidden.tally());
        HostRtStatsSnapshot {
            prebuild_calls: self.device.calls.get(),
            blas_builds: self.stats.blas_builds.get(),
            blas_updates: self.stats.blas_updates.get(),
            blas_rehydrates: self.stats.blas_rehydrates.get(),
            tlas_builds: self.stats.tlas_builds.get(),
            copies: self.stats.copies.get(),
            compact_blas: self.stats.compact_blas,
            compact_tlas: self.stats.compact_tlas,
            vk_blas_calls: self.stats.vk_blas_calls.get(),
            quant24_dispatches: self.stats.quant24_dispatches.get(),
            meshlet_dispatches: self.stats.meshlet_dispatches.get(),
            refits_skipped: self.stats.refits_skipped.get(),
            transform_copies: self.stats.transform_copies.get(),
            postbuild_queries: self.stats.postbuild_queries.get(),
            failures: self.stats.failures.load(Ordering::Relaxed),
            oversized_builds: self.stats.oversized_builds.get(),
            unknown_update_sources: self.stats.unknown_update_sources.get(),
            update_flag_mismatches: self.stats.update_flag_mismatches.get(),
            live_blases: self.blases.len(),
            in_place_blases,
            redirected_blases,
            left_blases,
            left_slab_bytes,
            left_ever: self.stats.left_ever.get(),
            left_freed: self.stats.left_freed.get(),
            left_built_over: self.stats.left_built_over.get(),
            left_named: self.missing.left_named,
            hidden_blases: hid.ended,
            hidden_no_view: hid.no_view,
            hidden_rebuilt: hid.rebuilt,
            hidden_same_back: hid.same_back,
            hidden_others_back: hid.others_back,
            hidden_same_shown: hid.same_shown,
            placed_block: self.stats.placed_block.get(),
            placed_identity: self.stats.placed_identity.get(),
            placed_pool: self.stats.placed_pool.get(),
            straddle: self.stats.straddle.get(),
            blocks_made: self.stats.blocks_made.get(),
            blocks_refused: self.stats.blocks_refused.get(),
            blocks_retired: self.stats.blocks_retired.get(),
            block_notes_lost: blocks::notes_lost(),
            live_tlases: self.tlases.len(),
            live_as_bytes,
            compact_src_live_bytes,
            slab_count,
            slab_bytes,
            scratch: self.scratch.stats(),
            scratch_kept: self.stats.scratch_kept.get(),
            staging: self.staging.stats(),
            missing_structures: self.missing.missing,
            masked_unbuilt: self.missing.masked_unbuilt,
            first_missing: self.missing.first,
            presents: crate::d3d12x::backend::presents_completed(),
        }
    }

    /// Logs the first missing structure from finished TLAS builds' stats tails.
    pub fn collect_remap_stats(&mut self) {
        let mut ledger = self.remap.lock();
        let unplaced = ledger.unplaced();
        if unplaced != 0 && !self.unplaced_said {
            self.unplaced_said = true;
            tracing::warn!(rows = unplaced, "host_rt: a TLAS's address table had no room for some structures; instances on them count as missing");
        }
        let (read, tables, dead) = ledger.collect_with_tables(&RunCard);
        drop(ledger);
        if !dead.is_empty() {
            crate::d3d12x::sync::retire_submitted(dead);
        }
        for table in tables {
            self.remap_pool.retire(table);
        }
        for tail in read {
            if let Some((m, first)) = self.missing.add(tail, |va| self.gones.of(va), |va| (buffer_over(va), shown(va), hidden_seen(va)))
                && first
            {
                log_missing(&m);
            }
        }
    }

    /// Called once a present.
    fn say_pace(&mut self) {
        self.tops_said.present();
        self.pace.frames += 1;
        let since = *self.pace.since.get_or_insert_with(Instant::now);
        if !self.records || since.elapsed() < STATS_LOG_INTERVAL {
            return;
        }
        let pace = std::mem::take(&mut self.pace);
        let a_frame = |n: u32| f64::from(n) / f64::from(pace.frames);
        let s = self.stats();
        tracing::info!(
            bottom_trees = s.live_blases,
            top_trees = s.live_tlases,
            trees_mib = s.live_as_bytes >> 20,
            outlived = self.outlived.len(),
            outlived_mib = self.outlived.iter().map(|(_, top)| top.size).sum::<u64>() >> 20,
            pool_mib = s.slab_bytes >> 20,
            to_compact_pool_mib = self.as_pool_young.stats().1 >> 20,
            to_compact = self.measured.len() + self.compacted.len(),
            indices_mib = self.index_pool.stats().1 >> 20,
            scratch_mib = s.scratch.bytes >> 20,
            staging_mib = s.staging.bytes >> 20,
            "host_rt: structures in the pool"
        );
        tracing::info!(
            frames = pace.frames,
            builds = a_frame(pace.builds),
            updates = a_frame(pace.updates),
            top_builds = a_frame(pace.tops),
            top_updates = a_frame(pace.top_updates),
            compactions = pace.compactions,
            compacted_from_mib = pace.from_bytes >> 20,
            compacted_to_mib = pace.to_bytes >> 20,
            updates_in_place = a_frame(pace.in_place),
            tops_in_place = a_frame(pace.tops_in_place),
            shared_copies = a_frame(pace.shared_copies),
            indices_kept = a_frame(pace.indices_kept),
            indices_decoded = a_frame(pace.indices_decoded),
            unknown_structures = s.missing_structures,
            failures = s.failures,
            dead_records = rq_null_tlas::dead_records(),
            "host_rt: builds a frame, and what went wrong since the start"
        );
    }

    fn next_sub(&mut self) -> u64 {
        self.sub = self.sub.wrapping_add(1);
        self.retirement.gc(self.sub);
        self.take_block_notes();
        self.sub
    }

    /// Runs on the record thread, so the title's thread only ever writes the queue.
    fn take_block_notes(&mut self) {
        self.apply_block_notes();
        if !self.in_place_mode {
            if !self.block_host_said && self.blocks.has_pending() {
                self.block_host_said = true;
                tracing::info!("host_rt: this host has no identity memory; the title's arena blocks get no buffer");
            }
            return;
        }
        for (va, len) in self.blocks.pending() {
            match blocks::BlockBuf::make(self.device.ctx, va, len) {
                Ok(buf) => {
                    self.blocks.made(va, blocks::Made::Made(Arc::new(buf)));
                    self.stats.blocks_made.add(1);
                    tracing::info!(va = format_args!("{va:#x}"), mib = len >> 20, "host_rt: an arena block has its buffer");
                }
                Err(why) => {
                    self.blocks.made(va, blocks::Made::Refused);
                    self.stats.blocks_refused.add(1);
                    if self.block_refusals_said.insert(why.kind) {
                        tracing::warn!(kind = why.kind, why = %why.detail, "host_rt: an arena block is refused a buffer; its structures are placed in the identity buffer as before");
                    }
                }
            }
        }
    }

    /// Drains the note queue with no Vulkan call; call it before anything that reads or ends blocks by address so no older note applies after.
    fn apply_block_notes(&mut self) {
        let drain = blocks::take_notes();
        for note in &drain.notes {
            if let blocks::Note::Backing { va, len } = note {
                tracing::info!(va = format_args!("{va:#x}"), mib = len >> 20, "host_rt: the title took an arena block");
            }
        }
        if drain.overflowed && !self.block_overflow_said {
            self.block_overflow_said = true;
            tracing::warn!(lost = blocks::notes_lost(), "host_rt: the arena note queue overflowed; every arena block is dropped, new structures placed as before blocks");
        }
        let applied = self.blocks.apply_all(drain);
        self.end_blocks(applied.ended);
        self.retire_blocks(applied.dropped);
    }

    /// A block's memory is heap that stays mapped, so only the engine's own records end here; the rest of [`release_range`] has nothing to do.
    fn end_blocks(&mut self, ended: Vec<blocks::Block<Arc<blocks::BlockBuf>>>) {
        for block in &ended {
            self.end_structures(block.va, block.len, Freed::Span, &mut Vec::new());
        }
        self.retire_blocks(ended);
    }

    /// A buffer waits out the retire lag, since command lists in flight may name it.
    fn retire_blocks(&mut self, ended: Vec<blocks::Block<Arc<blocks::BlockBuf>>>) {
        for block in ended {
            self.stats.blocks_retired.add(1);
            if let blocks::Made::Made(buf) = block.made {
                self.retirement.retire(self.sub, buf);
            }
        }
    }

    /// In live runtime (`in_place_mode`) non-rehydrated structures MUST live in place in the identity-mapped host memory; there is no fallback.
    fn create_as_for_va(
        &self,
        dest_va: u64,
        as_type: u32,
        size: u64,
        is_rehydrate: bool,
        young: bool,
    ) -> Result<OwnedAs, String> {
        let ctx = self.device.ctx;
        let alloc_size = size.max(256).next_multiple_of(256);
        let straddle = match blocks::place(is_rehydrate, self.in_place_mode, || self.blocks.find(dest_va, alloc_size)) {
            blocks::Placement::Pool => {
                let rays = ray_tracing();
                let pool = if young && rays { &self.as_pool_young } else { self.pool(rays) };
                let mut made = create_as_in_pool(ctx, pool, as_type, alloc_size)?;
                self.stats.placed_pool.add(1);
                if self.records && !is_rehydrate {
                    made.title_bytes = alloc_size;
                }
                if self.records && as_type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR {
                    made.living = Some(LivingTop::list(made.bda).ok_or("no room in the list of living top trees")?);
                    made.named = Some(Arc::default());
                }
                return Ok(made);
            }
            blocks::Placement::Block { va } => {
                let block = self.blocks.get(va).ok_or_else(|| format!("arena block {va:#x} has no buffer"))?;
                let made = create_as_in_block(ctx, block, dest_va - block.va, as_type, alloc_size)?;
                self.stats.placed_block.add(1);
                return Ok(made);
            }
            blocks::Placement::Identity { straddle } => straddle,
        };
        if dest_va == 0 || !dest_va.is_multiple_of(256) {
            return Err(format!(
                "in-place AS dest_va {dest_va:#x} is null or not 256-byte aligned"
            ));
        }
        let (buffer, offset) = crate::um::identity_buffer_at(dest_va, alloc_size).ok_or_else(
            || format!("in-place AS dest_va {dest_va:#x} ({alloc_size}B) outside identity buffers"),
        )?;
        if !offset.is_multiple_of(256) {
            return Err(format!(
                "in-place AS offset {offset:#x} for {dest_va:#x} is not 256-byte aligned"
            ));
        }
        let made = create_as_in_place(ctx, buffer, offset, as_type, alloc_size)?;
        self.stats.placed_identity.add(1);
        if straddle {
            self.stats.straddle.add(1);
        }
        Ok(made)
    }

    fn pool(&self, rays: bool) -> &AsSlabPool {
        if rays { &self.as_pool } else { &self.as_pool_ram }
    }

    fn title_scratch(&self, title_scratch_va: u64, size: u64) -> Option<u64> {
        (title_scratch_va != 0
            && title_scratch_va.is_multiple_of(self.device.scratch_align)
            && crate::um::identity_buffer_at(title_scratch_va, size.max(256)).is_some())
        .then_some(title_scratch_va)
    }

    fn alloc_scratch(
        &mut self,
        title_scratch_va: u64,
        size: u64,
        pinned: &mut PinnedResources,
    ) -> Result<u64, String> {
        if let Some(va) = self.title_scratch(title_scratch_va, size) {
            return Ok(va);
        }
        let (scratch_va, scratch_buf) = self.scratch.alloc(size.max(256), self.device.scratch_align)?;
        pinned.push_buf(scratch_buf);
        Ok(scratch_va)
    }

    fn scratch_room(
        &mut self,
        held: &mut Option<ListScratch>,
        need: u64,
        pinned: &mut PinnedResources,
    ) -> Result<u64, String> {
        if let Some(kept) = held.as_ref().filter(|kept| kept.len >= need) {
            self.stats.scratch_kept.add(1);
            pinned.push_buf(Arc::clone(&kept.buf));
            return Ok(kept.va);
        }
        let grown = held.as_ref().map_or(need, |had| {
            had.len
                .saturating_mul(2)
                .min(SCRATCH_BATCH_BUDGET)
                .max(need)
        });
        let len = if grown > self.scratch.chunk_bytes() {
            grown.max(SCRATCH_BATCH_BUDGET)
        } else {
            grown
        };
        let (va, buf) = self.scratch.alloc(len, self.device.scratch_align)?;
        pinned.push_buf(Arc::clone(&buf));
        *held = Some(ListScratch { va, len, buf });
        Ok(va)
    }

    fn end_top(&mut self, va: u64, pinned: &mut PinnedResources) {
        self.tops.remove(&va);
        if let Some(top) = self.tlases.remove(va)
            && self.records
        {
            let list = Arc::new(());
            pinned.done.push(Arc::clone(&list));
            self.outlived.push((list, top.as_obj));
        }
    }

    /// Called once a present.
    fn retire_outlived(&mut self) {
        let done: Vec<_> = self.outlived.extract_if(.., |(list, _)| Arc::strong_count(list) == 1).map(|(_, top)| top).collect();
        if !done.is_empty() {
            // A list sent from here on finds no tree in the title's old record; the ones sent before are waited for.
            done.iter().filter_map(|top| top.living.as_ref()).for_each(LivingTop::end);
            sync::retire_submitted(done);
        }
    }

    fn drop_unbuilt(&mut self, cmd: VkCommandBuffer, dest_va: u64) {
        let at = (cmd, sync::turn(cmd));
        let remap = Arc::clone(&self.remap);
        let mut ledger = remap.lock();
        let when = ledger.tick();
        self.end_blas(&mut ledger, at, dest_va, Gone::Failed, when);
    }

    fn drop_all_unbuilt(&mut self, cmd: VkCommandBuffer, prepared: &mut Vec<PreparedBlas<'_>>) {
        for p in prepared.drain(..) {
            self.drop_unbuilt(cmd, p.build.dest_va);
        }
    }

    fn end_blas(&mut self, ledger: &mut Ledger, (cmd, turn): (VkCommandBuffer, u64), va: u64, gone: Gone, when: u64) {
        if self.blases.remove(&va).is_some_and(|e| e.left) {
            self.stats.left_built_over.add(1);
        }
        ledger.unbuilt(cmd, turn, va);
        self.gones.note(va, gone, when);
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_blas(
        &mut self,
        (cmd, turn): (VkCommandBuffer, u64),
        console_va: u64,
        as_obj: Arc<OwnedAs>,
        vk_flags: VkFlags,
        compacted_slot: Option<CompactedSizeSlot>,
        history: BlasHistory,
        bounds: near::Bounds,
        pinned: &mut PinnedResources,
    ) {
        if let near::Bounds::Known(b) = bounds {
            as_obj.reach.store(near::reach_code(b), Ordering::Relaxed);
        }
        // Fast path for in-place updates reusing the same live `OwnedAs`: range already registered, BDA unchanged.
        if (as_obj.is_in_place() || self.records)
            && let Some(existing) = self.blases.get_mut(&console_va)
            && Arc::ptr_eq(&existing.as_obj, &as_obj)
        {
            existing.vk_flags = vk_flags;
            existing.compacted_slot = compacted_slot;
            existing.history = history;
            let recorded = self.remap.lock().built(cmd, turn, console_va, as_obj);
            self.gones.built(console_va, recorded);
            return;
        }
        hidden_built(console_va);
        let left = self.blases.get(&console_va).is_some_and(|e| e.left && Arc::ptr_eq(&e.as_obj, &as_obj));
        // A build or rehydration landing over a structure ends it; this keeps standing structures disjoint.
        let overwritten = Extent::of(console_va, history.title_bytes).lands_on(&self.blases, |e| e.history.title_bytes);
        let remap = Arc::clone(&self.remap);
        let mut ledger = remap.lock();
        if !overwritten.is_empty() {
            let when = ledger.tick();
            for va in overwritten {
                self.end_blas(&mut ledger, (cmd, turn), va, Gone::Overbuilt, when);
            }
        }
        let recorded = if let Some(unshown) = &mut self.unshown {
            unshown.push((console_va, Arc::clone(&as_obj)));
            ledger.tick()
        } else {
            ledger.built(cmd, turn, console_va, Arc::clone(&as_obj))
        };
        drop(ledger);
        self.gones.built(console_va, recorded);
        self.end_tops_under(console_va, history.title_bytes, pinned);
        // Command lists still referencing the replaced `OwnedAs` hold their own `Arc`, so no retire lag is needed.
        if !left && let Some(in_ram) = as_obj.in_ram() && self.settled.is_some_and(|(rays, _)| in_ram == self.on_card(rays, console_va)) {
            self.settled = None;
        }
        let replaced = self.blases.insert(
            console_va,
            BlasEntry {
                as_obj,
                vk_flags,
                compacted_slot,
                history,
                left,
                ram_copy: None,
                bounds,
            },
        );
        if !left && replaced.is_some_and(|e| e.left) {
            self.stats.left_built_over.add(1);
        }
    }

    /// The title says nothing when it uses a top tree's memory again.
    fn end_tops_under(&mut self, at: u64, bytes: u64, pinned: &mut PinnedResources) {
        if !self.records {
            return;
        }
        let mut under = Extent::of(at, bytes).lands_on(&self.tlases, |t| known_bytes(&t.as_obj));
        under.push(at);
        for va in under {
            self.end_top(va, pinned);
        }
    }

    fn insert_top(&mut self, (cmd, turn): (VkCommandBuffer, u64), va: u64, top: Tlas, pinned: &mut PinnedResources) {
        if self.records && !self.tlases.get(&va).is_some_and(|stood| Arc::ptr_eq(&stood.as_obj, &top.as_obj)) {
            let bytes = known_bytes(&top.as_obj);
            self.end_tops_under(va, bytes, pinned);
            let mut under = Extent::of(va, bytes).lands_on(&self.blases, |e| e.history.title_bytes);
            under.extend(self.blases.contains_key(&va).then_some(va));
            let remap = Arc::clone(&self.remap);
            let mut ledger = remap.lock();
            for va in under {
                let when = ledger.tick();
                self.end_blas(&mut ledger, (cmd, turn), va, Gone::Overbuilt, when);
            }
        }
        self.tlases.insert(va, top);
    }

    /// Writes each `(title address, top tree)` record in the list's order; the lists before it have the tree the old record names.
    fn write_records(&self, cmd: VkCommandBuffer, tops: impl IntoIterator<Item = (u64, [u64; 2])>) {
        for (at, record) in tops {
            let (buffer, offset) = crate::um::title_buffer_at(at, 16).expect("checked before the build");
            unsafe { (self.device.ctx.dev.cmd_update_buffer)(cmd, buffer, offset, 16, record.as_ptr().cast()) };
        }
        if sync::turn(cmd) == 0 {
            return self.device.ctx.memory_barrier(cmd);
        }
        // A list of the title's has a barrier after every call here, so readers wait there; this is for the next record.
        let written = (VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        unsafe { self.device.ctx.order(cmd, written, written) };
    }

    /// What the title's address of a pooled top tree is to hold, if this host has records.
    fn record(&self, at: u64, top: &OwnedAs) -> Result<Option<(u64, [u64; 2])>, String> {
        let Some(row) = &top.living else { return Ok(None) };
        if !at.is_multiple_of(256) || crate::um::title_buffer_at(at, 16).is_none() {
            return Err(format!("a top tree at {at:#x} is outside the title's memory"));
        }
        Ok(Some((at, [top.bda, row.row()])))
    }

    /// Lets top trees find what the card has built, if it still stands; a failed build ends.
    fn show_built(&mut self, unshown: Vec<(u64, Arc<OwnedAs>)>, built: bool) {
        for (va, structure) in unshown {
            if !self.blases.get(&va).is_some_and(|e| Arc::ptr_eq(&e.as_obj, &structure)) {
                continue;
            }
            if built {
                self.remap.lock().built(0, 0, va, structure);
            } else {
                self.drop_unbuilt(0, va);
            }
        }
    }

    fn leave_structures(&mut self, start: u64, len: u64) {
        let mut newly = 0;
        let mut remap = None;
        for (&va, entry) in self.blases.range_mut(start..start.saturating_add(len)) {
            if !entry.left {
                newly += 1;
                entry.left = true;
                remap.get_or_insert_with(|| self.remap.lock()).left(va, Arc::clone(&entry.as_obj));
            }
        }
        self.stats.left_ever.add(newly);
    }

    fn release_structures(&mut self, start: u64, len: u64, by: Freed, ended: &mut Vec<u64>) {
        // Drain first: an older note applied after this release would bring back a block it ended.
        self.apply_block_notes();
        // A block this release covers whole retires, whoever let go; its structures end below with the range.
        let ended_blocks = self.blocks.release(start, len);
        self.retire_blocks(ended_blocks);
        self.end_structures(start, len, by, ended)
    }

    fn end_structures(&mut self, start: u64, len: u64, by: Freed, ended: &mut Vec<u64>) {
        if len == 0 {
            return;
        }
        let when = self.remap.lock().freed(start, len);
        for (va, e) in take_range(&mut self.blases, start, len) {
            self.gones.note(va, Gone::Freed(by), when);
            self.stats.left_freed.add(u64::from(e.left));
            ended.push(va);
        }
        let tops: Vec<u64> = self.tlases.range(start..start.saturating_add(len)).map(|(&va, _)| va).collect();
        for va in tops {
            self.end_top(va, &mut PinnedResources::default());
        }
    }

    fn maybe_log_stats(&mut self) {
        if !pengvin_probe::ON {
            return;
        }
        let now = Instant::now();
        if self
            .last_log
            .is_some_and(|t| now.duration_since(t) < STATS_LOG_INTERVAL)
        {
            return;
        }
        self.last_log = Some(now);
        self.collect_remap_stats();
        log_stats(&self.stats());
    }

    pub fn prebuild_info(
        &self,
        inputs: &XboxBuildInputs,
        geometries: &[OwnedGeometry],
    ) -> Result<XboxPrebuildInfo, String> {
        self.device.prebuild_info(inputs, geometries)
    }
}

fn prebuild_triangles(
    flags: u32,
    vk_vfmt: VkFormat,
    stride: u64,
    vertex_count: u32,
    index_type: u32,
    transform3x4: u64,
) -> VkAccelerationStructureGeometryKHR {
    // vkGetAccelerationStructureBuildSizesKHR only checks whether transformData is null.
    let transform = if transform3x4 == 0 { 0 } else { 16 };
    triangles(flags, triangles_data(vk_vfmt, 0, stride, vertex_count.saturating_sub(1), index_type, 0, transform))
}

fn fetch_stride(vertex_format: u32, format: VkFormat, stride: u64) -> u64 {
    if vertex_format == ROCKSTAR_QUANT24_VFMT { 12 } else { stride.max(vk_vertex_min_stride(format)) }
}

fn needs(sizes: &VkAccelerationStructureBuildSizesInfoKHR, update: bool) -> (u64, u64) {
    let scratch = if update { sizes.updateScratchSize } else { sizes.buildScratchSize };
    (sizes.accelerationStructureSize.max(256).next_multiple_of(256), scratch.max(256))
}

fn kept_scratch(build: &OwnedBuild, refit: bool) -> u64 {
    if build.wants_update() && !refit { 0 } else { build.scratch_va }
}

impl Device {
    fn new(ctx: &'static VkContext, budgets: Option<Arc<Mutex<PrebuildBudgetTracker>>>) -> Self {
        Self {
            ctx,
            scratch_align: ctx.scratch_alignment,
            position_fetch: ctx.extensions.ray_tracing_position_fetch,
            records: crate::um::shared() && active(),
            roomy: card_bytes(ctx) >= ROOMY_CARD,
            budgets,
            calls: Count::default(),
        }
    }

    fn build_flags(&self, asked: u32, is_blas: bool) -> (VkFlags, bool) {
        let (mut flags, update) = vk_build_flags(asked, is_blas, is_blas && self.position_fetch);
        if !self.records && is_blas {
            return (flags, update);
        }
        let updatable = flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR != 0;
        // NVIDIA's driver can stop the card where a structure that may be compacted is updated.
        if is_blas && updatable && switches::WHOLE_DYNAMIC.on() {
            flags &= !VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
        }
        let fast_trace = if is_blas {
            !updatable && self.roomy && switches::FAST_TRACE_STATICS.on()
        } else {
            switches::FAST_TRACE_TOPS.on()
        };
        if fast_trace {
            flags &= !VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
            flags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        }
        (flags, update)
    }

    fn index_type(&self, format: u32, vk_flags: VkFlags, update: bool) -> u32 {
        let fixed = !update && vk_flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR == 0;
        if self.ctx.storage_int16
            && format == ROCKSTAR_MESHLET_IFMT
            && (fixed || switches::KEEP_INDICES.on())
        {
            VK_INDEX_TYPE_UINT16
        } else {
            vk_index_type(format)
        }
    }

    fn build_sizes(
        &self,
        info: &VkAccelerationStructureBuildGeometryInfoKHR,
        counts: &[u32],
    ) -> Result<VkAccelerationStructureBuildSizesInfoKHR, String> {
        let get_sizes = self
            .ctx
            .dev
            .get_acceleration_structure_build_sizes_khr
            .ok_or("missing vkGetAccelerationStructureBuildSizesKHR")?;
        let mut sizes = VkAccelerationStructureBuildSizesInfoKHR {
            sType: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
            pNext: std::ptr::null_mut(),
            accelerationStructureSize: 0,
            updateScratchSize: 0,
            buildScratchSize: 0,
        };
        if !counts.is_empty() {
            unsafe {
                get_sizes(
                    self.ctx.device,
                    VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                    info,
                    counts.as_ptr(),
                    &mut sizes,
                );
            }
        }
        Ok(sizes)
    }

    fn top_sizes(&self, slots: u32) -> Option<VkTopSizesPENGVIN> {
        let dev = &self.ctx.dev;
        let get_sizes = dev.get_top_sizes_pengvin.filter(|_| dev.cmd_refit_tops_pengvin.is_some())?;
        let mut sizes = VkTopSizesPENGVIN::default();
        unsafe { get_sizes(self.ctx.device, slots, &mut sizes) };
        Some(sizes)
    }

    fn moving_top(&self, count: u32) -> Option<(u32, VkTopSizesPENGVIN)> {
        let room = count.checked_add(self.top_sizes(count)?.spareSlots)?;
        Some((room, self.top_sizes(room)?))
    }

    fn prebuild_info(
        &self,
        inputs: &XboxBuildInputs,
        geometries: &[OwnedGeometry],
    ) -> Result<XboxPrebuildInfo, String> {
        let is_tlas = inputs.kind == D3D12_AS_TYPE_TOP_LEVEL;
        let (vk_flags, update) = self.build_flags(inputs.flags, !is_tlas);
        let (sizes, key) = if is_tlas {
            let geometry = instances(0);
            let info = build_info(
                VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                vk_flags,
                false,
                VK_NULL_HANDLE,
                std::slice::from_ref(&geometry),
            );
            let mut sizes = self.build_sizes(&info, &[inputs.num_descs])?;
            let moving = self.moving_top(inputs.num_descs).map_or(0, |(_, moving)| top_bytes(&moving));
            sizes.accelerationStructureSize = sizes.accelerationStructureSize.max(moving);
            (sizes, PrebuildKey::tlas(inputs.num_descs, vk_flags))
        } else {
            let mut vk_geoms = Vec::with_capacity(geometries.len());
            let mut prim_counts = Vec::with_capacity(geometries.len());
            for g in geometries {
                match *g {
                    OwnedGeometry::Triangles {
                        flags,
                        transform3x4,
                        index_format,
                        vertex_format,
                        index_count,
                        vertex_count,
                        vertex_stride,
                        ..
                    } => {
                        let Some((vk_vfmt, _)) = vk_vertex_format(vertex_format) else {
                            continue;
                        };
                        let (eff_stride, _) =
                            OwnedGeometry::effective_vertex_stride(index_format, vertex_stride);
                        vk_geoms.push(prebuild_triangles(
                            flags,
                            vk_vfmt,
                            fetch_stride(vertex_format, vk_vfmt, eff_stride),
                            vertex_count,
                            self.index_type(index_format, vk_flags, update),
                            transform3x4,
                        ));
                        prim_counts.push(triangle_primitive_count(index_format, index_count, vertex_count));
                    }
                    OwnedGeometry::Aabbs { flags, count, stride, .. } => {
                        vk_geoms.push(aabbs(flags, 0, stride));
                        prim_counts.push(count.min(u64::from(u32::MAX)) as u32);
                    }
                }
            }
            let info = build_info(
                VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                vk_flags,
                false,
                VK_NULL_HANDLE,
                &vk_geoms,
            );
            (self.build_sizes(&info, &prim_counts)?, PrebuildKey::blas(&vk_geoms, &prim_counts, vk_flags))
        };

        self.calls.add(1);
        let aligned = align_prebuild_sizes(
            sizes.accelerationStructureSize,
            sizes.buildScratchSize,
            sizes.updateScratchSize,
            self.scratch_align,
        );
        if let Some(budgets) = &self.budgets {
            budgets
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .record_prebuild(key, aligned);
        }
        Ok(aligned)
    }

    /// The title waits for what a build reads and lets the readers of a structure wait for it. This is for our own passes
    /// and records, and for structures built one after the other.
    fn order_structures(&self, cmd: VkCommandBuffer) {
        const STAGES: VkPipelineStageFlags2 = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
            | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT
            | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        const WRITES: VkAccessFlags2 = VK_ACCESS_2_SHADER_WRITE_BIT
            | VK_ACCESS_2_TRANSFER_WRITE_BIT
            | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        const READS: VkAccessFlags2 = VK_ACCESS_2_SHADER_READ_BIT
            | VK_ACCESS_2_TRANSFER_READ_BIT
            | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
        unsafe { self.ctx.order(cmd, (STAGES, WRITES), (STAGES, READS | WRITES)) }
    }

    fn order_builds(&self, cmd: VkCommandBuffer) {
        unsafe {
            self.ctx.order(
                cmd,
                (
                    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                    VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                ),
                (
                    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                    VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR
                        | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                ),
            )
        }
    }

    fn write_title(&self, cmd: VkCommandBuffer, at: u64, span: u64, offset: u64, value: u64) -> bool {
        if at != 0
            && let Some((buffer, base)) = crate::um::title_buffer_at(at, span)
        {
            unsafe {
                (self.ctx.dev.cmd_update_buffer)(cmd, buffer, base + offset, 8, (&raw const value).cast());
            }
            return true;
        }
        false
    }
}

impl HostRtEngine {
    pub fn record_build(
        &mut self,
        cmd: VkCommandBuffer,
        build: &OwnedBuild,
    ) -> Result<(Option<Arc<OwnedAs>>, PinnedResources), String> {
        let mut pinned = PinnedResources::default();
        if build.dest_va == 0 {
            return Ok((None, pinned));
        }
        let sub = self.next_sub();
        let res = if build.is_tlas {
            let mut pending = PendingTlases::default();
            let result = self.record_tlas(cmd, build, sub, &mut pinned, &mut pending);
            self.flush_tlases(cmd, &mut pending);
            result.map(Some)
        } else {
            let mut decode = DecodeBatch::default();
            match self.prepare_blas(cmd, build, &mut pinned, &mut decode)? {
                Some(p) => {
                    let dst = Arc::clone(&p.dst_as);
                    self.flush_blas_batch(cmd, &mut vec![p], &mut decode, sub, &mut None, &mut pinned)?;
                    Ok(Some(dst))
                }
                None => Ok(None),
            }
        };
        if res.is_err() {
            self.stats.failures.fetch_add(1, Ordering::Relaxed);
        }
        self.maybe_log_stats();
        res.map(|obj| (obj, pinned))
    }

    pub fn record_build_batch(
        &mut self,
        cmd: VkCommandBuffer,
        builds: &[OwnedBuild],
    ) -> Result<(usize, PinnedResources), String> {
        let mut pinned = PinnedResources::default();
        let recorded = self.record_build_batch_into(cmd, builds, &mut pinned)?;
        Ok((recorded, pinned))
    }

    pub fn record_build_batch_into(
        &mut self,
        cmd: VkCommandBuffer,
        builds: &[OwnedBuild],
        pinned: &mut PinnedResources,
    ) -> Result<usize, String> {
        if builds.is_empty() {
            return Ok(0);
        }
        let sub = self.next_sub();
        let (turn, mut held) = sync::take_scratch(cmd);
        let recorded = self.record_runs(cmd, builds, sub, &mut held, pinned);
        if turn != 0
            && let Some(held) = held
        {
            sync::keep_scratch(cmd, turn, held);
        }
        if recorded.is_ok() {
            self.maybe_log_stats();
        }
        recorded
    }

    fn record_runs(
        &mut self,
        cmd: VkCommandBuffer,
        builds: &[OwnedBuild],
        sub: u64,
        held: &mut Option<ListScratch>,
        pinned: &mut PinnedResources,
    ) -> Result<usize, String> {
        let mut recorded = 0usize;
        let runs = partition_blas_batches(builds);
        let mut pending = PendingTlases::default();
        let mut memory = BatchMemory::default();
        // The title made several calls of these builds: a command that fails takes only its own with it.
        let mut failed = None;
        let mut flush = |engine: &mut Self,
                         prepared: &mut Vec<PreparedBlas<'_>>,
                         decode: &mut DecodeBatch,
                         held: &mut Option<ListScratch>,
                         pinned: &mut PinnedResources| {
            let builds = prepared.len();
            let Err(why) = engine.flush_blas_batch(cmd, prepared, decode, sub, held, pinned) else {
                return builds;
            };
            engine.stats.failures.fetch_add(1, Ordering::Relaxed);
            prepared.clear();
            *decode = DecodeBatch { dispatched: true, ..Default::default() };
            failed.get_or_insert(why);
            0
        };

        for run in runs {
            if run.len() == 1 && builds[run.start].is_tlas {
                let build = &builds[run.start];
                if build.dest_va == 0 {
                    continue;
                }
                let res = self.record_tlas(cmd, build, sub, pinned, &mut pending);
                match res {
                    Ok(_) => recorded += 1,
                    Err(why) => {
                        if self.records {
                            tracing::warn!("host_rt: no structure at {:#x}: {why}", build.dest_va);
                        }
                        self.stats.failures.fetch_add(1, Ordering::Relaxed);
                        self.end_top(build.dest_va, pinned);
                    }
                }
                continue;
            }

            self.flush_tlases(cmd, &mut pending);
            let mut prepared: Vec<PreparedBlas<'_>> = Vec::with_capacity(run.len());
            let mut batch_scratch = 0u64;
            let mut decode = DecodeBatch::default();
            memory.clear();

            for build in &builds[run] {
                if build.dest_va == 0 {
                    continue;
                }
                // Preparing records work, so a build that cannot join by its addresses alone flushes before it.
                if !memory.may_admit(build) {
                    recorded += flush(self, &mut prepared, &mut decode, held, pinned);
                    batch_scratch = 0;
                    memory.clear();
                }
                let mut mark = decode.mark();
                let mut next = self.prepare_blas(cmd, build, pinned, &mut decode);
                if let Ok(Some(p)) = &next
                    && (!p.joins(&memory) || (!prepared.is_empty() && self.lands_clear(p).is_err()))
                {
                    decode.truncate(mark);
                    recorded += flush(self, &mut prepared, &mut decode, held, pinned);
                    batch_scratch = 0;
                    memory.clear();
                    // The structures it reads or lands on may only now be the ones just built.
                    mark = decode.mark();
                    next = self.prepare_blas(cmd, build, pinned, &mut decode);
                }
                match next {
                    Ok(Some(mut p)) => {
                        if let Err(why) = self.lands_clear(&p) {
                            tracing::error!("host_rt: BLAS update at {:#x} refused before submit: {why}", build.dest_va);
                            decode.truncate(mark);
                            self.stats.failures.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        if p.scratch_va != 0 {
                            let scratch = p.scratch_va..p.scratch_va.saturating_add(p.scratch_size);
                            if memory.admits(&scratch, &[]) {
                                memory.add(scratch, &[]);
                            } else {
                                p.scratch_va = 0;
                            }
                        }
                        let s = if p.scratch_va == 0 {
                            p.scratch_size.next_multiple_of(self.device.scratch_align)
                        } else {
                            0
                        };
                        if s != 0
                            && batch_scratch != 0
                            && batch_scratch.saturating_add(s) > SCRATCH_BATCH_BUDGET
                        {
                            let mut next = decode.split_off(mark);
                            recorded += flush(self, &mut prepared, &mut decode, held, pinned);
                            next.dispatched = decode.dispatched;
                            decode = next;
                            batch_scratch = 0;
                            memory.clear();
                        }
                        p.occupy(&mut memory);
                        batch_scratch = batch_scratch.saturating_add(s);
                        prepared.push(p);
                    }
                    Ok(None) => decode.truncate(mark),
                    Err(why) => {
                        if self.records {
                            tracing::warn!("host_rt: no structure at {:#x}: {why}", build.dest_va);
                        }
                        decode.truncate(mark);
                        self.stats.failures.fetch_add(1, Ordering::Relaxed);
                        self.drop_unbuilt(cmd, build.dest_va);
                    }
                }
            }

            recorded += flush(self, &mut prepared, &mut decode, held, pinned);
        }

        self.flush_tlases(cmd, &mut pending);

        failed.map_or(Ok(recorded), Err)
    }

    fn note_compact_source(&mut self, src: &Arc<OwnedAs>) {
        self.compact_sources.retain(|_, w| w.strong_count() > 0);
        self.compact_sources
            .insert(Arc::as_ptr(src) as usize, Arc::downgrade(src));
    }

    fn compaction(&mut self, is_tlas: bool) -> &mut CompactionTally {
        if is_tlas { &mut self.stats.compact_tlas } else { &mut self.stats.compact_blas }
    }

    pub fn record_copy(
        &mut self,
        cmd: VkCommandBuffer,
        dest_va: u64,
        src_va: u64,
        mode: u32,
    ) -> Result<(Arc<OwnedAs>, PinnedResources), String> {
        let cmd_copy = self
            .device
            .ctx
            .dev
            .cmd_copy_acceleration_structure_khr
            .ok_or("missing vkCmdCopyAccelerationStructureKHR")?;
        let vk_mode = match mode {
            D3D12_COPY_MODE_CLONE => VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR,
            D3D12_COPY_MODE_COMPACT => VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR,
            _ => return Err(format!("unsupported copy mode {mode}")),
        };
        self.next_sub();

        let (src_as, src_flags, src_compacted, copied) = if let Some(e) = self.blases.get(&src_va) {
            (Arc::clone(&e.as_obj), e.vk_flags, e.compacted_slot.clone(), Copied::Blas(e.history, e.bounds.clone()))
        } else if let Some(t) = self.tlases.get(&src_va) {
            (Arc::clone(&t.as_obj), t.vk_flags, t.compacted_slot.clone(), Copied::Tlas(t.rays))
        } else {
            self.stats.failures.fetch_add(1, Ordering::Relaxed);
            return Err(format!(
                "source AS {src_va:#x} not found in BLAS pool or TLAS table"
            ));
        };
        let is_tlas = matches!(copied, Copied::Tlas(_));
        let compact = vk_mode == VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
        let compacted = self.records && matches!(copied, Copied::Blas(history, _) if history.compacted_since_build);
        let can_compact = compact && !compacted && (src_flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR) != 0;
        let (dst_size, outcome) = match compacted_dest_size(
            can_compact,
            src_as.size,
            src_compacted.as_ref().map(CompactedSizeSlot::read_size),
        ) {
            Ok(v) => v,
            Err(why) => {
                self.compaction(is_tlas).record(CompactOutcome::SizeUnknown, src_as.size, 0);
                self.stats.failures.fetch_add(1, Ordering::Relaxed);
                let msg = format!(
                    "COMPACT copy of {} {src_va:#x} -> {dest_va:#x} refused: {why} (slot_present={})",
                    level_name(is_tlas),
                    src_compacted.is_some()
                );
                tracing::error!("host_rt: {msg}");
                return Err(msg);
            }
        };
        if self.records
            && switches::SHARE_COPIES.on()
            && outcome != CompactOutcome::Shrunk
            && let Copied::Blas(history, bounds) = &copied
        {
            // Nothing changes a structure that several addresses name, so naming it once more is a copy of it.
            src_as.shared.store(true, Ordering::Relaxed);
            let title_bytes = if compact { src_as.size } else { history.title_bytes };
            let history = BlasHistory { title_bytes, ..*history };
            let mut pinned = PinnedResources::default();
            let to = (cmd, sync::turn(cmd));
            self.insert_blas(to, dest_va, Arc::clone(&src_as), src_flags, src_compacted, history, bounds.clone(), &mut pinned);
            self.stats.copies.add(1);
            self.pace.shared_copies += 1;
            pinned.push_as(Arc::clone(&src_as));
            return Ok((src_as, pinned));
        }
        let as_type = if is_tlas {
            VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
        } else {
            VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR
        };
        let mut dst_as = self.create_as_for_va(dest_va, as_type, dst_size, false, false)?;
        dst_as.named.clone_from(&src_as.named);
        let dst_as = dst_as.with_layout(src_as.layout.clone());
        let eff_mode = if can_compact {
            VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR
        } else {
            VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR
        };
        let record = self.record(dest_va, &dst_as)?;
        let mut pinned = PinnedResources::default();
        steps::reach_copy(placed(&src_as), placed(&dst_as));
        crate::d3d12x::pass_time::inner(cmd, crate::d3d12x::pass_time::Inner::Structures);
        unsafe { cmd_copy(cmd, &copy_info(src_as.handle, dst_as.handle, eff_mode)) };
        self.stats.copies.add(1);
        if compact {
            self.compaction(is_tlas).record(outcome, src_as.size, dst_as.size);
            self.pace.compacted(outcome, src_as.size, dst_as.size);
            self.note_compact_source(&src_as);
        }
        let compacted_slot = if can_compact { None } else { src_compacted };
        match copied {
            Copied::Blas(mut history, bounds) => {
                // Orders only subsequent AS build/copy/query work; the title's own barriers order compute shader readers.
                self.device.order_builds(cmd);
                history.compacted_since_build |= can_compact;
                history.title_bytes = known_bytes(&dst_as);
                // Preserve the source's build flags across copies so a later UPDATE matches the original build (VUID-03667).
                self.insert_blas(
                    (cmd, sync::turn(cmd)),
                    dest_va,
                    Arc::clone(&dst_as),
                    src_flags,
                    compacted_slot,
                    history,
                    bounds,
                    &mut pinned,
                );
            }
            Copied::Tlas(rays) => {
                unsafe {
                    self.device.ctx.order(
                        cmd,
                        (
                            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                            VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                        ),
                        (
                            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                            VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        ),
                    )
                }
                if record.is_some() {
                    self.write_records(cmd, record);
                }
                // Readers of the copied TLAS are ordered by the title's barriers.
                let top = Tlas { as_obj: Arc::clone(&dst_as), vk_flags: src_flags, compacted_slot, rays };
                self.insert_top((cmd, sync::turn(cmd)), dest_va, top, &mut pinned);
            }
        }
        pinned.push_as(src_as);
        pinned.push_as(Arc::clone(&dst_as));
        Ok((dst_as, pinned))
    }

    fn can_refit(
        &self,
        build: &OwnedBuild,
        src_key: u64,
        vk_flags: VkFlags,
        source: Option<(&OwnedAs, VkFlags)>,
        compatible: impl FnOnce(&UpdateLayout) -> bool,
    ) -> Result<bool, String> {
        if !check_update_source(build.is_tlas, build.wants_update(), src_key, source.map(|(_, f)| f))
            .inspect_err(|_| self.stats.unknown_update_sources.add(1))?
        {
            return Ok(false);
        }
        let (src, flags) = source.unwrap();
        if check_update_flags(build.is_tlas, src_key, vk_flags, flags).is_err() {
            self.stats.update_flag_mismatches.add(1);
        } else if compatible(&src.layout) {
            return Ok(true);
        }
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                source = format_args!("{src_key:#x}"), flags, vk_flags,
                tlas = build.is_tlas, count = build.num_descs,
                "host_rt: incompatible update, rebuilding with private scratch"
            );
        }
        Ok(false)
    }

    fn within_budget(
        &self,
        key: &PrebuildKey,
        update: bool,
        dest_va: u64,
        (needed_as, dest_bytes): (u64, u64),
        (scratch_va, scratch_size): (u64, u64),
    ) -> Result<(), String> {
        let Some(budgets) = &self.device.budgets else {
            return Ok(());
        };
        let check = budgets.lock().unwrap_or_else(|e| e.into_inner()).check_build(
            key,
            update,
            dest_va,
            needed_as,
            dest_bytes,
            scratch_va,
            // With records every build has scratch of our own, so what the title was told doesn't bound it.
            if self.records { 0 } else { scratch_size },
            self.in_place_mode,
        );
        check.inspect_err(|_| self.stats.oversized_builds.add(1))
    }

    fn prepare_blas<'a>(
        &mut self,
        cmd: VkCommandBuffer,
        build: &'a OwnedBuild,
        pinned: &mut PinnedResources,
        decode: &mut DecodeBatch,
    ) -> Result<Option<PreparedBlas<'a>>, String> {
        let loaded = ray_tracing_loaded();
        if build.is_rehydrate && !loaded {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::info!("host_rt: Load ray tracing is off: the title's prebuilt structures are not loaded"));
            return Ok(None);
        }
        if !loaded && build.postbuild.is_empty()
            && skips_refit(
                loaded,
                build.wants_update(),
                build.source_va,
                build.dest_va,
                self.blases.get(&build.dest_va).is_some_and(|e| e.vk_flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR != 0),
            )
        {
            self.stats.refits_skipped.add(1);
            return Ok(None);
        }

        self.inputs_in_reach(build)?;
        let (vk_flags, wants_update) = self.device.build_flags(build.flags, true);
        self.say_flags(build);
        let updatable = vk_flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR != 0;
        let mut layout = smallvec::SmallVec::<[GeometryLayout; 8]>::new();
        let mut vk_geoms = Vec::with_capacity(build.geometries.len());
        let mut build_ranges = Vec::with_capacity(build.geometries.len());
        let mut parts = (!wants_update).then(Vec::new);
        let mut meshlets = Vec::new();

        for g in &build.geometries {
            match *g {
                OwnedGeometry::Triangles {
                    flags,
                    transform3x4,
                    index_format,
                    vertex_format,
                    index_count,
                    vertex_count,
                    index_buffer,
                    vertex_buffer,
                    vertex_stride,
                } => {
                    if vertex_count == 0 || vertex_buffer == 0 {
                        continue;
                    }
                    let Some((vk_vfmt, _)) = vk_vertex_format(vertex_format) else {
                        continue;
                    };
                    let (eff_stride, flip_winding) =
                        OwnedGeometry::effective_vertex_stride(index_format, vertex_stride);

                    let prim_count =
                        triangle_primitive_count(index_format, index_count, vertex_count);
                    if prim_count == 0 || (index_format == ROCKSTAR_MESHLET_IFMT && index_buffer == 0) {
                        continue;
                    }
                    let quant24 = (vertex_format == ROCKSTAR_QUANT24_VFMT)
                        .then(|| quant24_input(vertex_buffer, vertex_count, eff_stride, self.title_memory));
                    if let Some(list) = &mut parts {
                        match bounds_form(vertex_format, quant24) {
                            Some(form) => {
                                let at = (vertex_buffer, vertex_count, eff_stride as u32, transform3x4);
                                list.push(self.bounds_part(form, at, pinned, decode)?);
                            }
                            None => parts = None,
                        }
                    }
                    let vb_va = if let Some((src_stride, readable)) = quant24 {
                        let out_bytes = u64::from(vertex_count).saturating_mul(12);
                        let dst_va = self.staging.alloc_pinned(out_bytes, pinned)?;
                        let args = DecodeQuant24Args {
                            src_vb: to_gpu_va(vertex_buffer),
                            dst_vb: dst_va,
                            vertex_count,
                            src_stride,
                            readable,
                            _pad: 0,
                        };
                        if build.is_rehydrate && !wants_update && build.postbuild.is_empty() {
                            decode.vertices.push(args);
                        } else {
                            self.pipelines.dispatch(
                                cmd,
                                PrepKernel::DecodeQuant24,
                                &args,
                                vertex_count.div_ceil(64),
                            )?;
                            self.stats.quant24_dispatches.add(1);
                            decode.dispatched = true;
                        }
                        dst_va
                    } else {
                        to_gpu_va(vertex_buffer)
                    };

                    let vk_itype = self.device.index_type(index_format, vk_flags, wants_update);
                    let ib_va = if index_format == ROCKSTAR_MESHLET_IFMT {
                        let args = DecodeMeshletIbArgs {
                            src_ib: to_gpu_va(index_buffer),
                            dst_ib: 0,
                            tri_count: prim_count,
                            vertex_count,
                            flip_winding: u32::from(flip_winding),
                            src_bytes: available_input(index_buffer & !3, MESHLET_IB_MOST, self.title_memory) as u32,
                        };
                        meshlets.push(Meshlets { geometry: vk_geoms.len(), short: vk_itype == VK_INDEX_TYPE_UINT16, args });
                        0
                    } else if vk_itype == VK_INDEX_TYPE_NONE_KHR {
                        0
                    } else {
                        to_gpu_va(index_buffer)
                    };

                    // VUID-vkCmdBuildAccelerationStructuresKHR-pInfos-03810: transformData.deviceAddress must be a multiple of 16.
                    let xfm_va = if transform3x4 != 0 && (transform3x4 & 15) != 0 {
                        let dst_va = self.staging.alloc_pinned(48, pinned)?;
                        let args = CopyDwordsArgs {
                            src_va: to_gpu_va(transform3x4),
                            dst_va,
                            count: 12,
                            _pad: 0,
                        };
                        self.pipelines
                            .dispatch(cmd, PrepKernel::CopyDwords, &args, 1)?;
                        self.stats.transform_copies.add(1);
                        decode.dispatched = true;
                        dst_va
                    } else {
                        to_gpu_va(transform3x4)
                    };

                    let vb_stride = fetch_stride(vertex_format, vk_vfmt, eff_stride);
                    let data = triangles_data(vk_vfmt, vb_va, vb_stride, vertex_count - 1, vk_itype, ib_va, xfm_va);
                    vk_geoms.push(triangles(flags, data));
                    build_ranges.push(build_range(prim_count));
                    if updatable {
                        layout.push(GeometryLayout::Triangles {
                            primitives: prim_count,
                            flags: vk_geometry_flags(flags),
                            format: vk_vfmt,
                            vertices: vertex_count,
                            index_type: vk_itype,
                            transformed: xfm_va != 0,
                            decoded: vertex_format == ROCKSTAR_QUANT24_VFMT,
                        });
                    }
                }
                OwnedGeometry::Aabbs {
                    flags,
                    count,
                    start_address,
                    stride,
                } => {
                    if count == 0 || start_address == 0 {
                        continue;
                    }
                    parts = None;
                    let prim = count.min(u64::from(u32::MAX)) as u32;
                    vk_geoms.push(aabbs(flags, to_gpu_va(start_address), stride));
                    build_ranges.push(build_range(prim));
                    if updatable {
                        layout.push(GeometryLayout::Aabbs { primitives: prim, flags: vk_geometry_flags(flags) });
                    }
                }
            }
        }

        if vk_geoms.is_empty() {
            let when = self.remap.lock().tick();
            self.gones.note(build.dest_va, Gone::Nothing { asked: build.geometries.len() as u32 }, when);
            return Ok(None);
        }

        let prim_counts: Vec<u32> = build_ranges.iter().map(|r| r.primitiveCount).collect();
        let vk_flags = if build.is_rehydrate && self.device.ctx.host().gfx11_0()
            && !wants_update && !updatable && build.postbuild.is_empty()
            && prim_counts.iter().map(|&n| u64::from(n)).sum::<u64>() > 4
        {
            (vk_flags & !VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR)
                | VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR
        } else {
            vk_flags
        };
        let src_key = build.source_key();
        let src_entry = self.blases.get(&src_key);
        let can_update = self.can_refit(
            build,
            src_key,
            vk_flags,
            src_entry.map(|e| (e.as_obj.as_ref(), e.vk_flags)),
            |old| matches!(old, UpdateLayout::Blas(had) if refits(&had.geometries, &layout)),
        )?;
        let scratch = kept_scratch(build, can_update);
        let refit = src_entry.filter(|_| can_update);
        let src_as_opt = refit.map(|e| Arc::clone(&e.as_obj));
        let src_history = refit.map(|e| e.history);
        let src_compacted_slot = refit.and_then(|e| e.compacted_slot.clone());
        let src_size = src_entry.map(|e| e.as_obj.size);

        let source = src_as_opt.as_ref().map_or(VK_NULL_HANDLE, |s| s.handle);
        let info = build_info(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, vk_flags, can_update, source, &vk_geoms);
        let (needed_as, scratch_size) = needs(&self.device.build_sizes(&info, &prim_counts)?, can_update);
        // BuildSizes ignores `srcAccelerationStructure` and returns the uncompacted size; a compacted update stays within its `src.size`.
        let dst_needed = match (&src_as_opt, &src_history) {
            (Some(src), Some(h)) if h.compacted_since_build && needed_as <= h.initial_size => {
                src.size
            }
            _ => needed_as,
        };
        if !build.is_rehydrate {
            let key = PrebuildKey::blas(&vk_geoms, &prim_counts, vk_flags);
            self.within_budget(&key, can_update, build.dest_va, (needed_as, dst_needed), (scratch, scratch_size))?;
        }

        let in_place = can_update
            && validate_update_placement(false, build.dest_va, src_key, src_size.unwrap(), dst_needed)?;
        // The console updates in place too, so the title keeps other queues from tracing the source meanwhile.
        let changes = |src: &OwnedAs| !self.records || switches::UPDATE_IN_PLACE.on() && !src.shared.load(Ordering::Relaxed);
        let measure = self.records
            && switches::COMPACT.on()
            && build.postbuild.is_empty()
            && vk_flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR != 0
            && !updatable
            && dst_needed >= COMPACT_FLOOR;
        let dst_as = if let Some(src) = src_as_opt.as_ref().filter(|src| in_place && changes(src)) {
            self.pace.in_place += u32::from(self.records);
            Arc::clone(src)
        } else {
            let recorded = if let Some(src) = &src_as_opt {
                src.layout.clone()
            } else if updatable {
                UpdateLayout::Blas(Arc::new(BlasLayout { geometries: layout.into_vec().into(), indices: OnceLock::new() }))
            } else {
                UpdateLayout::Fixed
            };
            self.create_as_for_va(
                build.dest_va,
                VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                dst_needed,
                build.is_rehydrate,
                measure,
            )?.with_layout(recorded)
        };
        let keeps = self.place_indices(meshlets, src_as_opt.as_ref(), &mut vk_geoms, pinned, decode)?;

        let scratch_va = if build.is_rehydrate {
            0
        } else {
            self.title_scratch(scratch, scratch_size)
                .unwrap_or(0)
        };

        Ok(Some(PreparedBlas {
            build,
            vk_geoms,
            build_ranges,
            vk_flags,
            can_update,
            src_as_opt,
            src_history,
            src_compacted_slot,
            dst_as,
            scratch_va,
            scratch_size,
            measure,
            keeps,
            bounds: parts.filter(|p| !p.is_empty()).map_or(near::Bounds::Unknown, |p| near::Bounds::Waiting(p.into())),
        }))
    }

    /// Has the meshlets' indices decoded into memory for this list alone, or for an update, once for all that follow.
    fn place_indices(
        &mut self,
        meshlets: Vec<Meshlets>,
        updated: Option<&Arc<OwnedAs>>,
        geometries: &mut [VkAccelerationStructureGeometryKHR],
        pinned: &mut PinnedResources,
        decode: &mut DecodeBatch,
    ) -> Result<Option<KeptIndices>, String> {
        if meshlets.is_empty() {
            return Ok(None);
        }
        let layout = match updated.map(|src| &src.layout) {
            Some(UpdateLayout::Blas(layout)) if switches::KEEP_INDICES.on() => Some(layout),
            _ => None,
        };
        let mut set = |geometry: usize, va: u64| {
            geometries[geometry].geometry.triangles.indexData = VkDeviceOrHostAddressConstKHR { deviceAddress: va };
        };
        let kept = layout.and_then(|layout| layout.indices.get());
        if let Some(kept) = kept.filter(|kept| kept.sent.load(Ordering::Relaxed) && kept.at.len() == meshlets.len()) {
            meshlets.iter().zip(&kept.at).for_each(|(m, &va)| set(m.geometry, va));
            self.pace.indices_kept += meshlets.len() as u32;
            return Ok(None);
        }
        self.pace.indices_decoded += meshlets.len() as u32;
        let slice = match layout.filter(|_| kept.is_none()) {
            Some(_) => Some(self.index_pool.take(meshlets.iter().map(|m| m.bytes().next_multiple_of(16)).sum())?),
            None => None,
        };
        let mut next = slice.as_ref().map_or(0, |slice| slice.va);
        let mut at = Vec::with_capacity(meshlets.len());
        for mut m in meshlets {
            let va = if slice.is_some() {
                let va = next;
                next += m.bytes().next_multiple_of(16);
                va
            } else {
                self.staging.alloc_pinned(m.bytes(), pinned)?
            };
            set(m.geometry, va);
            at.push(va);
            m.args.dst_ib = va;
            if m.short {
                pengvin_probe::tally!("ray tracing: meshlet index bytes saved", m.bytes());
                decode.short_indices.push(m.args);
            } else {
                decode.indices.push(m.args);
            }
        }
        Ok(slice.map(|slice| KeptIndices { at, held: Arc::new(slice), sent: Arc::default() }))
    }

    fn say_flags(&mut self, build: &OwnedBuild) {
        if self.records && self.flags_said.insert((build.flags, build.is_tlas, build.is_rehydrate)) {
            tracing::info!(
                flags = format_args!("{:#x}", build.flags),
                top = build.is_tlas,
                prebuilt = build.is_rehydrate,
                "host_rt: the title builds structures with these flags"
            );
        }
    }

    /// The card is done with these copies, so nothing recorded or sent from here on has to wait for them.
    fn take_compacted(&mut self, pinned: &mut PinnedResources) {
        let done: Vec<_> = self.compacted.extract_if(.., |c| Arc::strong_count(&c.list) == 1).collect();
        for Compacted { va, from, to, sent, .. } in done {
            let Some(from) = from.upgrade() else { continue };
            let Some(e) = self.blases.get(&va).filter(|e| !e.left && Arc::ptr_eq(&e.as_obj, &from)) else { continue };
            if !sent.load(Ordering::Relaxed) {
                let asked = crate::d3d12x::backend::presents_completed();
                self.measured.push_back(Measured { va, structure: Arc::downgrade(&from), asked });
                continue;
            }
            let (flags, bounds) = (e.vk_flags, e.bounds.clone());
            let history = BlasHistory { compacted_since_build: true, ..e.history };
            self.pace.compacted(CompactOutcome::Shrunk, from.size, to.size);
            self.insert_blas((0, 0), va, to, flags, None, history, bounds, pinned);
        }
    }

    /// Copies the structures the card has measured into ones of their compacted size, a step a frame.
    fn compact_measured(&mut self, cmd: VkCommandBuffer, pinned: &mut PinnedResources) {
        self.take_compacted(pinned);
        let now = crate::d3d12x::backend::presents_completed();
        if self.measured.is_empty() || self.compacted_at == now || !switches::COMPACT.on() || !ray_tracing() {
            return;
        }
        let Some(cmd_copy) = self.device.ctx.dev.cmd_copy_acceleration_structure_khr else { return };
        self.compacted_at = now;
        let step = if crate::um::pressed() {
            COMPACT_STEP_PRESSED
        } else if self.as_pool_young.stats().1 > 64 << 20 {
            COMPACT_STEP_BEHIND
        } else {
            COMPACT_STEP
        };
        let mut moved = 0;
        let (sent, list) = (Arc::new(AtomicBool::new(false)), Arc::new(()));
        for _ in 0..self.measured.len().min(COMPACT_LOOKS) {
            let Some(next) = self.measured.pop_front() else { break };
            let Some(src) = next.structure.upgrade() else { continue };
            let Some(e) = self.blases.get(&next.va).filter(|e| !e.left && Arc::ptr_eq(&e.as_obj, &src)) else { continue };
            let Some(slot) = &e.compacted_slot else { continue };
            if now.wrapping_sub(next.asked) < COMPACT_AFTER {
                self.measured.push_front(next);
                break;
            }
            let measured = slot.read_size();
            if measured == 0 {
                self.measured.push_back(Measured { asked: now, ..next });
                continue;
            }
            if moved != 0 && moved + src.size > step {
                self.measured.push_front(next);
                break;
            }
            let size = measured.max(256).next_multiple_of(256);
            if size >= src.size {
                continue;
            }
            let dst = match create_as_in_pool(self.device.ctx, &self.as_pool, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, size) {
                Ok(mut made) => {
                    made.title_bytes = src.title_bytes;
                    made.with_layout(src.layout.clone())
                }
                Err(why) => {
                    tracing::warn!("host_rt: BLAS {:#x} stays as large as it was built: {why}", next.va);
                    break;
                }
            };
            if moved == 0 {
                self.device.order_builds(cmd);
            }
            moved += src.size;
            crate::d3d12x::pass_time::inner(cmd, crate::d3d12x::pass_time::Inner::Structures);
            unsafe { cmd_copy(cmd, &copy_info(src.handle, dst.handle, VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR)) };
            pinned.push_as(src);
            pinned.push_as(Arc::clone(&dst));
            let (sent, list) = (Arc::clone(&sent), Arc::clone(&list));
            self.compacted.push(Compacted { va: next.va, from: next.structure, to: dst, sent, list });
        }
        if moved != 0 {
            self.device.order_builds(cmd);
            self.remap.lock().when_sent(cmd, sync::turn(cmd), sent);
            pinned.done.push(list);
        }
    }

    /// The card faults on an address past the title's memory, and would end the run.
    fn inputs_in_reach(&self, build: &OwnedBuild) -> Result<(), String> {
        let mut outside = None;
        if self.records {
            steps::input_ranges(build, |what, at, bytes| {
                if crate::um::title_buffer_at(at, bytes).is_none() {
                    outside = Some(format!("{what} at {at:#x} + {bytes:#x}B are outside the title's memory"));
                }
            });
        }
        outside.map_or(Ok(()), |why| {
            tracing::error!("host_rt: build at {:#x} refused: {why}", build.dest_va);
            Err(why)
        })
    }

    fn bounds_part(
        &mut self,
        form: near::Form,
        (vertices, count, stride, transform): (u64, u32, u32, u64),
        pinned: &mut PinnedResources,
        decode: &mut DecodeBatch,
    ) -> Result<near::Part, String> {
        let data = form.words();
        let words = 1 + data + if transform != 0 { 12 } else { 0 };
        let (buf, offset, retired) = self.bounds.alloc_batch(words.div_ceil(2) as usize)?;
        if let Some(r) = retired {
            pinned.push_buf(r);
        }
        pinned.push_buf(Arc::clone(&buf));
        let at = buf.device_address + offset;
        match form {
            near::Form::Quant24 => decode.bounds.push(CopyDwordsArgs { src_va: to_gpu_va(vertices.wrapping_sub(32)), dst_va: at + 4, count: data, _pad: 0 }),
            near::Form::Extremes => decode.extremes.push(VertexExtremesArgs { src_vb: to_gpu_va(vertices), dst: at + 4, vertex_count: count, stride }),
        }
        if transform != 0 {
            decode.bounds.push(CopyDwordsArgs { src_va: to_gpu_va(transform), dst_va: at + 4 + u64::from(data) * 4, count: 12, _pad: 0 });
        }
        let one = match &self.bounds_one {
            Some(slot) => slot.buf.device_address + slot.offset,
            None => {
                let (buf, offset, _) = self.bounds.alloc_batch(1)?;
                unsafe { buf.mapped.add(offset as usize).cast::<u32>().write_volatile(near::MARK) };
                let va = buf.device_address + offset;
                self.bounds_one = Some(CompactedSizeSlot { buf, offset });
                va
            }
        };
        decode.marks.push(CopyDwordsArgs { src_va: one, dst_va: at, count: 1, _pad: 0 });
        Ok(near::Part { slot: CompactedSizeSlot { buf, offset }, form, transformed: transform != 0 })
    }

    fn decode_rows<T: Copy>(
        &mut self,
        cmd: VkCommandBuffer,
        pinned: &mut PinnedResources,
        rows: &mut Vec<T>,
        single: PrepKernel,
        batch: PrepKernel,
        count: impl Fn(&T) -> u32,
    ) -> Result<u64, String> {
        let groups = |row: &T| count(row).div_ceil(64);
        let bucket = |row: &T| {
            let width = groups(row);
            let step = (width.next_power_of_two() / 8).max(1);
            (width + step - 1) & !(step - 1)
        };
        let mut dispatched = 0;
        rows.sort_unstable_by_key(bucket);
        for size in rows.chunk_by(|a, b| bucket(a) == bucket(b)) {
            for jobs in size.chunks(65_535) {
                let bytes = std::mem::size_of_val(jobs);
                if jobs.len() > 1
                    && let Ok(pipe) = self.pipelines.pipeline(batch)
                    && let Ok((va, buf)) = self.decode_tables.alloc(bytes as u64, 16)
                    && !buf.mapped.is_null()
                {
                    let offset = (va - buf.device_address) as usize;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            jobs.as_ptr().cast::<u8>(),
                            buf.mapped.add(offset),
                            bytes,
                        );
                    }
                    pinned.push_buf(buf);
                    let width = jobs.iter().map(groups).max().unwrap();
                    self.pipelines.dispatch_grid(cmd, pipe, &va, width, jobs.len() as u32);
                    dispatched += 1;
                } else {
                    let pipe = self.pipelines.pipeline(single)?;
                    for job in jobs {
                        self.pipelines.dispatch_pipeline(cmd, pipe, job, groups(job));
                        dispatched += 1;
                    }
                }
            }
        }
        rows.clear();
        Ok(dispatched)
    }

    fn dispatch_decode(
        &mut self,
        cmd: VkCommandBuffer,
        pinned: &mut PinnedResources,
        decode: &mut DecodeBatch,
    ) -> Result<(), String> {
        if !decode.vertices.is_empty() {
            let dispatched = self.decode_rows(
                cmd,
                pinned,
                &mut decode.vertices,
                PrepKernel::DecodeQuant24,
                PrepKernel::Quant24Batch,
                |v| v.vertex_count,
            )?;
            self.stats.quant24_dispatches.add(dispatched);
        }
        self.decode_rows(cmd, pinned, &mut decode.bounds, PrepKernel::CopyDwords, PrepKernel::CopyDwordsBatch, |c| c.count)?;
        self.decode_rows(cmd, pinned, &mut decode.extremes, PrepKernel::VertexExtremes, PrepKernel::VertexExtremesBatch, |_| EXTREMES_THREADS)?;
        for (rows, single, batch) in [
            (&mut decode.short_indices, PrepKernel::DecodeMeshletIb16, PrepKernel::MeshletBatch16),
            (&mut decode.indices, PrepKernel::DecodeMeshletIb, PrepKernel::MeshletBatch),
        ] {
            if !rows.is_empty() {
                let dispatched = self.decode_rows(cmd, pinned, rows, single, batch, |m| m.tri_count)?;
                self.stats.meshlet_dispatches.add(dispatched);
            }
        }
        Ok(())
    }

    fn flush_blas_batch(
        &mut self,
        cmd: VkCommandBuffer,
        prepared: &mut Vec<PreparedBlas<'_>>,
        decode: &mut DecodeBatch,
        sub: u64,
        held: &mut Option<ListScratch>,
        pinned: &mut PinnedResources,
    ) -> Result<(), String> {
        if prepared.is_empty() {
            return Ok(());
        }
        let cmd_build = self
            .device
            .ctx
            .dev
            .cmd_build_acceleration_structures_khr
            .ok_or("missing vkCmdBuildAccelerationStructuresKHR")?;

        let align = self.device.scratch_align;
        let need = prepared
            .iter()
            .filter(|p| p.scratch_va == 0)
            .fold(0u64, |at, p| {
                at.next_multiple_of(align).saturating_add(p.scratch_size)
            });
        if need != 0 {
            let base = match self.scratch_room(held, need, pinned) {
                Ok(base) => base,
                Err(why) => {
                    self.drop_all_unbuilt(cmd, prepared);
                    return Err(why);
                }
            };
            let mut at = 0u64;
            for p in prepared.iter_mut().filter(|p| p.scratch_va == 0) {
                at = at.next_multiple_of(align);
                p.scratch_va = base + at;
                at += p.scratch_size;
            }
        }

        let infos: Vec<VkAccelerationStructureBuildGeometryInfoKHR> = prepared
            .iter()
            .map(|p| VkAccelerationStructureBuildGeometryInfoKHR {
                dstAccelerationStructure: p.dst_as.handle,
                scratchData: VkDeviceOrHostAddressKHR {
                    deviceAddress: p.scratch_va,
                },
                ..build_info(
                    VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                    p.vk_flags,
                    p.can_update,
                    p.src_as_opt.as_ref().map_or(VK_NULL_HANDLE, |s| s.handle),
                    &p.vk_geoms,
                )
            })
            .collect();
        let range_ptrs: Vec<*const VkAccelerationStructureBuildRangeInfoKHR> =
            prepared.iter().map(|p| p.build_ranges.as_ptr()).collect();

        for p in prepared.iter() {
            pinned.push_as(Arc::clone(&p.dst_as));
            pinned.slices.extend(p.keeps.as_ref().map(|kept| Arc::clone(&kept.held)));
            if let Some(src) = &p.src_as_opt
                && !Arc::ptr_eq(src, &p.dst_as)
            {
                pinned.push_as(Arc::clone(src));
            }
            steps::reach(p.build, placed(&p.dst_as), p.src_as_opt.as_deref().map(placed), (p.scratch_va, p.scratch_size));
        }

        // Refuse overlapping in-place structures before submit: within a batch, and an UPDATE over another live one.
        let batch_in_place: Vec<(usize, u64, u64, bool)> = prepared
            .iter()
            .enumerate()
            .filter(|(_, p)| p.dst_as.is_in_place())
            .map(|(k, p)| (k, p.dst_as.bda, p.dst_as.size, p.build.wants_update()))
            .collect();
        if !batch_in_place.is_empty()
            && let Err(why) = self.in_place_overlaps(&batch_in_place)
        {
            tracing::error!("host_rt: BLAS batch refused before submit: {why}");
            prepared.clear();
            return Err(why);
        }
        if decode.waiting() {
            trail::within(cmd, *b"RTDC", || prepared.len() as u32);
            if let Err(why) = self.dispatch_decode(cmd, pinned, decode) {
                self.drop_all_unbuilt(cmd, prepared);
                return Err(why);
            }
            unsafe {
                self.device.ctx.order(
                    cmd,
                    (
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                        VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    ),
                    (
                        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT,
                    ),
                )
            }
            let marked =
                self.decode_rows(cmd, pinned, &mut decode.marks, PrepKernel::CopyDwords, PrepKernel::CopyDwordsBatch, |c| c.count);
            if let Err(why) = marked {
                self.drop_all_unbuilt(cmd, prepared);
                return Err(why);
            }
            decode.dispatched = false;
        }

        crate::d3d12x::pass_time::inner(cmd, crate::d3d12x::pass_time::Inner::Structures);
        trail::within(cmd, *b"BLAS", || blas_kinds(prepared));
        unsafe { cmd_build(cmd, infos.len() as u32, infos.as_ptr(), range_ptrs.as_ptr()) };
        self.stats.vk_blas_calls.add(1);
        if pengvin_probe::ON && pengvin_probe::attached() {
            let mut updates = 0;
            let mut rehydrated = 0;
            let mut scratch = 0;
            let mut primitives = 0;
            for p in prepared.iter() {
                updates += u32::from(p.can_update);
                rehydrated += u32::from(p.build.is_rehydrate);
                scratch += p.scratch_size;
                primitives += p.build_ranges.iter().map(|r| u64::from(r.primitiveCount)).sum::<u64>();
            }
            crate::vk::probe::ray_build(cmd, false, prepared.len() as u32, updates, rehydrated, primitives, scratch);
            if rehydrated as usize == prepared.len() {
                pengvin_probe::tally!("ray tracing: structures rehydrated", prepared.len());
                pengvin_probe::tally!("ray tracing: primitives rehydrated", primitives);
                pengvin_probe::tally!("ray tracing: rehydrate scratch bytes", need);
            }
        }

        // Orders only post-build queries and same-batch TLAS builds; the title's own barriers order compute readers.
        self.device.order_builds(cmd);

        let any_postbuild = prepared.iter().any(|p| p.measure || !p.build.postbuild.is_empty());
        let mut compacted_slots = if any_postbuild {
            trail::within(cmd, *b"RTPB", || prepared.len() as u32);
            let items: Vec<PostbuildItem<'_>> = prepared
                .iter()
                .map(|p| PostbuildItem {
                    dst_as: &p.dst_as,
                    vk_flags: p.vk_flags,
                    postbuild: &p.build.postbuild,
                    measure: p.measure,
                })
                .collect();
            self.record_postbuild_batch(cmd, &items, sub, pinned).into_iter()
        } else {
            Vec::new().into_iter()
        };
        if any_postbuild {
            unsafe {
                self.device.ctx.order(
                    cmd,
                    (
                        VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                        VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    ),
                    (
                        VK_PIPELINE_STAGE_2_HOST_BIT
                            | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                            | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT
                            | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                        VK_ACCESS_2_HOST_READ_BIT
                            | VK_ACCESS_2_SHADER_READ_BIT
                            | VK_ACCESS_2_TRANSFER_READ_BIT
                            | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                    ),
                )
            }
        }

        let turn = sync::turn(cmd);
        for p in prepared.drain(..) {
            self.pace.bottom(p.can_update);
            if p.can_update {
                self.stats.blas_updates.add(1);
            } else if p.build.is_rehydrate {
                self.stats.blas_rehydrates.add(1);
            } else {
                self.stats.blas_builds.add(1);
            }
            let title_bytes = known_bytes(&p.dst_as);
            let history = p.src_history.map_or(
                BlasHistory { initial_size: p.dst_as.size, compacted_since_build: false, title_bytes },
                |had| BlasHistory { title_bytes, ..had },
            );
            if let (Some(kept), UpdateLayout::Blas(layout)) = (p.keeps, &p.dst_as.layout) {
                self.remap.lock().when_sent(cmd, turn, Arc::clone(&kept.sent));
                let _ = layout.indices.set(kept);
            }
            let compacted_slot = compacted_slots.next().flatten().or(p.src_compacted_slot);
            if p.measure && compacted_slot.is_some() {
                let asked = crate::d3d12x::backend::presents_completed();
                self.measured.push_back(Measured { va: p.build.dest_va, structure: Arc::downgrade(&p.dst_as), asked });
            }
            self.insert_blas(
                (cmd, turn),
                p.build.dest_va,
                p.dst_as,
                p.vk_flags,
                compacted_slot,
                history,
                p.bounds,
                pinned,
            );
        }
        Ok(())
    }

    fn lands_clear(&self, p: &PreparedBlas<'_>) -> Result<(), String> {
        if !p.build.wants_update() || !p.dst_as.is_in_place() {
            return Ok(());
        }
        self.in_place_overlaps(&[(0, p.dst_as.bda, p.dst_as.size, true)])
    }

    fn in_place_overlaps(&self, batch: &[(usize, u64, u64, bool)]) -> Result<(), String> {
        let in_place = |e: &BlasEntry| e.as_obj.is_in_place().then_some(e.as_obj.size);
        check_in_place_overlaps_indexed(&self.blases, in_place, &self.tlases.in_place, batch)
    }

    fn record_postbuild_batch(
        &mut self,
        cmd: VkCommandBuffer,
        items: &[PostbuildItem<'_>],
        sub: u64,
        pinned: &mut PinnedResources,
    ) -> Vec<Option<CompactedSizeSlot>> {
        let cmd_write = self.device.ctx.dev.cmd_write_acceleration_structures_properties_khr;
        let mut compacted_slots: Vec<Option<CompactedSizeSlot>> = vec![None; items.len()];

        struct CompactedReq {
            item_idx: usize,
            handle: VkAccelerationStructureKHR,
            dest_buffers: Vec<u64>,
        }
        struct SerializationReq {
            handle: VkAccelerationStructureKHR,
            dest_buffer: u64,
        }

        let mut compacted_reqs: Vec<CompactedReq> = Vec::new();
        let mut serialization_reqs: Vec<SerializationReq> = Vec::new();

        for (item_idx, item) in items.iter().enumerate() {
            let mut item_compacted_dests = item.measure.then(Vec::<u64>::new);
            for &(dest_buffer, info_type) in item.postbuild {
                match info_type {
                    D3D12_POSTBUILD_COMPACTED_SIZE => {
                        if (item.vk_flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR)
                            == 0
                        {
                            self.device.write_title(cmd, dest_buffer, 8, 0, item.dst_as.size);
                            continue;
                        }
                        let dests = item_compacted_dests.get_or_insert_with(Vec::new);
                        if dest_buffer != 0 {
                            dests.push(dest_buffer);
                        }
                    }
                    D3D12_POSTBUILD_SERIALIZATION => {
                        serialization_reqs.push(SerializationReq {
                            handle: item.dst_as.handle,
                            dest_buffer,
                        });
                    }
                    D3D12_POSTBUILD_CURRENT_SIZE => {
                        if self.device.write_title(cmd, dest_buffer, 8, 0, item.dst_as.size) {
                            self.stats.postbuild_queries.add(1);
                        }
                    }
                    _ => {}
                }
            }
            if let Some(dest_buffers) = item_compacted_dests {
                compacted_reqs.push(CompactedReq {
                    item_idx,
                    handle: item.dst_as.handle,
                    dest_buffers,
                });
            }
        }

        let Some(cmd_write) = cmd_write else {
            return compacted_slots;
        };
        for chunk in compacted_reqs.chunks(pool::QUERY_SLAB_CAP as usize) {
            let handles: Vec<VkAccelerationStructureKHR> = chunk.iter().map(|r| r.handle).collect();
            let Some((slot_buf, base_off)) = self.query_round(
                cmd,
                cmd_write,
                VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                &handles,
                sub,
                pinned,
            ) else {
                continue;
            };
            let mut copies = Vec::new();
            for (i, req) in chunk.iter().enumerate() {
                let src_off = base_off + (i as u64) * 8;
                compacted_slots[req.item_idx] = Some(CompactedSizeSlot { buf: Arc::clone(&slot_buf), offset: src_off });
                copies.extend(req.dest_buffers.iter().map(|&dest| (src_off, dest)));
            }
            self.copy_slots_to_title(cmd, &slot_buf, copies);
            pinned.push_buf(slot_buf);
        }

        for chunk in serialization_reqs.chunks(pool::QUERY_SLAB_CAP as usize) {
            let handles: Vec<VkAccelerationStructureKHR> = chunk.iter().map(|r| r.handle).collect();
            let Some((slot_buf, base_off)) = self.query_round(
                cmd,
                cmd_write,
                VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR,
                &handles,
                sub,
                pinned,
            ) else {
                continue;
            };
            let copies = chunk
                .iter()
                .enumerate()
                .filter(|(_, req)| req.dest_buffer != 0)
                .map(|(i, req)| (base_off + (i as u64) * 8, req.dest_buffer));
            self.copy_slots_to_title(cmd, &slot_buf, copies);
            for req in chunk.iter().filter(|req| req.dest_buffer != 0) {
                self.device.write_title(cmd, req.dest_buffer, 16, 8, 0);
            }
            pinned.push_buf(slot_buf);
        }

        compacted_slots
    }

    fn query_round(
        &mut self,
        cmd: VkCommandBuffer,
        cmd_write: PFN_vkCmdWriteAccelerationStructuresPropertiesKHR,
        query_type: u32,
        handles: &[VkAccelerationStructureKHR],
        sub: u64,
        pinned: &mut PinnedResources,
    ) -> Option<(Arc<crate::vk::VkBufferAlloc>, u64)> {
        let n = handles.len() as u32;
        let slots = self
            .query_pools
            .alloc(query_type, n)
            .and_then(|(slab, first_q)| self.compacted_sizes.alloc_batch(handles.len()).map(|s| (slab, first_q, s)));
        let (slab, first_q, (slot_buf, base_off, retired)) = match slots {
            Ok(got) => got,
            Err(why) => {
                self.stats.failures.fetch_add(1, Ordering::Relaxed);
                if !self.postbuild_failure_said {
                    self.postbuild_failure_said = true;
                    tracing::warn!(%why, queries = n, "host_rt: a postbuild the title asked for is not written: no query or result slot was to be had");
                }
                return None;
            }
        };
        if let Some(r) = retired {
            self.retirement.retire(sub, r);
        }
        let ctx = self.device.ctx;
        unsafe {
            (ctx.dev.cmd_reset_query_pool)(cmd, slab.pool, first_q, n);
            cmd_write(cmd, n, handles.as_ptr(), query_type, slab.pool, first_q);
            (ctx.dev.cmd_copy_query_pool_results)(
                cmd,
                slab.pool,
                first_q,
                n,
                slot_buf.buffer,
                base_off,
                8,
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
            );
        }
        pinned.push_query_slab(slab);
        self.stats.postbuild_queries.add(u64::from(n));
        Some((slot_buf, base_off))
    }

    fn copy_slots_to_title(&self, cmd: VkCommandBuffer, slot_buf: &crate::vk::VkBufferAlloc, copies: impl IntoIterator<Item = (u64, u64)>) {
        let mut by_dst_buf: Vec<(VkBuffer, Vec<VkBufferCopy>)> = Vec::new();
        for (src_off, dest) in copies {
            let Some((dst_buf, dst_off)) = crate::um::title_buffer_at(dest, 8) else {
                continue;
            };
            let region = VkBufferCopy { srcOffset: src_off, dstOffset: dst_off, size: 8 };
            match by_dst_buf.iter_mut().find(|(b, _)| *b == dst_buf) {
                Some((_, regions)) => match regions.last_mut() {
                    Some(last) if last.srcOffset + last.size == src_off && last.dstOffset + last.size == dst_off => {
                        last.size += 8;
                    }
                    _ => regions.push(region),
                },
                None => by_dst_buf.push((dst_buf, vec![region])),
            }
        }
        if by_dst_buf.is_empty() {
            return;
        }
        unsafe {
            self.device.ctx.order(
                cmd,
                (
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT,
                ),
                (
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_READ_BIT,
                ),
            )
        }
        for (dst_buf, regions) in &by_dst_buf {
            unsafe {
                (self.device.ctx.dev.cmd_copy_buffer)(cmd, slot_buf.buffer, *dst_buf, regions.len() as u32, regions.as_ptr());
            }
        }
    }

    /// Clones the next `MOVE_STEP` of pooled structures to where `on_card` wants them; `insert_blas` repoints the TLAS remap at each clone.
    fn move_pooled(&mut self, cmd: VkCommandBuffer, rays: bool, pinned: &mut PinnedResources) {
        let placed = (rays, self.near.generation());
        if self.settled == Some(placed) {
            return;
        }
        if rays {
            self.blases.values_mut().for_each(|e| e.ram_copy = None);
        }
        let Some(cmd_copy) = self.device.ctx.dev.cmd_copy_acceleration_structure_khr else {
            return;
        };
        let pooled = self
            .blases
            .iter()
            .filter(|(_, e)| !e.left)
            .filter_map(|(&va, e)| e.as_obj.in_ram().map(|ram| (va, e.as_obj.size, ram, self.on_card(rays, va))));
        let vas = to_move(pooled, MOVE_STEP);
        if vas.is_empty() {
            self.settled = Some(placed);
            return;
        }
        self.settled = None;
        self.device.order_builds(cmd);
        let (mut count, mut bytes, mut to_card) = (0usize, 0u64, 0usize);
        for va in vas {
            let Some(e) = self.blases.get(&va) else { continue };
            let (src, flags, slot, history, bounds) = (Arc::clone(&e.as_obj), e.vk_flags, e.compacted_slot.clone(), e.history, e.bounds.clone());
            let card = self.on_card(rays, va);
            if !card && let Some(ram) = e.ram_copy.clone() {
                count += 1;
                pinned.push_as(src);
                self.insert_blas((cmd, sync::turn(cmd)), va, ram, flags, slot, history, bounds, pinned);
                continue;
            }
            let dst = match create_as_in_pool(self.device.ctx, self.pool(card), VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, src.size) {
                Ok(mut made) => {
                    made.title_bytes = src.title_bytes;
                    made.with_layout(src.layout.clone())
                }
                Err(why) => {
                    tracing::warn!("host_rt: BLAS {va:#x} stays where it is: {why}");
                    break;
                }
            };
            crate::d3d12x::pass_time::inner(cmd, crate::d3d12x::pass_time::Inner::Structures);
            unsafe { cmd_copy(cmd, &copy_info(src.handle, dst.handle, VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR)) };
            (count, bytes, to_card) = (count + 1, bytes + src.size, to_card + usize::from(card));
            pinned.push_as(Arc::clone(&src));
            pinned.push_as(Arc::clone(&dst));
            self.insert_blas((cmd, sync::turn(cmd)), va, dst, flags, slot, history, bounds, pinned);
            if card && !rays && let Some(e) = self.blases.get_mut(&va) {
                e.ram_copy = Some(src);
            }
        }
        self.device.order_builds(cmd);
        let (card_slab_mib, ram_slab_mib) = (self.as_pool.stats().1 >> 20, self.as_pool_ram.stats().1 >> 20);
        let (to_ram, mib) = (count - to_card, bytes >> 20);
        if rays || !ray_tracing_loaded() {
            tracing::info!(to_card, to_ram, mib, card_slab_mib, ram_slab_mib, "host_rt: moved pooled BLAS");
        } else {
            tracing::debug!(to_card, to_ram, mib, card_slab_mib, ram_slab_mib, "host_rt: moved pooled BLAS near the camera");
        }
    }

    fn on_card(&self, rays: bool, blas: u64) -> bool {
        rays || self.near.has(blas)
    }

    /// The console builds a top tree over the one before, so the title has every reader of that one done by now.
    fn standing_top(&self, build: &OwnedBuild, vk_flags: VkFlags, bytes: u64) -> Option<Arc<OwnedAs>> {
        let fixed = vk_flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR == 0;
        let builds = self.records && switches::TOPS_IN_PLACE.on() && fixed && !build.wants_update();
        let top = self.tlases.get(&build.dest_va).filter(|top| builds && top.as_obj.size >= bytes)?;
        Some(Arc::clone(&top.as_obj))
    }

    /// Made even when no BLAS is live, so the instance pass always has a stats tail to count into.
    fn claim_table(&mut self, cmd: VkCommandBuffer) -> Result<(RemapTableBuf, u64), String> {
        let turn = sync::turn(cmd);
        let clocked = turn != 0 && sync::last_point(sync::GRAPHICS).is_some();
        let (room, shared) = {
            let ledger = self.remap.lock();
            let room = self.blases.len().max(ledger.visible());
            let shared = ledger.previous_tlas(cmd, turn)
                .filter(|_| clocked)
                .and_then(|t| t.next_tail(room));
            (room, shared)
        };
        let on_card = switches::CARD_TABLE.on() && (self.records || self.device.ctx.host().provider.shows_device_memory);
        let table = match shared.or_else(|| self.remap_pool.try_acquire(room, on_card)) {
            Some(t) => Ok(t),
            None => {
                self.collect_remap_stats();
                match self.remap_pool.try_acquire(room, on_card) {
                    Some(t) => Ok(t),
                    None => self.remap_pool.make(self.device.ctx, room, on_card),
                }
            }
        };
        Ok((table?, turn))
    }

    fn follow_top(&mut self, cmd: VkCommandBuffer, build: &OwnedBuild, rays: bool, vk_flags: VkFlags) -> Option<Followed> {
        let had = self.tops.remove(&build.dest_va);
        let ctx = self.device.ctx;
        let count = build.num_descs;
        let (room, wide) = self.device.moving_top(count)?;
        if !rays || self.records || !self.in_place_mode || build.wants_update() || !build.postbuild.is_empty() {
            return None;
        }
        let rows = tops::told(build.instance_descs_va, count).or_else(|| read_instances(build.instance_descs_va, count))?;
        let (turn, now) = (sync::turn(cmd), crate::d3d12x::backend::presents_completed());
        let due = had.as_ref().is_some_and(tops::Kept::aged) && self.tops_aged != now;
        let pace = had.as_ref().map(tops::Kept::pace).unwrap_or_default();
        let remap = Arc::clone(&self.remap);
        let mut ledger = remap.lock();
        let followed = match had {
            Some(mut kept) if !due => kept.follow(rows, ledger.standing(cmd, turn)).map(|()| kept),
            _ => Err(rows),
        };
        let (kept, scratch) = match followed {
            Ok(kept) => (kept, None),
            Err(rows) => {
                let bytes = top_bytes(&wide);
                let key = PrebuildKey::tlas(count, vk_flags);
                self.within_budget(&key, false, build.dest_va, (bytes, bytes), (0, 0)).ok()?;
                let geometry = instances(0);
                let info = build_info(
                    VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                    frame_flags(&wide),
                    false,
                    VK_NULL_HANDLE,
                    std::slice::from_ref(&geometry),
                );
                let (frame_bytes, scratch) = needs(&self.device.build_sizes(&info, &[room]).ok()?, false);
                let frame = create_as_in_pool(ctx, &self.as_pool, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, frame_bytes).ok()?;
                if due {
                    self.tops_aged = now;
                }
                let sent = Arc::new(AtomicBool::new(false));
                let kept = tops::Kept::new(Arc::new(frame), Arc::clone(&sent), rows, room, pace, ledger.standing(cmd, turn));
                ledger.when_sent(cmd, turn, sent);
                (kept, Some(scratch))
            }
        };
        drop(ledger);
        self.tops_said.add(scratch.is_some(), &kept);
        let made = if kept.room == room { wide } else { self.device.top_sizes(kept.room)? };
        let followed = Followed {
            frame: Arc::clone(&kept.frame),
            room: kept.room,
            bytes: top_bytes(&made),
            flags: frame_flags(&made),
            places: kept.places(),
            scratch,
        };
        self.tops.insert(build.dest_va, kept);
        Some(followed)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_moved(
        &mut self,
        cmd: VkCommandBuffer,
        build: &OwnedBuild,
        vk_flags: VkFlags,
        followed: Followed,
        pinned: &mut PinnedResources,
        pending: &mut PendingTlases,
    ) -> Result<Arc<OwnedAs>, String> {
        let Followed { frame, room, bytes, flags, places, scratch } = followed;
        let count = build.num_descs;
        let pipe = self.pipelines.pipeline(PrepKernel::RemapForTlas)?;
        let tlas = self
            .create_as_for_va(build.dest_va, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, bytes, false, false)?
            .with_layout(UpdateLayout::Tlas(count));
        let (places_va, places_buf) = self.decode_tables.alloc(size_of_val(&places[..]) as u64, 16)?;
        if places_buf.mapped.is_null() {
            return Err("no memory to tell the card where the instances go".into());
        }
        unsafe {
            let to = places_buf.mapped.add((places_va - places_buf.device_address) as usize);
            std::ptr::copy_nonoverlapping(places.as_ptr().cast::<u8>(), to, size_of_val(&places[..]));
        }
        pinned.push_buf(places_buf);
        let filled = if scratch.is_some() { room } else { count };
        let instances_va = self.staging.alloc_pinned(u64::from(filled.max(1)) * 64, pinned)?;
        let frame_build = match scratch {
            Some(bytes) => {
                let (scratch_va, scratch_buf) = self.scratch.alloc(bytes, self.device.scratch_align)?;
                pinned.push_buf(scratch_buf);
                Some(TopBuild {
                    geom: instances(instances_va),
                    info: VkAccelerationStructureBuildGeometryInfoKHR {
                        pGeometries: std::ptr::null(),
                        dstAccelerationStructure: frame.handle,
                        scratchData: VkDeviceOrHostAddressKHR { deviceAddress: scratch_va },
                        ..build_info(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, flags, false, VK_NULL_HANDLE, &[instances(0)])
                    },
                    range: build_range(room),
                })
            }
            None => None,
        };
        let (table, turn) = self.claim_table(cmd)?;
        steps::reach(build, placed(&tlas), None, (0, 0));

        let dest = tlas.bda..tlas.bda.saturating_add(tlas.size);
        let kept = frame.bda..frame.bda.saturating_add(frame.size);
        let descs = build.instance_descs_va..build.instance_descs_va.saturating_add(u64::from(count) * 64);
        let descs = std::slice::from_ref(&descs);
        if pending.builds.len() >= MAX_BLAS_BATCH || !pending.memory.admits(&dest, descs) || !pending.memory.admits(&kept, &[]) {
            self.flush_tlases(cmd, pending);
        }
        pending.memory.add(dest, descs);
        pending.memory.add(kept, &[]);

        table.pin(pinned);
        let args = RemapInstancesArgs {
            src_va: to_gpu_va(build.instance_descs_va),
            dst_va: instances_va,
            table_va: table.table_va(),
            stats_va: table.stats_va(),
            num_instances: count,
            table_mask: table.cap - 1,
            passthrough_unmapped: 0,
            near_radius: 0,
            room: filled,
            _pad: 0,
        };
        self.pipelines.dispatch_pipeline(cmd, pipe, &args, filled.div_ceil(64));
        pending.builds.push(PreparedTlas {
            to: build.dest_va,
            record: None,
            scratch: scratch.unwrap_or(0),
            remap: true,
            build: frame_build,
            refit: Some(VkTopRefitPENGVIN {
                frame: frame.bda,
                structure: tlas.bda,
                instances: instances_va,
                places: places_va,
                slotCount: room,
                instanceCount: count,
            }),
        });

        let top = Tlas { as_obj: Arc::clone(&tlas), vk_flags, compacted_slot: None, rays: true };
        self.insert_top((cmd, turn), build.dest_va, top, pinned);
        self.stats.tlas_builds.add(1);
        self.pace.top(scratch.is_none());
        pinned.push_as(frame);
        pinned.push_as(Arc::clone(&tlas));
        self.remap.lock().tlas(cmd, turn, build.dest_va, table, tlas.named.as_ref());
        Ok(tlas)
    }

    /// Everything that can fail comes first and records nothing, so a failed build leaves no instance pass or table.
    fn record_tlas(
        &mut self,
        cmd: VkCommandBuffer,
        build: &OwnedBuild,
        sub: u64,
        pinned: &mut PinnedResources,
        pending: &mut PendingTlases,
    ) -> Result<Arc<OwnedAs>, String> {
        self
            .device
            .ctx
            .dev
            .cmd_build_acceleration_structures_khr
            .ok_or("missing vkCmdBuildAccelerationStructuresKHR")?;

        self.inputs_in_reach(build)?;
        let (vk_flags, wants_update) = self.device.build_flags(build.flags, false);
        self.say_flags(build);
        let rays = ray_tracing();
        let near = !rays && ray_tracing_loaded();
        if near {
            let (blases, remap) = (&mut self.blases, &self.remap);
            self.near.look(build.dest_va, build.instance_descs_va, build.num_descs, Instant::now(), crate::d3d12x::crumbs::peek, |va| {
                let e = blases.get_mut(&va)?;
                let waiting = matches!(e.bounds, near::Bounds::Waiting(_));
                let known = e.bounds.known();
                if waiting && let Some(b) = known {
                    let code = near::reach_code(b);
                    for s in std::iter::once(&e.as_obj).chain(&e.ram_copy) {
                        s.reach.store(code, Ordering::Relaxed);
                    }
                    remap.lock().restamp(va, &e.as_obj);
                }
                known
            });
        } else {
            self.near.clear();
        }
        let num_inst = if rays || near { build.num_descs } else { 0 };
        // An update can read the previous result. A pool move changes the BLASes the remap sees.
        let single = wants_update || !build.postbuild.is_empty() || self.settled != Some((rays, self.near.generation()));
        if single {
            self.flush_tlases(cmd, pending);
        }
        self.move_pooled(cmd, rays, pinned);
        self.compact_measured(cmd, pinned);
        if let Some(followed) = self.follow_top(cmd, build, rays, vk_flags) {
            let moved = self.record_moved(cmd, build, vk_flags, followed, pinned, pending);
            if moved.is_err() {
                self.tops.remove(&build.dest_va);
            }
            return moved;
        }

        let src_key = build.source_key();
        let src_slot = self.tlases.get(&src_key);
        let source = src_slot.map(|s| (&*s.as_obj, s.vk_flags));
        let can_update = self.can_refit(
            build,
            src_key,
            vk_flags,
            source,
            |old| matches!(old, UpdateLayout::Tlas(n) if *n == num_inst),
        )?
            // A source built before the last switch has the other instance count: built in full instead.
            && tlas_updates_from(src_slot.map(|s| s.rays), rays) && !near;
        let scratch = kept_scratch(build, can_update);
        let refit = src_slot.filter(|_| can_update);
        let src_tlas_opt = refit.map(|s| Arc::clone(&s.as_obj));
        let src_compacted_slot = refit.and_then(|s| s.compacted_slot.clone());
        let source = src_tlas_opt.as_ref().map_or(VK_NULL_HANDLE, |s| s.handle);

        // The instances' address is set once the instance pass's output is allocated; build sizes do not read it.
        let sizes = self.device.build_sizes(
            &build_info(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, vk_flags, can_update, source, &[instances(0)]),
            &[num_inst],
        )?;
        let (needed_as, scratch_size) = needs(&sizes, can_update);
        let key = PrebuildKey::tlas(num_inst, vk_flags);
        self.within_budget(&key, can_update, build.dest_va, (needed_as, needed_as), (scratch, scratch_size))?;

        let tlas = if let Some(src) = &src_tlas_opt
            && validate_update_placement(true, build.dest_va, src_key, src.size, needed_as)?
            && !self.records
        {
            Arc::clone(src)
        } else if let Some(stands) = self.standing_top(build, vk_flags, needed_as) {
            self.pace.tops_in_place += 1;
            stands
        } else {
            // Room for the instances the next frames add, so that they are built in place too.
            let room = if self.records && switches::TOPS_IN_PLACE.on() { needed_as + needed_as / 8 } else { needed_as };
            self.create_as_for_va(
                build.dest_va,
                VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                room,
                false,
                false,
            )?.with_layout(UpdateLayout::Tlas(num_inst))
        };
        let record = self.record(build.dest_va, &tlas)?;
        let dest = tlas.bda..tlas.bda.saturating_add(tlas.size);
        let descs = build.instance_descs_va..build.instance_descs_va.saturating_add(u64::from(num_inst) * 64);
        let descs = std::slice::from_ref(&descs);
        let full = pending.builds.len() >= MAX_BLAS_BATCH
            || !pending.memory.admits(&dest, descs)
            || record.is_some() && pending.builds.iter().any(|p| p.to == build.dest_va);
        let title_scratch = scratch..scratch.saturating_add(scratch_size);
        let shared = !full && !pending.memory.admits(&title_scratch, &[]);
        let scratch_va = self.alloc_scratch(if shared { 0 } else { scratch }, scratch_size, pinned)?;

        let instance_pass = if num_inst > 0 && build.instance_descs_va != 0 {
            let pipe = self.pipelines.pipeline(PrepKernel::RemapForTlas)?;
            let remapped_bytes = u64::from(num_inst).saturating_mul(64);
            let dst_va = self.staging.alloc_pinned(remapped_bytes, pinned)?;
            let (table, turn) = self.claim_table(cmd)?;
            Some((pipe, dst_va, table, turn))
        } else {
            None
        };
        if tlas.is_in_place()
            && wants_update
            && let Err(why) = self.in_place_overlaps(&[(0, tlas.bda, tlas.size, true)])
        {
            tracing::error!("host_rt: TLAS update at {:#x} refused before submit: {why}", build.dest_va);
            return Err(why);
        }
        steps::reach(build, placed(&tlas), src_tlas_opt.as_deref().map(placed), (scratch_va, scratch_size));

        if full {
            self.flush_tlases(cmd, pending);
        }
        pending.memory.add(dest, descs);
        pending.memory.add(scratch_va..scratch_va.saturating_add(scratch_size), &[]);

        // Nothing below can fail but the publication, which `reserve` made sure of.
        let instances_gpu_va = if let Some((pipe, dst_va, table, _)) = &instance_pass {
            table.pin(pinned);
            // Never pass unbuilt/failed/freed addresses to RADV: only ledger-filled BLASes resolve, anything else is neutralized.
            let args = RemapInstancesArgs {
                src_va: to_gpu_va(build.instance_descs_va),
                dst_va: *dst_va,
                table_va: table.table_va(),
                stats_va: table.stats_va(),
                num_instances: num_inst,
                table_mask: table.cap - 1,
                passthrough_unmapped: 0,
                near_radius: if near { near::RADIUS.to_bits() } else { 0 },
                room: 0,
                _pad: 0,
            };
            self.pipelines
                .dispatch_pipeline(cmd, *pipe, &args, num_inst.div_ceil(64));
            *dst_va
        } else {
            0
        };
        let geom = instances(instances_gpu_va);
        let info = VkAccelerationStructureBuildGeometryInfoKHR {
            pGeometries: std::ptr::null(),
            dstAccelerationStructure: tlas.handle,
            scratchData: VkDeviceOrHostAddressKHR {
                deviceAddress: scratch_va,
            },
            ..build_info(
                VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                vk_flags,
                can_update,
                source,
                std::slice::from_ref(&geom),
            )
        };
        if let Some(src) = src_tlas_opt {
            pinned.push_as(src);
        }
        pending.builds.push(PreparedTlas {
            to: build.dest_va,
            record,
            scratch: scratch_size,
            remap: instance_pass.is_some(),
            build: Some(TopBuild { geom, info, range: build_range(num_inst) }),
            refit: None,
        });
        if single {
            self.flush_tlases(cmd, pending);
        }

        let compacted_slot = if !build.postbuild.is_empty() {
            let item = PostbuildItem {
                dst_as: &tlas,
                vk_flags,
                postbuild: &build.postbuild,
                measure: false,
            };
            self.record_postbuild_batch(cmd, &[item], sub, pinned)
                .into_iter()
                .next()
                .flatten()
        } else {
            None
        }
        .or(src_compacted_slot);

        // Readers of the built TLAS are ordered by the title's barriers.
        let top = Tlas { as_obj: Arc::clone(&tlas), vk_flags, compacted_slot, rays };
        self.insert_top((cmd, sync::turn(cmd)), build.dest_va, top, pinned);
        self.stats.tlas_builds.add(1);
        self.pace.top(can_update);
        pinned.push_as(Arc::clone(&tlas));
        // The table holds the structures it resolves until the pass ran, so a freed slab is not reused under it.
        if let Some((_, _, table, turn)) = instance_pass {
            self.remap.lock().tlas(cmd, turn, build.dest_va, table, tlas.named.as_ref());
        }
        Ok(tlas)
    }

    fn build_tops<'a>(&self, cmd: VkCommandBuffer, tops: impl Iterator<Item = &'a PreparedTlas>) -> bool {
        let (infos, ranges): (Vec<_>, Vec<_>) = tops
            .filter_map(|top| top.build.as_ref())
            .map(|top| (VkAccelerationStructureBuildGeometryInfoKHR { pGeometries: &top.geom, ..top.info }, &raw const top.range))
            .unzip();
        if infos.is_empty() {
            return false;
        }
        let cmd_build = self.device.ctx.dev.cmd_build_acceleration_structures_khr.expect("checked before preparing TLAS");
        unsafe { cmd_build(cmd, infos.len() as u32, infos.as_ptr(), ranges.as_ptr()) };
        true
    }

    /// The remap dispatches write separate staging slices. Make them visible together and
    /// let the driver schedule the independent builds in one command.
    fn flush_tlases(&self, cmd: VkCommandBuffer, pending: &mut PendingTlases) {
        pending.memory.clear();
        let pending = &mut pending.builds;
        if pending.is_empty() {
            return;
        }
        let remapped = pending.iter().any(|p| p.remap);
        if remapped {
            unsafe {
                self.device.ctx.order(
                    cmd,
                    (
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_WRITE_BIT,
                    ),
                    (
                        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                        VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,
                    ),
                )
            }
        }
        crate::d3d12x::pass_time::inner(cmd, crate::d3d12x::pass_time::Inner::Structures);
        trail::within(cmd, *b"TLAS", || pending.len() as u32);
        if self.build_tops(cmd, pending.iter().filter(|p| p.refit.is_some())) {
            self.device.order_builds(cmd);
        }
        self.build_tops(cmd, pending.iter().filter(|p| p.refit.is_none()));
        let refits: Vec<_> = pending.iter().filter_map(|p| p.refit).collect();
        if !refits.is_empty() {
            let cmd_refit = self.device.ctx.dev.cmd_refit_tops_pengvin.expect("checked before preparing TLAS");
            unsafe { cmd_refit(cmd, refits.len() as u32, refits.as_ptr()) };
        }
        if pengvin_probe::ON {
            let updates = pending.iter().filter(|p| p.updates()).count();
            let primitives = pending.iter().map(PreparedTlas::instances).sum();
            let scratch = pending.iter().map(|p| p.scratch).sum();
            crate::vk::probe::ray_build(cmd, true, pending.len() as u32, updates as u32, 0, primitives, scratch);
        }
        let (counted, told) = if remapped {
            (
                (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT),
                (VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT),
            )
        } else {
            ((VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE), (VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE))
        };
        unsafe {
            self.device.ctx.order(
                cmd,
                (
                    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | counted.0,
                    VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | counted.1,
                ),
                (
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT
                        | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR
                        | told.0,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT
                        | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR
                        | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR
                        | told.1,
                ),
            )
        }
        if self.records {
            self.write_records(cmd, pending.iter().filter_map(|p| p.record));
        }
        pending.clear();
    }
}

fn log_stats(s: &HostRtStatsSnapshot) {
    tracing::info!(
        prebuild = s.prebuild_calls,
        blas = s.blas_builds,
        updates = s.blas_updates,
        rehydrates = s.blas_rehydrates,
        tlas = s.tlas_builds,
        copies = s.copies,
        compact_blas_requests = s.compact_blas.requests,
        compact_blas_shrunk = s.compact_blas.shrunk,
        compact_blas_kept = s.compact_blas.kept(),
        compact_blas_not_allowed = s.compact_blas.not_allowed,
        compact_blas_size_unknown = s.compact_blas.size_unknown,
        compact_blas_not_smaller = s.compact_blas.not_smaller,
        compact_blas_src_kib = s.compact_blas.src_bytes >> 10,
        compact_blas_dst_kib = s.compact_blas.dst_bytes >> 10,
        compact_tlas_requests = s.compact_tlas.requests,
        compact_tlas_shrunk = s.compact_tlas.shrunk,
        compact_tlas_src_kib = s.compact_tlas.src_bytes >> 10,
        compact_tlas_dst_kib = s.compact_tlas.dst_bytes >> 10,
        compact_src_live_kib = s.compact_src_live_bytes >> 10,
        live_as_kib = s.live_as_bytes >> 10,
        vk_blas_calls = s.vk_blas_calls,
        quant24 = s.quant24_dispatches,
        meshlet = s.meshlet_dispatches,
        refits_skipped = s.refits_skipped,
        xfm_copies = s.transform_copies,
        postbuild_q = s.postbuild_queries,
        failures = s.failures,
        oversized = s.oversized_builds,
        unknown_updates = s.unknown_update_sources,
        update_flag_mismatches = s.update_flag_mismatches,
        live_blases = s.live_blases,
        in_place_blases = s.in_place_blases,
        redirected_blases = s.redirected_blases,
        left_blases = s.left_blases,
        left_slab_kib = s.left_slab_bytes >> 10,
        left_ever = s.left_ever,
        left_freed = s.left_freed,
        left_built_over = s.left_built_over,
        left_named = s.left_named,
        hidden_blases = s.hidden_blases,
        hidden_no_view = s.hidden_no_view,
        hidden_rebuilt = s.hidden_rebuilt,
        hidden_same_back = s.hidden_same_back,
        hidden_others_back = s.hidden_others_back,
        hidden_same_shown = s.hidden_same_shown,
        placed_block = s.placed_block,
        placed_identity = s.placed_identity,
        placed_pool = s.placed_pool,
        straddle = s.straddle,
        blocks_made = s.blocks_made,
        blocks_refused = s.blocks_refused,
        blocks_retired = s.blocks_retired,
        block_notes_lost = s.block_notes_lost,
        live_tlas = s.live_tlases,
        slabs = s.slab_count,
        slab_mib = s.slab_bytes >> 20,
        scratch_made = s.scratch.made,
        scratch_reused = s.scratch.reused,
        scratch_given_back = s.scratch.given_back,
        scratch_off_card = s.scratch.off_card,
        scratch_mib = s.scratch.bytes >> 20,
        scratch_peak_mib = s.scratch.peak_bytes >> 20,
        scratch_kept = s.scratch_kept,
        staging_made = s.staging.made,
        staging_reused = s.staging.reused,
        staging_given_back = s.staging.given_back,
        staging_mib = s.staging.bytes >> 20,
        missing_structures = s.missing_structures,
        masked_unbuilt = s.masked_unbuilt,
        presents = s.presents,
        "host_rt: host acceleration structure stats"
    );
}

fn log_missing(m: &MissingStructure) {
    tracing::error!(
        tlas = format_args!("{:#x}", m.tlas_va),
        instances = m.instances,
        first_index = m.first_index,
        first_blas = format_args!("{:#x}", m.first_blas_va),
        became = %became(m),
        "host_rt: a TLAS names a structure that is not built; its instances are neutralized"
    );
}

/// Written with the stats line and when the run ends, never from a show.
fn log_hidden(said: &hidden::Said) {
    match *said {
        hidden::Said::Back { va, pages, after } => tracing::warn!(
            va = format_args!("{va:#x}"),
            pool = pages.pool,
            offset = format_args!("{:#x}", pages.offset),
            after_ms = after.ms,
            after_frames = after.frames,
            "host_rt: the title showed a structure's own pages at its address again after hiding them, with nothing built there"
        ),
        hidden::Said::Over { va, stood, by } => tracing::warn!(
            va = format_args!("{va:#x}"),
            for_ms = stood.ms,
            for_frames = stood.frames,
            until = %by.says(),
            "host_rt: a structure's own pages stood at its address again with nothing built there, until what `until` says"
        ),
    }
}

fn became(m: &MissingStructure) -> String {
    let mut text = gone::says(m.gone);
    if let Some(order) = m.order {
        text.push_str(", ");
        text.push_str(&order.says());
    }
    text.push_str(&format!(
        "; when this was counted {} buffer resource stood over the address and the card was {}shown its page",
        if m.buffer_now { "a" } else { "no" },
        if m.shown_now { "" } else { "not " }
    ));
    if let Some(pages) = m.pages {
        text.push_str("; ");
        text.push_str(&pages.says());
    }
    text
}

/// The console header that says how far the title's bytes reach is not memory the process can read when the title asks for a rehydration.
fn known_bytes(structure: &OwnedAs) -> u64 {
    if structure.is_in_place() { structure.size } else { structure.title_bytes }
}

/// Where the extent is unknown the structure is its first byte: only a build starting on or covering it lands over it.
#[derive(Clone, Copy, Debug)]
struct Extent {
    at: u64,
    bytes: u64,
}

impl Extent {
    fn of(at: u64, known_bytes: u64) -> Self {
        Extent { at, bytes: known_bytes.max(1) }
    }

    fn end(self) -> u64 {
        self.at.saturating_add(self.bytes)
    }

    /// What stands at the same address is replaced by the build itself, not ended here.
    fn lands_over(self, standing: Extent) -> bool {
        standing.at != self.at && self.at < standing.end() && standing.at < self.end()
    }

    /// Standing structures never overlap, so at most one that starts before this build reaches into it (the nearest); the others start inside.
    fn lands_on<T>(self, standing: &BTreeMap<u64, T>, known_bytes: impl Fn(&T) -> u64) -> Vec<u64> {
        let before = standing.range(..self.at).next_back();
        let inside = standing.range(self.at..self.end());
        before
            .into_iter()
            .chain(inside)
            .filter(|&(&va, e)| self.lands_over(Extent::of(va, known_bytes(e))))
            .map(|(&va, _)| va)
            .collect()
    }
}

fn shown(va: u64) -> bool {
    crate::um::mapped((va & !0xfff) as usize, 0x1000)
}

fn buffer_over(va: u64) -> bool {
    BUDGETS.get().is_some_and(|m| covers(&m.lock().unwrap_or_else(|e| e.into_inner()).buffers, va))
}

/// One buffer can lie inside another, so every buffer starting at or below the address is looked at.
fn covers(buffers: &BTreeMap<u64, u64>, va: u64) -> bool {
    buffers.range(..=va).rev().any(|(&start, &len)| range_contains(start, len, va))
}

/// Past every meshlet index buffer: 2048 meshlets, 2^17 + 127 indices and 3 M triangles take less.
const MESHLET_IB_MOST: u64 = 16 << 20;

/// How many of the `most` bytes from `at` on the title has reserved. How many it shows now bounds nothing: it may show
/// the rest, and write it, up to when the list runs. Where nothing is reserved no end is known, so all of them count
/// that lie in the title's space, where the card reads zeros. Outside it a read faults, so none count.
fn reserved(at: u64, most: u64) -> u64 {
    if most == 0 || at < crate::um::SPACE.0 as u64 || at >= TITLE_SPACE {
        return 0;
    }
    let most = most.min(TITLE_SPACE - at);
    let start = at as usize;
    let limit = start.saturating_add(most as usize);
    // What is shown is reserved, and that is known without the table's lock.
    if pengvin_linux::mem::shown(start, most as usize) {
        return most;
    }
    let end = pengvin_linux::mem::transact(|table| {
        let mut end = start;
        // The title splits a reservation to map its parts, so a buffer may lie over several.
        while end < limit && let Some(held) = table.reservation(end) {
            end = held.range.end;
        }
        end
    });
    if end == start { most } else { (end.min(limit) - start) as u64 }
}

/// Without title memory (standalone [`HostRtEngine::new`] callers using driver buffers), inputs are not in the title's
/// CPU reservation table and may live at any non-zero device address.
fn available_input(at: u64, most: u64, title_memory: bool) -> u64 {
    if title_memory {
        reserved(at, most)
    } else if at == 0 {
        0
    } else {
        most.min(u64::MAX - at)
    }
}

/// How many of the vertices at `at` are the title's, whole and with the header before them.
fn readable_vertices(at: u64, count: u32, stride: u32, title_memory: bool) -> u32 {
    const HEADER: u64 = 32;
    const VERTEX: u64 = 8;
    if count == 0 || stride == 0 {
        return 0;
    }
    let Some(header) = at.checked_sub(HEADER) else {
        return 0;
    };
    let most = HEADER + u64::from(count - 1) * u64::from(stride) + VERTEX;
    let bytes = available_input(header, most, title_memory);
    bytes.checked_sub(HEADER + VERTEX).map_or(0, |past_first| (past_first / u64::from(stride)) as u32 + 1)
}

/// The step between the 24-bit positions at `at`, and how many of them may be read: none with a step no card address
/// can take.
fn quant24_input(at: u64, count: u32, stride: u64, title_memory: bool) -> (u32, u32) {
    match u32::try_from(stride.max(8)) {
        Ok(stride) => (stride, readable_vertices(at, count, stride, title_memory)),
        Err(_) => (8, 0),
    }
}

/// Where a geometry's bounds are read. Those of 24-bit positions are in the header before them, which is the title's
/// only when at least one position after it is.
fn bounds_form(vertex_format: u32, quant24: Option<(u32, u32)>) -> Option<near::Form> {
    match vertex_format {
        ROCKSTAR_QUANT24_VFMT => quant24.filter(|&(_, readable)| readable > 0).map(|_| near::Form::Quant24),
        1 | 2 | 5 | 6 => Some(near::Form::Extremes),
        _ => None,
    }
}

struct PostbuildItem<'a> {
    dst_as: &'a OwnedAs,
    vk_flags: VkFlags,
    postbuild: &'a [(u64, u32)],
    /// Its compacted size is for the engine itself.
    measure: bool,
}

struct Meshlets {
    geometry: usize,
    short: bool,
    args: DecodeMeshletIbArgs,
}

impl Meshlets {
    fn bytes(&self) -> u64 {
        u64::from(self.args.tri_count) * if self.short { 6 } else { 12 }
    }
}

macro_rules! decode_batch {
    ($($field:ident: $kind:ty),+ $(,)?) => {
        #[derive(Default)]
        struct DecodeBatch {
            $($field: Vec<$kind>,)+
            dispatched: bool,
        }

        #[derive(Clone, Copy)]
        struct DecodeMark { $($field: usize,)+ }

        impl DecodeBatch {
            fn mark(&self) -> DecodeMark {
                DecodeMark { $($field: self.$field.len(),)+ }
            }

            fn truncate(&mut self, at: DecodeMark) {
                $(self.$field.truncate(at.$field);)+
            }

            fn split_off(&mut self, at: DecodeMark) -> Self {
                Self { $($field: self.$field.split_off(at.$field),)+ dispatched: false }
            }

            fn waiting(&self) -> bool {
                self.dispatched $(|| !self.$field.is_empty())+
            }
        }
    };
}

decode_batch! {
    vertices: DecodeQuant24Args,
    short_indices: DecodeMeshletIbArgs,
    indices: DecodeMeshletIbArgs,
    bounds: CopyDwordsArgs,
    extremes: VertexExtremesArgs,
    marks: CopyDwordsArgs,
}

enum Copied {
    Blas(BlasHistory, near::Bounds),
    Tlas(bool),
}

struct TopBuild {
    geom: VkAccelerationStructureGeometryKHR,
    info: VkAccelerationStructureBuildGeometryInfoKHR,
    range: VkAccelerationStructureBuildRangeInfoKHR,
}

struct PreparedTlas {
    to: u64,
    record: Option<(u64, [u64; 2])>,
    scratch: u64,
    remap: bool,
    build: Option<TopBuild>,
    refit: Option<VkTopRefitPENGVIN>,
}

impl PreparedTlas {
    fn updates(&self) -> bool {
        self.build.as_ref().is_none_or(|top| top.info.mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR)
    }

    fn instances(&self) -> u64 {
        let built = self.build.as_ref().map(|top| top.range.primitiveCount);
        u64::from(self.refit.map(|refit| refit.instanceCount).or(built).unwrap_or(0))
    }
}

struct Followed {
    frame: Arc<OwnedAs>,
    room: u32,
    bytes: u64,
    flags: VkFlags,
    places: Vec<u32>,
    scratch: Option<u64>,
}

fn read_instances(at: u64, count: u32) -> Option<Vec<tops::Row>> {
    let mut descs = vec![0u8; count as usize * 64];
    if count != 0 && (at == 0 || pengvin_linux::mem::far::holds(at as usize, descs.len()) || !crate::d3d12x::crumbs::peek(at, &mut descs)) {
        return None;
    }
    Some(tops::rows(&descs))
}

fn top_bytes(sizes: &VkTopSizesPENGVIN) -> u64 {
    sizes.structureSize.max(256).next_multiple_of(256)
}

fn frame_flags(sizes: &VkTopSizesPENGVIN) -> VkFlags {
    sizes.frameFlag | VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
}

#[derive(Default)]
struct PendingTlases {
    builds: Vec<PreparedTlas>,
    memory: BatchMemory,
}

/// The title memory the builds of one command use. The console ends each of the title's calls before the
/// next begins, so its calls may hand the same memory on, and builds that do cannot share a command.
#[derive(Default)]
struct BatchMemory {
    writes: Spans,
    reads: Vec<Range<u64>>,
}

#[derive(Default)]
struct Spans(BTreeMap<u64, u64>);

impl Spans {
    fn meets(&self, r: &Range<u64>) -> bool {
        !r.is_empty() && self.0.range(..r.end).next_back().is_some_and(|(_, &end)| end > r.start)
    }

    fn add(&mut self, mut r: Range<u64>) {
        if r.is_empty() {
            return;
        }
        while let Some((&start, &end)) = self.0.range(..=r.end).next_back()
            && end >= r.start
        {
            r = r.start.min(start)..r.end.max(end);
            self.0.remove(&start);
        }
        self.0.insert(r.start, r.end);
    }
}

impl BatchMemory {
    fn admits(&self, write: &Range<u64>, reads: &[Range<u64>]) -> bool {
        !self.writes.meets(write) && !self.is_read(write) && !reads.iter().any(|r| self.writes.meets(r))
    }

    fn is_read(&self, write: &Range<u64>) -> bool {
        self.reads.iter().fold(false, |read, held| read | ((held.start < write.end) & (held.end > write.start)))
    }

    fn read(&mut self, r: Range<u64>) {
        if !r.is_empty() {
            self.reads.push(r);
        }
    }

    /// Whether `build` may join, as far as its addresses show before it is prepared and its sizes are known.
    fn may_admit(&self, build: &OwnedBuild) -> bool {
        let first = |at: u64| at..at.saturating_add(1);
        let source = (build.wants_update() && build.source_va != 0).then(|| first(build.source_va));
        let mut admitted = self.admits(&first(build.dest_va), source.as_slice());
        steps::input_ranges(build, |_, at, len| {
            admitted = admitted && !self.writes.meets(&(at..at.saturating_add(len)));
        });
        admitted
    }

    fn add(&mut self, write: Range<u64>, reads: &[Range<u64>]) {
        self.writes.add(write);
        for read in reads {
            self.read(read.clone());
        }
    }

    fn clear(&mut self) {
        self.writes.0.clear();
        self.reads.clear();
    }
}

fn blas_kinds(prepared: &[PreparedBlas<'_>]) -> u32 {
    let count = |kind: fn(&PreparedBlas<'_>) -> bool| prepared.iter().filter(|p| kind(p)).count() as u32;
    let fast = count(|p| p.vk_flags & VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR != 0);
    let updates = count(|p| p.can_update);
    prepared.len() as u32 | fast << 10 | updates << 20
}

struct PreparedBlas<'a> {
    build: &'a OwnedBuild,
    vk_geoms: Vec<VkAccelerationStructureGeometryKHR>,
    build_ranges: Vec<VkAccelerationStructureBuildRangeInfoKHR>,
    vk_flags: VkFlags,
    can_update: bool,
    src_as_opt: Option<Arc<OwnedAs>>,
    src_history: Option<BlasHistory>,
    src_compacted_slot: Option<CompactedSizeSlot>,
    dst_as: Arc<OwnedAs>,
    scratch_va: u64,
    scratch_size: u64,
    measure: bool,
    keeps: Option<KeptIndices>,
    bounds: near::Bounds,
}

impl PreparedBlas<'_> {
    fn source(&self) -> Option<Range<u64>> {
        let source = self.src_as_opt.as_ref().filter(|src| !Arc::ptr_eq(src, &self.dst_as));
        source.map(|src| src.bda..src.bda.saturating_add(src.size))
    }

    fn joins(&self, memory: &BatchMemory) -> bool {
        memory.admits(&self.dest(), self.source().as_slice()) && self.postbuild_writes().all(|w| memory.admits(&w, &[]))
    }

    fn occupy(&self, memory: &mut BatchMemory) {
        memory.add(self.dest(), self.source().as_slice());
        steps::input_ranges(self.build, |_, at, len| memory.read(at..at.saturating_add(len)));
        for write in self.postbuild_writes() {
            memory.add(write, &[]);
        }
    }

    /// The title memory the sizes it asked for land in, written once the whole command has built.
    fn postbuild_writes(&self) -> impl Iterator<Item = Range<u64>> + '_ {
        self.build.postbuild.iter().filter(|&&(at, _)| at != 0).map(|&(at, kind)| {
            at..at.saturating_add(if kind == D3D12_POSTBUILD_SERIALIZATION { 16 } else { 8 })
        })
    }

    fn dest(&self) -> Range<u64> {
        self.dst_as.bda..self.dst_as.bda.saturating_add(self.dst_as.size)
    }
}

pub(crate) struct ListScratch {
    va: u64,
    len: u64,
    buf: Arc<crate::vk::VkBufferAlloc>,
}

fn placed(structure: &OwnedAs) -> steps::Placed {
    steps::Placed { at: structure.bda, size: structure.size, in_place: structure.is_in_place() }
}

#[inline]
pub fn range_contains(start: u64, len: u64, va: u64) -> bool {
    len > 0 && va >= start && va < start.saturating_add(len)
}

pub(crate) fn take_range<V>(map: &mut BTreeMap<u64, V>, start: u64, len: u64) -> Vec<(u64, V)> {
    if len == 0 {
        return Vec::new();
    }
    let keys: Vec<u64> = map.range(start..start.saturating_add(len)).map(|(&va, _)| va).collect();
    keys.into_iter().filter_map(|va| map.remove(&va).map(|v| (va, v))).collect()
}

pub fn partition_blas_batches(builds: &[OwnedBuild]) -> Vec<Range<usize>> {
    let mut runs = Vec::new();
    let mut run_start: Option<usize> = None;
    let mut dests: HashSet<u64> = HashSet::new();
    let mut srcs: HashSet<u64> = HashSet::new();

    for (i, b) in builds.iter().enumerate() {
        if b.is_tlas || b.dest_va == 0 {
            if let Some(s) = run_start.take() {
                runs.push(s..i);
                dests.clear();
                srcs.clear();
            }
            if b.is_tlas && b.dest_va != 0 {
                runs.push(i..i + 1);
            }
            continue;
        }

        let is_update = b.wants_update();
        let src_key = b.source_key();
        let conflict = run_start.is_some_and(|s| {
            (i - s) >= MAX_BLAS_BATCH
                || dests.contains(&b.dest_va)
                || (is_update && dests.contains(&src_key))
                || srcs.contains(&b.dest_va)
        });

        if conflict && let Some(s) = run_start.take() {
            runs.push(s..i);
            dests.clear();
            srcs.clear();
        }

        if run_start.is_none() {
            run_start = Some(i);
        }
        dests.insert(b.dest_va);
        if is_update {
            srcs.insert(src_key);
        }
    }

    if let Some(s) = run_start {
        runs.push(s..builds.len());
    }
    runs
}

/// Never falls back to `src_size` on `COMPACT` when no compacted size was recorded.
fn compacted_dest_size(
    can_compact: bool,
    src_size: u64,
    reported: Option<u64>,
) -> Result<(u64, CompactOutcome), String> {
    if !can_compact {
        return Ok((src_size, CompactOutcome::NotAllowed));
    }
    let Some(reported) = reported.filter(|&r| r > 0) else {
        return Err(format!(
            "no recorded compacted size (reported={reported:?}, src_size={src_size:#x})"
        ));
    };
    let dst = reported.max(256).next_multiple_of(256).min(src_size);
    if dst < src_size {
        Ok((dst, CompactOutcome::Shrunk))
    } else {
        Ok((src_size, CompactOutcome::NotSmaller))
    }
}

pub(crate) fn check_update_flags(
    is_tlas: bool,
    src_key: u64,
    title_vk_flags: VkFlags,
    recorded_vk_flags: VkFlags,
) -> Result<(), String> {
    if title_vk_flags == recorded_vk_flags {
        return Ok(());
    }
    let kind = level_name(is_tlas);
    Err(format!(
        "{kind} UPDATE at {src_key:#x}: title vk_flags={title_vk_flags:#x} != recorded build vk_flags={recorded_vk_flags:#x}"
    ))
}

fn first_in_place_overlap<V>(
    live: &BTreeMap<u64, V>,
    in_place: &impl Fn(&V) -> Option<u64>,
    start: u64,
    len: u64,
) -> Option<(u64, u64)> {
    let end = start.saturating_add(len);
    if let Some((&prev_va, prev)) = live.range(..start).next_back()
        && let Some(prev_len) = in_place(prev)
        && prev_va.saturating_add(prev_len) > start
    {
        return Some((prev_va, prev_len));
    }
    live.range(start..end)
        .filter(|&(&va, _)| va != start)
        .find_map(|(&va, v)| in_place(v).map(|l| (va, l)))
}

pub(crate) fn check_in_place_overlaps_indexed<V>(
    live_blases: &BTreeMap<u64, V>,
    in_place: impl Fn(&V) -> Option<u64>,
    live_tlases: &[(u64, u64)],
    batch_in_place: &[(usize, u64, u64, bool)],
) -> Result<(), String> {
    let mut sorted: Vec<(usize, u64, u64, bool)> = batch_in_place.to_vec();
    sorted.sort_unstable_by_key(|&(idx, start, _, _)| (start, idx));
    for w in sorted.windows(2) {
        let (i0, s0, l0, _) = w[0];
        let (i1, s1, l1, _) = w[1];
        let e0 = s0.saturating_add(l0);
        if e0 > s1 {
            let e1 = s1.saturating_add(l1);
            return Err(format!(
                "in-place AS batch overlap: entry [{i0}] [{s0:#x}, {e0:#x}) overlaps entry [{i1}] [{s1:#x}, {e1:#x})"
            ));
        }
    }
    for &(idx, start, len, is_update) in &sorted {
        if !is_update {
            continue;
        }
        let end = start.saturating_add(len);
        if let Some((live_va, live_len)) = first_in_place_overlap(live_blases, &in_place, start, len) {
            let live_end = live_va.saturating_add(live_len);
            return Err(format!(
                "in-place AS overlap: update entry [{idx}] [{start:#x}, {end:#x}) overlaps live structure [{live_va:#x}, {live_end:#x})"
            ));
        }
        for &(live_va, live_len) in live_tlases {
            if live_va == start {
                continue;
            }
            let live_end = live_va.saturating_add(live_len);
            if start < live_end && live_va < end {
                return Err(format!(
                    "in-place AS overlap: update entry [{idx}] [{start:#x}, {end:#x}) overlaps live structure [{live_va:#x}, {live_end:#x})"
                ));
            }
        }
    }
    Ok(())
}

struct RunCard;

impl remap::Card for RunCard {
    fn reached(&self, lane: usize) -> u64 {
        sync::lane_reached(lane).and_then(Result::ok).unwrap_or(0)
    }

    fn current(&self, cmd: VkCommandBuffer) -> u64 {
        sync::turn(cmd)
    }

    fn micros(&self) -> u64 {
        since_start().as_micros() as u64
    }
}

fn since_start() -> Duration {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed()
}

type Remap = remap::Shared<Arc<OwnedAs>, RemapTableBuf>;
type Ledger = remap::Ledger<Arc<OwnedAs>, RemapTableBuf>;

static SUBMITS: OnceLock<Arc<Remap>> = OnceLock::new();

/// Called with the lane's clock held, before they are sent; returns at once, without a lock, when no recording waits.
pub(crate) fn submitting(lane: usize, cmds: &[VkCommandBuffer], point: u64) {
    let Some(remap) = SUBMITS.get() else { return };
    if cmds.is_empty() || !remap.waiting() {
        return;
    }
    remap.lock().submitting(lane, cmds, point, &RunCard);
}

/// Returns at once, without a lock, when no recording with host structure work waits.
pub(crate) fn lists_given(cmds: &[VkCommandBuffer]) -> bool {
    let Some(remap) = SUBMITS.get() else { return false };
    if cmds.is_empty() || !remap.waiting() {
        return false;
    }
    remap.lock().given(cmds, &RunCard)
}

/// Returns at once, without a lock, when no recording with host structure work waits.
pub(crate) fn held(cmds: &[VkCommandBuffer], by: Holds) {
    let Some(remap) = SUBMITS.get() else { return };
    if cmds.is_empty() || !remap.waiting() {
        return;
    }
    remap.lock().held(cmds, by);
}

struct Runtime {
    engine: Mutex<HostRtEngine>,
    device: Arc<Device>,
}

static RUNTIME: OnceLock<Option<Runtime>> = OnceLock::new();
static BUDGETS: OnceLock<Arc<Mutex<PrebuildBudgetTracker>>> = OnceLock::new();

fn budgets() -> &'static Arc<Mutex<PrebuildBudgetTracker>> {
    BUDGETS.get_or_init(|| Arc::new(Mutex::new(PrebuildBudgetTracker::default())))
}

struct Watch {
    hidden: Mutex<hidden::Hidden>,
    kept: AtomicUsize,
    open: AtomicUsize,
    to_say: AtomicBool,
}

impl Watch {
    fn with<R>(&self, change: impl FnOnce(&mut hidden::Hidden) -> R) -> R {
        let mut hidden = self.hidden.lock().unwrap_or_else(|e| e.into_inner());
        let out = change(&mut hidden);
        self.kept.store(hidden.kept(), Ordering::Relaxed);
        self.open.store(hidden.open(), Ordering::Relaxed);
        self.to_say.store(hidden.has_said(), Ordering::Relaxed);
        out
    }

    fn kept(&self) -> bool {
        self.kept.load(Ordering::Relaxed) != 0
    }
}

/// Unified memory's show path reaches it under that module's lock and the builder under its own: take nothing else while held.
static HIDDEN: Watch = Watch {
    hidden: Mutex::new(hidden::Hidden::new()),
    kept: AtomicUsize::new(0),
    open: AtomicUsize::new(0),
    to_say: AtomicBool::new(false),
};

fn say_hidden() {
    if HIDDEN.to_say.swap(false, Ordering::Relaxed) {
        HIDDEN.with(hidden::Hidden::said).iter().for_each(log_hidden);
    }
}

fn hidden_now() -> hidden::Now {
    hidden::Now {
        ms: since_start().as_millis() as u64,
        frame: crate::d3d12x::backend::presents_completed(),
    }
}

/// Called on every show: one load unless a hide ended a structure and nothing was built there since.
pub fn pages_shown(at: u64, len: u64, pool: u32, offset: u64) {
    if HIDDEN.kept() {
        let now = hidden_now();
        HIDDEN.with(|hidden| hidden.shown(at, len, pool, offset, now));
    }
}

/// Asks unified memory, so not under the builder's lock.
fn hidden_under(ended: &[u64]) {
    let under = crate::um::pages_at_each(ended);
    let now = hidden_now();
    HIDDEN.with(|hidden| {
        for (&va, under) in ended.iter().zip(under) {
            hidden.hid(va, under.map(|under| hidden::Pages { pool: under.pool, offset: under.offset }), now);
        }
    });
}

fn hidden_built(va: u64) {
    if HIDDEN.kept() {
        let now = hidden_now();
        HIDDEN.with(|hidden| hidden.built(va, now));
    }
}

fn hidden_let_go(start: u64, len: u64, by: hidden::Ended) {
    if HIDDEN.open.load(Ordering::Relaxed) != 0 {
        let now = hidden_now();
        HIDDEN.with(|hidden| hidden.let_go(start, len, by, now));
    }
}

pub(crate) fn report_fault(at: u64, len: u64) -> Option<Vec<pengvin_core::diagnostics::gpu::Owner>> {
    use pengvin_core::diagnostics::gpu::Owner;
    let Some(runtime) = running() else { return Some(Vec::new()) };
    let Ok(engine) = runtime.engine.try_lock() else {
        tracing::error!("device fault: ray tracing builder busy, its buffers not checked");
        return None;
    };
    let mut owners = Vec::new();
    let mut check = |owner: Owner, kind: &str, start: u64, bytes: u64| {
        if at < start.saturating_add(bytes) && start < at.saturating_add(len) {
            owners.push(owner);
            tracing::error!(
                address = format_args!("{at:#x}"), kind, start = format_args!("{start:#x}"), bytes,
                "device fault: possible fault range overlaps a ray tracing allocation"
            );
        }
    };
    for ring in [&engine.scratch, &engine.staging, &engine.decode_tables] {
        for (kind, buf) in ring.buffers() {
            check(Owner::RayTracingBuffer, kind, buf.device_address, buf.size);
        }
    }
    for tlas in engine.tlases.values() {
        check(Owner::RayTracingTlas, "TLAS", tlas.as_obj.bda, tlas.as_obj.size);
    }
    for entry in engine.blases.values() {
        check(Owner::RayTracingBlas, "BLAS", entry.as_obj.bda, entry.as_obj.size);
    }
    if owners.is_empty() {
        tracing::error!(address = format_args!("{at:#x}"),
            "device fault: no overlap with current ray tracing structures or retained ring buffers");
    }
    Some(owners)
}

pub(crate) fn run_ends() {
    let now = hidden_now();
    let said = HIDDEN.with(|hidden| {
        hidden.ends(now);
        hidden.said()
    });
    said.iter().for_each(log_hidden);
}

pub(crate) fn hidden_seen(va: u64) -> Option<hidden::Seen> {
    if !HIDDEN.kept() {
        return None;
    }
    HIDDEN.with(|hidden| hidden.of(va))
}

/// bounds enforcement. Zero-cost no-op when host RT is inactive.
pub fn note_buffer_allocation(start: u64, len: u64) {
    if start == 0 || len == 0 || !active() || !ray_tracing_loaded() {
        return;
    }
    budgets().lock().unwrap_or_else(|e| e.into_inner()).note_buffer(start, len);
}

fn running() -> Option<&'static Runtime> {
    RUNTIME.get()?.as_ref()
}

fn release_budgets(start: u64, len: u64) {
    if let Some(m) = BUDGETS.get() {
        m.lock().unwrap_or_else(|e| e.into_inner()).release_range(start, len);
    }
}

fn runtime() -> Option<&'static Runtime> {
    if !active() || !ray_tracing_loaded() {
        return None;
    }
    RUNTIME
        .get_or_init(|| {
            let ctx = match VkContext::global() {
                Ok(ctx) => ctx,
                Err(why) => {
                    tracing::warn!(%why, "host_rt: VkContext unavailable");
                    return None;
                }
            };
            match HostRtEngine::with_budgets(ctx, Arc::clone(budgets()), true) {
                Ok(engine) => {
                    tracing::info!(
                        device = %ctx.device_name,
                        scratch_align = engine.device.scratch_align,
                        in_place = engine.in_place_mode,
                        "host_rt: host BLAS/TLAS builder active"
                    );
                    let _ = SUBMITS.set(Arc::clone(&engine.remap));
                    Some(Runtime { device: Arc::clone(&engine.device), engine: Mutex::new(engine) })
                }
                Err(why) => {
                    tracing::warn!(%why, "host_rt: failed to initialize host AS engine");
                    None
                }
            }
        })
        .as_ref()
}

/// Called once a present; skipped while a build holds the engine.
pub fn report() {
    let Some(m) = running() else {
        return;
    };
    say_hidden();
    let mut engine = match m.engine.try_lock() {
        Ok(engine) => engine,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return,
    };
    engine.collect_remap_stats();
    engine.retire_outlived();
    engine.say_pace();
    let pressed = crate::um::pressed();
    engine.as_pool.trim();
    engine.as_pool_ram.trim();
    engine.as_pool_young.trim();
    engine.index_pool.trim();
    engine.scratch.trim(pressed);
    engine.staging.trim(pressed);
    engine.decode_tables.trim(pressed);
}

/// Only a resource that owned the memory takes its structures with it; one in a heap or over an address it only named ends nothing.
/// The buffer's own record goes either way.
pub fn buffer_destroyed(start: u64, len: u64, held: Held) {
    if held.owns() {
        return release_range(start, len, Freed::Buffer);
    }
    if len == 0 {
        return;
    }
    release_budgets(start, len);
    let Some(m) = running() else {
        return;
    };
    m.engine.lock().unwrap_or_else(|e| e.into_inner()).leave_structures(start, len);
    hidden_let_go(start, len, hidden::Ended::Destroyed);
}

/// Zero-cost no-op if `HostRtEngine` has not been initialized.
pub fn release_range(start: u64, len: u64, by: Freed) {
    if len == 0 {
        return;
    }
    // The queue's marks and published words over this memory no longer describe it.
    crate::d3d12x::queue::released(start, len);
    release_budgets(start, len);
    let Some(m) = running() else {
        return;
    };
    let mut ended = Vec::new();
    m.engine.lock().unwrap_or_else(|e| e.into_inner()).release_structures(start, len, by, &mut ended);
    hidden_let_go(start, len, if by == Freed::Buffer { hidden::Ended::Destroyed } else { hidden::Ended::Hidden });
    if matches!(by, Freed::Pages(_)) && !ended.is_empty() {
        hidden_under(&ended);
    }
}

pub fn prebuild_info_runtime(inputs: *const XboxBuildInputs) -> Option<XboxPrebuildInfo> {
    if !active() {
        return None;
    }
    let inp = read_inputs(inputs)?;
    let geometries = read_geometries(&inp);
    // The title allocates backing memory from this answer even with rays unloaded.
    // Query sizes only; do not instantiate HostRtEngine, pipelines, or pools.
    if !ray_tracing_loaded() {
        static SIZING: OnceLock<Device> = OnceLock::new();
        let ctx = VkContext::global().ok()?;
        let device = SIZING.get_or_init(|| Device::new(ctx, None));
        let info = device.prebuild_info(&inp, &geometries).ok()?;
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| {
            tracing::info!(
                bytes = info.result_data_max_size,
                "host_rt: Load ray tracing is off: sizing only, skipping BVH engine"
            );
        });
        return Some(info);
    }
    runtime()?.device.prebuild_info(&inp, &geometries).ok()
}

/// Joins the builds to those of the title's calls right before this one.
pub fn join_builds_runtime(list_ptr: *mut c_void, builds: Vec<OwnedBuild>) {
    if !ray_tracing_loaded() {
        return;
    }
    if !switches::JOIN_BUILDS.on() {
        record_builds_runtime(list_ptr, &builds);
    } else if !list_ptr.is_null() && runtime().is_some() {
        list::join_builds(list_ptr.cast::<crate::object::Object>() as This, builds);
    }
}

fn record_alone<R>(
    m: &Runtime,
    list_ptr: *mut c_void,
    name: [u8; 4],
    part: u32,
    builds: &[OwnedBuild],
    f: impl FnOnce(VkCommandBuffer) -> R,
) -> Option<R> {
    let list = list_ptr.cast::<crate::object::Object>() as This;
    if switches::SCOPED_BARRIERS.on() {
        list::record_ordered(list, name, part, builds, |cmd| m.device.order_structures(cmd), f)
    } else {
        list::record_foreign(list, name, part, f)
    }
}

pub fn record_builds_runtime(list_ptr: *mut c_void, builds: &[OwnedBuild]) -> bool {
    if !ray_tracing_loaded() {
        return true;
    }
    if builds.is_empty() {
        return true;
    }
    if list_ptr.is_null() {
        return false;
    }
    let Some(m) = runtime() else {
        return false;
    };
    let recorded = record_alone(m, list_ptr, *b"RTAS", builds.len() as u32, builds, |cmd| {
        let mut engine = m.engine.lock().unwrap_or_else(|e| e.into_inner());
        let fails_before = engine.stats.failures.load(Ordering::Relaxed);
        let mut pinned = PinnedResources::default();
        let recorded = engine.record_build_batch_into(cmd, builds, &mut pinned);
        // What was recorded before an error stays in `cmd`, and so does what it reads.
        sync::hold(cmd, pinned);
        match recorded {
            Ok(_) => engine.stats.failures.load(Ordering::Relaxed) == fails_before,
            Err(_) => false,
        }
    });
    recorded.unwrap_or(false)
}

pub fn record_copy_runtime(list_ptr: *mut c_void, dest_va: u64, src_va: u64, mode: u32) {
    if !ray_tracing_loaded() {
        return;
    }
    if list_ptr.is_null() || dest_va == 0 || src_va == 0 {
        return;
    }
    let Some(m) = runtime() else {
        return;
    };
    record_alone(m, list_ptr, *b"RTCP", mode, &[], |cmd| {
        let mut engine = m.engine.lock().unwrap_or_else(|e| e.into_inner());
        if let Ok((_, pinned)) = engine.record_copy(cmd, dest_va, src_va, mode) {
            sync::hold(cmd, pinned);
        }
    });
}

pub fn record_rehydrate_cpu_runtime(build: &OwnedBuild) -> bool {
    if !ray_tracing_loaded() {
        return true;
    }
    if build.dest_va == 0 {
        return false;
    }
    let Some(m) = runtime() else {
        return false;
    };
    let ctx = m.device.ctx;
    let mut held = PinnedResources::default();
    let mut unshown = Vec::new();
    let res = ctx.submit_one_shot(ctx.compute_queue(), |cmd| {
        let mut engine = m.engine.lock().unwrap_or_else(|e| e.into_inner());
        engine.unshown = engine.records.then(Vec::new);
        let recorded = engine.record_build(cmd, build);
        unshown = engine.unshown.take().unwrap_or_default();
        held = recorded.map_err(crate::vk::VkError::Unsupported)?.1;
        Ok(())
    });
    if !unshown.is_empty() {
        m.engine.lock().unwrap_or_else(|e| e.into_inner()).show_built(unshown, res.is_ok());
    }
    drop(held);
    res.is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_blas(dest_va: u64, source_va: u64, scratch_va: u64, update: bool) -> OwnedBuild {
        OwnedBuild {
            dest_va,
            source_va,
            scratch_va,
            is_tlas: false,
            is_rehydrate: false,
            flags: if update {
                D3D12_BUILD_FLAG_PERFORM_UPDATE | 1
            } else {
                4
            },
            num_descs: 1,
            instance_descs_va: 0,
            geometries: Vec::new(),
            postbuild: Vec::new(),
        }
    }

    #[test]
    fn only_builds_that_hand_no_memory_on_share_a_command() {
        let mut held = BatchMemory::default();
        held.add(100..200, &[500..600]);
        held.add(300..400, &[]);
        assert!(held.admits(&(200..300), &[500..600]), "adjacent writes and shared reads");
        for start in [199, 399, 599] {
            assert!(!held.admits(&(start..start + 64), &[]), "writes at {start}");
        }
        for (start, joins) in [(199, false), (399, false), (599, true)] {
            assert_eq!(held.admits(&(200..300), &[start..start + 64]), joins, "reads at {start}");
        }
        for (dest, source, update, joins) in [(150, 0, false, false), (200, 150, true, false), (200, 550, true, true), (200, 150, false, true)] {
            assert_eq!(held.may_admit(&dummy_blas(dest, source, 0, update)), joins, "dest {dest}, source {source}");
        }
        held.clear();
        assert!(held.admits(&(199..263), &[399..463]));
    }

    #[test]
    fn partition_blas_batches_splits_on_tlas_waw_raw_war_and_cap() {
        let indep = vec![
            dummy_blas(0x1000, 0, 0x8000, false),
            dummy_blas(0x2000, 0, 0x8000, false),
            dummy_blas(0x3000, 0, 0x8000, false),
        ];
        assert_eq!(partition_blas_batches(&indep), vec![0..3]);

        let mixed = vec![
            dummy_blas(0x1000, 0, 0, false),
            OwnedBuild { is_tlas: true, instance_descs_va: 0x1000, ..dummy_blas(0x5000, 0, 0, false) },
            dummy_blas(0x2000, 0, 0, false),
        ];
        assert_eq!(partition_blas_batches(&mixed), vec![0..1, 1..2, 2..3]);

        for (hazard, pair) in [
            ("WAW", [dummy_blas(0x1000, 0, 0, false), dummy_blas(0x1000, 0, 0, false)]),
            ("RAW", [dummy_blas(0x1000, 0, 0, false), dummy_blas(0x2000, 0x1000, 0, true)]),
            ("WAR", [dummy_blas(0x2000, 0x1000, 0, true), dummy_blas(0x1000, 0, 0, false)]),
        ] {
            assert_eq!(partition_blas_batches(&pair), [0..1, 1..2], "{hazard}");
        }

        let many: Vec<OwnedBuild> = (0..MAX_BLAS_BATCH + 3)
            .map(|i| dummy_blas(0x1_0000 + (i as u64) * 0x1000, 0, 0, false))
            .collect();
        assert_eq!(
            partition_blas_batches(&many),
            vec![0..MAX_BLAS_BATCH, MAX_BLAS_BATCH..MAX_BLAS_BATCH + 3]
        );
    }

    #[test]
    fn blas_budgets_distinguish_which_triangles_have_transforms() {
        let triangles = |va| prebuild_triangles(0, VK_FORMAT_R32G32B32_SFLOAT, 12, 3, VK_INDEX_TYPE_UINT16, va);
        let plain = triangles(0);
        let aligned = triangles(1 << 32);
        let unaligned = triangles(1);
        for (geom, present) in [(plain, false), (aligned, true), (unaligned, true)] {
            let marker = unsafe { geom.geometry.triangles.transformData.deviceAddress };
            assert_eq!(marker != 0, present);
            assert_eq!(marker % 16, 0);
        }

        let key = |geoms: &[_]| PrebuildKey::blas(geoms, &[1, 1], 0);
        let mut built = aligned;
        built.geometry.triangles.transformData.deviceAddress = 1 << 32;
        let queries = [
            (key(&[plain, plain]), key(&[plain, plain]), 1792),
            (key(&[aligned, plain]), key(&[built, plain]), 5120),
            (key(&[plain, unaligned]), key(&[plain, built]), 4096),
        ];
        for order in [[0, 1, 2], [2, 1, 0]] {
            let mut tracker = PrebuildBudgetTracker::default();
            for i in order {
                let (query, _, scratch) = &queries[i];
                tracker.record_prebuild(query.clone(), XboxPrebuildInfo {
                    scratch_data_size: *scratch,
                    ..Default::default()
                });
            }
            for (_, build, scratch) in &queries {
                assert_eq!(tracker.lookup_prebuild(build).unwrap().scratch_data_size, *scratch);
            }
        }
    }

    #[test]
    fn a_build_finds_what_it_lands_over_among_the_structures_standing() {
        let standing = BTreeMap::from([(0x1000u64, 0x800u64), (0x1800, 0), (0x2000, 0x400), (0x3000, 0)]);
        let ended = |at, known_bytes| Extent::of(at, known_bytes).lands_on(&standing, |&bytes| bytes);
        assert_eq!(ended(0x1400, 0x1000), [0x1000, 0x1800, 0x2000], "the one reaching in, and those starting inside");
        assert_eq!(ended(0x2400, 0x100), [0u64; 0], "the one before ends where this starts");
        assert_eq!(ended(0x2100, 0), [0x2000], "a start inside one whose bytes are known");
        assert_eq!(ended(0x1900, 0x100), [0u64; 0], "the nearest before is only its start");
        assert_eq!(ended(0x1000, 0x100), [0u64; 0], "its own address is replaced, not ended");
        assert_eq!(ended(0x1000, 0x1001), [0x1800, 0x2000], "its own address is replaced, the others it covers end");
        assert_eq!(ended(0x2ff0, 0x20), [0x3000]);
        assert_eq!(ended(0x4000, 0x1000), [0u64; 0]);
        assert_eq!(ended(0x800, 0x400), [0u64; 0], "nothing stands before it, and it ends where the first starts");
    }
}

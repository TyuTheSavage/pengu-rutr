use std::sync::Arc;

use super::boxes::{self, Run};
use super::deferred::{self, DrawCall};
use super::materials::Material;
use super::plan::SHOWN;
use crate::d3d12x::frame::memory::Uses;
use crate::d3d12x::frame::pass::{CARD, Kind};
use crate::d3d12x::objects::StageObject;
use super::{AllocatorPool, CommandList, allocator, list};
use crate::d3d12x::backend::{
    self, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
    VkCommandBuffer, VkDeviceAddressRange, VkQueryPool,
    VkStridedDeviceAddressRange,
};
use crate::d3d12x::barriers;
use crate::d3d12x::kernels::{self, Kernel};
use crate::d3d12x::marks::InternalSite;
use crate::object::This;
use crate::um::to_gpu_va;
use crate::vk::ffi::{VK_ACCESS_2_INDEX_READ_BIT, VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT, VkShaderEXT, VkUmWaitTagRADV};
use crate::vk::ffi::pass::{Stale, Units};
use crate::vk::trail::Pen;
use crate::{query, resource};

const STAGE_MESH_SHADER: u64 = 0x0010_0000;
const _: () = assert!(pengvin_shader::spirv::MESH_ROW_COUNT == 7);
const OCCLUSION_SLOTS: u32 = 1024;
const STATISTICS_SLOTS: u32 = 64;
const CLOCK_POOL_SLOTS: u32 = 16;
const MAX_FREE_CLOCK_POOLS: usize = 32;
const GRAPHICS_STATISTICS: u32 = 0x7ff;
const COMPUTE_STATISTICS: u32 = 0x400;
const COMPUTE_FIELD: u64 = 10;

const QUERY_OCCLUSION: u32 = 0;
const QUERY_BINARY_OCCLUSION: u32 = 1;
const QUERY_PIPELINE_STATISTICS: u32 = 3;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Counter {
    Occlusion,
    GraphicsStatistics,
    ComputeStatistics,
}

impl Counter {
    fn width(self) -> u64 {
        match self {
            Counter::GraphicsStatistics => query::STATISTICS_FIELDS,
            _ => 1,
        }
    }
}

pub(super) struct QuerySlab {
    counter: Counter,
    pool: VkQueryPool,
    size: u32,
    next: u32,
}

pub(super) type Slot = (VkQueryPool, u32);

struct Active {
    heap: usize,
    index: u32,
    binary: bool,
    segments: Vec<Slot>,
    boxes: Vec<Run>,
}

struct Ended {
    destination: u64,
    counter: Counter,
    binary: bool,
    segments: Vec<Slot>,
    boxes: Vec<Run>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingClock {
    pool: VkQueryPool,
    slot: u32,
    address: u64,
}

#[derive(Default)]
pub(super) struct Queries {
    occlusion: Vec<Active>,
    statistics: Vec<Active>,
    occlusion_open: Option<Slot>,
    statistics_open: Option<Slot>,
    ended: Vec<Ended>,
    clock_pool: Option<Slot>,
    pending_clocks: Vec<PendingClock>,
    told: Vec<u64>,
}

impl Queries {
    pub(super) fn reset_clock_pool(&mut self) {
        self.clock_pool = None;
        self.pending_clocks.clear();
        self.told.clear();
    }

    pub(super) fn has_pending_clocks(&self) -> bool {
        !self.pending_clocks.is_empty()
    }

    #[inline]
    pub(super) fn occluding(&self) -> bool {
        !self.occlusion.is_empty()
    }

    pub(super) fn holds_boxes(&self) -> bool {
        self.occlusion.iter().any(|q| !q.boxes.is_empty())
    }

    pub(super) fn count_in(&mut self, at: u64) {
        for q in &mut self.occlusion {
            boxes::join(&mut q.boxes, at);
        }
    }
}

#[derive(Default)]
pub(super) struct Predicate {
    value: u64,
    open: bool,
}

impl Predicate {
    pub(super) fn new(value: u64) -> Self {
        Self { value, open: false }
    }
}

#[cfg_attr(feature = "frame-work", derive(Clone, Debug, serde::Serialize, serde::Deserialize))]
pub(super) struct Recorded {
    kernel: Kernel,
    #[cfg_attr(feature = "frame-work", serde(serialize_with = "serialize_args", deserialize_with = "deserialize_args"))]
    args: [u8; kernels::RECORD_ROW as usize],
    max: u32,
}

#[cfg(feature = "frame-work")]
fn serialize_args<S: serde::Serializer>(args: &[u8; 48], serializer: S) -> Result<S::Ok, S::Error> {
    use serde::Serialize;
    args.as_chunks::<16>().0.serialize(serializer)
}

#[cfg(feature = "frame-work")]
fn deserialize_args<'de, D: serde::Deserializer<'de>>(d: D) -> Result<[u8; 48], D::Error> {
    use serde::Deserialize;
    let parts = <[[u8; 16]; 3]>::deserialize(d)?;
    Ok(parts.as_flattened().try_into().unwrap())
}

fn table_mode<T>(run: &[Recorded], grids: bool, gfx10_3: bool, bind: impl FnOnce() -> Option<T>) -> (Option<T>, bool) {
    let width = if matches!(run[0].kernel, Kernel::MeshRecords) { 16 } else { 1 };
    let compact = run.iter().all(|r| r.max <= width);
    let parallel = if grids && compact && gfx10_3 && run.iter().any(|r| r.mesh_args().grid_rows != 0) {
        bind()
    } else { None };
    let packed = parallel.is_some() || run.len() > 1 && compact;
    (parallel, packed)
}

fn pack_table(run: &[Recorded], table: &mut [u8]) {
    for (slot, record) in table.chunks_exact_mut(kernels::RECORD_ROW as usize).zip(run) {
        slot.copy_from_slice(&record.args);
    }
}

#[cfg(feature = "frame-work")]
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub(super) struct Table {
    run: Box<[Recorded]>,
    gfx10_3: bool,
    grids: bool,
    parallel: bool,
    packed: bool,
}

#[cfg(feature = "frame-work")]
impl Table {
    pub(super) fn rows(&self) -> usize { self.run.len() }

    pub(super) fn expected(&self) -> (bool, bool) { (self.parallel, self.packed) }

    pub(super) fn replay(&self, output: &mut [u8]) -> (bool, bool) {
        let (parallel, packed) = table_mode(&self.run, self.grids, self.gfx10_3, || self.parallel.then_some(()));
        let bytes = &mut output[..self.run.len() * kernels::RECORD_ROW as usize];
        pack_table(&self.run, bytes);
        std::hint::black_box(bytes);
        (parallel.is_some(), packed)
    }
}

pub(super) struct MeshGrid {
    first: usize,
    pairs: u64,
    out: u64,
}

impl Streams {
    fn record(&self, row: u32) -> u64 {
        self.records + kernels::STREAM_RECORD * u64::from(row)
    }

    fn stepped(&self) -> bool {
        self.draws.iter().any(|draw| draw.steps.is_some())
    }

    fn place(&self, cmd: VkCommandBuffer, vk: &backend::VkBackend) {
        let [low, high] = super::halves(to_gpu_va(self.table));
        let [steps, above] = super::halves(if self.stepped() { self.steps } else { 0 });
        let push = [low, high, self.rows, self.size, steps, above];
        run_kernel(vk, cmd, Kernel::MeshRegions, bytes_of(&push), InternalSite::BatchRecords, 1);
    }

    fn generate(&self, list: &mut CommandList, cmd: VkCommandBuffer, vk: &'static backend::VkBackend) -> bool {
        if self.rows < 4 || self.draws.iter().any(|d| d.indirect.is_none() || d.steps.is_some()) {
            return false;
        }
        let mut jobs = std::mem::take(&mut list.materials);
        debug_assert!(jobs.is_empty());
        for draw in &self.draws {
            let shader = draw.indirect.as_ref().unwrap();
            for row in draw.rows.clone() {
                jobs.push(Material::stream(shader, self.record(row), &draw.words));
            }
        }
        vk.descriptors.bind(cmd, backend::VK_PIPELINE_BIND_POINT_COMPUTE, vk.pipeline_layout);
        let done = list.generate_materials(vk, cmd, &jobs, Some((self.table, self.size)));
        jobs.clear();
        list.materials = jobs;
        done
    }

    fn publish(cmd: VkCommandBuffer) {
        barriers::emit(
            cmd,
            backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            backend::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            backend::VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT,
            backend::VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT,
        );
    }

    fn run_individual(&mut self, cmd: VkCommandBuffer, vk: &backend::VkBackend) {
        if !self.stepped() {
            return self.run_step(cmd, vk, |draw| Some((draw.shader, false)));
        }
        self.run_step(cmd, vk, |draw| draw.steps.map(|[first, _]| (first, false)));
        between_steps(cmd);
        self.run_step(cmd, vk, |draw| draw.steps.map(|[_, second]| (second, true)));
        self.run_step(cmd, vk, |draw| draw.steps.is_none().then_some((draw.shader, false)));
        between_steps(cmd);
        self.run_step(cmd, vk, |draw| draw.steps.is_some().then_some((draw.shader, false)));
    }

    fn run_step(&mut self, cmd: VkCommandBuffer, vk: &backend::VkBackend, pick: impl Fn(&StreamDraw) -> Option<(VkShaderEXT, bool)>) {
        let push = |first: u32, words: &[u32]| super::push_words(vk, cmd, 4 * first, words);
        self.encode(
            backend::shader_target().nvk_ir || vk.rdna1() && crate::settings::settings().rdna1_stream_pushes,
            to_gpu_va,
            pick,
            |draw, shader| {
                crate::d3d12x::pass_time::meshes(cmd, draw.program);
                vk.cmd_bind_shaders(cmd, &[backend::VK_SHADER_STAGE_COMPUTE_BIT], &[shader]);
            },
            push,
            |va| {
                deferred::emit(vk, cmd, DrawCall::DispatchIndirect { va, stride: 12, count: 1 }, None, None);
            },
        );
    }

    // All dispatches here use the same pipeline layout. Start with a full push on
    // every batch, including when a command buffer or a draw allocation is reused.
    fn encode(
        &mut self,
        compact: bool,
        to_gpu_va: impl Fn(u64) -> u64,
        pick: impl Fn(&StreamDraw) -> Option<(VkShaderEXT, bool)>,
        mut bind: impl FnMut(&StreamDraw, VkShaderEXT),
        mut push: impl FnMut(u32, &[u32]),
        mut dispatch: impl FnMut(u64),
    ) {
        use pengvin_shader::spirv::STREAM_BASE;
        let mut bound = None;
        let mut previous = None;
        for draw in &mut self.draws {
            let Some((shader, counted)) = pick(draw) else { continue };
            if bound.replace(shader) != Some(shader) {
                bind(draw, shader);
            }
            if !compact {
                push(0, &draw.words);
            }
            for row in draw.rows.clone() {
                let va = self.records + kernels::STREAM_RECORD * u64::from(row);
                let step = kernels::STEP_RECORD * u64::from(row);
                let [low, high] = super::halves(to_gpu_va(va + kernels::STREAM_RECORD - 4));
                let moved = [low, high, self.size + step as u32];
                let moved = &moved[..if draw.steps.is_some() { 3 } else { 2 }];
                if compact {
                    // Keep the last dispatched address, including carries into its high word.
                    draw.words[STREAM_BASE as usize..][..moved.len()].copy_from_slice(moved);
                }
                if !compact || row != draw.rows.start {
                    push(STREAM_BASE, moved);
                } else if let Some(prev) = previous {
                    if let Some((first, last)) = super::push_diff_range(prev, 256, &draw.words, 256) {
                        push(first, &draw.words[first as usize..=last as usize]);
                    }
                } else {
                    push(0, &draw.words);
                }
                dispatch(if counted { self.steps + step } else { va });
            }
            previous = Some(&draw.words);
        }
    }
}

impl Recorded {
    fn mesh_args(&self) -> kernels::MeshArgs {
        unsafe { self.args.as_ptr().cast::<kernels::MeshArgs>().read_unaligned() }
    }

    fn single_mesh(&self, address: u64) -> bool {
        if !matches!(self.kernel, Kernel::MeshRecords) || self.max != 1 {
            return false;
        }
        let args = self.mesh_args();
        args.grid_rows == 0 && args.max == 1 && args.most == kernels::MESH_GROUPS && args.destination == to_gpu_va(address)
    }
}

pub(super) struct Batch {
    cmd: VkCommandBuffer,
    vk: &'static backend::VkBackend,
    records: Vec<Recorded>,
    grids: bool,
    dirty: barriers::DirtyStages,
    streams: Option<Streams>,
    pen: Pen,
    place: Option<Reserved>,
}

struct Reserved {
    at: usize,
    due: bool,
    uses: Uses,
}

/// The batch's mesh draws: a row of `table` places each in the mesh stream and writes its record.
struct Streams {
    table: u64,
    records: u64,
    rows: u32,
    size: u32,
    steps: u64,
    reserved: u64,
    draws: Vec<StreamDraw>,
}

struct StreamDraw {
    program: u32,
    indirect: Option<Arc<StageObject>>,
    shader: VkShaderEXT,
    steps: Option<[VkShaderEXT; 2]>,
    words: [u32; 64],
    rows: std::ops::Range<u32>,
}

/// The rows batches of one list take for their mesh draws, and the records written for them.
#[derive(Default)]
pub(super) struct StreamRows {
    table: u64,
    records: u64,
    used: u32,
    spare: Vec<StreamDraw>,
}

impl StreamRows {
    pub(super) fn reset(&mut self) {
        self.table = 0;
        self.records = 0;
        self.used = 0;
    }

    fn recycle(&mut self, mut draws: Vec<StreamDraw>, reuse: bool) {
        if reuse && draws.capacity() <= kernels::REGION_ROWS as usize {
            draws.clear();
            self.spare = draws;
        }
    }

    fn take_draws(&mut self) -> Vec<StreamDraw> {
        std::mem::take(&mut self.spare)
    }

    const fn left(&self) -> u32 {
        if self.table == 0 { 0 } else { kernels::REGION_ROWS - self.used }
    }

    const fn holds(&self, n: u32) -> bool {
        n <= self.left()
    }

    /// `n` rows next to each other and their records; `fresh` gives memory for [`kernels::REGION_ROWS`] of both.
    fn take(&mut self, n: u32, fresh: impl FnOnce() -> Option<(u64, u64)>) -> Option<(u64, u64)> {
        if !self.holds(n) {
            let (table, records) = fresh()?;
            self.table = table;
            self.records = records;
            self.used = 0;
        }
        let row = u64::from(self.used);
        self.used += n;
        Some((self.table + size_of::<kernels::RegionArgs>() as u64 * row, self.records + kernels::STREAM_RECORD * row))
    }
}

/// How many mesh draws one batch may place in the stream, from the room the batches of past frames asked for.
/// Over three quarters of the stream cuts it to five eighths, before rising demand loses a draw. Too much cuts it to
/// what would have fit, down to none, where every draw goes through the stream in windows and nothing is lost. It
/// grows again only when twice the draws would still leave room.
struct BatchLimit {
    draws: u32,
    fitted: u32,
    settling: u32,
    wait: u32,
}

impl BatchLimit {
    /// Frames already recorded when the limit changes: what they report is about the old one.
    const SETTLE: u32 = 4;
    const GROW_WAIT: u32 = 32;
    const FIRST_WAIT: u32 = 256;
    const LAST_WAIT: u32 = 1 << 14;
    /// Fewer draws than this are only for batches that lost some: one large draw asks for the same room in any batch.
    const EASED: u32 = 32;

    const fn new() -> Self {
        Self { draws: kernels::REGION_ROWS, fitted: 0, settling: 0, wait: Self::FIRST_WAIT }
    }

    fn set(&mut self, draws: u32) {
        self.draws = draws;
        self.fitted = 0;
        self.settling = Self::SETTLE;
    }

    /// `wanted`: the most any batch of the frame asked for, of `room`.
    fn frame(&mut self, wanted: u32, room: u32, dropped: bool) {
        if self.settling != 0 {
            self.settling -= 1;
        } else if dropped && self.draws != 0 {
            let fit = (u64::from(self.draws) * u64::from(room) / u64::from(wanted.max(1))) as u32;
            if self.draws == 1 {
                self.wait = (2 * self.wait).min(Self::LAST_WAIT);
            }
            self.set(fit.max(1).min(self.draws / 2));
        } else if self.draws > Self::EASED && u64::from(wanted) * 4 > u64::from(room) * 3 {
            let eased = (u64::from(self.draws) * u64::from(room) * 5 / (u64::from(wanted) * 8)) as u32;
            self.set(eased.max(Self::EASED));
        } else if self.draws < kernels::REGION_ROWS && u64::from(wanted) * 3 <= u64::from(room) {
            self.fitted += 1;
            if self.fitted >= if self.draws == 0 { self.wait } else { Self::GROW_WAIT } {
                self.set((2 * self.draws).clamp(1, kernels::REGION_ROWS));
            }
        } else {
            self.fitted = 0;
        }
    }
}

/// The groups a mesh draw is known to have when it is recorded. An indirect draw's are the card's to read, and the
/// most it could have never fits the stream: [`BatchLimit`] keeps those draws within it.
fn known_groups(call: &DrawCall) -> u64 {
    match call {
        DrawCall::Mesh([n, ..]) => u64::from(*n),
        _ => 0,
    }
}

static BATCH_DRAWS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(kernels::REGION_ROWS);

fn draws_that_fit(size: u64) -> u32 {
    (size >> 20) as u32
}

pub(super) fn reset_query_pools(pool: &mut AllocatorPool) {
    let Some(vk) = backend::get() else {
        return;
    };
    for slab in &mut pool.query_pools {
        if slab.next > 0 {
            vk.reset_query_pool(slab.pool, slab.size);
            slab.next = 0;
        }
    }
    pool.boxes.reset();
}

pub(super) fn destroy_query_pools(pool: &mut AllocatorPool) {
    let Some(vk) = backend::get() else {
        return;
    };
    for slab in pool.query_pools.drain(..) {
        vk.destroy_query_pool(slab.pool);
    }
}

impl super::CommandAllocator {
    fn query_slot(&self, counter: Counter) -> Option<Slot> {
        let mut p = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slab) = p.query_pools.iter_mut().find(|s| s.counter == counter && s.next < s.size) {
            slab.next += 1;
            return Some((slab.pool, slab.next - 1));
        }
        let vk = backend::get()?;
        let (kind, size, statistics) = match counter {
            Counter::Occlusion => (backend::VK_QUERY_TYPE_OCCLUSION, OCCLUSION_SLOTS, 0),
            Counter::GraphicsStatistics => {
                (backend::VK_QUERY_TYPE_PIPELINE_STATISTICS, STATISTICS_SLOTS, GRAPHICS_STATISTICS)
            }
            Counter::ComputeStatistics => {
                (backend::VK_QUERY_TYPE_PIPELINE_STATISTICS, STATISTICS_SLOTS, COMPUTE_STATISTICS)
            }
        };
        let pool = vk.create_query_pool(kind, size, statistics)?;
        p.query_pools.push(QuerySlab {
            counter,
            pool,
            size,
            next: 1,
        });
        Some((pool, 0))
    }
}

pub(super) fn between_steps(cmd: VkCommandBuffer) {
    barriers::emit(
        cmd,
        backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        backend::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | backend::VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
        backend::VK_ACCESS_2_SHADER_STORAGE_READ_BIT
            | backend::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
            | backend::VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
    );
}

fn bind_kernel(vk: &backend::VkBackend, cmd: VkCommandBuffer, kernel: Kernel, args: &[u8]) -> bool {
    let Some(bound) = kernels::bound(kernel) else {
        return false;
    };
    bound.bind(vk, cmd);
    super::push_words(vk, cmd, 0, args);
    true
}

pub(super) fn run_kernel(vk: &backend::VkBackend, cmd: VkCommandBuffer, kernel: Kernel, args: &[u8], site: InternalSite, groups: u32) -> bool {
    if !bind_kernel(vk, cmd, kernel, args) {
        return false;
    }
    super::marked(cmd, site, || unsafe { (vk.ctx.dev.cmd_dispatch)(cmd, groups, 1, 1) });
    true
}

fn begin_vk_query(cmd: VkCommandBuffer, (pool, index): Slot, flags: u32) -> bool {
    let Some(vk) = backend::get() else {
        return false;
    };
    unsafe { (vk.fns.cmd_begin_query)(cmd, pool, index, flags) };
    true
}

fn end_vk_query(cmd: VkCommandBuffer, open: Option<Slot>) {
    if let Some((pool, index)) = open
        && let Some(vk) = backend::get()
    {
        unsafe { (vk.fns.cmd_end_query)(cmd, pool, index) };
    }
}

pub(super) fn begin_predicate(cmd: VkCommandBuffer, at: u64) -> bool {
    let Some(vk) = backend::get() else {
        return false;
    };
    let Some(begin) = vk.fns.cmd_begin_conditional_rendering else {
        return false;
    };
    crate::um::reach("a predicate", at, 4);
    let info = backend::VkConditionalRenderingBeginInfo2 {
        sType: backend::VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_2_EXT,
        pNext: std::ptr::null(),
        range: VkDeviceAddressRange { address: to_gpu_va(at), size: 4 },
        addressFlags: backend::TITLE_ADDRESS,
        flags: 0,
    };
    unsafe { begin(cmd, &info) };
    true
}

pub(super) fn sync_packed4(
    cmd: VkCommandBuffer,
    att: &super::BoundAttachment,
    to_proxy: bool,
) -> bool {
    let (Some(p), Some(image)) = (att.packed4, att.native) else {
        return false;
    };
    let Some(vk) = backend::get() else {
        return false;
    };
    let backend::VkExtent3D { width, height, .. } = super::mip_extent(&image, att.mip);
    let layers = att.layer_count.max(1);
    let texels = u64::from(width) * u64::from(height) * u64::from(layers);
    if texels.next_multiple_of(2) * 4 > p.packed_at {
        warn_once!(
            "a 4-bit target's level is larger than its stand-in's scratch: it is not synced (#573)",
        );
        return false;
    }
    let pairs = texels.div_ceil(2) as u32;
    let level = att.level(backend::VK_IMAGE_ASPECT_COLOR_BIT);
    let region = |at| backend::VkBufferImageCopy2::packed(at, level, [width, height, 1]);
    let (from, to, read_at, write_at, kernel) = if to_proxy {
        (image.image, p.proxy.image, p.packed_at, 0, Kernel::Unpack4)
    } else {
        (p.proxy.image, image.image, 0, p.packed_at, Kernel::Pack4)
    };
    let (source, destination) = (p.scratch_va + read_at, p.scratch_va + write_at);
    let args = kernels::Packed4Args {
        source,
        destination,
        pairs,
        pad: 0,
    };
    if !bind_kernel(vk, cmd, kernel, bytes_of(&args)) {
        return false;
    }
    let general = backend::VK_IMAGE_LAYOUT_GENERAL;
    crate::d3d12x::sync::memory_barrier(cmd);
    unsafe { vk.ctx.image_to_buffer(cmd, (from, general), p.scratch, &[region(read_at)]) };
    crate::d3d12x::sync::memory_barrier(cmd);
    super::marked(cmd, InternalSite::SyncPacked4, || unsafe { (vk.ctx.dev.cmd_dispatch)(cmd, pairs.div_ceil(64), 1, 1) });
    crate::d3d12x::sync::memory_barrier(cmd);
    unsafe { vk.ctx.buffer_to_image(cmd, p.scratch, (to, general), &[region(write_at)]) };
    crate::d3d12x::sync::memory_barrier(cmd);
    true
}

pub(super) fn bytes_of<T>(value: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((value as *const T).cast(), size_of::<T>()) }
}

impl CommandList {
    fn statistics_counter(&self) -> Counter {
        if self.kind == 2 {
            Counter::ComputeStatistics
        } else {
            Counter::GraphicsStatistics
        }
    }

    fn open_occlusion(&mut self) {
        if !boxes::ready() {
            self.count_samples();
        }
    }

    pub(super) fn count_samples(&mut self) {
        if !self.rendering || self.queries.occlusion_open.is_some() {
            return;
        }
        let Some((slot, flags)) = self.reserve_occlusion() else {
            return;
        };
        if begin_vk_query(self.cmd, slot, flags) {
            self.queries.occlusion_open = Some(slot);
        }
    }

    pub(super) fn reserve_occlusion(&mut self) -> Option<(Slot, u32)> {
        if self.queries.occlusion.is_empty() {
            return None;
        }
        let slot = allocator(self.allocator).and_then(|a| a.query_slot(Counter::Occlusion))?;
        let precise = self.queries.occlusion.iter().any(|q| !q.binary);
        for q in &mut self.queries.occlusion {
            q.segments.push(slot);
        }
        Some((slot, if precise { backend::VK_QUERY_CONTROL_PRECISE_BIT } else { 0 }))
    }

    pub(super) fn reserve_statistics(&mut self) -> Option<Slot> {
        if self.queries.statistics.is_empty() {
            return None;
        }
        let slot = allocator(self.allocator).and_then(|a| a.query_slot(self.statistics_counter()))?;
        for q in &mut self.queries.statistics {
            q.segments.push(slot);
        }
        Some(slot)
    }

    pub(super) fn close_occlusion(&mut self) {
        end_vk_query(self.cmd, self.queries.occlusion_open.take());
    }

    fn open_statistics(&mut self) {
        if self.queries.statistics_open.is_some() {
            return;
        }
        let Some(slot) = self.reserve_statistics() else {
            return;
        };
        if begin_vk_query(self.cmd, slot, 0) {
            self.queries.statistics_open = Some(slot);
        }
    }

    fn close_statistics(&mut self) {
        end_vk_query(self.cmd, self.queries.statistics_open.take());
    }

    fn open_predicate(&mut self) {
        if !self.has_predicate() || self.predicate.open {
            return;
        }
        self.predicate.open = begin_predicate(self.cmd, self.predicate.value);
    }

    fn close_predicate(&mut self) {
        if !self.predicate.open {
            return;
        }
        if let Some(vk) = backend::get()
            && let Some(end) = vk.fns.cmd_end_conditional_rendering
        {
            unsafe { end(self.cmd) };
        }
        self.predicate.open = false;
    }

    pub(super) fn leave_rendering(&mut self) {
        self.close_occlusion();
        self.close_statistics();
        self.close_predicate();
    }

    pub(super) fn before_rendering(&mut self) {
        self.close_statistics();
        self.close_predicate();
    }

    pub(super) fn entered_rendering(&mut self) {
        self.open_occlusion();
        self.open_statistics();
        self.open_predicate();
    }

    pub(super) fn title_work_outside(&mut self) {
        self.open_statistics();
        self.open_predicate();
    }

    pub(super) fn outside_queries_and_predication(&self) -> bool {
        self.queries.statistics.is_empty()
            && self.queries.statistics_open.is_none()
            && self.queries.occlusion.is_empty()
            && self.queries.occlusion_open.is_none()
            && !self.predicate.open
            && self.predicate.value == 0
    }

    pub(super) fn mesh_rows_allowed(&self) -> bool {
        self.batch.is_some()
            && !self.planned()
            && self.outside_queries_and_predication()
            && !super::bound::full_frame()
            && !super::super::draw_probe::active()
    }

    pub(super) fn reserve_mesh_grid(&mut self, first_address: u64, address: u64) -> Option<MeshGrid> {
        let records = &self.batch.as_ref()?.records;
        let first = records.len().checked_sub(2)?;
        if !records[first].single_mesh(first_address) || !records[first + 1].single_mesh(address) {
            return None;
        }
        if !self.targets.compact_mesh_rows() {
            let out = self.alloc_list_upload(super::Writer::Gpu, 12 * pengvin_shader::spirv::MATERIAL_DRAW_COUNT as usize, 16);
            return (out != 0).then_some(MeshGrid { first, pairs: 0, out });
        }
        kernels::bound(Kernel::MeshGrid)?;
        let pairs = self.alloc_list_upload(super::Writer::Cpu, 16 * pengvin_shader::spirv::MESH_ROW_COUNT as usize, 16);
        if pairs == 0 {
            return None;
        }
        let out = self.alloc_list_upload(super::Writer::Gpu, 48, 16);
        (out != 0).then_some(MeshGrid { first, pairs, out })
    }

    pub(super) fn follows_mesh_grid(&self, grid: &MeshGrid, count: u32, address: u64) -> bool {
        let Some(batch) = self.batch.as_ref() else { return false };
        count < pengvin_shader::spirv::MESH_ROW_COUNT
            && batch.records.len() == grid.first + count as usize + 1
            && batch.records[grid.first + count as usize].single_mesh(address)
    }

    pub(super) fn finish_mesh_grid(&mut self, grid: MeshGrid, count: u32) -> (u64, Option<[u32; 2]>) {
        let batch = self.batch.as_mut().expect("the grid is flushed before its batch");
        assert!((2..=pengvin_shader::spirv::MESH_ROW_COUNT).contains(&count));
        let end = grid.first + count as usize;
        let rows = &mut batch.records[grid.first..end];
        if grid.pairs == 0 {
            for (i, row) in rows.iter_mut().enumerate() {
                let mut args = row.mesh_args();
                args.destination = to_gpu_va(grid.out + 12 * i as u64);
                row.args.copy_from_slice(bytes_of(&args));
            }
            return (grid.out, None);
        }
        for (i, row) in rows.iter().enumerate() {
            let args = row.mesh_args();
            unsafe { (grid.pairs as *mut [u64; 2]).add(i).write([args.source, args.count]) };
        }
        let args = kernels::MeshArgs {
            source: to_gpu_va(grid.pairs),
            destination: to_gpu_va(grid.out),
            count: 0,
            stats: rows[0].mesh_args().stats,
            stride: 16,
            max: 1,
            most: kernels::MESH_GROUPS,
            grid_rows: count,
        };
        rows[0].args.copy_from_slice(bytes_of(&args));
        batch.records.drain(grid.first + 1..end);
        batch.grids = true;
        let ends = to_gpu_va(grid.out + 16);
        (grid.out, Some(super::halves(ends)))
    }

    pub(super) fn title_counts(&self) -> bool {
        self.queries.occlusion_open.is_some() || self.queries.statistics_open.is_some()
    }

    pub(super) fn counting_statistics(&self) -> bool {
        !self.queries.statistics.is_empty()
    }

    pub(super) fn has_predicate(&self) -> bool {
        self.predicate.value != 0
    }

    pub(super) fn predicate_at(&self) -> Option<u64> {
        self.has_predicate().then_some(self.predicate.value)
    }

    pub(super) fn watched(&self) -> smallvec::SmallVec<[u64; 2]> {
        let active = self.queries.occlusion.iter().chain(&self.queries.statistics);
        active.filter_map(|q| query::result(q.heap as This, q.index)).map(|(_, destination, _)| destination).collect()
    }

    pub(super) fn quiesce(&mut self) {
        self.close_statistics();
        self.close_predicate();
    }

    pub(super) fn reset_commands(&mut self) {
        self.queries = Queries::default();
        self.boxes = boxes::Boxes::default();
        self.predicate = Predicate::default();
    }

    pub(super) fn clear_predication(&mut self) {
        self.close_predicate();
        self.predicate = Predicate::default();
    }

    fn begin_query(&mut self, heap: This, kind: u32, index: u32) {
        self.seg_work = true;
        self.flush_depth();
        let Some((heap_kind, _, _)) = query::result(heap, index) else {
            return;
        };
        let q = Active {
            heap: heap as usize,
            index,
            binary: kind == QUERY_BINARY_OCCLUSION,
            segments: Vec::new(),
            boxes: Vec::new(),
        };
        match (kind, heap_kind) {
            (QUERY_OCCLUSION | QUERY_BINARY_OCCLUSION, query::OCCLUSION) => {
                self.close_occlusion();
                self.queries.occlusion.retain(|a| (a.heap, a.index) != (q.heap, q.index));
                self.queries.occlusion.push(q);
                self.open_occlusion();
            }
            (QUERY_PIPELINE_STATISTICS, query::PIPELINE_STATISTICS) => {
                self.close_statistics();
                self.queries.statistics.retain(|a| (a.heap, a.index) != (q.heap, q.index));
                self.queries.statistics.push(q);
                self.graphics.resolved = super::UNRESOLVED;
                if !self.rendering {
                    return;
                }
                self.open_statistics();
            }
            _ => warn_once!("BeginQuery of a query type this heap kind does not count is skipped"),
        }
    }

    fn end_query(&mut self, heap: This, kind: u32, index: u32) {
        self.seg_work = true;
        if !self.boxes.pending() {
            self.run_batch();
        }
        let Some((_, destination, _)) = query::result(heap, index) else {
            return;
        };
        let key = (heap as usize, index);
        let statistics = kind == QUERY_PIPELINE_STATISTICS;
        let counter = if statistics { self.statistics_counter() } else { Counter::Occlusion };
        if statistics {
            self.close_statistics();
        } else if matches!(kind, QUERY_OCCLUSION | QUERY_BINARY_OCCLUSION) {
            self.close_occlusion();
        } else {
            warn_once!("EndQuery of a query type without a counter (timestamps) is skipped");
            return;
        }
        let active = if statistics { &mut self.queries.statistics } else { &mut self.queries.occlusion };
        if let Some(at) = active.iter().position(|a| (a.heap, a.index) == key) {
            let q = active.remove(at);
            self.queries.ended.retain(|e| e.destination != destination);
            self.queries.ended.push(Ended {
                destination,
                counter,
                binary: q.binary,
                segments: q.segments,
                boxes: q.boxes,
            });
        }
        if statistics {
            self.graphics.resolved = super::UNRESOLVED;
            if self.rendering {
                self.open_statistics();
            }
        } else {
            self.open_occlusion();
        }
    }

    pub(super) fn close_queries(&mut self) {
        self.close_occlusion();
        self.queries.occlusion.clear();
        self.gather_queries();
        if self.has_box_samples() && self.cmd != 0 {
            self.end_rendering();
            self.quiesce();
            if let Some(vk) = backend::get() {
                barriers::emit(
                    self.cmd,
                    backend::VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                    backend::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    backend::VK_ACCESS_2_SHADER_STORAGE_READ_BIT | backend::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                );
                self.gather_boxes(vk, &[]);
                self.compute_clobbered();
            }
        }
    }

    pub(super) fn gather_queries(&mut self) {
        if self.queries.ended.is_empty() || self.cmd == 0 {
            return;
        }
        self.end_rendering();
        self.quiesce();
        self.stray();
        let Some(vk) = backend::get() else {
            return;
        };
        let ended = std::mem::take(&mut self.queries.ended);
        let whole = |e: &Ended| e.segments.is_empty() && e.boxes.len() == 1;
        let boxed: Vec<u64> = ended.iter().filter(|e| whole(e)).map(|e| e.destination).collect();
        let mut wanted: Vec<(Run, u64)> = ended.iter().filter(|e| whole(e))
            .map(|e| (e.boxes[0], to_gpu_va(e.destination) | u64::from(e.binary)))
            .collect();
        let ended: Vec<Ended> = ended.into_iter().filter(|e| !whole(e)).collect();
        let mut ranges: Vec<(VkQueryPool, Counter, u32, u32, u64)> = Vec::new();
        for e in &ended {
            for &(pool, slot) in &e.segments {
                match ranges.iter_mut().find(|r| r.0 == pool) {
                    Some(r) => {
                        r.2 = r.2.min(slot);
                        r.3 = r.3.max(slot);
                    }
                    None => ranges.push((pool, e.counter, slot, slot, 0)),
                }
            }
        }
        let mut words = 0u64;
        for r in &mut ranges {
            r.4 = words;
            words += u64::from(r.3 - r.2 + 1) * r.1.width();
        }
        let base = |slot: Slot| -> u64 {
            let r = ranges.iter().find(|r| r.0 == slot.0).unwrap();
            r.4 + u64::from(slot.1 - r.2) * r.1.width()
        };
        let mut parts: Vec<(Run, u64)> = Vec::new();
        let mut lists: Vec<u32> = Vec::new();
        let mut entries: Vec<(u64, usize, u32, u32)> = Vec::new();
        for e in &ended {
            let fields = match e.counter {
                Counter::Occlusion => 1,
                _ => query::STATISTICS_FIELDS,
            };
            for f in 0..fields {
                let start = lists.len();
                let from = match e.counter {
                    Counter::Occlusion => Some(0),
                    Counter::GraphicsStatistics => Some(f),
                    Counter::ComputeStatistics => (f == COMPUTE_FIELD).then_some(0),
                };
                if let Some(from) = from {
                    lists.extend(e.segments.iter().map(|&s| (base(s) + from) as u32));
                }
                for &run in &e.boxes {
                    let slot = words + parts.len() as u64;
                    parts.push((run, slot));
                    lists.push(slot as u32);
                }
                entries.push((e.destination + 8 * f, start, (lists.len() - start) as u32, u32::from(e.binary)));
            }
        }
        words += parts.len() as u64;
        let mut tables = [0; 3];
        if !entries.is_empty() {
            tables = [
                self.gpu_output((words * 8) as usize),
                self.transient(lists.len().max(1) * 4),
                self.transient(entries.len() * size_of::<kernels::GatherEntry>()),
            ];
            if tables.contains(&0) {
                return;
            }
        }
        let [scratch, list_va, table] = tables;
        wanted.extend(parts.iter().map(|&(run, slot)| (run, to_gpu_va(scratch + 8 * slot))));
        unsafe {
            std::ptr::copy_nonoverlapping(lists.as_ptr(), list_va as *mut u32, lists.len());
            let out = table as *mut kernels::GatherEntry;
            for (k, &(destination, start, count, binary)) in entries.iter().enumerate() {
                out.add(k).write(kernels::GatherEntry {
                    destination: to_gpu_va(destination),
                    list: to_gpu_va(list_va + 4 * start as u64),
                    count,
                    binary,
                });
            }
        }
        for &(pool, counter, first, last, at) in &ranges {
            let n = last - first + 1;
            let stride = 8 * counter.width();
            let results = scratch + 8 * at;
            let dst = VkStridedDeviceAddressRange {
                address: to_gpu_va(results),
                size: stride * u64::from(n),
                stride,
            };
            crate::um::reach("query results", results, dst.size);
            self.own_site(InternalSite::GatherQueries);
            unsafe {
                (vk.fns.cmd_copy_query_results)(
                    self.cmd,
                    pool,
                    first,
                    n,
                    &dst,
                    backend::TITLE_ADDRESS,
                    backend::VK_QUERY_RESULT_64_BIT | backend::VK_QUERY_RESULT_WAIT_BIT,
                )
            };
        }
        let counted = !wanted.is_empty();
        let (mut stage, mut wrote, mut then) = (
            backend::VK_PIPELINE_STAGE_2_COPY_BIT,
            backend::VK_ACCESS_2_TRANSFER_WRITE_BIT,
            backend::VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
        );
        if counted {
            if ranges.is_empty() {
                (stage, wrote) = (0, 0);
            }
            stage |= backend::VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            wrote |= backend::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            then |= backend::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        }
        barriers::emit(self.cmd, stage, wrote, backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, then);
        if counted {
            self.gather_boxes(vk, &wanted);
            if !parts.is_empty() {
                boxes::between_kernels(self.cmd);
            }
        }
        if !entries.is_empty() {
            let args = kernels::GatherArgs {
                table: to_gpu_va(table),
                scratch: to_gpu_va(scratch),
                entries: entries.len() as u32,
                pad: 0,
            };
            let groups = (entries.len() as u32).div_ceil(64);
            self.own(*b"KRNL", Kernel::GatherQueries as u32);
            run_kernel(vk, self.cmd, Kernel::GatherQueries, bytes_of(&args), InternalSite::GatherQueries, groups);
        }
        if self.planned() {
            let mut uses = Uses::default();
            for destination in entries.iter().map(|entry| entry.0).chain(boxed) {
                uses.add(destination, 8, Units::COMPUTE, true);
            }
            let written: Vec<_> = uses.spans.iter().map(|span| (span.start, span.end)).collect();
            self.seal(Kind::Wall, Units::COMPUTE.with(Units::COPY), uses, Default::default(), None);
            for memory in written {
                self.ask(Units::COMPUTE, CARD, SHOWN.with(Stale::CONSTANT).with(Stale::INDIRECT), memory);
            }
            return;
        }
        barriers::emit(
            self.cmd,
            backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            backend::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            backend::VK_ACCESS_2_MEMORY_READ_BIT | backend::VK_ACCESS_2_MEMORY_WRITE_BIT,
        );
        self.compute_clobbered();
    }

    fn resolve_queries(&mut self, heap: This, kind: u32, start: u32, n: u32, dst: u64) {
        if n == 0 || dst == 0 {
            return;
        }
        self.run_batch();
        let (Some((heap_kind, src, stride)), Some(_)) =
            (query::result(heap, start), query::result(heap, start + n - 1))
        else {
            return;
        };
        let counted = matches!(
            (kind, heap_kind),
            (QUERY_OCCLUSION | QUERY_BINARY_OCCLUSION, query::OCCLUSION)
                | (QUERY_PIPELINE_STATISTICS, query::PIPELINE_STATISTICS)
        );
        if !counted {
            warn_once!("ResolveQueryData of a query type without a counter (timestamps) copies zeros");
        }
        self.gather_queries();
        self.host_visible();
        self.copy_memory(dst, src, stride * u64::from(n));
        if self.cmd != 0 {
            self.readback.value_written(dst, stride * u64::from(n));
        }
    }

    fn set_predicate(&mut self, at: u64, op: u32) {
        self.end_rendering();
        self.quiesce();
        self.stray();
        self.predicate.value = 0;
        if at == 0 || self.cmd == 0 {
            return;
        }
        let Some(vk) = backend::get() else {
            return;
        };
        if vk.fns.cmd_begin_conditional_rendering.is_none() {
            warn_once!("SetPredication without VK_EXT_conditional_rendering is not applied");
            return;
        }
        let value = self.gpu_output(4);
        if value == 0 {
            return;
        }
        if self.planned() {
            self.ask(CARD, Units::COMPUTE, Stale::DATA, (at, at + 8));
        } else {
            barriers::emit(
                self.cmd,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                backend::VK_ACCESS_2_MEMORY_WRITE_BIT,
                backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                backend::VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            );
        }
        let args = kernels::PredicateArgs {
            source: to_gpu_va(at),
            destination: to_gpu_va(value),
            render_if_zero: u32::from(op != 0),
            pad: 0,
        };
        self.own(*b"KRNL", Kernel::Predicate as u32);
        if !run_kernel(vk, self.cmd, Kernel::Predicate, bytes_of(&args), InternalSite::Predicate, 1) {
            return;
        }
        if self.planned() {
            let mut uses = Uses::default();
            uses.add(at, 8, Units::COMPUTE, false);
            uses.add(value, 4, Units::COMPUTE, true);
            self.seal(Kind::Compute, Units::COMPUTE, uses, Default::default(), None);
            self.ask(Units::COMPUTE, Units::FRONT, Stale::INDIRECT, (value, value + 4));
            self.predicate = Predicate::new(value);
            return;
        }
        barriers::emit(
            self.cmd,
            backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            backend::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            backend::VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT,
            backend::VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT,
        );
        self.compute_clobbered();
        self.predicate = Predicate::new(value);
    }

    pub(super) fn wait_memory(&mut self, at: u64, func: u32, reference: u64, mask: u64, wide: bool) {
        #[cfg(feature = "frame-work")]
        self.witnessed("wait memory", &[u64::from(func), reference, mask], &[(super::witness::Usage::Wait, at, if wide { 8 } else { 4 }, 0)]);
        self.run_batch();
        if !(2..=7).contains(&func) || at == 0 || self.cmd == 0 {
            return;
        }
        match crate::d3d12x::queue::Gate::new(at, func, reference, mask, wide) {
            Some(gate) if self.try_leading_wait(gate) || self.gate(gate) => return,
            Some(_) => {}
            None => {
                static SEEN: std::sync::Once = std::sync::Once::new();
                SEEN.call_once(|| tracing::error!(at, func, reference, wide, kind = self.kind, "a memory wait at an unaligned address cannot wait on the CPU: it waits on the GPU, and a page-mapping copy handed while it runs waits for it"));
            }
        }
        self.seg_work = true;
        let Some(vk) = backend::get() else {
            return;
        };
        if !can_wait_memory_on_card(vk.ctx.host().provider, wide) {
            static SKIPPED: std::sync::Once = std::sync::Once::new();
            SKIPPED.call_once(|| tracing::error!(at, func, reference, wide, kind = self.kind, "a memory wait the CPU cannot take is skipped: this host cannot wait on memory on the card"));
            return;
        }
        let wait = VkUmWaitTagRADV {
            address: to_gpu_va(at),
            reference,
            mask,
            compareOp: func - 1,
            wide: u32::from(wide),
        };
        self.own(*b"WAIT", 0);
        self.plainly(|list| match vk.ctx.cmd_wait_memory(list.cmd, wait) {
            Ok(_) => {
                crate::d3d12x::sync::gpu_wait(list.cmd);
            }
            Err(why) => tracing::error!(%why, at, func, reference, wide, "memory wait not recorded"),
        });
    }

    fn run_records(&mut self, kernel: Kernel, args: &[u8], max: u32, uses: Uses) -> bool {
        let Ok(args) = <[u8; kernels::RECORD_ROW as usize]>::try_from(args) else {
            return self.run_records_here(kernel, args, max);
        };
        self.split_batch(&uses);
        if kernels::bound(kernel).is_none() || !self.open_batch() {
            return self.run_records_here(kernel, &args, max);
        }
        if let Some(batch) = self.batch.as_mut() {
            batch.records.push(Recorded { kernel, args, max });
            if let Some(place) = &mut batch.place {
                for used in uses.spans {
                    place.uses.add(used.start, used.end - used.start, used.units, used.write);
                }
            }
        }
        true
    }

    fn split_batch(&mut self, uses: &Uses) {
        let at = self.batch.as_ref().and_then(|batch| batch.place.as_ref()).map(|place| place.at);
        if !at.zip(self.plan.as_ref()).is_some_and(|(at, plan)| plan.asked_since(at, uses)) {
            return;
        }
        if self.rendering {
            self.overdue.extend(self.batch.take());
        } else {
            self.play_batch();
        }
    }

    fn split_streams(&mut self) {
        if self.overdue.iter().any(|batch| batch.streams.is_some()) {
            return self.run_streams();
        }
        let at = self.batch.as_ref().and_then(|batch| batch.place.as_ref()).map(|place| place.at);
        if at.zip(self.plan.as_ref()).is_some_and(|(at, plan)| plan.shown_since(at)) {
            self.run_streams();
        }
    }

    fn run_streams(&mut self) {
        if self.planned() && self.rendering {
            self.pause_rendering_keep_clears();
        }
        self.run_batch();
    }

    pub(super) fn open_batch(&mut self) -> bool {
        if self.batch.is_some() {
            return true;
        }
        let (true, Some(vk)) = (self.cmd != 0, backend::get()) else {
            return false;
        };
        let (cmd, dirty, place, pen);
        if let Some(plan) = &mut self.plan {
            (cmd, dirty, pen) = (self.cmd, self.dirty_stages, Pen::default());
            place = Some(Reserved { at: plan.reserve(), due: false, uses: Uses::default() });
        } else {
            let Some(next) = self.continuation(vk) else {
                return false;
            };
            self.pause_rendering();
            self.quiesce();
            self.seg_work = true;
            (cmd, dirty, place, pen) = (self.cmd, self.dirty_stages, None, std::mem::take(&mut self.pen));
            self.go_on(next);
        }
        let mut records = std::mem::take(&mut self.spare_records);
        records.clear();
        self.batch = Some(Batch { cmd, vk, records, grids: false, dirty, streams: None, pen, place });
        true
    }

    pub(super) fn run_batch(&mut self) {
        self.flush_compute_pass();
        self.flush_mesh_rows();
        self.flush_depth();
        if self.rendering
            && let Some(place) = self.batch.as_mut().and_then(|batch| batch.place.as_mut())
        {
            place.due = true;
            return;
        }
        self.play_batch();
    }

    pub(super) fn run_due_batch(&mut self) {
        for batch in std::mem::take(&mut self.overdue) {
            self.play(batch);
        }
        if self.batch.as_ref().and_then(|batch| batch.place.as_ref()).is_some_and(|place| place.due) {
            self.play_batch();
        }
    }

    fn play_batch(&mut self) {
        if let Some(batch) = self.batch.take() {
            self.play(batch);
        }
    }

    fn play(&mut self, mut batch: Batch) {
        let (cmd, vk) = (batch.cmd, batch.vk);
        if let Some(mut place) = batch.place.take() {
            self.stray();
            self.play_records(cmd, vk, &batch.records, false);
            if let Some(streams) = batch.streams.take() {
                self.play_streams(cmd, vk, streams, &mut place.uses);
            }
            if let Some(cut) = crate::vk::tape::cut(cmd)
                && let Some(plan) = &mut self.plan
            {
                plan.fill(place.at, place.uses, cut);
            }
            self.forget_state();
            batch.records.clear();
            self.spare_records = batch.records;
            return;
        }
        std::mem::swap(&mut self.pen, &mut batch.pen);
        self.pen.rest(cmd);
        let mut streams = batch.streams.take();
        if streams.is_some() {
            // The draws before this one may still read the stream, in this list or in one submitted before it.
            barriers::emit(
                cmd,
                backend::VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                backend::VK_ACCESS_2_MEMORY_WRITE_BIT,
                backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                backend::VK_ACCESS_2_MEMORY_READ_BIT | backend::VK_ACCESS_2_MEMORY_WRITE_BIT,
            );
        } else {
            barriers::before_records(cmd, &mut batch.dirty);
        }
        self.play_records(cmd, vk, &batch.records, batch.grids);
        let summed = self.sum_tables(vk, cmd);
        batch.grids |= summed;
        let generated = !batch.grids && streams.as_ref().is_some_and(|s| s.generate(self, cmd, vk));
        if !generated {
            if let Some(streams) = &streams {
                self.pen.own(cmd, *b"KRNL", Kernel::MeshRegions as u32);
                streams.place(cmd, vk);
            }
            self.pen.rest(cmd);
            let storage = if batch.grids { STAGE_MESH_SHADER } else { 0 }
                | if summed { crate::vk::ffi::VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT } else { 0 }
                | if streams.is_some() { backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT } else { 0 };
            barriers::emit(
                cmd,
                backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                backend::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                backend::VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | storage,
                backend::VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT
                    | if storage != 0 { backend::VK_ACCESS_2_SHADER_STORAGE_READ_BIT } else { 0 },
            );
        }
        if let Some(mut streams) = streams.take() {
            if !generated {
                vk.descriptors.bind(cmd, backend::VK_PIPELINE_BIND_POINT_COMPUTE, vk.pipeline_layout);
                self.pen.own(cmd, *b"MSTR", 0);
                streams.run_individual(cmd, vk);
            }
            self.pen.rest(cmd);
            Streams::publish(cmd);
            self.stream_rows.recycle(streams.draws, !vk.rdna1() || crate::settings::settings().rdna1_reuse_batches);
        }
        self.pen.rest(cmd);
        let ended = vk.try_end_command_buffer(cmd);
        self.record_result(ended);
        self.pen.close(crate::d3d12x::sync::closed(cmd));
        std::mem::swap(&mut self.pen, &mut batch.pen);
        batch.records.clear();
        self.spare_records = batch.records;
    }

    fn play_streams(&mut self, cmd: VkCommandBuffer, vk: &'static backend::VkBackend, mut streams: Streams, uses: &mut Uses) {
        streams.place(cmd, vk);
        barriers::emit(
            cmd,
            backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            backend::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            backend::VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            backend::VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | backend::VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
        );
        vk.descriptors.bind(cmd, backend::VK_PIPELINE_BIND_POINT_COMPUTE, vk.pipeline_layout);
        streams.run_individual(cmd, vk);
        uses.unnamed(Units::COMPUTE, false);
        uses.constants(Units::COMPUTE);
        uses.add(streams.records, kernels::STREAM_RECORD * u64::from(streams.rows), Units::COMPUTE, true);
        if let Some(buffer) = vk.mesh_scratch() {
            uses.add(buffer.device_address, buffer.size, Units::COMPUTE, true);
        }
        self.stream_rows.recycle(streams.draws, !vk.rdna1() || crate::settings::settings().rdna1_reuse_batches);
    }

    fn play_records(&mut self, cmd: VkCommandBuffer, vk: &backend::VkBackend, records: &[Recorded], grids: bool) {
        for run in records.chunk_by(|a, b| a.kernel == b.kernel) {
            let grids = grids && matches!(run[0].kernel, Kernel::MeshRecords);
            self.pen.own(cmd, *b"KRNL", run[0].kernel as u32);
            if !self.run_tabled(cmd, vk, run, grids) {
                run_each(cmd, vk, run, grids);
            }
        }
    }

    fn run_tabled(&mut self, cmd: VkCommandBuffer, vk: &backend::VkBackend, run: &[Recorded], grids: bool) -> bool {
        const MAX_ROWS: usize = 65535;
        let row = kernels::RECORD_ROW as usize;
        let Some(first) = run.first() else {
            return true;
        };
        let gfx10_3 = vk.host_gfx == pengvin_shader::HostGfx::Gfx10_3;
        let (parallel, packed) = table_mode(run, grids, gfx10_3, || kernels::bound(Kernel::ParallelGrids));
        let bound = parallel.or_else(|| {
            let kernel = if grids { Kernel::MeshGrid } else { first.kernel };
            kernels::bound(kernel.tabled(packed)?)
        });
        let Some(kernel) = bound else {
            return false;
        };
        let table = self.alloc_list_upload(super::Writer::Cpu, run.len() * row, 16);
        if table == 0 {
            return false;
        }
        #[cfg(feature = "frame-work")]
        if let Some(log) = &mut self.work {
            log.add(cmd, super::Input::Records(Table { run: run.into(), gfx10_3, grids, parallel: parallel.is_some(), packed }));
        }
        pack_table(run, unsafe { std::slice::from_raw_parts_mut(table as *mut u8, run.len() * row) });
        kernel.bind(vk, cmd);
        for (k, rows) in run.chunks(MAX_ROWS).enumerate() {
            let at = to_gpu_va(table + (k * MAX_ROWS * row) as u64);
            let max = rows.iter().map(|r| r.max).max().unwrap_or(0);
            let n = rows.len() as u32;
            let grid = record_grid(n, max, parallel.is_some(), packed);
            #[cfg(feature = "frame-work")]
            if let Some(log) = &mut self.work {
                log.add(cmd, super::Input::Table { at, n, max, parallel: parallel.is_some(), packed, grid });
            }
            record_chunk(&vk.fns, vk.pipeline_layout, cmd, at, n, packed, grid);
            #[cfg(feature = "frame-work")]
            if let Some(log) = &mut self.work { log.add(cmd, super::Input::Resume); }
        }
        true
    }

    fn run_records_here(&mut self, kernel: Kernel, args: &[u8], max: u32) -> bool {
        self.flush_mesh_rows();
        let Some(vk) = backend::get() else {
            return false;
        };
        self.pause_rendering();
        self.quiesce();
        self.rest();
        barriers::before_records(self.cmd, &mut self.dirty_stages);
        self.pen.own(self.cmd, *b"KRNL", kernel as u32);
        if !run_kernel(vk, self.cmd, kernel, args, InternalSite::RecordsHere, max.div_ceil(64)) {
            return false;
        }
        self.rest();
        barriers::emit(
            self.cmd,
            backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            backend::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            backend::VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
            backend::VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
        );
        self.compute_clobbered();
        self.stray();
        true
    }

    fn record_rows<A>(
        &mut self,
        (kernel, kind): (Kernel, Records),
        (bytes, align): (usize, usize),
        max: u32,
        from: Source,
        args: impl FnOnce(u64, u64) -> A,
    ) -> Option<u64> {
        let stats = stats_block(kind);
        let out = self.alloc_list_upload(super::Writer::Gpu, bytes, align);
        if out == 0 || stats == 0 {
            return None;
        }
        let args = args(to_gpu_va(out), to_gpu_va(stats));
        let mut uses = Uses::default();
        if self.planned() {
            let read = Units::COMPUTE.with(Units::FRONT);
            uses.add(from.va, from.stride * u64::from(from.max), read, false);
            if from.count != 0 {
                uses.add(from.count, 4, read, false);
            }
            uses.add(out, bytes.next_multiple_of(align.max(16)) as u64, Units::COMPUTE, true);
        }
        self.run_records(kernel, bytes_of(&args), max, uses).then_some(out)
    }

    pub(super) fn dispatch_records(&mut self, va: u64, stride: u32, max: u32, count_va: u64, kind: Records) -> Option<u64> {
        let args = record_args(va, count_va, stride, max, 3);
        self.record_rows((Kernel::DispatchRecords, kind), (12 * max as usize, 16), max, Source::of(va, stride, max, count_va), args)
    }

    pub(super) fn omit_empty_call(&self) -> bool {
        #[cfg(feature = "frame-work")]
        if self.work.is_some() {
            return false;
        }
        if !self.planned() || !self.outside_queries_and_predication()
            || super::marks::enabled() || super::bound::full_frame() || super::super::readback::has_targets()
            || super::super::draw_probe::active() || super::super::dispatch_time::active() || super::super::dispatch_time::draws_active()
            || super::super::pass_time::active() || super::super::pass_time::counting() || pengvin_probe::attached()
        {
            return false;
        }
        super::super::sends::note(super::super::sends::Note::Empty);
        true
    }

    pub(super) fn visible_draws(&mut self, va: u64, stride: u32, max: u32, words: u32) -> Option<(u64, u64)> {
        if max < 32 || !self.planned() || !self.outside_queries_and_predication() || super::marks::enabled() {
            return None;
        }
        #[cfg(feature = "frame-work")]
        if self.work.is_some() {
            return None;
        }
        let card = pengvin_core::gpu::nvidia::plan()?;
        let input = u64::from(stride.min(128));
        let size = u64::from(max) * (kernels::DRAW_RECORD + input);
        let budget = card.l2_bytes / u64::from(card.sms.max(1));
        if size > budget.clamp(8192, 131072) || !backend::get()?.ctx.extensions.draw_selection
            || self.batch.is_none() && max < 128 || kernels::bound(Kernel::VisibleDraws).is_none()
        {
            return None;
        }
        let kind = if words == 4 { Records::Draw } else { Records::Indexed };
        let band = if self.batch.is_none() { 3 } else if max < 128 { 0 } else if max < 512 { 1 } else { 2 };
        if direct_for_now(kind as usize, band) {
            super::super::sends::count(super::super::sends::Note::Dense, u64::from(max));
            return None;
        }
        let bytes = kernels::DRAW_RECORD * u64::from(max);
        let args = record_args(va, 0, stride, max, words);
        let from = Source::of(va, stride, max, 0);
        let out = self.record_rows((Kernel::VisibleDraws, kind), (bytes as usize + 4, 16), 32, from, |dst, stats| {
            let mut record = args(dst, stats);
            record.pad = (2 * band) as u32;
            record
        })?;
        Some((out, out + bytes))
    }

    pub(super) fn draw_records(&mut self, va: u64, stride: u32, max: u32, count_va: u64, words: u32) -> Option<u64> {
        let kind = if words == 4 { Records::Draw } else { Records::Indexed };
        let bytes = kernels::DRAW_RECORD as usize * max as usize;
        let from = Source::of(va, stride, max, count_va);
        self.record_rows((Kernel::DrawRecords, kind), (bytes, 16), max, from, record_args(va, count_va, stride, max, words))
    }

    pub(super) fn stream_records(&mut self, va: u64, stride: u32, max: u32, count_va: u64, capacity: u32, layout: pengvin_shader::spirv::MeshStream) -> Option<u64> {
        let records = max.checked_mul(kernels::MESH_GROUPS.div_ceil(capacity))?;
        let bytes = records as usize * kernels::STREAM_RECORD as usize;
        let args = record_args(va, count_va, stride, max, capacity | (layout.record_vertices() << 16));
        self.record_rows((Kernel::MeshStreams, Records::Mesh), (bytes, 256), max, Source::of(va, stride, max, count_va), args)
    }

    /// Adds a mesh draw to the batch, its program run ahead of the pass with the batch's other work: where its draw
    /// records will be and how many. `words` are the program's push words. `None` where it has to run in its place.
    pub(super) fn batch_stream(
        &mut self,
        (layout, stage, program): (pengvin_shader::spirv::MeshStream, &Arc<StageObject>, u32),
        steps: Option<[VkShaderEXT; 2]>,
        (address, size): (u64, u64),
        words: &[u32; 64],
        call: DrawCall,
    ) -> Option<(u64, u32)> {
        if layout.writes_memory() || self.counting_statistics() || self.predicate.open || self.predicate.value != 0 {
            return None;
        }
        let limit = BATCH_DRAWS.load(std::sync::atomic::Ordering::Relaxed).min(draws_that_fit(size));
        let (source, stride, count, max) = match call {
            DrawCall::Mesh([n, ..]) if n <= kernels::MESH_GROUPS && limit != 0 => {
                let at = self.transient(12);
                if at == 0 {
                    return None;
                }
                // SAFETY: `at` is 12 bytes of the list's upload memory.
                unsafe { (at as *mut [u32; 3]).write([n, 1, 1]) };
                (at, 12, 0, 1)
            }
            DrawCall::Indirect { range, count, max, .. } if (1..=limit).contains(&max) => {
                (range.address, range.stride, count.address, max)
            }
            _ => return None,
        };
        let bytes = u64::from(layout.group_bytes());
        let needed = known_groups(&call) * bytes;
        if bytes == 0 || needed > size {
            return None;
        }
        let mut reserved = needed;
        self.split_streams();
        if let Some(stream) = self.batch.as_ref().and_then(|b| b.streams.as_ref()) {
            let end = stream.reserved.next_multiple_of(bytes) + needed;
            if end > size || stream.rows + max > limit || !self.stream_rows.holds(max) {
                self.run_streams();
            } else {
                reserved = end;
            }
        }
        let stats = stats_block(Records::Mesh);
        if stats == 0 || kernels::bound(Kernel::MeshRegions).is_none() || !self.open_batch() {
            return None;
        }
        let mut rows = std::mem::take(&mut self.stream_rows);
        let taken = rows.take(max, || {
            const ROWS: usize = kernels::REGION_ROWS as usize;
            let table = self.alloc_list_upload(super::Writer::Cpu, ROWS * size_of::<kernels::RegionArgs>(), 16);
            let records = self.gpu_output(ROWS * kernels::STREAM_RECORD as usize);
            (table != 0 && records != 0).then_some((table, records))
        });
        self.stream_rows = rows;
        let (table, records) = taken?;
        if let Some(place) = self.batch.as_mut().and_then(|batch| batch.place.as_mut()) {
            place.uses.add(source, stride * u64::from(max - 1) + 12, Units::COMPUTE, false);
            if count != 0 {
                place.uses.add(count, 4, Units::COMPUTE, false);
            }
        }
        // A batch's later draws take the rows right after its first, or it would have run above.
        let streams = self.batch.as_mut()?.streams.get_or_insert_with(|| Streams {
            table, records, rows: 0, size: size as u32, steps: address + size, reserved: 0, draws: self.stream_rows.take_draws(),
        });
        streams.reserved = reserved;
        let first = streams.rows;
        streams.rows += max;
        for index in 0..max {
            let row = first + index;
            let args = kernels::RegionArgs {
                source: to_gpu_va(source + stride * u64::from(index)),
                destination: to_gpu_va(streams.record(row)),
                count: to_gpu_va(count),
                stats: to_gpu_va(stats),
                index,
                vertices: layout.record_vertices(),
                group_bytes: layout.group_bytes(),
                pad: 0,
            };
            // SAFETY: `take` gave this batch its rows next to each other, and `row` is one of them.
            unsafe { (streams.table as *mut kernels::RegionArgs).add(row as usize).write_unaligned(args) };
        }
        let shader = stage.shader();
        if let Some(previous) = streams.draws.last_mut()
            && previous.shader == shader && previous.steps == steps && previous.words == *words
        {
            previous.rows.end = streams.rows;
        } else {
            streams.draws.push(StreamDraw {
                program,
                shader,
                steps,
                indirect: stage.indirect().then(|| Arc::clone(stage)),
                words: *words,
                rows: first..streams.rows,
            });
        }
        Some((streams.record(first), max))
    }

    pub(super) fn mesh_records(&mut self, va: u64, stride: u32, max: u32, count_va: u64) -> Option<u64> {
        let from = Source::of(va, stride, max, count_va);
        self.record_rows((Kernel::MeshRecords, Records::Mesh), (12 * max as usize, 16), max, from, |destination, stats| kernels::MeshArgs {
            source: to_gpu_va(va),
            destination,
            count: to_gpu_va(count_va),
            stats,
            stride,
            max,
            most: kernels::MESH_GROUPS,
            grid_rows: 0,
        })
    }
}

#[derive(Clone, Copy)]
struct Source {
    va: u64,
    stride: u64,
    max: u32,
    count: u64,
}

impl Source {
    fn of(va: u64, stride: u32, max: u32, count: u64) -> Self {
        Self { va, stride: u64::from(stride), max, count }
    }
}

fn record_args(va: u64, count_va: u64, stride: u32, max: u32, words: u32) -> impl FnOnce(u64, u64) -> kernels::RecordArgs {
    move |destination, stats| kernels::RecordArgs {
        source: to_gpu_va(va),
        destination,
        count: to_gpu_va(count_va),
        stats,
        stride,
        max,
        words,
        pad: 0,
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Records {
    Dispatch,
    Single,
    Mesh,
    Draw,
    Indexed,
}

const KINDS: [(&str, &[&str]); 5] = [
    ("dispatch (2)", &["x", "y", "z"]),
    ("single dispatch (105)", &["x", "y", "z"]),
    ("mesh dispatch (10)", &["x", "y", "z"]),
    ("draw (0)", &["vertices", "instances", "first vertex", "first instance"]),
    ("indexed draw (1)", &["indices", "instances", "first index", "base vertex", "first instance"]),
];

const WIDE: [&str; 5] = ["y or z not 1", "y or z not 1", "y or z not 1 (run as 1)", "instances capped", "instances capped"];

const BANDS: usize = 4;
const _: () = assert!(kernels::stat::VISIBLE + 2 * (BANDS - 1) < kernels::stat::ODD_AT);
static DIRECT: [[std::sync::atomic::AtomicU8; BANDS]; 2] =
    [const { [const { std::sync::atomic::AtomicU8::new(0) }; BANDS] }; 2];

fn direct_for_now(kind: usize, band: usize) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let skip = &DIRECT[kind - Records::Draw as usize][band];
    skip.load(Relaxed) != 0 && skip.try_update(Relaxed, Relaxed, |v| v.checked_sub(1)).is_ok()
}

fn density(kind: usize, block: &[u32], before: &[u32]) {
    use kernels::stat;
    use super::super::sends::{self, Note};
    use std::sync::atomic::Ordering::Relaxed;
    let Some(card) = pengvin_core::gpu::nvidia::plan() else { return };
    let minimum: [u64; BANDS] = if card.memory_bound() { [50, 33, 25, 60] } else { [33, 25, 16, 50] };
    for (band, required) in minimum.into_iter().enumerate() {
        let delta = |index: usize| u64::from(block[index].wrapping_sub(before[index]));
        let candidates = delta(stat::CANDIDATES + 2 * band);
        let visible = delta(stat::VISIBLE + 2 * band);
        if candidates == 0 && visible == 0 {
            continue;
        }
        sends::count(Note::Checked, candidates);
        sends::count(Note::Visible, visible);
        pengvin_probe::count!("d3d12x: indirect draws checked on the card", candidates as u32);
        pengvin_probe::count!("d3d12x: indirect draws kept on the card", visible as u32);
        if candidates >= visible {
            let dense = (candidates - visible) * 100 < required * candidates;
            DIRECT[kind - Records::Draw as usize][band].store(if dense { 31 } else { 0 }, Relaxed);
        }
    }
}

static STATS: backend::UnifiedArena = backend::UnifiedArena::new(false, 4096);

pub(super) fn stats_block(kind: Records) -> u64 {
    static BLOCKS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let bytes = 4 * kernels::stat::WORDS;
    let base = *BLOCKS.get_or_init(|| match STATS.alloc(bytes * KINDS.len(), 16) {
        Some(at) => {
            for k in 0..KINDS.len() {
                unsafe { std::ptr::write_volatile((at + k * bytes) as *mut [u32; kernels::stat::WORDS], [0; kernels::stat::WORDS]) };
            }
            at as u64
        }
        None => 0,
    });
    if base == 0 { 0 } else { base + (kind as usize * bytes) as u64 }
}

fn read_stats() -> Option<[[u32; kernels::stat::WORDS]; 5]> {
    let base = stats_block(Records::Dispatch);
    (base != 0).then(|| {
        std::array::from_fn(|k| unsafe {
            std::ptr::read_volatile((base as usize + k * 4 * kernels::stat::WORDS) as *const [u32; kernels::stat::WORDS])
        })
    })
}

fn record_text(block: &[u32; kernels::stat::WORDS], at: usize, first: usize, n: usize) -> String {
    let address = u64::from(block[at]) | u64::from(block[at + 1]) << 32;
    let words = block[first..first + n].iter().map(|w| format!("{w:#x}")).collect::<Vec<_>>().join(", ");
    format!("[{words}] at {address:#x}")
}

fn kind_text(k: usize, block: &[u32; kernels::stat::WORDS]) -> String {
    use kernels::stat;
    let (name, words) = KINDS[k];
    let odd = if block[stat::WIDE] == 0 && block[stat::REFUSED] == 0 {
        String::from("none odd")
    } else {
        format!("last odd {}", record_text(block, stat::ODD_AT, stat::ODD, words.len()))
    };
    format!("indirect {name}: {} {}, {} refused; {odd}", block[stat::WIDE], WIDE[k], block[stat::REFUSED])
}

pub(crate) fn report_refused() {
    use kernels::stat;
    use pengvin_probe::Mutex;
    static TOLD: Mutex<Option<[[u32; stat::WORDS]; 5]>> = Mutex::new(None);
    let Some(blocks) = read_stats() else {
        return;
    };
    let mut told = TOLD.lock().unwrap_or_else(|e| e.into_inner());
    let before = told.unwrap_or([[0; stat::WORDS]; 5]);
    *told = Some(blocks);
    drop(told);
    let mesh = Records::Mesh as usize;
    let dropped = blocks[mesh][stat::DROPPED].wrapping_sub(before[mesh][stat::DROPPED]);
    let wanted = blocks[mesh][stat::WANTED];
    // SAFETY: `read_stats` read this word. A batch that writes it in between is told a frame late or not at all.
    unsafe { std::ptr::write_volatile((stats_block(Records::Mesh) as *mut u32).add(stat::WANTED), 0) };
    static LIMIT: Mutex<BatchLimit> = Mutex::new(BatchLimit::new());
    let mut limit = LIMIT.lock().unwrap_or_else(|e| e.into_inner());
    let room = backend::initialized().and_then(|vk| vk.mesh_stream_bytes()).map_or(0, |bytes| (bytes / kernels::WANTED_UNIT) as u32);
    limit.frame(wanted, room, dropped != 0);
    BATCH_DRAWS.store(limit.draws, std::sync::atomic::Ordering::Relaxed);
    if dropped != 0 {
        let mib = |units: u32| (u64::from(units) * kernels::WANTED_UNIT) >> 20;
        tracing::warn!("{dropped} mesh groups did not fit the mesh stream and were not drawn: a batch asked for {} MiB of {}, and now holds {} draws", mib(wanted), mib(room), limit.draws);
    }
    drop(limit);
    for (k, (block, was)) in blocks.iter().zip(&before).enumerate() {
        if k >= Records::Draw as usize {
            density(k, block, was);
        }
        let refused = block[stat::REFUSED].wrapping_sub(was[stat::REFUSED]);
        let capped = if k >= Records::Draw as usize { block[stat::WIDE].wrapping_sub(was[stat::WIDE]) } else { 0 };
        if refused != 0 || capped != 0 {
            tracing::error!("{refused} records refused, {capped} capped since the last frame; {}", kind_text(k, block));
        }
    }
}

fn buffer_address(resource: This, offset: u64) -> u64 {
    resource::made(resource).map_or(0, |m| if m.address == 0 { 0 } else { m.address + offset })
}

pub(super) extern "win64" fn begin_query(this: This, heap: This, kind: u32, index: u32) {
    let l = boxes::held(this);
    if kind > QUERY_BINARY_OCCLUSION {
        l.settle();
    }
    if l.cmd != 0 {
        l.begin_query(heap, kind, index);
    }
}

pub(super) extern "win64" fn end_query(this: This, heap: This, kind: u32, index: u32) {
    let l = boxes::held(this);
    if kind > QUERY_BINARY_OCCLUSION {
        l.settle();
    }
    if l.cmd != 0 {
        l.end_query(heap, kind, index);
    }
}

pub(super) extern "win64" fn resolve_queries(
    this: This,
    heap: This,
    kind: u32,
    start: u32,
    n: u32,
    dst: This,
    offset: u64,
) {
    list(this).resolve_queries(heap, kind, start, n, buffer_address(dst, offset));
}

pub(super) extern "win64" fn predication(this: This, buffer: This, offset: u64, op: u32) {
    list(this).set_predicate(buffer_address(buffer, offset), op);
}

pub(super) extern "win64" fn execute_bundle(_this: This, _bundle: This) {
    warn_once!("ExecuteBundle is not supported: the bundle's commands are not run");
}

pub(super) extern "win64" fn wait32(this: This, at: u64, func: u32, reference: u32, mask: u32, _flags: u32) {
    super::settled(this).wait_memory(at, func, u64::from(reference), u64::from(mask), false);
}

pub(super) extern "win64" fn wait64(this: This, at: u64, func: u32, reference: u64, _flags: u32) {
    super::settled(this).wait_memory(at, func, reference, u64::MAX, true);
}

const fn can_wait_memory_on_card(provider: crate::vk::host::ProviderFacts, wide: bool) -> bool {
    if wide { provider.wide_memory_waits_on_card } else { provider.memory_waits_on_card }
}

pub(super) fn record_chunk(
    fns: &backend::DrawCommands,
    layout: backend::VkPipelineLayout,
    cmd: VkCommandBuffer,
    at: u64,
    n: u32,
    packed: bool,
    [x, y, shift]: [u32; 3],
) {
    let [low, high] = super::halves(at);
    let push = [low, high, n, shift];
    super::record_push(fns, layout, cmd, 0, &push[..if packed { 4 } else { 2 }]);
    super::marked(cmd, InternalSite::TabledRecords, || unsafe { (fns.cmd_dispatch)(cmd, x, y, 1) });
}

#[inline]
pub(super) fn record_grid(n: u32, max: u32, parallel: bool, packed: bool) -> [u32; 3] {
    if parallel {
        [n.div_ceil(8), 1, 0]
    } else if packed {
        let (groups, shift) = kernels::packed_grid(n, max);
        [groups, 1, shift]
    } else {
        [max.div_ceil(64), n, 0]
    }
}

fn run_each(cmd: VkCommandBuffer, vk: &backend::VkBackend, run: &[Recorded], grids: bool) {
    let bound = if grids { kernels::bound(Kernel::MeshGrid) } else { run.first().and_then(|r| kernels::bound(r.kernel)) };
    let Some(kernel) = bound else {
        return;
    };
    kernel.bind(vk, cmd);
    for r in run {
        super::push_words(vk, cmd, 0, &r.args);
        super::marked(cmd, InternalSite::BatchRecords, || unsafe { (vk.ctx.dev.cmd_dispatch)(cmd, r.max.div_ceil(64), 1, 1) });
    }
}

struct ClockPoolCache {
    free: Vec<VkQueryPool>,
    cap: usize,
}

impl ClockPoolCache {
    const fn new(cap: usize) -> Self {
        Self { free: Vec::new(), cap }
    }

    fn take(&mut self) -> Option<VkQueryPool> {
        self.free.pop()
    }

    fn give(&mut self, pool: VkQueryPool) -> Option<VkQueryPool> {
        if self.free.len() < self.cap {
            self.free.push(pool);
            None
        } else {
            Some(pool)
        }
    }
}

static CLOCK_POOLS: std::sync::Mutex<ClockPoolCache> =
    std::sync::Mutex::new(ClockPoolCache::new(MAX_FREE_CLOCK_POOLS));

struct HeldClockPool(VkQueryPool);

impl Drop for HeldClockPool {
    fn drop(&mut self) {
        if self.0 == 0 {
            return;
        }
        let overflow = CLOCK_POOLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .give(self.0);
        if let Some(pool) = overflow
            && let Some(vk) = backend::initialized()
        {
            vk.destroy_query_pool(pool);
        }
    }
}

fn acquire_clock_pool(vk: &backend::VkBackend) -> Option<VkQueryPool> {
    if let Some(pool) = CLOCK_POOLS.lock().unwrap_or_else(|e| e.into_inner()).take() {
        vk.reset_query_pool(pool, CLOCK_POOL_SLOTS);
        return Some(pool);
    }
    vk.create_query_pool(backend::VK_QUERY_TYPE_TIMESTAMP, CLOCK_POOL_SLOTS, 0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ClockWriteRefusal {
    NoAllocatorFamily,
    UnsupportedQueue,
    OutsideTitleMemory(u64),
    UnalignedForMarker(u64),
    UnalignedForQuery(u64),
    NoQueryPool,
}

impl std::fmt::Display for ClockWriteRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::NoAllocatorFamily => f.write_str("command allocator has no Vulkan queue family"),
            Self::UnsupportedQueue => f.write_str("queue family does not support GPU timestamp copy"),
            Self::OutsideTitleMemory(dst) => write!(f, "GPU timestamp destination {dst:#x} lies outside title memory"),
            Self::UnalignedForMarker(addr) => write!(f, "GPU timestamp destination {addr:#x} is not 4-byte aligned"),
            Self::UnalignedForQuery(addr) => write!(f, "GPU timestamp destination {addr:#x} is not 8-byte aligned"),
            Self::NoQueryPool => f.write_str("could not allocate timestamp query pool"),
        }
    }
}

pub(super) enum ClockWriteOutcome {
    Written,
    SkippedInvalidDestination,
    Fallback(String),
}

pub(super) const fn arena_holds(origin: u64, span: u64, base: u64, dst: u64, len: u64) -> bool {
    let title_lo = crate::um::SPACE.0 as u64;
    let title_hi = crate::um::SPACE.1 as u64;
    let lo = if origin > title_lo { origin } else { title_lo };
    let hi = if span < title_hi { span } else { title_hi };
    if dst < lo {
        return false;
    }
    let Some(end) = dst.checked_add(len) else {
        return false;
    };
    end <= hi && base.checked_add(end).is_some()
}

pub(super) fn clock_query_plan(
    queue_supports_query: bool,
    in_title_memory: bool,
    dst: u64,
    gpu_address: u64,
) -> Result<(), ClockWriteRefusal> {
    if !in_title_memory {
        return Err(ClockWriteRefusal::OutsideTitleMemory(dst));
    }
    if gpu_address == 0 || !gpu_address.is_multiple_of(4) {
        return Err(ClockWriteRefusal::UnalignedForMarker(gpu_address));
    }
    if !queue_supports_query {
        return Err(ClockWriteRefusal::UnsupportedQueue);
    }
    if !gpu_address.is_multiple_of(8) {
        return Err(ClockWriteRefusal::UnalignedForQuery(gpu_address));
    }
    Ok(())
}

/// Coalesces consecutive `(pool, slot)` entries into `(pool, first, count)` runs for
/// `vkCmdResetQueryPool`, splitting on pool changes or non-contiguous slot indices.
fn coalesce_query_resets(pending: &[PendingClock]) -> Vec<(VkQueryPool, u32, u32)> {
    let mut runs: Vec<(VkQueryPool, u32, u32)> = Vec::new();
    for entry in pending {
        if let Some(last) = runs.last_mut()
            && last.0 == entry.pool
            && last.1.checked_add(last.2) == Some(entry.slot)
        {
            last.2 += 1;
        } else {
            runs.push((entry.pool, entry.slot, 1));
        }
    }
    runs
}

/// Records a bottom-of-pipe 64-bit GPU timestamp write to `address` using a Vulkan timestamp
/// query slot (`vkCmdResetQueryPool` -> `vkCmdWriteTimestamp2` ->
/// `vkCmdCopyQueryPoolResultsToMemoryKHR`) followed by a transfer-write barrier.
///
/// # Safety
/// `cmd` must be recording outside a render pass on a graphics/compute queue family with
/// `timestampValidBits >= 64`; `(pool, slot)` must be a valid timestamp query slot exclusively
/// owned by `cmd`; `address` must be 8-byte aligned and valid for an 8-byte write with
/// `address_flags`.
unsafe fn record_clock_query(
    vk: &backend::VkBackend,
    cmd: VkCommandBuffer,
    pool: VkQueryPool,
    slot: u32,
    address: u64,
    address_flags: u32,
) {
    // SAFETY: caller guarantees `cmd` is recording outside a render pass and `(pool, slot)` is owned by `cmd`.
    unsafe { (vk.ctx.dev.cmd_reset_query_pool)(cmd, pool, slot, 1) };
    vk.write_timestamp(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool, slot);
    copy_clocks(vk, cmd, &[PendingClock { pool, slot, address }], address_flags);
}

fn copy_clocks(vk: &backend::VkBackend, cmd: VkCommandBuffer, pending: &[PendingClock], address_flags: u32) {
    super::host_barrier(cmd);
    barriers::emit(
        cmd,
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        backend::VK_ACCESS_2_MEMORY_WRITE_BIT,
        backend::VK_PIPELINE_STAGE_2_COPY_BIT,
        backend::VK_ACCESS_2_TRANSFER_WRITE_BIT,
    );
    for (idx, entry) in pending.iter().enumerate() {
        if pending[..idx].iter().any(|prev| prev.address == entry.address) {
            barriers::emit(
                cmd,
                backend::VK_PIPELINE_STAGE_2_COPY_BIT,
                backend::VK_ACCESS_2_TRANSFER_WRITE_BIT,
                backend::VK_PIPELINE_STAGE_2_COPY_BIT,
                backend::VK_ACCESS_2_TRANSFER_WRITE_BIT,
            );
        }
        let range = VkStridedDeviceAddressRange {
            address: entry.address,
            size: 8,
            stride: 8,
        };
        unsafe {
            (vk.fns.cmd_copy_query_results)(
                cmd,
                entry.pool,
                entry.slot,
                1,
                &range,
                address_flags,
                backend::VK_QUERY_RESULT_64_BIT | backend::VK_QUERY_RESULT_WAIT_BIT,
            );
        }
    }
    barriers::emit(
        cmd,
        backend::VK_PIPELINE_STAGE_2_COPY_BIT,
        backend::VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        backend::VK_ACCESS_2_MEMORY_READ_BIT | backend::VK_ACCESS_2_MEMORY_WRITE_BIT,
    );
    super::host_barrier(cmd);
}

/// Copies deferred in-pass timestamp queries to title memory, synchronizes their visibility,
/// and resets the used query slots on the GPU timeline so subsequent command-buffer replays see
/// unavailable slots before `vkCmdWriteTimestamp2`.
///
/// # Safety
/// `cmd` must be recording outside a render pass on a graphics/compute queue family with
/// `timestampValidBits >= 64`; each entry's `(pool, slot)` must be a valid timestamp query slot
/// exclusively owned by `cmd` that was already written by `vkCmdWriteTimestamp2` in `cmd`; each
/// `address` must be 8-byte aligned and valid for an 8-byte transfer write with `address_flags`.
unsafe fn flush_clock_queries(
    vk: &backend::VkBackend,
    cmd: VkCommandBuffer,
    pending: &[PendingClock],
    address_flags: u32,
) {
    if pending.is_empty() {
        return;
    }
    copy_clocks(vk, cmd, pending, address_flags);
    for (pool, first, count) in coalesce_query_resets(pending) {
        // SAFETY: `cmd` is outside a render pass; `vkCmdResetQueryPool` establishes an implicit
        // execution dependency after the preceding copies and before any replay's timestamp writes.
        unsafe { (vk.ctx.dev.cmd_reset_query_pool)(cmd, pool, first, count) };
    }
}

impl CommandList {
    fn next_clock_slot(&mut self, vk: &backend::VkBackend) -> Option<Slot> {
        if let Some((pool, next)) = self.queries.clock_pool
            && next < CLOCK_POOL_SLOTS
        {
            self.queries.clock_pool = Some((pool, next + 1));
            return Some((pool, next));
        }
        let pool = acquire_clock_pool(vk)?;
        crate::d3d12x::sync::hold(self.cmd, HeldClockPool(pool));
        self.queries.clock_pool = Some((pool, 1));
        Some((pool, 0))
    }

    pub(super) fn flush_pending_clocks(&mut self, vk: &backend::VkBackend) {
        if self.queries.pending_clocks.is_empty() || self.cmd == 0 {
            self.queries.pending_clocks.clear();
            self.queries.told.clear();
            return;
        }
        let pending = std::mem::take(&mut self.queries.pending_clocks);
        let told = std::mem::take(&mut self.queries.told);
        // SAFETY: `close_pass` just ended dynamic rendering and closed active queries/predication;
        // every entry in `pending` was validated by `clock_query_plan`, written in `self.cmd` via
        // `vkCmdWriteTimestamp2`, and held by `self.cmd` via `sync::hold`.
        unsafe { flush_clock_queries(vk, self.cmd, &pending, backend::TITLE_ADDRESS) };
        self.dirty_stages.mark(barriers::DirtyStages::TRANSFER | barriers::DirtyStages::BUF_TRANSFER);
        self.plan_clocks(told);
    }

    /// Writes the GPU's 64-bit bottom-of-pipe clock to `dst`. Keeps the patched RADV `radv_um`
    /// timestamp tag path unchanged where supported, and falls back to a Vulkan timestamp query
    /// pool + `vkCmdCopyQueryPoolResultsToMemoryKHR` on stock Vulkan drivers (such as NVIDIA).
    pub(super) fn record_clock(
        &mut self,
        vk: &backend::VkBackend,
        dst: u64,
    ) -> ClockWriteOutcome {
        if vk.ctx.clock_write() {
            if let Err(why) = vk.ctx.cmd_write_clock(self.cmd, dst) {
                return ClockWriteOutcome::Fallback(why.to_string());
            }
            return ClockWriteOutcome::Written;
        }
        let in_title_memory = match vk.ctx.title_provider().ok().and_then(|p| p.arena()) {
            Some(arena) => arena_holds(arena.origin(), arena.span(), arena.base(), dst, 8),
            None => {
                let mem = vk.ctx.host().title_memory();
                arena_holds(
                    crate::um::SPACE.0 as u64,
                    crate::um::SPACE.1 as u64,
                    mem.card_base(),
                    dst,
                    8,
                ) && mem.holds(dst, 8)
            }
        };
        let (supports_query, address, missing_family) = if !in_title_memory {
            (false, 0, false)
        } else {
            let address = to_gpu_va(dst);
            match allocator(self.allocator).and_then(|a| a.family()) {
                Some(family) => (
                    vk.supports_clock_query(family),
                    address,
                    false,
                ),
                None => (false, address, true),
            }
        };
        match clock_query_plan(supports_query, in_title_memory, dst, address) {
            Ok(()) => {
                let Some((pool, slot)) = self.next_clock_slot(vk) else {
                    return ClockWriteOutcome::Fallback(ClockWriteRefusal::NoQueryPool.to_string());
                };
                if self.rendering {
                    // Record the timestamp inside the active dynamic render pass without splitting
                    // it. `acquire_clock_pool` host-resets every pool before first execution, and
                    // `close_pass` copies the result out and resets the slot on the GPU timeline.
                    vk.write_timestamp(
                        self.cmd,
                        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                        pool,
                        slot,
                    );
                    self.queries.told.push(dst);
                    self.queries.pending_clocks.push(PendingClock {
                        pool,
                        slot,
                        address,
                    });
                } else {
                    self.quiesce();
                    // SAFETY: `!self.rendering` and `quiesce` left any active queries/predication;
                    // `supports_clock_query` verified the allocator's actual queue family;
                    // `clock_query_plan` verified arena bounds and 8-byte alignment; `(pool, slot)`
                    // is owned by `self.cmd` via `sync::hold` through GPU completion, and
                    // `sync::clock_query_recorded` orders any cross-lane replay of `self.cmd`.
                    unsafe {
                        record_clock_query(vk, self.cmd, pool, slot, address, backend::TITLE_ADDRESS);
                    }
                    self.dirty_stages.mark(barriers::DirtyStages::TRANSFER | barriers::DirtyStages::BUF_TRANSFER);
                }
                crate::d3d12x::sync::clock_query_recorded(self.cmd);
                ClockWriteOutcome::Written
            }
            Err(ClockWriteRefusal::OutsideTitleMemory(bad_dst)) => {
                static SEEN: std::sync::Once = std::sync::Once::new();
                SEEN.call_once(|| {
                    tracing::warn!(
                        dst = format_args!("{bad_dst:#x}"),
                        "skipping GPU timestamp write outside title memory"
                    );
                });
                ClockWriteOutcome::SkippedInvalidDestination
            }
            Err(ClockWriteRefusal::UnalignedForMarker(addr)) => {
                static SEEN: std::sync::Once = std::sync::Once::new();
                SEEN.call_once(|| {
                    tracing::warn!(
                        dst = format_args!("{dst:#x}"),
                        addr = format_args!("{addr:#x}"),
                        "skipping GPU timestamp write to unaligned destination"
                    );
                });
                ClockWriteOutcome::SkippedInvalidDestination
            }
            Err(ClockWriteRefusal::UnsupportedQueue) if missing_family => {
                ClockWriteOutcome::Fallback(ClockWriteRefusal::NoAllocatorFamily.to_string())
            }
            Err(why) => ClockWriteOutcome::Fallback(why.to_string()),
        }
    }
}

#[cfg(test)]
mod batch_limit_tests {
    use super::{StreamRows, kernels::REGION_ROWS};

    /// A list that closes a batch at every draw took a whole table for each, until the memory below 4 GiB ran out.
    #[test]
    fn batches_of_one_draw_share_a_table() {
        let mut rows = StreamRows::default();
        let mut tables = 0;
        let mut seen = std::collections::HashSet::new();
        for _ in 0..4 * REGION_ROWS {
            let (table, records) = rows.take(1, || { tables += 1; Some((tables << 32, (tables << 32) + (1 << 31))) }).unwrap();
            assert!(seen.insert(table) && seen.insert(records), "two draws share a row");
        }
        assert_eq!(tables, 4);
    }
}

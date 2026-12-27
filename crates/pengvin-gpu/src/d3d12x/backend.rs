#![allow(clippy::too_many_arguments)]

use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use crate::frame::{CompositionClock, CompositionQuery};
use crate::vk::stalls::{Call, timed};
use crate::vk::{Submission, SubmitBatch};
use pengvin_probe::{Condvar, Mutex};
use pengvin_shader::{HwStage, ShaderOptions, spirv::StageInputs};
use smallvec::SmallVec;

pub(crate) use crate::vk::ffi::*;

mod nvidia;
mod refresh;
mod timestamps;

pengvin_core::switch!(RECT_FILL = "dev.gpu.rect_fill", NvidiaAndNvk, Launch, "Draws the title's rectangles whole instead of through a geometry stage.");

static COMPILE_GATE: (Mutex<usize>, Condvar) = (Mutex::new(0), Condvar::new());

struct SharedCompileGate {
    active: usize,
    inline_waiting: usize,
}

static SHARED_COMPILE_GATE: (Mutex<SharedCompileGate>, Condvar) = (
    Mutex::new(SharedCompileGate {
        active: 0,
        inline_waiting: 0,
    }),
    Condvar::new(),
);

enum CompilePermit {
    InlineOnly,
    SharedPriority,
}

static COMPILE_LIMIT: AtomicUsize = AtomicUsize::new(0);

#[doc(hidden)]
pub fn set_compile_concurrency(n: usize) {
    COMPILE_LIMIT.store(n.max(1), Ordering::Relaxed);
}

pub(crate) fn compile_limit_override() -> usize {
    COMPILE_LIMIT.load(Ordering::Relaxed)
}

pub(crate) fn compile_policy() -> crate::vk::host::CompilePolicy {
    BACKEND
        .get()
        .and_then(|b| b.as_ref().ok())
        .map_or_else(
            crate::vk::host::CompilePolicy::free,
            |vk| vk.ctx.host().compile,
        )
}

pub(crate) fn texture_sweep_policy() -> Option<crate::vk::host::TextureSweepPolicy> {
    BACKEND
        .get()
        .and_then(|b| b.as_ref().ok())
        .and_then(|vk| vk.ctx.host().texture_sweep)
}

fn acquire_compile_permit(policy: crate::vk::host::CompilePolicy) -> Option<CompilePermit> {
    if policy.shared_compile_gate {
        let limit = policy.shared_limit(
            crate::d3d12x::compiler::host_threads(),
            crate::d3d12x::compiler::is_full_width(),
            COMPILE_LIMIT.load(Ordering::Relaxed),
        );
        let on_worker = crate::d3d12x::compiler::on_worker();
        let mut g = SHARED_COMPILE_GATE
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !on_worker {
            g.inline_waiting += 1;
            while g.active >= limit {
                g = SHARED_COMPILE_GATE
                    .1
                    .wait(g)
                    .unwrap_or_else(|e| e.into_inner());
            }
            g.inline_waiting = g.inline_waiting.saturating_sub(1);
        } else {
            while g.active >= limit || g.inline_waiting > 0 {
                g = SHARED_COMPILE_GATE
                    .1
                    .wait(g)
                    .unwrap_or_else(|e| e.into_inner());
            }
        }
        g.active += 1;
        return Some(CompilePermit::SharedPriority);
    }
    if crate::d3d12x::compiler::on_worker() {
        return None;
    }
    let mut active = COMPILE_GATE.0.lock().unwrap_or_else(|e| e.into_inner());
    let limit = match COMPILE_LIMIT.load(Ordering::Relaxed) {
        0 => crate::d3d12x::compiler::inline_limit(),
        n => n,
    };
    while *active >= limit {
        active = COMPILE_GATE.1.wait(active).unwrap_or_else(|e| e.into_inner());
    }
    *active += 1;
    Some(CompilePermit::InlineOnly)
}

impl Drop for CompilePermit {
    fn drop(&mut self) {
        match self {
            CompilePermit::InlineOnly => {
                let mut active = COMPILE_GATE.0.lock().unwrap_or_else(|e| e.into_inner());
                *active = active.saturating_sub(1);
                COMPILE_GATE.1.notify_one();
            }
            CompilePermit::SharedPriority => {
                let mut g = SHARED_COMPILE_GATE
                    .0
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                g.active = g.active.saturating_sub(1);
                if g.inline_waiting > 0 {
                    SHARED_COMPILE_GATE.1.notify_all();
                } else {
                    SHARED_COMPILE_GATE.1.notify_one();
                }
            }
        }
    }
}

pub(super) const SHARED_PUSH_RANGE_BYTES: u32 = 256;

pub(crate) const TITLE_ADDRESS: u32 = 0x0000_0008;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "frame-work", derive(serde::Serialize, serde::Deserialize))]
pub(crate) enum QueueKind {
    Graphics,
    Compute,
    Transfer,
}

impl QueueKind {
    pub(crate) fn from_d3d12(kind: u32) -> Option<Self> {
        match kind {
            0 | 1 => Some(QueueKind::Graphics),
            2 => Some(QueueKind::Compute),
            3 => Some(QueueKind::Transfer),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SamplerDesc {
    pub mag: u32,
    pub min: u32,
    pub mip: u32,
    pub z: u32,
    pub mode: u32,
    pub address: [u32; 3],
    pub min_lod: f32,
    pub max_lod: f32,
    pub bias: f32,
    pub bias_secondary: f32,
    pub anisotropy: u32,
    pub compare: u32,
    pub border: [f32; 4],
    pub unnormalized: bool,
    pub truncate: bool,
    pub cube_wrap: bool,
    pub aniso_override: bool,
    pub perf_mip: Option<u32>,
    pub perf_z: u32,
}

impl SamplerDesc {
    pub(crate) fn warn_custom_border(&self) {
        if !self.address.contains(&4)
            || matches!(
                self.border,
                [0.0, 0.0, 0.0, 0.0] | [0.0, 0.0, 0.0, 1.0] | [1.0, 1.0, 1.0, 1.0]
            )
        {
            return;
        }
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            tracing::warn!(
                border = ?self.border,
                address = ?self.address,
                "a border-addressed sampler has a custom border color: it samples transparent black"
            );
        });
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct NativeImageHandle {
    pub image: VkImage,
    pub format: VkFormat,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: u32,
    pub dimension: u32,
}

type JobTimes = (std::time::Duration, std::time::Duration);

thread_local! {
    static COMPILING: RefCell<Option<String>> = const { RefCell::new(None) };
    static JOB_TIMES: std::cell::Cell<Option<JobTimes>> = const { std::cell::Cell::new(None) };
}

pub(crate) fn time_job<T>(job: impl FnOnce() -> T) -> (T, JobTimes) {
    let before = JOB_TIMES.with(|t| t.replace(Some(JobTimes::default())));
    let out = job();
    let times = JOB_TIMES.with(|t| t.replace(before)).unwrap_or_default();
    (out, times)
}

fn timed_into<T>(call: impl FnOnce() -> T, into: fn(&mut JobTimes, std::time::Duration)) -> T {
    if JOB_TIMES.with(|t| t.get()).is_none() {
        return call();
    }
    let at = std::time::Instant::now();
    let out = call();
    let took = at.elapsed();
    JOB_TIMES.with(|t| {
        if let Some(mut times) = t.get() {
            into(&mut times, took);
            t.set(Some(times));
        }
    });
    out
}

fn in_driver<T>(call: impl FnOnce() -> T) -> T {
    let _in_driver = pengvin_probe::span!("driver: a pipeline is made");
    timed_into(call, |times, took| times.0 += took)
}

fn waited<T>(take: impl FnOnce() -> T) -> T {
    timed_into(take, |times, took| times.1 += took)
}

pub(crate) fn naming(name: impl FnOnce() -> String) -> Naming {
    let name = tracing::enabled!(tracing::Level::DEBUG).then(name);
    Naming(name.map(|name| COMPILING.with(|c| c.replace(Some(name)))))
}

pub(crate) struct Naming(Option<Option<String>>);

impl Drop for Naming {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            COMPILING.with(|c| *c.borrow_mut() = before);
        }
    }
}

fn given_to_the_compiler(kind: &'static str) {
    if tracing::enabled!(tracing::Level::DEBUG) {
        COMPILING.with(|c| {
            let c = c.borrow();
            tracing::debug!(kind, pipeline = c.as_deref().unwrap_or("unnamed"), "the driver's compiler is given a pipeline");
        });
    }
}

pub(crate) struct VkBackend {
    pub(super) clocks: super::sync::Clocks,
    pub ctx: &'static crate::vk::VkContext,
    pub device: VkDevice,
    pub fns: DrawCommands,
    pub graphics_family: u32,
    pub compute_family: u32,
    pub transfer_family: u32,
    pub pipeline_layout: VkPipelineLayout,
    pub(super) grouped_compute: Option<crate::vk::generated::ComputeCommands>,
    pub host_gfx: pengvin_shader::HostGfx,
    shader_target: pengvin_shader::Target,
    gfx115_buffers: bool,
    pub descriptors: crate::d3d12x::descriptors::DescriptorBackend,
    pub(super) object_store: crate::d3d12x::object_store::ObjectStore,
    stage_set: crate::d3d12x::objects::StageSet,
    mesh_scratch: OnceLock<Option<crate::vk::VkBufferAlloc>>,
    lane_barriers: [LaneCommand; super::sync::LANES],
    presenter: Mutex<NativePresentation>,
}

struct LaneCommand {
    made: Mutex<Option<(VkCommandPool, VkCommandBuffer)>>,
    cmd: AtomicU64,
}

impl LaneCommand {
    const fn new() -> Self {
        Self { made: Mutex::new(None), cmd: AtomicU64::new(0) }
    }
}

#[derive(Default)]
struct NativePresentation {
    current: Option<crate::vk::SwapchainPresenter>,
    bound: Option<usize>,
    refused: Option<usize>,
    last_bind: Option<(usize, std::time::Instant)>,
}

fn surface_lost(why: &crate::vk::VkError) -> bool {
    matches!(why, crate::vk::VkError::Vulkan(_, crate::vk::ffi::VK_ERROR_SURFACE_LOST_KHR))
}

impl NativePresentation {
    fn begin_bind(&mut self, key: usize, now: std::time::Instant) -> bool {
        // A compositor may keep rejecting the same window, even on the first acquire
        // after successful creation. Limit reconstruction without sleeping the title.
        if self.refused == Some(key) || self.last_bind.is_some_and(|(window, at)| {
            window == key && now.duration_since(at) < std::time::Duration::from_millis(250)
        }) {
            return false;
        }
        self.last_bind = Some((key, now));
        true
    }

    fn bind_failed(&mut self, key: usize, why: &crate::vk::VkError) {
        if !surface_lost(why) && self.bound != Some(key) {
            self.refused = Some(key);
        }
    }
}

const QUERY_SLOTS_PER_LANE: usize = 64;

#[derive(Default)]
struct SubmissionQueries {
    clock: OnceLock<Option<CompositionClock>>,
    pool: Option<VkCommandPool>,
    slots: Vec<SubmissionQuery>,
}

struct SubmissionQuery {
    query: Arc<CompositionQuery>,
    markers: [VkCommandBuffer; 2],
    point: Option<(VkSemaphore, u64)>,
}

static SUBMISSION_QUERIES: [Mutex<SubmissionQueries>; super::sync::LANES] = [const {
    Mutex::new(SubmissionQueries {
        clock: OnceLock::new(),
        pool: None,
        slots: Vec::new(),
    })
}; super::sync::LANES];

#[derive(Clone, Copy)]
pub(crate) struct SubmitSegment<'a> {
    pub(crate) cmds: &'a [VkCommandBuffer],
    pub(crate) signals: &'a [(VkSemaphore, u64)],
}

#[derive(Clone, Copy)]
pub(crate) struct Around {
    pub(crate) ahead: usize,
    pub(crate) behind: usize,
    pub(crate) fence: VkFence,
}

impl Around {
    pub(crate) const NOTHING: Self = Self { ahead: 0, behind: 0, fence: VK_NULL_HANDLE };
}

#[derive(Clone, Copy)]
struct TitleBatch {
    index: usize,
    count: usize,
    prefix_cmds: usize,
    suffix_cmds: usize,
    completion: Option<(VkSemaphore, u64)>,
    /// The sampled run and present boundary the batch was enqueued under, not the ones current
    /// when it is sent.
    mark: Option<crate::frame::PresentMark>,
}

impl TitleBatch {
    fn new(
        inline_prologue: bool,
        count: usize,
        completion: Option<(VkSemaphore, u64)>,
        mark: Option<crate::frame::PresentMark>,
    ) -> Self {
        Self {
            index: usize::from(inline_prologue),
            count,
            prefix_cmds: 0,
            suffix_cmds: 0,
            completion,
            mark,
        }
    }

    fn range(self) -> std::ops::Range<usize> {
        self.index..self.index + self.count
    }

    fn cmd_bounds(self, batches: &[Submission<'_>]) -> Option<(usize, usize)> {
        let slice = &batches[self.range()];
        let has_title = |offset: usize, batch: &Submission<'_>| {
            let prefix = if offset == 0 { self.prefix_cmds } else { 0 };
            let suffix = if offset + 1 == slice.len() { self.suffix_cmds } else { 0 };
            batch.cmds.len() > prefix + suffix
        };
        let first = slice.iter().enumerate().position(|(o, b)| has_title(o, b))?;
        let last = slice.iter().enumerate().rposition(|(o, b)| has_title(o, b))?;
        Some((self.index + first, self.index + last))
    }

    fn timestamp_commands(
        self,
        batches: &[Submission<'_>],
        [start, end]: [VkCommandBuffer; 2],
    ) -> (usize, SmallVec<[VkCommandBufferSubmitInfo; 8]>, usize, SmallVec<[VkCommandBufferSubmitInfo; 8]>) {
        let (first_idx, last_idx) = self.cmd_bounds(batches).unwrap_or((self.index, self.index));
        let prefix = if first_idx == self.index { self.prefix_cmds } else { 0 };
        let suffix = if last_idx + 1 == self.index + self.count { self.suffix_cmds } else { 0 };
        let (before, first_title) = batches[first_idx].cmds.split_at(prefix);
        if first_idx == last_idx {
            let (title, after) = first_title.split_at(first_title.len().saturating_sub(suffix));
            let mut commands = SmallVec::with_capacity(before.len() + first_title.len() + 2);
            commands.extend_from_slice(before);
            commands.push(VkCommandBufferSubmitInfo::command(start));
            commands.extend_from_slice(title);
            commands.push(VkCommandBufferSubmitInfo::command(end));
            commands.extend_from_slice(after);
            return (first_idx, commands, last_idx, SmallVec::new());
        }
        let mut first = SmallVec::with_capacity(before.len() + first_title.len() + 1);
        first.extend_from_slice(before);
        first.push(VkCommandBufferSubmitInfo::command(start));
        first.extend_from_slice(first_title);
        let tail = batches[last_idx].cmds;
        let (title, after) = tail.split_at(tail.len().saturating_sub(suffix));
        let mut last = SmallVec::with_capacity(tail.len() + 1);
        last.extend_from_slice(title);
        last.push(VkCommandBufferSubmitInfo::command(end));
        last.extend_from_slice(after);
        (first_idx, first, last_idx, last)
    }

    fn install_markers<'a>(
        batches: &mut [Submission<'a>],
        first_idx: usize,
        first: &'a [VkCommandBufferSubmitInfo],
        last_idx: usize,
        last: &'a [VkCommandBufferSubmitInfo],
    ) {
        batches[first_idx].cmds = first;
        if last_idx != first_idx {
            batches[last_idx].cmds = last;
        }
    }
}

impl Drop for VkBackend {
    fn drop(&mut self) {
        for slot in &self.lane_barriers {
            if let Some((pool, _)) = slot.made.lock().unwrap_or_else(|e| e.into_inner()).take() {
                self.destroy_command_pool(pool);
            }
        }
    }
}

unsafe impl Send for VkBackend {}
unsafe impl Sync for VkBackend {}

static BACKEND: OnceLock<Result<VkBackend, String>> = OnceLock::new();
static PRESENT_COUNT: AtomicU64 = AtomicU64::new(0);

fn init_backend() -> Result<VkBackend, String> {
    pengvin_shader::lane::stop_when(pengvin_win32::psm::ending);
    super::twins::register();
    let mut why = String::new();
    let made = make_backend(&mut why).ok_or_else(|| {
        if why.is_empty() { "the d3d12x backend was not made".into() } else { why }
    });
    // The title's store hook wakes this thread and must never have to spawn it.
    crate::d3d12x::queue::start_drain();
    if made.is_ok() && crate::vk::tape::warm::can() {
        super::compiler::submit_later(super::warm_plans::make_ready);
    }
    crate::d3d12x::list::joined::install();
    crate::d3d12x::list::swarm::install();
    crate::d3d12x::list::measured::install();
    made
}

fn make_backend(why: &mut String) -> Option<VkBackend> {
    let ctx = match crate::vk::VkContext::global() {
        Ok(ctx) => ctx,
        Err(err) => {
            *why = format!("no Vulkan device: {err}");
            return None;
        }
    };
    crate::vk::in_order::install(ctx);
    let dev = ctx.device;
    let fns = match ctx.draw_commands() {
        Ok(fns) => fns,
        Err(refusal) => {
            tracing::error!("{refusal}");
            *why = refusal.to_string();
            return None;
        }
    };

    let host = ctx.host();
    let host_gfx = match host.shader_generation() {
        Ok(generation) => generation,
        Err(refusal) => {
            tracing::error!("{refusal}");
            *why = refusal.to_string();
            return None;
        }
    };
    let Some(mut shader_target) = host.shader_target() else {
        tracing::error!("{}: {}", ctx.device_name, crate::vk::host::Refusal::NoTarget);
        return None;
    };

    if ctx.properties.vendor_id == pengvin_core::gpu::NVIDIA {
        nvidia::specialize(&mut shader_target);
    }

    let graphics_family = ctx.graphics_queue().family();
    let compute_family = ctx.compute_queue().family();
    let transfer_family = ctx.transfer_queue().family();

    let descriptors = match crate::d3d12x::descriptors::DescriptorBackend::new(
        ctx,
        host.descriptors(),
    ) {
        Ok(descriptors) => descriptors,
        Err(err) => {
            tracing::error!(%err, "descriptor backend not made");
            *why = format!("descriptor backend not made: {err}");
            return None;
        }
    };
    shader_target.texel_windows = matches!(&descriptors,
        crate::d3d12x::descriptors::DescriptorBackend::Indexed(indexed) if indexed.texel_windows());
    shader_target.joined_images = matches!(&descriptors,
        crate::d3d12x::descriptors::DescriptorBackend::Indexed(indexed) if indexed.joined_images());
    shader_target.card_cells = descriptors.cells().is_some_and(|cells| cells.in_sets());
    shader_target.flat_images = descriptors.heap().is_some();
    shader_target.lane_ir = matches!(&descriptors,
        crate::d3d12x::descriptors::DescriptorBackend::Indexed(indexed) if indexed.lanes());
    if ctx.driver_id == VK_DRIVER_ID_MESA_NVK && !shader_target.lane_ir {
        let format = ctx.um_caps().shader_module & 0xffff;
        *why = if host.shader_facts.nvk_shader_model == 0 || (format != 0 && format < pengvin_shader::NUMBERED_VERSION) {
            "Update the bundled NVK driver to load these shaders."
        } else if format == 0 {
            "NVK needs the patched Nouveau module to access the title's memory."
        } else if !ctx.extensions.image_numbers {
            "NVK can't access image handles with the current Vulkan setup."
        } else {
            "NVK can't load these shaders on this card."
        }
        .into();
        tracing::error!(
            format,
            model = host.shader_facts.nvk_shader_model,
            version = host.shader_facts.nvk_shader_version,
            numbered = ctx.extensions.image_numbers,
            addresses = ?shader_target.addresses,
            "{why}"
        );
        return None;
    }
    shader_target.image_handles = shader_target.lane_ir;
    shader_target.lane_ir |= shader_target.nvidia_shapes
        && !shader_target.nvk_ir
        && matches!(&descriptors,
            crate::d3d12x::descriptors::DescriptorBackend::Indexed(indexed) if indexed.numbered() && indexed.cells().is_some_and(|cells| cells.in_sets()));
    shader_target.root_buffers = descriptors.roots().is_some();
    shader_target.view_facts = shader_target.nvidia_shapes
        && !shader_target.nvk_ir
        && shader_target.descriptors == pengvin_shader::spirv::Descriptors::Indexed
        && crate::d3d12x::descriptors::indexed::roots::VIEW_FACTS.on();
    let set_layouts = descriptors.set_layouts();

    let push_range = VkPushConstantRange {
        stageFlags: VK_SHADER_STAGE_ALL,
        offset: 0,
        size: SHARED_PUSH_RANGE_BYTES,
    };
    let layout_info = VkPipelineLayoutCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        setLayoutCount: set_layouts.len() as u32,
        pSetLayouts: if set_layouts.is_empty() {
            std::ptr::null()
        } else {
            set_layouts.as_ptr()
        },
        pushConstantRangeCount: 1,
        pPushConstantRanges: &push_range,
    };
    let mut pipeline_layout = VK_NULL_HANDLE;
    let res = unsafe {
        (ctx.dev.create_pipeline_layout)(dev, &layout_info, std::ptr::null(), &mut pipeline_layout)
    };
    if res != VK_SUCCESS {
        tracing::error!(res, "vkCreatePipelineLayout failed");
        *why = format!("vkCreatePipelineLayout failed: {res}");
        return None;
    }

    let gfx115_buffers = ctx.gfx11_5()
        && shader_target.gfx == pengvin_shader::HostGfx::Gfx11
        && shader_target.addresses == pengvin_shader::spirv::Addresses::Identity
        && shader_target.descriptors == pengvin_shader::spirv::Descriptors::Raw;
    let gfx11_native_buffers = host.unified_memory() && crate::d3d12x::card_formats::gfx11_native_on(host.gfx11_0());
    tracing::info!(
        device = %ctx.device_name,
        graphics_family,
        compute_family,
        transfer_family,
        lanes = ctx.lanes().len(),
        descriptor_buffer = ctx.descriptors().is_supported(),
        mesh_shader = fns.cmd_draw_mesh_tasks_ext.is_some(),
        mesh_via_compute = shader_target.mesh_via_compute,
        nvk_ir = shader_target.nvk_ir,
        texel_windows = shader_target.texel_windows,
        lane_ir = shader_target.lane_ir,
        module_identifiers = ctx.module_identifier_fn().is_some(),
        ?host_gfx,
        shader_target = crate::vk::host::describe_target(&shader_target),
        gfx11_native_buffers,
        gfx115_buffers,
        "d3d12x Vulkan 1.4 backend attached to single VkContext"
    );

    let props = &ctx.properties;
    let identity = crate::d3d12x::object_store::ObjectStoreIdentity::of(
        (props.vendor_id, props.device_id),
        ctx.shader_binary_uuid,
        ctx.shader_binary_version,
        &stored_layout(&descriptors.layout_description()),
    );
    let base = crate::d3d12x::object_store::resolve_object_store_dir();
    let identity = if ctx.host().descriptors() == crate::vk::host::Descriptors::Indexed {
        identity.with_samplers(&base)
    } else {
        identity
    };
    let object_store = crate::d3d12x::object_store::ObjectStore::open(base, identity);
    super::pipeline::load_outputs(&object_store);
    tracing::info!(
        dir = %object_store.root().display(),
        shader_binary_version = ctx.shader_binary_version,
        entries = object_store.entry_count(),
        "shader object store opened (#1701 D33)"
    );
    object_store.prune_other_identities();

    let clocks = match super::sync::Clocks::new(ctx) {
        Ok(clocks) => clocks,
        Err(err) => {
            unsafe { (ctx.dev.destroy_pipeline_layout)(dev, pipeline_layout, std::ptr::null()) };
            *why = format!("could not track queue completion: {err}");
            return None;
        }
    };
    let turns = compute_family != graphics_family
        && crate::vk::stalls::nvk_scratch_of(ctx).is_some_and(|scratch| !scratch.beside);
    crate::vk::tape::takes_turns(turns);
    if turns {
        tracing::info!(on_graphics = crate::vk::tape::one_queue(), "the driver runs compute in turns with graphics");
    }
    Some(VkBackend {
        clocks,
        ctx,
        device: dev,
        fns,
        graphics_family,
        compute_family,
        transfer_family,
        pipeline_layout,
        grouped_compute: unsafe { crate::vk::generated::ComputeCommands::new(ctx, pipeline_layout) },
        host_gfx,
        shader_target,
        gfx115_buffers,
        descriptors,
        object_store,
        stage_set: crate::d3d12x::objects::StageSet::graphics(
            ctx.tessellation_shader,
            ctx.geometry_shader,
            ctx.task_shader,
            ctx.extensions.mesh_shader,
        ),
        mesh_scratch: OnceLock::new(),
        lane_barriers: [const { LaneCommand::new() }; super::sync::LANES],
        presenter: Mutex::new(NativePresentation::default()),
    })
}

fn stored_layout(description: &[u8]) -> Vec<u8> {
    let mut out = object_layout(description);
    if crate::vk::warps::asked() {
        crate::vk::warps::layout(&mut out);
    }
    out
}

fn object_layout(description: &[u8]) -> Vec<u8> {
    let mut out = description.to_vec();
    for word in [VK_SHADER_STAGE_ALL, 0, SHARED_PUSH_RANGE_BYTES] {
        out.extend_from_slice(&word.to_le_bytes());
    }
    out
}

pub(crate) fn get() -> Option<&'static VkBackend> {
    BACKEND.get_or_init(init_backend).as_ref().ok()
}

pub(super) fn await_backend() -> Option<&'static VkBackend> {
    BACKEND.wait().as_ref().ok()
}

pub(crate) fn initialized() -> Option<&'static VkBackend> {
    BACKEND.get().and_then(|b| b.as_ref().ok())
}

impl VkBackend {
    pub(crate) fn object_store_root(&self) -> &std::path::Path {
        self.object_store.root()
    }

    pub(super) fn shader_object_cache(&self) -> Option<pengvin_core::bench_stats::ShaderObjectCache> {
        self.object_store.cache_observation()
    }

    pub(crate) fn stored_object(&self, key: &[u8; 32]) -> Option<Vec<u8>> {
        self.object_store.load(key)
    }

    pub(crate) fn warm_object_binary(&self, key: &[u8; 32]) -> Option<Vec<u8>> {
        self.object_store.load_binary(key, false)
    }

    pub(crate) fn stored_object_by_spirv(&self, spirv_key: &[u8; 32]) -> Option<Vec<u8>> {
        self.object_store.load_spirv(spirv_key)
    }

    pub(crate) fn record_delta_hit(&self) {
        self.object_store.record_delta_hit();
    }

    pub(crate) fn keeps_objects(&self) -> bool {
        crate::d3d12x::object_store::ObjectStore::keeps()
    }

    pub(crate) fn object_is_stored(&self, key: &[u8; 32]) -> bool {
        self.object_store.contains(key)
    }

    pub(crate) fn object_is_stored_by_spirv(&self, spirv_key: &[u8; 32]) -> bool {
        self.object_store.contains_spirv(spirv_key)
    }

    pub(crate) fn store_object_with_spirv(
        &self,
        key: &[u8; 32],
        spirv_key: Option<&[u8; 32]>,
        replace_spirv: bool,
        binary: &[u8],
    ) -> std::io::Result<()> {
        self.object_store.save_with_spirv(key, spirv_key, replace_spirv, binary)
    }

    pub(crate) fn store_merged(
        &self,
        key: &[u8; 32],
        merged: &[u8; 32],
        variant: u32,
        proof: Option<&[u8; 32]>,
    ) -> std::io::Result<()> {
        self.object_store.save_merged(key, merged, variant, proof).map(drop)
    }

    pub(crate) fn stored_merged(&self, key: &[u8; 32]) -> Option<([u8; 32], u32)> {
        self.object_store.load_merged(key)
    }

    pub(crate) fn stage_set(&self) -> &crate::d3d12x::objects::StageSet {
        &self.stage_set
    }
}

pub(crate) fn object_store_stats() -> Option<String> {
    Some(initialized()?.object_store.stats().summary())
}

pub(crate) fn ready() -> Result<(), String> {
    match BACKEND.get_or_init(init_backend) {
        Ok(_) => Ok(()),
        Err(why) => Err(why.clone()),
    }
}

impl VkBackend {
    pub(crate) fn queue_family(&self, kind: QueueKind) -> u32 {
        match kind {
            QueueKind::Graphics => self.graphics_family,
            QueueKind::Compute => self.compute_family,
            QueueKind::Transfer => self.transfer_family,
        }
    }

    pub(crate) fn queue_kind_for_family(
        family: u32,
        graphics_family: u32,
        compute_family: u32,
    ) -> QueueKind {
        if family == graphics_family {
            QueueKind::Graphics
        } else if family == compute_family {
            QueueKind::Compute
        } else {
            QueueKind::Transfer
        }
    }

    pub(crate) fn barrier_queue_kind(&self, kind: QueueKind) -> QueueKind {
        Self::queue_kind_for_family(
            self.queue_family(kind),
            self.graphics_family,
            self.compute_family,
        )
    }

    pub(crate) fn copies_on_dma(&self) -> bool {
        self.transfer_family != self.compute_family && self.transfer_family != self.graphics_family
    }

    pub(crate) fn create_family_pool(&self, family: u32) -> Option<VkCommandPool> {
        self.try_create_family_pool(family).ok()
    }

    pub(super) fn try_create_family_pool(&self, family: u32) -> Result<VkCommandPool, VkResult> {
        let info = VkCommandPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queueFamilyIndex: family,
        };
        let mut pool = VK_NULL_HANDLE;
        let res = unsafe {
            (self.ctx.dev.create_command_pool)(self.device, &info, std::ptr::null(), &mut pool)
        };
        if res != VK_SUCCESS {
            return Err(res);
        }
        if pool == VK_NULL_HANDLE {
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        }
        COMMAND_POOLS.lock().unwrap_or_else(|e| e.into_inner()).insert(pool, 0);
        Ok(pool)
    }

    pub(crate) fn destroy_command_pool(&self, pool: VkCommandPool) {
        if pool != VK_NULL_HANDLE {
            if let Some(held) = COMMAND_POOLS.lock().unwrap_or_else(|e| e.into_inner()).remove(&pool) {
                COMMAND_BUFFERS_FREED.fetch_add(held, Ordering::Relaxed);
            }
            unsafe { (self.ctx.dev.destroy_command_pool)(self.device, pool, std::ptr::null()) };
        }
    }

    pub(crate) fn reset_command_pool(&self, pool: VkCommandPool) -> bool {
        if pool == VK_NULL_HANDLE {
            return true;
        }
        unsafe { (self.ctx.dev.reset_command_pool)(self.device, pool, 0) == VK_SUCCESS }
    }

    pub(crate) fn allocate_command_buffer(
        &self,
        pool: VkCommandPool,
        secondary: bool,
    ) -> Option<VkCommandBuffer> {
        self.try_allocate_command_buffer(pool, secondary).ok()
    }

    pub(super) fn try_allocate_command_buffer(
        &self,
        pool: VkCommandPool,
        secondary: bool,
    ) -> Result<VkCommandBuffer, VkResult> {
        if pool == VK_NULL_HANDLE {
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        }
        let info = VkCommandBufferAllocateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: std::ptr::null(),
            commandPool: pool,
            level: if secondary {
                VK_COMMAND_BUFFER_LEVEL_SECONDARY
            } else {
                VK_COMMAND_BUFFER_LEVEL_PRIMARY
            },
            commandBufferCount: 1,
        };
        let mut cmd = 0usize;
        let res = unsafe { (self.ctx.dev.allocate_command_buffers)(self.device, &info, &mut cmd) };
        if res != VK_SUCCESS {
            return Err(res);
        }
        if cmd == 0 {
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        }
        *COMMAND_POOLS.lock().unwrap_or_else(|e| e.into_inner()).entry(pool).or_default() += 1;
        Ok(cmd)
    }

    /// Mesa's common command pool keeps freed command buffers (`vk_command_buffer_recycle_or_destroy`); trimming the pool destroys them.
    pub(crate) fn free_command_buffers(&self, pool: VkCommandPool, cmds: &[VkCommandBuffer]) {
        if pool == VK_NULL_HANDLE || cmds.is_empty() {
            return;
        }
        unsafe {
            (self.ctx.dev.free_command_buffers)(self.device, pool, cmds.len() as u32, cmds.as_ptr());
            (self.fns.trim_command_pool)(self.device, pool, 0);
        }
        if let Some(n) = COMMAND_POOLS.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&pool) {
            *n = n.saturating_sub(cmds.len() as u64);
        }
        COMMAND_BUFFERS_FREED.fetch_add(cmds.len() as u64, Ordering::Relaxed);
    }

    pub(crate) fn create_query_pool(&self, query_type: u32, count: u32, statistics: u32) -> Option<VkQueryPool> {
        let info = VkQueryPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            queryType: query_type,
            queryCount: count,
            pipelineStatistics: statistics,
        };
        let mut pool = VK_NULL_HANDLE;
        let res = unsafe { (self.ctx.dev.create_query_pool)(self.device, &info, std::ptr::null(), &mut pool) };
        if res != VK_SUCCESS || pool == VK_NULL_HANDLE {
            return None;
        }
        unsafe { (self.fns.reset_query_pool)(self.device, pool, 0, count) };
        Some(pool)
    }

    pub(crate) fn write_timestamp(&self, cmd: VkCommandBuffer, stage: VkPipelineStageFlags2, pool: VkQueryPool, query: u32) {
        unsafe { (self.ctx.dev.cmd_write_timestamp2)(cmd, stage, pool, query) };
    }

    #[cfg(test)]
    pub(crate) fn query_results<const N: usize>(&self, pool: VkQueryPool, first: u32) -> Option<[u64; N]> {
        let get = self.ctx.dev.get_query_pool_results;
        let mut out = [0u64; N];
        let res = unsafe { get(self.device, pool, first, N as u32, size_of_val(&out), out.as_mut_ptr().cast(), 8, VK_QUERY_RESULT_64_BIT) };
        (res == VK_SUCCESS).then_some(out)
    }

    pub(crate) fn no_target_area(&self) -> (u32, u32) {
        let limits = &self.ctx.properties.limits;
        (limits.max_framebuffer_width.clamp(4096, 16384), limits.max_framebuffer_height.clamp(4096, 16384))
    }

    pub(crate) fn timestamps(&self, lane: usize) -> (f64, bool) {
        let period = f64::from(self.ctx.properties.limits.timestamp_period);
        (period, self.ctx.timestamp_bits(self.lane_family(lane)) != 0 && period > 0.0)
    }

    pub(crate) fn supports_clock_query(&self, family: u32) -> bool {
        self.ctx.queue_families.get(family as usize).is_some_and(|props| {
            clock_query_supported(
                props.queueFlags,
                props.timestampValidBits,
                f64::from(self.ctx.properties.limits.timestamp_period),
            )
        })
    }

    pub(crate) fn reset_query_pool(&self, pool: VkQueryPool, count: u32) {
        unsafe { (self.fns.reset_query_pool)(self.device, pool, 0, count) };
    }

    pub(crate) fn destroy_query_pool(&self, pool: VkQueryPool) {
        if pool != VK_NULL_HANDLE {
            unsafe { (self.ctx.dev.destroy_query_pool)(self.device, pool, std::ptr::null()) };
        }
    }

    pub(crate) fn begin_command_buffer(&self, cmd: VkCommandBuffer) -> bool {
        self.begin_command_buffer_for(cmd, 0, || None)
    }

    pub(crate) fn begin_command_buffer_for(&self, cmd: VkCommandBuffer, owner: u64, order_queries: impl FnOnce() -> Option<u32>) -> bool {
        self.try_begin_command_buffer_for(cmd, owner, order_queries).is_ok()
    }

    pub(super) fn try_begin_command_buffer_for(
        &self,
        cmd: VkCommandBuffer,
        owner: u64,
        order_queries: impl FnOnce() -> Option<u32>,
    ) -> Result<(), VkResult> {
        let info = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: std::ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
            pInheritanceInfo: std::ptr::null(),
        };
        super::pass_time::began(cmd);
        crate::vk::tape::open(cmd);
        let res = timed(Call::Begin, || unsafe { (self.ctx.dev.begin_command_buffer)(cmd, &info) });
        if res != VK_SUCCESS {
            return Err(res);
        }
        if pengvin_probe::ON {
            crate::vk::probe::began_ordered(cmd, owner, info.flags, order_queries);
        }
        Ok(())
    }

    pub(crate) fn end_command_buffer(&self, cmd: VkCommandBuffer) -> bool {
        self.try_end_command_buffer(cmd).is_ok()
    }

    pub(super) fn try_end_command_buffer(&self, cmd: VkCommandBuffer) -> Result<(), VkResult> {
        crate::vk::probe::ending(cmd);
        super::pass_time::ending(cmd);
        let res = timed(Call::End, || unsafe { (self.ctx.dev.end_command_buffer)(cmd) });
        super::list::stock::ended(cmd);
        if res == VK_SUCCESS { Ok(()) } else { Err(res) }
    }

    pub(super) fn reset_command_buffer(&self, cmd: VkCommandBuffer) -> Result<(), VkResult> {
        let res = unsafe { (self.ctx.dev.reset_command_buffer)(cmd, 0) };
        if res == VK_SUCCESS { Ok(()) } else { Err(res) }
    }

    pub(crate) fn semaphore_value(&self, sem: VkSemaphore) -> u64 {
        self.semaphore_read(sem).unwrap_or(0)
    }

    pub(crate) fn semaphore_read(&self, sem: VkSemaphore) -> Result<u64, VkResult> {
        let mut val = 0u64;
        let res = unsafe { (self.ctx.dev.get_semaphore_counter_value)(self.device, sem, &mut val) };
        if res == crate::vk::ffi::VK_ERROR_DEVICE_LOST {
            super::report_failure("VK_ERROR_DEVICE_LOST in vkGetSemaphoreCounterValue", true);
        }
        if res == VK_SUCCESS {
            crate::vk::sent::observed(sem, val);
            Ok(val)
        } else {
            Err(res)
        }
    }

    pub(crate) fn signal_semaphore(&self, sem: VkSemaphore, value: u64) -> bool {
        let info = VkSemaphoreSignalInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
            pNext: std::ptr::null(),
            semaphore: sem,
            value,
        };
        let res = unsafe { (self.ctx.dev.signal_semaphore)(self.device, &info) };
        if res == crate::vk::ffi::VK_ERROR_DEVICE_LOST {
            super::report_failure("VK_ERROR_DEVICE_LOST in vkSignalSemaphore", true);
        }
        if res == VK_SUCCESS {
            crate::vk::sent::observed(sem, value);
        }
        res == VK_SUCCESS
    }

    pub(crate) fn wait_semaphores(&self, points: &[(VkSemaphore, u64)], any: bool, timeout_ns: u64) -> bool {
        let many: (Vec<VkSemaphore>, Vec<u64>);
        let (sems, vals) = match points {
            [] => return true,
            [(sem, value)] => (std::slice::from_ref(sem), std::slice::from_ref(value)),
            _ => {
                many = points.iter().copied().unzip();
                (many.0.as_slice(), many.1.as_slice())
            }
        };
        let info = VkSemaphoreWaitInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            pNext: std::ptr::null(),
            flags: if any { VK_SEMAPHORE_WAIT_ANY_BIT } else { 0 },
            semaphoreCount: sems.len() as u32,
            pSemaphores: sems.as_ptr(),
            pValues: vals.as_ptr(),
        };
        let _waiting = pengvin_probe::waiting(pengvin_probe::Wait::Fence, 0, 0);
        let done = crate::vk::context::wait_gpu(timeout_ns, "VK_ERROR_DEVICE_LOST in vkWaitSemaphores", |ns| {
            unsafe { (self.ctx.dev.wait_semaphores)(self.device, &info, ns) }
        }) == VK_SUCCESS;
        if done && (!any || points.len() == 1) {
            for &(sem, value) in points {
                crate::vk::sent::observed(sem, value);
            }
        }
        done
    }

    pub(crate) fn lanes(&self) -> usize {
        self.ctx.lanes().len()
    }

    pub(crate) fn urgent_lane(&self) -> Option<usize> {
        self.ctx.urgent_lane().filter(|&lane| self.lane_kept_apart(lane))
    }

    pub(crate) fn kept_lane(&self) -> Option<usize> {
        self.ctx.kept_lane().filter(|&lane| self.lane_kept_apart(lane))
    }

    fn lane_kept_apart(&self, lane: usize) -> bool {
        lane < self.lanes().min(crate::d3d12x::sync::LANES) && !self.lane_is_dma(lane)
    }

    pub(crate) fn lane_family(&self, lane: usize) -> u32 {
        self.ctx.lanes().get(lane).map_or(self.graphics_family, |q| q.family())
    }

    pub(crate) fn lane_is_dma(&self, lane: usize) -> bool {
        self.copies_on_dma() && self.lane_family(lane) == self.transfer_family
    }

    /// Reusable `SIMULTANEOUS_USE` command buffer holding a full `ALL_COMMANDS` memory barrier for `lane`.
    pub(crate) fn lane_barrier_cmd(&self, lane: usize) -> Option<VkCommandBuffer> {
        self.lane_command(self.lane_barriers.get(lane)?, lane, |cmd| self.ctx.memory_barrier(cmd))
    }

    fn lane_command(&self, slot: &LaneCommand, lane: usize, record: impl FnOnce(VkCommandBuffer)) -> Option<VkCommandBuffer> {
        let cached = slot.cmd.load(Ordering::Acquire);
        if cached != 0 {
            return Some(cached as VkCommandBuffer);
        }
        let mut made = slot.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, cmd)) = *made {
            return Some(cmd);
        }
        let family = self.lane_family(lane);
        let pool = self.create_family_pool(family)?;
        let Some(cmd) = self.allocate_command_buffer(pool, false) else {
            self.destroy_command_pool(pool);
            return None;
        };
        // Use `VkContext::begin_commands` directly rather than `try_begin_command_buffer_for`:
        // probing records single-use `Stamper::Driver` chunks that are recycled on end, which is
        // invalid for a reusable `SIMULTANEOUS_USE` command buffer.
        if self.ctx.begin_commands(cmd, VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT).is_err() {
            self.destroy_command_pool(pool);
            return None;
        }
        record(cmd);
        if unsafe { (self.ctx.dev.end_command_buffer)(cmd) } != VK_SUCCESS {
            self.destroy_command_pool(pool);
            return None;
        }
        *made = Some((pool, cmd));
        slot.cmd.store(cmd as u64, Ordering::Release);
        Some(cmd)
    }

    pub(crate) fn queue_submit2_with_card(
        &self,
        lane: usize,
        cmds: &[VkCommandBuffer],
        waits: &[(VkSemaphore, u64)],
        signals: &[(VkSemaphore, u64)],
        card_waits: &[(VkSemaphore, u64)],
    ) -> Result<(), VkResult> {
        let segments = [SubmitSegment { cmds, signals }];
        self.queue_submit_segments(lane, &segments, waits, card_waits, false, false, None, Around::NOTHING)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn queue_submit_batches(
        &self,
        lane: usize,
        cmds: &[VkCommandBuffer],
        waits: &[(VkSemaphore, u64)],
        signals: &[(VkSemaphore, u64)],
        card_waits: &[(VkSemaphore, u64)],
        ordered_completion: bool,
        title: bool,
        mark: Option<crate::frame::PresentMark>,
    ) -> Result<(), VkResult> {
        let segments = [SubmitSegment { cmds, signals }];
        self.queue_submit_segments(lane, &segments, waits, card_waits, ordered_completion, title, mark, Around::NOTHING)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn queue_submit_title_batch(
        &self,
        lane: usize,
        segments: &[SubmitSegment<'_>],
        waits: &[(VkSemaphore, u64)],
        card_waits: &[(VkSemaphore, u64)],
        ordered_completion: bool,
        title: bool,
        mark: Option<crate::frame::PresentMark>,
        around: Around,
    ) -> Result<(), VkResult> {
        self.queue_submit_segments(lane, segments, waits, card_waits, ordered_completion, title, mark, around)
    }
    fn merge_prologue_submission(
        prologue_cmds: &[VkCommandBuffer],
        prologue_waits: &[(VkSemaphore, u64)],
        prologue_signals: &[(VkSemaphore, u64)],
        cmds: &[VkCommandBuffer],
        waits: &[(VkSemaphore, u64)],
        signals: &[(VkSemaphore, u64)],
    ) -> (
        SmallVec<[VkCommandBuffer; 8]>,
        SmallVec<[(VkSemaphore, u64); 8]>,
        SmallVec<[(VkSemaphore, u64); 4]>,
    ) {
        let mut merged_cmds =
            SmallVec::<[VkCommandBuffer; 8]>::with_capacity(prologue_cmds.len() + cmds.len());
        merged_cmds.extend_from_slice(prologue_cmds);
        merged_cmds.extend_from_slice(cmds);

        let mut merged_waits =
            SmallVec::<[(VkSemaphore, u64); 8]>::with_capacity(prologue_waits.len() + waits.len());
        for &(sem, val) in prologue_waits.iter().chain(waits.iter()) {
            if let Some(existing) = merged_waits.iter_mut().find(|(s, _)| *s == sem) {
                existing.1 = existing.1.max(val);
            } else {
                merged_waits.push((sem, val));
            }
        }

        let mut merged_signals = SmallVec::<[(VkSemaphore, u64); 4]>::with_capacity(
            prologue_signals.len() + signals.len(),
        );
        merged_signals.extend_from_slice(prologue_signals);
        merged_signals.extend_from_slice(signals);

        (merged_cmds, merged_waits, merged_signals)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn queue_submit2_with_prologue(
        &self,
        lane: usize,
        prologue_cmds: &[VkCommandBuffer],
        prologue_waits: &[(VkSemaphore, u64)],
        prologue_signals: &[(VkSemaphore, u64)],
        ready: Option<(VkSemaphore, u64)>,
        segments: &[SubmitSegment<'_>],
        waits: &[(VkSemaphore, u64)],
        ordered_completion: bool,
        card_waits: &[(VkSemaphore, u64)],
        title: bool,
        mark: Option<crate::frame::PresentMark>,
        around: Around,
    ) -> Result<bool, VkResult> {
        let first = segments.first().ok_or(VK_ERROR_INITIALIZATION_FAILED)?;
        let completion = segments.last().and_then(|s| s.signals.last().copied());
        if !super::queue::card_waits_running() {
            let (merged_cmds, merged_waits, merged_signals) = Self::merge_prologue_submission(
                prologue_cmds,
                prologue_waits,
                prologue_signals,
                first.cmds,
                waits,
                first.signals,
            );
            if let Some(release) = ready {
                let release = [release];
                let copy = SubmitBatch::new(prologue_cmds, &merged_waits, &release, card_waits);
                let mut main = SmallVec::<[SubmitBatch; 4]>::with_capacity(segments.len());
                main.push(SubmitBatch::new(first.cmds, &[], &merged_signals, &[]));
                for seg in &segments[1..] {
                    main.push(SubmitBatch::new(seg.cmds, &[], seg.signals, &[]));
                }
                let timing = title.then(|| TitleBatch {
                    suffix_cmds: around.behind,
                    ..TitleBatch::new(true, segments.len(), completion, mark)
                });
                return self
                    .send_segments_inner(lane, Some(&copy), &main, ordered_completion, timing, true, around.fence)
                    .map(|_| true);
            }
            let mut main = SmallVec::<[SubmitBatch; 4]>::with_capacity(segments.len());
            main.push(SubmitBatch::new(&merged_cmds, &merged_waits, &merged_signals, card_waits));
            for seg in &segments[1..] {
                main.push(SubmitBatch::new(seg.cmds, &[], seg.signals, &[]));
            }
            let timing = title.then(|| TitleBatch {
                prefix_cmds: prologue_cmds.len(),
                suffix_cmds: around.behind,
                ..TitleBatch::new(false, segments.len(), completion, mark)
            });
            return self
                .send_segments_inner(lane, None, &main, ordered_completion, timing, true, around.fence)
                .map(|_| false);
        }
        let prologue = SubmitBatch::new(prologue_cmds, prologue_waits, prologue_signals, card_waits);
        let mut main = SmallVec::<[SubmitBatch; 4]>::with_capacity(segments.len());
        main.push(SubmitBatch::new(first.cmds, waits, first.signals, card_waits));
        for seg in &segments[1..] {
            main.push(SubmitBatch::new(seg.cmds, &[], seg.signals, &[]));
        }
        let timing = title.then(|| TitleBatch {
            suffix_cmds: around.behind,
            ..TitleBatch::new(true, segments.len(), completion, mark)
        });
        self.send_segments_inner(lane, Some(&prologue), &main, ordered_completion, timing, true, around.fence)
            .map(|_| false)
    }

    #[allow(clippy::too_many_arguments)]
    fn queue_submit_segments(
        &self,
        lane: usize,
        segments: &[SubmitSegment<'_>],
        waits: &[(VkSemaphore, u64)],
        card_waits: &[(VkSemaphore, u64)],
        ordered_completion: bool,
        title: bool,
        mark: Option<crate::frame::PresentMark>,
        around: Around,
    ) -> Result<(), VkResult> {
        let _submitting = pengvin_probe::span!("vk: work is submitted", lane);
        let first = segments.first().ok_or(VK_ERROR_INITIALIZATION_FAILED)?;
        let completion = segments.last().and_then(|s| s.signals.last().copied());
        let mut main = SmallVec::<[SubmitBatch; 4]>::with_capacity(segments.len());
        main.push(SubmitBatch::new(first.cmds, waits, first.signals, card_waits));
        for seg in &segments[1..] {
            main.push(SubmitBatch::new(seg.cmds, &[], seg.signals, &[]));
        }
        let timing = title.then(|| TitleBatch {
            prefix_cmds: around.ahead,
            suffix_cmds: around.behind,
            ..TitleBatch::new(false, segments.len(), completion, mark)
        });
        self.send_segments_inner(lane, None, &main, ordered_completion, timing, false, around.fence)?;
        #[cfg(feature = "frame-work")]
        if !title && let Some(mark) = mark {
            let views: SmallVec<[Submission<'_>; 4]> = main.iter().map(SubmitBatch::view).collect();
            super::work::submitted(mark, lane, &views, false);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn send_segments_inner(
        &self,
        lane: usize,
        prologue: Option<&SubmitBatch>,
        segments: &[SubmitBatch],
        ordered_completion: bool,
        timing: Option<TitleBatch>,
        inline_prologue: bool,
        fence: VkFence,
    ) -> Result<(), VkResult> {
        let ordered_completion = ordered_completion && !crate::vk::in_order::joins();
        let (last_batch, head) = segments.split_last().ok_or(VK_ERROR_INITIALIZATION_FAILED)?;
        let [last, after] = Self::split_completion(last_batch.view(), ordered_completion)?;
        let mut batches = SmallVec::<[Submission<'_>; 6]>::with_capacity(
            usize::from(prologue.is_some()) + segments.len() + usize::from(ordered_completion),
        );
        if let Some(p) = prologue {
            batches.push(p.view());
        }
        for seg in head {
            batches.push(seg.view());
        }
        batches.push(last);
        if ordered_completion {
            batches.push(after);
        }
        self.submit_raw(lane, &batches, inline_prologue, timing, fence)
    }

    fn split_completion(mut work: Submission<'_>, ordered: bool) -> Result<[Submission<'_>; 2], VkResult> {
        let mut after = Submission::default();
        if ordered {
            let (last, rest) = work.signals.split_last().ok_or(VK_ERROR_INITIALIZATION_FAILED)?;
            work.signals = rest;
            after.signals = std::slice::from_ref(last);
        }
        Ok([work, after])
    }

    fn submission_markers(
        &self,
        lane: usize,
        point: (VkSemaphore, u64),
        epoch: u64,
    ) -> Option<([VkCommandBuffer; 2], Arc<CompositionQuery>)> {
        let mut queries = SUBMISSION_QUERIES
            .get(lane)?
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let SubmissionQueries { clock, pool, slots } = &mut *queries;
        let family = self.lane_family(lane);
        let clock = clock
            .get_or_init(|| CompositionClock::for_queue(self.ctx, family))
            .as_ref()?;
        let completed = self.semaphore_read(point.0).ok();
        let reusable = slots.iter_mut().find(|slot| {
            Arc::strong_count(&slot.query) == 1
                && slot.point.is_none_or(|(sem, value)| {
                    sem == point.0 && completed.is_some_and(|done| done >= value)
                })
        });
        let slot = if let Some(slot) = reusable {
            slot
        } else {
            if slots.len() == QUERY_SLOTS_PER_LANE {
                return None;
            }
            if pool.is_none() {
                *pool = self.create_family_pool(family);
            }
            let query = clock.allocate()?;
            let markers = self.record_submission_markers((*pool)?, &query)?;
            slots.push(SubmissionQuery {
                query,
                markers,
                point: None,
            });
            slots.last_mut()?
        };
        // The existing lane timeline protects marker command buffers and their query pool from reuse in flight.
        clock.reset(Arc::get_mut(&mut slot.query)?, epoch);
        slot.point = Some(point);
        Some((slot.markers, Arc::clone(&slot.query)))
    }

    fn record_submission_markers(
        &self,
        pool: VkCommandPool,
        query: &CompositionQuery,
    ) -> Option<[VkCommandBuffer; 2]> {
        let start = self.allocate_command_buffer(pool, false)?;
        let Some(end) = self.allocate_command_buffer(pool, false) else {
            self.free_command_buffers(pool, &[start]);
            return None;
        };
        let markers = [start, end];
        for (index, (cmd, stage)) in markers
            .into_iter()
            .zip([
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
            ])
            .enumerate()
        {
            if !self.begin_command_buffer(cmd) {
                self.free_command_buffers(pool, &markers);
                return None;
            }
            self.write_timestamp(cmd, stage, query.pool(), index as u32);
            if !self.end_command_buffer(cmd) {
                self.free_command_buffers(pool, &markers);
                return None;
            }
        }
        Some(markers)
    }

    fn submit_raw(
        &self,
        lane: usize,
        batches: &[Submission<'_>],
        inline: bool,
        title_timing: Option<TitleBatch>,
        fence: VkFence,
    ) -> Result<(), VkResult> {
        let Some(queue_handle) = self.ctx.lanes().get(lane) else {
            return Err(crate::vk::ffi::VK_ERROR_INITIALIZATION_FAILED);
        };
        let queue = queue_handle.lock();
        let first_commands;
        let last_commands;
        let mut timed_batches;
        use crate::light::Stage;
        let mut light = None;
        let graphics = lane == super::sync::GRAPHICS;
        let stage = if graphics { Stage::GraphicsBatch } else { Stage::ComputeBatch };
        let submission = if let Some(title) = title_timing
            && title.cmd_bounds(batches).is_some()
            && (title.mark.is_some() || (title.completion.is_some() && crate::light::sample_gpu(stage)))
        {
            if let Some((markers, query)) = title
                .completion
                .and_then(|point| self.submission_markers(lane, point, title.mark.map_or(crate::light::QUERY_EPOCH, |m| m.epoch)))
            {
                timed_batches = SmallVec::<[_; 6]>::from_slice(batches);
                let (first_idx, last_idx);
                (first_idx, first_commands, last_idx, last_commands) = title.timestamp_commands(batches, markers);
                TitleBatch::install_markers(&mut timed_batches, first_idx, &first_commands, last_idx, &last_commands);
                if let Some(mark) = title.mark {
                    if crate::frame::record_title_submission(mark, graphics, Some(query)) { &timed_batches } else { batches }
                } else {
                    light = Some(query);
                    &timed_batches
                }
            } else {
                if let Some(mark) = title.mark { crate::frame::record_title_submission(mark, graphics, None); }
                batches
            }
        } else {
            batches
        };
        let mut measured_commands = SmallVec::<[(usize, Vec<VkCommandBufferSubmitInfo>); 4]>::new();
        let mut measured;
        let mut readbacks: Option<(u64, SmallVec<[timestamps::Readback; 4]>)> = None;
        let submission = if pengvin_probe::ON
            && let Some(title) = title_timing
            && let Some((_, point)) = title.completion
        {
            let mut pending = SmallVec::<[timestamps::Readback; 4]>::new();
            for index in title.range() {
                if let Some((commands, rb)) = timestamps::prepare(self, lane, submission[index].cmds) {
                    measured_commands.push((index, commands));
                    pending.push(rb);
                }
            }
            if !pending.is_empty() {
                measured = SmallVec::<[_; 6]>::from_slice(submission);
                for (index, commands) in &measured_commands {
                    measured[*index].cmds = commands;
                }
                readbacks = Some((point, pending));
                &measured
            } else {
                submission
            }
        } else {
            submission
        };
        let _named = if inline { super::sends::naming_uploads() } else { None };
        let res = queue_handle.deliver(self.ctx, &queue, submission, fence, graphics.then_some(false));
        if res == VK_SUCCESS {
            if let Some(commands) = super::command_stats::read(self.ctx, batches) {
                commands.sent();
            }
            if let Some(query) = light {
                crate::light::query(stage, query);
            }
            super::sends::sent(lane, batches, inline);
            if crate::vk::probe::on() {
                let mut cursor = 0usize;
                crate::vk::probe::submitted_with_copies(
                    *queue, self.lane_family(lane), lane as u32, batches,
                    |recording, list, count| {
                        if let Some((_, pending)) = &mut readbacks {
                            while cursor + 1 < pending.len() && pending[cursor].is_done() {
                                cursor += 1;
                            }
                            if let Some(rb) = pending.get_mut(cursor) {
                                rb.submitted(recording, list, count);
                            }
                        }
                    },
                );
            }
        }
        drop(queue);
        #[cfg(feature = "frame-work")]
        if res == VK_SUCCESS && let Some(mark) = title_timing.and_then(|t| t.mark) {
            super::work::submitted(mark, lane, batches, true);
        }
        if res == VK_SUCCESS && let Some((point, pending)) = readbacks {
            super::sync::retire_at(lane, point, pending);
        }
        if res == crate::vk::ffi::VK_ERROR_DEVICE_LOST {
            super::report_failure("VK_ERROR_DEVICE_LOST in vkQueueSubmit2", true);
        }
        if res == VK_SUCCESS { Ok(()) } else { Err(res) }
    }

    pub(crate) fn keeps_buffer_scopes(&self) -> bool {
        let host = self.ctx.host();
        host.gfx11_0() || host.generation() == Some(pengvin_shader::HostGfx::Gfx10_3)
    }

    pub(crate) fn rdna1(&self) -> bool {
        self.shader_target.gfx == pengvin_shader::HostGfx::Gfx10_1
    }

    pub(crate) fn mesh_via_compute(&self) -> bool {
        self.shader_target.mesh_via_compute
    }

    pub(crate) fn mesh_scratch(&self) -> Option<&crate::vk::VkBufferAlloc> {
        use crate::vk::ffi::{
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        };
        const USAGE: u32 = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        self.mesh_scratch.get_or_init(|| {
            for &mib in mesh_stream_mib(self.ctx.local_vram_mib()) {
                if let Ok(alloc) = self.ctx.create_buffer(mib << 20, USAGE, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true) {
                    return Some(alloc);
                }
            }
            tracing::error!("could not allocate the mesh stream on the graphics queue");
            None
        }).as_ref()
    }

    /// The mesh stream's size, once a draw has needed it.
    pub(crate) fn mesh_stream_bytes(&self) -> Option<u64> {
        self.mesh_scratch.get()?.as_ref().map(|buffer| buffer.size)
    }

    fn subgroup_size_for_stage(&self, stage_bit: u32, wave64: bool) -> Option<u32> {
        self.ctx.subgroups.required(
            stage_bit,
            crate::vk::host::wave_lanes(wave64, self.shader_target.wave64),
        )
    }

    /// The card's own per-pixel sample mask, where the translation does not read it as a push word.
    pub(crate) fn quad_mask_on_card(&self) -> Option<crate::vk::ffi::PFN_vkCmdSetQuadMaskPENGVIN> {
        self.fns.cmd_set_quad_mask.filter(|_| !self.shader_target.quad_mask_word)
    }

    /// The console's rect list is drawn as triangles behind a geometry stage of ours.
    pub(crate) fn rects_through_our_stage(&self) -> bool {
        !self.ctx.host().provider.rect_lists_on_card && self.ctx.geometry_shader
    }

    pub(super) fn fills_rects(&self) -> bool {
        RECT_FILL.on() && self.ctx.extensions.fill_rectangle && self.rects_through_our_stage()
    }

    pub(crate) fn variable_compute(&self) -> Option<StageSubgroups> {
        if self.host_gfx.gfx10()
            || !self.shader_target.native_lanes()
            || self.shader_target.nvidia_shapes
            || self.subgroup_size_for_stage(VK_SHADER_STAGE_COMPUTE_BIT, false) != Some(32)
            || self.subgroup_size_for_stage(VK_SHADER_STAGE_COMPUTE_BIT, true) != Some(64)
        {
            return None;
        }
        Some(StageSubgroups {
            required_size: None,
            flags: crate::vk::ffi::VK_SHADER_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT_EXT,
        })
    }

    pub(crate) fn shader_object_subgroups(&self, stage_bit: u32, wave64: bool) -> StageSubgroups {
        let required_size = self.subgroup_size_for_stage(stage_bit, wave64);
        let stage_flags = if stage_bit == VK_SHADER_STAGE_COMPUTE_BIT {
            compute_stage_flags(
                self.ctx.subgroups.full,
                required_size.is_some() || self.ctx.subgroups.fixed(32),
                self.shader_target.wave64,
            )
        } else {
            0
        };
        StageSubgroups { required_size, flags: shader_object_flags(stage_flags) }
    }

    pub(crate) fn create_shader_object(&self, desc: &ShaderObjectDesc) -> Result<VkShaderEXT, ShaderError> {
        let Some([early, plain]) = super::twins::halves(&desc.code) else { return self.create_one_object(desc) };
        let shader = self.create_one_object(&ShaderObjectDesc { code: early, ..*desc })?;
        match self.create_one_object(&ShaderObjectDesc { code: plain, ..*desc }) {
            Ok(plain) => super::twins::keep(shader, plain),
            Err(why) => {
                self.destroy_shader_object(shader);
                return Err(why);
            }
        }
        Ok(shader)
    }

    fn create_one_object(&self, desc: &ShaderObjectDesc) -> Result<VkShaderEXT, ShaderError> {
        let rss_info = desc.required_subgroup_size.map(|required_subgroup_size| {
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
                pNext: std::ptr::null(),
                requiredSubgroupSize: required_subgroup_size,
            }
        });
        let set_layouts = self.descriptors.set_layouts();
        let push_range = crate::vk::ffi::VkPushConstantRange {
            stageFlags: VK_SHADER_STAGE_ALL,
            offset: 0,
            size: SHARED_PUSH_RANGE_BYTES,
        };
        // A binary is read from 16-byte aligned memory.
        let aligned: Vec<u128>;
        let followed = match (desc.code, desc.program) {
            (ShaderCode::Spirv(words), None) => crate::vk::warps::of_ours(self.device, words),
            (ShaderCode::Spirv(words), Some(program)) if self.descriptors.indexed() => {
                crate::vk::warps::of_title(self.device, words, program)
            }
            _ => None,
        };
        let code = followed.as_deref().map_or(desc.code, ShaderCode::Spirv);
        let placed;
        let (code_type, code_size, p_code): (u32, usize, *const c_void) = match code {
            ShaderCode::Spirv(words) => {
                placed = self.descriptors.placed(words);
                (crate::vk::ffi::VK_SHADER_CODE_TYPE_SPIRV_EXT, placed.len() * 4, placed.as_ptr().cast())
            }
            ShaderCode::Binary(bytes) if (bytes.as_ptr() as usize).is_multiple_of(16) => {
                (crate::vk::ffi::VK_SHADER_CODE_TYPE_BINARY_EXT, bytes.len(), bytes.as_ptr().cast())
            }
            ShaderCode::Binary(bytes) => {
                aligned = aligned_16(bytes);
                (crate::vk::ffi::VK_SHADER_CODE_TYPE_BINARY_EXT, bytes.len(), aligned.as_ptr().cast())
            }
        };
        if code_size == 0 {
            return Err(ShaderError::Empty(desc.stage));
        }
        let info = crate::vk::ffi::VkShaderCreateInfoEXT {
            sType: crate::vk::ffi::VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
            pNext: rss_info.as_ref().map_or(std::ptr::null(), |r| (&raw const *r).cast()),
            flags: desc.flags,
            stage: desc.stage,
            nextStage: desc.next_stage,
            codeType: code_type,
            codeSize: code_size,
            pCode: p_code,
            pName: c"main".as_ptr().cast(),
            setLayoutCount: set_layouts.len() as u32,
            pSetLayouts: if set_layouts.is_empty() { std::ptr::null() } else { set_layouts.as_ptr() },
            pushConstantRangeCount: 1,
            pPushConstantRanges: &push_range,
            pSpecializationInfo: std::ptr::null(),
        };
        let mut shader: VkShaderEXT = VK_NULL_HANDLE;
        let out = &raw mut shader;
        let create = || match self.descriptors.heap() {
            Some(heap) => heap.with_shader(info.stage == VK_SHADER_STAGE_COMPUTE_BIT, info.pNext, |next, flags| {
                let info = crate::vk::ffi::VkShaderCreateInfoEXT {
                    pNext: next,
                    flags: info.flags | flags,
                    setLayoutCount: 0,
                    pSetLayouts: std::ptr::null(),
                    pushConstantRangeCount: 0,
                    pPushConstantRanges: std::ptr::null(),
                    ..info
                };
                // SAFETY: as below, with the heap's mapping in place of the layouts.
                unsafe { (self.fns.create_shaders)(self.device, 1, &info, std::ptr::null(), out) }
            }),
            // SAFETY: the code and the layouts outlive the call.
            None => unsafe { (self.fns.create_shaders)(self.device, 1, &info, std::ptr::null(), out) },
        };
        let res = match desc.code {
            ShaderCode::Spirv(words) => {
                let is_heavy = crate::d3d12x::compiler::in_heavy_job()
                    || crate::d3d12x::compiler::classify_spirv(words) == crate::d3d12x::compiler::JobWeight::Heavy;
                let _heavy = if is_heavy {
                    waited(|| crate::d3d12x::compiler::acquire_heavy_permit(words.len()))
                } else {
                    None
                };
                let _permit = waited(|| acquire_compile_permit(self.ctx.host().compile));
                given_to_the_compiler("stage object");
                in_driver(create)
            }
            ShaderCode::Binary(_) => {
                let _in_driver = pengvin_probe::span!("driver: a shader is made from a binary");
                create()
            }
        };
        if res == VK_SUCCESS && shader != VK_NULL_HANDLE {
            Ok(shader)
        } else {
            self.destroy_shader_object(shader);
            Err(ShaderError::Driver(res))
        }
    }

    pub(crate) fn destroy_shader_object(&self, shader: VkShaderEXT) {
        if shader != VK_NULL_HANDLE {
            super::waves::gone(shader);
            for own in super::twins::forget(shader).into_iter().chain([shader]) {
                unsafe { (self.fns.destroy_shader)(self.device, own, std::ptr::null()) };
            }
        }
    }

    pub(crate) fn shader_object_binary(&self, shader: VkShaderEXT) -> Result<Vec<u8>, String> {
        let early = self.one_object_binary(shader)?;
        match super::twins::plain(shader) {
            Some(plain) => Ok(super::twins::join(&early, &self.one_object_binary(plain)?)),
            None => Ok(early),
        }
    }

    fn one_object_binary(&self, shader: VkShaderEXT) -> Result<Vec<u8>, String> {
        let mut size = 0usize;
        let res = unsafe { (self.fns.get_shader_binary_data)(self.device, shader, &mut size, std::ptr::null_mut()) };
        if res != VK_SUCCESS || size == 0 {
            return Err(format!("vkGetShaderBinaryDataEXT failed for the size ({res}, {size} bytes)"));
        }
        // The driver writes to 16-byte aligned memory.
        let mut aligned = vec![0u128; size.div_ceil(16)];
        let asked = size;
        let res = unsafe {
            (self.fns.get_shader_binary_data)(self.device, shader, &mut size, aligned.as_mut_ptr().cast())
        };
        if res != VK_SUCCESS || size != asked {
            return Err(format!("vkGetShaderBinaryDataEXT failed ({res}, {size} of {asked} bytes)"));
        }
        Ok(unsafe { std::slice::from_raw_parts(aligned.as_ptr().cast::<u8>(), size) }.to_vec())
    }

    #[inline]
    pub(crate) fn cmd_bind_shaders(&self, cmd: VkCommandBuffer, stages: &[u32], shaders: &[VkShaderEXT]) {
        assert_eq!(stages.len(), shaders.len());
        let chosen = super::twins::chosen(shaders);
        let shaders = chosen.as_deref().unwrap_or(shaders);
        unsafe {
            (self.fns.cmd_bind_shaders)(cmd, stages.len() as u32, stages.as_ptr(), shaders.as_ptr())
        };
    }

    pub(crate) fn create_image_view(
        &self,
        image: VkImage,
        view_type: u32,
        format: VkFormat,
        components: VkComponentMapping,
        range: VkImageSubresourceRange,
        usage: u32,
        min_lod: f32,
        linear: bool,
    ) -> Option<VkImageView> {
        let clamp = crate::vk::ffi::VkImageViewMinLodCreateInfoEXT {
            sType: crate::vk::ffi::VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT,
            pNext: std::ptr::null(),
            minLod: min_lod,
        };
        let clamped = min_lod > 0.0 && self.ctx.extensions.image_view_min_lod;
        let usage = crate::vk::ffi::VkImageViewUsageCreateInfo {
            sType: crate::vk::ffi::VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            pNext: if clamped { (&raw const clamp).cast() } else { std::ptr::null() },
            usage: crate::vk::image::view_usage(self.ctx, format, usage, linear),
        };
        let info = VkImageViewCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            pNext: (&raw const usage).cast(),
            flags: 0,
            image,
            viewType: view_type,
            format,
            components,
            subresourceRange: range,
        };
        let mut view = VK_NULL_HANDLE;
        let res = unsafe {
            (self.ctx.dev.create_image_view)(self.device, &info, std::ptr::null(), &mut view)
        };
        let made = res == VK_SUCCESS && view != VK_NULL_HANDLE;
        if made {
            crate::d3d12x::descriptors::indexed::heap::viewed(view, &info, usage.usage);
        }
        made.then_some(view)
    }

    pub(crate) fn destroy_image_view(&self, view: VkImageView) {
        if view != VK_NULL_HANDLE {
            self.descriptors.unregister_image_view(view);
            crate::d3d12x::descriptors::indexed::heap::unviewed(view);
            unsafe { (self.ctx.dev.destroy_image_view)(self.device, view, std::ptr::null()) };
        }
    }

    pub(crate) fn native_image_desc(desc: &crate::resource::ResourceDesc) -> Option<crate::vk::NativeImageDesc> {
        let width = u32::try_from(desc.width.max(1)).ok()?;
        let height = desc.height.max(1);
        let depth_or_layers = u32::from(desc.depth_or_array_size.max(1));
        let mips = if desc.mip_levels == 0 {
            let max_dim = width.max(height).max(if desc.dimension == 4 {
                depth_or_layers
            } else {
                1
            });
            32 - max_dim.leading_zeros()
        } else {
            u32::from(desc.mip_levels)
        };
        let format = crate::vk::image::resource_format(desc.format, desc.flags);
        let mut img_desc = match desc.dimension {
            2 => crate::vk::NativeImageDesc {
                image_type: crate::vk::ffi::VK_IMAGE_TYPE_1D,
                height: 1,
                array_layers: depth_or_layers,
                ..crate::vk::NativeImageDesc::tex2d(format, width, 1, mips)
            },
            4 => crate::vk::NativeImageDesc::tex3d(format, width, height, depth_or_layers, mips),
            _ => crate::vk::NativeImageDesc::tex2d_array(format, width, height, depth_or_layers, mips),
        };
        img_desc.samples = desc.sample_count.max(1);
        if desc.flags & 0x1 != 0 {
            img_desc.usage |= crate::vk::ffi::VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        }
        if desc.flags & 0x4 != 0 {
            img_desc.usage |= crate::vk::ffi::VK_IMAGE_USAGE_STORAGE_BIT;
            if format == 16 && crate::d3d12x::descriptors::indexed::numbers::wide_atomics() {
                img_desc.flags |= crate::vk::ffi::VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            }
        }
        if desc.dimension == 3 && depth_or_layers >= 6 && width == height {
            img_desc.is_cube = true;
        }
        Some(img_desc)
    }

    pub(crate) fn render_target_memory_requirements(
        &self,
        desc: &crate::resource::ResourceDesc,
    ) -> Option<(u64, u64)> {
        if !should_query_bound_target_requirements(self.ctx.host().provider, desc) {
            return None;
        }
        let img_desc = Self::native_image_desc(desc)?;
        let key = (
            img_desc.dxgi_format,
            img_desc.image_type,
            img_desc.width,
            img_desc.height,
            img_desc.depth,
            img_desc.mip_levels,
            img_desc.array_layers,
            img_desc.samples,
            img_desc.usage,
            img_desc.is_cube,
        );
        /// Size and alignment by image shape.
        type Requirements = std::collections::HashMap<(u32, u32, u32, u32, u32, u32, u32, u32, u32, bool), Option<(u64, u64)>>;
        static CACHE: pengvin_probe::Mutex<Option<Requirements>> = pengvin_probe::Mutex::new(None);
        {
            let cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(&hit) = cache.as_ref().and_then(|m| m.get(&key)) {
                return hit;
            }
        }
        let reqs = crate::vk::NativeImage::query_memory_requirements(self.ctx, &img_desc, true)
            .ok()
            .map(|r| (r.size, r.alignment.max(1)));
        let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        cache.get_or_insert_with(std::collections::HashMap::new).insert(key, reqs);
        reqs
    }

    pub(crate) fn create_native_image(
        &self,
        desc: &crate::resource::ResourceDesc,
        place: Option<(u64, u64)>,
        by_level: bool,
    ) -> Option<(std::sync::Arc<crate::vk::NativeImage>, bool)> {
        let (img, _) = self.create_native_image_with_reason(desc, place, by_level)?;
        let bound = !img.owns_memory();
        Some((img, bound))
    }

    pub(crate) fn create_native_image_with_reason(
        &self,
        desc: &crate::resource::ResourceDesc,
        place: Option<(u64, u64)>,
        by_level: bool,
    ) -> Option<(std::sync::Arc<crate::vk::NativeImage>, &'static str)> {
        let made = self.create_native_image_placed(desc, place, by_level);
        if let Some((image, reason)) = &made {
            targets_on_card::note(desc, image, reason);
        }
        made
    }

    pub(super) fn create_native_image_sharing(
        &self,
        desc: &crate::resource::ResourceDesc,
        va: u64,
        member: crate::vk::shared_targets::Member,
    ) -> Option<std::sync::Arc<crate::vk::NativeImage>> {
        let image = crate::vk::NativeImage::create_sharing(self.ctx, Self::native_image_desc(desc)?, va, member)
            .inspect_err(|why| tracing::debug!(%why, "a transient target keeps memory of its own"))
            .ok()??;
        targets_on_card::note(desc, &image, "shared");
        Some(std::sync::Arc::new(image))
    }

    pub(super) fn plan_sharing(&self, targets: Vec<(u64, crate::resource::ResourceDesc, crate::vk::shared_targets::Member)>) {
        let mut needs = std::collections::HashMap::new();
        let wanted = targets.into_iter().filter_map(|(va, desc, member)| {
            let key = (desc.dimension, desc.width, desc.height, desc.depth_or_array_size, desc.mip_levels, desc.format, desc.sample_count, desc.flags);
            let needs = *needs.entry(key).or_insert_with(|| {
                crate::vk::NativeImage::query_memory_requirements(self.ctx, &Self::native_image_desc(&desc)?, false).ok()
            });
            Some(crate::vk::shared_targets::Wanted { va, needs: needs?, member })
        });
        crate::vk::shared_targets::plan(self.ctx, wanted.collect());
    }

    pub(super) fn shadow_pair(
        &self,
        desc: &crate::resource::ResourceDesc,
        storage: &crate::resource::ResourceDesc,
        siblings: &[crate::resource::ResourceDesc],
        place: Option<(u64, u64)>,
        paired: Option<crate::vk::memory::ImageMemory>,
    ) -> Option<([crate::vk::NativeImage; 2], &'static str)> {
        if !self.ctx.host().pairs_shadows_apart() {
            return Some((self.bound_shadow_pair(desc, storage, place)?, "bound"));
        }
        let images = [Self::native_image_desc(desc)?, Self::native_image_desc(storage)?];
        let siblings: Vec<_> = siblings.iter().filter_map(Self::native_image_desc).collect();
        let pair = crate::vk::NativeImage::own_shared_depth(self.ctx, images, &siblings, paired)?;
        static FIRST_PAIR: std::sync::Once = std::sync::Once::new();
        FIRST_PAIR.call_once(|| tracing::info!("depth and the textures compute writes share memory of their own"));
        tracing::debug!(width = desc.width, height = desc.height, layers = desc.depth_or_array_size, format = desc.format,
            bytes = pair[0].memory_size, "depth and what compute writes in memory of their own");
        note_target_place(desc, &pair[0], "aliased");
        Some((pair, "paired"))
    }

    pub(super) fn depth_planes(&self, descs: &[crate::resource::ResourceDesc; 3]) -> Option<[crate::vk::NativeImage; 3]> {
        let [depth, storage, stencil] = descs.each_ref().map(Self::native_image_desc);
        let planes = crate::vk::NativeImage::own_shared_depth(self.ctx, [depth?, storage?, stencil?], &[], None)?;
        tracing::debug!(width = descs[0].width, height = descs[0].height, bytes = planes[0].memory_size,
            "depth, stencil and what compute writes in memory of their own");
        Some(planes)
    }

    fn bound_shadow_pair(
        &self,
        desc: &crate::resource::ResourceDesc,
        storage: &crate::resource::ResourceDesc,
        place: Option<(u64, u64)>,
    ) -> Option<[crate::vk::NativeImage; 2]> {
        let (at, room) = bound_image_placement(self.ctx.host().provider, place).ok()?;
        // Like other shared depth aliases, the pair can stay at the title's address
        // even with targets on card. Never trade local depth for writes over PCIe.
        if !crate::um::mapped(at as usize, room as usize)
            || crate::um::placed(at as usize, room as usize).card != room
        {
            return None;
        }
        let (memory, offset, kind) = crate::um::identity_memory_at(at, room)?;
        let images = [Self::native_image_desc(desc)?, Self::native_image_desc(storage)?];
        let pair = crate::vk::NativeImage::shadow_pair(self.ctx, images, memory, offset, room, kind)?;
        static FIRST_PAIR: std::sync::Once = std::sync::Once::new();
        FIRST_PAIR.call_once(|| tracing::debug!("D16 shadows and R16 storage share title memory"));
        tracing::trace!(width = desc.width, height = desc.height, layers = desc.depth_or_array_size,
            bytes = pair[0].memory_size, "bound D16/R16 shadow pair");
        note_target_place(desc, &pair[0], "bound");
        Some(pair)
    }

    pub(super) fn held_shadow_pair(
        &self,
        desc: &crate::resource::ResourceDesc,
        storage: &crate::resource::ResourceDesc,
    ) -> Option<[crate::vk::NativeImage; 2]> {
        let images = [Self::native_image_desc(desc)?, Self::native_image_desc(storage)?];
        if self.ctx.host().shares_depth() {
            return crate::vk::NativeImage::own_shared_depth(self.ctx, images, &[], None);
        }
        crate::vk::NativeImage::held_shadow_pair(self.ctx, images)
    }

    fn bind_native_image(
        &self,
        desc: &crate::resource::ResourceDesc,
        img_desc: crate::vk::NativeImageDesc,
        place: Option<(u64, u64)>,
    ) -> Result<(Arc<crate::vk::NativeImage>, &'static str), &'static str> {
        use crate::vk::{NativeImage, VkError};
        let (va, room) = bound_image_placement(self.ctx.host().provider, place)?;
        if !crate::um::mapped(va as usize, room as usize) {
            return Err("unmapped");
        }
        if crate::resource::phone_photo_packed_layout(desc).is_some() {
            return Err("held_phone_photo");
        }
        let (memory, offset, kind) = crate::um::identity_memory_at(va, room).ok_or("no_identity")?;
        if let Some(pitch) = crate::resource::console_linear_row_pitch(desc) {
            return NativeImage::create_bound_linear(self.ctx, img_desc, memory, offset, room, kind, pitch)
                .map(|image| (Arc::new(image), "bound_linear"))
                .map_err(|why| {
                    linear_refused(va, desc, &why);
                    if img_desc.image_type == crate::vk::ffi::VK_IMAGE_TYPE_3D {
                        "held_linear_volume"
                    } else {
                        "held_linear_target"
                    }
                });
        }
        NativeImage::create_bound(self.ctx, img_desc, memory, offset, room, kind)
            .map(|image| (Arc::new(image), "bound"))
            .map_err(|why| {
                tracing::debug!(%why, va = format_args!("{va:#x}"), "target kept apart from title memory");
                match why {
                    VkError::Unsupported(why) if why.contains("aligned") => "bound_fit_err",
                    VkError::Unsupported(_) => "bound_unsupported",
                    _ => "bound_vk_err",
                }
            })
    }

    fn create_native_image_placed(
        &self,
        desc: &crate::resource::ResourceDesc,
        place: Option<(u64, u64)>,
        by_level: bool,
    ) -> Option<(Arc<crate::vk::NativeImage>, &'static str)> {
        let img_desc = Self::native_image_desc(desc)?;
        let private_depth = (matches!(self.ctx.host().shader_facts.nvk_shader_version, 6 | 7) || crate::vk::memory::compresses_depth(self.ctx))
            && desc.flags & 2 != 0
            && img_desc.image_type == crate::vk::ffi::VK_IMAGE_TYPE_2D
            && img_desc.array_layers == 1
            && img_desc.mip_levels == 1
            && img_desc.samples == 1
            && u64::from(img_desc.width) * u64::from(img_desc.height) >= 512 * 512
            && crate::resource::console_linear_row_pitch(desc).is_none();
        let reason = if private_depth || targets_on_card::kept_off_title_address(desc) {
            "held_for_the_card"
        } else {
            match self.bind_native_image(desc, img_desc, place) {
                Ok(bound) => return Some(bound),
                Err(why) => why,
            }
        };
        let image = Arc::new(crate::vk::NativeImage::create_held(self.ctx, img_desc, by_level).ok()?);
        let reason = register_linear_target(&image, place, desc, reason);
        Some((image, reason))
    }

    /// Aliases an existing shared `kind 7` allocation for placed resources whose `create_bound` fell back (HTILE/metadata size).
    pub(crate) fn create_native_image_aliased_from(
        &self,
        desc: &crate::resource::ResourceDesc,
        allocation: crate::vk::memory::ImageMemory,
        place: Option<(u64, u64)>,
    ) -> Option<std::sync::Arc<crate::vk::NativeImage>> {
        let img_desc = Self::native_image_desc(desc)?;
        let image = Arc::new(crate::vk::NativeImage::create_aliased_from(self.ctx, img_desc, allocation).ok()?);
        register_linear_target(&image, place, desc, "aliased");
        Some(image)
    }

    pub(crate) fn create_native_image_aliased_min(
        &self,
        desc: &crate::resource::ResourceDesc,
        place: Option<(u64, u64)>,
        sibling_descs: &[crate::resource::ResourceDesc],
    ) -> Option<(std::sync::Arc<crate::vk::NativeImage>, &'static str)> {
        let img_desc = Self::native_image_desc(desc)?;
        let reason = match self.bind_native_image(desc, img_desc, place) {
            Ok(bound) => return Some(bound),
            Err(why) => why,
        };
        let mut min_size = 0u64;
        let mut min_align = 0u64;
        let mut common_types = !0u32;
        for sib in sibling_descs {
            if let Some(sib_img) = Self::native_image_desc(sib)
                && let Ok(reqs) = crate::vk::NativeImage::query_memory_requirements(self.ctx, &sib_img, true)
            {
                min_size = min_size.max(reqs.size);
                min_align = min_align.max(reqs.alignment);
                common_types &= reqs.memoryTypeBits;
            }
        }
        let image = crate::vk::NativeImage::create_held_aliased_min(
            self.ctx,
            img_desc,
            min_size,
            min_align,
            if common_types == !0u32 { 0 } else { common_types },
        )
        .ok()
        .map(std::sync::Arc::new)?;
        let reason = register_linear_target(&image, place, desc, reason);
        Some((image, reason))
    }

    pub(crate) fn present_native(
        &self,
        frame: &crate::frame::FrameContext,
        planes: &[crate::vk::Plane],
        output: crate::vk::compose::Output,
        title_frame: u64,
        timing: Option<(crate::frame::QueuedPresent, u64)>,
        retired: &mut Vec<Arc<crate::vk::NativeImage>>,
        lead: Option<&mut dyn crate::vk::in_order::Lead>,
    ) -> Option<bool> {
        if planes.is_empty() && timing.is_none() {
            return None;
        }
        let mut guard = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        let mut attempt = timing.and_then(|(call, hold_ns)| call.begin(hold_ns));
        if planes.is_empty() {
            return None;
        }
        if guard.current.is_none()
            && let Some(native) = pengvin_win32::window::title_window()
        {
            let (key, kind) = match native {
                pengvin_win32::window::NativeWindow::Wayland { surface, .. } => (surface as usize, "Wayland"),
                pengvin_win32::window::NativeWindow::X11 { window, .. } => (window as usize, "X11"),
            };
            if !guard.begin_bind(key, std::time::Instant::now()) {
                return None;
            }
            let base = &planes[0].image.desc;
            let (w, h) = pengvin_win32::window::client_size().unwrap_or((base.width, base.height));
            let created = crate::vk::SwapchainPresenter::new(self.ctx, native, w, h, output);
            match created {
                Ok(p) => {
                    let extent = p.extent();
                    tracing::info!(
                        backend = kind,
                        width = extent.width,
                        height = extent.height,
                        window = format_args!("{key:#x}"),
                        sizes = %pengvin_win32::window::size_line()
                            .unwrap_or_else(|| "asked=none compositor=none screen=none".to_string()),
                        present_mode = p.present_mode(),
                        surface_modes = ?p.surface_modes(),
                        "SwapchainPresenter bound to the title's native window"
                    );
                    guard.current = Some(p);
                    guard.bound = Some(key);
                }
                Err(why) => {
                    guard.bind_failed(key, &why);
                    tracing::warn!(backend = kind, %why, "SwapchainPresenter creation failed");
                }
            }
        }
        if let Some(presenter) = guard.current.as_mut() {
            if let Some((w, h)) = pengvin_win32::window::client_size() {
                presenter.resize(w, h);
            }
            return match presenter.present_sampled(frame, planes, output, title_frame, &mut attempt, retired, lead) {
                Ok(true) => {
                    if let Some(at) = presenter.start_refreshes() {
                        refresh::schedule(at);
                    }
                    Some(presenter.is_opaque())
                }
                Ok(false) => None,
                Err(why) => {
                    tracing::warn!(%why, "SwapchainPresenter::present failed");
                    if surface_lost(&why) {
                        guard.current = None;
                    }
                    None
                }
            };
        }
        None
    }
}

pub(super) enum Program {
    Title,
    Corrected(Vec<u8>),
    Native(super::native::Module),
}

pub(super) struct Recipe<'a> {
    pub code: std::borrow::Cow<'a, [u8]>,
    pub options: ShaderOptions,
    pub program: Program,
    pub stage: HwStage,
    pub id: u32,
    pub full_groups: bool,
    pub resolves: Option<bool>,
    pub mip_bias: i16,
}

impl<'a> Recipe<'a> {
    pub(super) fn prepare(code: impl Into<std::borrow::Cow<'a, [u8]>>, stage: HwStage, input: StageInputs) -> Self {
        let code = code.into();
        let id = pengvin_shader::spirv::program_id(&code);
        let full_groups = pengvin_shader::spirv::full_compute_waves(input.threads);
        let mip_bias = input.mip_bias;
        let options = options_for(id, &code, stage, input);
        Self { code, id, options, stage, program: Program::Title, full_groups, mip_bias, resolves: None }
    }

    pub(super) fn resolve(code: impl Into<std::borrow::Cow<'a, [u8]>>, stage: HwStage, input: StageInputs) -> Self {
        let mut recipe = Self::prepare(code, stage, input);
        recipe.select();
        recipe
    }

    pub(super) fn select(&mut self) {
        if let Some(module) = super::native::select(&self.code, &self.options) {
            self.program = Program::Native(module);
        } else {
            self.use_title();
        }
    }

    pub(super) fn use_title(&mut self) {
        self.program = super::native::fix_low_gi(&self.code, &self.options)
            .or_else(|| super::imposters::sharpen(self.id, &self.code, self.mip_bias))
            .or_else(|| super::hit_cutouts::take_turns(self.id, &self.code))
            .or_else(|| super::fog_tiles::keep_on_screen(self.id, &self.code))
            .map_or(Program::Title, Program::Corrected);
    }

    pub(super) fn stream(&self) -> Result<pengvin_shader::spirv::MeshStream, pengvin_shader::spirv::SpirvError> {
        let stream = pengvin_shader::spirv::MeshStream::new(&self.code, &self.options)?;
        if matches!(self.program, Program::Native(_)) { stream.whole(&self.code, &self.options) } else { Ok(stream) }
    }

    pub(super) fn source(&self) -> &[u8] {
        match &self.program {
            Program::Corrected(code) => code,
            _ => &self.code,
        }
    }

    pub(super) fn words(&self, validate: bool) -> Result<Vec<u32>, String> {
        let mut stripped;
        let options = if validate {
            stripped = self.options.clone();
            stripped.strip_custom_ext_for_validation = true;
            stripped.gfx115_buffers = false;
            &stripped
        } else {
            &self.options
        };
        let mut compiled = pengvin_linux::region::scope(|| self.emit(options, &mut None))?;
        bind_literals(&mut compiled.words, &compiled.literal_samplers, |_, _| {});
        Ok(compiled.words.to_vec())
    }

    pub(super) fn compile(&self, previous: &mut Option<Box<pengvin_shader::spirv::Decoded>>) -> Result<pengvin_shader::CompiledShader, String> {
        self.emit(&self.options, previous)
    }

    fn emit(&self, options: &ShaderOptions, previous: &mut Option<Box<pengvin_shader::spirv::Decoded>>) -> Result<pengvin_shader::CompiledShader, String> {
        if self.code.is_empty() {
            return Err("empty GFX10 shader binary".into());
        }
        if let Program::Native(module) = self.program {
            match module.compile(options) {
                Ok(compiled) => return Ok(compiled),
                Err(why) => tracing::error!(?module, %why, "our own shader is no module of the driver's, translating the title's instead"),
            }
        }
        if options.target.recodes() {
            match pengvin_shader::recode::recode(self.source(), options) {
                Ok(module) => return Ok(module),
                Err(why) if options.dispatch_rows => return Err(why.to_string()),
                Err(why) => tracing::debug!(program = format_args!("{:08x}", self.id), stage = ?self.stage, %why, "translated instead of recoded"),
            }
        }
        if options.dispatch_rows && !options.target.joins_dispatches() {
            return Err("only the title's own code takes joined dispatches".into());
        }
        let (before, _) = pengvin_shader::spirv::graph_refusals();
        let compiled = pengvin_shader::spirv::translate_variant(self.source(), options, previous).map_err(|e| e.to_string());
        if let Some(work) = pengvin_shader::lane::pixel_work().filter(|_| compiled.is_ok() && self.stage == HwStage::Ps) {
            tracing::debug!(program = format_args!("{:08x}", self.id), ?work, "pixel shader plan");
        }
        let covered = pengvin_shader::lane::covered();
        if compiled.is_ok() && !covered.is_empty() {
            tracing::debug!(program = format_args!("{:08x}", self.id), stage = ?self.stage, ?covered, "rebuilt for the card");
        }
        if let Some(why) = pengvin_shader::lane::refusal().filter(|_| compiled.is_ok() && options.target.lane_ir) {
            tracing::info!(program = format_args!("{:08x}", self.id), stage = ?self.stage, %why, "translated by the wave, not by the lane");
        }
        let (count, why) = pengvin_shader::spirv::graph_refusals();
        if count != before {
            tracing::warn!(count, why, "a shader kept the translator's older optimizer");
        }
        compiled
    }
}

pub(super) fn bind_literals(
    words: &mut [u32],
    literals: &[pengvin_shader::LiteralSamplerSlot],
    mut bound: impl FnMut(&pengvin_shader::LiteralSamplerSlot, u32),
) {
    if !literals.is_empty() && let Some(vk) = get() {
        let numbered = pengvin_shader::spirv::is_numbered(words);
        patch_literal_samplers(words, literals, |ssharp, compare| {
            let slot = vk.descriptors.literal_sampler_slot(ssharp, compare)?;
            Some(if numbered { crate::d3d12x::descriptors::indexed::numbers::literal(slot) } else { slot })
        }, &mut bound);
    }
}

fn patch_literal_samplers(
    words: &mut [u32],
    literals: &[pengvin_shader::LiteralSamplerSlot],
    slot: impl Fn([u32; 4], bool) -> Option<u32>,
    mut bound: impl FnMut(&pengvin_shader::LiteralSamplerSlot, u32),
) {
    for literal in literals {
        if let Some(slot) = slot(literal.ssharp, literal.compare) {
            words[literal.word_offset] = slot;
            bound(literal, slot);
        }
    }
}

const fn compute_stage_flags(
    compute_full_subgroups: bool,
    has_required_subgroup_size: bool,
    wave64_mode: pengvin_shader::spirv::Wave64,
) -> u32 {
    if matches!(wave64_mode, pengvin_shader::spirv::Wave64::Paired)
        && compute_full_subgroups
        && has_required_subgroup_size
    {
        crate::vk::ffi::VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT
    } else {
        0
    }
}

#[derive(Debug)]
pub(crate) enum ShaderError {
    Empty(u32),
    Driver(VkResult),
}

impl From<ShaderError> for String {
    fn from(error: ShaderError) -> Self {
        match error {
            ShaderError::Empty(stage) => format!("no code for the object of stage {stage:#x}"),
            ShaderError::Driver(res) => format!("vkCreateShadersEXT failed ({res})"),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum ShaderCode<'a> {
    Spirv(&'a [u32]),
    Binary(&'a [u8]),
}

#[derive(Clone, Copy)]
pub(crate) struct ShaderObjectDesc<'a> {
    pub stage: u32,
    pub next_stage: u32,
    pub flags: u32,
    pub required_subgroup_size: Option<u32>,
    pub code: ShaderCode<'a>,
    pub program: Option<u32>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StageSubgroups {
    pub required_size: Option<u32>,
    pub flags: u32,
}

const fn shader_object_flags(stage_flags: u32) -> u32 {
    let mut flags = 0;
    if stage_flags & crate::vk::ffi::VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT != 0 {
        flags |= crate::vk::ffi::VK_SHADER_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT_EXT;
    }
    if stage_flags & crate::vk::ffi::VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT != 0 {
        flags |= crate::vk::ffi::VK_SHADER_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
    }
    flags
}

/// `bytes` in 16-byte aligned memory, zeros after them.
fn aligned_16(bytes: &[u8]) -> Vec<u128> {
    let mut aligned = vec![0u128; bytes.len().div_ceil(16)];
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), aligned.as_mut_ptr().cast::<u8>(), bytes.len()) };
    aligned
}

pengvin_core::switch!(
    EARLY_DEPTH = "dev.gpu.early_depth", NvidiaAndNvk, Launch,
    "Tests depth before a pixel is shaded wherever the console does."
);

pengvin_core::switch!(
    SHARED_LOADS = "dev.gpu.shared_loads", Nvidia, Launch,
    "Reads the buffers of skinning and ray hit shaders in one pass instead of one buffer at a time.",
    suspect
);

static TRANSLATED_FOR: OnceLock<pengvin_shader::Target> = OnceLock::new();

pub(crate) fn translate_for(target: pengvin_shader::Target) {
    assert!(
        BACKEND.set(Err("a tool translates for a named target, without the machine's device".into())).is_ok(),
        "the target a tool translates for is set before the Vulkan device opens"
    );
    TRANSLATED_FOR.set(target).expect("the target a tool translates for is set once");
}

pengvin_core::switch!(pub(crate) CARD_WINDOWS = "dev.gpu.card_windows", Never, Launch, "Checks each buffer once per descriptor and reads its rows whole.");
pengvin_core::switch!(HALF_BY_BIT = "dev.gpu.half_by_bit", Nvidia, Launch, "Tells the halves of a wide wave apart the way builds before the hang did.", suspect, fix);
pengvin_core::switch!(LANE_FLOW = "dev.gpu.lane_flow", NvidiaAndNvk, Launch, "Lets each shader lane follow its own branches instead of a mask for the whole wave.");
pengvin_core::switch!(CARD_MATH = "dev.gpu.card_math", Nvk, Launch, "Shaders use the card's own logarithm, sine, rounding and half-float conversions.");
pengvin_core::switch!(SHORT_STORES = "dev.gpu.short_stores", Nvidia, Launch, "Converts only what a buffer's format needs when a shader writes to it.");
pengvin_core::switch!(LANE_TEXTURES = "dev.gpu.lane_textures", Never, Launch, "Each shader lane samples its own texture at once instead of one texture of the wave at a time.");

pengvin_core::switch!(
    pub(crate) LANE = "dev.gpu.lane", Nvidia, Launch,
    "Translates the title's shaders one lane at a time instead of a whole wave at once.",
    suspect
);

pengvin_core::switch!(LANE_PIXELS = "dev.gpu.lane_pixels", NvidiaAndNvk, Launch, "Translates pixel shaders one lane at a time.", suspect);
pengvin_core::switch!(LANE_COMPUTE = "dev.gpu.lane_compute", NvidiaAndNvk, Launch, "Translates compute shaders one lane at a time.", suspect);
pengvin_core::switch!(pub(crate) LONG_MESHES = "dev.gpu.long_meshes", Nvk, Launch, "Makes the triangles of very long mesh shaders in a compute pass instead of the mesh stage.");
pengvin_core::switch!(pub(crate) LEAVES_FIRST = "dev.gpu.leaves_first", Nvk, Launch, "Draws the depth of leaves before their colours, so that only the leaves in front are shaded.");
pengvin_core::switch!(LANE_GEOMETRY = "dev.gpu.lane_geometry", NvidiaAndNvk, Launch, "Translates mesh and vertex shaders one lane at a time.", suspect);

pub(crate) fn ray_hits() -> bool {
    nvidia::RAY_HITS.on()
}

pub(crate) fn shader_target() -> pengvin_shader::Target {
    if let Some(&target) = TRANSLATED_FOR.get() {
        return target;
    }
    let target = match get() {
        Some(vk) => vk.shader_target,
        None => pengvin_shader::Target {
            fragment_barycentric: false,
            ..pengvin_shader::Target::default()
        },
    };
    let recode = target.recode && crate::settings::settings().recoded_shaders;
    let asked = crate::settings::settings().fast_shaders.or(target.nvk_ir.then_some(true));
    let target = pengvin_shader::Target {
        gfx11_native_buffers: crate::d3d12x::card_formats::gfx11_native(),
        // Unset, the translator paths this opens on GFX12 are ones timed faster there, so a new one behind
        // `fast_shaders` must check `automatic_shaders` until it is timed. Native shaders are chosen one by one.
        fast_shaders: asked.unwrap_or(target.gfx == pengvin_shader::HostGfx::Gfx12 && !target.nvidia_shapes),
        automatic_shaders: asked.is_none(),
        recode,
        card_formats: recode,
        rdna1_box_unroll: crate::settings::settings().rdna1_box_unroll,
        rdna1_box_keys: crate::settings::settings().rdna1_box_keys,
        rdna1_compact_streams: crate::settings::settings().rdna1_compact_streams,
        card_windows: target.indexed_nvidia() && !target.nvk_ir && CARD_WINDOWS.on(),
        half_by_bit: HALF_BY_BIT.on(),
        lane_flow: LANE_FLOW.on(),
        lone_lanes: ray_hits(),
        whole_waves: pengvin_shader::spirv::WholeWaves {
            pixels: !LANE_PIXELS.on(),
            compute: !LANE_COMPUTE.on(),
            geometry: !LANE_GEOMETRY.on(),
        },
        pixels: pengvin_shader::spirv::PixelPaths {
            early_depth: EARLY_DEPTH.on() && (target.nvidia_shapes || target.nvk_ir),
        },
        shared_loads: SHARED_LOADS.on() || !target.nvidia_shapes,
        card_math: CARD_MATH.on(),
        short_stores: target.indexed_nvidia() && SHORT_STORES.on(),
        lane_textures: (target.nvidia_shapes || target.nvk_ir) && LANE_TEXTURES.on(),
        ..target
    };
    pengvin_shader::Target {
        ray_nodes: crate::host_rt::ray_nodes_now(target.ray_nodes),
        ray_lanes: (target.nvidia_shapes || target.nvk_ir) && crate::host_rt::ray_lanes_now(),
        ray_triangles: (target.nvidia_shapes || target.nvk_ir) && crate::host_rt::ray_triangles_now(),
        ray_traversal_primitive_culling: get().is_some_and(|vk| vk.ctx.extensions.ray_traversal_primitive_culling),
        ..target
    }
}

pub(super) fn shader_options(code: &[u8], stage: HwStage, input: &StageInputs) -> ShaderOptions {
    options_for(pengvin_shader::spirv::program_id(code), code, stage, input.clone())
}

fn options_for(id: u32, code: &[u8], stage: HwStage, input: StageInputs) -> ShaderOptions {
    let target = shader_target();
    ShaderOptions {
        separate_sun_depth: super::c2::resolve(id),
        long_sun_depth: super::c2::long_program(id),
        tree_fade: pengvin_shader::spirv::tree_cull(id, code),
        child_fade: pengvin_shader::spirv::child_cull(id, code),
        sun_alpha: super::pro_shadows::sun_alpha(id),
        sun_alpha_full: super::pro_shadows::sun_alpha(id) && super::sun_rays::every_pixel(id),
        raw_reflections: crate::external::raw::offered() && pengvin_shader::spirv::raw_reflection_program(id)
            || crate::external::raw::light_program(id),
        target,
        gfx115_buffers: initialized().is_some_and(|vk| vk.gfx115_buffers),
        card_formats: super::card_formats::formats(),
        card_missed: super::card_formats::missed(),
        rq_null_tlas_counter: super::rq_null_tlas::counter(&target),
        rq_part_off: super::rq_null_tlas::part_switch(&target, id),
        rq_living_tops: super::rq_null_tlas::living_tops(&target),
        loop_cap: super::loop_cap::of(&target, super::pro_shadows::shipped_id(id)),
        rq_force_opaque: super::rq_null_tlas::force_opaque(&target, id),
        rq_tmax_cap: super::rq_null_tlas::tmax_cap(&target, id),
        fast_lighting_gather: crate::settings::settings().fast_lighting
            && matches!(id, 0x89df_75bf | 0xa119_f4b5 | 0x845c_3237),
        fast_lighting_ray_binning: crate::settings::settings().fast_lighting
            && matches!(
                id,
                0x8654_95e4
                    | 0xf5ac_780e
                    | 0x7530_5ff8
                    | 0x7aeb_02d1
                    | 0x7092_fb0d
                    | 0xcfd1_43c2
                    | 0xc778_b5f2
            ),
        ..input.into_options(stage)
    }
}

pub(crate) struct PresentPlane {
    pub image: Option<std::sync::Arc<crate::vk::NativeImage>>,
    pub space: crate::vk::compose::Space,
    pub source: Option<[i32; 4]>,
    pub placement: Option<[f32; 4]>,
}

static ACCEPTED_PRESENTS: AtomicU64 = AtomicU64::new(0);

fn accepted_present_reaches_limit(counter: &AtomicU64, limit: Option<u64>) -> bool {
    let accepted = counter.fetch_add(1, Ordering::Relaxed) + 1;
    limit.is_some_and(|limit| accepted >= limit)
}

fn stop_at_present_limit() -> ! {
    tracing::warn!("dev.present_limit reached: ending the run");
    pengvin_linux::sys::exit_now(0)
}

const SLOW_PRESENT_US: u64 = 100_000;

const PRESENTS_TOLD_EVERY: u64 = 500;

const PRESENT_STEPS: bool = cfg!(feature = "diagnostics");

struct PresentSteps {
    at: Option<(std::time::Instant, std::time::Instant)>,
    steps: Vec<(&'static str, u64)>,
}

impl PresentSteps {
    fn start() -> Self {
        if !PRESENT_STEPS {
            return Self { at: None, steps: Vec::new() };
        }
        let now = std::time::Instant::now();
        Self { at: Some((now, now)), steps: Vec::with_capacity(40) }
    }

    #[inline(always)]
    fn mark(&mut self, name: &'static str) {
        if let Some((_, last)) = &mut self.at {
            let now = std::time::Instant::now();
            self.steps.push((name, now.duration_since(*last).as_micros() as u64));
            *last = now;
        }
    }

    fn total_us(&self) -> u64 {
        self.at.map_or(0, |(start, last)| last.duration_since(start).as_micros() as u64)
    }
}

pub(crate) struct SlowPresent {
    pub slowest: &'static str,
    pub slowest_us: u64,
    pub listed: String,
}

pub(crate) fn slow_present(told: bool, total_us: u64, steps: &[(&'static str, u64)]) -> Option<SlowPresent> {
    if !told && total_us < SLOW_PRESENT_US {
        return None;
    }
    let mut by_time = steps.to_vec();
    by_time.sort_by_key(|a| std::cmp::Reverse(a.1));
    let (slowest, slowest_us) = by_time.first().copied().unwrap_or(("none", 0));
    let listed = by_time
        .iter()
        .filter(|&&(_, us)| us >= 1_000)
        .map(|&(name, us)| format!("{name}={:.1}", us as f64 / 1000.0))
        .collect::<Vec<_>>()
        .join(" ");
    Some(SlowPresent { slowest, slowest_us, listed })
}

pub(crate) fn slow_line_due(last_us: Option<u64>, now_us: u64) -> bool {
    last_us.is_none_or(|last| now_us.saturating_sub(last) >= 1_000_000)
}

pengvin_core::switch!(SHORT_PRESENT = "dev.gpu.short_present", NvidiaAndNvk, Live, "Ends a frame without an empty submission.");

pub(super) fn present_planes(
    planes: &[PresentPlane],
    title_frame: u64,
    timing: Option<(crate::frame::QueuedPresent, u64)>,
    token: u64,
    plan: Option<crate::pacing::Plan>,
    lead: &mut super::queue::Leading<'_>,
) -> bool {
    use crate::vk::in_order::{self, Lead};

    let _presenting = pengvin_probe::span!("present: composed and handed over");
    let _doing = crate::vk::sent::idle::doing(crate::vk::sent::idle::What::Present);
    let _named = super::sends::naming(super::sends::Kind::Present);
    crate::pacing::presenting(token, plan);
    let n = PRESENT_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    crate::mapping_record::frame_presented();
    let mut clock = PresentSteps::start();
    crate::d3d12x::rq_null_tlas::report();
    crate::host_rt::report();
    clock.mark("host_rt");
    crate::d3d12x::card_formats::report();
    crate::d3d12x::loop_cap::report();
    clock.mark("card_formats");
    crate::d3d12x::list::report_refused();
    crate::d3d12x::readback::report();
    clock.mark("refused");
    let mut presented = false;
    if let Some(vk) = get() {
        if !in_order::carries() {
            lead.alone();
        }
        clock.mark("submit");
        let mut shown: Vec<_> = planes
            .iter()
            .map_while(|p| {
                p.image.as_deref().map(|image| crate::vk::Plane {
                    source: p.source,
                    placement: p.placement,
                    ..crate::vk::Plane::new(image, p.space)
                })
            })
            .collect();
        // The title's planes decide the output, the splash's or not: over an HDR title the splash is HDR10 too.
        let output = crate::vk::compose::Output::for_planes(&shown);
        crate::vk::compose::scene_first(&mut shown);
        let ui = shown.last().copied();
        let extent = shown.first().map(|p| (p.image.desc.width, p.image.desc.height));
        let mut frame = crate::frame::context(extent);
        let mut splash_prompt = None;
        let splash = crate::splash::planes(vk.ctx, ui, &mut splash_prompt);
        #[cfg(feature = "frame-work")]
        let recording = timing.as_ref().and_then(|(q, _)| q.mark());
        let (present_planes, timing) = if splash.is_empty() {
            (shown.as_slice(), timing)
        } else {
            lead.alone();
            (splash.as_slice(), None)
        };
        let mut retired = crate::splash::take_retired();
        let before = retired.len();
        let short = SHORT_PRESENT.on() && frame.capture.is_none() && frame.readbacks.is_empty() && frame.samples.is_empty();
        if short {
            retired.extend(planes.iter().filter_map(|p| p.image.clone()));
        }
        let present_opaque = vk.present_native(&frame, present_planes, output, title_frame, timing, &mut retired, Some(&mut *lead));
        let kept = short && retired.is_empty();
        if short {
            retired.truncate(before);
        }
        let ready = lead.ready();
        crate::splash::keep_retired(retired);
        presented = present_opaque.is_some();
        clock.mark("present");
        if let Ok(point) = ready
            && let Some(ui) = ui
        {
            crate::splash::probe(ui, point.as_slice());
        }
        #[cfg(feature = "frame-work")]
        if let Some(mark) = recording {
            super::work::finish(mark, vk.ctx, &shown, ready.as_ref().ok().map(Option::as_slice));
        }
        #[cfg(feature = "frame-work")]
        super::pictures::shown(vk.ctx, &shown, ready.as_ref().ok().map(Option::as_slice));
        if let Some(request) = frame.capture.take() {
            crate::shot::take(request, &shown, ready.as_ref().ok().map(Option::as_slice));
        }
        for request in frame.readbacks {
            crate::card_grab::serve(request, &shown, ready.as_ref().ok().map(Option::as_slice));
        }
        for request in frame.samples {
            crate::card_grab::sample(request, &shown, ready.as_ref().ok().map(Option::as_slice));
        }
        clock.mark("splash");
        let emptied = !kept && (lead.carried() || crate::d3d12x::sync::submit_empty().is_ok());
        clock.mark("empty_submit");
        if emptied {
            let shown: Vec<_> = planes.iter().filter_map(|p| p.image.clone()).collect();
            crate::d3d12x::sync::retire_since(shown, crate::d3d12x::sync::now());
        }
        clock.mark("retire");
    } else if let Some((call, hold_ns)) = timing {
        drop(call.begin(hold_ns));
    }
    static FIRST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if crate::frame::first_presented(&FIRST, presented) {
        pengvin_linux::crash::external::presented();
        tracing::info!("first frame presented");
    }
    if presented && accepted_present_reaches_limit(&ACCEPTED_PRESENTS, crate::frame::present_limit()) {
        stop_at_present_limit();
    }
    static WORST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let worst = if PRESENT_STEPS {
        static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
        let now = std::time::Instant::now();
        let last = LAST.lock().unwrap_or_else(|e| e.into_inner()).replace(now);
        let interval = last.map_or(0, |at| now.duration_since(at).as_micros() as u64);
        Some(WORST.fetch_max(interval, Ordering::Relaxed).max(interval))
    } else {
        None
    };
    if let Some(sweep) = texture_sweep_policy() {
        let step = sweep.step(crate::vk::memory::card_pressure_high());
        crate::d3d12x::textures::sweep_unmapped(step.budget, step.idle_frames);
        clock.mark("sweep");
    }
    let told = n == 1 || n.is_multiple_of(PRESENTS_TOLD_EVERY);
    clock.mark("told");
    if told {
        WORST.store(0, Ordering::Relaxed);
        let a8_copies = crate::d3d12x::list::a8_copy::staged_count();
        let a8_copies_per_frame = {
            static LAST_A8: Mutex<(u64, u64)> = Mutex::new((0, 0));
            let mut prev = LAST_A8.lock().unwrap_or_else(|e| e.into_inner());
            let (prev_frame, prev_copies) = *prev;
            *prev = (n, a8_copies);
            crate::d3d12x::list::a8_copy::per_frame(
                a8_copies.saturating_sub(prev_copies),
                n.saturating_sub(prev_frame),
            )
        };
        tracing::info!(
            frame = n,
            planes = planes.len(),
            presented,
            draws = crate::d3d12x::drawn(),
            shadow_draws_saved = crate::d3d12x::list::shadow_draws_saved(),
            outside_reaches = crate::um::outside_reaches(),
            a8_copies = %format_args!("{a8_copies} ({a8_copies_per_frame:.2}/f)"),
            worst_frame_ms = worst.map(|us| us as f64 / 1000.0),
            "d3d12x PresentX"
        );
        clock.mark("line");
        let vs_wave_reasons = crate::d3d12x::pipeline::vs_wave_reason_stats();
        if !vs_wave_reasons.is_empty() {
            static LAST_VS_WAVE_REASONS: Mutex<Vec<(String, u64)>> = Mutex::new(Vec::new());
            let mut last = LAST_VS_WAVE_REASONS
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if *last != vs_wave_reasons {
                tracing::info!(
                    reasons = ?vs_wave_reasons,
                    "0x1c8 vertex shader wave-size check summary"
                );
                *last = vs_wave_reasons;
            }
        }
        clock.mark("vs_wave_reasons");
    }
    if PRESENT_STEPS && let Some(slow) = slow_present(told, clock.total_us(), &clock.steps) {
        static LAST_SLOW: Mutex<Option<u64>> = Mutex::new(None);
        static SKIPPED: AtomicU64 = AtomicU64::new(0);
        static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let now_us = EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64;
        if !told {
            let mut last = LAST_SLOW.lock().unwrap_or_else(|e| e.into_inner());
            if !slow_line_due(*last, now_us) {
                SKIPPED.fetch_add(1, Ordering::Relaxed);
                return presented;
            }
            *last = Some(now_us);
        }
        let skipped = SKIPPED.swap(0, Ordering::Relaxed);
        tracing::info!(
            frame = n,
            told,
            total_ms = clock.total_us() as f64 / 1000.0,
            slowest = slow.slowest,
            slowest_ms = slow.slowest_us as f64 / 1000.0,
            steps = %slow.listed,
            skipped,
            "d3d12x present steps"
        );
    }
    presented
}

static COMMAND_POOLS: Mutex<std::collections::BTreeMap<VkCommandPool, u64>> = Mutex::new(std::collections::BTreeMap::new());

static COMMAND_BUFFERS_FREED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn command_buffers() -> (u64, u64, u64) {
    let pools = COMMAND_POOLS.lock().unwrap_or_else(|e| e.into_inner());
    (pools.len() as u64, pools.values().sum(), COMMAND_BUFFERS_FREED.load(Ordering::Relaxed))
}

pub(crate) fn presents_completed() -> u64 {
    PRESENT_COUNT.load(Ordering::Relaxed)
}

struct Slab {
    base: usize,
    size: usize,
    next: usize,
}

/// Bump arena over unified memory guaranteeing `GPU VA == CPU VA`; with `card`, below 4 GiB on the card.
pub(crate) struct UnifiedArena {
    card: bool,
    chunk: usize,
    slabs: Mutex<Vec<Slab>>,
}

impl UnifiedArena {
    pub(crate) const fn new(card: bool, chunk: usize) -> Self {
        Self {
            card,
            chunk,
            slabs: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn alloc(&self, bytes: usize, align: usize) -> Option<usize> {
        let align = align.max(16).next_power_of_two();
        let bytes = bytes.max(1);
        let mut slabs = self.slabs.lock().unwrap_or_else(|e| e.into_inner());
        for s in slabs.iter_mut().rev() {
            let at = s.next.next_multiple_of(align);
            if at.checked_add(bytes).is_some_and(|end| end <= s.base + s.size) {
                s.next = at + bytes;
                drop(slabs);
                return Some(at);
            }
        }
        let (base, size) = alloc_unified(bytes, align, self.chunk, self.card)?;
        let at = base.next_multiple_of(align);
        slabs.push(Slab {
            base,
            size,
            next: at + bytes,
        });
        drop(slabs);
        Some(at)
    }

    pub(crate) fn handed(&self, at: usize, bytes: usize) -> Option<bool> {
        let slabs = self.slabs.try_lock().ok()?;
        Some(slabs.iter().any(|s| at >= s.base && at.checked_add(bytes).is_some_and(|end| end <= s.next)))
    }

}

fn alloc_unified(bytes: usize, align: usize, chunk: usize, card: bool) -> Option<(usize, usize)> {
    let cell = crate::um::CELL;
    let need = bytes.checked_add(align.saturating_sub(cell))?.checked_next_multiple_of(cell)?;
    let preferred = need.max(chunk.checked_next_multiple_of(cell)?);
    let take = |size| {
        if card {
            crate::um::own_low_card(size)
        } else {
            crate::um::own(size, false, crate::um::Origin::Ours)
        }
    };
    let mut size = preferred;
    let mut base = take(size);
    if base.is_none() && need < preferred {
        size = need;
        base = take(size);
    }
    if let Some(at) = base {
        if card {
            tracing::info!(at = format_args!("{at:#x}"), mb = size >> 20, "an arena of ours for the card takes a slab");
        }
        return Some((at, size));
    }
    if crate::um::up() {
        tracing::error!(need, preferred, card, "unified memory refused an arena allocation");
        return None;
    }
    tracing::warn!(bytes, "an arena of ours is in host memory the card cannot reach: unified memory gave none");
    let size = bytes.max(chunk).checked_next_multiple_of(4096)?;
    let layout = std::alloc::Layout::from_size_align(size, align.max(4096)).ok()?;
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    (!ptr.is_null()).then_some((ptr as usize, size))
}

pub(crate) fn dxgi_to_vk_format(dxgi: u32) -> VkFormat {
    crate::vk::image::dxgi_to_vk_format(dxgi).unwrap_or(crate::vk::ffi::VK_FORMAT_UNDEFINED) as VkFormat
}

pub(crate) fn vk_format_aspect(format: VkFormat) -> u32 {
    match format {
        124..=126 => VK_IMAGE_ASPECT_DEPTH_BIT,
        127 => VK_IMAGE_ASPECT_STENCIL_BIT,
        128..=130 => VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
        _ => VK_IMAGE_ASPECT_COLOR_BIT,
    }
}

pub(crate) fn vk_format_class(format: VkFormat) -> u8 {
    match format {
        13 | 20 | 27 | 34 | 41 | 48 | 62 | 68 | 74 | 81 | 88 | 95 | 98 | 101 | 104 | 107 | 110 => 1,
        14 | 21 | 28 | 35 | 42 | 49 | 63 | 69 | 75 | 82 | 89 | 96 | 99 | 102 | 105 | 108 | 111 => 2,
        _ => 0,
    }
}

/// `None` for the console's rect list (17): no Vulkan topology draws it.
pub(crate) fn d3d12_topology_to_vk(topology: u32, provider: crate::vk::host::ProviderFacts) -> Option<u32> {
    Some(match topology {
        1 => VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
        2 => VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
        3 => VK_PRIMITIVE_TOPOLOGY_LINE_STRIP,
        4 => VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        5 => VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
        10 => VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY,
        11 => VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY,
        12 => VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY,
        13 => VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY,
        17 if provider.rect_lists_on_card => VK_PRIMITIVE_TOPOLOGY_RECT_LIST_RADV,
        17 => return None,
        33..=64 => VK_PRIMITIVE_TOPOLOGY_PATCH_LIST,
        _ => VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    })
}

pub(crate) fn is_strip(topology: u32) -> bool {
    matches!(
        topology,
        VK_PRIMITIVE_TOPOLOGY_LINE_STRIP
            | VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP
            | VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY
            | VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY
    )
}

pub(crate) fn topology_type(topology: u32) -> u32 {
    match topology {
        VK_PRIMITIVE_TOPOLOGY_POINT_LIST => 1,
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST
        | VK_PRIMITIVE_TOPOLOGY_LINE_STRIP
        | VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY
        | VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY => 2,
        VK_PRIMITIVE_TOPOLOGY_PATCH_LIST => 4,
        _ => 3,
    }
}

/// Converts a D3D12 `Shader4ComponentMapping` (3 bits per channel, 0=R,1=G,2=B,3=A,4=0,5=1)
/// into a Vulkan `VkComponentMapping` (0=IDENTITY,1=ZERO,2=ONE,3=R,4=G,5=B,6=A).
pub(crate) fn d3d12_swizzle_to_vk(mapping: u32) -> VkComponentMapping {
    let ch = |shift: u32| match (mapping >> shift) & 7 {
        0 => 3,
        1 => 4,
        2 => 5,
        3 => 6,
        4 => 1,
        5 => 2,
        _ => 0,
    };
    VkComponentMapping {
        r: ch(0),
        g: ch(3),
        b: ch(6),
        a: ch(9),
    }
}

/// The sizes to try for the mesh stream, the largest first. A card of 8 GiB has room for a whole batch of a dense
/// scene: demand can double from one frame to the next, and what does not fit is not drawn.
fn mesh_stream_mib(local_mib: u64) -> &'static [u64] {
    // Such a card reports a little less than 8 GiB.
    if local_mib > 7 << 10 { &[256, 128, 64, 32, 16] } else { &[128, 64, 32, 16] }
}

fn linear_readback(
    place: Option<(u64, u64)>,
    desc: &crate::resource::ResourceDesc,
    shown: impl FnOnce(u64, u64) -> bool,
) -> Option<(u64, u64, crate::resource::ConsoleLinearLayout, bool)> {
    let (va, room) = place?;
    if let Some(layout) = crate::resource::phone_photo_packed_layout(desc) {
        return Some((va, room, layout, shown(va, room)));
    }
    Some((va, room, crate::resource::console_linear_layout(desc)?, false))
}

fn register_linear_target(
    image: &Arc<crate::vk::NativeImage>,
    place: Option<(u64, u64)>,
    desc: &crate::resource::ResourceDesc,
    reason: &'static str,
) -> &'static str {
    let shown = |va, room| crate::um::mapped(va as usize, room as usize) && crate::um::identity_buffer_at(va, room).is_some();
    let Some((va, room, layout, direct)) = linear_readback(place, desc, shown) else { return reason };
    let registered = if direct {
        super::readback::register_phone_photo(image, va, room, desc, layout)
    } else {
        super::readback::register(image, va, room, desc, layout)
    };
    match registered {
        Ok(()) if direct => "held_phone_photo",
        Ok(()) => "held_readback",
        Err(why) => {
            tracing::error!(va = format_args!("{va:#x}"), room, width = desc.width, height = desc.height,
                format = desc.format, flags = format_args!("{:#x}", desc.flags), why,
                "a console-linear target could not register for readback");
            reason
        }
    }
}

/// Targets on card ([`crate::vk::memory::targets_on_card`]): which render targets and depth buffers went to card-only memory, and which stayed in
/// title memory, counted as they are made and logged at most every 10 s.
pub(crate) fn note_target_place(desc: &crate::resource::ResourceDesc, image: &crate::vk::NativeImage, reason: &'static str) {
    targets_on_card::note(desc, image, reason);
}

mod targets_on_card {
    use std::collections::BTreeMap;
    use std::time::{Duration, Instant};

    use pengvin_probe::Mutex;

    use crate::vk::NativeImage;
    use crate::vk::memory::{ImageUse, note_image_created};

    fn on() -> bool {
        crate::vk::VkContext::global().is_ok_and(crate::vk::memory::targets_on_card)
    }

    /// When on: a render target or depth buffer is held (at an address of ours) instead of bound at the title's
    /// address, unless the console lays it out linear (the title's CPU reads those) or it is a shared depth alias.
    pub(super) fn kept_off_title_address(desc: &crate::resource::ResourceDesc) -> bool {
        on()
            && desc.dimension >= 2
            && desc.flags & 0x3 != 0
            && crate::resource::console_linear_row_pitch(desc).is_none()
    }

    #[derive(Default)]
    struct Tally {
        by: BTreeMap<(&'static str, &'static str, u32), (u64, u64)>,
        logged: Option<Instant>,
        changed: bool,
        said: bool,
    }

    static TALLY: Mutex<Tally> = Mutex::new(Tally { by: BTreeMap::new(), logged: None, changed: false, said: false });

    pub(super) fn note(desc: &crate::resource::ResourceDesc, image: &NativeImage, reason: &'static str) {
        let what = match note_image_created(image.effective_usage) {
            ImageUse::Target => "target",
            ImageUse::Depth => "depth",
            // Counted only: UAV-only textures (the title's compute outputs, our depth twins) never move.
            ImageUse::Storage if desc.flags & 0x4 != 0 => {
                if image.memory_size >= 1 << 20 { "storage (UAV only, 1 MiB or more)" } else { "storage (UAV only, under 1 MiB)" }
            }
            _ => return,
        };
        if !on() {
            return;
        }
        let place = if image.card_only() {
            "card-only memory"
        } else if !image.owns_memory() && reason == "bound_linear" {
            "title memory, bound console-linear at the title's address"
        } else if !image.owns_memory() {
            "title memory, bound at the title's address"
        } else if image.paged() {
            "title memory, held by pages"
        } else if reason == "aliased" || image.is_aliasable() {
            "title memory, aliased"
        } else {
            "title memory, held"
        };
        let mut tally = TALLY.lock().unwrap_or_else(|e| e.into_inner());
        if !std::mem::replace(&mut tally.said, true) {
            tracing::info!("targets on card: render targets and depth are held (console-linear ones excepted) and placed in card-only memory");
        }
        let e = tally.by.entry((what, place, desc.format)).or_default();
        e.0 += 1;
        e.1 += image.memory_size;
        tally.changed = true;
        let due = tally.logged.is_none_or(|at| at.elapsed() >= Duration::from_secs(10));
        if !due {
            return;
        }
        tally.logged = Some(Instant::now());
        tally.changed = false;
        let mut sums: BTreeMap<(&str, &str), (u64, u64)> = BTreeMap::new();
        for (&(what, place, _), &(n, bytes)) in &tally.by {
            let s = sums.entry((what, place)).or_default();
            s.0 += n;
            s.1 += bytes;
        }
        let total = |what: &str| sums.iter().filter(|((w, _), _)| *w == what).map(|(_, v)| v.1).sum::<u64>().max(1);
        let line: Vec<String> = sums
            .iter()
            .map(|(&(what, place), &(n, bytes))| {
                format!("{what} in {place}: {n} images {} MiB ({:.0}%)", bytes >> 20, 100.0 * bytes as f64 / total(what) as f64)
            })
            .collect();
        let mut formats: Vec<(&(&str, &str, u32), &(u64, u64))> = tally.by.iter().collect();
        formats.sort_by_key(|(_, v)| std::cmp::Reverse(v.1));
        let top: Vec<String> = formats
            .iter()
            .take(24)
            .map(|((what, place, format), (n, bytes))| format!("{what} dxgi {format} {place}: {n} {} MiB", bytes >> 20))
            .collect();
        tracing::info!(made = %line.join("; "), by_format = %top.join("; "), "targets on card: render targets and depth made so far, by where they live");
    }
}

const fn bound_image_placement(
    provider: crate::vk::host::ProviderFacts,
    place: Option<(u64, u64)>,
) -> Result<(u64, u64), &'static str> {
    match place {
        None => Err("no_place"),
        Some((va, room)) => {
            if !provider.shows_device_memory {
                Err("provider_no_bind")
            } else {
                Ok((va, room))
            }
        }
    }
}

const fn should_query_bound_target_requirements(
    provider: crate::vk::host::ProviderFacts,
    desc: &crate::resource::ResourceDesc,
) -> bool {
    provider.shows_device_memory
        && desc.dimension >= 2
        && desc.flags & 0x5 != 0
        && desc.flags & 0x2 == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vk::host::wave_lanes;
    use pengvin_shader::spirv::Wave64;

    #[test]
    fn only_supported_stages_can_request_the_translated_wave_width() {
        use crate::vk::context::Subgroups;
        let compute = VK_SHADER_STAGE_COMPUTE_BIT;
        let mesh = VK_SHADER_STAGE_MESH_BIT_EXT;
        let paired = Subgroups { control: true, full: true, stages: compute | mesh, min: 32, max: 32 };
        let native = Subgroups { max: 64, stages: compute, ..paired };
        let wide = wave_lanes(true, Wave64::Native);
        for stage in [compute, mesh] {
            for is_wide in [false, true] {
                assert_eq!(paired.required(stage, wave_lanes(is_wide, Wave64::Paired)), Some(32));
            }
        }
        assert_eq!(paired.required(compute, wide), None);
        assert_eq!(native.required(compute, wide), Some(64));
        assert_eq!(native.required(compute, wave_lanes(false, Wave64::Native)), Some(32));
        assert_eq!(native.required(mesh, 32), None);
        assert_eq!(Subgroups { control: false, ..native }.required(compute, 32), None);
    }

    #[test]
    fn each_literal_sampler_is_patched_with_its_slot() {
        let ssharp: [u32; 4] = [0, 0x0000_0F00, 0x0050_0000, 0];
        let s_mov_b32 = |sgpr: u32, value: u32| [0xBE80_03FF | (sgpr << 16), value];
        let program: Vec<u32> = ssharp
            .into_iter()
            .enumerate()
            .flat_map(|(i, word)| s_mov_b32(16 + i as u32, word))
            .chain([0xF110_0108, 0x0082_0004, 0xF130_0108, 0x0082_0004, 0xBF81_0000])
            .collect();
        let code: Vec<u8> = program.iter().flat_map(|w| w.to_le_bytes()).collect();
        let options = pengvin_shader::ShaderOptions {
            stage: pengvin_shader::ShaderStage::Compute,
            wave64: false,
            target: pengvin_shader::Target {
                descriptors: pengvin_shader::spirv::Descriptors::Indexed,
                ..pengvin_shader::Target::default()
            },
            ..pengvin_shader::ShaderOptions::default()
        };
        let mut compiled =
            pengvin_shader::spirv::translate_gfx10_to_spirv(&code, &options).unwrap();
        let literals = compiled.literal_samplers.clone();
        assert_eq!(
            literals.iter().map(|l| (l.ssharp, l.compare)).collect::<Vec<_>>(),
            [(ssharp, false), (ssharp, true)]
        );
        let unpatched = compiled.words.clone();
        assert!(literals.iter().all(|l| unpatched[l.word_offset] == 0));

        patch_literal_samplers(&mut compiled.words, &literals, |_, _| None, |_, _| {});
        assert_eq!(compiled.words, unpatched);

        patch_literal_samplers(&mut compiled.words, &literals, |_, compare| Some(if compare { 9 } else { 7 }), |_, _| {});
        let changed: Vec<(usize, u32)> = compiled
            .words
            .iter()
            .zip(&unpatched)
            .enumerate()
            .filter(|(_, (now, before))| now != before)
            .map(|(at, (&now, _))| (at, now))
            .collect();
        assert_eq!(
            changed,
            [(literals[0].word_offset, 7), (literals[1].word_offset, 9)]
        );
        // Sizing reads the unpatched translation: the patch changes no size it is scheduled by.
        let size = crate::d3d12x::compiler::StageSize::of;
        assert_eq!(size(&compiled.words), size(&unpatched));
    }

    #[test]
    fn merged_inline_prologue_orders_cmds_dedups_waits_and_keeps_lane_signal_last() {
        let (cmds, waits, signals) = VkBackend::merge_prologue_submission(
            &[0x10],
            &[(0xA, 5), (0xB, 2)],
            &[(0xF0, 7)],
            &[0x20, 0x30],
            &[(0xA, 3), (0xB, 9), (0xC, 1)],
            &[(0xE0, 4), (0xFF, 12)],
        );
        assert_eq!(cmds.as_slice(), &[0x10, 0x20, 0x30]);
        assert_eq!(waits.as_slice(), &[(0xA, 5), (0xB, 9), (0xC, 1)]);
        assert_eq!(signals.as_slice(), &[(0xF0, 7), (0xE0, 4), (0xFF, 12)]);

        let submit = SubmitBatch::new(&cmds, &waits, &signals, &[]);
        let batches = VkBackend::split_completion(submit.view(), true).unwrap();
        assert_eq!(batches[0].signals.len(), 2);
        let [done] = batches[1].signals else { panic!("expected the lane completion signal") };
        assert_eq!((done.semaphore, done.value), (0xFF, 12));
        assert!(batches[1].cmds.is_empty());
        assert_eq!(crate::d3d12x::sends::predicted_cs(&batches), 1);
    }
}

/// Whether `vkCmdWriteTimestamp2` + `vkCmdCopyQueryPoolResultsToMemoryKHR` is valid on a queue
/// family: require a full 64-bit timestamp counter (`timestampValidBits >= 64`, matching the
/// profiler's query-stamp rule so 64-bit deltas never wrap), positive `timestampPeriod`, and a
/// queue family with `VK_QUEUE_GRAPHICS_BIT` or `VK_QUEUE_COMPUTE_BIT`.
pub(crate) fn clock_query_supported(
    queue_flags: u32,
    timestamp_valid_bits: u32,
    timestamp_period: f64,
) -> bool {
    timestamp_valid_bits >= 64
        && timestamp_period > 0.0
        && (queue_flags
            & (crate::vk::ffi::VK_QUEUE_GRAPHICS_BIT | crate::vk::ffi::VK_QUEUE_COMPUTE_BIT))
            != 0
}

fn linear_refused(va: u64, desc: &crate::resource::ResourceDesc, why: &crate::vk::VkError) {
    static SEEN: Mutex<Option<std::collections::HashSet<(u32, u64, u32, String)>>> = Mutex::new(None);
    let why = why.to_string();
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.get_or_insert_with(Default::default).insert((desc.format, desc.width, desc.height, why.clone())) {
        tracing::info!(
            va = format_args!("{va:#x}"),
            width = desc.width,
            height = desc.height,
            format = desc.format,
            flags = format_args!("{:#x}", desc.flags),
            %why,
            "linear target kept in the host's tiling"
        );
    }
}

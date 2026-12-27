use pengvin_shader::HostGfx;

use super::context::{Subgroups, UmFeatures, VkContext};
use super::image::FormatSupport;
use super::ffi::{
    VK_DRIVER_ID_MESA_NVK, VK_DRIVER_ID_MESA_RADV, VK_DRIVER_ID_NVIDIA_PROPRIETARY,
    VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT,
    VK_MEMORY_PROPERTY_PROTECTED_BIT,
    VK_PRIMITIVE_TOPOLOGY_RECT_LIST_RADV, VK_SHADER_STAGE_COMPUTE_BIT,
    VK_UM_IDENTITY_HEAP_SIZE_RADV, VkPhysicalDeviceMemoryProperties,
    VkPhysicalDeviceProperties, VkResult,
};

mod driver;

pub(super) const GFX10_1: u32 = 0x0a01;
const GFX11_0: u32 = 0x0b00;
const GFX11_5: u32 = 0x0b05;
const TURING: u32 = 75;

static GFX11_NATIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

pub fn gfx11_native_on(gfx11_0: bool) -> bool {
    *GFX11_NATIVE.get_or_init(|| gfx11_0)
}

pub fn gfx11_native() -> bool {
    GFX11_NATIVE.get().copied().unwrap_or(false)
}

/// The features a driver uses `VK_KHR_shader_quad_control` for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuadControlUses {
    /// Mesh draws issued by multi-draw indirect.
    pub mesh_multi_draw: bool,
    /// Fragment quad derivatives in pixel shaders.
    pub fragment_quad_derivatives: bool,
}

pub fn driver_quad_control(driver: u32) -> QuadControlUses {
    driver::rules(driver).quad_control
}

const KIB: u64 = 1 << 10;
const MIB: u64 = 1 << 20;

const UNIFIED_BLOCK: u64 = 64 * MIB;
const UNIFIED_STEP: u64 = 2 * MIB;
const UNIFIED_LOW_WATER: u64 = UNIFIED_BLOCK / 2;
const UNIFIED_SPARE: u64 = 2 * UNIFIED_BLOCK;
const UNIFIED_MOST_SPARE: u64 = 4 * UNIFIED_BLOCK;

const PLAIN_SMALL_BLOCK: u64 = 4 * MIB;
const PLAIN_SMALL_CUTOFF: u64 = MIB;
const PLAIN_CARD_BLOCK: u64 = 16 * MIB;
const PLAIN_SPILL_BLOCK: u64 = 64 * MIB;
const PLAIN_STEP: u64 = 64 * KIB;
const PLAIN_LOW_WATER: u64 = 8 * MIB;
const PLAIN_SPARE: u64 = 32 * MIB;
const PLAIN_MOST_SPARE: u64 = 64 * MIB;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadroomRule {
    pub share: u64,
    pub clamp: Option<(u64, u64)>,
}

impl HeadroomRule {
    pub fn bytes_for(self, heap_size: u64) -> u64 {
        let raw = heap_size / self.share;
        match self.clamp {
            Some((min, max)) => raw.clamp(min, max).min(heap_size / 2),
            None => raw,
        }
    }
}

pub(super) fn ordinary_memory(flags: u32) -> bool {
    flags & (VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT) == 0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SpillTypes {
    pub host_visible_uncached: u32,
    pub host_visible_cached: u32,
    pub system_only: u32,
}

impl SpillTypes {
    pub fn from_flags(flags_list: &[u32], allow_system_only: bool) -> Self {
        let mut out = Self::default();
        for (k, &flags) in flags_list.iter().take(32).enumerate() {
            if flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT != 0 || !ordinary_memory(flags) {
                continue;
            }
            let bit = 1u32 << k;
            if flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT != 0 {
                if flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT == 0 {
                    out.host_visible_uncached |= bit;
                } else {
                    out.host_visible_cached |= bit;
                }
            } else if allow_system_only {
                out.system_only |= bit;
            }
        }
        out
    }

    pub fn select(self, memory_type_bits: u32) -> Option<u32> {
        for mask in [self.host_visible_uncached, self.host_visible_cached, self.system_only] {
            let m = mask & memory_type_bits;
            if m != 0 {
                return Some(m.trailing_zeros());
            }
        }
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolPolicy {
    pub block: u64,
    pub card_block: u64,
    pub spill_block: u64,
    pub small_card_block: u64,
    pub small_card_cutoff: u64,
    pub floor_caller_blocks: bool,
    pub step: u64,
    pub low_water: u64,
    pub spare: u64,
    pub most_spare: u64,
    pub drop_spares_under_pressure: bool,
    pub spill_types: SpillTypes,
    pub spill_textures_on_budget: bool,
    pub heap_headroom: [u64; 16],
}

impl PoolPolicy {
    pub const UNIFIED: Self = Self {
        block: UNIFIED_BLOCK,
        card_block: UNIFIED_BLOCK,
        spill_block: UNIFIED_BLOCK,
        small_card_block: 0,
        small_card_cutoff: 0,
        floor_caller_blocks: false,
        step: UNIFIED_STEP,
        low_water: UNIFIED_LOW_WATER,
        spare: UNIFIED_SPARE,
        most_spare: UNIFIED_MOST_SPARE,
        drop_spares_under_pressure: false,
        spill_types: SpillTypes {
            host_visible_uncached: 0,
            host_visible_cached: 0,
            system_only: 0,
        },
        spill_textures_on_budget: false,
        heap_headroom: [0; 16],
    };

    pub const PLAIN_VULKAN: Self = Self {
        block: UNIFIED_BLOCK,
        card_block: PLAIN_CARD_BLOCK,
        spill_block: PLAIN_SPILL_BLOCK,
        small_card_block: PLAIN_SMALL_BLOCK,
        small_card_cutoff: PLAIN_SMALL_CUTOFF,
        floor_caller_blocks: true,
        step: PLAIN_STEP,
        low_water: PLAIN_LOW_WATER,
        spare: PLAIN_SPARE,
        most_spare: PLAIN_MOST_SPARE,
        drop_spares_under_pressure: true,
        spill_types: SpillTypes {
            host_visible_uncached: 0,
            host_visible_cached: 0,
            system_only: 0,
        },
        spill_textures_on_budget: false,
        heap_headroom: [0; 16],
    };

    pub(crate) fn resolve(
        unified_memory: bool,
        driver_id: u32,
        heap_sizes: &[u64],
        memory_type_flags: &[u32],
    ) -> Self {
        let mut policy = if unified_memory {
            Self::UNIFIED
        } else {
            Self::PLAIN_VULKAN
        };
        let rules = driver::rules(driver_id);
        policy.spill_types =
            SpillTypes::from_flags(memory_type_flags, rules.spills_to_system_only_memory);
        policy.spill_textures_on_budget = !unified_memory && rules.spills_textures_on_budget;
        for (slot, &size) in policy.heap_headroom.iter_mut().zip(heap_sizes.iter().take(16)) {
            *slot = rules.headroom.bytes_for(size);
        }
        policy
    }

    pub fn block_size(&self, ours: bool, device_local: bool) -> u64 {
        if ours {
            self.block
        } else if device_local {
            self.card_block
        } else {
            self.spill_block
        }
    }

    pub fn caller_min_block(&self, ours: bool, device_local: bool, size: u64) -> u64 {
        if !self.floor_caller_blocks || ours {
            0
        } else if !device_local {
            self.spill_block
        } else if size <= self.small_card_cutoff {
            self.small_card_block
        } else {
            self.card_block
        }
    }

    pub fn headroom(&self, heap: u32) -> u64 {
        self.heap_headroom.get(heap as usize).copied().unwrap_or(0)
    }
}

pengvin_core::switch!(
    pub(super) COMPUTE_QUEUE = "dev.gpu.compute_queue", Never, Launch,
    "Runs the title's compute queues on a compute queue of the card, not on its graphics queue, on NVIDIA's own driver."
);

/// Which mesh draws the driver lets the title batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshBatches {
    Lanes,
    /// Translated mesh grids, on the cards whose generation supports them.
    Grid,
    Never,
}

pub fn driver_mesh_batches(driver: u32) -> MeshBatches {
    driver::rules(driver).mesh_batches
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueueFacts {
    /// The most queues to take from a compute-only family.
    pub compute_queues: u32,
    /// Concurrent submissions across more than one active compute queue on this host spill the
    /// kernel scheduler onto hardware pipes that intermittently drop EOP fence interrupts
    /// (~500 ms fallback timer stalls on RDNA 2 MEC1 pipes 2–3 under RADV).
    pub single_active_compute_queue: bool,
    pub provider_takes_a_queue: bool,
}

pub(super) fn imports_title_memory(driver_id: u32) -> bool {
    driver::rules(driver_id).imports_title_memory
}

impl QueueFacts {
    pub(super) fn of(
        driver: u32,
        vendor: u32,
        device: u32,
        name: &str,
        arena: bool,
        shared: bool,
        compute_lanes: bool,
    ) -> Self {
        // Concurrent compute-queue submits on RDNA 2 under RADV spill amdgpu's scheduler onto MEC1
        // pipes 2–3, whose dropped EOP interrupts hit the 500 ms fence fallback timer; the arena's
        // sparse binds need a queue wherever the arena is the provider.
        let single_active_compute_queue =
            driver == VK_DRIVER_ID_MESA_RADV && MenuFacts::resolve(vendor, device, name).rdna == Rdna::Rdna2;
        Self {
            compute_queues: if compute_lanes { driver::rules(driver).compute_queues[usize::from(shared || COMPUTE_QUEUE.on())] } else { 0 },
            single_active_compute_queue,
            provider_takes_a_queue: arena,
        }
    }
}

pub fn driver_imports_dma_buf_heap(driver: u32) -> bool {
    driver::rules(driver).imports_dma_buf_heap
}

/// The memory type the patched RADV gives for objects at title addresses: no property flags, on a
/// heap with no flags of exactly `VK_UM_IDENTITY_HEAP_SIZE_RADV`. No stock driver reports it.
pub fn identity_type(memory: &VkPhysicalDeviceMemoryProperties) -> Option<u32> {
    let types = &memory.memoryTypes[..(memory.memoryTypeCount as usize).min(32)];
    let heaps = &memory.memoryHeaps[..(memory.memoryHeapCount as usize).min(16)];
    types.iter().position(|kind| {
        kind.propertyFlags == 0
            && heaps
                .get(kind.heapIndex as usize)
                .is_some_and(|heap| heap.flags == 0 && heap.size == VK_UM_IDENTITY_HEAP_SIZE_RADV)
    })
    .map(|kind| kind as u32)
}

pub fn driver_runs_neural_reconstruction(driver: u32) -> bool {
    driver::rules(driver).neural_reconstruction
}

pub fn driver_maps_title_memory(driver: u32, memory: &VkPhysicalDeviceMemoryProperties) -> bool {
    driver == VK_DRIVER_ID_MESA_RADV && identity_type(memory).is_some()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaFacts {
    pub sparse_binding: bool,
    pub sparse_residency_buffer: bool,
    pub sparse_residency_aliased: bool,
    pub sparse_queue: bool,
    pub sparse_address_space: u64,
    pub max_buffer_size: u64,
    pub card_memory: Option<u32>,
    pub non_resident_strict: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaMissing {
    SparseBinding,
    SparseResidencyBuffer,
    SparseResidencyAliased,
    SparseQueue,
    AddressSpace { has: u64, needs: u64 },
    BufferSize { has: u64, needs: u64 },
    CardMemory,
    Made { call: &'static str, result: VkResult },
}

impl std::fmt::Display for ArenaMissing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::SparseBinding => f.write_str("the device has no sparseBinding"),
            Self::SparseResidencyBuffer => f.write_str("the device has no sparseResidencyBuffer"),
            Self::SparseResidencyAliased => f.write_str("the device has no sparseResidencyAliased"),
            Self::SparseQueue => f.write_str("no queue family binds sparse memory"),
            Self::AddressSpace { has, needs } => write!(
                f,
                "sparseAddressSpaceSize is {has:#x} and the title's addresses take {needs:#x}"
            ),
            Self::BufferSize { has, needs } => {
                write!(f, "maxBufferSize is {has:#x} and the title's addresses take {needs:#x}")
            }
            Self::CardMemory => f.write_str("the device has no device-local memory type a sparse buffer binds"),
            Self::Made { call, result } => write!(f, "{call} failed ({result})"),
        }
    }
}

impl ArenaFacts {
    pub fn card_memory(memory: &VkPhysicalDeviceMemoryProperties, allowed: u32) -> Option<u32> {
        let types = &memory.memoryTypes[..(memory.memoryTypeCount as usize).min(32)];
        let heaps = &memory.memoryHeaps[..(memory.memoryHeapCount as usize).min(16)];
        let flags = |kind: u32| types[kind as usize].propertyFlags;
        let size = |kind: u32| heaps.get(types[kind as usize].heapIndex as usize).map_or(0, |heap| heap.size);
        let binds = |&kind: &u32| {
            allowed & (1 << kind) != 0
                && flags(kind) & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT != 0
                && ordinary_memory(flags(kind))
        };
        let hidden = |kind: u32| flags(kind) & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT == 0;
        (0..types.len() as u32).rev().filter(binds).max_by_key(|&kind| (hidden(kind), size(kind)))
    }

    pub const fn missing(&self, span: u64) -> Option<ArenaMissing> {
        if !self.sparse_binding {
            Some(ArenaMissing::SparseBinding)
        } else if !self.sparse_residency_buffer {
            Some(ArenaMissing::SparseResidencyBuffer)
        } else if !self.sparse_residency_aliased {
            Some(ArenaMissing::SparseResidencyAliased)
        } else if !self.sparse_queue {
            Some(ArenaMissing::SparseQueue)
        } else if self.sparse_address_space < span {
            Some(ArenaMissing::AddressSpace { has: self.sparse_address_space, needs: span })
        } else if self.max_buffer_size < span {
            Some(ArenaMissing::BufferSize { has: self.max_buffer_size, needs: span })
        } else if self.card_memory.is_none() {
            Some(ArenaMissing::CardMemory)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderChoice {
    Driver,
    Arena,
}

pub fn choose_provider(
    device: &str,
    driver_maps: bool,
    lacks: Option<super::provider::Lacks>,
    answers_facts: bool,
    missing: Option<ArenaMissing>,
) -> Result<ProviderChoice, Refusal> {
    if driver_maps {
        return match lacks {
            None => Ok(ProviderChoice::Driver),
            Some((entry, provider)) => Err(Refusal::NoEntry { device: device.to_string(), entry, provider }),
        };
    }
    if answers_facts {
        return Err(Refusal::NoIdentityMemory);
    }
    missing.map_or(Ok(ProviderChoice::Arena), |missing| Err(Refusal::NoArena(missing)))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TitleMemory {
    Identity,
    Rebased { base: u64, size: u64 },
}

impl TitleMemory {
    pub const fn card_base(self) -> u64 {
        match self {
            Self::Identity => 0,
            Self::Rebased { base, .. } => base,
        }
    }

    pub const fn holds(self, va: u64, len: u64) -> bool {
        match self {
            Self::Identity => true,
            Self::Rebased { base, size } => {
                base != 0
                    && base.checked_add(size).is_some()
                    && match va.checked_add(len) {
                        Some(end) => end <= size,
                        None => false,
                    }
            }
        }
    }

    pub const fn pools_on_card(self) -> bool {
        matches!(self, Self::Identity)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProviderFacts {
    pub memory_waits_on_card: bool,
    /// The card also waits on 64-bit values.
    pub wide_memory_waits_on_card: bool,
    pub rect_lists_on_card: bool,
    /// A draw sets the console's per-pixel sample mask on the card (`vkCmdSetQuadMaskPENGVIN`); elsewhere every
    /// pixel stage reads it as a push word.
    pub quad_mask_on_card: bool,
    pub shows_device_memory: bool,
}

impl ProviderFacts {
    pub(crate) const fn resolve(unified: Option<UmFeatures>, title_memory: TitleMemory) -> Self {
        let driver_identity = unified.is_some() && matches!(title_memory, TitleMemory::Identity);
        let memory_wait = match unified {
            Some(f) => f.memory_wait,
            None => false,
        };
        let rect_lists = match unified {
            Some(f) => f.rect_list == VK_PRIMITIVE_TOPOLOGY_RECT_LIST_RADV,
            None => false,
        };
        let quad_mask = match unified {
            Some(f) => f.quad_mask,
            None => false,
        };
        Self {
            memory_waits_on_card: memory_wait,
            wide_memory_waits_on_card: match unified {
                Some(f) => memory_wait && f.gfx_version != GFX10_1,
                None => false,
            },
            rect_lists_on_card: rect_lists,
            quad_mask_on_card: quad_mask,
            shows_device_memory: driver_identity,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConcurrencyCap {
    pub thread_divisor: usize,
    pub min: usize,
    pub max: usize,
}

impl ConcurrencyCap {
    pub const fn limit(self, host_threads: usize) -> usize {
        let div = if self.thread_divisor == 0 {
            1
        } else {
            self.thread_divisor
        };
        let scaled = host_threads / div;
        if scaled < self.min {
            self.min
        } else if scaled > self.max {
            self.max
        } else {
            scaled
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrecompileBuckets {
    pub bucket_mb: [usize; 3],
    pub budget_pct: usize,
    pub small_reserve_mb: usize,
    pub primitive_geom_mult: usize,
    pub vertex_geom_mult: usize,
    pub wave64_pixel_mult: usize,
    pub wave32_pixel_mult: usize,
    pub wave64_compute_mult: usize,
    pub origin_graphics_mult: usize,
    pub graphics_heavy_weight: usize,
    pub compute_heavy_weight: usize,
    pub graphics_medium_weight: usize,
    pub compute_medium_weight: usize,
}

impl PrecompileBuckets {
    pub const fn budget_mb(self, host_memory_bytes: Option<u64>, pool_workers: usize) -> usize {
        let Some(bytes) = host_memory_bytes else {
            return usize::MAX;
        };
        let cap_mb = (bytes >> 20) as usize;
        let total_target = cap_mb.saturating_mul(self.budget_pct) / 100;
        let small_reserve = pool_workers.saturating_mul(self.small_reserve_mb);
        let floor = if self.bucket_mb[2] < total_target {
            self.bucket_mb[2]
        } else {
            total_target
        };
        let remaining = total_target.saturating_sub(small_reserve);
        if remaining > floor { remaining } else { floor }
    }

    /// The bucket whose memory a stage of `words` real SPIR-V words is charged, at the heavy
    /// charge's bytes per word, the same for graphics and compute.
    pub const fn bucket_for_words(self, words: usize, bytes_per_word: u64) -> u8 {
        let mb = (words as u64).saturating_mul(bytes_per_word) >> 20;
        if mb >= self.bucket_mb[2] as u64 {
            2
        } else if mb >= self.bucket_mb[1] as u64 {
            1
        } else {
            0
        }
    }

    pub const fn bucket(self, is_graphics: bool, is_primitive_or_w64_ps: bool, weight: usize) -> u8 {
        if (is_graphics && is_primitive_or_w64_ps && weight >= self.graphics_heavy_weight)
            || (!is_graphics && weight >= self.compute_heavy_weight)
        {
            2
        } else if (is_graphics && weight >= self.graphics_medium_weight)
            || (!is_graphics && weight >= self.compute_medium_weight)
        {
            1
        } else {
            0
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RssWatermark {
    pub below_64gib_pct: u64,
    pub at_least_64gib_pct: u64,
}

impl RssWatermark {
    pub const fn limit_bytes(self, host_memory_bytes: u64) -> u64 {
        let pct = if host_memory_bytes >= (64u64 << 30) {
            self.at_least_64gib_pct
        } else {
            self.below_64gib_pct
        };
        host_memory_bytes.saturating_mul(pct) / 100
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompilePolicy {
    pub shared_compile_gate: bool,
    pub play_concurrency: Option<ConcurrencyCap>,
    pub precompile_buckets: Option<PrecompileBuckets>,
    pub precompile_rss_limit: Option<RssWatermark>,
    /// The most one heavy precompile build is charged; without an RSS checkpoint the budget over
    /// it gives a fixed count (#1562).
    pub precompile_heavy_build_bytes: u64,
    pub precompile_heavy_bytes_per_word: u64,
    pub precompile_heavy_min_bytes: u64,
}

impl CompilePolicy {
    pub const fn free() -> Self {
        driver::other::RULES.compile
    }

    pub const fn bounded() -> Self {
        driver::nvidia::RULES.compile
    }

    /// Also the line heavy compiles are admitted up to, so the two cannot disagree (#1562).
    pub fn precompile_rss_checkpoint(self, memory: u64) -> Option<u64> {
        self.precompile_rss_limit
            .map(|watermark| watermark.limit_bytes(memory))
    }

    pub const fn for_driver(driver_id: u32) -> Self {
        driver::rules(driver_id).compile
    }

    pub const fn shared_limit(
        self,
        host_threads: usize,
        full_width: bool,
        explicit_limit: usize,
    ) -> usize {
        if explicit_limit != 0 {
            return explicit_limit;
        }
        let threads = if host_threads == 0 { 1 } else { host_threads };
        if full_width {
            return threads;
        }
        match self.play_concurrency {
            Some(cap) => cap.limit(threads),
            None => threads,
        }
    }

    pub const fn clamp_workers(
        self,
        workers: usize,
        host_threads: usize,
        full_width: bool,
        explicit_limit: usize,
    ) -> usize {
        if self.play_concurrency.is_none() {
            return workers;
        }
        let limit = self.shared_limit(host_threads, full_width, explicit_limit);
        if workers < limit { workers } else { limit }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureSweepStep {
    pub budget: usize,
    pub idle_frames: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureSweepPolicy {
    pub normal: TextureSweepStep,
    pub under_pressure: TextureSweepStep,
}

impl TextureSweepPolicy {
    pub const fn pressure_adaptive() -> Self {
        Self {
            normal: TextureSweepStep {
                budget: 256,
                idle_frames: 120,
            },
            under_pressure: TextureSweepStep {
                budget: 2048,
                idle_frames: 30,
            },
        }
    }

    pub(crate) const fn for_host(images_by_level: bool) -> Option<Self> {
        if images_by_level {
            None
        } else {
            Some(Self::pressure_adaptive())
        }
    }

    pub const fn step(self, pressure_high: bool) -> TextureSweepStep {
        if pressure_high {
            self.under_pressure
        } else {
            self.normal
        }
    }
}

pub fn driver_lists_swapchain_images_by_use(driver: u32) -> bool {
    driver::rules(driver).lists_swapchain_images_by_use
}

const fn supports_images_by_level(unified: Option<UmFeatures>) -> bool {
    matches!(
        unified,
        Some(f) if matches!(f.gfx_version, 0x0a03 | GFX11_0 | 0x0c00)
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Card {
    pub vendor: u32,
    pub device: u32,
    pub pipeline_cache_uuid: [u8; 16],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rdna {
    None,
    Rdna2,
    Rdna3,
    Rdna4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dp4a {
    Present,
    RadeonBeforeRdna2,
    GeforceBeforeGtx10,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MenuFacts {
    pub radeon: bool,
    pub rdna: Rdna,
    pub tensor_cores: bool,
    pub optical_flow: bool,
    pub dp4a: Dp4a,
}

impl MenuFacts {
    const VENDOR_NVIDIA: u32 = pengvin_core::gpu::NVIDIA;
    const VENDOR_AMD: u32 = pengvin_core::gpu::AMD;
    const VENDOR_INTEL: u32 = pengvin_core::gpu::INTEL;

    pub const NONE: Self = Self {
        radeon: false,
        rdna: Rdna::None,
        tensor_cores: false,
        optical_flow: false,
        dp4a: Dp4a::Present,
    };

    pub fn resolve(vendor: u32, device: u32, name: &str) -> Self {
        let maker = Self::maker(vendor, name);
        let nvidia = maker == Self::VENDOR_NVIDIA;
        let amd = maker == Self::VENDOR_AMD;
        let rtx = nvidia && Self::nvidia_rtx(device, name);
        let rdna = if amd { Self::rdna(device) } else { Rdna::None };
        let dp4a = if amd && rdna == Rdna::None {
            Dp4a::RadeonBeforeRdna2
        } else if nvidia && device != 0 && device < 0x1B00 {
            Dp4a::GeforceBeforeGtx10
        } else {
            Dp4a::Present
        };
        Self {
            radeon: amd,
            rdna,
            tensor_cores: rtx,
            optical_flow: nvidia && Self::nvidia_rtx40_plus(device, name),
            dp4a,
        }
    }

    fn name_has(name: &str, needle: &str) -> bool {
        name.to_ascii_uppercase().contains(&needle.to_ascii_uppercase())
    }

    fn maker(vendor: u32, name: &str) -> u32 {
        if vendor != Self::VENDOR_NVIDIA && (Self::name_has(name, "NVIDIA") || Self::name_has(name, "GEFORCE")) {
            return Self::VENDOR_NVIDIA;
        }
        if vendor != Self::VENDOR_INTEL && (Self::name_has(name, "INTEL") || Self::name_has(name, "ARC")) {
            return Self::VENDOR_INTEL;
        }
        if vendor != Self::VENDOR_AMD && (Self::name_has(name, "RADEON") || Self::name_has(name, "AMD")) {
            return Self::VENDOR_AMD;
        }
        vendor
    }

    fn nvidia_rtx(device: u32, name: &str) -> bool {
        if Self::name_has(name, "RTX") {
            return true;
        }
        if Self::name_has(name, "GTX") || Self::name_has(name, "MX") || Self::name_has(name, "GT ") {
            return false;
        }
        if device < 0x1E00 {
            return false;
        }
        if (0x1F80..=0x1FFF).contains(&device)
            || (0x2180..=0x21FF).contains(&device)
            || matches!(device, 0x1F09 | 0x1F0A)
        {
            return false;
        }
        true
    }

    fn nvidia_rtx40_plus(device: u32, name: &str) -> bool {
        if Self::name_has(name, "RTX 40")
            || Self::name_has(name, "RTX 50")
            || Self::name_has(name, "RTX PRO")
            || Self::name_has(name, "ADA")
        {
            return true;
        }
        if Self::name_has(name, "RTX 20") || Self::name_has(name, "RTX 30") {
            return false;
        }
        device >= 0x2680
    }

    pub fn discrete_rdna2(device: u32) -> bool {
        (0x73A0..=0x743F).contains(&device)
    }

    pub fn discrete_rdna3(vendor: u32, device: u32) -> bool {
        vendor == Self::VENDOR_AMD && matches!(device, 0x744c | 0x747e | 0x7480 | 0x7483)
    }

    pub fn rdna3(vendor: u32, device: u32) -> bool {
        vendor == Self::VENDOR_AMD && Self::rdna(device) == Rdna::Rdna3
    }

    pub fn strix_halo(vendor: u32, device: u32) -> bool {
        vendor == Self::VENDOR_AMD && device == 0x1586
    }

    pub fn handheld(vendor: u32, device: u32) -> bool {
        vendor == Self::VENDOR_AMD
            && matches!(device, 0x15BF | 0x15C8 | 0x1900 | 0x1901 | 0x150E | 0x1114 | 0x1681 | 0x163F | 0x1435)
    }

    fn rdna(device: u32) -> Rdna {
        if (0x7550..=0x75FF).contains(&device) {
            return Rdna::Rdna4;
        }
        if (0x7440..=0x74FF).contains(&device) || matches!(device, 0x15BF | 0x1900 | 0x150E | 0x1586 | 0x1114) {
            return Rdna::Rdna3;
        }
        if Self::discrete_rdna2(device) || matches!(device, 0x1681 | 0x164E) {
            return Rdna::Rdna2;
        }
        Rdna::None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Descriptors {
    Native,
    Indexed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Portable {
    #[default]
    Off,
    Descriptors,
}

pengvin_core::choices!(Portable {
    Portable::Off => "Off",
    Portable::Descriptors => "Descriptors",
});

impl Descriptors {
    pub(super) fn of(unified_memory: bool, portable: Portable) -> Self {
        if unified_memory && portable == Portable::Off {
            Self::Native
        } else {
            Self::Indexed
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refusal {
    NoUnifiedMemory(Option<ConsoleFeatures>),
    NoArena(ArenaMissing),
    NoIdentityMemory,
    UnknownGeneration(u32),
    NoEntry {
        device: String,
        entry: &'static std::ffi::CStr,
        provider: &'static str,
    },
    NoTarget,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoUnifiedMemory(answer) => {
                f.write_str("nothing maps the title's memory on this card: ")?;
                match answer {
                    None => f.write_str(
                        "the driver answers none of the console's features (VK_UM_FEATURES_TAG_RADV)",
                    )?,
                    Some(answer) => write!(f, "the driver answers the console's features without {}", answer.missing())?,
                }
                f.write_str("; the driver does once it is the patched RADV (see 'Patched Mesa' in README.md)")
            }
            Self::NoArena(missing) => write!(
                f,
                "nothing maps the title's memory on this card: the driver does not, and {missing}; the driver that PengVIn installs does: open PengVIn and finish the setup of the card there"
            ),
            Self::NoIdentityMemory => f.write_str(
                "nothing maps the title's memory on this card: the driver answers vkGetUnifiedMemoryFactsPENGVIN and has no memory type for memory at the title's addresses; it does once it is the patched RADV (see 'Patched Mesa' in README.md)",
            ),
            Self::UnknownGeneration(version) => {
                write!(f, "no descriptor conversion for this GPU generation ({version:#06x})")
            }
            Self::NoEntry { device, entry, provider } => {
                write!(f, "{device} has no {} (provided by {provider}), and the backend does not open without it", entry.to_string_lossy())
            }
            Self::NoTarget => f.write_str(
                "the device runs a compute wave neither on 64-lane subgroups nor on paired 32-lane ones with the Vulkan memory model, and the title's programs are translated for one of them",
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConsoleFeatures {
    pub rect_list: bool,
    pub memory_wait: bool,
    pub generation: bool,
}

impl ConsoleFeatures {
    fn of(f: UmFeatures) -> Self {
        Self {
            rect_list: f.rect_list == VK_PRIMITIVE_TOPOLOGY_RECT_LIST_RADV,
            memory_wait: f.memory_wait,
            generation: f.gfx_version != 0,
        }
    }

    const fn all(self) -> bool {
        self.rect_list && self.memory_wait && self.generation
    }

    fn missing(self) -> String {
        let names = [(self.rect_list, "rect lists"), (self.memory_wait, "memory waits"), (self.generation, "a GPU generation")];
        let missing: Vec<_> = names.iter().filter(|(has, _)| !has).map(|(_, name)| *name).collect();
        match missing.as_slice() {
            [] => "nothing".into(),
            [one] => (*one).into(),
            [first @ .., last] => format!("{} or {last}", first.join(", ")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct F32Denormals {
    pub flush_to_zero: bool,
    pub preserve: bool,
    pub independence: u32,
}

impl F32Denormals {
    fn independence(self) -> pengvin_shader::spirv::DenormIndependence {
        use pengvin_shader::spirv::DenormIndependence;
        match self.independence {
            0 => DenormIndependence::Bits32Only,
            1 => DenormIndependence::All,
            _ => DenormIndependence::None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShaderFacts {
    pub storage_input_output16: bool,
    pub stencil_export: bool,
    pub pack_half_not_rtz: bool,
    pub rounds_halves_toward_zero: bool,
    pub lds_limits: pengvin_shader::LdsLimits,
    pub uniform_mesh_outputs: bool,
    pub guarded_lane_shuffle: bool,
    pub widen_rcp_f16: bool,
    pub nvidia_shapes: bool,
    pub compute_ssa: bool,
    pub nvk_shader_model: u32,
    pub nvk_shader_version: u32,
    pub nvk_features: u32,
    pub flushes_f32_denormals: bool,
    pub keeps_f32_denormals: bool,
    pub denorm_independence: pengvin_shader::spirv::DenormIndependence,
    pub partial_hw_f32_flush: bool,
    pub keeps_nan_payloads: bool,
    pub split_utof: bool,
    pub log2: bool,
    pub abs_as_select: bool,
    pub constant_phi_as_select: bool,
}

impl ShaderFacts {
    pub(crate) fn resolve(
        driver_id: u32,
        shader_stencil_export: bool,
        shader_rounding_mode_rtz_f16: bool,
        f32_denormals: F32Denormals,
        max_compute_lds: u32,
        max_mesh_lds: u32,
        max_task_lds: u32,
    ) -> Self {
        let rules = &driver::rules(driver_id).shader;
        let defaults = pengvin_shader::LdsLimits::DEFAULT;
        let clamp = |reported: u32, cap: u32| if reported > 0 { reported.min(cap) } else { cap };
        Self {
            storage_input_output16: true,
            stencil_export: shader_stencil_export,
            pack_half_not_rtz: rules.pack_half_not_rtz,
            rounds_halves_toward_zero: shader_rounding_mode_rtz_f16,
            lds_limits: pengvin_shader::LdsLimits {
                compute: clamp(max_compute_lds, defaults.compute),
                mesh: clamp(max_mesh_lds, defaults.mesh),
                task: clamp(max_task_lds, defaults.task),
            },
            uniform_mesh_outputs: rules.uniform_mesh_outputs,
            guarded_lane_shuffle: rules.guarded_lane_shuffle,
            widen_rcp_f16: rules.widen_rcp_f16,
            nvidia_shapes: rules.nvidia_shapes,
            compute_ssa: rules.compute_ssa,
            nvk_shader_model: 0,
            nvk_shader_version: 0,
            nvk_features: 0,
            flushes_f32_denormals: f32_denormals.flush_to_zero,
            keeps_f32_denormals: f32_denormals.preserve,
            denorm_independence: f32_denormals.independence(),
            partial_hw_f32_flush: false,
            keeps_nan_payloads: rules.keeps_nan_payloads,
            split_utof: rules.split_utof,
            log2: rules.log2,
            abs_as_select: rules.abs_as_select,
            constant_phi_as_select: rules.constant_phi_as_select,
        }
    }

    pub fn nvk_at_least(self, version: u32) -> bool {
        (version..=7).contains(&self.nvk_shader_version)
    }

    pub fn apply(self, target: &mut pengvin_shader::Target) {
        target.storage_input_output16 = self.storage_input_output16;
        target.stencil_export = self.stencil_export;
        target.pack_half_not_rtz = self.pack_half_not_rtz;
        target.rounds_halves_toward_zero = self.rounds_halves_toward_zero;
        target.lds_limits = self.lds_limits;
        target.uniform_mesh_outputs = self.uniform_mesh_outputs;
        target.guarded_lane_shuffle = self.guarded_lane_shuffle;
        target.widen_rcp_f16 = self.widen_rcp_f16;
        target.nvidia_shapes = self.nvidia_shapes;
        target.compute_ssa = self.compute_ssa;
        target.nvk_ir = self.nvk_at_least(2);
        target.nvk_constants = self.nvk_at_least(4);
        target.nvk_blocks = self.nvk_at_least(5);
        target.nvk_vectors = self.nvk_at_least(6);
        target.nvk_features = pengvin_shader::spirv::NvkFeatures(self.nvk_features);
        target.nvk_texel_slots = self.nvk_at_least(7);
        target.rtz_f32 |= self.nvk_at_least(3);
        target.flushes_f32_denormals = self.flushes_f32_denormals;
        target.keeps_f32_denormals = self.keeps_f32_denormals;
        target.denorm_independence = self.denorm_independence;
        target.partial_hw_f32_flush = self.partial_hw_f32_flush;
        target.keeps_nan_payloads = self.keeps_nan_payloads;
        target.split_utof = self.split_utof;
        target.log2 = self.log2;
        target.abs_as_select = self.abs_as_select;
        target.constant_phi_as_select = self.constant_phi_as_select;
    }

    pub fn target(self, gfx: HostGfx) -> pengvin_shader::Target {
        let mut target = pengvin_shader::Target { gfx, ..pengvin_shader::Target::default() };
        self.apply(&mut target);
        target
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetCaps {
    pub compute_wave64: bool,
    pub compute_wave32_paired: bool,
    pub raw_descriptors: bool,
    pub compute_derivative_groups: [bool; 2],
    pub fragment_barycentric: bool,
}

impl TargetCaps {
    pub(crate) fn resolve(
        unified_memory: bool,
        subgroups: Subgroups,
        vulkan_memory_model: bool,
        compute_derivative_groups: [bool; 2],
        fragment_barycentric: bool,
    ) -> Self {
        let has_lanes = |lanes| {
            subgroups.full && (subgroups.fixed(lanes) || subgroups.required(VK_SHADER_STAGE_COMPUTE_BIT, lanes).is_some())
        };
        Self {
            compute_wave64: has_lanes(64),
            compute_wave32_paired: has_lanes(32) && vulkan_memory_model,
            raw_descriptors: unified_memory,
            compute_derivative_groups,
            fragment_barycentric,
        }
    }

    pub fn supported_targets(
        self,
        base: pengvin_shader::Target,
        native_bvh64: bool,
    ) -> Vec<pengvin_shader::Target> {
        use pengvin_shader::spirv::{Addresses, Descriptors as ShaderDescriptors, RayNodes, Wave64};

        let mut wave64s = Vec::with_capacity(2);
        if self.compute_wave64 {
            wave64s.push(Wave64::Native);
        }
        if self.compute_wave32_paired {
            wave64s.push(Wave64::Paired);
        }

        let mut descriptor_modes = Vec::with_capacity(2);
        if self.raw_descriptors {
            descriptor_modes.push(ShaderDescriptors::Raw);
        }
        descriptor_modes.push(ShaderDescriptors::Indexed);

        let mut address_modes = Vec::with_capacity(2);
        if self.raw_descriptors {
            address_modes.push(Addresses::Identity);
        }
        address_modes.push(match base.addresses {
            Addresses::Direct => Addresses::Direct,
            _ => Addresses::Rebased,
        });

        let mut ray_modes = Vec::with_capacity(2);
        if self.raw_descriptors && native_bvh64 {
            ray_modes.push(RayNodes::Native);
        }
        ray_modes.push(RayNodes::Lowered);

        let mut targets = Vec::new();
        for &wave64 in &wave64s {
            for &descriptors in &descriptor_modes {
                for &addresses in &address_modes {
                    for &ray_nodes in &ray_modes {
                        let target = pengvin_shader::Target {
                            nir: base.nir && descriptors == ShaderDescriptors::Raw && wave64 == Wave64::Native,
                            descriptors,
                            addresses,
                            wave64,
                            ray_nodes,
                            compute_derivative_groups: self.compute_derivative_groups,
                            fragment_barycentric: self.fragment_barycentric,
                            ..base
                        };
                        if target.unported().is_none() {
                            targets.push(target);
                        }
                    }
                }
            }
        }
        targets
    }
}

const NVIDIA_F32_DENORMALS: F32Denormals = F32Denormals { flush_to_zero: false, preserve: false, independence: 1 };
const RADV_F32_DENORMALS: F32Denormals = F32Denormals { flush_to_zero: true, preserve: true, independence: 0 };
const NVK_F32_DENORMALS: F32Denormals = F32Denormals { flush_to_zero: true, preserve: true, independence: 1 };

fn card_target(base: pengvin_shader::Target, facts: ShaderFacts, unified: bool, lanes: u32) -> pengvin_shader::Target {
    let mut base = base;
    facts.apply(&mut base);
    let caps = TargetCaps::resolve(unified, Subgroups {
        control: true, full: true, stages: VK_SHADER_STAGE_COMPUTE_BIT, min: 32, max: lanes,
    }, true, [true; 2], true);
    caps.supported_targets(base, unified && base.gfx != HostGfx::Gfx10_1)[0]
}

pub fn nvidia_target() -> pengvin_shader::Target {
    let base = pengvin_shader::Target { turns: false, quad_mask_word: true, ..pengvin_shader::Target::default() };
    let facts = ShaderFacts::resolve(VK_DRIVER_ID_NVIDIA_PROPRIETARY, false, false, NVIDIA_F32_DENORMALS, 49_152, 28_672, 32_768);
    card_target(base, facts, false, 32)
}

pub fn radv_target(gfx: HostGfx) -> pengvin_shader::Target {
    let base = pengvin_shader::Target {
        gfx,
        nir: true,
        recode: true,
        mesh_via_compute: gfx == HostGfx::Gfx10_1,
        native_mix_f16: true,
        f2i_sat: true,
        rtz_f32: true,
        gfx11_native_buffers: gfx == HostGfx::Gfx11,
        gfx11_mix_flushes_denormals: gfx == HostGfx::Gfx11,
        ..pengvin_shader::Target::default()
    };
    card_target(base, ShaderFacts::resolve(VK_DRIVER_ID_MESA_RADV, true, true, RADV_F32_DENORMALS, 0, 0, 0), true, 64)
}

pub fn nvk_target(shader_version: u32) -> pengvin_shader::Target {
    let base = pengvin_shader::Target {
        addresses: pengvin_shader::spirv::Addresses::Direct,
        turns: false,
        ..pengvin_shader::Target::default()
    };
    let facts = ShaderFacts::resolve(VK_DRIVER_ID_MESA_NVK, false, false, NVK_F32_DENORMALS, 65_536, 28_672, 32_768);
    card_target(base, ShaderFacts { nvk_shader_version: shader_version, ..facts }, false, 32)
}

pub const fn wave_lanes(wave64: bool, mode: pengvin_shader::spirv::Wave64) -> u32 {
    match (wave64, mode) {
        (true, pengvin_shader::spirv::Wave64::Native) => 64,
        (true, pengvin_shader::spirv::Wave64::Paired) | (false, _) => 32,
    }
}

pub fn describe_target(target: &pengvin_shader::Target) -> String {
    format!(
        "gfx={:?} descriptors={:?} addresses={:?} wave64={:?} ray_nodes={:?}",
        target.gfx, target.descriptors, target.addresses, target.wave64, target.ray_nodes
    )
}

fn pci_pdev([domain, bus, device, function]: [u32; 4]) -> String {
    format!("{domain:04x}:{bus:02x}:{device:02x}.{function:x}")
}

#[derive(Debug, Clone)]
pub struct Host {
    pub card: Card,
    pub menu: MenuFacts,
    pub pci_pdev: Option<String>,
    pub amdgpu_info: Option<pengvin_linux::drm::AmdgpuDeviceInfo>,
    pub native_mix_f16: bool,
    pub nir: bool,
    pub recode: bool,
    pub shader_facts: ShaderFacts,
    pub target_caps: TargetCaps,
    native_bvh64: bool,
    mesh_via_compute: bool,
    pub formats: FormatSupport,
    pub compile: CompilePolicy,
    pub acceleration_structure: bool,
    pub ray_query: bool,
    pub ray_tracing_position_fetch: bool,
    pub low_half_structures: bool,
    /// Structures live in memory of our own, so where the title's memory is does not matter.
    pub pooled_structures: bool,
    pub texture_sweep: Option<TextureSweepPolicy>,
    pub pool: PoolPolicy,
    pub keeps_written_buffers: bool,
    pub sparse_images: bool,
    pub provider: ProviderFacts,
    unified: Option<UmFeatures>,
    descriptors: Descriptors,
    title_memory: TitleMemory,
    no_arena: Option<ArenaMissing>,
    address_mode: Option<pengvin_shader::spirv::Addresses>,
}

impl Host {
    pub(super) fn resolve(ctx: &VkContext) -> Self {
        let properties = &ctx.properties;
        let caps = ctx.um_caps();
        tracing::info!("{}", caps.line(ctx.driver_id));
        let unified = caps.features;
        let heap_count = (ctx.memory_properties.memoryHeapCount as usize).min(16);
        let mut heap_sizes = [0u64; 16];
        for (slot, heap) in heap_sizes.iter_mut().zip(&ctx.memory_properties.memoryHeaps[..heap_count]) {
            *slot = heap.size;
        }
        let type_count = (ctx.memory_properties.memoryTypeCount as usize).min(32);
        let mut type_flags = [0u32; 32];
        for (slot, mt) in type_flags.iter_mut().zip(&ctx.memory_properties.memoryTypes[..type_count]) {
            *slot = mt.propertyFlags;
        }
        let target_caps = TargetCaps::resolve(
            unified.is_some(),
            ctx.subgroups,
            ctx.vulkan_memory_model,
            ctx.extensions.compute_derivative_groups,
            ctx.extensions.fragment_shader_barycentric,
        );
        let provider = ctx.title_provider();
        let title_memory = provider.map_or(TitleMemory::Identity, |provider| provider.title_memory());
        match provider {
            Ok(_) => tracing::info!("title memory: {title_memory:?}"),
            Err(refusal) => tracing::info!("title memory: no provider ({refusal})"),
        }
        let no_arena = match provider {
            Err(Refusal::NoArena(missing)) => Some(*missing),
            _ => None,
        };
        let mut provider_facts = ProviderFacts::resolve(unified, title_memory);
        let address_mode = match provider {
            Ok(super::provider::Provider::Arena(_)) => {
                provider_facts.shows_device_memory = false;
                Some(pengvin_shader::spirv::Addresses::Rebased)
            }
            Ok(super::provider::Provider::Driver(driver)) => {
                provider_facts.shows_device_memory = driver.device_views();
                if provider.is_ok_and(|p| p.memory_wait().is_some()) {
                    provider_facts.memory_waits_on_card = true;
                    provider_facts.wide_memory_waits_on_card = true;
                }
                (unified.is_none() || !driver.device_views()).then_some(pengvin_shader::spirv::Addresses::Direct)
            }
            _ => None,
        };
        let pool = PoolPolicy::resolve(
            provider_facts.shows_device_memory,
            ctx.driver_id,
            &heap_sizes[..heap_count],
            &type_flags[..type_count],
        );
        let mip_offsets = provider.is_ok_and(|p| p.image_levels().is_some());
        if ctx.driver_id == VK_DRIVER_ID_MESA_NVK {
            provider_facts.quad_mask_on_card = unsafe {
                (ctx.inst.get_device_proc_addr)(ctx.device, c"vkCmdSetQuadMaskPENGVIN".as_ptr())
            }
            .is_some();
        }
        let provider = provider_facts;
        let pci_pdev = ctx.pci_address.map(pci_pdev);
        let amdgpu_info = pci_pdev
            .as_deref()
            .filter(|_| properties.vendor_id == MenuFacts::VENDOR_AMD)
            .and_then(pengvin_linux::drm::amdgpu_device_info_at_pci);
        let mut shader_facts = ShaderFacts::resolve(
            ctx.driver_id,
            ctx.extensions.shader_stencil_export,
            ctx.shader_rounding_mode_rtz_f16,
            ctx.f32_denormals,
            ctx.properties.limits.max_compute_shared_memory_size,
            ctx.max_mesh_lds,
            ctx.max_task_lds,
        );
        shader_facts.storage_input_output16 = ctx.storage_input_output16;
        if ctx.driver_id == VK_DRIVER_ID_MESA_NVK {
            type Version = unsafe extern "system" fn(super::ffi::VkDevice) -> u32;
            let ask = |name| unsafe {
                super::ffi::load_device_fn::<Version>(ctx.inst.get_device_proc_addr, ctx.device, name)
                    .map_or(0, |answer| answer(ctx.device))
            };
            shader_facts.nvk_shader_model = ask(c"vkGetNvkShaderModelPENGVIN");
            shader_facts.nvk_shader_version = ask(c"vkGetNvkShaderVersionPENGVIN");
            shader_facts.nvk_features = ask(c"vkGetNvkFeaturesPENGVIN");
            if ctx.descriptors().heap().is_none() {
                shader_facts.nvk_features &= !pengvin_shader::spirv::NvkFeatures::TEXTURE_MIRROR;
            }
            if ctx.descriptors().heap().is_none() || ctx.extensions.image_numbers {
                shader_facts.nvk_features &= !pengvin_shader::spirv::NvkFeatures::BUFFER_MIRROR;
            }
        }
        if driver::rules(ctx.driver_id).probes_f32_flush
            && !ctx.f32_denormals.flush_to_zero
            && !ctx.f32_denormals.preserve
        {
            shader_facts.partial_hw_f32_flush = super::ftz_probe::probe_partial_hw_f32_flush(ctx);
        }
        Self {
            card: Card {
                vendor: properties.vendor_id,
                device: properties.device_id,
                pipeline_cache_uuid: properties.pipeline_cache_uuid,
            },
            menu: MenuFacts::resolve(properties.vendor_id, properties.device_id, &ctx.device_name),
            pci_pdev,
            amdgpu_info,
            native_mix_f16: caps.native_mix_f16,
            nir: (pengvin_shader::NIR_VERSION..=pengvin_shader::NUMBERED_VERSION).contains(&(caps.shader_module & 0xffff)),
            recode: caps.shader_module >> 16 == pengvin_shader::recode::VERSION,
            shader_facts,
            target_caps,
            native_bvh64: caps.bvh64,
            mesh_via_compute: !ctx.extensions.mesh_shader
                && (unified.is_some()
                    || matches!(shader_facts.nvk_shader_version, 2..=7)
                        && target_caps.compute_wave32_paired
                        && address_mode == Some(pengvin_shader::spirv::Addresses::Direct)),
            formats: ctx.format_support,
            compile: CompilePolicy::for_driver(ctx.driver_id),
            acceleration_structure: ctx.extensions.acceleration_structure,
            ray_query: ctx.extensions.ray_query,
            ray_tracing_position_fetch: ctx.extensions.ray_tracing_position_fetch,
            low_half_structures: caps.low_half_structures,
            pooled_structures: crate::um::shared() && crate::settings::settings().rt_cores,
            texture_sweep: TextureSweepPolicy::for_host(mip_offsets || supports_images_by_level(unified)),
            pool,
            keeps_written_buffers: driver::rules(ctx.driver_id).keeps_written_buffers,
            sparse_images: ctx.sparse_images,
            provider,
            unified,
            descriptors: Descriptors::of(unified.is_some(), ctx.portable),
            title_memory,
            no_arena,
            address_mode,
        }
    }

    pub(super) fn local_vram_mib(memory: &VkPhysicalDeviceMemoryProperties) -> u64 {
        (0..memory.memoryHeapCount as usize)
            .filter(|&h| memory.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT != 0)
            .map(|h| memory.memoryHeaps[h].size)
            .max()
            .unwrap_or(0)
            >> 20
    }

    pub(super) fn preference(
        properties: &VkPhysicalDeviceProperties,
        memory: &VkPhysicalDeviceMemoryProperties,
    ) -> u64 {
        let kind = match properties.device_type {
            ash::vk::PhysicalDeviceType::DISCRETE_GPU => 3,
            ash::vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
            ash::vk::PhysicalDeviceType::VIRTUAL_GPU => 1,
            _ => 0,
        };
        let local_mib = Self::local_vram_mib(memory);
        ((kind as u64) << 48) | local_mib.min((1 << 48) - 1)
    }

    pub fn unified_memory(&self) -> bool {
        self.unified.is_some()
    }

    pub fn compresses_card_only(&self) -> bool {
        self.unified.is_some_and(|f| f.gfx_version >= 0x0c00)
    }

    pub fn shares_depth(&self) -> bool {
        self.shader_facts.nvk_shader_version != 0
    }

    pub fn pairs_shadows_apart(&self) -> bool {
        self.shader_facts.nvk_shader_version != 0 && self.shader_facts.nvk_shader_model != TURING
    }

    pub fn compresses_alone(&self) -> bool {
        self.shader_facts.nvk_shader_version >= 3 && self.shader_facts.nvk_shader_model != TURING
    }

    pub fn title_memory(&self) -> TitleMemory {
        self.title_memory
    }

    pub fn generation(&self) -> Option<HostGfx> {
        self.unified
            .and_then(|f| HostGfx::from_version(f.gfx_version))
    }

    pub fn shader_generation(&self) -> Result<HostGfx, Refusal> {
        if self.address_mode.is_some() && self.unified.is_none() {
            return Ok(HostGfx::Gfx10_3);
        }
        Self::generation_for(self.unified, self.title_memory, self.no_arena)
    }

    fn generation_for(
        unified: Option<UmFeatures>,
        title_memory: TitleMemory,
        no_arena: Option<ArenaMissing>,
    ) -> Result<HostGfx, Refusal> {
        match unified {
            Some(f) if ConsoleFeatures::of(f).all() => {
                HostGfx::from_version(f.gfx_version)
                    .ok_or(Refusal::UnknownGeneration(f.gfx_version))
            }
            Some(f) => Err(Refusal::NoUnifiedMemory(Some(ConsoleFeatures::of(f)))),
            None if matches!(title_memory, TitleMemory::Rebased { .. }) => Ok(HostGfx::Gfx10_3),
            None => Err(no_arena.map_or(Refusal::NoUnifiedMemory(None), Refusal::NoArena)),
        }
    }

    pub fn title_compute_lanes(&self) -> usize {
        if self.waits_by_label() { 1 } else { usize::MAX }
    }

    pub fn waits_by_label(&self) -> bool {
        self.unified.is_some_and(|f| f.gfx_version != GFX11_5) && self.provider.wide_memory_waits_on_card
    }

    pub fn gfx11_0(&self) -> bool {
        self.unified.is_some_and(|f| f.gfx_version == GFX11_0)
    }

    pub fn images_by_level(&self) -> bool {
        self.texture_sweep.is_none()
    }

    pub fn host_rt(&self) -> bool {
        self.host_rt_refusal().is_none()
    }

    pub fn host_rt_refusal(&self) -> Option<&'static str> {
        if self.generation() == Some(HostGfx::Gfx10_1) {
            Some("RDNA 1 uses the title's BVH even when RADV emulates ray queries")
        } else if !self.acceleration_structure {
            Some("the device has no VK_KHR_acceleration_structure")
        } else if !self.ray_query {
            Some("the device has no VK_KHR_ray_query")
        } else if !self.low_half_structures && !self.pooled_structures {
            Some(
                "the driver does not say that its ray traversal reads a structure in the low half of the address \
                 space, where title memory is and the title's structures are built in place: a walk into one would \
                 not return (patches/mesa.patch has the driver that says so)",
            )
        } else {
            None
        }
    }

    pub fn descriptors(&self) -> Descriptors {
        self.descriptors
    }

    pub fn base_target(&self) -> pengvin_shader::Target {
        let mut target = pengvin_shader::Target {
            gfx: self.generation().unwrap_or(HostGfx::Gfx10_3),
            addresses: self.address_mode.unwrap_or(pengvin_shader::spirv::Addresses::Identity),
            mesh_via_compute: self.mesh_via_compute,
            compute_derivative_groups: self.target_caps.compute_derivative_groups,
            nir: self.nir,
            recode: self.recode,
            native_mix_f16: self.native_mix_f16,
            turns: self.unified.is_some(),
            f2i_sat: self.native_mix_f16,
            rtz_f32: self.native_mix_f16,
            quad_mask_word: !self.provider.quad_mask_on_card,
            fragment_barycentric: self.target_caps.fragment_barycentric,
            gfx11_native_buffers: self.gfx11_0(),
            gfx11_mix_flushes_denormals: self.gfx11_0(),
            ..pengvin_shader::Target::default()
        };
        self.shader_facts.apply(&mut target);
        target
    }

    pub fn shader_target(&self) -> Option<pengvin_shader::Target> {
        let descriptors = match self.descriptors {
            Descriptors::Native => pengvin_shader::spirv::Descriptors::Raw,
            Descriptors::Indexed => pengvin_shader::spirv::Descriptors::Indexed,
        };
        self.supported_targets(self.native_bvh64)
            .into_iter()
            .find(|target| target.descriptors == descriptors)
    }

    pub fn supported_targets(&self, native_bvh64: bool) -> Vec<pengvin_shader::Target> {
        self.target_caps.supported_targets(self.base_target(), native_bvh64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vk::ffi::{
        VK_DRIVER_ID_MESA_RADV, VkMemoryHeap, VkMemoryType,
    };

    fn memory(local: u64) -> VkPhysicalDeviceMemoryProperties {
        let mut m: VkPhysicalDeviceMemoryProperties = unsafe { std::mem::zeroed() };
        m.memoryHeapCount = 2;
        m.memoryHeaps[0] = VkMemoryHeap { size: local, flags: VK_MEMORY_HEAP_DEVICE_LOCAL_BIT };
        m.memoryHeaps[1] = VkMemoryHeap { size: 32 << 30, flags: 0 };
        m
    }

    fn stock_memory(local: u64, host: u64) -> VkPhysicalDeviceMemoryProperties {
        let mut m = memory(local);
        m.memoryHeaps[1].size = host;
        m.memoryTypeCount = 4;
        m.memoryTypes[0] = VkMemoryType { propertyFlags: 0, heapIndex: 1 };
        m.memoryTypes[1] = VkMemoryType { propertyFlags: VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, heapIndex: 0 };
        m.memoryTypes[2] = VkMemoryType {
            propertyFlags: VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            heapIndex: 1,
        };
        m.memoryTypes[3] = VkMemoryType {
            propertyFlags: VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            heapIndex: 0,
        };
        m
    }

    fn patched_memory() -> VkPhysicalDeviceMemoryProperties {
        let mut m = stock_memory(16 << 30, 32 << 30);
        m.memoryHeapCount = 3;
        m.memoryHeaps[2] = VkMemoryHeap { size: VK_UM_IDENTITY_HEAP_SIZE_RADV, flags: 0 };
        m.memoryTypeCount = 5;
        m.memoryTypes[4] = VkMemoryType { propertyFlags: 0, heapIndex: 2 };
        m
    }

    #[test]
    fn the_driver_maps_the_titles_memory_only_as_radv_with_the_identity_type() {
        assert_eq!(identity_type(&patched_memory()), Some(4));
        assert!(driver_maps_title_memory(VK_DRIVER_ID_MESA_RADV, &patched_memory()));
        assert_eq!(identity_type(&stock_memory(16 << 30, 32 << 30)), None);
        assert!(!driver_maps_title_memory(VK_DRIVER_ID_MESA_RADV, &stock_memory(16 << 30, 32 << 30)));
        for host in [128 << 30, 256 << 30, VK_UM_IDENTITY_HEAP_SIZE_RADV - 1, VK_UM_IDENTITY_HEAP_SIZE_RADV + 1] {
            assert_eq!(identity_type(&stock_memory(24 << 30, host)), None, "{host:#x}");
        }
        let mut local = patched_memory();
        local.memoryHeaps[2].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
        assert_eq!(identity_type(&local), None);
        assert!(!driver_maps_title_memory(VK_DRIVER_ID_NVIDIA_PROPRIETARY, &patched_memory()));
    }

    const SPAN: u64 = 1 << 37;

    fn arena_facts() -> ArenaFacts {
        ArenaFacts {
            sparse_binding: true,
            sparse_residency_buffer: true,
            sparse_residency_aliased: true,
            sparse_queue: true,
            sparse_address_space: 1 << 40,
            max_buffer_size: 1 << 40,
            card_memory: Some(1),
            non_resident_strict: true,
        }
    }

    #[test]
    fn a_driver_that_maps_the_title_memory_is_the_provider_and_nothing_stands_in_for_its_door() {
        assert_eq!(choose_provider("card", true, None, true, None), Ok(ProviderChoice::Driver));
        let lacks = Some(ArenaMissing::SparseBinding);
        assert_eq!(choose_provider("card", true, None, false, lacks), Ok(ProviderChoice::Driver));
        let entries = [
            (c"vkSetDebugUtilsObjectTagEXT", "VK_EXT_debug_utils"),
            (c"vkMakeUnifiedMemoryPagesPENGVIN", "the patched RADV (see 'Patched Mesa' in README.md)"),
        ];
        for (entry, provider) in entries {
            for missing in [None, lacks] {
                assert_eq!(
                    choose_provider("card", true, Some((entry, provider)), true, missing),
                    Err(Refusal::NoEntry { device: "card".into(), entry, provider })
                );
            }
        }
    }

    #[test]
    fn any_other_host_gets_the_arena_or_is_refused_with_what_it_lacks() {
        for entry in [None, Some((c"vkSetDebugUtilsObjectTagEXT", "VK_EXT_debug_utils"))] {
            assert_eq!(choose_provider("card", false, entry, false, None), Ok(ProviderChoice::Arena));
            let lacks = arena_facts_lacking_space().missing(SPAN).expect("too little sparse space");
            assert_eq!(choose_provider("card", false, entry, false, Some(lacks)), Err(Refusal::NoArena(lacks)));
        }
    }

    fn arena_facts_lacking_space() -> ArenaFacts {
        ArenaFacts { sparse_address_space: 2 << 30, ..arena_facts() }
    }

    const ARENA: u64 = 1 << 37;

    #[test]
    fn shader_facts_match_native_defaults_on_radv_and_resolve_quirks_on_nvidia_proprietary() {
        let defaults = pengvin_shader::Target::default();
        let radv = ShaderFacts::resolve(
            VK_DRIVER_ID_MESA_RADV,
            true,
            true,
            RADV_F32_DENORMALS,
            65_536,
            32_768,
            65_536,
        );
        assert_eq!(radv.stencil_export, defaults.stencil_export);
        assert_eq!(radv.pack_half_not_rtz, defaults.pack_half_not_rtz);
        assert_eq!(radv.rounds_halves_toward_zero, defaults.rounds_halves_toward_zero);
        assert_eq!(radv.lds_limits, defaults.lds_limits);
        assert_eq!(radv.uniform_mesh_outputs, defaults.uniform_mesh_outputs);
        assert_eq!(radv.guarded_lane_shuffle, defaults.guarded_lane_shuffle);
        assert_eq!(radv.widen_rcp_f16, defaults.widen_rcp_f16);
        assert_eq!(radv.nvidia_shapes, defaults.nvidia_shapes);
        assert_eq!(radv.flushes_f32_denormals, defaults.flushes_f32_denormals);
        assert_eq!(radv.keeps_f32_denormals, defaults.keeps_f32_denormals);
        assert_eq!(radv.denorm_independence, defaults.denorm_independence);
        assert_eq!(radv.keeps_nan_payloads, defaults.keeps_nan_payloads);
        assert_eq!(radv.log2, defaults.log2);
        assert_eq!(radv.abs_as_select, defaults.abs_as_select);

        let nv = ShaderFacts::resolve(
            VK_DRIVER_ID_NVIDIA_PROPRIETARY,
            false,
            false,
            NVIDIA_F32_DENORMALS,
            49_152,
            28_672,
            32_768,
        );
        assert!(!nv.stencil_export);
        assert!(nv.pack_half_not_rtz);
        assert!(!nv.rounds_halves_toward_zero);
        assert_eq!(
            nv.lds_limits,
            pengvin_shader::LdsLimits {
                compute: 49_152,
                mesh: 28_672,
                task: 32_768,
            }
        );
        assert!(nv.uniform_mesh_outputs);
        assert!(nv.guarded_lane_shuffle);
        assert!(nv.widen_rcp_f16);
        assert!(nv.nvidia_shapes);
        assert!(!nv.flushes_f32_denormals);
        assert!(!nv.keeps_f32_denormals);
        assert_eq!(nv.denorm_independence, pengvin_shader::spirv::DenormIndependence::All);
        assert!(!nv.keeps_nan_payloads);
        assert!(!nv.log2);
        assert!(nv.abs_as_select);
        let mut target = pengvin_shader::Target::default();
        nv.apply(&mut target);
        assert!(!target.declares_f32_flush());
        assert!(target.nvidia_shapes);
    }

    #[derive(Debug, Clone, Copy)]
    struct Facts {
        driver: u32,
        unified: Option<UmFeatures>,
        arena: bool,
        portable: Portable,
        size_control: bool,
        full_subgroups: bool,
        stages: u32,
        lanes: (u32, u32),
        memory_model: bool,
    }

    fn host(facts: Facts) -> Host {
        let title_memory = if facts.arena {
            TitleMemory::Rebased { base: 0x7f00_0000_0000, size: ARENA }
        } else {
            TitleMemory::Identity
        };
        Host {
            card: Card { vendor: 0, device: 0, pipeline_cache_uuid: [0; 16] },
            menu: MenuFacts::NONE,
            pci_pdev: None,
            amdgpu_info: None,
            native_mix_f16: false,
            nir: facts.unified.is_some(),
            recode: facts.unified.is_some(),
            native_bvh64: facts.unified.is_some(),
            mesh_via_compute: false,
            shader_facts: ShaderFacts::resolve(facts.driver, true, true, if facts.driver == VK_DRIVER_ID_NVIDIA_PROPRIETARY { NVIDIA_F32_DENORMALS } else { RADV_F32_DENORMALS }, 0, 0, 0),
            target_caps: TargetCaps::resolve(
                facts.unified.is_some(),
                Subgroups {
                    control: facts.size_control,
                    full: facts.full_subgroups,
                    stages: facts.stages,
                    min: facts.lanes.0,
                    max: facts.lanes.1,
                },
                facts.memory_model,
                [true; 2],
                true,
            ),
            formats: FormatSupport::default(),
            compile: CompilePolicy::for_driver(facts.driver),
            acceleration_structure: false,
            ray_query: false,
            ray_tracing_position_fetch: false,
            low_half_structures: false,
            pooled_structures: false,
            texture_sweep: TextureSweepPolicy::for_host(supports_images_by_level(facts.unified)),
            pool: PoolPolicy::resolve(facts.unified.is_some(), facts.driver, &[], &[]),
            keeps_written_buffers: driver::rules(facts.driver).keeps_written_buffers,
            sparse_images: false,
            provider: ProviderFacts::resolve(facts.unified, title_memory),
            unified: facts.unified,
            descriptors: Descriptors::of(facts.unified.is_some(), facts.portable),
            title_memory,
            no_arena: None,
            address_mode: None,
        }
    }

    #[test]
    fn rdna1_waits_on_the_card_for_32_bit_values_only() {
        for (gfx_version, memory_wait, narrow, wide) in
            [(0x0a01, true, true, false), (0x0a03, true, true, true), (0x0a01, false, false, false), (0x0a03, false, false, false)]
        {
            let unified = UmFeatures { rect_list: VK_PRIMITIVE_TOPOLOGY_RECT_LIST_RADV, memory_wait, gfx_version, quad_mask: true };
            let facts = ProviderFacts::resolve(Some(unified), TitleMemory::Identity);
            assert_eq!((facts.memory_waits_on_card, facts.wide_memory_waits_on_card), (narrow, wide), "{gfx_version:#06x}");
        }
    }

    #[test]
    fn the_titles_target_on_each_known_host() {
        use pengvin_shader::spirv::{Addresses, Descriptors as ShaderDescriptors, RayNodes, Wave64};

        let seams = |facts| {
            let target = host(facts).shader_target().unwrap();
            (target.descriptors, target.addresses, target.wave64, target.ray_nodes)
        };
        let patched_radv = Facts {
            driver: VK_DRIVER_ID_MESA_RADV,
            unified: Some(UmFeatures {
                rect_list: VK_PRIMITIVE_TOPOLOGY_RECT_LIST_RADV,
                memory_wait: true,
                gfx_version: 0x0a03,
                quad_mask: true,
            }),
            arena: false,
            portable: Portable::Off,
            size_control: true,
            full_subgroups: true,
            stages: VK_SHADER_STAGE_COMPUTE_BIT,
            lanes: (32, 64),
            memory_model: true,
        };
        for gfx_version in [0x0a03, GFX11_0, 0x0c00] {
            let unified = Some(UmFeatures { gfx_version, ..patched_radv.unified.unwrap() });
            let native = host(Facts { unified, ..patched_radv });
            assert_eq!(native.shader_target(), Some(native.base_target()));
            assert!(native.base_target().native());
            let portable = host(Facts { unified, portable: Portable::Descriptors, ..patched_radv });
            assert_eq!(
                portable.shader_target(),
                Some(pengvin_shader::Target { nir: false, descriptors: ShaderDescriptors::Indexed, ..portable.base_target() })
            );
        }
        assert_eq!(
            seams(Facts { unified: None, arena: true, ..patched_radv }),
            (ShaderDescriptors::Indexed, Addresses::Rebased, Wave64::Native, RayNodes::Lowered)
        );
        assert_eq!(
            seams(Facts {
                driver: VK_DRIVER_ID_NVIDIA_PROPRIETARY,
                unified: None,
                arena: true,
                lanes: (32, 32),
                ..patched_radv
            }),
            (ShaderDescriptors::Indexed, Addresses::Rebased, Wave64::Paired, RayNodes::Lowered)
        );
    }
}

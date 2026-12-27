
use ash::vk;
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_char, c_void};
use std::fmt::Write as _;
use std::sync::{Arc, OnceLock};
use pengvin_probe::{Mutex, MutexGuard};

use super::{Submission, VkError};
use super::descriptors::DescriptorExtractor;
use super::arena::{self, Arena};
use super::host::{ArenaFacts, Descriptors, MenuFacts, Portable, ProviderChoice, QueueFacts, Refusal};
use super::ffi::*;
use super::feed::{self, Dirty, Feed, VkCopies};
use super::provider::{ArenaMemory, Driver, Provider};

mod neural;

pengvin_core::switch!(
    CARD_UPLOADS = "dev.gpu.card_uploads", Always, Launch,
    "Writes our small tables of each frame straight to the card's memory, not to RAM read over PCIe."
);

pengvin_core::switch!(
    LARGE_PAGES = "dev.gpu.large_pages", Nvidia, Launch,
    "Puts buffers of 2 MiB and more in 2 MiB pages of the card's memory."
);

const IMAGE_NUMBERS: &CStr = c"VK_NVX_image_view_handle";

fn fsr_int8_matrix(lib: &VulkanLibrary, instance: VkInstance, physical: VkPhysicalDevice, nvk: bool) -> bool {
    let Some(query) = (unsafe {
        lib.load_instance_fn::<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            instance, c"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR",
        )
    }) else {
        return false;
    };
    let mut count = 0;
    if unsafe { query(physical, &mut count, std::ptr::null_mut()) } != VK_SUCCESS || count == 0 {
        return false;
    }
    let property = VkCooperativeMatrixPropertiesKHR {
        sType: VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
        ..Default::default()
    };
    let mut supported = vec![property; count as usize];
    if unsafe { query(physical, &mut count, supported.as_mut_ptr()) } != VK_SUCCESS {
        return false;
    }
    let shape = |size: [u32; 3]| supported.iter().take(count as usize).any(|p| {
        [p.MSize, p.NSize, p.KSize] == size
            && [p.AType, p.BType] == [VK_COMPONENT_TYPE_SINT8_KHR; 2]
            && [p.CType, p.ResultType] == [VK_COMPONENT_TYPE_SINT32_KHR; 2]
            && p.saturatingAccumulation == VK_FALSE
            && p.scope == VK_SCOPE_SUBGROUP_KHR
    });
    if nvk {
        shape([16, 8, 32]) && shape([16, 8, 16])
    } else {
        shape([16; 3])
    }
}

fn missing_feature(
    vk13: &vk::PhysicalDeviceVulkan13Features<'_>,
    vk12: &vk::PhysicalDeviceVulkan12Features<'_>,
    core: &VkPhysicalDeviceFeatures,
) -> Option<&'static str> {
    [
        ("synchronization2", vk13.synchronization2),
        ("dynamicRendering", vk13.dynamic_rendering),
        ("timelineSemaphore", vk12.timeline_semaphore),
        ("bufferDeviceAddress", vk12.buffer_device_address),
        ("maintenance4", vk13.maintenance4),
        ("shaderStorageImageReadWithoutFormat", core.shader_storage_image_read_without_format),
        ("shaderStorageImageWriteWithoutFormat", core.shader_storage_image_write_without_format),
        ("shaderFloat64", core.shader_float64),
    ]
    .into_iter()
    .find_map(|(name, supported)| (supported == 0).then_some(name))
}

fn missing_draw_feature(
    shader_object: &vk::PhysicalDeviceShaderObjectFeaturesEXT<'_>,
    depth_clip: &vk::PhysicalDeviceDepthClipEnableFeaturesEXT<'_>,
) -> Option<(&'static str, &'static str)> {
    [
        (("shaderObject", "VK_EXT_shader_object"), shader_object.shader_object),
        (("depthClipEnable", "VK_EXT_depth_clip_enable"), depth_clip.depth_clip_enable),
    ]
    .into_iter()
    .find_map(|(name, supported)| (supported == 0).then_some(name))
}

#[derive(Debug, Clone, Copy, Default)]
pub struct VkExtensions {
    pub descriptor_buffer: bool,
    pub mutable_descriptor_type: bool,
    pub extended_dynamic_state3: bool,
    pub shader_object: bool,
    pub mesh_shader: bool,
    pub push_descriptor: bool,
    pub xefg: Option<[u32; 2]>,
    pub maintenance5: bool,
    pub swapchain: bool,
    pub present_wait: bool,
    pub present_timing: bool,
    /// VK_EXT_present_timing's presents at an absolute time: frames carry the refresh they are aimed at.
    pub present_at_time: bool,
    pub calibrated_timestamps: bool,
    /// VK_AMD_anti_lag is enabled: whenever the card offers it, so the menu can switch Anti-Lag 2 while the title runs.
    pub anti_lag: bool,
    pub low_latency: bool,
    pub surface_capabilities2: bool,
    pub surface: bool,
    pub hdr_metadata: bool,
    pub external_memory: bool,
    pub dma_buf: bool,
    pub external_semaphore: bool,
    pub device_address_commands: bool,
    pub generated_compute: bool,
    pub draw_selection: bool,
    pub buffer_marker: bool,
    pub unified_image_layouts: bool,
    pub fragment_shader_barycentric: bool,
    pub fragment_quad_derivatives: bool,
    pub shader_stencil_export: bool,
    pub compute_derivative_groups: [bool; 2],
    pub image_view_min_lod: bool,
    /// Descriptors carry the card's own numbers of their image and sampler.
    pub image_numbers: bool,
    pub descriptor_heap: bool,
    pub conservative_rasterization: bool,
    pub fill_rectangle: bool,
    pub fragment_shading_rate: bool,
    pub image_alignment_4k: bool,
    pub shader_module_identifier: bool,
    pub shader_clock: bool,
    pub maintenance8: bool,
    pub device_fault: bool,
    pub memory_budget: bool,
    pub conditional_rendering: bool,
    pub fp8_cooperative_matrix: bool,
    /// FP8 matrices the driver lowers to FP16: enough for frame generation, too slow for everything else.
    pub fp8_emulated: bool,
    pub dlssnr: bool,
    pub pipeline_binary: bool,
    pub fsr_int8_matrix: bool,
    pub dlss_dot2: bool,
    pub dlss_basic: bool,
    pub dlss_matrix: bool,
    pub acceleration_structure: bool,
    pub ray_query: bool,
    pub ray_tracing_position_fetch: bool,
    pub ray_traversal_primitive_culling: bool,
    pub memory_priority: bool,
}

#[derive(Clone)]
pub struct VkQueueHandle {
    family: u32,
    index: u32,
    queue: Arc<Mutex<VkQueue>>,
}

impl VkQueueHandle {
    pub fn family(&self) -> u32 {
        self.family
    }

    pub fn index(&self) -> u32 {
        self.index
    }

    pub(super) fn try_lock(&self) -> Option<MutexGuard<'_, VkQueue>> {
        self.queue.try_lock().ok()
    }

    pub fn lock(&self) -> MutexGuard<'_, VkQueue> {
        self.queue.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn submit2(&self, ctx: &VkContext, batch: Submission<'_>, fence: VkFence) -> Result<(), VkError> {
        self.submit_marked(ctx, batch, fence, false)
    }

    pub(super) fn submit_marked(
        &self,
        ctx: &VkContext,
        batch: Submission<'_>,
        fence: VkFence,
        composition: bool,
    ) -> Result<(), VkError> {
        let q = self.lock();
        let paced = ctx.is_graphics_queue(self.family, self.index).then_some(composition);
        let res = self.deliver(ctx, &q, &[batch], fence, paced);
        if res == VK_SUCCESS {
            super::probe::submitted_batches(*q, self.family, self.index, &[batch]);
        }
        VkError::check("vkQueueSubmit2", res)
    }

    pub fn deliver(
        &self,
        ctx: &VkContext,
        queue: &MutexGuard<'_, VkQueue>,
        batches: &[Submission<'_>],
        fence: VkFence,
        composition: Option<bool>,
    ) -> VkResult {
        let send = |batches: &[Submission<'_>]| {
            if let Some(composition) = composition && super::anti_lag::pacer_active() {
                super::frame_pacer::submit_marked(ctx, queue, batches, fence, composition)
            } else {
                Self::issue(ctx, queue, batches, fence, None)
            }
        };
        if super::card_clock::on() { super::card_clock::timed(ctx, self, batches, send) } else { send(batches) }
    }

    pub fn wait_idle(&self, ctx: &VkContext) -> Result<(), VkError> {
        let q = self.lock();
        let res = unsafe { (ctx.dev.queue_wait_idle)(*q) };
        VkError::check("vkQueueWaitIdle", res)
    }
}

pub type VkBufferAlloc = Buffer<'static>;

pub struct Buffer<'a> {
    ctx: &'a VkContext,
    info: BufferInfo,
}

pub struct BufferInfo {
    pub buffer: VkBuffer,
    pub memory: VkDeviceMemory,
    pub size: u64,
    pub device_address: VkDeviceAddress,
    pub mapped: *mut u8,
}

// SAFETY: Managed explicitly by callers with Vulkan synchronization.
unsafe impl Send for Buffer<'_> {}
unsafe impl Sync for Buffer<'_> {}

impl Buffer<'_> {
    pub fn belongs_to(&self, ctx: &VkContext) -> bool {
        std::ptr::eq(self.ctx, ctx)
    }
}

impl std::ops::Deref for Buffer<'_> {
    type Target = BufferInfo;

    fn deref(&self) -> &BufferInfo {
        &self.info
    }
}

impl Drop for Buffer<'_> {
    fn drop(&mut self) {
        super::memory::forget_held(self.device_address);
        let ctx = self.ctx;
        unsafe {
            if !self.mapped.is_null() {
                (ctx.dev.unmap_memory)(ctx.device, self.memory);
            }
            (ctx.dev.destroy_buffer)(ctx.device, self.buffer, std::ptr::null());
            if self.memory != VK_NULL_HANDLE {
                (ctx.dev.free_memory)(ctx.device, self.memory, std::ptr::null());
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Subgroups {
    pub control: bool,
    pub full: bool,
    pub stages: VkFlags,
    pub min: u32,
    pub max: u32,
}

impl Subgroups {
    pub fn supports(self, stage: VkFlags, lanes: u32) -> bool {
        self.stages & stage != 0 && (self.min..=self.max).contains(&lanes)
    }

    pub fn fixed(self, lanes: u32) -> bool {
        self.min == lanes && self.max == lanes && lanes != 0
    }

    pub fn required(self, stage: VkFlags, lanes: u32) -> Option<u32> {
        (self.control && self.supports(stage, lanes)).then_some(lanes)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TexelOffsets {
    pub bytes: u64,
    pub by_texel: bool,
}

pub struct DescriptorIndexing {
    pub texel_offsets: [TexelOffsets; 2],
    pub texel_buffers: bool,
    pub cells: bool,
    pub missing: Vec<&'static str>,
    pub limits: vk::PhysicalDeviceDescriptorIndexingProperties<'static>,
}

#[derive(Clone, Copy, Debug)]
pub struct UmFeatures {
    pub rect_list: u32,
    pub memory_wait: bool,
    pub gfx_version: u32,
    /// The driver answers `vkCmdSetQuadMaskPENGVIN`.
    pub quad_mask: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct UmCaps {
    pub abi: Option<u32>,
    pub features: Option<UmFeatures>,
    pub native_mix_f16: bool,
    pub timestamp: bool,
    pub give_pages: bool,
    pub bvh64: bool,
    pub low_half_structures: bool,
    pub smem_shadow_bit: u64,
    pub shader_module: u32,
}

impl UmCaps {
    pub const NONE: Self = Self {
        abi: None,
        features: None,
        native_mix_f16: false,
        timestamp: false,
        give_pages: false,
        bvh64: false,
        low_half_structures: false,
        smem_shadow_bit: 0,
        shader_module: 0,
    };

    pub fn read(answer: UnifiedMemoryFacts) -> Result<Self, VkError> {
        match answer {
            UnifiedMemoryFacts::NoCall => Ok(Self::NONE),
            UnifiedMemoryFacts::OtherAbi { driver } => Err(VkError::OtherDriver(format!(
                "the graphics driver is from another PengVIn version (unified-memory ABI {driver}, this build speaks {VK_UNIFIED_MEMORY_ABI_VERSION_PENGVIN}): \
                 a driver chosen in the settings has to be built again from this version's patches/mesa.patch"
            ))),
            UnifiedMemoryFacts::Facts(f) => Ok(Self {
                abi: Some(f.abiVersion),
                features: (f.rectList != 0).then_some(UmFeatures {
                    rect_list: f.rectList,
                    memory_wait: f.memoryWait != 0,
                    gfx_version: f.gfxVersion,
                    quad_mask: false,
                }),
                native_mix_f16: f.nativeMixF16 != 0,
                timestamp: f.timestamp != 0,
                give_pages: f.givePages != 0,
                bvh64: f.bvh64 != 0,
                low_half_structures: f.lowHalfStructures != 0,
                smem_shadow_bit: f.smemShadowBit,
                shader_module: f.shaderModule,
            }),
        }
    }

    pub fn line(&self, driver_id: u32) -> String {
        match self.abi {
            Some(abi) => format!(
                "unified memory caps: from vkGetUnifiedMemoryFactsPENGVIN abi {abi}: gfx {:#06x}, smem shadow {}, native mix f16 {}, timestamp {}, give pages {}, bvh64 {}, low half structures {}, shader modules v{}",
                self.features.map_or(0, |f| f.gfx_version),
                match self.smem_shadow_bit {
                    0 => "none".to_string(),
                    bit => format!("bit {}", bit.trailing_zeros()),
                },
                self.native_mix_f16,
                self.timestamp,
                self.give_pages,
                self.bvh64,
                self.low_half_structures,
                self.shader_module,
            ),
            None if driver_id == VK_DRIVER_ID_MESA_RADV => "unified memory caps: none: this RADV has no vkGetUnifiedMemoryFactsPENGVIN, \
                 so it is not built from this tree's patches/mesa.patch"
                .to_string(),
            None => "unified memory caps: none: the driver has no vkGetUnifiedMemoryFactsPENGVIN (a stock driver)".to_string(),
        }
    }
}

pub struct VkContext {
    pub lib: VulkanLibrary,
    pub instance: VkInstance,
    pub physical_device: VkPhysicalDevice,
    pub device: VkDevice,
    pub inst: VkInstanceFns,
    pub dev: VkDeviceFns,
    pub ngx: Option<super::ngx::Device>,

    pub api_version: u32,
    pub device_name: String,
    pub properties: VkPhysicalDeviceProperties,
    pub queue_families: Vec<VkQueueFamilyProperties>,
    retiler: once_cell::sync::OnceCell<super::GpuRetiler>,
    pub(super) device_uuid: [u8; 16],
    pub(super) pci_address: Option<[u32; 4]>,
    pub extensions: VkExtensions,
    pub hdr10_colorspace: bool,
    pub subgroups: Subgroups,
    pub vulkan_memory_model: bool,
    pub memory_properties: VkPhysicalDeviceMemoryProperties,
    pub format_support: super::image::FormatSupport,
    pub sparse_images: bool,
    pub driver_id: u32,
    pub storage_input_output16: bool,
    pub shader_rounding_mode_rtz_f16: bool,
    /// A shader may declare `RoundingModeRTE` and `SignedZeroInfNanPreserve` for 16-, 32- and 64-bit floats: it then
    /// rounds every float step to nearest even and keeps infinities, NaN and signed zeros (`hud/mod_layer.comp`).
    pub exact_floats: bool,
    pub f32_denormals: super::host::F32Denormals,
    pub max_mesh_lds: u32,
    pub mesh_grid_limits: bool,
    pub mesh_multi_draw: bool,
    pub max_task_lds: u32,
    pub descriptor_indexing: DescriptorIndexing,
    pub scratch_alignment: u64,
    pub host_query_reset: bool,
    pub pipeline_statistics_query: bool,
    pub(super) probe_clock: Option<&'static std::ffi::CStr>,
    pub storage_int16: bool,
    pub geometry_shader: bool,
    pub tessellation_shader: bool,
    pub task_shader: bool,
    pub shader_binary_uuid: [u8; 16],
    pub shader_binary_version: u32,
    pub shader_capacity: [u32; 4],
    pub sampler_filter_minmax: bool,
    pub filter_minmax_image_component_mapping: bool,

    queues: Vec<(VkQueue, VkQueueHandle)>,
    /// The graphics queue's, from the first time submissions may be cut ([`super::cuts`]).
    backlog: std::sync::OnceLock<Option<std::sync::Mutex<super::cuts::Backlog>>>,
    graphics_queue: VkQueueHandle,
    compute_queue: VkQueueHandle,
    transfer_queue: VkQueueHandle,
    lanes: Vec<VkQueueHandle>,
    kept_lane: Option<usize>,
    urgent_lane: Option<usize>,
    framegen_present: Option<VkQueueHandle>,
    framegen_acquire: Option<VkQueueHandle>,
    present_overlay: bool,
    pub shared_families: Vec<u32>,
    sparse_queue: Option<VkQueueHandle>,
    title_provider: Result<Provider, Refusal>,
    arena_facts: Option<ArenaFacts>,

    pipeline_cache: VkPipelineCache,
    descriptors: DescriptorExtractor,
    um_anchor: OnceLock<Result<VkDeviceMemory, VkError>>,
    um_caps: UmCaps,
    pub(super) portable: Portable,
    host: OnceLock<super::host::Host>,
}

// SAFETY: All non-thread-safe Vulkan handles (queues, descriptor sampler cache, um_anchor)
// are guarded by Mutex / OnceLock. Device/Instance handles are thread-safe per Vulkan spec.
unsafe impl Send for VkContext {}
unsafe impl Sync for VkContext {}

pub fn wait_gpu(timeout_ns: u64, why: &'static str, mut wait: impl FnMut(u64) -> VkResult) -> VkResult {
    let unbounded = timeout_ns == u64::MAX;
    let interval = if unbounded { 500_000_000 } else { timeout_ns };
    loop {
        let res = wait(interval);
        if res == VK_TIMEOUT && unbounded {
            continue;
        }
        if res == VK_ERROR_DEVICE_LOST {
            crate::console_side::report_failure(why, true);
        }
        return res;
    }
}

struct Pending(usize, unsafe extern "system" fn(usize, *const c_void));

impl Drop for Pending {
    fn drop(&mut self) {
        unsafe { (self.1)(self.0, std::ptr::null()) };
    }
}

fn async_reprojection_loaded() -> bool {
    unsafe extern "C" fn visit(info: *mut libc::dl_phdr_info, _: usize, _: *mut c_void) -> libc::c_int {
        let name = unsafe { (*info).dlpi_name };
        if name.is_null() {
            return 0;
        }
        let path = unsafe { CStr::from_ptr(name) }.to_bytes();
        i32::from(path.rsplit(|&b| b == b'/').next() == Some(b"libasync_reproj_layer.so"))
    }
    unsafe { libc::dl_iterate_phdr(Some(visit), std::ptr::null_mut()) != 0 }
}

fn driver_version(id: vk::DriverId, version: u32) -> (&'static str, String) {
    match id {
        vk::DriverId::NVIDIA_PROPRIETARY => ("nvidia", format!(
            "{}.{}.{}.{}",
            version >> 22,
            (version >> 14) & 255,
            (version >> 6) & 255,
            version & 63,
        )),
        vk::DriverId::MESA_NVK | vk::DriverId::MESA_RADV => {
            let name = if id == vk::DriverId::MESA_NVK { "nvk" } else { "radv" };
            let major = vk::api_version_major(version);
            let minor = vk::api_version_minor(version);
            let patch = vk::api_version_patch(version);
            (name, format!("{major}.{minor}.{patch}"))
        }
        _ => ("vulkan", version.to_string()),
    }
}

fn is_vulkan_loader_or_icd(base: &str) -> bool {
    base.starts_with("libvulkan.so")
        || base.starts_with("libvulkan_")
        || base.starts_with("amdvlk")
        || base.starts_with("libGLX_nvidia.so")
        || base.starts_with("libEGL_nvidia.so")
        || base.starts_with("libnvidia-glcore.so")
}

fn is_benign_vulkan_layer(base: &str) -> bool {
    base.starts_with("libVkLayer_MESA_device_select")
        || base.starts_with("libVkLayer_FROG_gamescope_wsi")
        || base.starts_with("libVkLayer_nvxrt")
        || base.starts_with("libVkLayer_MESA_anti_lag")
        || base.starts_with("libVkLayer_khronos_validation")
        || base.starts_with("libVkLayer_khronos_synchronization")
        || base.starts_with("libasync_reproj_layer")
        || base.contains("fossilize")
}

fn is_known_overlay_layer_name(base: &str) -> bool {
    let lower = base.to_ascii_lowercase();
    lower.contains("mangohud")
        || lower.contains("steamoverlay")
        || lower.contains("vkbasalt")
        || lower.contains("vkcapture")
        || lower.contains("reshade")
        || lower.contains("goverlay")
        || lower.contains("lsfgvk")
        || lower.contains("vklayer")
}

fn present_dso_is_overlay(base: &str) -> bool {
    !base.is_empty() && !is_vulkan_loader_or_icd(base) && !is_benign_vulkan_layer(base)
}

fn loaded_dso_is_overlay(base: &str, exports_vk_layer_negotiate: bool) -> bool {
    if !present_dso_is_overlay(base) {
        return false;
    }
    exports_vk_layer_negotiate || is_known_overlay_layer_name(base)
}

/// Detects whether a Vulkan graphics overlay or unknown present-intercepting layer is loaded in
/// this process (e.g. MangoHud, Steam overlay, OBS vkcapture, vkBasalt, Mesa overlay).
fn detect_present_overlay(present_fn: Option<PFN_vkQueuePresentKHR>) -> Option<String> {
    if let Some(f) = present_fn {
        let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
        if unsafe { libc::dladdr(f as *const c_void, &mut info) } != 0 && !info.dli_fname.is_null() {
            let path = unsafe { CStr::from_ptr(info.dli_fname) }.to_string_lossy();
            let base = path.rsplit('/').next().unwrap_or(&path);
            if present_dso_is_overlay(base) {
                return Some(base.to_owned());
            }
        }
    }
    unsafe extern "C" fn collect(info: *mut libc::dl_phdr_info, _: usize, data: *mut c_void) -> libc::c_int {
        let name = unsafe { (*info).dlpi_name };
        if !name.is_null() && unsafe { *name } != 0 {
            let paths = unsafe { &mut *data.cast::<Vec<std::ffi::CString>>() };
            paths.push(unsafe { CStr::from_ptr(name) }.to_owned());
        }
        0
    }
    let mut paths: Vec<std::ffi::CString> = Vec::new();
    unsafe { libc::dl_iterate_phdr(Some(collect), (&raw mut paths).cast()) };
    for path in paths {
        let text = path.to_string_lossy();
        let base = text.rsplit('/').next().unwrap_or(&text);
        if !present_dso_is_overlay(base) {
            continue;
        }
        let exports_negotiate = unsafe {
            let handle = libc::dlopen(path.as_ptr(), libc::RTLD_LAZY | libc::RTLD_NOLOAD);
            if handle.is_null() {
                false
            } else {
                let found = !libc::dlsym(handle, c"vkNegotiateLoaderLayerInterfaceVersion".as_ptr()).is_null();
                libc::dlclose(handle);
                found
            }
        };
        if loaded_dso_is_overlay(base, exports_negotiate) {
            return Some(base.to_owned());
        }
    }
    None
}

struct Physical {
    device: VkPhysicalDevice,
    props: VkPhysicalDeviceProperties,
    memory: VkPhysicalDeviceMemoryProperties,
}

impl Physical {
    fn preference(&self) -> u64 {
        super::host::Host::preference(&self.props, &self.memory)
    }

    fn adapter(&self) -> Option<Adapter> {
        let p = &self.props;
        matches!(p.device_type, ash::vk::PhysicalDeviceType::DISCRETE_GPU | ash::vk::PhysicalDeviceType::INTEGRATED_GPU).then(|| Adapter {
            vendor: p.vendor_id,
            device: p.device_id,
            name: device_name(p),
            integrated: p.device_type == ash::vk::PhysicalDeviceType::INTEGRATED_GPU,
            local_vram_mib: super::host::Host::local_vram_mib(&self.memory),
            preference: self.preference(),
        })
    }
}

pub struct Selection {
    ngx: Option<super::ngx::Discovery>,
    instance: Pending,
    card: Physical,
    lib: VulkanLibrary,
    inst: VkInstanceFns,
    requested_api: u32,
    has_surface: bool,
    hdr_requested: bool,
    hdr10_colorspace: bool,
    surface_capabilities2: bool,
}

static GLOBAL: OnceLock<Result<VkContext, VkError>> = OnceLock::new();

impl Selection {
    pub fn adapter(&self) -> Option<Adapter> {
        self.card.adapter()
    }

    pub fn activate(self) {
        GLOBAL.get_or_init(|| VkContext::open(self, crate::settings::settings().portable));
    }
}

pub struct PipelineLayout<'ctx> {
    pub ctx: &'ctx VkContext,
    pub raw: VkPipelineLayout,
    owned_set: Option<VkDescriptorSetLayout>,
}

pub(super) struct PushLayout {
    layout: PipelineLayout<'static>,
    push: PFN_vkCmdPushDescriptorSetKHR,
}

impl std::ops::Deref for PushLayout {
    type Target = PipelineLayout<'static>;

    fn deref(&self) -> &Self::Target {
        &self.layout
    }
}

impl PushLayout {
    pub(super) unsafe fn write(&self, cmd: VkCommandBuffer, point: u32, writes: &[VkWriteDescriptorSet]) {
        unsafe { (self.push)(cmd, point, self.raw, 0, writes.len() as u32, writes.as_ptr()) };
    }
}

pub(super) struct Sampler<'a> {
    ctx: &'a VkContext,
    pub raw: VkSampler,
}

impl Drop for Sampler<'_> {
    fn drop(&mut self) {
        unsafe { (self.ctx.dev.destroy_sampler)(self.ctx.device, self.raw, std::ptr::null()) };
    }
}

pub(super) struct ShaderModule<'a> {
    ctx: &'a VkContext,
    pub raw: VkShaderModule,
}

impl Drop for ShaderModule<'_> {
    fn drop(&mut self) {
        unsafe { (self.ctx.dev.destroy_shader_module)(self.ctx.device, self.raw, std::ptr::null()) };
    }
}

impl Drop for PipelineLayout<'_> {
    fn drop(&mut self) {
        let ctx = self.ctx;
        unsafe {
            (ctx.dev.destroy_pipeline_layout)(ctx.device, self.raw, std::ptr::null());
            if let Some(set) = self.owned_set {
                (ctx.dev.destroy_descriptor_set_layout)(ctx.device, set, std::ptr::null());
            }
        }
    }
}

impl VkContext {
    pub fn memory_barrier(&self, cmd: VkCommandBuffer) {
        unsafe {
            self.order(
                cmd,
                (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT),
                (
                    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                    VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                ),
            )
        }
    }

    pub(super) fn push_layout(
        &'static self,
        bindings: &[VkDescriptorSetLayoutBinding],
        ranges: &[VkPushConstantRange],
    ) -> Result<PushLayout, VkError> {
        let push = self.dev.cmd_push_descriptor_set_khr.filter(|_| self.extensions.push_descriptor)
            .ok_or_else(|| VkError::Unsupported("VK_KHR_push_descriptor".into()))?;
        let info = VkDescriptorSetLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
            bindingCount: bindings.len() as u32,
            pBindings: bindings.as_ptr(),
        };
        let mut set = VK_NULL_HANDLE;
        VkError::check("vkCreateDescriptorSetLayout", unsafe {
            (self.dev.create_descriptor_set_layout)(self.device, &info, std::ptr::null(), &mut set)
        })?;
        match self.pipeline_layout(&[set], ranges) {
            Ok(mut layout) => {
                layout.owned_set = Some(set);
                Ok(PushLayout { layout, push })
            }
            Err(error) => {
                unsafe { (self.dev.destroy_descriptor_set_layout)(self.device, set, std::ptr::null()) };
                Err(error)
            }
        }
    }

    pub fn pipeline_layout(
        &self,
        sets: &[VkDescriptorSetLayout],
        ranges: &[VkPushConstantRange],
    ) -> Result<PipelineLayout<'_>, VkError> {
        let info = VkPipelineLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            setLayoutCount: sets.len() as u32,
            pSetLayouts: sets.as_ptr(),
            pushConstantRangeCount: ranges.len() as u32,
            pPushConstantRanges: ranges.as_ptr(),
        };
        let mut raw = VK_NULL_HANDLE;
        VkError::check("vkCreatePipelineLayout", unsafe {
            (self.dev.create_pipeline_layout)(self.device, &info, std::ptr::null(), &mut raw)
        })?;
        Ok(PipelineLayout { ctx: self, raw, owned_set: None })
    }
}

#[derive(Debug, PartialEq)]
struct DeviceAttempt<'a> {
    names: Vec<&'a CStr>,
    sr: bool,
    fg: bool,
}

// NGX can require either or both NVX extensions. Never retry a set that already failed.
fn device_attempts(sr: Vec<&CStr>, fg: bool) -> Vec<DeviceAttempt<'_>> {
    let mut attempts: Vec<DeviceAttempt<'_>> = Vec::new();
    for (keep_sr, keep_fg) in [(true, fg), (true, false), (false, fg), (false, false)] {
        let mut names = if keep_sr { sr.clone() } else { Vec::new() };
        if keep_fg {
            for name in super::dlssg::EXTENSIONS {
                if !names.contains(&name) {
                    names.push(name);
                }
            }
        }
        if !attempts.iter().any(|a| a.names.len() == names.len() && names.iter().all(|n| a.names.contains(n))) {
            attempts.push(DeviceAttempt { names, sr: keep_sr, fg: keep_fg });
        }
    }
    attempts
}

impl VkContext {
    pub fn retiler(&'static self) -> Result<&'static super::GpuRetiler, VkError> {
        self.retiler.get_or_try_init(|| super::GpuRetiler::new(self))
    }

    pub fn global() -> Result<&'static VkContext, VkError> {
        GLOBAL.get_or_init(Self::create).as_ref().map_err(Clone::clone)
    }

    pub(super) fn opened() -> Option<&'static VkContext> {
        GLOBAL.get()?.as_ref().ok()
    }

    pub(super) fn is_global(&self) -> bool {
        matches!(GLOBAL.get(), Some(Ok(ctx)) if std::ptr::eq(ctx, self))
    }

    pub fn select() -> Result<Selection, VkError> {
        let lib = VulkanLibrary::load().map_err(VkError::Loader)?;

        let mut instance_api = VK_API_VERSION_1_3;
        if let Some(enum_ver) = unsafe {
            lib.load_instance_fn::<PFN_vkEnumerateInstanceVersion>(0, c"vkEnumerateInstanceVersion")
        } {
            let mut v = 0u32;
            if unsafe { enum_ver(&mut v) } == VK_SUCCESS {
                instance_api = v;
            }
        }
        if instance_api < VK_API_VERSION_1_3 {
            return Err(VkError::Unsupported(format!(
                "Vulkan 1.3+ required, loader reports {}.{}.{}",
                (instance_api >> 22) & 0x7f,
                (instance_api >> 12) & 0x3ff,
                instance_api & 0xfff
            )));
        }
        let requested_api = if instance_api >= VK_API_VERSION_1_4 {
            VK_API_VERSION_1_4
        } else {
            VK_API_VERSION_1_3
        };

        let avail_inst_exts = enumerate_instance_extensions(&lib)?;
        let mut enabled_inst_exts: Vec<*const c_char> = Vec::new();
        let has_surface = avail_inst_exts.contains_key("VK_KHR_surface");
        let hdr_requested = crate::settings::settings().hdr.on;
        let hdr10_colorspace =
            hdr_requested && avail_inst_exts.contains_key("VK_EXT_swapchain_colorspace");
        if has_surface {
            enabled_inst_exts.push(c"VK_KHR_surface".as_ptr());
        }
        if hdr10_colorspace {
            enabled_inst_exts.push(c"VK_EXT_swapchain_colorspace".as_ptr());
        }
        if has_surface && avail_inst_exts.contains_key("VK_KHR_xcb_surface") {
            enabled_inst_exts.push(c"VK_KHR_xcb_surface".as_ptr());
        }
        let surface_capabilities2 = has_surface && avail_inst_exts.contains_key("VK_KHR_get_surface_capabilities2");
        if surface_capabilities2 {
            enabled_inst_exts.push(c"VK_KHR_get_surface_capabilities2".as_ptr());
        }
        if has_surface && avail_inst_exts.contains_key("VK_KHR_wayland_surface") {
            enabled_inst_exts.push(c"VK_KHR_wayland_surface".as_ptr());
        }
        if avail_inst_exts.contains_key("VK_EXT_debug_utils") {
            enabled_inst_exts.push(c"VK_EXT_debug_utils".as_ptr());
        }

        let base_instance_count = enabled_inst_exts.len();
        let mut ngx = super::ngx::Discovery::instance(&avail_inst_exts, &mut enabled_inst_exts);
        let create_instance: PFN_vkCreateInstance = unsafe {
            lib.load_instance_fn(0, c"vkCreateInstance")
                .ok_or_else(|| VkError::Loader("missing vkCreateInstance".into()))?
        };

        let app_info = VkApplicationInfo {
            sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pNext: std::ptr::null(),
            pApplicationName: c"PengVIn".as_ptr(),
            applicationVersion: 1,
            pEngineName: c"pengvin-gpu".as_ptr(),
            engineVersion: 1,
            apiVersion: requested_api,
        };
        let dlssg_layer = super::dlssg::instance_layer(&lib).map(CStr::as_ptr);
        let mut inst_info = VkInstanceCreateInfo {
            sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            pApplicationInfo: &app_info,
            enabledLayerCount: u32::from(dlssg_layer.is_some()),
            ppEnabledLayerNames: dlssg_layer.as_ref().map_or(std::ptr::null(), |l| l as *const *const c_char),
            enabledExtensionCount: enabled_inst_exts.len() as u32,
            ppEnabledExtensionNames: enabled_inst_exts.as_ptr(),
        };
        let mut instance: VkInstance = 0;
        let mut res = unsafe { create_instance(&inst_info, std::ptr::null(), &mut instance) };
        if res != VK_SUCCESS && enabled_inst_exts.len() > base_instance_count {
            tracing::warn!(res, "Retrying vkCreateInstance without NGX");
            inst_info.enabledExtensionCount = base_instance_count as u32;
            instance = 0;
            res = unsafe { create_instance(&inst_info, std::ptr::null(), &mut instance) };
            ngx = None;
        }
        if dlssg_layer.is_some() && (res != VK_SUCCESS || async_reprojection_loaded()) {
            if res == VK_SUCCESS {
                drop(instance_fns(&lib, instance)?);
                super::dlssg::nv_unavailable("the asynchronous reprojection layer cannot present through nvxrt");
            } else {
                super::dlssg::nv_unavailable(&format!("vkCreateInstance with nvxrt failed ({res})"));
            }
            inst_info.enabledLayerCount = 0;
            inst_info.ppEnabledLayerNames = std::ptr::null();
            instance = 0;
            res = unsafe { create_instance(&inst_info, std::ptr::null(), &mut instance) };
        }
        VkError::check("vkCreateInstance", res)?;

        let (instance, inst) = instance_fns(&lib, instance)?;
        let wanted = crate::settings::settings().card;
        let card = physical_devices(instance.0, &inst)?.into_iter().find(|p| {
            wanted.is_none_or(|want| (want.vendor, want.device) == (p.props.vendor_id, p.props.device_id))
        }).ok_or_else(|| VkError::Unsupported("no Vulkan 1.3+ physical device available".into()))?;
        Ok(Selection {
            ngx,
            lib,
            inst,
            instance,
            card,
            requested_api,
            has_surface,
            hdr_requested,
            hdr10_colorspace,
            surface_capabilities2,
        })
    }

    fn shader_capacity(
        props: &VkPhysicalDeviceProperties,
        memory: &VkPhysicalDeviceMemoryProperties,
        sm: &vk::PhysicalDeviceShaderSMBuiltinsPropertiesNV<'_>,
    ) -> [u32; 4] {
        [
            sm.shader_sm_count,
            sm.shader_warps_per_sm,
            props.limits.max_compute_shared_memory_size,
            (super::host::Host::local_vram_mib(memory) >> 10) as u32,
        ]
    }

    pub fn shader_identity() -> Result<(u32, u32, [u8; 16], u32, [u32; 4]), VkError> {
        let selected = Self::select()?;
        let mut binary = vk::PhysicalDeviceShaderObjectPropertiesEXT::default();
        let mut sm = vk::PhysicalDeviceShaderSMBuiltinsPropertiesNV::default();
        if selected.card.props.vendor_id == pengvin_core::gpu::NVIDIA
            && extensions("vkEnumerateDeviceExtensionProperties", |count, out| unsafe {
                (selected.inst.enumerate_device_extension_properties)(selected.card.device, std::ptr::null(), count, out)
            })?.contains_key("VK_NV_shader_sm_builtins")
        {
            binary.p_next = (&raw mut sm).cast();
        }
        let mut info = VkPhysicalDeviceProperties2 {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            pNext: (&raw mut binary).cast(),
            properties: selected.card.props,
        };
        unsafe {
            (selected.inst.get_physical_device_properties2)(selected.card.device, &mut info);
        }
        Ok((
            info.properties.vendor_id,
            info.properties.device_id,
            binary.shader_binary_uuid,
            binary.shader_binary_version,
            Self::shader_capacity(&info.properties, &selected.card.memory, &sm),
        ))
    }

    pub fn create() -> Result<Self, VkError> {
        Self::open(Self::select()?, crate::settings::settings().portable)
    }

    pub fn open(selected: Selection, portable: Portable) -> Result<Self, VkError> {
        let Selection {
            ngx,
            lib,
            inst,
            instance: pending_instance,
            card,
            requested_api,
            has_surface,
            hdr_requested,
            hdr10_colorspace,
            surface_capabilities2,
        } = selected;
        let Physical { device: physical_device, props, memory: memory_properties } = card;
        let instance = pending_instance.0;
        let device_name = device_name(&props);
        let api_version = props.api_version.min(requested_api);
        super::report_physical_device(props.vendor_id, props.device_id, &device_name);
        crate::footprint::memory_types(&memory_properties);

        let avail_dev_exts = extensions("vkEnumerateDeviceExtensionProperties", |count, out| unsafe {
            (inst.enumerate_device_extension_properties)(physical_device, std::ptr::null(), count, out)
        })?;

        let want_as = avail_dev_exts.contains_key("VK_KHR_acceleration_structure")
            && avail_dev_exts.contains_key("VK_KHR_deferred_host_operations");
        let want_rq = want_as && avail_dev_exts.contains_key("VK_KHR_ray_query");
        let want_pos_fetch =
            want_as && avail_dev_exts.contains_key("VK_KHR_ray_tracing_position_fetch");

        let has_pci_bus_info = avail_dev_exts.contains_key("VK_EXT_pci_bus_info");
        let nvidia = props.vendor_id == pengvin_core::gpu::NVIDIA;
        let mut next_ptr: *mut c_void = std::ptr::null_mut();
        macro_rules! query {
            ($slot:ident, $value:expr $(, $when:expr)?) => {
                let mut $slot = $value;
                $(if $when)? {
                    $slot.p_next = next_ptr;
                    next_ptr = (&raw mut $slot).cast();
                }
            };
        }
        let heap_exts = nvidia && super::heap::DESCRIPTOR_HEAP.on()
            && super::heap::EXTENSIONS.iter().all(|name| avail_dev_exts.contains_key(name.to_str().unwrap_or_default()));
        let generated = nvidia && !heap_exts && !super::generated::PLAIN_INDIRECT.on()
            && avail_dev_exts.contains_key("VK_EXT_device_generated_commands");
        query!(generated_props, super::generated::Properties::new(), generated);
        query!(maintenance4, vk::PhysicalDeviceMaintenance4Properties::default());
        query!(pci_props, vk::PhysicalDevicePCIBusInfoPropertiesEXT::default(), has_pci_bus_info);
        query!(minmax_props, vk::PhysicalDeviceSamplerFilterMinmaxProperties::default());
        query!(as_props, vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default(), want_as);
        query!(align_props, VkPhysicalDeviceImageAlignmentControlPropertiesMESA {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ALIGNMENT_CONTROL_PROPERTIES_MESA,
            p_next: std::ptr::null_mut(),
            supportedImageAlignmentMask: 0,
        }, avail_dev_exts.contains_key("VK_MESA_image_alignment_control"));
        query!(desc_buf_props, vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default(), avail_dev_exts.contains_key("VK_EXT_descriptor_buffer"));
        query!(float_controls_props, vk::PhysicalDeviceFloatControlsProperties::default());
        query!(mesh_shader_props, vk::PhysicalDeviceMeshShaderPropertiesEXT::default(), avail_dev_exts.contains_key("VK_EXT_mesh_shader"));
        query!(shader_object_props, vk::PhysicalDeviceShaderObjectPropertiesEXT::default(), avail_dev_exts.contains_key("VK_EXT_shader_object"));
        query!(device_id, vk::PhysicalDeviceIDProperties::default());
        query!(driver_props, vk::PhysicalDeviceDriverProperties::default());
        query!(indexing_props, vk::PhysicalDeviceDescriptorIndexingProperties::default());
        query!(texel_props, vk::PhysicalDeviceTexelBufferAlignmentProperties::default(), nvidia);
        query!(subgroup, vk::PhysicalDeviceSubgroupProperties::default(), nvidia);
        query!(subgroup_size_props, vk::PhysicalDeviceSubgroupSizeControlProperties::default());
        let trail = super::warps::asked();
        let sm_properties = avail_dev_exts.contains_key("VK_NV_shader_sm_builtins");
        let warp_ids = trail && sm_properties;
        query!(sm_props, vk::PhysicalDeviceShaderSMBuiltinsPropertiesNV::default(), sm_properties);
        let mut props2 = VkPhysicalDeviceProperties2 {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            pNext: next_ptr,
            properties: props,
        };
        unsafe { (inst.get_physical_device_properties2)(physical_device, &mut props2) };
        let driver_id = driver_props.driver_id.as_raw() as u32;
        let want_rt_cull = want_rq
            && (driver_id == VK_DRIVER_ID_MESA_NVK
                || avail_dev_exts.contains_key("VK_KHR_pipeline_library")
                    && avail_dev_exts.contains_key("VK_KHR_ray_tracing_pipeline"));
        let (driver_name, version) = driver_version(driver_props.driver_id, props.driver_version);
        if let Some(observe) = super::OPENED.get()
            && let Some(adapter) = card.adapter()
        {
            observe(&adapter, format!("{driver_name} {version}"));
        }
        let pci_address = has_pci_bus_info.then_some([pci_props.pci_domain, pci_props.pci_bus, pci_props.pci_device, pci_props.pci_function]);
        next_ptr = std::ptr::null_mut();
        query!(mutable, vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default(),
            crate::upscaler::xess_offered() && avail_dev_exts.contains_key("VK_EXT_mutable_descriptor_type"));
        query!(q_mem_priority, vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default(),
            avail_dev_exts.contains_key("VK_EXT_memory_priority"));
        query!(q_addr_cmds, VkExtensionFeatures::new(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_ADDRESS_COMMANDS_FEATURES_KHR),
            avail_dev_exts.contains_key("VK_KHR_device_address_commands"));
        query!(q_cond, vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default(),
            avail_dev_exts.contains_key("VK_EXT_conditional_rendering"));
        query!(q_unified, VkExtensionFeatures::new(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFIED_IMAGE_LAYOUTS_FEATURES_KHR),
            avail_dev_exts.contains_key("VK_KHR_unified_image_layouts"));
        query!(q_placed, vk::PhysicalDeviceMapMemoryPlacedFeaturesEXT::default(),
            avail_dev_exts.contains_key("VK_EXT_map_memory_placed"));
        query!(q_min_lod, vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default(),
            avail_dev_exts.contains_key("VK_EXT_image_view_min_lod"));
        query!(q_align, VkExtensionFeatures::new(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ALIGNMENT_CONTROL_FEATURES_MESA),
            avail_dev_exts.contains_key("VK_MESA_image_alignment_control"));
        query!(q_bary, vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default(),
            avail_dev_exts.contains_key("VK_KHR_fragment_shader_barycentric"));
        let pixel_ops = VK_SUBGROUP_FEATURE_BASIC_BIT
            | VK_SUBGROUP_FEATURE_VOTE_BIT
            | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT
            | VK_SUBGROUP_FEATURE_BALLOT_BIT
            | VK_SUBGROUP_FEATURE_SHUFFLE_BIT
            | VK_SUBGROUP_FEATURE_QUAD_BIT;
        let quad = super::host::driver_quad_control(driver_id);
        let pixel_packets = nvidia
            && quad.fragment_quad_derivatives
            && subgroup.subgroup_size == 32
            && subgroup_size_props.min_subgroup_size == 32
            && subgroup_size_props.max_subgroup_size == 32
            && subgroup.supported_stages.as_raw() & VK_SHADER_STAGE_FRAGMENT_BIT != 0
            && subgroup.supported_operations.as_raw() & pixel_ops == pixel_ops;
        let rdna3_mesh = quad.mesh_multi_draw
            && (MenuFacts::rdna3(props.vendor_id, props.device_id)
                || props.vendor_id == pengvin_core::gpu::AMD && MenuFacts::discrete_rdna2(props.device_id));
        let quad_exts = (pixel_packets || rdna3_mesh)
            && avail_dev_exts.contains_key("VK_KHR_shader_quad_control")
            && avail_dev_exts.contains_key("VK_KHR_shader_maximal_reconvergence");
        query!(q_quad, vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default(), quad_exts);
        query!(q_reconverge, vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default(), quad_exts);
        query!(q_derivatives, VkExtensionFeatures::new(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR),
            avail_dev_exts.contains_key("VK_KHR_compute_shader_derivatives"));
        let dlss = crate::settings::settings().dlss == crate::settings::Dlss::M;
        query!(q_dot2, VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE,
            ..Default::default()
        }, (dlss || crate::upscaler::fp8_wanted()) && avail_dev_exts.contains_key("VK_VALVE_shader_mixed_float_dot_product"));
        let has_matrix = avail_dev_exts.contains_key("VK_KHR_cooperative_matrix");
        let neural = super::dlssnr::configured() && neural::candidate(&props, driver_id, &avail_dev_exts);
        let robustness = avail_dev_exts.contains_key("VK_EXT_pipeline_robustness");
        query!(q_workgroup, vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR::default(), neural);
        query!(q_robustness, vk::PhysicalDevicePipelineRobustnessFeaturesEXT::default(),
            neural && (robustness || api_version >= VK_API_VERSION_1_4));
        query!(q_binary, VkExtensionFeatures::new(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR),
            neural && super::dlssnr::needs_pipeline_binary() && avail_dev_exts.contains_key("VK_KHR_pipeline_binary"));
        // Enabling float8 for the presenter must not change the upscaler's network selection.
        let float8 = has_matrix && avail_dev_exts.contains_key("VK_EXT_shader_float8");
        let fp8_exts = float8 && crate::upscaler::fp8_wanted();
        let request_float8 = fp8_exts || (float8 && neural);
        // RDNA 3 has no FP8: when RADV lists it, it is emulated.
        let fp8_emulated = fp8_exts
            && MenuFacts::resolve(props.vendor_id, props.device_id, "").rdna == super::host::Rdna::Rdna3;
        let warp_matrix = nvidia && driver_id == VK_DRIVER_ID_MESA_NVK
            && subgroup.subgroup_size == 32
            && subgroup_size_props.min_subgroup_size == 32
            && subgroup_size_props.max_subgroup_size == 32
            && subgroup.supported_stages.as_raw() & VK_SHADER_STAGE_COMPUTE_BIT != 0
            && subgroup.supported_operations.as_raw() & VK_SUBGROUP_FEATURE_SHUFFLE_BIT != 0;
        let wave_matrix = driver_id == VK_DRIVER_ID_MESA_RADV
            && props.driver_version == vk_make_api_version(0, 26, 3, 1)
            && MenuFacts::discrete_rdna3(props.vendor_id, props.device_id);
        let fsr_matrix = has_matrix && (wave_matrix || warp_matrix)
            && fsr_int8_matrix(&lib, instance, physical_device, warp_matrix);
        let coop_ext = fsr_matrix || request_float8 || (dlss && has_matrix);
        query!(q_coop, vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default(), coop_ext);
        query!(q_float8, VkExtensionFeatures::new(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT),
            request_float8);
        query!(q_as, vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default(), want_as);
        query!(q_rq, vk::PhysicalDeviceRayQueryFeaturesKHR::default(), want_rq);
        query!(q_pos_fetch, vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR::default(), want_pos_fetch);
        query!(q_rt_pipe, vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default(), want_rt_cull);
        query!(q_module_id, vk::PhysicalDeviceShaderModuleIdentifierFeaturesEXT::default(),
            avail_dev_exts.contains_key("VK_EXT_shader_module_identifier"));
        query!(q_clock, vk::PhysicalDeviceShaderClockFeaturesKHR::default(),
            avail_dev_exts.contains_key("VK_KHR_shader_clock"));
        let present_wait_exts = avail_dev_exts.contains_key("VK_KHR_swapchain")
            && avail_dev_exts.contains_key("VK_KHR_present_id")
            && avail_dev_exts.contains_key("VK_KHR_present_wait");
        query!(q_present_id, vk::PhysicalDevicePresentIdFeaturesKHR::default(), present_wait_exts);
        query!(q_present_wait, vk::PhysicalDevicePresentWaitFeaturesKHR::default(), present_wait_exts);
        let time_domains = [
            (
                "VK_KHR_calibrated_timestamps",
                c"VK_KHR_calibrated_timestamps",
                c"vkGetPhysicalDeviceCalibrateableTimeDomainsKHR",
            ),
            (
                "VK_EXT_calibrated_timestamps",
                c"VK_EXT_calibrated_timestamps",
                c"vkGetPhysicalDeviceCalibrateableTimeDomainsEXT",
            ),
        ]
        .into_iter()
        .find_map(|(extension, name, query)| {
            if !avail_dev_exts.contains_key(extension) {
                return None;
            }
            let domains = time_domains_of(&lib, instance, physical_device, query)?;
            domains.contains(&VK_TIME_DOMAIN_DEVICE_KHR).then_some((name, domains))
        });
        let calibrated_timestamps = time_domains.as_ref().map(|&(name, _)| name);
        let probe_clock = time_domains.and_then(|(name, domains)| probe_clock_for(name, &domains));
        let present_timing_exts = present_wait_exts
            && surface_capabilities2
            && avail_dev_exts.contains_key("VK_KHR_present_id2")
            && calibrated_timestamps == Some(c"VK_KHR_calibrated_timestamps")
            && avail_dev_exts.contains_key("VK_EXT_present_timing");
        query!(q_present_id2, VkExtensionFeatures::new(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR),
            present_timing_exts);
        query!(q_present_timing, VkPhysicalDevicePresentTimingFeaturesEXT {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT,
            ..Default::default()
        }, present_timing_exts);
        let zero_memory_ext = avail_dev_exts.contains_key("VK_EXT_zero_initialize_device_memory");
        query!(q_zero_memory, VkExtensionFeatures::new(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_DEVICE_MEMORY_FEATURES_EXT),
            zero_memory_ext);
        let anti_lag_exts = avail_dev_exts.contains_key("VK_AMD_anti_lag");
        query!(q_anti_lag, VkExtensionFeatures::new(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ANTI_LAG_FEATURES_AMD),
            anti_lag_exts);
        query!(q_vrs, vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::default(),
            avail_dev_exts.contains_key("VK_KHR_fragment_shading_rate"));
        query!(q_maint8, VkExtensionFeatures::new(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_8_FEATURES_KHR),
            avail_dev_exts.contains_key("VK_KHR_maintenance8"));
        query!(q_fault, vk::PhysicalDeviceFaultFeaturesEXT::default(),
            avail_dev_exts.contains_key("VK_EXT_device_fault"));
        query!(q_sm, vk::PhysicalDeviceShaderSMBuiltinsFeaturesNV::default(), warp_ids);
        query!(q_diagnostics, vk::PhysicalDeviceDiagnosticsConfigFeaturesNV::default(),
            trail && avail_dev_exts.contains_key("VK_NV_device_diagnostics_config"));
        query!(q_generated, VkExtensionFeatures::new(1_000_572_000), generated);
        query!(q_heap, VkExtensionFeatures::new(super::heap::HEAP_FEATURES), heap_exts);
        query!(q_bank, VkExtensionFeatures::new(super::heap::BANK_FEATURES), heap_exts);
        query!(q_maint5, vk::PhysicalDeviceMaintenance5FeaturesKHR::default(),
            avail_dev_exts.contains_key("VK_KHR_maintenance5"));
        query!(q_mesh, vk::PhysicalDeviceMeshShaderFeaturesEXT::default(),
            avail_dev_exts.contains_key("VK_EXT_mesh_shader"));
        query!(q_shader_obj, vk::PhysicalDeviceShaderObjectFeaturesEXT::default(),
            avail_dev_exts.contains_key("VK_EXT_shader_object"));
        query!(q_depth_clip, vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default(),
            avail_dev_exts.contains_key("VK_EXT_depth_clip_enable"));
        query!(q_eds3, vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default(),
            avail_dev_exts.contains_key("VK_EXT_extended_dynamic_state3"));
        query!(q_desc_buf, vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default(),
            avail_dev_exts.contains_key("VK_EXT_descriptor_buffer"));
        query!(q_vk13, vk::PhysicalDeviceVulkan13Features::default());
        query!(q_vk12, vk::PhysicalDeviceVulkan12Features::default());
        query!(q_vk11, vk::PhysicalDeviceVulkan11Features::default());

        let mut q_features2 = VkPhysicalDeviceFeatures2 {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            pNext: next_ptr,
            features: VkPhysicalDeviceFeatures::default(),
        };
        unsafe { (inst.get_physical_device_features2)(physical_device, &mut q_features2) };

        if let Some(feat_name) = missing_feature(&q_vk13, &q_vk12, &q_features2.features) {
            return Err(VkError::Unsupported(format!(
                "{device_name}: no `{feat_name}`, a feature the backend does not open without"
            )));
        }

        if let Some((feat_name, ext_name)) = missing_draw_feature(&q_shader_obj, &q_depth_clip) {
            return Err(VkError::Unsupported(format!(
                "{device_name}: no `{feat_name}` ({ext_name}), a feature a draw with no pipeline \
                 bound needs"
            )));
        }

        macro_rules! select {
            ($ty:ty, $available:expr, $($field:ident),+ $(,)?) => {{
                let mut enabled = <$ty>::default();
                $(enabled.$field = $available.$field;)+
                enabled
            }};
        }
        let mut en_features = select!(VkPhysicalDeviceFeatures, q_features2.features,
            robust_buffer_access, full_draw_index_uint32, image_cube_array, independent_blend,
            geometry_shader, tessellation_shader, sample_rate_shading, dual_src_blend, logic_op,
            multi_draw_indirect, draw_indirect_first_instance, depth_clamp, depth_bias_clamp,
            fill_mode_non_solid, depth_bounds, wide_lines, multi_viewport, sampler_anisotropy,
            texture_compression_bc, occlusion_query_precise, pipeline_statistics_query,
            vertex_pipeline_stores_and_atomics, fragment_stores_and_atomics,
            shader_image_gather_extended, shader_storage_image_extended_formats,
            shader_storage_image_multisample, shader_storage_image_read_without_format,
            shader_storage_image_write_without_format, shader_uniform_buffer_array_dynamic_indexing,
            shader_sampled_image_array_dynamic_indexing, shader_storage_buffer_array_dynamic_indexing,
            shader_storage_image_array_dynamic_indexing, shader_clip_distance, shader_cull_distance,
            shader_float64, shader_int64, shader_int16, shader_resource_min_lod,
        );
        let driver_maps_title_memory =
            super::host::driver_maps_title_memory(driver_id, &memory_properties);
        let arena_wanted = !driver_maps_title_memory
            && q_features2.features.sparse_binding != 0
            && q_features2.features.sparse_residency_buffer != 0
            && q_features2.features.sparse_residency_aliased != 0;
        if arena_wanted {
            en_features.sparse_binding = VK_TRUE;
            en_features.sparse_residency_buffer = VK_TRUE;
            en_features.sparse_residency_aliased = VK_TRUE;
        }

        let mut en_vk11 = select!(vk::PhysicalDeviceVulkan11Features, q_vk11,
            storage_buffer16_bit_access, uniform_and_storage_buffer16_bit_access,
            storage_push_constant16, storage_input_output16, shader_draw_parameters, multiview,
        );
        // Queries left out of the chain retain their zero feature bits.
        let (matrix, have_float8) = neural::matrix_features(&q_vk11, &q_coop, &q_float8);
        let fp8 = have_float8 && fp8_exts;
        if matrix {
            en_vk11.variable_pointers_storage_buffer = VK_TRUE;
            en_vk11.variable_pointers = VK_TRUE;
        }

        let mut en_vk12 = select!(vk::PhysicalDeviceVulkan12Features, q_vk12,
            sampler_mirror_clamp_to_edge, draw_indirect_count, storage_buffer8_bit_access,
            uniform_and_storage_buffer8_bit_access, storage_push_constant8, shader_buffer_int64_atomics,
            shader_shared_int64_atomics, shader_float16, shader_int8, descriptor_indexing,
            shader_sampled_image_array_non_uniform_indexing,
            shader_storage_buffer_array_non_uniform_indexing,
            shader_storage_image_array_non_uniform_indexing,
            shader_uniform_buffer_array_non_uniform_indexing, runtime_descriptor_array,
            descriptor_binding_partially_bound, descriptor_binding_variable_descriptor_count,
            sampler_filter_minmax, scalar_block_layout, uniform_buffer_standard_layout,
            shader_subgroup_extended_types, separate_depth_stencil_layouts, host_query_reset,
            timeline_semaphore, buffer_device_address, buffer_device_address_capture_replay,
            vulkan_memory_model, vulkan_memory_model_device_scope, shader_output_viewport_index,
            shader_output_layer, subgroup_broadcast_dynamic_id,
        );
        if Descriptors::of(driver_maps_title_memory, portable) == Descriptors::Indexed {
            if driver_id == VK_DRIVER_ID_MESA_NVK {
                en_vk12.shader_uniform_texel_buffer_array_dynamic_indexing = q_vk12.shader_uniform_texel_buffer_array_dynamic_indexing;
                en_vk12.shader_uniform_texel_buffer_array_non_uniform_indexing = q_vk12.shader_uniform_texel_buffer_array_non_uniform_indexing;
                en_vk12.shader_storage_texel_buffer_array_dynamic_indexing = q_vk12.shader_storage_texel_buffer_array_dynamic_indexing;
                en_vk12.shader_storage_texel_buffer_array_non_uniform_indexing = q_vk12.shader_storage_texel_buffer_array_non_uniform_indexing;
            }
            if driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY {
                en_vk12.shader_uniform_texel_buffer_array_dynamic_indexing = q_vk12.shader_uniform_texel_buffer_array_dynamic_indexing;
                en_vk12.shader_storage_texel_buffer_array_dynamic_indexing = q_vk12.shader_storage_texel_buffer_array_dynamic_indexing;
                en_vk12.descriptor_binding_uniform_texel_buffer_update_after_bind = q_vk12.descriptor_binding_uniform_texel_buffer_update_after_bind;
                en_vk12.descriptor_binding_storage_texel_buffer_update_after_bind = q_vk12.descriptor_binding_storage_texel_buffer_update_after_bind;
            }
            en_vk12.descriptor_binding_sampled_image_update_after_bind =
                q_vk12.descriptor_binding_sampled_image_update_after_bind;
            en_vk12.descriptor_binding_storage_image_update_after_bind =
                q_vk12.descriptor_binding_storage_image_update_after_bind;
            en_vk12.descriptor_binding_update_unused_while_pending =
                q_vk12.descriptor_binding_update_unused_while_pending;
        }
        let mut en_vk13 = select!(vk::PhysicalDeviceVulkan13Features, q_vk13,
            synchronization2, dynamic_rendering, maintenance4, shader_demote_to_helper_invocation,
            shader_terminate_invocation, subgroup_size_control, compute_full_subgroups,
            pipeline_creation_cache_control, private_data, shader_integer_dot_product,
        );
        if crate::settings::settings().xefg.is_some() {
            en_vk13.robust_image_access = q_vk13.robust_image_access;
        }

        let mut enabled_dev_exts: Vec<*const c_char> = Vec::new();
        let may_import = super::host::imports_title_memory(driver_id);
        let imports = may_import
            && avail_dev_exts.contains_key("VK_EXT_external_memory_host")
            && imports_host_memory(&lib, instance, &inst, physical_device, want_as && q_as.acceleration_structure != 0);
        let asked = crate::settings::settings().unified_nvidia;
        let shared = asked && imports && arena_wanted;
        if asked && !shared && may_import {
            tracing::info!("dev.unified_nvidia is off here: it needs sparse buffers and imports of RAM");
        }
        // The card reads the heaps in the host window from imported RAM; shared mode reads everything so, with no hole.
        let holes: Vec<(u64, u64)> = if imports && !shared {
            let hole = crate::um::HOST_HOLE;
            vec![(hole.start as u64, hole.end as u64)]
        } else {
            Vec::new()
        };
        if imports {
            enabled_dev_exts.push(c"VK_EXT_external_memory_host".as_ptr());
        }
        if pengvin_probe::attached() && avail_dev_exts.contains_key("VK_KHR_performance_query") {
            enabled_dev_exts.push(c"VK_KHR_performance_query".as_ptr());
        }
        let mut exts = VkExtensions {
            draw_selection: nvidia && en_features.multi_draw_indirect != 0 && en_vk12.draw_indirect_count != 0
                && subgroup_size_props.min_subgroup_size == 32 && subgroup_size_props.max_subgroup_size == 32
                && subgroup.supported_stages.as_raw() & VK_SHADER_STAGE_COMPUTE_BIT != 0
                && subgroup.supported_operations.as_raw() & VK_SUBGROUP_FEATURE_BALLOT_BIT != 0,
            surface: has_surface,
            surface_capabilities2,
            ..Default::default()
        };

        q_desc_buf.descriptor_buffer_capture_replay = VK_FALSE;
        q_mesh.primitive_fragment_shading_rate_mesh_shader = VK_FALSE;
        q_unified.second = VK_FALSE;
        q_maint8.second = VK_FALSE;
        if !trail {
            q_fault.device_fault_vendor_binary = VK_FALSE;
        }
        q_present_id2.second = VK_FALSE;
        q_present_timing.presentAtRelativeTime = VK_FALSE;
        q_anti_lag.second = VK_FALSE;
        q_coop.cooperative_matrix_robust_buffer_access = VK_FALSE;
        q_align.second = VK_FALSE;
        let mut en_as = vk::PhysicalDeviceAccelerationStructureFeaturesKHR {
            acceleration_structure: q_as.acceleration_structure,
            ..Default::default()
        };
        let mut en_rt_cull = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR {
            ray_tracing_pipeline: if driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY { q_rt_pipe.ray_tracing_pipeline } else { 0 },
            ray_traversal_primitive_culling: q_rt_pipe.ray_traversal_primitive_culling,
            ..Default::default()
        };

        let mut feat_next: *mut c_void = std::ptr::null_mut();
        macro_rules! chain_en {
            ($st:expr) => {
                $st.p_next = feat_next;
                feat_next = (&raw mut $st).cast();
            };
        }

        if crate::upscaler::xess_requested() {
            if mutable.mutable_descriptor_type == 0 {
                return Err(VkError::Unsupported("XeSS requires VK_EXT_mutable_descriptor_type".into()));
            }
            for (name, enabled) in [
                ("shaderInt8", en_vk12.shader_int8),
                ("scalarBlockLayout", en_vk12.scalar_block_layout),
                ("shaderIntegerDotProduct", en_vk13.shader_integer_dot_product),
            ] {
                if enabled == 0 {
                    return Err(VkError::Unsupported(format!("XeSS requires {name}")));
                }
            }
        }
        if crate::upscaler::xess_offered() && mutable.mutable_descriptor_type != 0
            && en_vk12.shader_int8 != 0 && en_vk12.scalar_block_layout != 0 && en_vk13.shader_integer_dot_product != 0
        {
            exts.mutable_descriptor_type = true;
            enabled_dev_exts.push(c"VK_EXT_mutable_descriptor_type".as_ptr());
            chain_en!(mutable);
        }
        if avail_dev_exts.contains_key("VK_EXT_descriptor_buffer") && q_desc_buf.descriptor_buffer != 0 {
            enabled_dev_exts.push(c"VK_EXT_descriptor_buffer".as_ptr());
            exts.descriptor_buffer = true;
            chain_en!(q_desc_buf);
        }
        if avail_dev_exts.contains_key("VK_EXT_extended_dynamic_state3") {
            enabled_dev_exts.push(c"VK_EXT_extended_dynamic_state3".as_ptr());
            exts.extended_dynamic_state3 = true;
            chain_en!(q_eds3);
        }
        enabled_dev_exts.push(c"VK_EXT_shader_object".as_ptr());
        exts.shader_object = true;
        chain_en!(q_shader_obj);
        enabled_dev_exts.push(c"VK_EXT_depth_clip_enable".as_ptr());
        chain_en!(q_depth_clip);
        let quad_control = q_quad.shader_quad_control != 0 && q_reconverge.shader_maximal_reconvergence != 0;
        let mesh_multi_draw =
            rdna3_mesh && quad_control && en_features.multi_draw_indirect != 0 && en_vk11.shader_draw_parameters != 0;
        exts.fragment_quad_derivatives =
            pixel_packets && quad_control && en_vk12.vulkan_memory_model != 0 && en_vk12.subgroup_broadcast_dynamic_id != 0;
        if mesh_multi_draw || exts.fragment_quad_derivatives {
            enabled_dev_exts.push(c"VK_KHR_shader_quad_control".as_ptr());
            enabled_dev_exts.push(c"VK_KHR_shader_maximal_reconvergence".as_ptr());
            chain_en!(q_quad);
            chain_en!(q_reconverge);
        }
        if avail_dev_exts.contains_key("VK_EXT_mesh_shader") && q_mesh.mesh_shader != 0 {
            enabled_dev_exts.push(c"VK_EXT_mesh_shader".as_ptr());
            exts.mesh_shader = true;
            chain_en!(q_mesh);
        }
        if avail_dev_exts.contains_key("VK_KHR_push_descriptor") {
            enabled_dev_exts.push(c"VK_KHR_push_descriptor".as_ptr());
            exts.push_descriptor = true;
        }
        if avail_dev_exts.contains_key("VK_KHR_maintenance5") && q_maint5.maintenance5 != 0 {
            enabled_dev_exts.push(c"VK_KHR_maintenance5".as_ptr());
            exts.maintenance5 = true;
            chain_en!(q_maint5);
        }
        if exts.maintenance5 && q_generated.enabled != 0 && generated_props.supports_compute() {
            enabled_dev_exts.push(c"VK_EXT_device_generated_commands".as_ptr());
            exts.generated_compute = true;
            q_generated.second = 0;
            chain_en!(q_generated);
        }
        if avail_dev_exts.contains_key("VK_KHR_device_address_commands") && q_addr_cmds.enabled != 0 {
            enabled_dev_exts.push(c"VK_KHR_device_address_commands".as_ptr());
            exts.device_address_commands = true;
            chain_en!(q_addr_cmds);
        }
        if avail_dev_exts.contains_key("VK_EXT_conditional_rendering") && q_cond.conditional_rendering != 0 {
            enabled_dev_exts.push(c"VK_EXT_conditional_rendering".as_ptr());
            exts.conditional_rendering = true;
            chain_en!(q_cond);
        }
        if avail_dev_exts.contains_key("VK_AMD_buffer_marker") {
            enabled_dev_exts.push(c"VK_AMD_buffer_marker".as_ptr());
            exts.buffer_marker = true;
        }
        if avail_dev_exts.contains_key("VK_KHR_unified_image_layouts") && q_unified.enabled != 0 {
            enabled_dev_exts.push(c"VK_KHR_unified_image_layouts".as_ptr());
            exts.unified_image_layouts = true;
            chain_en!(q_unified);
        }
        if avail_dev_exts.contains_key("VK_EXT_memory_budget") {
            enabled_dev_exts.push(c"VK_EXT_memory_budget".as_ptr());
            exts.memory_budget = true;
        }
        if avail_dev_exts.contains_key("VK_EXT_memory_priority") && q_mem_priority.memory_priority != 0 {
            enabled_dev_exts.push(c"VK_EXT_memory_priority".as_ptr());
            exts.memory_priority = true;
            chain_en!(q_mem_priority);
        }
        if zero_memory_ext && q_zero_memory.enabled != 0 {
            enabled_dev_exts.push(c"VK_EXT_zero_initialize_device_memory".as_ptr());
            pengvin_win32::vk_thunk::ZEROES_MEMORY.store(true, std::sync::atomic::Ordering::Relaxed);
            chain_en!(q_zero_memory);
        }
        if avail_dev_exts.contains_key("VK_KHR_maintenance8") && q_maint8.enabled != 0 {
            enabled_dev_exts.push(c"VK_KHR_maintenance8".as_ptr());
            exts.maintenance8 = true;
            chain_en!(q_maint8);
        }
        if avail_dev_exts.contains_key("VK_EXT_device_fault") && q_fault.device_fault != 0 {
            enabled_dev_exts.push(c"VK_EXT_device_fault".as_ptr());
            exts.device_fault = true;
            chain_en!(q_fault);
        }
        if avail_dev_exts.contains_key("VK_EXT_image_view_min_lod") && q_min_lod.min_lod != 0 {
            enabled_dev_exts.push(c"VK_EXT_image_view_min_lod".as_ptr());
            exts.image_view_min_lod = true;
            chain_en!(q_min_lod);
        }
        if super::heap::DESCRIPTOR_HEAP.on() {
            exts.descriptor_heap = heap_exts && driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY
                && q_heap.enabled != 0 && q_bank.enabled != 0;
            if exts.descriptor_heap {
                enabled_dev_exts.extend(super::heap::EXTENSIONS.iter().map(|name| name.as_ptr()));
                q_heap.second = 0;
                chain_en!(q_heap);
                chain_en!(q_bank);
            } else {
                tracing::warn!("dev.gpu.descriptor_heap stays off: it needs NVIDIA's driver, VK_EXT_descriptor_heap and VK_NV_push_constant_bank");
            }
        }
        if driver_id == VK_DRIVER_ID_MESA_NVK && exts.descriptor_buffer && avail_dev_exts.contains_key("VK_NVX_image_view_handle") {
            enabled_dev_exts.push(IMAGE_NUMBERS.as_ptr());
            exts.image_numbers = true;
        }
        if avail_dev_exts.contains_key("VK_EXT_conservative_rasterization") {
            enabled_dev_exts.push(c"VK_EXT_conservative_rasterization".as_ptr());
            exts.conservative_rasterization = true;
        }
        if avail_dev_exts.contains_key("VK_NV_fill_rectangle") {
            enabled_dev_exts.push(c"VK_NV_fill_rectangle".as_ptr());
            exts.fill_rectangle = true;
        }
        let want_vrs = crate::settings::settings().coarse_shading
            || crate::settings::settings().fast_lighting;
        let mut en_vrs = vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::default()
            .pipeline_fragment_shading_rate(true);
        if want_vrs
            && avail_dev_exts.contains_key("VK_KHR_fragment_shading_rate")
            && q_vrs.pipeline_fragment_shading_rate != 0
        {
            enabled_dev_exts.push(c"VK_KHR_fragment_shading_rate".as_ptr());
            exts.fragment_shading_rate = true;
            chain_en!(en_vrs);
        }
        if avail_dev_exts.contains_key("VK_MESA_image_alignment_control")
            && q_align.enabled != 0
            && (align_props.supportedImageAlignmentMask & 4096) != 0
        {
            enabled_dev_exts.push(c"VK_MESA_image_alignment_control".as_ptr());
            exts.image_alignment_4k = true;
            chain_en!(q_align);
        }
        if avail_dev_exts.contains_key("VK_KHR_fragment_shader_barycentric") && q_bary.fragment_shader_barycentric != 0 {
            enabled_dev_exts.push(c"VK_KHR_fragment_shader_barycentric".as_ptr());
            exts.fragment_shader_barycentric = true;
            chain_en!(q_bary);
        }
        if avail_dev_exts.contains_key("VK_EXT_shader_stencil_export") {
            enabled_dev_exts.push(c"VK_EXT_shader_stencil_export".as_ptr());
            exts.shader_stencil_export = true;
        }
        if avail_dev_exts.contains_key("VK_KHR_compute_shader_derivatives")
            && (q_derivatives.second != 0 || q_derivatives.enabled != 0)
        {
            enabled_dev_exts.push(c"VK_KHR_compute_shader_derivatives".as_ptr());
            exts.compute_derivative_groups = [q_derivatives.second != 0, q_derivatives.enabled != 0];
            chain_en!(q_derivatives);
        }
        // Preset M's dot2 stages accumulate f16 pairs in f32 and use packed int8 products.
        let mut en_dot2 = VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE {
            sType: q_dot2.sType,
            shaderMixedFloatDotProductFloat16AccFloat32: VK_TRUE,
            ..Default::default()
        };
        if q_dot2.shaderMixedFloatDotProductFloat16AccFloat32 != 0
            && en_vk13.shader_integer_dot_product != 0
            && en_vk12.shader_float16 != 0
            && en_vk12.shader_int8 != 0
            && en_features.shader_int16 != 0
            && en_vk11.storage_buffer16_bit_access != 0
            && en_features.shader_storage_image_extended_formats != 0
        {
            enabled_dev_exts.push(c"VK_VALVE_shader_mixed_float_dot_product".as_ptr());
            chain_en!(en_dot2);
            exts.dlss_dot2 = true;
        }
        exts.dlss_basic = en_vk12.shader_float16 != 0 && en_features.shader_int16 != 0 && en_features.shader_int64 != 0
            && en_vk11.storage_buffer16_bit_access != 0 && en_features.shader_storage_image_extended_formats != 0;
        if matrix {
            enabled_dev_exts.push(c"VK_KHR_cooperative_matrix".as_ptr());
            chain_en!(q_coop);
            exts.fsr_int8_matrix = fsr_matrix && en_vk12.vulkan_memory_model != 0
                && en_vk12.shader_int8 != 0 && en_vk13.shader_integer_dot_product != 0;
            exts.dlss_matrix = ((fp8_exts && !fp8_emulated) || dlss) && exts.dlss_basic && en_vk12.vulkan_memory_model != 0
                && en_vk12.storage_buffer8_bit_access != 0 && (!fp8 || en_vk12.shader_int8 != 0);
        }
        if have_float8 {
            enabled_dev_exts.push(c"VK_EXT_shader_float8".as_ptr());
            exts.fp8_cooperative_matrix = fp8 && !fp8_emulated;
            exts.fp8_emulated = fp8 && fp8_emulated;
            chain_en!(q_float8);
        }
        if neural && neural::supported(have_float8, &en_features, &en_vk11, &en_vk12, &en_vk13, &q_workgroup) {
            enabled_dev_exts.push(c"VK_KHR_workgroup_memory_explicit_layout".as_ptr());
            q_workgroup.workgroup_memory_explicit_layout_scalar_block_layout = VK_FALSE;
            chain_en!(q_workgroup);
            if q_robustness.pipeline_robustness != 0 {
                if robustness {
                    enabled_dev_exts.push(c"VK_EXT_pipeline_robustness".as_ptr());
                }
                chain_en!(q_robustness);
            }
            if q_binary.enabled != 0 && exts.maintenance5 {
                enabled_dev_exts.push(c"VK_KHR_pipeline_binary".as_ptr());
                exts.pipeline_binary = true;
                chain_en!(q_binary);
            }
            exts.dlssnr = true;
        }
        if want_as && q_as.acceleration_structure != 0 {
            enabled_dev_exts.push(c"VK_KHR_deferred_host_operations".as_ptr());
            enabled_dev_exts.push(c"VK_KHR_acceleration_structure".as_ptr());
            exts.acceleration_structure = true;
            chain_en!(en_as);
            if want_rq && q_rq.ray_query != 0 {
                enabled_dev_exts.push(c"VK_KHR_ray_query".as_ptr());
                exts.ray_query = true;
                chain_en!(q_rq);
            }
            if want_pos_fetch && q_pos_fetch.ray_tracing_position_fetch != 0 {
                enabled_dev_exts.push(c"VK_KHR_ray_tracing_position_fetch".as_ptr());
                exts.ray_tracing_position_fetch = true;
                chain_en!(q_pos_fetch);
            }
            exts.ray_traversal_primitive_culling =
                want_rt_cull && q_rq.ray_query != 0 && q_rt_pipe.ray_traversal_primitive_culling != 0;
            if exts.ray_traversal_primitive_culling && driver_id != VK_DRIVER_ID_MESA_NVK {
                enabled_dev_exts.push(c"VK_KHR_pipeline_library".as_ptr());
                enabled_dev_exts.push(c"VK_KHR_ray_tracing_pipeline".as_ptr());
                // RADV takes rayTraversalPrimitiveCulling (for SkipAABBsKHR on ray queries) without
                // rayTracingPipeline, which would have it allocate RT pipeline state.
                chain_en!(en_rt_cull);
            }
        }
        if avail_dev_exts.contains_key("VK_EXT_shader_module_identifier")
            && q_module_id.shader_module_identifier != 0
            && q_vk13.pipeline_creation_cache_control != 0
        {
            enabled_dev_exts.push(c"VK_EXT_shader_module_identifier".as_ptr());
            exts.shader_module_identifier = true;
            chain_en!(q_module_id);
        }
        if avail_dev_exts.contains_key("VK_KHR_shader_clock") && q_clock.shader_subgroup_clock != 0 && q_clock.shader_device_clock != 0 {
            enabled_dev_exts.push(c"VK_KHR_shader_clock".as_ptr());
            exts.shader_clock = true;
            chain_en!(q_clock);
        }
        if hdr_requested
            && avail_dev_exts.contains_key("VK_KHR_swapchain")
            && avail_dev_exts.contains_key("VK_EXT_hdr_metadata")
        {
            enabled_dev_exts.push(c"VK_EXT_hdr_metadata".as_ptr());
            exts.hdr_metadata = true;
        }
        if avail_dev_exts.contains_key("VK_KHR_swapchain") {
            enabled_dev_exts.push(c"VK_KHR_swapchain".as_ptr());
            exts.swapchain = true;
        }
        if let Some(extension) = calibrated_timestamps {
            enabled_dev_exts.push(extension.as_ptr());
            exts.calibrated_timestamps = true;
        }
        if present_wait_exts && q_present_id.present_id != 0 && q_present_wait.present_wait != 0 {
            enabled_dev_exts.push(c"VK_KHR_present_id".as_ptr());
            enabled_dev_exts.push(c"VK_KHR_present_wait".as_ptr());
            exts.present_wait = true;
            chain_en!(q_present_id);
            chain_en!(q_present_wait);
            if present_timing_exts && q_present_id2.enabled != 0 && q_present_timing.presentTiming != 0 {
                enabled_dev_exts.push(c"VK_KHR_present_id2".as_ptr());
                enabled_dev_exts.push(c"VK_EXT_present_timing".as_ptr());
                exts.present_timing = true;
                exts.present_at_time = q_present_timing.presentAtAbsoluteTime != 0;
                chain_en!(q_present_id2);
                chain_en!(q_present_timing);
            }
        }
        tracing::info!(
            exposed = ?avail_dev_exts.get("VK_EXT_present_timing"),
            present_timing_feature = q_present_timing.presentTiming != 0,
            present_at_time = q_present_timing.presentAtAbsoluteTime != 0,
            enabled = exts.present_timing,
            depends = ?(
                surface_capabilities2,
                avail_dev_exts.contains_key("VK_KHR_present_id2"),
                avail_dev_exts.contains_key("VK_KHR_calibrated_timestamps"),
                exts.present_wait
            ),
            "VK_EXT_present_timing (revision exposed; the feature; enabled; instance get_surface_capabilities2, present_id2, calibrated_timestamps, present_wait)"
        );
        if anti_lag_exts && q_anti_lag.enabled != 0 {
            enabled_dev_exts.push(c"VK_AMD_anti_lag".as_ptr());
            exts.anti_lag = true;
            chain_en!(q_anti_lag);
        }
        if exts.present_wait && super::reflex::LOW_LATENCY.on() && avail_dev_exts.contains_key("VK_NV_low_latency2") {
            enabled_dev_exts.push(c"VK_NV_low_latency2".as_ptr());
            exts.low_latency = true;
        }
        let trail_card = (q_sm.shader_sm_builtins != 0).then_some(super::warps::Card {
            sms: sm_props.shader_sm_count,
            warps: sm_props.shader_warps_per_sm,
        });
        if trail_card.is_some() {
            enabled_dev_exts.push(c"VK_NV_shader_sm_builtins".as_ptr());
            chain_en!(q_sm);
        }
        let mut diagnostics = vk::DeviceDiagnosticsConfigCreateInfoNV::default().flags(
            vk::DeviceDiagnosticsConfigFlagsNV::ENABLE_SHADER_ERROR_REPORTING
                | vk::DeviceDiagnosticsConfigFlagsNV::ENABLE_RESOURCE_TRACKING
                | vk::DeviceDiagnosticsConfigFlagsNV::ENABLE_AUTOMATIC_CHECKPOINTS,
        );
        if q_diagnostics.diagnostics_config != 0 {
            enabled_dev_exts.push(c"VK_NV_device_diagnostics_config".as_ptr());
            chain_en!(q_diagnostics);
            diagnostics.p_next = feat_next;
            feat_next = (&raw mut diagnostics).cast();
        }
        if api_version < VK_API_VERSION_1_4 && avail_dev_exts.contains_key("VK_KHR_map_memory2") {
            enabled_dev_exts.push(c"VK_KHR_map_memory2".as_ptr());
        }
        let placed = shared && q_placed.memory_map_placed != 0;
        if placed {
            enabled_dev_exts.push(c"VK_EXT_map_memory_placed".as_ptr());
            q_placed.memory_map_range_placed = VK_FALSE;
            chain_en!(q_placed);
        } else if shared {
            tracing::info!("title memory stays in RAM: the driver cannot map card memory at an address of ours");
        }
        {
            if avail_dev_exts.contains_key("VK_KHR_external_memory_fd") {
                enabled_dev_exts.push(c"VK_KHR_external_memory_fd".as_ptr());
                exts.external_memory = true;
                if super::host::driver_imports_dma_buf_heap(driver_id) && avail_dev_exts.contains_key("VK_EXT_external_memory_dma_buf") {
                    enabled_dev_exts.push(c"VK_EXT_external_memory_dma_buf".as_ptr());
                    exts.dma_buf = true;
                }
            }
            if avail_dev_exts.contains_key("VK_KHR_external_semaphore_fd") {
                enabled_dev_exts.push(c"VK_KHR_external_semaphore_fd".as_ptr());
                exts.external_semaphore = true;
            }
        }

        if en_vk13.robust_image_access != 0 && en_features.robust_buffer_access != 0 && exts.push_descriptor
            && en_vk13.shader_integer_dot_product != 0 && en_features.shader_storage_image_extended_formats != 0
            && props.limits.max_push_constants_size >= 204
        {
            exts.xefg = Some([props.vendor_id, props.device_id]);
        }

        let base_device_count = enabled_dev_exts.len();
        let ngx = ngx.filter(|sr| sr.driver_id() == driver_id)
            .and_then(|sr| sr.device(instance, physical_device, (&device_name, &device_id.device_uuid), &avail_dev_exts, &enabled_dev_exts));
        let dlssg = super::dlssg::provisioned()
            && super::dlssg::EXTENSIONS.iter().all(|e| avail_dev_exts.contains_key(e.to_str().unwrap_or_default()));

        chain_en!(en_vk13);
        chain_en!(en_vk12);
        chain_en!(en_vk11);

        let en_features2 = VkPhysicalDeviceFeatures2 {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            pNext: feat_next,
            features: en_features,
        };

        let compute_lanes = crate::settings::settings().compute_lanes;
        let framegen_present_wanted = super::framegen::wanted() || super::dlssg::wanted();
        let queue_facts = QueueFacts::of(
            driver_id,
            props.vendor_id,
            props.device_id,
            &device_name,
            arena_wanted,
            shared,
            compute_lanes,
        );
        let queue_families = queue_families(physical_device, &inst);
        let mut queue_plan = plan_from_families(
            &queue_families,
            queue_facts,
            framegen_present_wanted,
        )?;
        let framegen_acquire_family = queue_plan.spare.filter(|_| compute_lanes && super::framegen::wanted());
        if let Some(family) = framegen_acquire_family {
            queue_plan.family_counts.push((family, 1));
        }
        let priorities = vec![1.0f32; MAX_FAMILY_QUEUES as usize];
        let queue_create_infos: Vec<VkDeviceQueueCreateInfo> = queue_plan
            .created()
            .iter()
            .map(|&(family, count)| VkDeviceQueueCreateInfo {
                sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                pNext: std::ptr::null(),
                flags: 0,
                queueFamilyIndex: family,
                queueCount: count,
                pQueuePriorities: priorities.as_ptr(),
            })
            .collect();

        let mut dev_info = VkDeviceCreateInfo {
            sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            pNext: (&raw const en_features2).cast(),
            flags: 0,
            queueCreateInfoCount: queue_create_infos.len() as u32,
            pQueueCreateInfos: queue_create_infos.as_ptr(),
            enabledLayerCount: 0,
            ppEnabledLayerNames: std::ptr::null(),
            enabledExtensionCount: 0,
            ppEnabledExtensionNames: std::ptr::null(),
            pEnabledFeatures: std::ptr::null(),
        };

        let sr = ngx.as_ref().map(|sr| sr.names()).unwrap_or_default();
        let mut attempts = device_attempts(sr, dlssg).into_iter();
        let mut nvx_error = None;
        let (device, keep_sr) = loop {
            let attempt = attempts.next().unwrap();
            enabled_dev_exts.truncate(base_device_count);
            enabled_dev_exts.extend(
                attempt.names.iter().filter(|&&name| !exts.image_numbers || name != IMAGE_NUMBERS).map(|name| name.as_ptr()),
            );
            dev_info.enabledExtensionCount = enabled_dev_exts.len() as u32;
            dev_info.ppEnabledExtensionNames = enabled_dev_exts.as_ptr();
            let mut device = 0;
            let res = unsafe { (inst.create_device)(physical_device, &dev_info, std::ptr::null(), &mut device) };
            if res == VK_SUCCESS {
                if !attempt.fg && let Some(code) = nvx_error {
                    super::dlssg::nv_unavailable(&format!("vkCreateDevice with NVX extensions failed ({code})"));
                } else {
                    super::dlssg::device_made(attempt.fg);
                }
                break (device, attempt.sr);
            }
            if attempts.len() == 0 {
                return Err(VkError::Vulkan("vkCreateDevice", res));
            }
            if attempt.fg {
                nvx_error = Some(res);
            }
            tracing::warn!(res, "Retrying vkCreateDevice with fewer optional extensions");
        };
        let ngx = ngx.filter(|_| keep_sr);

        let mut dev = VkDeviceFns::load(inst.get_device_proc_addr, device).map_err(|why| {
            if let Some(destroy) = unsafe { load_device_fn::<PFN_vkDestroyDevice>(inst.get_device_proc_addr, device, c"vkDestroyDevice") } {
                unsafe { destroy(device, std::ptr::null()) };
            }
            VkError::Loader(why)
        })?;
        let memory_address = (driver_id == VK_DRIVER_ID_MESA_RADV)
            .then(|| unsafe { load_device_fn(inst.get_device_proc_addr, device, c"vkGetDeviceMemoryOpaqueCaptureAddress") })
            .flatten();
        crate::footprint::intercept(&mut dev, memory_address);
        if exts.descriptor_heap {
            super::heap::intercept(&mut dev);
        }
        let pending_device = Pending(device, dev.destroy_device);
        let mut um_caps = UmCaps::read(unified_memory_facts(inst.get_device_proc_addr, device))?;
        exts.image_numbers &= um_caps.shader_module & 0xffff >= pengvin_shader::NUMBERED_VERSION
            && dev.get_image_view_handle_nvx.is_some() && dev.get_descriptor_ext.is_some();
        crate::footprint::device_created(&inst, physical_device, &memory_properties, exts.memory_budget);

        let mut queue_handles: Vec<((u32, u32), VkQueueHandle)> = Vec::new();
        let mut get_or_fetch_queue = |family: u32, index: u32| -> VkQueueHandle {
            shared_queue(&mut queue_handles, (family, index), || {
                let mut q: VkQueue = 0;
                unsafe { (dev.get_device_queue)(device, family, index, &mut q) };
                VkQueueHandle {
                    family,
                    index,
                    queue: Arc::new(Mutex::new(q)),
                }
            })
        };

        let graphics_queue = get_or_fetch_queue(queue_plan.graphics.0, queue_plan.graphics.1);
        let compute_queue = get_or_fetch_queue(queue_plan.compute.0, queue_plan.compute.1);
        let transfer_queue = get_or_fetch_queue(queue_plan.transfer.0, queue_plan.transfer.1);
        let lane_keys = lane_queues(&queue_plan);
        let kept_lane = kept_lane_of(
            &lane_keys,
            queue_plan.graphics.0,
            queue_plan.compute.0,
            queue_facts.single_active_compute_queue,
            framegen_present_wanted,
        );
        let framegen_key = framegen_present_wanted.then_some(kept_lane).flatten().map(|l| lane_keys[l]);
        let framegen_acquire = framegen_acquire_family.map(|family| get_or_fetch_queue(family, 0));
        let lanes: Vec<VkQueueHandle> = lane_keys
            .iter()
            .map(|&(family, index)| get_or_fetch_queue(family, index))
            .collect();
        let framegen_present = framegen_key.map(|(family, index)| get_or_fetch_queue(family, index));
        super::framegen::device_made(framegen_present.is_some());
        let sparse_queue = queue_plan.arena.map(|(family, index)| get_or_fetch_queue(family, index));
        let urgent_lane = (!queue_facts.single_active_compute_queue).then_some(kept_lane).flatten();

        let cache_info = VkPipelineCacheCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            initialDataSize: 0,
            pInitialData: std::ptr::null(),
        };
        let mut pipeline_cache: VkPipelineCache = VK_NULL_HANDLE;
        let cache_res = unsafe {
            (dev.create_pipeline_cache)(device, &cache_info, std::ptr::null(), &mut pipeline_cache)
        };
        VkError::check("vkCreatePipelineCache", cache_res)?;

        let descriptors = DescriptorExtractor::new(
            device,
            dev.get_descriptor_ext,
            dev.create_sampler,
            dev.destroy_sampler,
            &desc_buf_props,
            props.limits.max_sampler_anisotropy,
            (driver_id == VK_DRIVER_ID_MESA_NVK)
                .then(|| super::native_heap::NativeHeap::load(inst.get_device_proc_addr, device))
                .flatten(),
        );
        let sparse_images_missing = super::sparse_image::sparse_images_missing(
            q_features2.features.sparse_binding != 0,
            q_features2.features.sparse_residency_image2_d != 0,
            queue_plan.graphics_sparse,
        );
        let sparse_images = sparse_images_missing.is_none();

        let format_support = super::image::FormatSupport::probe(&inst, physical_device);
        super::image::set_format_support(format_support);
        if let Some(features) = &mut um_caps.features {
            features.quad_mask = unsafe { (inst.get_device_proc_addr)(device, c"vkCmdSetQuadMaskPENGVIN".as_ptr()) }.is_some();
        }
        super::labels::register();
        if let Some(watch) = unsafe { load_device_fn::<WatchCuts>(inst.get_device_proc_addr, device, c"vkWatchCutsPENGVIN") } {
            unsafe { watch(device, pengvin_core::cuts::live_word()) };
            for (cut, name) in QUEUE_CUTS.iter().chain(DRIVER_CUTS) {
                cut.register(name);
            }
        }
        if let Some(facts) = unsafe { load_device_fn(inst.get_device_proc_addr, device, c"vkGetShaderOrderPENGVIN") } {
            let context = unsafe { load_device_fn(inst.get_device_proc_addr, device, c"vkGetContextKeyPENGVIN") };
            super::tape::order::install(facts, context);
        }
        if let Some(warm) = unsafe { load_device_fn(inst.get_device_proc_addr, device, c"vkCmdWarmPENGVIN") } {
            super::tape::warm::install(warm);
        }
        if exts.device_fault
            && let Some(f) = unsafe { (inst.get_device_proc_addr)(device, c"vkGetDeviceFaultInfoEXT".as_ptr()) }
        {
            let f: PFN_vkGetDeviceFaultInfoEXT = unsafe { std::mem::transmute(f) };
            let _ = DEVICE_FAULT.set((device, f, um_caps.smem_shadow_bit));
            tracing::info!("device fault: VK_EXT_device_fault on, a device loss logs what the driver says about it");
        }

        if driver_id == VK_DRIVER_ID_MESA_NVK
            && let Some(describe) = unsafe { load_device_fn(inst.get_device_proc_addr, device, c"vkDescribeAddressPENGVIN") }
        {
            let _ = DESCRIBE.set((device, describe));
            if let Some(watch) = unsafe { load_device_fn(inst.get_device_proc_addr, device, c"vkWatchAddressesPENGVIN") } {
                let _ = ADDRESS_WATCH.set((device, watch));
                connect_address_watch();
            }
        }

        let shared_families = shared_family_list(
            [graphics_queue.family(), compute_queue.family(), transfer_queue.family()],
            queue_plan.arena.map(|(family, _)| family),
        );
        let control = um_caps.abi.and_then(|_| unified_memory_control(inst.get_device_proc_addr, device));
        let driver_maps_title_memory = driver_maps_title_memory || control.is_some_and(|ops| {
            ops.buffer.is_some() && (ops.flags & VK_UNIFIED_MEMORY_DEVICE_VIEWS_PENGVIN == 0 || ops.window.is_some())
        });
        let arena_facts = (!driver_maps_title_memory).then(|| ArenaFacts {
            sparse_binding: q_features2.features.sparse_binding != 0,
            sparse_residency_buffer: q_features2.features.sparse_residency_buffer != 0,
            sparse_residency_aliased: q_features2.features.sparse_residency_aliased != 0,
            sparse_queue: sparse_queue.is_some(),
            sparse_address_space: props.limits.sparse_address_space_size,
            max_buffer_size: maintenance4.max_buffer_size,
            card_memory: ArenaFacts::card_memory(&memory_properties, u32::MAX),
            non_resident_strict: props.sparse_properties.residency_non_resident_strict != 0,
        });
        let arena_missing = arena_facts.and_then(|facts| facts.missing(arena::SPAN));
        if let Some(facts) = arena_facts {
            tracing::info!(
                ?facts,
                span = format_args!("{:#x}", arena::SPAN),
                missing = ?arena_missing,
                "title memory: the arena's facts"
            );
        }
        let driver = driver_maps_title_memory.then(|| {
            let memory_fd = unsafe { (inst.get_device_proc_addr)(device, c"vkGetMemoryFdKHR".as_ptr()) };
            Driver::new(
                device,
                dev.set_debug_utils_object_tag,
                unified_memory_bind(inst.get_device_proc_addr, device),
                unified_memory_pages(inst.get_device_proc_addr, device),
                control,
                memory_fd.map(|f| unsafe { std::mem::transmute::<PFN_vkVoidFunction, PFN_vkGetMemoryFdKHR>(f) }),
            )
        });
        let title_provider = super::host::choose_provider(
            &device_name,
            driver_maps_title_memory,
            driver.as_ref().and_then(|driver| driver.as_ref().err().copied()),
            um_caps.abi.is_some(),
            arena_missing,
        )
        .and_then(|choice| match (choice, driver, &sparse_queue) {
            (ProviderChoice::Driver, Some(Ok(driver)), _) => Ok(Provider::Driver(driver)),
            (ProviderChoice::Arena, _, Some(queue)) => Arena::new(
                arena::On {
                    device,
                    dev: &dev,
                    get_device_proc_addr: inst.get_device_proc_addr,
                    queue: queue.clone(),
                    copy: transfer_queue.clone(),
                    families: &shared_families,
                    memory: &memory_properties,
                    acceleration_structure: exts.acceleration_structure,
                    capture_replay: en_vk12.buffer_device_address_capture_replay != 0,
                    holes: &holes,
                    shared,
                    home_type: (placed && exts.external_memory).then(|| crate::um::card_memory_vk(&memory_properties)).flatten(),
                },
                arena::SPAN,
            )
            .and_then(|arena| {
                if arena.buffers().cut() {
                    crate::um::heaps_from_host();
                }
                if shared {
                    crate::um::share_ram();
                    return Ok(ArenaMemory::new(arena, None));
                }
                let on = feed::On {
                    device,
                    dev: &dev,
                    queue: transfer_queue.clone(),
                    memory: &memory_properties,
                    arena: arena.buffers(),
                    origin: arena.origin(),
                };
                match VkCopies::new(on) {
                    Ok((copies, clock)) => {
                        let watch =
                            Dirty::arena(driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY);
                        Ok(ArenaMemory::new(arena, Feed::new(copies, watch, clock)))
                    }
                    Err(missing) => {
                        unsafe { arena.destroy() };
                        Err(missing)
                    }
                }
            })
            .map(Provider::Arena)
            .map_err(Refusal::NoArena),
            (ProviderChoice::Driver, _, _) | (ProviderChoice::Arena, _, None) => {
                Err(Refusal::NoArena(super::host::ArenaMissing::SparseQueue))
            }
        });

        let present_overlay_layer = detect_present_overlay(dev.queue_present_khr);
        let present_overlay = present_overlay_layer.is_some();

        pengvin_probe::context("card", &device_name);
        pengvin_probe::context("driver version", &version);
        tracing::info!(
            device = %device_name,
            vendor = format_args!("{:#06x}", props.vendor_id),
            device_id = format_args!("{:#06x}", props.device_id),
            gfx_family = graphics_queue.family(),
            compute_family = compute_queue.family(),
            transfer_family = transfer_queue.family(),
            compute_lanes = lanes.iter().filter(|q| q.family() == compute_queue.family() && q.family() != graphics_queue.family()).count(),
            kept_lane = ?kept_lane,
            urgent_lane = ?urgent_lane,
            framegen_present = framegen_present.is_some(),
            framegen_acquire = ?framegen_acquire.as_ref().map(|q| (q.family(), q.index())),
            present_overlay = ?present_overlay_layer,
            transfer_lanes = lanes.iter().filter(|q| q.family() == transfer_queue.family() && q.family() != compute_queue.family()).count(),
            desc_buf = exts.descriptor_buffer,
            eds3 = exts.extended_dynamic_state3,
            shader_object = exts.shader_object,
            mesh_shader = exts.mesh_shader,
            push_descriptor = exts.push_descriptor,
            maint5 = exts.maintenance5,
            address_commands = exts.device_address_commands,
            unified_layouts = exts.unified_image_layouts,
            d16_s8 = format_support.d16_unorm_s8_uint,
            e5b9g9r9_color = format_support.e5b9g9r9_color,
            sparse_images,
            sparse_images_missing,
            memory_priority = exts.memory_priority,
            "initialized unified Vulkan 1.3+ VkContext"
        );

        let ngx = ngx.and_then(|sr| sr.init(instance, physical_device, device, lib.get_instance_proc_addr, inst.get_device_proc_addr));
        std::mem::forget(pending_device);
        std::mem::forget(pending_instance);
        let ctx = Self {
            ngx,
            lib,
            instance,
            physical_device,
            device,
            inst,
            dev,
            api_version,
            device_name,
            properties: props,
            queue_families,
            retiler: Default::default(),
            device_uuid: device_id.device_uuid,
            pci_address,
            extensions: exts,
            hdr10_colorspace,
            subgroups: Subgroups {
                control: en_vk13.subgroup_size_control != 0,
                full: en_vk13.compute_full_subgroups != 0,
                stages: subgroup_size_props.required_subgroup_size_stages.as_raw(),
                min: subgroup_size_props.min_subgroup_size,
                max: subgroup_size_props.max_subgroup_size,
            },
            vulkan_memory_model: en_vk12.vulkan_memory_model != 0 && en_vk12.vulkan_memory_model_device_scope != 0,
            memory_properties,
            format_support,
            sparse_images,
            driver_id,
            storage_input_output16: en_vk11.storage_input_output16 != 0,
            shader_rounding_mode_rtz_f16: float_controls_props.shader_rounding_mode_rtz_float16 != 0,
            exact_floats: [
                float_controls_props.shader_rounding_mode_rte_float16,
                float_controls_props.shader_rounding_mode_rte_float32,
                float_controls_props.shader_rounding_mode_rte_float64,
                float_controls_props.shader_signed_zero_inf_nan_preserve_float16,
                float_controls_props.shader_signed_zero_inf_nan_preserve_float32,
                float_controls_props.shader_signed_zero_inf_nan_preserve_float64,
            ]
            .iter()
            .all(|&supported| supported != 0),
            f32_denormals: super::host::F32Denormals {
                flush_to_zero: float_controls_props.shader_denorm_flush_to_zero_float32 != 0,
                preserve: float_controls_props.shader_denorm_preserve_float32 != 0,
                independence: float_controls_props.denorm_behavior_independence.as_raw() as u32,
            },
            max_mesh_lds: mesh_shader_props.max_mesh_shared_memory_size,
            mesh_multi_draw,
            mesh_grid_limits: mesh_shader_props.max_mesh_work_group_count[0] >= pengvin_shader::spirv::MESH_GROUPS
                && mesh_shader_props.max_mesh_work_group_count[1] >= pengvin_shader::spirv::MESH_ROW_COUNT
                && mesh_shader_props.max_mesh_work_group_total_count >= pengvin_shader::spirv::MESH_GROUPS * pengvin_shader::spirv::MESH_ROW_COUNT,
            max_task_lds: mesh_shader_props.max_task_shared_memory_size,
            descriptor_indexing: DescriptorIndexing {
                texel_offsets: [
                    (texel_props.uniform_texel_buffer_offset_alignment_bytes, texel_props.uniform_texel_buffer_offset_single_texel_alignment),
                    (texel_props.storage_texel_buffer_offset_alignment_bytes, texel_props.storage_texel_buffer_offset_single_texel_alignment),
                ]
                .map(|(bytes, by_texel)| TexelOffsets { bytes: bytes.max(1), by_texel: by_texel != 0 }),
                cells: en_vk12.shader_uniform_texel_buffer_array_dynamic_indexing != 0
                    && en_vk12.shader_storage_texel_buffer_array_dynamic_indexing != 0
                    && en_vk12.descriptor_binding_uniform_texel_buffer_update_after_bind != 0
                    && en_vk12.descriptor_binding_storage_texel_buffer_update_after_bind != 0,
                texel_buffers: en_vk12.shader_uniform_texel_buffer_array_dynamic_indexing != 0
                    && en_vk12.shader_uniform_texel_buffer_array_non_uniform_indexing != 0
                    && en_vk12.shader_storage_texel_buffer_array_dynamic_indexing != 0
                    && en_vk12.shader_storage_texel_buffer_array_non_uniform_indexing != 0,
                missing: [
                    (en_vk12.descriptor_binding_sampled_image_update_after_bind, "descriptorBindingSampledImageUpdateAfterBind"),
                    (en_vk12.descriptor_binding_storage_image_update_after_bind, "descriptorBindingStorageImageUpdateAfterBind"),
                    (en_vk12.descriptor_binding_update_unused_while_pending, "descriptorBindingUpdateUnusedWhilePending"),
                    (en_vk12.descriptor_binding_partially_bound, "descriptorBindingPartiallyBound"),
                    (en_features.shader_storage_image_multisample, "shaderStorageImageMultisample"),
                    (en_features.image_cube_array, "imageCubeArray"),
                    (en_vk12.runtime_descriptor_array, "runtimeDescriptorArray"),
                    (en_features.shader_sampled_image_array_dynamic_indexing, "shaderSampledImageArrayDynamicIndexing"),
                    (en_features.shader_storage_image_array_dynamic_indexing, "shaderStorageImageArrayDynamicIndexing"),
                    (en_vk12.shader_sampled_image_array_non_uniform_indexing, "shaderSampledImageArrayNonUniformIndexing"),
                    (en_vk12.shader_storage_image_array_non_uniform_indexing, "shaderStorageImageArrayNonUniformIndexing"),
                    (en_features.shader_image_gather_extended, "shaderImageGatherExtended"),
                    (en_features.shader_resource_min_lod, "shaderResourceMinLod"),
                ].into_iter().filter_map(|(on, name)| (on == 0).then_some(name)).collect(),
                limits: vk::PhysicalDeviceDescriptorIndexingProperties {
                    p_next: std::ptr::null_mut(),
                    ..indexing_props
                },
            },
            scratch_alignment: u64::from(as_props.min_acceleration_structure_scratch_offset_alignment).max(256),
            host_query_reset: en_vk12.host_query_reset != 0,
            pipeline_statistics_query: en_features.pipeline_statistics_query != 0,
            probe_clock,
            storage_int16: en_features.shader_int16 != 0 && en_vk11.storage_buffer16_bit_access != 0,
            geometry_shader: en_features.geometry_shader != 0,
            tessellation_shader: en_features.tessellation_shader != 0,
            task_shader: exts.mesh_shader && q_mesh.task_shader != 0,
            shader_binary_uuid: shader_object_props.shader_binary_uuid,
            shader_binary_version: shader_object_props.shader_binary_version,
            shader_capacity: Self::shader_capacity(&props, &memory_properties, &sm_props),
            sampler_filter_minmax: en_vk12.sampler_filter_minmax != 0,
            filter_minmax_image_component_mapping: minmax_props.filter_minmax_image_component_mapping != 0,
            shared_families,
            sparse_queue,
            title_provider,
            arena_facts,
            backlog: std::sync::OnceLock::new(),
            queues: queue_handles.into_iter().map(|(_, handle)| {
                let raw = *handle.lock();
                (raw, handle)
            }).collect(),
            graphics_queue,
            compute_queue,
            transfer_queue,
            lanes,
            kept_lane,
            urgent_lane,
            framegen_present,
            framegen_acquire,
            present_overlay,
            pipeline_cache,
            descriptors,
            um_anchor: OnceLock::new(),
            host: OnceLock::new(),
            um_caps,
            portable,
        };
        if nvidia && sm_properties {
            type Topology = unsafe extern "system" fn(VkDevice) -> u32;
            let topology = if driver_id == VK_DRIVER_ID_MESA_NVK {
                unsafe {
                    load_device_fn::<Topology>(ctx.inst.get_device_proc_addr, ctx.device, c"vkGetNvkTopologyPENGVIN")
                        .map_or(0, |read| read(ctx.device))
                }
            } else {
                0
            };
            let shared = ctx.properties.limits.max_compute_shared_memory_size;
            let block_kib = topology >> 16;
            pengvin_core::gpu::nvidia::install(pengvin_core::gpu::nvidia::Device {
                pci_id: ctx.properties.device_id,
                shader_model: topology & 255,
                gpcs: Some((topology >> 8) & 255),
                sms: sm_props.shader_sm_count,
                warps_per_sm: sm_props.shader_warps_per_sm,
                shared_per_block: if block_kib == 0 { shared } else { shared.min(block_kib << 10) },
                vram_bytes: super::host::Host::local_vram_mib(&ctx.memory_properties) << 20,
            });
        }
        super::warps::start(&ctx, trail_card);
        Ok(ctx)
    }


    pub fn timestamp_bits(&self, family: u32) -> u32 {
        self.queue_families.get(family as usize).map_or(0, |f| f.timestampValidBits)
    }

    pub fn graphics_queue(&self) -> &VkQueueHandle {
        &self.graphics_queue
    }

    pub(crate) fn is_graphics_queue(&self, family: u32, index: u32) -> bool {
        self.graphics_queue.family == family && self.graphics_queue.index == index
    }

    pub fn compute_queue(&self) -> &VkQueueHandle {
        &self.compute_queue
    }

    pub fn transfer_queue(&self) -> &VkQueueHandle {
        &self.transfer_queue
    }

    pub(super) fn stamp_families(&self) -> [u32; 3] {
        [self.graphics_queue.family(), self.compute_queue.family(), self.transfer_queue.family()]
    }

    pub fn lanes(&self) -> &[VkQueueHandle] {
        &self.lanes
    }

    pub fn urgent_lane(&self) -> Option<usize> {
        self.urgent_lane.filter(|_| {
            !super::framegen::holds_queue()
                && !(self.framegen_present.is_some() && super::dlssg::mode().is_some())
        })
    }

    pub fn kept_lane(&self) -> Option<usize> {
        self.kept_lane
    }

    pub(crate) fn framegen_present_queue(&self) -> Option<&VkQueueHandle> {
        self.framegen_present.as_ref()
    }

    pub(crate) fn framegen_acquire_queue(&self) -> Option<&VkQueueHandle> {
        self.framegen_acquire.as_ref()
    }

    pub(crate) fn present_overlay(&self) -> bool {
        self.present_overlay
    }

    pub fn pipeline_cache(&self) -> VkPipelineCache {
        self.pipeline_cache
    }

    pub(super) fn heap_fn<T: Copy>(&self, name: &'static CStr) -> Result<T, VkError> {
        // SAFETY: `T` is the function type `name` has in the Vulkan headers.
        unsafe { load_device_fn(self.inst.get_device_proc_addr, self.device, name) }
            .ok_or_else(|| VkError::Loader(format!("missing Vulkan device function {name:?}")))
    }

    pub(super) fn sampler(&self, info: &VkSamplerCreateInfo) -> Result<Sampler<'_>, VkError> {
        let mut raw = VK_NULL_HANDLE;
        VkError::check("vkCreateSampler", unsafe {
            (self.dev.create_sampler)(self.device, info, std::ptr::null(), &mut raw)
        })?;
        Ok(Sampler { ctx: self, raw })
    }

    pub(super) fn shader(&self, spirv: &[u32]) -> Result<ShaderModule<'_>, VkError> {
        let followed = super::warps::of_ours(self.device, spirv);
        let spirv = followed.as_deref().unwrap_or(spirv);
        let module_info = VkShaderModuleCreateInfo {
            sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            codeSize: std::mem::size_of_val(spirv),
            pCode: spirv.as_ptr(),
        };
        let mut module = VK_NULL_HANDLE;
        // SAFETY: the words outlive the call.
        VkError::check("vkCreateShaderModule", unsafe {
            (self.dev.create_shader_module)(self.device, &module_info, std::ptr::null(), &mut module)
        })?;
        Ok(ShaderModule { ctx: self, raw: module })
    }

    pub fn subgroup(&self, stage: VkFlags, lanes: u32) -> Option<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo> {
        Some(VkPipelineShaderStageRequiredSubgroupSizeCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
            pNext: std::ptr::null(),
            requiredSubgroupSize: self.subgroups.required(stage, lanes)?,
        })
    }

    pub(super) fn compute_variant(
        &self,
        spirv: &[u32],
        layout: VkPipelineLayout,
        cache: VkPipelineCache,
        flags: VkFlags,
        subgroup: Option<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo>,
    ) -> Result<VkPipeline, VkError> {
        let module = self.shader(spirv)?;
        let info = VkComputePipelineCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            pNext: std::ptr::null(),
            flags,
            stage: VkPipelineShaderStageCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                pNext: subgroup.as_ref().map_or(std::ptr::null(), |s| std::ptr::from_ref(s).cast()),
                flags: if subgroup.is_some() { VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT } else { 0 },
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: module.raw,
                pName: c"main".as_ptr(),
                pSpecializationInfo: std::ptr::null(),
            },
            layout,
            basePipelineHandle: VK_NULL_HANDLE,
            basePipelineIndex: -1,
        };
        let mut pipeline = VK_NULL_HANDLE;
        // SAFETY: the module and the layout are live; the pipeline, once made, no longer needs the module.
        let made = unsafe {
            (self.dev.create_compute_pipelines)(self.device, cache, 1, &info, std::ptr::null(), &mut pipeline)
        };
        VkError::check("vkCreateComputePipelines", made)?;
        if pipeline == VK_NULL_HANDLE {
            return Err(VkError::Vulkan("vkCreateComputePipelines", made));
        }
        Ok(pipeline)
    }

    pub fn descriptors(&self) -> &DescriptorExtractor {
        &self.descriptors
    }

    pub(super) fn queue_by_handle(&self, raw: VkQueue) -> Option<&VkQueueHandle> {
        self.queues.iter().find(|(q, _)| *q == raw).map(|(_, queue)| queue)
    }

    pub(super) fn backlog(&self) -> Option<&std::sync::Mutex<super::cuts::Backlog>> {
        self.backlog.get_or_init(|| super::cuts::Backlog::new(self)).as_ref()
    }

    /// The backlog, once submissions may be cut.
    pub(super) fn with_backlog<R: Default>(&self, f: impl FnOnce(&mut super::cuts::Backlog) -> R) -> R {
        let backlog = self.backlog.get().and_then(Option::as_ref);
        backlog.map_or_else(R::default, |b| f(&mut b.lock().unwrap_or_else(|e| e.into_inner())))
    }

    pub(super) fn wait_device(&self) -> VkResult {
        let _queues: Vec<_> = self.queues.iter().map(|(_, h)| h.lock()).collect();
        unsafe { (self.dev.device_wait_idle)(self.device) }
    }

    pub fn wait_idle(&self) -> Result<(), VkError> {
        VkError::check("vkDeviceWaitIdle", self.wait_device())
    }


    pub fn create_timeline_semaphore(&self, initial_value: u64) -> Result<VkSemaphore, VkError> {
        let type_info = VkSemaphoreTypeCreateInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            pNext: std::ptr::null(),
            semaphoreType: VK_SEMAPHORE_TYPE_TIMELINE,
            initialValue: initial_value,
        };
        let info = VkSemaphoreCreateInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            pNext: (&raw const type_info).cast(),
            flags: 0,
        };
        let mut sem = VK_NULL_HANDLE;
        let res =
            unsafe { (self.dev.create_semaphore)(self.device, &info, std::ptr::null(), &mut sem) };
        VkError::check("vkCreateSemaphore(timeline)", res)?;
        Ok(sem)
    }

    pub fn create_binary_semaphore(&self) -> Result<VkSemaphore, VkError> {
        let info = VkSemaphoreCreateInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
        };
        let mut sem = VK_NULL_HANDLE;
        let res =
            unsafe { (self.dev.create_semaphore)(self.device, &info, std::ptr::null(), &mut sem) };
        VkError::check("vkCreateSemaphore(binary)", res)?;
        Ok(sem)
    }

    pub fn destroy_semaphore(&self, sem: VkSemaphore) {
        if sem != VK_NULL_HANDLE {
            super::sent::forget(sem);
            unsafe { (self.dev.destroy_semaphore)(self.device, sem, std::ptr::null()) };
        }
    }

    pub fn wait_fence(&self, fence: VkFence) -> Result<(), VkError> {
        self.wait_fence_for(fence, u64::MAX).map(|_| ())
    }

    pub(super) fn wait_fence_for(&self, fence: VkFence, timeout_ns: u64) -> Result<bool, VkError> {
        let res = wait_gpu(timeout_ns, "VK_ERROR_DEVICE_LOST in vkWaitForFences", |ns| unsafe {
            (self.dev.wait_for_fences)(self.device, 1, &fence, VK_TRUE, ns)
        });
        match res {
            VK_SUCCESS => Ok(true),
            VK_TIMEOUT => Ok(false),
            other => Err(VkError::Vulkan("vkWaitForFences", other)),
        }
    }

    pub fn wait_timeline(
        &self,
        sem: VkSemaphore,
        value: u64,
        timeout_ns: u64,
    ) -> Result<bool, VkError> {
        let info = VkSemaphoreWaitInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            semaphoreCount: 1,
            pSemaphores: &sem,
            pValues: &value,
        };
        let res = wait_gpu(timeout_ns, "VK_ERROR_DEVICE_LOST in vkWaitSemaphores", |ns| unsafe {
            (self.dev.wait_semaphores)(self.device, &info, ns)
        });
        match res {
            VK_SUCCESS => {
                super::sent::observed(sem, value);
                Ok(true)
            }
            VK_TIMEOUT => Ok(false),
            other => Err(VkError::Vulkan("vkWaitSemaphores", other)),
        }
    }

    #[cfg(test)]
    pub fn signal_timeline(&self, sem: VkSemaphore, value: u64) -> Result<(), VkError> {
        let info = VkSemaphoreSignalInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
            pNext: std::ptr::null(),
            semaphore: sem,
            value,
        };
        let res = unsafe { (self.dev.signal_semaphore)(self.device, &info) };
        VkError::check("vkSignalSemaphore", res)
    }

    pub fn get_timeline_value(&self, sem: VkSemaphore) -> Result<u64, VkError> {
        let mut val = 0u64;
        let res = unsafe { (self.dev.get_semaphore_counter_value)(self.device, sem, &mut val) };
        VkError::check("vkGetSemaphoreCounterValue", res)?;
        super::sent::observed(sem, val);
        Ok(val)
    }


    pub fn heap_budget(&self, heap: u32) -> Option<(u64, u64)> {
        let (budgets, usages) = self.heap_budgets()?;
        let heap = heap as usize;
        Some((*budgets.get(heap)?, *usages.get(heap)?))
    }

    /// Every heap's budget and usage (`VK_EXT_memory_budget`), from one
    /// `vkGetPhysicalDeviceMemoryProperties2`: a probe that needs several heaps no longer asks the
    /// driver once per heap. `None` without the extension.
    pub fn heap_budgets(&self) -> Option<([u64; 16], [u64; 16])> {
        if !self.extensions.memory_budget {
            return None;
        }
        let mut budget = VkPhysicalDeviceMemoryBudgetPropertiesEXT {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT,
            pNext: std::ptr::null_mut(),
            heapBudget: [0; 16],
            heapUsage: [0; 16],
        };
        let mut props = VkPhysicalDeviceMemoryProperties2 {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
            pNext: (&raw mut budget).cast(),
            memoryProperties: unsafe { std::mem::zeroed() },
        };
        unsafe { (self.inst.get_physical_device_memory_properties2)(self.physical_device, &mut props) };
        Some((budget.heapBudget, budget.heapUsage))
    }

    pub(super) fn residency(&self, heap: u32) -> Option<crate::residency::HeapBudget> {
        let (budget, used) = self.heap_budget(heap)?;
        let capacity = self.memory_properties.memoryHeaps.get(heap as usize)?.size;
        Some(crate::residency::HeapBudget::new(capacity, budget, used, self.heap_headroom(heap)))
    }

    pub fn measured_heap(&self, heap: u32) -> Option<crate::residency::HeapBudget> {
        self.residency(heap).filter(|r| r.known)
    }

    pub fn heap_headroom(&self, heap: u32) -> u64 {
        crate::residency::headroom(self.host().pool.headroom(heap))
    }

    pub fn local_vram_mib(&self) -> u64 {
        super::host::Host::local_vram_mib(&self.memory_properties)
    }

    pub fn device_local_fits(&self, memory_type: u32, bytes: u64) -> bool {
        let types = &self.memory_properties.memoryTypes;
        let Some(kind) = types.get(memory_type as usize) else {
            return false;
        };
        self.residency(kind.heapIndex).is_none_or(|room| room.available() >= bytes)
    }

    /// How much of `bytes` the heap of `memory_type` has no room for; 0 where its budget is not known.
    pub fn device_local_shortage(&self, memory_type: u32, bytes: u64) -> u64 {
        let heap = self.memory_properties.memoryTypes.get(memory_type as usize).map(|kind| kind.heapIndex);
        heap.and_then(|heap| self.residency(heap)).map_or(0, |room| bytes.saturating_sub(room.available()))
    }

    pub fn find_memory_type(
        &self,
        type_bits: u32,
        required: VkFlags,
        preferred: VkFlags,
    ) -> Option<u32> {
        let count = self.memory_properties.memoryTypeCount as usize;
        let types = &self.memory_properties.memoryTypes[..count.min(32)];
        let select = |want| {
            types.iter().enumerate().position(|(i, mt)| {
                type_bits & (1 << i) != 0
                    && mt.propertyFlags & want == want
                    && super::host::ordinary_memory(mt.propertyFlags & !required)
            })
        };
        select(required | preferred).or_else(|| select(required)).map(|i| i as u32)
    }

    #[track_caller]
    pub fn create_buffer(
        &self,
        size: u64,
        usage: VkFlags,
        memory_props: VkFlags,
        bda: bool,
    ) -> Result<Buffer<'_>, VkError> {
        self.create_buffer_families(size, usage, memory_props, bda, &[], u32::MAX)
    }

    #[allow(dead_code)] // Wired in U34 Part 2.
    #[track_caller]
    pub fn create_shared_buffer(
        &self,
        size: u64,
        usage: VkFlags,
        memory_props: VkFlags,
        bda: bool,
    ) -> Result<Buffer<'_>, VkError> {
        self.create_shared_buffer_in(size, usage, memory_props, bda, u32::MAX)
    }

    #[track_caller]
    pub fn create_shared_buffer_in(
        &self,
        size: u64,
        usage: VkFlags,
        memory_props: VkFlags,
        bda: bool,
        allowed_types: u32,
    ) -> Result<Buffer<'_>, VkError> {
        self.create_buffer_families(size, usage, memory_props, bda, &self.shared_families, allowed_types)
    }

    #[track_caller]
    pub fn create_fed_buffer(&self, size: u64, usage: VkFlags, shared: bool) -> Result<Buffer<'_>, VkError> {
        let families: &[u32] = if shared { &self.shared_families } else { &[] };
        let host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let card = host | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        if CARD_UPLOADS.on()
            && self.host().provider.shows_device_memory
            && let Some(kind) = self.find_memory_type(u32::MAX, card, 0)
            && self.device_local_fits(kind, size)
            && let Ok(buffer) = self.create_buffer_families(size, usage, card, true, families, 1 << kind)
            && !buffer.mapped.is_null()
        {
            return Ok(buffer);
        }
        self.create_buffer_families(size, usage, host, true, families, u32::MAX)
    }

    #[track_caller]
    fn create_buffer_families(
        &self,
        size: u64,
        usage: VkFlags,
        memory_props: VkFlags,
        bda: bool,
        families: &[u32],
        allowed_types: u32,
    ) -> Result<Buffer<'_>, VkError> {
        let full_usage = if bda {
            usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
        } else {
            usage
        };
        let usage2 = ash::vk::BufferUsageFlags2CreateInfoKHR::default()
            .usage(ash::vk::BufferUsageFlags2KHR::from_raw(u64::from(full_usage)));
        let next = if full_usage & super::generated::PREPROCESS_BUFFER != 0 {
            (&raw const usage2).cast()
        } else {
            std::ptr::null()
        };
        let buf_info = buffer_create_info(size, full_usage, families, next);
        let mut buffer = VK_NULL_HANDLE;
        let res = unsafe {
            (self.dev.create_buffer)(self.device, &buf_info, std::ptr::null(), &mut buffer)
        };
        VkError::check("vkCreateBuffer", res)?;
        let mut alloc = Buffer {
            ctx: self,
            info: BufferInfo {
                buffer,
                memory: VK_NULL_HANDLE,
                size,
                device_address: 0,
                mapped: std::ptr::null_mut(),
            },
        };

        let mut reqs = VkMemoryRequirements::default();
        unsafe { (self.dev.get_buffer_memory_requirements)(self.device, buffer, &mut reqs) };

        let preferred = if self.driver_id == VK_DRIVER_ID_MESA_NVK
            && usage == VK_BUFFER_USAGE_TRANSFER_DST_BIT
            && memory_props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT != 0
            && memory_props & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT == 0
        {
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT
        } else {
            0
        };
        let Some(mem_type) = self.find_memory_type(reqs.memoryTypeBits & allowed_types, memory_props, preferred) else {
            return Err(VkError::Unsupported(format!(
                "no Vulkan memory type matching bits={:#x} props={:#x}",
                reqs.memoryTypeBits, memory_props
            )));
        };

        // NVIDIA's driver asks its kernel module for 64 KiB pages unless one resource has the memory to itself.
        let alone = vk::MemoryDedicatedAllocateInfo::default().buffer(vk::Handle::from_raw(buffer));
        let large = LARGE_PAGES.on()
            && self.driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY
            && memory_props & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT != 0
            && reqs.size >= 2 << 20;
        let next = if large { (&raw const alone).cast() } else { std::ptr::null() };
        let alloc_flags = VkMemoryAllocateFlagsInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            pNext: next,
            flags: VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
            deviceMask: 0,
        };
        let alloc_info = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: if bda {
                (&raw const alloc_flags).cast()
            } else {
                next
            },
            allocationSize: reqs.size,
            memoryTypeIndex: mem_type,
        };
        let mut memory = VK_NULL_HANDLE;
        crate::footprint::buffer();
        let res = unsafe {
            (self.dev.allocate_memory)(self.device, &alloc_info, std::ptr::null(), &mut memory)
        };
        VkError::check("vkAllocateMemory", res)?;
        alloc.info.memory = memory;
        let res = unsafe { (self.dev.bind_buffer_memory)(self.device, buffer, memory, 0) };
        VkError::check("vkBindBufferMemory", res)?;

        if (memory_props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0 {
            let mut ptr: *mut c_void = std::ptr::null_mut();
            let res =
                unsafe { (self.dev.map_memory)(self.device, memory, 0, VK_WHOLE_SIZE, 0, &mut ptr) };
            VkError::check("vkMapMemory", res)?;
            alloc.info.mapped = ptr.cast();
        }
        if bda {
            let bda_info = VkBufferDeviceAddressInfo {
                sType: VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
                pNext: std::ptr::null(),
                buffer,
            };
            alloc.info.device_address = unsafe { (self.dev.get_buffer_device_address)(self.device, &bda_info) };
            super::memory::note_held(alloc.device_address, size, crate::footprint::Tag::buffer());
        }
        Ok(alloc)
    }

    pub(crate) fn with_title_submission<T>(
        &self,
        submit: impl FnOnce(bool, &[(VkSemaphore, u64)]) -> Result<T, VkError>,
    ) -> Result<T, VkError> {
        title_submission(
            self.title_provider.as_ref().is_ok_and(Provider::queues_bindings),
            &crate::console_side::lanes_stopped,
            &|| self.card_waits(),
            &|sem, val| self.wait_card(sem, val),
            submit,
        )
    }

    pub(super) fn um_anchor(&self) -> Result<VkDeviceMemory, VkError> {
        match self.um_anchor.get_or_init(|| {
            let mem_type = self
                .find_memory_type(
                    u32::MAX,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                )
                .ok_or_else(|| {
                    VkError::Unsupported("no host-visible memory type for radv_um anchor".into())
                })?;

            let handle_type = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

            let export = VkExportMemoryAllocateInfo {
                sType: VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
                pNext: std::ptr::null(),
                handleTypes: handle_type,
            };
            let alloc = VkMemoryAllocateInfo {
                sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                pNext: if self.extensions.external_memory {
                    (&raw const export).cast()
                } else {
                    std::ptr::null()
                },
                allocationSize: 64 << 10,
                memoryTypeIndex: mem_type,
            };
            let mut mem = VK_NULL_HANDLE;
            crate::footprint::site(crate::footprint::Site::Anchor);
            let res = unsafe {
                (self.dev.allocate_memory)(self.device, &alloc, std::ptr::null(), &mut mem)
            };
            VkError::check("vkAllocateMemory(radv_um anchor)", res)?;
            Ok(mem)
        }) {
            Ok(mem) => Ok(*mem),
            Err(e) => Err(e.clone()),
        }
    }

    pub fn on_cpu(&self) -> bool {
        self.device_name.contains("llvmpipe")
    }

    pub fn declare_identity_space(
        &self,
        base_addr: usize,
        size: usize,
        check_bvh64: bool,
    ) -> Result<bool, VkError> {
        let anchor = self.um_anchor()?;
        self.alias_map(
            anchor,
            0,
            size as u64,
            base_addr as *mut c_void,
            0,
            VK_MEMORY_ALIAS_SPACE_BIT_RADV | VK_MEMORY_ALIAS_IDENTITY_BIT_RADV,
        )?;
        let has_bvh64 = if check_bvh64 {
            self.probe_bvh64()
        } else {
            false
        };
        Ok(has_bvh64)
    }

    pub fn um_caps(&self) -> UmCaps {
        self.um_caps
    }

    pub fn probe_bvh64(&self) -> bool {
        self.um_caps.bvh64
    }

    pub fn alias_map(
        &self,
        memory: VkDeviceMemory,
        offset: u64,
        size: u64,
        address: *mut c_void,
        alias_size: u64,
        protection: u32,
    ) -> Result<*mut c_void, VkError> {
        let mut out: *mut c_void = std::ptr::null_mut();
        self.um_tag(memory, VkUmTagRADV { offset, size, pAddress: address, aliasSize: alias_size, protection, unmap: 0, ppData: &mut out })?;
        Ok(out)
    }

    /// In ABI 2 the tag's CPU maps and the card's view are separate (`radv_um.h`):
    /// `alias_map` reaches the CPU, this reaches the card, and a title range needs both. On a
    /// driver whose facts are ABI 1, or on `VK_LAYER_PENGVIN_um`, the tag already shows the range
    /// to the card and this does nothing.
    pub fn alias_bind(
        &self,
        memory: Option<VkDeviceMemory>,
        offset: u64,
        size: u64,
        address: *mut c_void,
    ) -> Result<(), VkError> {
        let Some(bind) = crate::vk::ffi::unified_memory_bind(self.inst.get_device_proc_addr, self.device) else {
            return Ok(());
        };
        let (pool, flags) = match memory {
            Some(memory) => (memory, VK_UNIFIED_MEMORY_BIND_DEVICE_MEMORY_BIT_PENGVIN),
            None => (0, 0),
        };
        let entry = VkUnifiedMemoryBindPENGVIN { address: address as u64, size, pool, offset, flags, _pad: 0 };
        let mut failed = 0u32;
        VkError::check("vkBindUnifiedMemoryPENGVIN", unsafe {
            bind(self.device, 1, &entry, VK_UNIFIED_MEMORY_EFFECT_NOW_PENGVIN, &mut failed)
        })
    }

    pub fn alias_unmap(
        &self,
        memory: VkDeviceMemory,
        address: *mut c_void,
        size: u64,
        protection: u32,
    ) -> Result<(), VkError> {
        self.um_tag(memory, VkUmTagRADV { offset: 0, size: 0, pAddress: address, aliasSize: size, protection, unmap: 1, ppData: std::ptr::null_mut() })
    }

    pub fn gfx11_5(&self) -> bool {
        self.driver_id == VK_DRIVER_ID_MESA_RADV
            && self.um_caps.features.is_some_and(|f| f.gfx_version == 0x0b05)
    }

    pub fn host(&self) -> &super::host::Host {
        self.host.get_or_init(|| super::host::Host::resolve(self))
    }

    pub fn title_provider(&self) -> Result<&Provider, &Refusal> {
        self.title_provider.as_ref()
    }

    pub fn sparse_queue(&self) -> Option<&VkQueueHandle> {
        self.sparse_queue.as_ref()
    }

    pub fn arena_facts(&self) -> Option<ArenaFacts> {
        self.arena_facts
    }

    #[cfg(test)]
    pub(super) fn arena_host(&self) -> Option<arena::On<'_>> {
        Some(arena::On {
            device: self.device,
            dev: &self.dev,
            get_device_proc_addr: self.inst.get_device_proc_addr,
            queue: self.sparse_queue.clone()?,
            copy: self.transfer_queue.clone(),
            families: &self.shared_families,
            memory: &self.memory_properties,
            acceleration_structure: self.extensions.acceleration_structure,
            capture_replay: false,
            holes: &[],
            shared: false,
            home_type: None,
        })
    }

    pub fn card_waits(&self) -> Result<super::provider::CardWaits, VkResult> {
        let lanes = &crate::console_side::lane_points;
        self.title_provider()
            .map_or(Ok(super::provider::CardWaits::Ready(Vec::new())), |provider| {
                provider.card_waits(lanes)
            })
    }

    pub fn standing_waits(&self) -> Vec<(VkSemaphore, u64)> {
        self.title_provider()
            .map_or_else(|_| Vec::new(), super::provider::Provider::standing_waits)
    }

    pub fn wait_card(&self, semaphore: VkSemaphore, value: u64) -> Result<(), VkResult> {
        let info = VkSemaphoreWaitInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            semaphoreCount: 1,
            pSemaphores: &semaphore,
            pValues: &value,
        };
        let waited = wait_gpu(u64::MAX, "VK_ERROR_DEVICE_LOST waiting for card memory", |ns| unsafe {
            (self.dev.wait_semaphores)(self.device, &info, ns)
        });
        if waited == VK_SUCCESS {
            Ok(())
        } else {
            Err(waited)
        }
    }

    pub fn card_waits_unlocked(&self) -> Result<Vec<(VkSemaphore, u64)>, VkResult> {
        loop {
            match self.card_waits()? {
                super::provider::CardWaits::Ready(waits) => return Ok(waits),
                super::provider::CardWaits::Wait(sem, val) => self.wait_card(sem, val)?,
            }
        }
    }

    pub fn cmd_wait_memory(&self, cmd: VkCommandBuffer, wait: VkUmWaitTagRADV) -> Result<(), VkError> {
        if let Ok(provider) = self.title_provider() && let Some(record) = provider.memory_wait() {
            return VkError::check("vkCmdWaitUnifiedMemoryPENGVIN", unsafe { record(super::tape::driver(cmd), &wait) });
        }
        let set_tag = self
            .dev
            .set_debug_utils_object_tag
            .ok_or_else(|| VkError::Unsupported("vkSetDebugUtilsObjectTagEXT not available".into()))?;
        let info = VkDebugUtilsObjectTagInfoEXT {
            sType: VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_TAG_INFO_EXT,
            pNext: std::ptr::null(),
            objectType: VK_OBJECT_TYPE_COMMAND_BUFFER,
            objectHandle: super::tape::driver(cmd) as u64,
            tagName: VK_UM_WAIT_TAG_RADV,
            tagSize: size_of::<VkUmWaitTagRADV>(),
            pTag: (&raw const wait).cast(),
        };
        VkError::check("vkSetDebugUtilsObjectTagEXT(radv_um wait)", unsafe { set_tag(self.device, &info) })
    }

    pub fn clock_write(&self) -> bool {
        self.um_caps.timestamp
    }

    pub fn cmd_write_clock(&self, cmd: VkCommandBuffer, address: u64) -> Result<(), VkError> {
        let set_tag = self
            .dev
            .set_debug_utils_object_tag
            .ok_or_else(|| VkError::Unsupported("vkSetDebugUtilsObjectTagEXT not available".into()))?;
        if !self.clock_write() {
            return Err(VkError::Unsupported(
                "this RADV build does not answer the radv_um timestamp tag".into(),
            ));
        }
        let device = self.device;
        let write = move |cmd: VkCommandBuffer| {
            let tag = VkUmTimestampTagRADV { address };
            let info = VkDebugUtilsObjectTagInfoEXT {
                sType: VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_TAG_INFO_EXT,
                pNext: std::ptr::null(),
                objectType: VK_OBJECT_TYPE_COMMAND_BUFFER,
                objectHandle: cmd as u64,
                tagName: VK_UM_TIMESTAMP_TAG_RADV,
                tagSize: size_of::<VkUmTimestampTagRADV>(),
                pTag: (&raw const tag).cast(),
            };
            unsafe { set_tag(device, &info) }
        };
        if address.is_multiple_of(8) && super::tape::writes(cmd) {
            super::tape::run(cmd, move |cmd| {
                let _ = write(cmd);
            });
            return Ok(());
        }
        VkError::check("vkSetDebugUtilsObjectTagEXT(radv_um timestamp)", write(super::tape::driver(cmd)))
    }

    fn um_tag(&self, memory: VkDeviceMemory, tag: VkUmTagRADV) -> Result<(), VkError> {
        let set_tag = self
            .dev
            .set_debug_utils_object_tag
            .ok_or_else(|| VkError::Unsupported("vkSetDebugUtilsObjectTagEXT not available".into()))?;
        let info = VkDebugUtilsObjectTagInfoEXT {
            sType: VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_TAG_INFO_EXT,
            pNext: std::ptr::null(),
            objectType: VK_OBJECT_TYPE_DEVICE_MEMORY,
            objectHandle: memory,
            tagName: VK_UM_TAG_RADV,
            tagSize: size_of::<VkUmTagRADV>(),
            pTag: (&raw const tag).cast(),
        };
        VkError::check("vkSetDebugUtilsObjectTagEXT(radv_um)", unsafe { set_tag(self.device, &info) })
    }

}

impl Drop for VkContext {
    fn drop(&mut self) {
        let _ = unsafe { (self.dev.device_wait_idle)(self.device) };
        super::warps::end(self);
        drop(self.ngx.take());
        if let Some(Some(backlog)) = self.backlog.take() {
            self.destroy_semaphore(backlog.into_inner().unwrap_or_else(|e| e.into_inner()).semaphore());
        }
        self.descriptors.destroy_all();
        if let Ok(Provider::Arena(memory)) = &self.title_provider {
            unsafe { memory.destroy() };
        }
        if let Some(Ok(anchor)) = self.um_anchor.get() {
            unsafe { (self.dev.free_memory)(self.device, *anchor, std::ptr::null()) };
        }
        if self.pipeline_cache != VK_NULL_HANDLE {
            unsafe {
                (self.dev.destroy_pipeline_cache)(self.device, self.pipeline_cache, std::ptr::null())
            };
        }
        if self.device != 0 {
            if pengvin_probe::ON {
                super::probe::release(self.device);
            }
            unsafe { (self.dev.destroy_device)(self.device, std::ptr::null()) };
        }
        if self.instance != 0 {
            unsafe { (self.inst.destroy_instance)(self.instance, std::ptr::null()) };
        }
    }
}


pub const MAX_FAMILY_QUEUES: u32 = 8;
pub const MAX_TRANSFER_QUEUES: u32 = 2;

struct QueuePlan {
    family_counts: Vec<(u32, u32)>,
    graphics: (u32, u32),
    compute: (u32, u32),
    transfer: (u32, u32),
    graphics_sparse: bool,
    spare: Option<u32>,
    arena: Option<(u32, u32)>,
}

impl QueuePlan {
    fn created(&self) -> Vec<(u32, u32)> {
        let mut counts = self.family_counts.clone();
        if let Some((family, index)) = self.arena {
            match counts.iter_mut().find(|(f, _)| *f == family) {
                Some((_, count)) => *count = (*count).max(index + 1),
                None => counts.push((family, index + 1)),
            }
        }
        counts
    }
}

const SPECIAL_QUEUES: u32 = 0x20 | 0x40 | 0x100;

fn shared_family_list(roles: [u32; 3], arena: Option<u32>) -> Vec<u32> {
    let mut f = roles.to_vec();
    f.extend(arena);
    f.sort_unstable();
    f.dedup();
    f
}

fn arena_queue(families: &[VkQueueFamilyProperties], taken: &[(u32, u32)]) -> Option<(u32, u32)> {
    let binds = |f: &VkQueueFamilyProperties| f.queueFlags & VK_QUEUE_SPARSE_BINDING_BIT != 0 && f.queueCount > 0;
    let binds_only = |f: &VkQueueFamilyProperties| {
        binds(f) && f.queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | SPECIAL_QUEUES) == 0
    };
    let taken_of = |family: usize| taken.iter().find(|&&(f, _)| f as usize == family).map_or(0, |&(_, n)| n);
    let own = families
        .iter()
        .enumerate()
        .find(|&(i, f)| binds_only(f) && taken_of(i) < f.queueCount)
        .map(|(i, _)| (i as u32, taken_of(i)));
    let shared = |fits: &dyn Fn(&VkQueueFamilyProperties) -> bool| {
        taken.iter().find(|&&(f, _)| families.get(f as usize).is_some_and(fits)).map(|&(f, _)| (f, 0))
    };
    own.or_else(|| shared(&binds_only)).or_else(|| shared(&binds))
}

/// Whether the card imports RAM as the arena does: for buffers of the arena's usage, at pointers
/// and sizes of whole pages of the pools' file.
fn imports_host_memory(
    lib: &VulkanLibrary,
    instance: VkInstance,
    inst: &VkInstanceFns,
    physical: VkPhysicalDevice,
    acceleration_structure: bool,
) -> bool {
    #[repr(C)]
    struct HostProperties {
        s_type: VkStructureType,
        next: *mut c_void,
        alignment: u64,
    }
    #[repr(C)]
    struct BufferInfo {
        s_type: VkStructureType,
        next: *const c_void,
        flags: VkFlags,
        usage: VkFlags,
        handle_type: VkFlags,
    }
    #[repr(C)]
    struct BufferProperties {
        s_type: VkStructureType,
        next: *mut c_void,
        features: VkFlags,
        export_from_imported: VkFlags,
        compatible: VkFlags,
    }
    type ExternalBuffer = unsafe extern "system" fn(VkPhysicalDevice, *const BufferInfo, *mut BufferProperties);
    const HOST_PROPERTIES: VkStructureType = 1_000_178_002;
    const EXTERNAL_BUFFER_INFO: VkStructureType = 1_000_071_002;
    const EXTERNAL_BUFFER_PROPERTIES: VkStructureType = 1_000_071_003;
    const HOST_ALLOCATION: VkFlags = 0x80;
    const IMPORTABLE: VkFlags = 0x4;
    const DEDICATED_ONLY: VkFlags = 0x1;
    let mut host = HostProperties { s_type: HOST_PROPERTIES, next: std::ptr::null_mut(), alignment: 0 };
    let mut props2 = VkPhysicalDeviceProperties2 {
        sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        pNext: (&raw mut host).cast(),
        properties: unsafe { std::mem::zeroed() },
    };
    unsafe { (inst.get_physical_device_properties2)(physical, &mut props2) };
    let Some(external) = (unsafe { lib.load_instance_fn::<ExternalBuffer>(instance, c"vkGetPhysicalDeviceExternalBufferProperties") }) else {
        return false;
    };
    let info = BufferInfo {
        s_type: EXTERNAL_BUFFER_INFO,
        next: std::ptr::null(),
        flags: VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT,
        usage: super::arena::usage(acceleration_structure),
        handle_type: HOST_ALLOCATION,
    };
    let mut buffer = BufferProperties {
        s_type: EXTERNAL_BUFFER_PROPERTIES,
        next: std::ptr::null_mut(),
        features: 0,
        export_from_imported: 0,
        compatible: 0,
    };
    unsafe { external(physical, &info, &mut buffer) };
    // The pools' file maps at any page, and their sizes are whole pages.
    let fits = host.alignment.is_power_of_two() && host.alignment <= 4096;
    let takes = buffer.features & IMPORTABLE != 0 && buffer.features & DEDICATED_ONLY == 0;
    if !(fits && takes) {
        tracing::info!(
            alignment = host.alignment,
            features = buffer.features,
            "the card cannot read the title's heaps from RAM: they stay on it"
        );
    }
    fits && takes
}

fn probe_clock_for(extension: &'static std::ffi::CStr, domains: &[i32]) -> Option<&'static std::ffi::CStr> {
    if !domains.contains(&VK_TIME_DOMAIN_DEVICE_KHR)
        || !domains.contains(&VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR)
    {
        return None;
    }
    if extension == c"VK_KHR_calibrated_timestamps" {
        Some(c"vkGetCalibratedTimestampsKHR")
    } else if extension == c"VK_EXT_calibrated_timestamps" {
        Some(c"vkGetCalibratedTimestampsEXT")
    } else {
        None
    }
}

fn time_domains_of(
    lib: &VulkanLibrary,
    instance: VkInstance,
    physical: VkPhysicalDevice,
    name: &std::ffi::CStr,
) -> Option<Vec<i32>> {
    type Domains = unsafe extern "system" fn(VkPhysicalDevice, *mut u32, *mut i32) -> VkResult;
    let domains = unsafe { lib.load_instance_fn::<Domains>(instance, name) }?;
    let mut count = 0;
    if unsafe { domains(physical, &mut count, std::ptr::null_mut()) } != VK_SUCCESS || count == 0 {
        return None;
    }
    let mut values = vec![-1; count as usize];
    if unsafe { domains(physical, &mut count, values.as_mut_ptr()) } != VK_SUCCESS {
        return None;
    }
    values.truncate(count as usize);
    Some(values)
}

fn queue_families(physical: VkPhysicalDevice, inst: &VkInstanceFns) -> Vec<VkQueueFamilyProperties> {
    let query = inst.get_physical_device_queue_family_properties;
    let mut count = 0;
    unsafe { query(physical, &mut count, std::ptr::null_mut()) };
    let mut families = vec![VkQueueFamilyProperties::default(); count as usize];
    if count > 0 {
        unsafe { query(physical, &mut count, families.as_mut_ptr()) };
        families.truncate(count as usize);
    }
    families
}

fn plan_from_families(
    families: &[VkQueueFamilyProperties],
    facts: QueueFacts,
    framegen_present_wanted: bool,
) -> Result<QueuePlan, VkError> {
    let gfx_family = families
        .iter()
        .position(|f| (f.queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0 && f.queueCount > 0)
        .ok_or_else(|| VkError::Unsupported("physical device has no graphics queue family".into()))?
        as u32;

    let dedicated_compute = if facts.compute_queues == 0 {
        None
    } else {
        families.iter().position(|f| {
            (f.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0
                && (f.queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0
                && f.queueCount > 0
        })
    };

    let dedicated_transfer = families.iter().position(|f| {
        let g = f.minImageTransferGranularity;
        (f.queueFlags & VK_QUEUE_TRANSFER_BIT) != 0
            && [g.width, g.height, g.depth] == [1, 1, 1]
            && (f.queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == 0
            && f.queueCount > 0
    });

    let mut family_counts: Vec<(u32, u32)> = vec![(gfx_family, 1)];
    let graphics = (gfx_family, 0);
    let compute = match dedicated_compute {
        Some(f) => {
            let cap = if facts.single_active_compute_queue { 1 + u32::from(framegen_present_wanted) } else { facts.compute_queues };
            family_counts.push((f as u32, families[f].queueCount.min(cap)));
            (f as u32, 0)
        }
        None => graphics,
    };
    let transfer = match dedicated_transfer {
        Some(f) => {
            let leaves_one = families[f].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT != 0 && families[f].queueCount > 1;
            let cap = if facts.provider_takes_a_queue && leaves_one {
                1
            } else {
                MAX_TRANSFER_QUEUES
            };
            family_counts.push((f as u32, families[f].queueCount.min(cap)));
            (f as u32, 0)
        }
        None => compute,
    };

    let arena = facts.provider_takes_a_queue.then(|| arena_queue(families, &family_counts)).flatten();
    let spare = families
        .iter()
        .enumerate()
        .position(|(i, f)| {
            f.queueCount > 0
                && f.queueFlags & SPECIAL_QUEUES == 0
                && !family_counts.iter().any(|&(u, _)| u == i as u32)
                && arena.is_none_or(|(u, _)| u != i as u32)
        })
        .map(|i| i as u32);
    Ok(QueuePlan {
        family_counts,
        spare,
        arena,
        graphics,
        compute,
        transfer,
        graphics_sparse: families[gfx_family as usize].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT != 0,
    })
}

fn lane_queues(plan: &QueuePlan) -> Vec<(u32, u32)> {
    let mut lanes = vec![plan.graphics];
    for family in [plan.compute.0, plan.transfer.0] {
        if family == plan.graphics.0 || lanes.iter().any(|&(f, _)| f == family) {
            continue;
        }
        let count = plan.family_counts.iter().find(|&&(f, _)| f == family).map_or(0, |&(_, n)| n);
        lanes.extend((0..count).map(|index| (family, index)));
    }
    lanes
}

pub const URGENT_QUEUE_INDEX: u32 = 3;
pub const URGENT_MIN_COMPUTE_QUEUES: usize = URGENT_QUEUE_INDEX as usize + 1;

fn kept_lane_of(
    lanes: &[(u32, u32)],
    graphics_family: u32,
    compute_family: u32,
    single_active_compute_queue: bool,
    framegen_present_wanted: bool,
) -> Option<usize> {
    if compute_family == graphics_family {
        return None;
    }
    let count = lanes.iter().filter(|&&(f, _)| f == compute_family).count();
    if single_active_compute_queue {
        return (framegen_present_wanted && count >= 2)
            .then(|| lanes.iter().position(|&q| q == (compute_family, 1)))
            .flatten();
    }
    if count < URGENT_MIN_COMPUTE_QUEUES {
        return None;
    }
    lanes.iter().position(|&q| q == (compute_family, URGENT_QUEUE_INDEX))
}

pub(crate) fn buffer_create_info(size: u64, usage: VkFlags, families: &[u32], next: *const c_void) -> VkBufferCreateInfo {
    VkBufferCreateInfo {
        sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        pNext: next,
        flags: 0,
        size,
        usage,
        sharingMode: if families.len() > 1 { VK_SHARING_MODE_CONCURRENT } else { VK_SHARING_MODE_EXCLUSIVE },
        queueFamilyIndexCount: families.len() as u32,
        pQueueFamilyIndices: families.as_ptr(),
    }
}

fn shared_queue<T: Clone>(table: &mut Vec<((u32, u32), T)>, key: (u32, u32), make: impl FnOnce() -> T) -> T {
    if let Some((_, existing)) = table.iter().find(|(k, _)| *k == key) {
        return existing.clone();
    }
    let made = make();
    table.push((key, made.clone()));
    made
}

fn extensions(
    op: &'static str,
    read: impl FnMut(&mut u32, *mut VkExtensionProperties) -> VkResult,
) -> Result<HashMap<String, u32>, VkError> {
    Ok(VkError::enumerate(op, read)?.into_iter().map(|entry| {
        let name = unsafe { CStr::from_ptr(entry.extensionName.as_ptr()) };
        (name.to_string_lossy().into_owned(), entry.specVersion)
    }).collect())
}

fn enumerate_instance_extensions(lib: &VulkanLibrary) -> Result<HashMap<String, u32>, VkError> {
    let f: PFN_vkEnumerateInstanceExtensionProperties = unsafe {
        lib.load_instance_fn(0, c"vkEnumerateInstanceExtensionProperties")
            .ok_or_else(|| {
                VkError::Loader("missing vkEnumerateInstanceExtensionProperties".into())
            })?
    };
    extensions("vkEnumerateInstanceExtensionProperties", |count, out| unsafe {
        f(std::ptr::null(), count, out)
    })
}

/// `vendor:device` in hex (`1002:744c`), as `driver.gpu` holds it.
pub fn parse_gpu(text: &str) -> Option<(u32, u32)> {
    let (vendor, device) = text.trim().split_once(':')?;
    let hex = |part: &str| u32::from_str_radix(part.trim().trim_start_matches("0x"), 16).ok();
    Some((hex(vendor)?, hex(device)?))
}

/// A card Vulkan can play on, for the launcher's picker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Adapter {
    pub vendor: u32,
    pub device: u32,
    pub name: String,
    pub integrated: bool,
    pub local_vram_mib: u64,
    /// The engine's own preference: a discrete card over an integrated one, then the most card memory.
    pub preference: u64,
}

/// Every Vulkan 1.3 card the system driver shows, best first by the same preference a run uses when none is named.
/// shortcut: two cards of one model share `vendor:device`, so only the first of them can be picked; add the PCI
/// bus address (VK_EXT_pci_bus_info) when someone has two.
pub fn adapters() -> Vec<Adapter> {
    let Ok(lib) = VulkanLibrary::load() else { return Vec::new() };
    let Some(create_instance) = (unsafe { lib.load_instance_fn::<PFN_vkCreateInstance>(0, c"vkCreateInstance") }) else {
        return Vec::new();
    };
    let app_info = VkApplicationInfo {
        sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        pNext: std::ptr::null(),
        pApplicationName: c"PengVIn launcher".as_ptr(),
        applicationVersion: 1,
        pEngineName: c"pengvin-gpu".as_ptr(),
        engineVersion: 1,
        apiVersion: VK_API_VERSION_1_3,
    };
    let info = VkInstanceCreateInfo {
        sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        pApplicationInfo: &app_info,
        enabledLayerCount: 0,
        ppEnabledLayerNames: std::ptr::null(),
        enabledExtensionCount: 0,
        ppEnabledExtensionNames: std::ptr::null(),
    };
    let mut instance: VkInstance = 0;
    if unsafe { create_instance(&info, std::ptr::null(), &mut instance) } != VK_SUCCESS {
        return Vec::new();
    }
    let Ok((instance, inst)) = instance_fns(&lib, instance) else { return Vec::new() };
    let mut seen = HashSet::new();
    physical_devices(instance.0, &inst).unwrap_or_default().iter()
        .filter_map(Physical::adapter)
        .filter(|a| seen.insert((a.vendor, a.device)))
        .collect()
}

fn instance_fns(lib: &VulkanLibrary, instance: VkInstance) -> Result<(Pending, VkInstanceFns), VkError> {
    let inst = VkInstanceFns::load(lib, instance).map_err(|why| {
        if let Some(destroy) = unsafe { lib.load_instance_fn::<PFN_vkDestroyInstance>(instance, c"vkDestroyInstance") } {
            unsafe { destroy(instance, std::ptr::null()) };
        }
        VkError::Loader(why)
    })?;
    Ok((Pending(instance, inst.destroy_instance), inst))
}

pub(super) fn device_handles(instance: VkInstance, inst: &VkInstanceFns) -> Result<Vec<VkPhysicalDevice>, VkError> {
    let devices = VkError::enumerate("vkEnumeratePhysicalDevices", |count, out| unsafe {
        (inst.enumerate_physical_devices)(instance, count, out)
    })?;
    if devices.is_empty() {
        return Err(VkError::Unsupported("no Vulkan physical devices found".into()));
    }
    Ok(devices)
}

fn physical_devices(instance: VkInstance, inst: &VkInstanceFns) -> Result<Vec<Physical>, VkError> {
    let mut cards = Vec::new();
    for device in device_handles(instance, inst)? {
        let mut props = VkPhysicalDeviceProperties::default();
        unsafe { (inst.get_physical_device_properties)(device, &mut props) };
        if props.api_version < VK_API_VERSION_1_3 { continue; }
        let mut memory = unsafe { std::mem::zeroed() };
        unsafe { (inst.get_physical_device_memory_properties)(device, &mut memory) };
        cards.push(Physical { device, props, memory });
    }
    cards.sort_by_key(|p| std::cmp::Reverse(p.preference()));
    Ok(cards)
}

static QUEUE_CUTS: &[(pengvin_core::cuts::Cut, &str)] = &[
    (pengvin_core::cuts::Cut::new(5), "queue-own-order"),
    (pengvin_core::cuts::Cut::new(6), "queue-card-waits"),
    (pengvin_core::cuts::Cut::new(7), "queue-empty-batches"),
    (pengvin_core::cuts::Cut::new(8), "queue-blank-lists"),
    (pengvin_core::cuts::Cut::new(9), "queue-joined-lists"),
];

fn device_name(props: &VkPhysicalDeviceProperties) -> String {
    let bytes = bytemuck::cast_slice::<_, u8>(&props.device_name);
    let len = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..len]).into_owned()
}

type WatchCuts = unsafe extern "system" fn(VkDevice, *const u64);

static DRIVER_CUTS: &[(pengvin_core::cuts::Cut, &str)] = &[
    (pengvin_core::cuts::Cut::new(25), "barriers-exact-flush"),
    (pengvin_core::cuts::Cut::new(30), "clears-linear"),
    (pengvin_core::cuts::Cut::new(31), "clears-copy"),
    (pengvin_core::cuts::Cut::new(33), "clears-pixel"),
    (pengvin_core::cuts::Cut::new(37), "rows-wave-region"),
    (pengvin_core::cuts::Cut::new(41), "shadows-engines"),
    (pengvin_core::cuts::Cut::new(50), "packets-context"),
    (pengvin_core::cuts::Cut::new(51), "packets-base"),
    (pengvin_core::cuts::Cut::new(52), "packets-registers"),
    (pengvin_core::cuts::Cut::new(70), "targets-hiz-events"),
    (pengvin_core::cuts::Cut::new(71), "targets-hiz-stencil"),
    (pengvin_core::cuts::Cut::new(72), "targets-export-order"),
    (pengvin_core::cuts::Cut::new(73), "targets-depth-bins"),
    (pengvin_core::cuts::Cut::new(74), "targets-dispatch-split"),
    (pengvin_core::cuts::Cut::new(80), "groups-joined"),
    (pengvin_core::cuts::Cut::new(81), "groups-tiles"),
    (pengvin_core::cuts::Cut::new(105), "rays-walk"),
];

static DEVICE_FAULT: OnceLock<(VkDevice, PFN_vkGetDeviceFaultInfoEXT, u64)> = OnceLock::new();

pub fn fault_window(reported: u64, precision: u64) -> (u64, u64) {
    let mask = precision.max(1).next_power_of_two() - 1;
    let start = reported & !mask;
    (start, (reported | mask) - start + 1)
}

fn keep_fault(binary: &[u8]) {
    let when = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |since| since.as_secs());
    let path = crate::settings::settings().cache.join(format!("gpu-fault-{when}.nv-gpudmp"));
    match std::fs::write(&path, binary) {
        Ok(()) => tracing::error!(path = %path.display(), bytes = binary.len(), "device fault: the driver's own report is kept"),
        Err(why) => tracing::error!(%why, path = %path.display(), "device fault: the driver's own report could not be kept"),
    }
}

static ON_FAULT: OnceLock<fn(&str)> = OnceLock::new();
static ON_LOST: OnceLock<fn()> = OnceLock::new();
static DESCRIBE: OnceLock<(VkDevice, Describe)> = OnceLock::new();

type Describe = unsafe extern "system" fn(VkDevice, u64, *mut c_char, usize) -> usize;
type Watch = unsafe extern "system" fn(VkDevice, i32);

static ADDRESS_WATCH: OnceLock<(VkDevice, Watch)> = OnceLock::new();
static ADDRESS_NOTES: OnceLock<std::fs::File> = OnceLock::new();

pub fn watch_addresses(notes: std::fs::File) {
    let _ = ADDRESS_NOTES.set(notes);
    connect_address_watch();
}

fn connect_address_watch() {
    use std::os::fd::AsRawFd;
    if let (Some(&(device, watch)), Some(file)) = (ADDRESS_WATCH.get(), ADDRESS_NOTES.get()) {
        unsafe { watch(device, file.as_raw_fd()) };
    }
}

type Faults = (Vec<(u32, u64)>, Vec<(u64, u64)>);

static TOLD_FAULTS: std::sync::Mutex<Faults> = std::sync::Mutex::new((Vec::new(), Vec::new()));

pub fn told_faults() -> Faults {
    std::mem::take(&mut *TOLD_FAULTS.lock().unwrap_or_else(|e| e.into_inner()))
}

pub fn on_lost(then: fn()) {
    let _ = ON_LOST.set(then);
}

pub fn describe_address(at: u64) -> Option<String> {
    let &(device, describe) = DESCRIBE.get()?;
    let mut said = vec![0u8; 4096];
    let len = unsafe { describe(device, at, said.as_mut_ptr().cast(), said.len()) };
    said.truncate(len.min(4096));
    Some(String::from_utf8_lossy(&said).trim_end().to_owned())
}

pub fn on_fault(tell: fn(&str)) {
    let _ = ON_FAULT.set(tell);
}

/// Each address to look up: the driver's index for it, the address, its precision, and the alias it was decoded
/// from when it is not the reported address itself.
pub type FaultLookup = (usize, u64, u64, Option<pengvin_core::diagnostics::gpu::Alias>);

/// Tells `note` whether each page of the title the card faulted on was mapped for it.
pub fn report_device_fault(
    facts: &mut pengvin_core::diagnostics::gpu::Vulkan,
    note: impl Fn(String),
) -> Vec<FaultLookup> {
    use pengvin_core::diagnostics::gpu;
    if let Some(lost) = ON_LOST.get() {
        lost();
    }
    let Some(&(device, get, shadow_mask)) = DEVICE_FAULT.get() else {
        tracing::warn!("device fault: VK_EXT_device_fault is not enabled, nothing to ask the driver");
        facts.device_fault = gpu::DeviceFault::Unsupported;
        return Vec::new();
    };
    facts.device_fault = gpu::DeviceFault::Failed;
    let mut counts = VkDeviceFaultCountsEXT {
        sType: VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT,
        pNext: std::ptr::null_mut(),
        addressInfoCount: 0,
        vendorInfoCount: 0,
        vendorBinarySize: 0,
    };
    let res = unsafe { get(device, &mut counts, std::ptr::null_mut()) };
    if res < 0 {
        tracing::error!(res, "device fault: vkGetDeviceFaultInfoEXT (counts) failed");
        return Vec::new();
    }
    let mut binary = Vec::<u8>::new();
    if binary.try_reserve_exact(counts.vendorBinarySize as usize).is_err() {
        tracing::error!(bytes = counts.vendorBinarySize, "device fault: no memory for the driver report");
        return Vec::new();
    }
    let mut addresses = vec![VkDeviceFaultAddressInfoEXT::default(); counts.addressInfoCount as usize];
    let mut vendors = vec![
        VkDeviceFaultVendorInfoEXT { description: [0; 256], vendorFaultCode: 0, vendorFaultData: 0 };
        counts.vendorInfoCount as usize
    ];
    let mut info = VkDeviceFaultInfoEXT {
        sType: VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT,
        pNext: std::ptr::null_mut(),
        description: [0; 256],
        pAddressInfos: addresses.as_mut_ptr(),
        pVendorInfos: vendors.as_mut_ptr(),
        pVendorBinaryData: if binary.capacity() == 0 {
            std::ptr::null_mut()
        } else {
            binary.as_mut_ptr().cast()
        },
    };
    let res = unsafe { get(device, &mut counts, &mut info) };
    if res >= 0 {
        facts.device_fault = gpu::DeviceFault::Reported;
        facts.addresses_reported = counts.addressInfoCount;
        facts.vendor_records = counts.vendorInfoCount;
        facts.vendor_binary = counts.vendorBinarySize != 0;
        let mut instructions: Vec<u64> = addresses
            .iter()
            .take(counts.addressInfoCount as usize)
            .filter(|a| gpu::Access::of(a.addressType).is_instruction())
            .map(|a| a.reportedAddress)
            .collect();
        instructions.sort_unstable();
        instructions.dedup();
        instructions.truncate(gpu::INSTRUCTIONS);
        let lowest = instructions.first().copied().unwrap_or_default();
        facts.instruction_offsets = instructions.into_iter().map(|at| at - lowest).collect();
    }
    if res >= 0 {
        *TOLD_FAULTS.lock().unwrap_or_else(|e| e.into_inner()) = (
            addresses.iter().take(counts.addressInfoCount as usize).take(16).map(|a| (a.addressType, a.reportedAddress)).collect(),
            vendors.iter().take(counts.vendorInfoCount as usize).take(16).map(|v| (v.vendorFaultCode, v.vendorFaultData)).collect(),
        );
    }
    let text = |c: &[c_char; 256]| unsafe { std::ffi::CStr::from_ptr(c.as_ptr()) }.to_string_lossy().into_owned();
    tracing::error!(
        res,
        addresses = counts.addressInfoCount,
        vendor_records = counts.vendorInfoCount,
        description = %text(&info.description),
        "device fault: what the driver says about the loss (VK_EXT_device_fault)"
    );
    let mut named = Vec::new();
    for (index, a) in addresses.iter().take(counts.addressInfoCount as usize).enumerate() {
        let access = gpu::Access::of(a.addressType);
        tracing::error!(
            kind = access.text(),
            address = format_args!("{:#x}", a.reportedAddress),
            precision = a.addressPrecision,
            "device fault: an address the driver names"
        );
        let rewrite = if access == gpu::Access::ReadInvalid {
            super::smem_shadow::smem_shadow_target(a.reportedAddress, a.addressPrecision, shadow_mask)
        } else {
            None
        };
        if res >= 0 && facts.addresses.len() < gpu::ADDRESSES {
            facts.addresses.push(gpu::FaultAddress {
                access,
                precision_bits: a.addressPrecision.max(1).next_power_of_two().trailing_zeros() as u8,
                rewrite: rewrite.map(|t| gpu::Rewrite { alias: t.kind.fact(), position: t.position.fact() }),
            });
        }
        if let Some(t) = rewrite {
            tracing::error!(
                address = format_args!("{:#x}", a.reportedAddress),
                precision = a.addressPrecision,
                "device fault: if this was a scalar load, possible {} of {:#x}+{:#x}, {}; looking up the reported address and that one",
                t.kind.text(),
                t.start,
                t.len,
                t.position.text()
            );
        }
        if res >= 0
            && matches!(
                access,
                gpu::Access::ReadInvalid | gpu::Access::WriteInvalid | gpu::Access::ExecuteInvalid
            )
        {
            named.extend(
                super::smem_shadow::lookups(a.reportedAddress, a.addressPrecision, rewrite)
                    .into_iter()
                    .map(|(at, precision, alias)| (index, at, precision, alias)),
            );
            let page = rewrite.map_or(fault_window(a.reportedAddress, a.addressPrecision).0, |t| t.start) as usize;
            if let Some(mapped) = crate::um::card_mapped(page) {
                tracing::error!(
                    address = format_args!("{page:#x}"),
                    now = %crate::um::tell_now(page),
                    "device fault: what the title's memory shows there"
                );
                let mapped = if mapped { "mapped" } else { "not mapped" };
                note(format!("GPU lost at {page:#x}: {mapped} for the GPU"));
            }
        }
    }
    for v in vendors.iter().take(counts.vendorInfoCount as usize) {
        tracing::error!(
            code = format_args!("{:#x}", v.vendorFaultCode),
            data = format_args!("{:#x}", v.vendorFaultData),
            description = %text(&v.description),
            "device fault: a vendor record"
        );
    }
    if let Some(tell) = ON_FAULT.get() {
        let mut said = format!("the driver on the loss: {}", text(&info.description));
        for a in addresses.iter().take(counts.addressInfoCount as usize) {
            let _ = write!(
                said,
                "\nthe driver on the loss: {} at {:#x}, precision {:#x}",
                gpu::Access::of(a.addressType).text(),
                a.reportedAddress,
                a.addressPrecision
            );
        }
        for v in vendors.iter().take(counts.vendorInfoCount as usize) {
            let _ = write!(
                said,
                "\nthe driver on the loss: {} {:#x} {:#x}",
                text(&v.description),
                v.vendorFaultCode,
                v.vendorFaultData
            );
        }
        let windows: Vec<_> = named.iter().filter(|&&(_, addr, _, _)| addr != 0)
            .map(|&(_, addr, precision, _)| fault_window(addr, precision)).collect();
        for line in super::warps::matching_windows(&windows) {
            let _ = write!(said, "\n{line}");
        }
        tell(&said);
    }
    if res >= 0 && counts.vendorBinarySize != 0 {
        let bytes = (counts.vendorBinarySize as usize).min(binary.capacity());
        unsafe { binary.set_len(bytes) };
        keep_fault(&binary);
    }
    named
}

fn title_submission<T>(
    queued_bindings: bool,
    stopped: arena::Stopped<'_>,
    card_waits: &dyn Fn() -> Result<super::provider::CardWaits, VkResult>,
    wait_card: &dyn Fn(VkSemaphore, u64) -> Result<(), VkResult>,
    submit: impl FnOnce(bool, &[(VkSemaphore, u64)]) -> Result<T, VkError>,
) -> Result<T, VkError> {
    use std::ops::ControlFlow::{Break, Continue};
    use super::provider::CardWaits;

    if !queued_bindings {
        return submit(false, &[]);
    }
    let mut submit = Some(submit);
    loop {
        let mut outcome = Err(VkError::Vulkan("stop lanes for title memory", VK_ERROR_INITIALIZATION_FAILED));
        stopped(&mut |_| {
            outcome = match card_waits() {
                Ok(CardWaits::Ready(waits)) => {
                    submit.take().unwrap()(true, &waits).map(Break)
                }
                Ok(CardWaits::Wait(sem, val)) => Ok(Continue((sem, val))),
                Err(why) => Err(VkError::Vulkan("the feed's copies", why)),
            };
        })
        .map_err(|why| VkError::Vulkan("stop lanes for title memory", why))?;
        match outcome? {
            Break(held) => return Ok(held),
            Continue((sem, val)) => wait_card(sem, val)
                .map_err(|why| VkError::Vulkan("vkWaitSemaphores(feed)", why))?,
        }
    }
}

#[cfg(test)]
mod title_submission_tests {
    use super::*;
    use crate::vk::provider::CardWaits;

    #[test]
    fn driver_submits_directly_and_arena_keeps_lanes_stopped_until_completion() {
        let held = std::cell::Cell::new(false);
        let stopped = |submit: &mut dyn FnMut(&[(VkSemaphore, u64)])| {
            held.set(true);
            submit(&[]);
            held.set(false);
            Ok(())
        };
        let ready = || Ok(CardWaits::Ready(vec![(7, 9)]));
        let no_wait = |_, _| panic!("unexpected ring wait");
        for arena in [false, true] {
            title_submission(arena, &stopped, &ready, &no_wait, |wait, waits| {
                assert_eq!(held.get(), arena);
                assert_eq!(wait, arena);
                assert_eq!(waits, if arena { &[(7, 9)][..] } else { &[][..] });
                Ok(())
            })
            .unwrap();
            assert!(!held.get());
        }
        assert!(
            title_submission::<()>(
                true,
                &|_| Err(VK_ERROR_DEVICE_LOST),
                &ready,
                &no_wait,
                |_, _| panic!("submitted without stopping lanes")
            )
            .is_err()
        );
    }

    #[test]
    fn title_submission_releases_stopped_lanes_during_ring_full_wait() {
        let held = std::cell::Cell::new(false);
        let calls = std::cell::Cell::new(0);
        let waits = std::cell::Cell::new(0);
        let stopped = |submit: &mut dyn FnMut(&[(VkSemaphore, u64)])| {
            held.set(true);
            submit(&[]);
            held.set(false);
            Ok(())
        };
        let card_waits = || {
            assert!(held.get(), "card_waits runs with lanes stopped");
            let n = calls.get();
            calls.set(n + 1);
            if n == 0 {
                Ok(CardWaits::Wait(0xfeed, 1))
            } else {
                Ok(CardWaits::Ready(vec![(0xfeed, 2)]))
            }
        };
        let wait_card = |sem, val| {
            assert!(!held.get(), "lanes must be released during ring-full wait");
            assert_eq!((sem, val), (0xfeed, 1));
            waits.set(waits.get() + 1);
            Ok(())
        };
        let submitted = std::cell::Cell::new(0);
        title_submission(true, &stopped, &card_waits, &wait_card, |wait, card| {
            assert!(held.get());
            assert!(wait);
            assert_eq!(card, [(0xfeed, 2)]);
            submitted.set(submitted.get() + 1);
            Ok(())
        })
        .unwrap();
        assert_eq!((calls.get(), waits.get(), submitted.get()), (2, 1, 1));
    }
}

#[cfg(test)]
mod lane_plan_tests {
    use super::{URGENT_QUEUE_INDEX, shared_queue};


    use std::sync::{Arc, Mutex};

    const COMPUTE: u32 = 1;

    #[test]
    fn roles_naming_one_physical_queue_share_its_mutex() {
        let mut table: Vec<((u32, u32), Arc<Mutex<()>>)> = Vec::new();
        let mut made = 0;
        let mut fetch = |key| {
            shared_queue(&mut table, key, || {
                made += 1;
                Arc::new(Mutex::new(()))
            })
        };
        let compute_role = fetch((COMPUTE, 0));
        let lane_1 = fetch((COMPUTE, 0));
        let lane_4 = fetch((COMPUTE, URGENT_QUEUE_INDEX));
        assert!(Arc::ptr_eq(&compute_role, &lane_1));
        assert!(!Arc::ptr_eq(&lane_1, &lane_4));
        let _held = lane_1.lock().unwrap();
        assert!(compute_role.try_lock().is_err(), "the shared lock serializes both roles' submits");
        assert!(lane_4.try_lock().is_ok());
        drop(_held);
        assert_eq!(made, 2);
    }
}

mod shadow;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use pengvin_probe::Mutex;

use super::VkError;
use super::context::VkContext;
use super::ffi::*;
use super::memory::ImageMemory;
use crate::footprint::Site;

pub struct DedicatedImage {
    pub(super) ctx: &'static VkContext,
    pub image: VkImage,
    memory: VkDeviceMemory,
    pub allocation_bytes: u64,
    pub layers: u32,
}

struct SingleLevel {
    size: [u32; 2],
    format: VkFormat,
    usage: VkFlags,
    flags: VkFlags,
    kind: u32,
    samples: u32,
    layers: u32,
}

impl SingleLevel {
    fn allocate(
        self,
        ctx: &'static VkContext,
        families: &[u32],
        required: VkFlags,
        site: Site,
    ) -> Result<DedicatedImage, VkError> {
        let shared = families.len() > 1;
        let info = VkImageCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: self.flags,
            imageType: self.kind,
            format: self.format,
            extent: VkExtent3D { width: self.size[0], height: self.size[1], depth: 1 },
            mipLevels: 1,
            arrayLayers: self.layers,
            samples: self.samples,
            tiling: VK_IMAGE_TILING_OPTIMAL,
            usage: self.usage,
            sharingMode: if shared { VK_SHARING_MODE_CONCURRENT } else { VK_SHARING_MODE_EXCLUSIVE },
            queueFamilyIndexCount: if shared { families.len() as u32 } else { 0 },
            pQueueFamilyIndices: if shared { families.as_ptr() } else { std::ptr::null() },
            initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
        };
        let image = VkError::output("vkCreateImage", |out| unsafe {
            (ctx.dev.create_image)(ctx.device, &info, std::ptr::null(), out)
        })?;
        let mut needs = VkMemoryRequirements::default();
        unsafe { (ctx.dev.get_image_memory_requirements)(ctx.device, image, &mut needs) };
        let mut owned = DedicatedImage {
            ctx, image, memory: VK_NULL_HANDLE, allocation_bytes: needs.size, layers: self.layers,
        };
        let kind = ctx.find_memory_type(needs.memoryTypeBits, required, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
            .ok_or_else(|| VkError::Unsupported("no suitable memory type for image".into()))?;
        let alloc = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: std::ptr::null(),
            allocationSize: needs.size,
            memoryTypeIndex: kind,
        };
        crate::footprint::site(site);
        owned.memory = VkError::output("vkAllocateMemory", |out| unsafe {
            (ctx.dev.allocate_memory)(ctx.device, &alloc, std::ptr::null(), out)
        })?;
        VkError::check("vkBindImageMemory", unsafe {
            (ctx.dev.bind_image_memory)(ctx.device, image, owned.memory, 0)
        })?;
        Ok(owned)
    }
}

impl DedicatedImage {
    pub fn placeholder(
        ctx: &'static VkContext,
        kind: u32,
        layers: u32,
        samples: u32,
        format: VkFormat,
        flags: VkFlags,
        usage: VkFlags,
    ) -> Result<Self, VkError> {
        SingleLevel {
            size: [1, 1], format, usage, flags: VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | flags, kind, samples, layers,
        }.allocate(ctx, &ctx.shared_families, 0, Site::DescriptorHeap)
    }
}

impl Drop for DedicatedImage {
    fn drop(&mut self) {
        let ctx = self.ctx;
        unsafe {
            (ctx.dev.destroy_image)(ctx.device, self.image, std::ptr::null());
            if self.memory != VK_NULL_HANDLE {
                (ctx.dev.free_memory)(ctx.device, self.memory, std::ptr::null());
            }
        }
    }
}

pub(super) enum RenderUse {
    Capture,
    Composite,
    Sampled { usage: VkFlags, aspect: VkFlags, layers: u32 },
}

pub struct RenderImage {
    owned: DedicatedImage,
    pub view: VkImageView,
    pub(super) format: VkFormat,
    pub(super) size: [u32; 2],
    pub(super) aspect: VkFlags,
    pub(super) fresh: AtomicBool,
}

impl std::ops::Deref for RenderImage {
    type Target = DedicatedImage;

    fn deref(&self) -> &DedicatedImage {
        &self.owned
    }
}

impl RenderImage {
    pub(super) fn make(ctx: &'static VkContext, size: [u32; 2], format: VkFormat, target: RenderUse) -> Result<Self, VkError> {
        let (usage, aspect, layers, site) = match target {
            RenderUse::Capture => (
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT, 1, Site::Capture,
            ),
            RenderUse::Composite => (
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT, 1, Site::ComposeGrid,
            ),
            RenderUse::Sampled { usage, aspect, layers } => (usage | VK_IMAGE_USAGE_SAMPLED_BIT, aspect, layers, Site::FrameGeneration),
        };
        let families: &[u32] = if matches!(target, RenderUse::Sampled { .. } | RenderUse::Composite) { &ctx.shared_families } else { &[] };
        let owned = SingleLevel {
            size, format, usage, layers,
            flags: if format == VK_FORMAT_R8G8_SINT { VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT } else { 0 },
            kind: VK_IMAGE_TYPE_2D,
            samples: VK_SAMPLE_COUNT_1_BIT,
        }.allocate(ctx, families, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, site)?;
        let info = VkImageViewCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            image: owned.image,
            viewType: if layers > 1 { VK_IMAGE_VIEW_TYPE_2D_ARRAY } else { VK_IMAGE_VIEW_TYPE_2D },
            format,
            components: VkComponentMapping::default(),
            subresourceRange: VkImageSubresourceRange::whole(aspect, 1, layers),
        };
        let view = VkError::output("vkCreateImageView", |out| unsafe {
            (ctx.dev.create_image_view)(ctx.device, &info, std::ptr::null(), out)
        })?;
        Ok(Self { owned, view, size, format, aspect, fresh: AtomicBool::new(true) })
    }

    pub fn range(&self) -> VkImageSubresourceRange {
        VkImageSubresourceRange::whole(self.aspect, 1, self.layers)
    }
}

impl Drop for RenderImage {
    fn drop(&mut self) {
        let ctx = self.owned.ctx;
        unsafe { (ctx.dev.destroy_image_view)(ctx.device, self.view, std::ptr::null()) };
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FormatInfo {
    pub dxgi_format: u32,
    pub vk_format: VkFormat,
    pub element_bytes: u32,
    pub block_dim: u32,
    pub is_compressed: bool,
    pub is_srgb: bool,
    pub has_depth: bool,
    pub has_stencil: bool,
    pub storage_view_format: VkFormat,
}

impl FormatInfo {
    pub fn aspect_mask(&self) -> VkFlags {
        let mut mask = 0;
        if self.has_depth {
            mask |= VK_IMAGE_ASPECT_DEPTH_BIT;
        }
        if self.has_stencil {
            mask |= VK_IMAGE_ASPECT_STENCIL_BIT;
        }
        if mask == 0 {
            VK_IMAGE_ASPECT_COLOR_BIT
        } else {
            mask
        }
    }

    pub fn is_depth_stencil(&self) -> bool {
        self.has_depth || self.has_stencil
    }
}

pub const fn raw_uint_storage_format(element_bytes: u32) -> VkFormat {
    match element_bytes {
        1 => VK_FORMAT_R8_UINT,
        2 => VK_FORMAT_R16_UINT,
        4 => VK_FORMAT_R32_UINT,
        8 => VK_FORMAT_R32G32_UINT,
        16 => VK_FORMAT_R32G32B32A32_UINT,
        _ => VK_FORMAT_UNDEFINED,
    }
}

pub const D16_S8_REQUIRED_FEATURES: VkFlags =
    VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;

pengvin_core::switch!(
    WIDE_4BIT_TARGETS = "dev.gpu.wide_4bit_targets", NvidiaAndNvk, Launch,
    "Keeps 4-bit targets as 8-bit images. Off draws them aside and packs them after each pass."
);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FormatSupport {
    pub d16_unorm_s8_uint: bool,
    /// The card renders to the shared-exponent format; GFX10.1 and NVIDIA Turing only sample it.
    pub e5b9g9r9_color: bool,
    pub b4g4r4a4_color: bool,
}

impl Default for FormatSupport {
    fn default() -> Self {
        Self { d16_unorm_s8_uint: true, e5b9g9r9_color: true, b4g4r4a4_color: true }
    }
}

impl FormatSupport {
    pub const fn from_features(d16_s8_optimal_features: VkFlags) -> Self {
        Self {
            d16_unorm_s8_uint: (d16_s8_optimal_features & D16_S8_REQUIRED_FEATURES)
                == D16_S8_REQUIRED_FEATURES,
            e5b9g9r9_color: true,
            b4g4r4a4_color: true,
        }
    }

    pub const fn with_e5b9g9r9(self, optimal_features: VkFlags) -> Self {
        const NEEDED: VkFlags = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        Self { e5b9g9r9_color: optimal_features & NEEDED == NEEDED, ..self }
    }

    pub fn probe(inst: &VkInstanceFns, physical_device: VkPhysicalDevice) -> Self {
        let optimal = |format| {
            let mut props = VkFormatProperties::default();
            unsafe { (inst.get_physical_device_format_properties)(physical_device, format, &mut props) };
            props.optimalTilingFeatures
        };
        let support = Self::from_features(optimal(VK_FORMAT_D16_UNORM_S8_UINT))
            .with_e5b9g9r9(optimal(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32));
        let drawn = || renders_and_blends(optimal(VK_FORMAT_A4R4G4B4_UNORM_PACK16), 0, false);
        Self { b4g4r4a4_color: !WIDE_4BIT_TARGETS.on() || drawn(), ..support }
    }
}

static D16_S8_SUPPORTED: AtomicBool = AtomicBool::new(true);
static E5B9G9R9_COLOR_SUPPORTED: AtomicBool = AtomicBool::new(true);
static B4G4R4A4_COLOR_SUPPORTED: AtomicBool = AtomicBool::new(true);

pub fn format_support() -> FormatSupport {
    FormatSupport {
        d16_unorm_s8_uint: D16_S8_SUPPORTED.load(Ordering::Relaxed),
        e5b9g9r9_color: E5B9G9R9_COLOR_SUPPORTED.load(Ordering::Relaxed),
        b4g4r4a4_color: B4G4R4A4_COLOR_SUPPORTED.load(Ordering::Relaxed),
    }
}

pub fn set_format_support(support: FormatSupport) {
    D16_S8_SUPPORTED.store(support.d16_unorm_s8_uint, Ordering::Relaxed);
    E5B9G9R9_COLOR_SUPPORTED.store(support.e5b9g9r9_color, Ordering::Relaxed);
    B4G4R4A4_COLOR_SUPPORTED.store(support.b4g4r4a4_color, Ordering::Relaxed);
}

pub fn dxgi_format_info(dxgi: u32) -> Option<FormatInfo> {
    dxgi_format_info_for(dxgi, format_support())
}

pub fn dxgi_format_info_for(dxgi: u32, support: FormatSupport) -> Option<FormatInfo> {
    const fn color(dxgi: u32, vk: VkFormat, bytes: u32, srgb: bool) -> FormatInfo {
        FormatInfo {
            dxgi_format: dxgi,
            vk_format: vk,
            element_bytes: bytes,
            block_dim: 1,
            is_compressed: false,
            is_srgb: srgb,
            has_depth: false,
            has_stencil: false,
            storage_view_format: raw_uint_storage_format(bytes),
        }
    }
    const fn bc(dxgi: u32, vk: VkFormat, block_bytes: u32, srgb: bool) -> FormatInfo {
        FormatInfo {
            dxgi_format: dxgi,
            vk_format: vk,
            element_bytes: block_bytes,
            block_dim: 4,
            is_compressed: true,
            is_srgb: srgb,
            has_depth: false,
            has_stencil: false,
            storage_view_format: raw_uint_storage_format(block_bytes),
        }
    }
    const fn ds(dxgi: u32, vk: VkFormat, bytes: u32, depth: bool, stencil: bool) -> FormatInfo {
        FormatInfo {
            dxgi_format: dxgi,
            vk_format: vk,
            element_bytes: bytes,
            block_dim: 1,
            is_compressed: false,
            is_srgb: false,
            has_depth: depth,
            has_stencil: stencil,
            storage_view_format: VK_FORMAT_UNDEFINED,
        }
    }

    let info = match dxgi {
        1 | 2 => color(dxgi, VK_FORMAT_R32G32B32A32_SFLOAT, 16, false),
        3 => color(dxgi, VK_FORMAT_R32G32B32A32_UINT, 16, false),
        4 => color(dxgi, VK_FORMAT_R32G32B32A32_SINT, 16, false),

        5 | 6 => color(dxgi, VK_FORMAT_R32G32B32_SFLOAT, 12, false),
        7 => color(dxgi, VK_FORMAT_R32G32B32_UINT, 12, false),
        8 => color(dxgi, VK_FORMAT_R32G32B32_SINT, 12, false),

        9 | 10 => color(dxgi, VK_FORMAT_R16G16B16A16_SFLOAT, 8, false),
        11 => color(dxgi, VK_FORMAT_R16G16B16A16_UNORM, 8, false),
        12 => color(dxgi, VK_FORMAT_R16G16B16A16_UINT, 8, false),
        13 => color(dxgi, VK_FORMAT_R16G16B16A16_SNORM, 8, false),
        14 => color(dxgi, VK_FORMAT_R16G16B16A16_SINT, 8, false),
        15 | 16 => color(dxgi, VK_FORMAT_R32G32_SFLOAT, 8, false),
        17 => color(dxgi, VK_FORMAT_R32G32_UINT, 8, false),
        18 => color(dxgi, VK_FORMAT_R32G32_SINT, 8, false),

        19 => color(dxgi, VK_FORMAT_R32G32_UINT, 8, false),
        20..=22 => ds(dxgi, VK_FORMAT_D32_SFLOAT_S8_UINT, 4, true, true),

        23 | 24 => color(dxgi, VK_FORMAT_A2B10G10R10_UNORM_PACK32, 4, false),
        25 => color(dxgi, VK_FORMAT_A2B10G10R10_UINT_PACK32, 4, false),
        26 => color(dxgi, VK_FORMAT_B10G11R11_UFLOAT_PACK32, 4, false),
        27 | 28 => color(dxgi, VK_FORMAT_R8G8B8A8_UNORM, 4, false),
        29 => color(dxgi, VK_FORMAT_R8G8B8A8_SRGB, 4, true),
        30 => color(dxgi, VK_FORMAT_R8G8B8A8_UINT, 4, false),
        31 => color(dxgi, VK_FORMAT_R8G8B8A8_SNORM, 4, false),
        32 => color(dxgi, VK_FORMAT_R8G8B8A8_SINT, 4, false),
        33 | 34 => color(dxgi, VK_FORMAT_R16G16_SFLOAT, 4, false),
        35 => color(dxgi, VK_FORMAT_R16G16_UNORM, 4, false),
        36 => color(dxgi, VK_FORMAT_R16G16_UINT, 4, false),
        37 => color(dxgi, VK_FORMAT_R16G16_SNORM, 4, false),
        38 => color(dxgi, VK_FORMAT_R16G16_SINT, 4, false),
        39 | 41 => color(dxgi, VK_FORMAT_R32_SFLOAT, 4, false),
        40 => ds(dxgi, VK_FORMAT_D32_SFLOAT, 4, true, false),
        42 => color(dxgi, VK_FORMAT_R32_UINT, 4, false),
        43 => color(dxgi, VK_FORMAT_R32_SINT, 4, false),

        44 => color(dxgi, VK_FORMAT_R32_UINT, 4, false),
        45..=47 => ds(dxgi, VK_FORMAT_D32_SFLOAT_S8_UINT, 4, true, true),

        48 | 49 => color(dxgi, VK_FORMAT_R8G8_UNORM, 2, false),
        50 => color(dxgi, VK_FORMAT_R8G8_UINT, 2, false),
        51 => color(dxgi, VK_FORMAT_R8G8_SNORM, 2, false),
        52 => color(dxgi, VK_FORMAT_R8G8_SINT, 2, false),
        53 | 54 => color(dxgi, VK_FORMAT_R16_SFLOAT, 2, false),
        55 => ds(dxgi, VK_FORMAT_D16_UNORM, 2, true, false),
        56 => color(dxgi, VK_FORMAT_R16_UNORM, 2, false),
        57 => color(dxgi, VK_FORMAT_R16_UINT, 2, false),
        58 => color(dxgi, VK_FORMAT_R16_SNORM, 2, false),
        59 => color(dxgi, VK_FORMAT_R16_SINT, 2, false),

        60 | 61 => color(dxgi, VK_FORMAT_R8_UNORM, 1, false),
        65 => FormatInfo {
            storage_view_format: VK_FORMAT_UNDEFINED,
            ..color(dxgi, VK_FORMAT_A8_UNORM_KHR, 1, false)
        },
        62 => color(dxgi, VK_FORMAT_R8_UINT, 1, false),
        63 => color(dxgi, VK_FORMAT_R8_SNORM, 1, false),
        64 => color(dxgi, VK_FORMAT_R8_SINT, 1, false),

        67 => color(dxgi, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, 4, false),

        70 | 71 => bc(dxgi, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 8, false),
        72 => bc(dxgi, VK_FORMAT_BC1_RGBA_SRGB_BLOCK, 8, true),
        73 | 74 => bc(dxgi, VK_FORMAT_BC2_UNORM_BLOCK, 16, false),
        75 => bc(dxgi, VK_FORMAT_BC2_SRGB_BLOCK, 16, true),
        76 | 77 => bc(dxgi, VK_FORMAT_BC3_UNORM_BLOCK, 16, false),
        78 => bc(dxgi, VK_FORMAT_BC3_SRGB_BLOCK, 16, true),
        79 | 80 => bc(dxgi, VK_FORMAT_BC4_UNORM_BLOCK, 8, false),
        81 => bc(dxgi, VK_FORMAT_BC4_SNORM_BLOCK, 8, false),
        82 | 83 => bc(dxgi, VK_FORMAT_BC5_UNORM_BLOCK, 16, false),
        84 => bc(dxgi, VK_FORMAT_BC5_SNORM_BLOCK, 16, false),

        85 => color(dxgi, VK_FORMAT_R5G6B5_UNORM_PACK16, 2, false),
        86 => color(dxgi, VK_FORMAT_A1R5G5B5_UNORM_PACK16, 2, false),

        87 | 88 | 90 | 92 => color(dxgi, VK_FORMAT_B8G8R8A8_UNORM, 4, false),
        89 => color(dxgi, VK_FORMAT_A2B10G10R10_UNORM_PACK32, 4, false),
        91 | 93 => color(dxgi, VK_FORMAT_B8G8R8A8_SRGB, 4, true),

        94 | 95 => bc(dxgi, VK_FORMAT_BC6H_UFLOAT_BLOCK, 16, false),
        96 => bc(dxgi, VK_FORMAT_BC6H_SFLOAT_BLOCK, 16, false),
        97 | 98 => bc(dxgi, VK_FORMAT_BC7_UNORM_BLOCK, 16, false),
        99 => bc(dxgi, VK_FORMAT_BC7_SRGB_BLOCK, 16, true),

        115 => color(dxgi, VK_FORMAT_A4R4G4B4_UNORM_PACK16, 2, false),

        116 | 117 => color(dxgi, VK_FORMAT_A2B10G10R10_UNORM_PACK32, 4, false),
        118..=120 => {
            let vk_fmt = if support.d16_unorm_s8_uint {
                VK_FORMAT_D16_UNORM_S8_UINT
            } else {
                VK_FORMAT_D32_SFLOAT_S8_UINT
            };
            ds(dxgi, vk_fmt, 2, true, true)
        }
        189 => color(dxgi, VK_FORMAT_A2B10G10R10_SNORM_PACK32, 4, false),
        190 => color(dxgi, VK_FORMAT_R4G4_UNORM_PACK8, 1, false),
        191 => color(dxgi, VK_FORMAT_R8G8B8A8_UINT, 4, false),

        _ => return None,
    };
    Some(info)
}

pub fn dxgi_to_vk_format(dxgi: u32) -> Option<VkFormat> {
    dxgi_format_info(dxgi).map(|f| f.vk_format)
}

pub fn dxgi_to_vk_format_for(dxgi: u32, support: FormatSupport) -> Option<VkFormat> {
    dxgi_format_info_for(dxgi, support).map(|f| f.vk_format)
}

pub fn depth_family(dxgi: u32) -> Option<u32> {
    match dxgi {
        19..=22 => Some(20),
        39..=41 => Some(40),
        44..=47 => Some(45),
        53..=59 => Some(55),
        118..=120 => Some(118),
        _ => None,
    }
}

pub fn resource_format(dxgi: u32, flags: u32) -> u32 {
    resource_format_for(dxgi, flags, format_support())
}

pub fn resource_format_for(dxgi: u32, flags: u32, support: FormatSupport) -> u32 {
    match (dxgi, depth_family(dxgi)) {
        (67, _) if flags & 0x5 != 0 && !support.e5b9g9r9_color => 26,
        (115, _) if flags & 0x5 == 0x1 && !support.b4g4r4a4_color => 28,
        (_, Some(depth)) if flags & 0x2 != 0 => depth,
        (65, _) if flags & 0x1 == 0 => 61,
        _ => dxgi,
    }
}

pub fn rtv_vk_format_for(dxgi: u32, support: FormatSupport) -> Option<VkFormat> {
    let written = match dxgi {
        67 if !support.e5b9g9r9_color => 26,
        115 if !support.b4g4r4a4_color => 28,
        _ => dxgi,
    };
    dxgi_to_vk_format_for(written, support)
}

pub fn alpha_in_red(image: &FormatInfo, view_dxgi: u32) -> bool {
    view_dxgi == 65 && image.vk_format != VK_FORMAT_A8_UNORM_KHR
}

pub fn is_stencil_view(dxgi: u32) -> bool {
    matches!(dxgi, 22 | 47 | 120)
}

pub fn view_format(image: &FormatInfo, view_dxgi: u32, attachment: bool, stencil_plane: bool) -> (VkFormat, VkFlags) {
    if image.is_depth_stencil() {
        let aspect = if attachment {
            image.aspect_mask()
        } else if (stencil_plane || is_stencil_view(view_dxgi)) && image.has_stencil {
            VK_IMAGE_ASPECT_STENCIL_BIT
        } else if image.has_depth {
            VK_IMAGE_ASPECT_DEPTH_BIT
        } else {
            VK_IMAGE_ASPECT_STENCIL_BIT
        };
        return (image.vk_format, aspect);
    }
    let format = dxgi_format_info(view_dxgi)
        .filter(|v| {
            !v.is_depth_stencil()
                && (v.vk_format == VK_FORMAT_A8_UNORM_KHR) == (image.vk_format == VK_FORMAT_A8_UNORM_KHR)
                && v.element_bytes == image.element_bytes
                && v.block_dim == image.block_dim
                && v.is_compressed == image.is_compressed
                // An R11G11B10 image may stand in for an E5B9G9R9 one: see `resource_format_for`.
                && (image.vk_format, v.vk_format) != (VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32)
        })
        .map_or(image.vk_format, |v| v.vk_format);
    (format, VK_IMAGE_ASPECT_COLOR_BIT)
}

fn format_features(ctx: &VkContext, format: VkFormat) -> (VkFlags, VkFlags) {
    static FEATURES: Mutex<Option<HashMap<VkFormat, (VkFlags, VkFlags)>>> = Mutex::new(None);
    let mut cache = FEATURES.lock().unwrap_or_else(|e| e.into_inner());
    *cache.get_or_insert_with(HashMap::new).entry(format).or_insert_with(|| {
        let mut props = VkFormatProperties::default();
        unsafe { (ctx.inst.get_physical_device_format_properties)(ctx.physical_device, format, &mut props) };
        (props.optimalTilingFeatures, props.linearTilingFeatures)
    })
}

pub fn copied_on_compute(ctx: &VkContext, format: VkFormat) -> VkFlags {
    static ASPECTS: Mutex<Option<HashMap<VkFormat, VkFlags>>> = Mutex::new(None);
    let mut cache = ASPECTS.lock().unwrap_or_else(|e| e.into_inner());
    *cache.get_or_insert_with(HashMap::new).entry(format).or_insert_with(|| {
        let mut wide = VkFormatProperties3 {
            sType: VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3,
            pNext: std::ptr::null_mut(),
            linearTilingFeatures: 0,
            optimalTilingFeatures: 0,
            bufferFeatures: 0,
        };
        let mut props = VkFormatProperties2 {
            sType: VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
            pNext: (&raw mut wide).cast(),
            formatProperties: VkFormatProperties::default(),
        };
        unsafe { (ctx.inst.get_physical_device_format_properties2)(ctx.physical_device, format, &mut props) };
        [
            (VK_FORMAT_FEATURE_2_DEPTH_COPY_ON_COMPUTE_QUEUE_BIT, VK_IMAGE_ASPECT_DEPTH_BIT),
            (VK_FORMAT_FEATURE_2_STENCIL_COPY_ON_COMPUTE_QUEUE_BIT, VK_IMAGE_ASPECT_STENCIL_BIT),
        ]
        .into_iter()
        .filter(|(feature, _)| wide.optimalTilingFeatures & feature != 0)
        .fold(0, |aspects, (_, aspect)| aspects | aspect)
    })
}

pub fn blends_into(ctx: &VkContext, format: VkFormat, linear: bool) -> bool {
    let (optimal, linear_features) = format_features(ctx, format);
    renders_and_blends(optimal, linear_features, linear)
}

fn renders_and_blends(optimal: VkFlags, linear_features: VkFlags, linear: bool) -> bool {
    let both = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT;
    let features = if linear { linear_features } else { optimal };
    features & both == both
}

pub fn view_usage_for_features(features: VkFlags, usage: VkFlags) -> VkFlags {
    let mut kept = usage & (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    for (bit, need) in [
        (VK_IMAGE_USAGE_SAMPLED_BIT, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT),
        (VK_IMAGE_USAGE_STORAGE_BIT, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT),
        (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT),
        (VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT),
    ] {
        if usage & bit != 0 && features & need != 0 {
            kept |= bit;
        }
    }
    if kept == 0 { VK_IMAGE_USAGE_TRANSFER_SRC_BIT } else { kept }
}

pub fn view_usage(ctx: &VkContext, format: VkFormat, usage: VkFlags, linear: bool) -> VkFlags {
    let (optimal, linear_features) = format_features(ctx, format);
    view_usage_for_features(if linear { linear_features } else { optimal }, usage)
}

pub struct SharedMemoryHeap {
    ctx: &'static VkContext,
    pub memory: VkDeviceMemory,
    pub size: VkDeviceSize,
    pub memory_type: u32,
}

impl SharedMemoryHeap {
    pub fn allocate(
        ctx: &'static VkContext,
        size: VkDeviceSize,
        memory_type_bits: u32,
    ) -> Result<Self, VkError> {
        let memory_type = ctx
            .find_memory_type(memory_type_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)
            .ok_or_else(|| {
                VkError::Unsupported(format!(
                    "no DEVICE_LOCAL memory type matching bits={memory_type_bits:#x}"
                ))
            })?;
        let alloc = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: std::ptr::null(),
            allocationSize: size,
            memoryTypeIndex: memory_type,
        };
        let mut memory = VK_NULL_HANDLE;
        crate::footprint::site(crate::footprint::Site::SharedHeap);
        let allocated = unsafe { (ctx.dev.allocate_memory)(ctx.device, &alloc, std::ptr::null(), &mut memory) };
        VkError::check("vkAllocateMemory(SharedMemoryHeap)", allocated)?;
        Ok(Self {
            ctx,
            memory,
            size,
            memory_type,
        })
    }
}

impl Drop for SharedMemoryHeap {
    fn drop(&mut self) {
        if self.memory != VK_NULL_HANDLE {
            unsafe { (self.ctx.dev.free_memory)(self.ctx.device, self.memory, std::ptr::null()) };
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct NativeImageDesc {
    pub dxgi_format: u32,
    pub image_type: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: u32,
    pub usage: VkFlags,
    pub flags: VkFlags,
    pub is_cube: bool,
    pub exclusive: bool,
}

impl NativeImageDesc {
    pub fn tex2d(dxgi_format: u32, width: u32, height: u32, mip_levels: u32) -> Self {
        Self {
            dxgi_format,
            image_type: VK_IMAGE_TYPE_2D,
            width,
            height,
            depth: 1,
            mip_levels: mip_levels.max(1),
            array_layers: 1,
            samples: VK_SAMPLE_COUNT_1_BIT,
            usage: VK_IMAGE_USAGE_SAMPLED_BIT
                | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            flags: 0,
            is_cube: false,
            exclusive: false,
        }
    }

    pub fn tex2d_array(
        dxgi_format: u32,
        width: u32,
        height: u32,
        array_layers: u32,
        mip_levels: u32,
    ) -> Self {
        Self {
            array_layers: array_layers.max(1),
            ..Self::tex2d(dxgi_format, width, height, mip_levels)
        }
    }

    pub fn tex3d(dxgi_format: u32, width: u32, height: u32, depth: u32, mip_levels: u32) -> Self {
        Self {
            dxgi_format,
            image_type: VK_IMAGE_TYPE_3D,
            width,
            height,
            depth: depth.max(1),
            mip_levels: mip_levels.max(1),
            array_layers: 1,
            samples: VK_SAMPLE_COUNT_1_BIT,
            usage: VK_IMAGE_USAGE_SAMPLED_BIT
                | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            flags: 0,
            is_cube: false,
            exclusive: false,
        }
    }

    pub fn render_target(dxgi_format: u32, width: u32, height: u32) -> Self {
        let mut d = Self::tex2d(dxgi_format, width, height, 1);
        d.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        d
    }

    pub fn depth_stencil(dxgi_format: u32, width: u32, height: u32) -> Self {
        Self {
            dxgi_format,
            image_type: VK_IMAGE_TYPE_2D,
            width,
            height,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            samples: VK_SAMPLE_COUNT_1_BIT,
            usage: VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                | VK_IMAGE_USAGE_SAMPLED_BIT
                | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            flags: 0,
            is_cube: false,
            exclusive: false,
        }
    }

    pub fn mip_extent(&self, mip: u32) -> (u32, u32, u32) {
        let w = (self.width >> mip).max(1);
        let h = if self.image_type == VK_IMAGE_TYPE_1D {
            1
        } else {
            (self.height >> mip).max(1)
        };
        let d = if self.image_type == VK_IMAGE_TYPE_3D {
            (self.depth >> mip).max(1)
        } else {
            1
        };
        (w, h, d)
    }

    /// Image creation and the first barrier must agree on the layout of the title's data.
    pub fn initial_layout(&self, linear: bool) -> VkImageLayout {
        // The title can populate a linear volume before we bind it. Transitioning
        // from UNDEFINED would let the driver discard those writes.
        if linear && self.image_type == VK_IMAGE_TYPE_3D {
            VK_IMAGE_LAYOUT_PREINITIALIZED
        } else {
            VK_IMAGE_LAYOUT_UNDEFINED
        }
    }

    fn check_linear_layout(&self, pitch: VkDeviceSize, layout: &VkSubresourceLayout) -> Result<(), VkError> {
        if layout.offset != 0 || layout.rowPitch != pitch {
            return Err(VkError::Unsupported(format!(
                "linear: rows {:#x} apart from {:#x}, the console's {pitch:#x} apart from 0",
                layout.rowPitch, layout.offset
            )));
        }
        // A single uncompressed mip occupies exactly height rows per slice.
        // Vulkan defines depthPitch only for 3D images.
        if self.image_type == VK_IMAGE_TYPE_3D {
            let slice = pitch.saturating_mul(u64::from(self.height.max(1)));
            if layout.depthPitch != slice {
                return Err(VkError::Unsupported(format!(
                    "linear: slices {:#x} apart, the console's {slice:#x} apart",
                    layout.depthPitch
                )));
            }
        }
        Ok(())
    }

    pub fn mip_element_extent(&self, mip: u32, block_dim: u32) -> (u32, u32, u32) {
        let (w, h, d) = self.mip_extent(mip);
        (w.div_ceil(block_dim), h.div_ceil(block_dim), d)
    }
}

pub struct NativeImage {
    ctx: &'static VkContext,
    pub image: VkImage,
    pub memory: VkDeviceMemory,
    pub memory_offset: VkDeviceSize,
    pub memory_size: VkDeviceSize,
    allocation: Option<ImageMemory>,

    pub desc: NativeImageDesc,
    pub format_info: FormatInfo,
    pub effective_usage: VkFlags,
    pub effective_flags: VkFlags,
    pub view_formats: [VkFormat; 2],
    pub view_format_count: u32,
    pub linear: bool,

    pub default_view: VkImageView,
    pub depth_view: Option<VkImageView>,
    pub stencil_view: Option<VkImageView>,
    pub dsv_view: Option<VkImageView>,

    storage_views: Mutex<HashMap<(u32, u32, VkFormat), VkImageView>>,
    retile_views: Mutex<Option<std::sync::Arc<RetileViews>>>,
    paged: Option<Paged>,
    share: Option<super::shared_targets::Share>,
    pub(crate) generated_hud: std::sync::OnceLock<Mutex<super::compose::floating::Generated>>,
    urgent_init_pending: std::sync::atomic::AtomicBool,
}

const PAGE: u64 = 64 << 10;

static LET_GO: Mutex<std::collections::VecDeque<LetGo>> = Mutex::new(std::collections::VecDeque::new());
const LET_GO_KEPT: usize = 65_536;

#[derive(Clone, Copy, Debug, PartialEq)]
struct LetGo {
    at: u64,
    len: u64,
    how: &'static str,
    destroyed: bool,
    frame: u64,
    mip: u32,
    width: u32,
    height: u32,
    mips: u32,
    format: u32,
}

pub struct LetGone {
    pub destroyed: bool,
    pub frames_since: u64,
    pub text: String,
}

impl std::fmt::Display for LetGone {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text)
    }
}

fn note_let_go(entry: LetGo) {
    let mut ring = LET_GO.lock().unwrap_or_else(|e| e.into_inner());
    if ring.len() >= LET_GO_KEPT {
        ring.pop_front();
    }
    ring.push_back(entry);
}

fn covering(ring: &std::collections::VecDeque<LetGo>, at: u64, len: u64, most: usize) -> Vec<LetGo> {
    let end = at.saturating_add(len.max(1));
    ring.iter().rev().filter(|e| e.at < end && e.at.saturating_add(e.len) > at).take(most).copied().collect()
}

pub fn let_go_over(at: u64, len: u64) -> Option<Vec<LetGone>> {
    let ring = match LET_GO.try_lock() {
        Ok(ring) => ring,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return None,
    };
    let now = crate::frame::current();
    let found = covering(&ring, at, len, 4)
        .into_iter()
        .map(|e| LetGone {
            destroyed: e.destroyed,
            frames_since: now.saturating_sub(e.frame),
            text: format!(
                "{} at {:#x}+{:#x} in frame {} (now {}): an image of {}x{}, {} levels, dxgi format {}, kept from level {}",
                e.how, e.at, e.len, e.frame, now, e.width, e.height, e.mips, e.format, e.mip
            ),
        })
        .collect();
    Some(found)
}

struct PagedHeld {
    held: Mutex<Held>,
    bytes: std::sync::atomic::AtomicU64,
    small: bool,
}

impl PagedHeld {
    fn new(small: bool) -> Self {
        Self {
            held: Mutex::new(Held::default()),
            bytes: std::sync::atomic::AtomicU64::new(0),
            small,
        }
    }

    fn lock(&self) -> pengvin_probe::MutexGuard<'_, Held> {
        self.held.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn bytes_relaxed(&self) -> u64 {
        self.bytes.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn set_bytes_in(&self, share: &Share, held: &mut Held, to: u64) {
        if self.small {
            share.held(held.bytes, to);
        }
        held.bytes = to;
        self.bytes.store(to, std::sync::atomic::Ordering::Relaxed);
    }
}

struct Paged {
    tally: Option<Tally>,
    space: super::memory::Allocation,
    from: Vec<u64>,
    suffix: bool,
    state: PagedHeld,
}

#[derive(Default)]
struct Held {
    bytes: u64,
    asked: u64,
    ticket: u64,
    runs: Vec<(u64, super::memory::Allocation)>,
    uncovered_pending: u32,
}

#[inline]
fn mip_range_mask(start: u32, end: u32) -> u32 {
    let s = start.min(31);
    let e = end.min(32);
    if s >= e {
        0
    } else {
        u32::MAX.checked_shl(e - s).map_or(u32::MAX, |hi| !hi) << s
    }
}

#[inline]
fn mask_to_range(mask: u32, empty_at: u32) -> std::ops::Range<u32> {
    if mask == 0 {
        empty_at..empty_at
    } else {
        mask.trailing_zeros()..(32 - mask.leading_zeros())
    }
}

pub struct RelocatePlan {
    ticket: u64,
    base: u64,
    scratch: super::memory::Allocation,
    scratch_mapped_len: u64,
    copies: Vec<(u64, u64, u64)>,
    replacements: Vec<(u64, u64, Vec<super::memory::Allocation>)>,
    total_bytes: u64,
}

impl RelocatePlan {
    pub fn copies(&self) -> &[(u64, u64, u64)] {
        &self.copies
    }

    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    pub fn unmap_scratch(&mut self) -> bool {
        let mapped_len = std::mem::replace(&mut self.scratch_mapped_len, 0);
        if mapped_len > 0
            && !crate::um::hide_image_pages(self.scratch.address as usize, mapped_len as usize)
        {
            kept_after_failed_mapping(
                self.scratch.address,
                std::mem::take(&mut self.replacements)
                    .into_iter()
                    .flat_map(|(_, _, runs)| runs),
            );
            return false;
        }
        true
    }
}

impl Drop for RelocatePlan {
    fn drop(&mut self) {
        let mapped_len = std::mem::replace(&mut self.scratch_mapped_len, 0);
        if mapped_len > 0
            && !crate::um::hide_image_pages(self.scratch.address as usize, mapped_len as usize)
        {
            kept_after_failed_mapping(
                self.scratch.address,
                std::mem::take(&mut self.replacements)
                    .into_iter()
                    .flat_map(|(_, _, runs)| runs),
            );
        }
    }
}

static PAGED: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
static ZERO: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

pub(crate) fn note_drop_zeroed(bytes: u64) {
    noted(&ZERO[2], bytes);
}

fn noted(counter: &std::sync::atomic::AtomicU64, n: u64) {
    if pengvin_probe::ON {
        counter.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
}

const SMALL: u64 = 256 << 10;
const STEP_4K: u64 = 4 << 10;

fn taken_by_path(paged: bool, driver: u64) -> u64 {
    if paged { driver.max(1).next_multiple_of(PAGE) } else { super::memory::granted(driver) }
}

pub(super) struct Tally {
    paged: bool,
    amounts: [u64; 6],
    twin: AtomicBool,
}

impl Tally {
    fn record(paged: bool, driver: u64, layout: impl FnOnce() -> (u64, bool)) -> Option<Self> {
        if !pengvin_probe::ON {
            return None;
        }
        let (layout, fallback) = layout();
        let taken = taken_by_path(paged, driver);
        let steps = layout.max(1).next_multiple_of(STEP_4K);
        let tally = Self {
            paged,
            amounts: [1, layout, driver, taken, steps, u64::from(fallback)],
            twin: AtomicBool::new(false),
        };
        tally.adjust(u64::saturating_add);
        Some(tally)
    }

    fn adjust(&self, combine: fn(u64, u64) -> u64) {
        if self.amounts[2] < SMALL {
            let start = usize::from(self.paged) * 6;
            for (cell, amount) in SHARE.cells()[start..].iter_mut().zip(self.amounts) {
                *cell = combine(*cell, amount);
            }
        }
    }

    fn mark_twin(&self) {
        if !self.twin.swap(true, Ordering::Relaxed) {
            SHARE.cells()[13] += self.amounts[3];
        }
    }
}

impl Drop for Tally {
    fn drop(&mut self) {
        self.adjust(u64::saturating_sub);
        if *self.twin.get_mut() {
            let mut c = SHARE.cells();
            c[13] = c[13].saturating_sub(self.amounts[3]);
        }
    }
}

#[derive(Default)]
struct Share {
    cells: Mutex<[u64; 14]>,
}

pub struct Sums {
    pub whole: [u64; 6],
    pub paged: [u64; 6],
    pub paged_held: u64,
    pub twins_taken: u64,
}

impl Share {
    const fn new() -> Share {
        Share { cells: Mutex::new([0; 14]) }
    }

    fn cells(&self) -> pengvin_probe::MutexGuard<'_, [u64; 14]> {
        self.cells.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn held(&self, from: u64, to: u64) {
        if !pengvin_probe::ON {
            return;
        }
        let mut c = self.cells();
        c[12] = c[12].saturating_sub(from) + to;
    }

    fn read(&self) -> Sums {
        let c = self.cells();
        Sums {
            whole: std::array::from_fn(|k| c[k]),
            paged: std::array::from_fn(|k| c[6 + k]),
            paged_held: c[12],
            twins_taken: c[13],
        }
    }
}

static SHARE: Share = Share::new();

pub fn small_image_sums() -> Sums {
    SHARE.read()
}

fn raw_image_bytes(desc: &NativeImageDesc, info: FormatInfo) -> u64 {
    let block = info.block_dim.max(1);
    let mips = desc.mip_levels.max(1);
    let layers = if desc.image_type == VK_IMAGE_TYPE_3D {
        1
    } else {
        u64::from(desc.array_layers.max(1))
    };
    let mut sum = 0u64;
    for mip in 0..mips {
        let w = u64::from((desc.width.max(1) >> mip).max(1).div_ceil(block));
        let h = if desc.image_type == VK_IMAGE_TYPE_1D {
            1
        } else {
            u64::from((desc.height.max(1) >> mip).max(1).div_ceil(block))
        };
        let d = if desc.image_type == VK_IMAGE_TYPE_3D {
            u64::from((desc.depth.max(1) >> mip).max(1))
        } else {
            1
        };
        sum = sum.saturating_add(
            w.saturating_mul(h)
                .saturating_mul(d)
                .saturating_mul(u64::from(info.element_bytes)),
        );
    }
    sum.saturating_mul(layers)
}

fn prefer_4k_alignment(desc: &NativeImageDesc, info: FormatInfo, usage: VkFlags) -> bool {
    if info.is_depth_stencil()
        || usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT != 0
        || desc.samples > VK_SAMPLE_COUNT_1_BIT
    {
        return false;
    }
    let plain = desc.image_type == VK_IMAGE_TYPE_2D && desc.array_layers <= 1 && !desc.is_cube;
    if plain {
        let side = |texels: u32| texels.max(1).div_ceil(info.block_dim.max(1));
        if let Some(from_64k) = super::layout::prefixes(
            side(desc.width),
            side(desc.height),
            desc.mip_levels.max(1),
            info.element_bytes,
            PAGE,
        ) {
            return from_64k[0] < SMALL;
        }
    }
    raw_image_bytes(desc, info) < SMALL
}

/// Where [`super::memory::targets_on_card`] holds: an image of ours (held, not aliased) used as a render target or
/// depth goes to card-only memory. Images used only as storage or sampled (the depth twins, FSR 4's own output, textures) stay in title
/// memory: those are the ones copies, retiles and the title's descriptors reach by their bytes.
fn targets_on_card(ctx: &'static super::VkContext, desc: &NativeImageDesc, params: &CreateParams) -> bool {
    use super::memory::ImageUse;
    super::memory::targets_on_card(ctx)
        && params.flags & VK_IMAGE_CREATE_ALIAS_BIT == 0
        && matches!(spill_use(desc, params), ImageUse::Target | ImageUse::Depth)
}

fn spill_use(desc: &NativeImageDesc, params: &CreateParams) -> super::memory::ImageUse {
    super::memory::ImageUse::of(desc.usage | (params.usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
}

fn layout_sum(desc: &NativeImageDesc, info: FormatInfo, reqs: &VkMemoryRequirements) -> (u64, bool) {
    let plain = desc.image_type == VK_IMAGE_TYPE_2D
        && desc.array_layers == 1
        && desc.samples <= VK_SAMPLE_COUNT_1_BIT
        && !desc.is_cube
        && !info.is_depth_stencil();
    let side = |texels: u32| texels.max(1).div_ceil(info.block_dim.max(1));
    plain
        .then(|| {
            super::layout::prefixes(side(desc.width), side(desc.height), desc.mip_levels, info.element_bytes, reqs.alignment)
        })
        .flatten()
        .filter(|from| from[0].next_multiple_of(reqs.alignment) == reqs.size)
        .map_or((reqs.size, true), |from| (from[0], false))
}

pub fn paged_counts() -> [u64; 6] {
    std::array::from_fn(|k| PAGED[k].load(std::sync::atomic::Ordering::Relaxed))
}

pub fn zero_counts() -> [u64; 3] {
    std::array::from_fn(|k| ZERO[k].load(std::sync::atomic::Ordering::Relaxed))
}

fn kept_after_failed_mapping(at: u64, runs: impl IntoIterator<Item = super::memory::Allocation>) {
    use std::sync::atomic::Ordering;
    let bytes = runs
        .into_iter()
        .map(|run| {
            std::mem::ManuallyDrop::new(run).size
        })
        .sum::<u64>();
    let times = PAGED[4].fetch_add(1, Ordering::Relaxed) + 1;
    PAGED[5].fetch_add(bytes, Ordering::Relaxed);
    if times.is_power_of_two() {
        tracing::warn!(
            at = format_args!("{at:#x}"),
            kb = bytes >> 10,
            times,
            "image memory: the driver did not show or hide an image's pages, which the card may still reach there; they are kept and never given to another image"
        );
    }
}

impl Paged {
    fn suffixes(levels: PFN_vkGetUnifiedMemoryLevelsPENGVIN, image: VkImage, mips: u32, size: u64) -> Option<Vec<u64>> {
        let total = size.checked_next_multiple_of(PAGE)?;
        let mut from = vec![0; mips as usize];
        if unsafe { levels(image, mips, from.as_mut_ptr()) } != VK_SUCCESS
            || from.first() != Some(&0)
            || from.last().is_none_or(|&at| at >= size)
            || from.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return None;
        }
        for at in &mut from {
            *at = total - *at / PAGE * PAGE;
        }
        from.push(0);
        Some(from)
    }

    fn offset(&self, lo: u64, hi: u64) -> u64 {
        if self.suffix { self.from[0] - hi } else { lo }
    }

    fn new(
        ctx: &'static VkContext,
        desc: &NativeImageDesc,
        info: FormatInfo,
        image: VkImage,
        reqs: &VkMemoryRequirements,
    ) -> Option<(Paged, VkDeviceMemory, VkDeviceSize)> {
        use std::sync::atomic::Ordering;
        let levels = ctx.title_provider().ok().and_then(|provider| provider.image_levels());
        let suffix = levels.is_some();
        let plain = desc.image_type == VK_IMAGE_TYPE_2D
            && desc.array_layers == 1
            && desc.samples <= VK_SAMPLE_COUNT_1_BIT
            && !desc.is_cube
            && !info.is_depth_stencil()
            && (reqs.alignment >= PAGE || suffix)
            && desc.mip_levels != 0
            && super::memory::sparse(ctx);
        if !plain {
            return None;
        }
        let side = |texels: u32| texels.max(1).div_ceil(info.block_dim.max(1));
        let from = if let Some(levels) = levels {
            Self::suffixes(levels, image, desc.mip_levels, reqs.size)
        } else {
            super::layout::prefixes(side(desc.width), side(desc.height), desc.mip_levels, info.element_bytes, reqs.alignment)
                .filter(|from| from[0].next_multiple_of(reqs.alignment) == reqs.size)
        };
        let Some(from) = from else {
            if PAGED[1].fetch_add(1, Ordering::Relaxed) == 0 {
                tracing::warn!(
                    format = desc.dxgi_format,
                    width = desc.width,
                    height = desc.height,
                    mips = desc.mip_levels,
                    size = reqs.size,
                    alignment = reqs.alignment,
                    "image memory: the driver's size for an image is not what its mip layout adds up to; such images keep whole memory"
                );
            }
            return None;
        };
        let space = super::memory::reserve(ctx, reqs.size, reqs.alignment)?;
        let (memory, offset, kind) = crate::um::identity_memory_at(space.address, reqs.size)?;
        if reqs.memoryTypeBits & (1 << kind) == 0 {
            return None;
        }
        noted(&PAGED[0], 1);
        let tally = Tally::record(true, reqs.size, || (from[0], false));
        Some((Paged { space, from, suffix, tally, state: PagedHeld::new(reqs.size < SMALL) }, memory, offset))
    }

    fn set_bytes(&self, held: &mut Held, to: u64) {
        self.state.set_bytes_in(&SHARE, held, to);
    }

    fn held(&self) -> pengvin_probe::MutexGuard<'_, Held> {
        self.state.lock()
    }

    fn held_bytes(&self) -> u64 {
        self.state.bytes_relaxed()
    }

    fn level(&self, mip: u32) -> u64 {
        self.from[(mip as usize).min(self.from.len() - 1)]
    }
}

fn finest_held(from: &[u64], bytes: u64) -> u32 {
    from.iter().position(|&f| f <= bytes).unwrap_or(from.len().saturating_sub(1)) as u32
}

// SAFETY: Storage view cache is guarded by Mutex; Vulkan handles are immutable after creation.
unsafe impl Send for NativeImage {}
unsafe impl Sync for NativeImage {}

const fn needs_unrestricted_mutability(dxgi_format: u32) -> bool {
    matches!(
        dxgi_format,
        1 | 5 | 9 | 15 | 23 | 27 | 33 | 39 | 42 | 48 | 53 | 60 | 67 | 90 | 92
    )
}

const fn dcc_compatible_format_pair(vk_format: VkFormat) -> Option<[VkFormat; 2]> {
    match vk_format {
        VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_R8G8B8A8_SRGB => {
            Some([VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB])
        }
        VK_FORMAT_B8G8R8A8_UNORM | VK_FORMAT_B8G8R8A8_SRGB => {
            Some([VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_SRGB])
        }
        _ => None,
    }
}

fn image_allows_view_format(
    image_format: VkFormat,
    image_flags: VkFlags,
    view_formats: &[VkFormat],
    requested: VkFormat,
) -> bool {
    if requested == image_format {
        return true;
    }
    if image_flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT == 0 {
        return false;
    }
    if !view_formats.is_empty() {
        return view_formats.contains(&requested);
    }
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AliasIncompatibility {
    MissingStorageUsage,
    MissingColorAttachmentUsage,
    IncompatibleViewFormat {
        entry_vk: VkFormat,
        want_vk: VkFormat,
    },
}

pub fn entry_alias_incompatibility(entry_desc: &NativeImageDesc, want_desc: &NativeImageDesc) -> Option<AliasIncompatibility> {
    let entry_info = dxgi_format_info(entry_desc.dxgi_format)?;
    if entry_info.is_depth_stencil() {
        return None;
    }
    let params = NativeImage::compute_create_params(entry_desc, entry_info, false);
    const VIEW_USAGES: VkFlags = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    let asked = dxgi_format_info(want_desc.dxgi_format).map_or(0, |want_info| {
        want_desc.usage & NativeImage::compute_create_params(want_desc, want_info, false).usage & VIEW_USAGES
    });
    let missing = asked & !params.usage;
    if missing & VK_IMAGE_USAGE_STORAGE_BIT != 0 {
        return Some(AliasIncompatibility::MissingStorageUsage);
    }
    if missing & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT != 0 {
        return Some(AliasIncompatibility::MissingColorAttachmentUsage);
    }
    let (want_vk, _) = view_format(&entry_info, want_desc.dxgi_format, false, false);
    if !image_allows_view_format(
        entry_info.vk_format,
        params.flags,
        &params.view_formats[..params.view_format_count as usize],
        want_vk,
    ) {
        return Some(AliasIncompatibility::IncompatibleViewFormat {
            entry_vk: entry_info.vk_format,
            want_vk,
        });
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CreateParams {
    flags: VkFlags,
    usage: VkFlags,
    view_formats: [VkFormat; 2],
    view_format_count: u32,
    tiling: u32,
}

impl CreateParams {
}

fn alias_allocation_if_eligible(
    effective_flags: VkFlags,
    allocation: Option<&ImageMemory>,
) -> Option<ImageMemory> {
    if (effective_flags & VK_IMAGE_CREATE_ALIAS_BIT) == 0 {
        return None;
    }
    allocation.filter(|a| a.is_aliasable()).cloned()
}

fn validate_aliased_from_allocation(
    allocation: &super::memory::Allocation,
    reqs: &VkMemoryRequirements,
) -> Result<(), VkError> {
    if !allocation.is_aliasable() {
        return Err(VkError::Unsupported(
            "aliased_from refuses to alias onto an allocation whose primary image lacked VK_IMAGE_CREATE_ALIAS_BIT"
                .into(),
        ));
    }
    let fits = reqs.memoryTypeBits & (1 << allocation.memory_type) != 0
        && allocation.offset.is_multiple_of(reqs.alignment.max(1))
        && reqs.size <= allocation.size;
    if !fits {
        return Err(VkError::Unsupported(format!(
            "aliased_from image needs {:#x} bytes aligned {:#x} in types {:#x}, shared allocation offers {:#x} at {:#x} of type {}",
            reqs.size, reqs.alignment, reqs.memoryTypeBits, allocation.size, allocation.offset, allocation.memory_type
        )));
    }
    Ok(())
}

struct Unbound<'a> {
    ctx: &'a VkContext,
    image: VkImage,
    reqs: VkMemoryRequirements,
    desc: NativeImageDesc,
    info: FormatInfo,
    params: CreateParams,
}

impl<'a> Unbound<'a> {
    fn create(ctx: &'a VkContext, desc: NativeImageDesc, info: FormatInfo, params: CreateParams, align: bool, op: &'static str) -> Result<Self, VkError> {
        let align_4k = VkImageAlignmentControlCreateInfoMESA {
            sType: VK_STRUCTURE_TYPE_IMAGE_ALIGNMENT_CONTROL_CREATE_INFO_MESA,
            pNext: std::ptr::null(),
            maximumRequestedAlignment: STEP_4K as u32,
        };
        let next = if align && ctx.extensions.image_alignment_4k && prefer_4k_alignment(&desc, info, params.usage) {
            (&raw const align_4k).cast()
        } else {
            std::ptr::null()
        };
        let mut image = VK_NULL_HANDLE;
        VkError::check(op, NativeImage::with_image_create_info(ctx, &desc, info, &params, next, |ci| unsafe {
            (ctx.dev.create_image)(ctx.device, ci, std::ptr::null(), &mut image)
        }))?;
        let mut reqs = VkMemoryRequirements::default();
        unsafe { (ctx.dev.get_image_memory_requirements)(ctx.device, image, &mut reqs) };
        Ok(Self { ctx, image, reqs, desc, info, params })
    }
}

impl Unbound<'static> {
    fn bind(mut self, memory: VkDeviceMemory, offset: u64, allocation: Option<ImageMemory>, op: &'static str) -> Result<NativeImage, VkError> {
        let ctx = self.ctx;
        VkError::check(op, unsafe { (ctx.dev.bind_image_memory)(ctx.device, self.image, memory, offset) })?;
        let image = std::mem::replace(&mut self.image, VK_NULL_HANDLE);
        NativeImage::finish_init(ctx, image, memory, offset, self.reqs.size, allocation, self.desc, self.info, self.params)
    }

    fn allocate(self, group: Option<VkMemoryRequirements>) -> Result<NativeImage, VkError> {
        let usage = spill_use(&self.desc, &self.params);
        let card = group.is_none() && targets_on_card(self.ctx, &self.desc, &self.params);
        let alone = group.is_none() && self.params.flags & VK_IMAGE_CREATE_ALIAS_BIT == 0;
        let mut allocation = if alone && let Some(a) = super::memory::allocate_alone(self.ctx, self.image, &self.reqs, usage) {
            a
        } else if card && let Some(a) = super::memory::allocate_card_only(self.ctx, &self.reqs, usage) {
            a
        } else {
            super::memory::allocate(self.ctx, group.as_ref().unwrap_or(&self.reqs), usage)?
        };
        if self.params.flags & VK_IMAGE_CREATE_ALIAS_BIT != 0 {
            allocation.mark_aliasable();
        }
        let (driver, op) = match group {
            Some(_) => (allocation.size, "vkBindImageMemory(aliased_min)"),
            None => (self.reqs.size, "vkBindImageMemory"),
        };
        let tally = Tally::record(false, driver, || layout_sum(&self.desc, self.info, &self.reqs));
        let block = ImageMemory::new(allocation, tally);
        self.bind(block.memory, block.offset, Some(block), op)
    }
}

impl Drop for Unbound<'_> {
    fn drop(&mut self) {
        if self.image != VK_NULL_HANDLE {
            unsafe { (self.ctx.dev.destroy_image)(self.ctx.device, self.image, std::ptr::null()) };
        }
    }
}

impl NativeImage {
    fn format(dxgi: u32) -> Result<FormatInfo, VkError> {
        dxgi_format_info(dxgi).ok_or_else(|| VkError::InvalidArgument(format!("unsupported DXGI format {dxgi}")))
    }

    pub fn allows_view_format(&self, requested: VkFormat) -> bool {
        image_allows_view_format(
            self.format_info.vk_format,
            self.effective_flags,
            &self.view_formats[..self.view_format_count as usize],
            requested,
        )
    }

    fn compute_create_params(
        desc: &NativeImageDesc,
        info: FormatInfo,
        aliased: bool,
    ) -> CreateParams {
        Self::compute_create_params_with(desc, info, aliased, true)
    }

    fn compute_create_params_with(
        desc: &NativeImageDesc,
        info: FormatInfo,
        aliased: bool,
        narrow_rt_flags: bool,
    ) -> CreateParams {
        let mut flags = desc.flags;
        let mut usage = desc.usage
            | VK_IMAGE_USAGE_SAMPLED_BIT
            | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
            | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        let mut view_formats = [VK_FORMAT_UNDEFINED; 2];
        let mut view_format_count = 0;

        if aliased {
            flags |= VK_IMAGE_CREATE_ALIAS_BIT;
        }
        if desc.is_cube && desc.image_type == VK_IMAGE_TYPE_2D && desc.array_layers >= 6 {
            flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
        }

        if info.is_depth_stencil() {
            usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
            usage &= !VK_IMAGE_USAGE_STORAGE_BIT;
            usage &= !VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        } else if info.is_compressed {
            flags |= VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT | VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            usage &= !VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            if !(desc.image_type == VK_IMAGE_TYPE_3D && info.element_bytes == 16) {
                flags |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
                usage |= VK_IMAGE_USAGE_STORAGE_BIT;
            } else {
                usage &= !VK_IMAGE_USAGE_STORAGE_BIT;
            }
        } else if narrow_rt_flags && (desc.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0 {
            let allow_storage = (desc.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0
                && desc.samples <= VK_SAMPLE_COUNT_1_BIT
                && info.storage_view_format != VK_FORMAT_UNDEFINED;
            if allow_storage {
                usage |= VK_IMAGE_USAGE_STORAGE_BIT;
            } else {
                usage &= !VK_IMAGE_USAGE_STORAGE_BIT;
            }

            if desc.dxgi_format == 41 && allow_storage {
                // indexed image atomics need an unsigned view of R32_FLOAT.
                flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
                view_formats = [VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_UINT];
                view_format_count = 2;
            } else if desc.dxgi_format == 16 && allow_storage && flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT != 0 {
                view_formats = [VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32_UINT];
                view_format_count = 2;
            } else if needs_unrestricted_mutability(desc.dxgi_format)
                || (desc.dxgi_format == 86 && allow_storage)
            {
                flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            } else if let Some(pair) = dcc_compatible_format_pair(info.vk_format) {
                flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
                if info.is_srgb && allow_storage {
                    flags |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
                }
                view_formats = pair;
                view_format_count = 2;
            }
        } else {
            flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            if desc.samples <= VK_SAMPLE_COUNT_1_BIT
                && info.storage_view_format != VK_FORMAT_UNDEFINED
            {
                usage |= VK_IMAGE_USAGE_STORAGE_BIT;
            }
        }

        CreateParams { flags, usage, view_formats, view_format_count, tiling: VK_IMAGE_TILING_OPTIMAL }
    }

    fn with_image_create_info<R>(
        ctx: &VkContext,
        desc: &NativeImageDesc,
        info: FormatInfo,
        params: &CreateParams,
        extra_next: *const std::ffi::c_void,
        f: impl FnOnce(&VkImageCreateInfo) -> R,
    ) -> R {
        let format_list = VkImageFormatListCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
            pNext: extra_next,
            viewFormatCount: params.view_format_count,
            pViewFormats: params.view_formats.as_ptr(),
        };
        let next = if params.view_format_count > 0 {
            (&raw const format_list).cast()
        } else {
            extra_next
        };
        let ci = Self::make_image_create_info(
            desc, info, params.flags, params.usage, params.tiling, next, &ctx.shared_families,
        );
        f(&ci)
    }

    fn make_image_create_info(
        desc: &NativeImageDesc,
        info: FormatInfo,
        flags: VkFlags,
        usage: VkFlags,
        tiling: u32,
        next: *const std::ffi::c_void,
        families: &[u32],
    ) -> VkImageCreateInfo {
        let shared = (!desc.exclusive && families.len() > 1).then_some(families);
        VkImageCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            pNext: next,
            flags,
            imageType: desc.image_type,
            format: info.vk_format,
            extent: VkExtent3D {
                width: desc.width.max(1),
                height: if desc.image_type == VK_IMAGE_TYPE_1D {
                    1
                } else {
                    desc.height.max(1)
                },
                depth: if desc.image_type == VK_IMAGE_TYPE_3D {
                    desc.depth.max(1)
                } else {
                    1
                },
            },
            mipLevels: desc.mip_levels.max(1),
            arrayLayers: if desc.image_type == VK_IMAGE_TYPE_3D {
                1
            } else {
                desc.array_layers.max(1)
            },
            samples: desc.samples.max(VK_SAMPLE_COUNT_1_BIT),
            tiling,
            usage,
            sharingMode: shared.map_or(VK_SHARING_MODE_EXCLUSIVE, |_| VK_SHARING_MODE_CONCURRENT),
            queueFamilyIndexCount: shared.map_or(0, |f| f.len() as u32),
            pQueueFamilyIndices: shared.map_or(std::ptr::null(), |f| f.as_ptr()),
            initialLayout: desc.initial_layout(tiling == VK_IMAGE_TILING_LINEAR),
        }
    }

    pub fn query_memory_requirements(
        ctx: &VkContext,
        desc: &NativeImageDesc,
        aliased: bool,
    ) -> Result<VkMemoryRequirements, VkError> {
        let info = Self::format(desc.dxgi_format)?;
        let params = Self::compute_create_params(desc, info, aliased);
        Ok(Unbound::create(ctx, *desc, info, params, false, "vkCreateImage(query_reqs)")?.reqs)
    }

    pub fn mark_twin(&self) {
        let tally = self.paged.as_ref().and_then(|p| p.tally.as_ref())
            .or_else(|| self.allocation.as_ref()?.primary_tally());
        if let Some(tally) = tally {
            tally.mark_twin();
        }
    }

    pub fn create(ctx: &'static VkContext, desc: NativeImageDesc) -> Result<Self, VkError> {
        Self::create_held(ctx, desc, false)
    }

    pub fn create_held(ctx: &'static VkContext, desc: NativeImageDesc, by_level: bool) -> Result<Self, VkError> {
        let info = Self::format(desc.dxgi_format)?;
        let params = Self::compute_create_params(&desc, info, false);
        let image = Unbound::create(ctx, desc, info, params, true, "vkCreateImage")?;
        if by_level && let Some((paged, memory, offset)) = Paged::new(ctx, &desc, info, image.image, &image.reqs) {
            let mut made = image.bind(memory, offset, None, "vkBindImageMemory(paged)")?;
            made.paged = Some(paged);
            return Ok(made);
        }
        image.allocate(None)
    }

    pub fn create_sharing(ctx: &'static VkContext, desc: NativeImageDesc, va: u64, member: super::shared_targets::Member) -> Result<Option<Self>, VkError> {
        let info = Self::format(desc.dxgi_format)?;
        let params = Self::compute_create_params(&desc, info, false);
        let image = Unbound::create(ctx, desc, info, params, false, "vkCreateImage(shared)")?;
        let Some(share) = super::shared_targets::place(ctx, super::shared_targets::Wanted { va, needs: image.reqs, member }) else {
            return Ok(None);
        };
        let mut made = image.bind(share.memory, share.offset, None, "vkBindImageMemory(shared)")?;
        made.share = Some(share);
        Ok(Some(made))
    }

    pub fn create_held_aliased_min(
        ctx: &'static VkContext,
        desc: NativeImageDesc,
        min_size: VkDeviceSize,
        min_alignment: VkDeviceSize,
        required_type_bits: u32,
    ) -> Result<Self, VkError> {
        let info = Self::format(desc.dxgi_format)?;
        let params = Self::compute_create_params(&desc, info, true);

        let image = Unbound::create(ctx, desc, info, params, false, "vkCreateImage(aliased_min)")?;
        let mut group = image.reqs;
        group.size = group.size.max(min_size);
        group.alignment = group.alignment.max(min_alignment);
        if group.memoryTypeBits & required_type_bits != 0 {
            group.memoryTypeBits &= required_type_bits;
        }
        image.allocate(Some(group))
    }

    pub fn create_in_heap(
        ctx: &'static VkContext,
        desc: NativeImageDesc,
        heap: &super::texture_heap::TextureHeap,
        to: Option<super::texture_heap::MoveTo>,
    ) -> Result<(Self, super::texture_heap::HeapImage), VkError> {
        let info = Self::format(desc.dxgi_format)?;
        let params = Self::compute_create_params(&desc, info, false);
        let mut placed = Self::with_image_create_info(ctx, &desc, info, &params, std::ptr::null(), |ci| match to {
            Some(to) => heap.create_moved(ci, to),
            None => heap.create(ci),
        })?;
        let (image, memory, offset, size) = (placed.image, placed.memory, placed.offset, placed.requirements.size);
        match Self::finish_init(ctx, image, memory, offset, size, None, desc, info, params) {
            Ok(made) => Ok((made, placed)),
            Err(why) => {
                placed.image = VK_NULL_HANDLE;
                heap.destroy(placed);
                Err(why)
            }
        }
    }

    pub fn create_aliased_from(
        ctx: &'static VkContext,
        desc: NativeImageDesc,
        allocation: ImageMemory,
    ) -> Result<Self, VkError> {
        if !allocation.is_aliasable() {
            return Err(VkError::Unsupported(
                "aliased_from refuses to alias onto an allocation whose primary image lacked VK_IMAGE_CREATE_ALIAS_BIT"
                    .into(),
            ));
        }
        let info = Self::format(desc.dxgi_format)?;
        let params = Self::compute_create_params(&desc, info, true);
        let image = Unbound::create(ctx, desc, info, params, true, "vkCreateImage(aliased_from)")?;
        validate_aliased_from_allocation(&allocation, &image.reqs)?;
        image.bind(allocation.memory, allocation.offset, Some(allocation), "vkBindImageMemory(aliased_from)")
    }

    pub fn create_bound(
        ctx: &'static VkContext,
        desc: NativeImageDesc,
        memory: VkDeviceMemory,
        memory_offset: VkDeviceSize,
        room: VkDeviceSize,
        memory_type: u32,
    ) -> Result<Self, VkError> {
        Self::create_bound_tiled(ctx, desc, memory, memory_offset, room, memory_type, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_bound_linear(
        ctx: &'static VkContext,
        desc: NativeImageDesc,
        memory: VkDeviceMemory,
        memory_offset: VkDeviceSize,
        room: VkDeviceSize,
        memory_type: u32,
        row_pitch: VkDeviceSize,
    ) -> Result<Self, VkError> {
        Self::create_bound_tiled(ctx, desc, memory, memory_offset, room, memory_type, Some(row_pitch))
    }

    fn create_bound_tiled(
        ctx: &'static VkContext,
        desc: NativeImageDesc,
        memory: VkDeviceMemory,
        memory_offset: VkDeviceSize,
        room: VkDeviceSize,
        memory_type: u32,
        linear_row_pitch: Option<VkDeviceSize>,
    ) -> Result<Self, VkError> {
        let info = Self::format(desc.dxgi_format)?;
        let mut params = Self::compute_create_params(&desc, info, true);
        if let Some(pitch) = linear_row_pitch {
            if !matches!(desc.image_type, VK_IMAGE_TYPE_2D | VK_IMAGE_TYPE_3D)
                || desc.mip_levels.max(1) != 1
                || desc.array_layers.max(1) != 1
                || desc.samples > VK_SAMPLE_COUNT_1_BIT
                || info.is_depth_stencil()
                || info.is_compressed
            {
                return Err(VkError::Unsupported("linear: expected a single-sample 2D or 3D colour image of one mip and layer".into()));
            }
            params.tiling = VK_IMAGE_TILING_LINEAR;
            let mut props = VkImageFormatProperties::default();
            let res = unsafe {
                (ctx.inst.get_physical_device_image_format_properties)(
                    ctx.physical_device,
                    info.vk_format,
                    desc.image_type,
                    VK_IMAGE_TILING_LINEAR,
                    params.usage,
                    params.flags,
                    &mut props,
                )
            };
            let bytes = pitch.saturating_mul(u64::from(desc.height.max(1))).saturating_mul(u64::from(desc.depth.max(1)));
            if res != VK_SUCCESS
                || props.maxExtent.width < desc.width.max(1)
                || props.maxExtent.height < desc.height.max(1)
                || props.maxExtent.depth < desc.depth.max(1)
                || props.sampleCounts & VK_SAMPLE_COUNT_1_BIT == 0
                || bytes > props.maxResourceSize
            {
                return Err(VkError::Unsupported(format!(
                    "linear: format {} usage {:#x} flags {:#x} not offered linear ({res})",
                    info.vk_format, params.usage, params.flags
                )));
            }
        }
        let image = Unbound::create(ctx, desc, info, params, false, "vkCreateImage(bound)")?;
        if let Some(want) = linear_row_pitch {
            let sub = VkImageSubresource { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, mipLevel: 0, arrayLayer: 0 };
            let mut layout = VkSubresourceLayout::default();
            unsafe { (ctx.dev.get_image_subresource_layout)(ctx.device, image.image, &sub, &mut layout) };
            desc.check_linear_layout(want, &layout)?;
        }
        let reqs = image.reqs;
        let fits = memory_type < 32 && reqs.memoryTypeBits & (1 << memory_type) != 0
            && memory_offset.is_multiple_of(reqs.alignment.max(1))
            && reqs.size <= room;
        if !fits {
            return Err(VkError::Unsupported(format!(
                "image needs {:#x} bytes aligned {:#x} in types {:#x}, memory offers {room:#x} at {memory_offset:#x} of type {memory_type}",
                reqs.size, reqs.alignment, reqs.memoryTypeBits
            )));
        }
        image.bind(memory, memory_offset, None, "vkBindImageMemory(bound)")
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_init(
        ctx: &'static VkContext,
        image: VkImage,
        memory: VkDeviceMemory,
        memory_offset: VkDeviceSize,
        memory_size: VkDeviceSize,
        allocation: Option<ImageMemory>,
        desc: NativeImageDesc,
        format_info: FormatInfo,
        params: CreateParams,
    ) -> Result<Self, VkError> {
        let effective_flags = params.flags;
        let effective_usage = params.usage;
        let view_type = match desc.image_type {
            VK_IMAGE_TYPE_1D => {
                if desc.array_layers > 1 {
                    VK_IMAGE_VIEW_TYPE_1D_ARRAY
                } else {
                    VK_IMAGE_VIEW_TYPE_1D
                }
            }
            VK_IMAGE_TYPE_3D => VK_IMAGE_VIEW_TYPE_3D,
            _ => {
                if desc.array_layers > 1 {
                    VK_IMAGE_VIEW_TYPE_2D_ARRAY
                } else {
                    VK_IMAGE_VIEW_TYPE_2D
                }
            }
        };

        let make_view = |aspect: VkFlags| -> Result<VkImageView, VkError> {
            let wanted = if aspect == VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT {
                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
            } else {
                VK_IMAGE_USAGE_SAMPLED_BIT
            };
            let usage = VkImageViewUsageCreateInfo {
                sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
                pNext: std::ptr::null(),
                usage: view_usage(ctx, format_info.vk_format, wanted & effective_usage, params.tiling == VK_IMAGE_TILING_LINEAR),
            };
            let vi = VkImageViewCreateInfo {
                sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                pNext: (&raw const usage).cast(),
                flags: 0,
                image,
                viewType: view_type,
                format: format_info.vk_format,
                components: VkComponentMapping::default(),
                subresourceRange: VkImageSubresourceRange::whole(
                    aspect,
                    desc.mip_levels.max(1),
                    if desc.image_type == VK_IMAGE_TYPE_3D {
                        1
                    } else {
                        desc.array_layers.max(1)
                    },
                ),
            };
            let mut view = VK_NULL_HANDLE;
            VkError::check("vkCreateImageView", unsafe {
                (ctx.dev.create_image_view)(ctx.device, &vi, std::ptr::null(), &mut view)
            })?;
            Ok(view)
        };

        let mut made = Self {
            ctx,
            image,
            memory,
            memory_offset,
            memory_size,
            allocation,
            desc,
            format_info,
            effective_usage,
            effective_flags,
            view_formats: params.view_formats,
            view_format_count: params.view_format_count,
            linear: params.tiling == VK_IMAGE_TILING_LINEAR,
            default_view: VK_NULL_HANDLE,
            depth_view: None,
            stencil_view: None,
            dsv_view: None,
            storage_views: Mutex::new(HashMap::new()),
            retile_views: Mutex::new(None),
            paged: None,
            share: None,
            generated_hud: Default::default(),
            urgent_init_pending: std::sync::atomic::AtomicBool::new(false),
        };
        if format_info.is_depth_stencil() {
            if format_info.has_depth {
                made.depth_view = Some(make_view(VK_IMAGE_ASPECT_DEPTH_BIT)?);
            }
            if format_info.has_stencil {
                made.stencil_view = Some(make_view(VK_IMAGE_ASPECT_STENCIL_BIT)?);
            }
            made.default_view = made.depth_view.or(made.stencil_view).unwrap_or(VK_NULL_HANDLE);
            made.dsv_view = if format_info.has_depth && format_info.has_stencil {
                Some(make_view(VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)?)
            } else {
                made.depth_view.or(made.stencil_view)
            };
        } else {
            made.default_view = make_view(VK_IMAGE_ASPECT_COLOR_BIT)?;
        }
        Ok(made)
    }

    #[inline]
    pub fn set_urgent_init_pending(&self, pending: bool) {
        self.urgent_init_pending
            .store(pending, std::sync::atomic::Ordering::Release);
    }

    #[inline]
    pub fn urgent_init_pending(&self) -> bool {
        self.urgent_init_pending
            .load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn owns_memory(&self) -> bool {
        self.allocation.is_some() || self.paged.is_some() || self.share.is_some()
    }

    pub fn shares_memory(&self) -> bool {
        self.share.is_some()
    }

    pub fn set_returning(&self, on: bool) {
        if let Some(allocation) = &self.allocation {
            allocation.set_returning(on);
        }
    }

    /// Whether the image's memory is a card-only type (render targets and depth on card), where GFX12 compresses it.
    pub fn card_only(&self) -> bool {
        self.allocation.as_ref().is_some_and(|a| super::memory::is_card_only(self.ctx, a.memory_type))
    }

    pub fn is_aliasable(&self) -> bool {
        (self.effective_flags & VK_IMAGE_CREATE_ALIAS_BIT) != 0
    }

    pub fn shared_allocation(&self) -> Option<ImageMemory> {
        alias_allocation_if_eligible(self.effective_flags, self.allocation.as_ref())
    }

    fn note_destroyed(&self, at: u64, len: u64, how: &'static str) {
        note_let_go(LetGo {
            at,
            len,
            how,
            destroyed: true,
            frame: crate::frame::current(),
            mip: 0,
            width: self.desc.width,
            height: self.desc.height,
            mips: self.desc.mip_levels,
            format: self.desc.dxgi_format,
        });
    }

    pub fn span(&self) -> Option<(u64, u64)> {
        if let Some(paged) = &self.paged {
            return Some((paged.space.address, paged.space.size));
        }
        self.allocation.as_ref().filter(|a| a.address != 0).map(|a| (a.address, a.size))
    }

    pub fn address(&self) -> Option<(u64, u64)> {
        if let Some(paged) = &self.paged {
            let bytes = paged.held_bytes().max(PAGE);
            return Some((paged.space.address + paged.offset(0, bytes), bytes));
        }
        self.allocation.as_ref().filter(|a| a.address != 0).map(|a| (a.address, a.size))
    }

    pub fn paged(&self) -> bool {
        self.paged.is_some()
    }

    pub fn held(&self) -> u64 {
        self.paged.as_ref().map_or(self.memory_size, Paged::held_bytes)
    }

    pub fn level_bytes(&self, mip: u32) -> Option<u64> {
        self.paged.as_ref().map(|paged| paged.level(mip))
    }

    /// The bytes the image holds now, without waiting: None while another thread holds its pages'
    /// lock. For the device-loss report, which must not wait.
    pub fn try_held(&self) -> Option<u64> {
        self.paged
            .as_ref()
            .map_or(Some(self.memory_size), |paged| held_bytes_now(&paged.state.held))
    }

    fn build_reach_batch(
        base: u64,
        start_at: u64,
        runs: &[super::memory::Allocation],
    ) -> Vec<crate::um::ImagePageMap> {
        let mut offset_at = start_at;
        runs.iter()
            .map(|run| {
                let entry = crate::um::ImagePageMap {
                    id: run.memory as u32,
                    offset: run.offset,
                    len: run.size as usize,
                    at: (base + offset_at) as usize,
                    cpu: run.window == 0,
                };
                offset_at += run.size;
                entry
            })
            .collect()
    }

    fn split_failed_reach_runs(
        runs: Vec<super::memory::Allocation>,
        keep_indices: &[usize],
    ) -> (Vec<super::memory::Allocation>, Vec<super::memory::Allocation>) {
        let mut keep = Vec::with_capacity(keep_indices.len());
        let mut release = Vec::with_capacity(runs.len().saturating_sub(keep_indices.len()));
        for (idx, mut run) in runs.into_iter().enumerate() {
            if keep_indices.contains(&idx) {
                run.mark_dirty();
                keep.push(run);
            } else {
                release.push(run);
            }
        }
        (keep, release)
    }

    pub fn reach(&self, mip: u32) -> bool {
        self.reach_uncovering(mip).is_some()
    }

    pub fn prepare_reach(&self, mip: u32) -> bool {
        self.reach_inner(mip, true).is_some()
    }

    pub fn reach_uncovering(&self, mip: u32) -> Option<std::ops::Range<u32>> {
        self.reach_inner(mip, false)
    }

    fn reach_inner(&self, mip: u32, stash_uncovered: bool) -> Option<std::ops::Range<u32>> {
        let Some(paged) = &self.paged else {
            return Some(mip..mip);
        };
        let want = paged.level(mip);
        let mut held = paged.held();
        if want > held.asked {
            held.asked = want;
            held.ticket += 1;
        }
        if held.bytes >= want {
            if stash_uncovered {
                return Some(mip..mip);
            }
            let pending = std::mem::replace(&mut held.uncovered_pending, 0);
            return Some(mask_to_range(pending, mip));
        }
        let to = finest_held(&paged.from, held.bytes).max(mip);
        let Some(runs) = super::memory::pages(self.ctx, want - held.bytes) else {
            noted(&PAGED[3], 1);
            return None;
        };
        let base = paged.space.address;
        let mut at = paged.offset(held.bytes, want);
        if let [run] = runs.as_slice() {
            if !crate::um::show_image_pages(
                run.memory as u32, run.offset, run.size as usize, (base + at) as usize, run.window == 0,
            ) {
                noted(&PAGED[3], 1);
                kept_after_failed_mapping(base + at, runs);
                return None;
            }
        } else {
            let entries = Self::build_reach_batch(base, at, &runs);
            if let Err(keep_indices) = crate::um::show_image_pages_batch(&entries) {
                noted(&PAGED[3], 1);
                let (keep_runs, release_runs) = Self::split_failed_reach_runs(runs, &keep_indices);
                if !keep_runs.is_empty() {
                    kept_after_failed_mapping(base + at, keep_runs);
                }
                drop(release_runs);
                return None;
            }
        }
        for mut run in runs {
            run.mark_dirty();
            let size = run.size;
            let zero_base = if run.window != 0 { run.window } else { (base + at) as usize };
            let mut zeroed = 0;
            for &(offset, bytes) in run.unknown() {
                unsafe { std::ptr::write_bytes((zero_base + offset as usize) as *mut u8, 0, bytes as usize) };
                zeroed += bytes;
            }
            noted(&ZERO[0], size);
            noted(&ZERO[1], zeroed);
            if let Some((prev_at, prev_run)) = held.runs.last_mut()
                && *prev_at + prev_run.size == at
                && prev_run.can_merge_with(&run)
            {
                prev_run.merge_adjacent(run);
            } else {
                held.runs.push((at, run));
            }
            at += size;
        }
        if paged.suffix {
            held.runs.sort_unstable_by_key(|(from, _)| *from);
        }
        paged.set_bytes(&mut held, want);
        let newly_mask = mip_range_mask(mip, to);
        if stash_uncovered {
            held.uncovered_pending |= newly_mask;
            Some(mip..to)
        } else {
            let combined = std::mem::replace(&mut held.uncovered_pending, 0) | newly_mask;
            Some(mask_to_range(combined, mip))
        }
    }

    pub fn keep_levels(&self, first: u32) {
        if let Some(paged) = &self.paged {
            let mut held = paged.held();
            if held.asked < held.bytes && paged.level(first) > held.asked {
                held.asked = held.bytes;
                held.ticket += 1;
            }
        }
    }

    pub fn plan_release(&self, mip: u32) -> Option<u64> {
        let paged = self.paged.as_ref()?;
        let want = paged.level(mip);
        let mut held = paged.held();
        if held.bytes <= want || held.asked == want {
            return None;
        }
        held.asked = want;
        held.ticket += 1;
        Some(held.ticket)
    }

    pub fn release(&self, mip: u32, ticket: u64) -> Option<(u64, bool)> {
        self.release_if(mip, ticket, || true)
    }

    pub fn release_if(
        &self,
        mip: u32,
        ticket: u64,
        allowed: impl FnOnce() -> bool,
    ) -> Option<(u64, bool)> {
        let paged = self.paged.as_ref()?;
        let want = paged.level(mip);
        let mut held = paged.held();
        if held.ticket != ticket || held.bytes <= want {
            return None;
        }
        if !allowed() {
            held.asked = held.bytes;
            held.ticket += 1;
            return None;
        }
        let lo = paged.offset(want, held.bytes);
        let at = paged.space.address + lo;
        let bytes = held.bytes - want;
        let hi = lo + bytes;
        for &(from, ref run) in &held.runs {
            if run.window == 0 && from < hi && from + run.size > lo {
                let slice_from = from.max(lo);
                let slice_len = (from + run.size).min(hi) - slice_from;
                unsafe {
                    std::ptr::write_bytes(
                        (paged.space.address + slice_from) as *mut u8,
                        0,
                        slice_len as usize,
                    )
                };
                noted(&ZERO[2], slice_len);
            }
        }
        let hidden = crate::um::hide_image_pages(at as usize, bytes as usize);
        note_let_go(LetGo {
            at,
            len: bytes,
            how: if hidden { "levels let go" } else { "levels let go, their pages kept (hiding them failed)" },
            destroyed: false,
            frame: crate::frame::current(),
            mip,
            width: self.desc.width,
            height: self.desc.height,
            mips: self.desc.mip_levels,
            format: self.desc.dxgi_format,
        });
        let mut gone = Vec::new();
        for (from, mut run) in std::mem::take(&mut held.runs) {
            if from >= hi || from + run.size <= lo {
                held.runs.push((from, run));
                continue;
            }
            if from < lo {
                let rest = run.split(lo - from).unwrap();
                held.runs.push((from, run));
                run = rest;
            } else if from + run.size > hi {
                let rest = run.split(hi - from).unwrap();
                held.runs.push((hi, rest));
            }
            if run.window != 0 {
                unsafe { std::ptr::write_bytes(run.window as *mut u8, 0, run.size as usize) };
                noted(&ZERO[2], run.size);
            }
            run.zeroed();
            gone.push(run);
        }
        paged.set_bytes(&mut held, want);
        held.uncovered_pending &= !mip_range_mask(0, mip);
        if hidden {
            noted(&PAGED[2], 1);
        } else {
            kept_after_failed_mapping(at, gone);
        }
        Some((bytes, hidden))
    }

    pub fn has_runs_in(&self, target: &super::memory::DrainTarget) -> bool {
        let Some(paged) = &self.paged else {
            return false;
        };
        if paged.held_bytes() == 0 {
            return false;
        }
        let held = paged.held();
        held.asked == held.bytes
            && held
                .runs
                .iter()
                .any(|(_, r)| target.matches(r.block_id(), r.offset, r.size))
    }

    pub fn prepare_relocate(&self, target: &super::memory::DrainTarget) -> Option<RelocatePlan> {
        let paged = self.paged.as_ref()?;
        let (ticket, base, spans) = {
            let held = paged.held();
            if held.asked != held.bytes || held.bytes == 0 {
                return None;
            }
            let spans: Vec<(u64, u64)> = held
                .runs
                .iter()
                .filter(|(_, r)| target.matches(r.block_id(), r.offset, r.size))
                .map(|&(from, ref r)| (from, r.size))
                .collect();
            if spans.is_empty() {
                return None;
            }
            (held.ticket, paged.space.address, spans)
        };
        let total_bytes: u64 = spans.iter().map(|&(_, sz)| sz).sum();
        let scratch = super::memory::reserve(self.ctx, total_bytes, PAGE)?;
        let mut copies = Vec::with_capacity(spans.len());
        let mut replacements = Vec::with_capacity(spans.len());
        let mut scratch_off = 0u64;
        for (from, size) in spans {
            let Some(new_runs) = super::memory::pages_into_existing(self.ctx, size) else {
                if scratch_off > 0 {
                    let hidden = crate::um::hide_image_pages(scratch.address as usize, scratch_off as usize);
                    if !hidden {
                        kept_after_failed_mapping(
                            scratch.address,
                            replacements.into_iter().flat_map(|(_, _, runs): (u64, u64, Vec<_>)| runs),
                        );
                    }
                }
                return None;
            };
            let dst_base = scratch.address + scratch_off;
            let mut sub_off = 0u64;
            let iter = new_runs.into_iter();
            let mut mapped_runs = Vec::new();
            for mut run in iter {
                let run_sz = run.size;
                run.mark_dirty();
                if !crate::um::show_image_pages(
                    run.memory as u32,
                    run.offset,
                    run_sz as usize,
                    (dst_base + sub_off) as usize,
                    false,
                ) {
                    kept_after_failed_mapping(dst_base + sub_off, std::iter::once(run));
                    let mapped_so_far = scratch_off + sub_off;
                    if mapped_so_far > 0 {
                        let hidden = crate::um::hide_image_pages(scratch.address as usize, mapped_so_far as usize);
                        if !hidden {
                            kept_after_failed_mapping(
                                scratch.address,
                                replacements
                                    .into_iter()
                                    .flat_map(|(_, _, runs): (u64, u64, Vec<_>)| runs)
                                    .chain(mapped_runs),
                            );
                        }
                    }
                    return None;
                }
                sub_off += run_sz;
                mapped_runs.push(run);
            }
            copies.push((base + from, dst_base, size));
            replacements.push((from, size, mapped_runs));
            scratch_off += size;
        }
        Some(RelocatePlan {
            ticket,
            base,
            scratch,
            scratch_mapped_len: total_bytes,
            copies,
            replacements,
            total_bytes,
        })
    }

    pub fn commit_relocate(
        &self,
        plan: &mut RelocatePlan,
    ) -> Option<Vec<super::memory::Allocation>> {
        let paged = self.paged.as_ref()?;
        if !plan.unmap_scratch() {
            return None;
        }
        let mut held = paged.held();
        if held.ticket != plan.ticket || held.asked != held.bytes {
            return None;
        }
        for &(from, size, _) in &plan.replacements {
            if !held.runs.iter().any(|(f, r)| *f == from && r.size == size) {
                return None;
            }
        }
        let replacements = std::mem::take(&mut plan.replacements);
        let mut old_runs = Vec::with_capacity(replacements.len());
        for (from, size, new_runs) in replacements {
            let Some(idx) = held.runs.iter().position(|(f, r)| *f == from && r.size == size) else {
                continue;
            };
            let (_, old_run) = held.runs.swap_remove(idx);
            let mut sub_off = 0u64;
            let mut failed = false;
            let mut iter = new_runs.into_iter();
            while let Some(mut run) = iter.next() {
                let run_sz = run.size;
                run.mark_dirty();
                if !crate::um::show_image_pages(
                    run.memory as u32,
                    run.offset,
                    run_sz as usize,
                    (plan.base + from + sub_off) as usize,
                    run.window == 0,
                ) {
                    kept_after_failed_mapping(
                        plan.base + from + sub_off,
                        std::iter::once(run).chain(iter),
                    );
                    failed = true;
                    break;
                }
                held.runs.push((from + sub_off, run));
                sub_off += run_sz;
            }
            if failed {
                kept_after_failed_mapping(plan.base + from, std::iter::once(old_run));
            } else {
                old_runs.push(old_run);
            }
        }
        held.runs.sort_unstable_by_key(|(from, _)| *from);
        Some(old_runs)
    }

    pub fn mip_extent(&self, mip: u32) -> (u32, u32, u32) {
        self.desc.mip_extent(mip)
    }

    pub fn mip_element_extent(&self, mip: u32) -> (u32, u32, u32) {
        self.desc.mip_element_extent(mip, self.format_info.block_dim)
    }

    pub fn hold_retile_views(&self) -> std::sync::Arc<RetileViews> {
        let mut views = self.retile_views.lock().unwrap_or_else(|e| e.into_inner());
        views.get_or_insert_with(|| std::sync::Arc::new(RetileViews::new(self.ctx, self.desc.mip_levels))).clone()
    }

    /// destroys the views with the last hold: each takes a place in the driver's table, and RTX 50 cards run out.
    pub fn release_retile_views(&self, held: std::sync::Arc<RetileViews>) {
        let mut views = self.retile_views.lock().unwrap_or_else(|e| e.into_inner());
        drop(held);
        if views.as_ref().is_some_and(|views| std::sync::Arc::strong_count(views) == 1) {
            *views = None;
        }
    }

    /// the view lives until the last hold of [`Self::hold_retile_views`] goes, or as long as the image if nobody holds.
    pub fn storage_view_for_retile(&self, mip: u32) -> Result<VkImageView, VkError> {
        let views = self.hold_retile_views();
        let Some(slot) = views.views.get(mip as usize) else {
            return Err(VkError::InvalidArgument(format!(
                "mip {mip} out of range (mips={})",
                self.desc.mip_levels
            )));
        };
        let cached = slot.load(std::sync::atomic::Ordering::Acquire);
        if cached != VK_NULL_HANDLE {
            return Ok(cached);
        }
        let view_fmt = self.format_info.storage_view_format;
        if view_fmt == VK_FORMAT_UNDEFINED
            || (self.effective_usage & VK_IMAGE_USAGE_STORAGE_BIT) == 0
        {
            return Err(VkError::Unsupported(format!(
                "DXGI format {} does not support direct storage views",
                self.desc.dxgi_format
            )));
        }
        let is_3d = self.desc.image_type == VK_IMAGE_TYPE_3D;
        let layers = if is_3d { 1 } else { self.desc.array_layers.max(1) };
        let view_type = match self.desc.image_type {
            VK_IMAGE_TYPE_1D => if layers > 1 { VK_IMAGE_VIEW_TYPE_1D_ARRAY } else { VK_IMAGE_VIEW_TYPE_1D },
            VK_IMAGE_TYPE_3D => VK_IMAGE_VIEW_TYPE_3D,
            _ => if layers > 1 { VK_IMAGE_VIEW_TYPE_2D_ARRAY } else { VK_IMAGE_VIEW_TYPE_2D },
        };
        let usage = VkImageViewUsageCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            pNext: std::ptr::null(),
            usage: VK_IMAGE_USAGE_STORAGE_BIT,
        };
        let vi = VkImageViewCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            pNext: (&raw const usage).cast(),
            flags: 0,
            image: self.image,
            viewType: view_type,
            format: view_fmt,
            components: VkComponentMapping::default(),
            subresourceRange: VkImageSubresourceRange {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                baseMipLevel: mip,
                levelCount: 1,
                baseArrayLayer: 0,
                layerCount: layers,
            },
        };
        let mut view = VK_NULL_HANDLE;
        VkError::check("vkCreateImageView(retile_storage)", unsafe {
            (self.ctx.dev.create_image_view)(self.ctx.device, &vi, std::ptr::null(), &mut view)
        })?;
        match slot.compare_exchange(
            VK_NULL_HANDLE,
            view,
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
        ) {
            Ok(_) => Ok(view),
            Err(existing) => {
                unsafe { (self.ctx.dev.destroy_image_view)(self.ctx.device, view, std::ptr::null()) };
                Ok(existing)
            }
        }
    }

    pub fn storage_view(&self, mip: u32, layer: u32) -> Result<VkImageView, VkError> {
        self.storage_view_as(mip, layer, self.format_info.storage_view_format)
    }

    pub fn typed_storage_view(&self) -> Result<VkImageView, VkError> {
        self.storage_view_as(0, 0, self.format_info.vk_format)
    }

    fn storage_view_as(&self, mip: u32, layer: u32, view_fmt: VkFormat) -> Result<VkImageView, VkError> {
        if mip >= self.desc.mip_levels.max(1) {
            return Err(VkError::InvalidArgument(format!(
                "mip {mip} out of range (mips={})",
                self.desc.mip_levels
            )));
        }
        let is_3d = self.desc.image_type == VK_IMAGE_TYPE_3D;
        let eff_layer = if is_3d { 0 } else { layer };
        if !is_3d && eff_layer >= self.desc.array_layers.max(1) {
            return Err(VkError::InvalidArgument(format!(
                "layer {eff_layer} out of range (layers={})",
                self.desc.array_layers
            )));
        }
        if view_fmt == VK_FORMAT_UNDEFINED
            || (self.effective_usage & VK_IMAGE_USAGE_STORAGE_BIT) == 0
        {
            return Err(VkError::Unsupported(format!(
                "DXGI format {} does not support direct storage views",
                self.desc.dxgi_format
            )));
        }

        let key = (mip, eff_layer, view_fmt);
        {
            let cache = self.storage_views.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(&view) = cache.get(&key) {
                return Ok(view);
            }
        }

        if view_fmt == self.format_info.vk_format
            && view_usage(self.ctx, view_fmt, VK_IMAGE_USAGE_STORAGE_BIT, self.linear) & VK_IMAGE_USAGE_STORAGE_BIT == 0
        {
            return Err(VkError::Unsupported(format!("no storage image support for format {view_fmt}")));
        }
        let view_type = match self.desc.image_type {
            VK_IMAGE_TYPE_1D => VK_IMAGE_VIEW_TYPE_1D,
            VK_IMAGE_TYPE_3D => VK_IMAGE_VIEW_TYPE_3D,
            _ => VK_IMAGE_VIEW_TYPE_2D,
        };
        let usage = VkImageViewUsageCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            pNext: std::ptr::null(),
            usage: VK_IMAGE_USAGE_STORAGE_BIT,
        };
        let vi = VkImageViewCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            pNext: (&raw const usage).cast(),
            flags: 0,
            image: self.image,
            viewType: view_type,
            format: view_fmt,
            components: VkComponentMapping::default(),
            subresourceRange: VkImageSubresourceRange {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                baseMipLevel: mip,
                levelCount: 1,
                baseArrayLayer: eff_layer,
                layerCount: 1,
            },
        };
        let mut view = VK_NULL_HANDLE;
        VkError::check("vkCreateImageView(storage)", unsafe {
            (self.ctx.dev.create_image_view)(self.ctx.device, &vi, std::ptr::null(), &mut view)
        })?;

        let mut cache = self.storage_views.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&existing) = cache.get(&key) {
            drop(cache);
            unsafe { (self.ctx.dev.destroy_image_view)(self.ctx.device, view, std::ptr::null()) };
            return Ok(existing);
        }
        cache.insert(key, view);
        Ok(view)
    }

    pub fn create_custom_view(
        &self,
        view_type: u32,
        vk_format: VkFormat,
        components: VkComponentMapping,
        subresource_range: VkImageSubresourceRange,
    ) -> Result<VkImageView, VkError> {
        let vi = VkImageViewCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            image: self.image,
            viewType: view_type,
            format: vk_format,
            components,
            subresourceRange: subresource_range,
        };
        let mut view = VK_NULL_HANDLE;
        VkError::check("vkCreateImageView(custom)", unsafe {
            (self.ctx.dev.create_image_view)(self.ctx.device, &vi, std::ptr::null(), &mut view)
        })?;
        Ok(view)
    }
}

/// one storage view for each level, made when a retile first writes it.
pub struct RetileViews {
    ctx: &'static VkContext,
    views: Box<[std::sync::atomic::AtomicU64]>,
}

impl RetileViews {
    fn new(ctx: &'static VkContext, levels: u32) -> Self {
        let views = (0..levels.max(1)).map(|_| std::sync::atomic::AtomicU64::new(VK_NULL_HANDLE)).collect();
        Self { ctx, views }
    }
}

impl Drop for RetileViews {
    fn drop(&mut self) {
        for view in self.views.iter_mut().map(|view| *view.get_mut()).filter(|&view| view != VK_NULL_HANDLE) {
            // SAFETY: a view made here; whoever recorded with it held it until the card was done.
            unsafe { (self.ctx.dev.destroy_image_view)(self.ctx.device, view, std::ptr::null()) };
        }
    }
}

impl Drop for NativeImage {
    fn drop(&mut self) {
        let dev = &self.ctx.dev;
        let device = self.ctx.device;

        let mut cache = self.storage_views.lock().unwrap_or_else(|e| e.into_inner());
        for (_, view) in cache.drain() {
            if view != VK_NULL_HANDLE {
                unsafe { (dev.destroy_image_view)(device, view, std::ptr::null()) };
            }
        }
        drop(cache);
        // the views go before the image they are of.
        *self.retile_views.get_mut().unwrap_or_else(|e| e.into_inner()) = None;

        let views = [Some(self.default_view), self.depth_view, self.stencil_view, self.dsv_view];
        for (i, &view) in views.iter().enumerate() {
            if let Some(v) = view && v != VK_NULL_HANDLE && !views[..i].contains(&view) {
                unsafe { (dev.destroy_image_view)(device, v, std::ptr::null()) };
            }
        }

        if self.image != VK_NULL_HANDLE {
            crate::console_side::unregister_readback(self.image);
            unsafe { (dev.destroy_image)(device, self.image, std::ptr::null()) };
        }
        if self.paged.is_none()
            && self.allocation.as_ref().is_none_or(ImageMemory::last)
            && let Some((at, len)) = self.span()
        {
            self.note_destroyed(at, len, "image destroyed");
        }
        if let Some(paged) = &self.paged {
            let mut held = paged.held();
            let runs = std::mem::take(&mut held.runs);
            let hidden = held.bytes == 0
                || crate::um::hide_image_pages((paged.space.address + paged.offset(0, held.bytes)) as usize, held.bytes as usize);
            self.note_destroyed(
                paged.space.address,
                paged.space.size,
                if hidden { "image destroyed" } else { "image destroyed, its pages kept (hiding them failed)" },
            );
            if hidden {
                super::memory::retire_zero(runs.into_iter().map(|(_, run)| run).collect());
            } else {
                kept_after_failed_mapping(
                    paged.space.address,
                    runs.into_iter().map(|(_, run)| run),
                );
            }
            paged.set_bytes(&mut held, 0);
        }
    }
}

fn held_bytes_now(held: &Mutex<Held>) -> Option<u64> {
    match held.try_lock() {
        Ok(h) => Some(h.bytes),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner().bytes),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

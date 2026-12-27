pub(crate) mod handle_views;
pub(crate) mod indexed;
pub(crate) mod mirror;
pub(crate) mod native;
pub(crate) mod slot;
#[allow(clippy::missing_safety_doc)]
pub mod staged;

use std::sync::Arc;

use crate::d3d12x::backend::{
    NativeImageHandle, SamplerDesc, VkCommandBuffer, VkFormat, VkImageView, VkPipelineLayout,
    VkSampler,
};
use crate::d3d12x::textures::ImageViewKey;
use crate::resource::ResourceDesc;
use crate::vk::ffi::{VkDescriptorSetLayout, VkFlags, VkImageViewCreateInfo};
use crate::vk::host::Descriptors;
use crate::vk::{VkContext, VkError};

pub(crate) use indexed::numbers::null_words;
pub(crate) use native::encode_cbv_vsharp;
#[cfg(test)]
pub(crate) use native::encode_structured_buffer_vsharp;
pub(crate) use native::{
    encode_buffer_view, encode_offline_image_tsharp, encode_structure_view, read_uav_buffer_range,
};
pub use native::{encode_typed_buffer_vsharp, encode_vertex_buffer_vsharp};
pub(crate) use slot::{RTV_INCREMENT, increment};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Held {
    Buffer,
    Tsharp,
    ImageHandle,
    Header,
}

impl Held {
    pub(crate) fn is_image(self) -> bool {
        self != Self::Buffer
    }
}

#[inline]
pub(crate) fn held(words: &[u32; 8]) -> Held {
    held_by(words, crate::d3d12x::slot_map::heaps_hold_indexed)
}

#[inline]
pub(crate) fn held_by(words: &[u32; 8], indexed: impl FnOnce() -> bool) -> Held {
    if words[3] >> 28 >= 8 {
        Held::Tsharp
    } else if !indexed() {
        Held::Buffer
    } else if mirror::is_texture(words) {
        Held::Header
    } else if indexed::is_image_handle(words) {
        Held::ImageHandle
    } else {
        Held::Buffer
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ImageSlotWords {
    pub slot: [u32; 8],
}

const GFX10_AND_VK_ADDRESS_MODES: [(u32, u32); 5] = [(0, 0), (1, 1), (2, 2), (6, 3), (3, 4)];

const BORDERS: [[f32; 4]; 3] = [[0.0; 4], [0.0, 0.0, 0.0, 1.0], [1.0; 4]];

fn address_mode(d3d12: u32) -> (u32, u32) {
    GFX10_AND_VK_ADDRESS_MODES
        .get(d3d12.wrapping_sub(1) as usize)
        .copied()
        .unwrap_or((0, 0))
}

fn d3d12_address_mode(gfx10: u32) -> u32 {
    GFX10_AND_VK_ADDRESS_MODES
        .iter()
        .position(|&(mode, _)| mode == gfx10)
        .map_or(4, |i| i as u32 + 1)
}

fn compare_op(d3d12: u32) -> u32 {
    if (1..=8).contains(&d3d12) { d3d12 - 1 } else { 0 }
}

fn border_code(color: [f32; 4]) -> u32 {
    BORDERS.iter().position(|&b| b == color).map_or(0, |i| i as u32)
}

/// The title writes its bias for the upscaler into `bias_secondary` of its shared samplers, always FidelityFX's amount:
/// with an upscaler of ours running it only marks them, and `offset` is that upscaler's amount, 0 at native included.
fn world_bias(desc: &SamplerDesc, offset: impl FnOnce() -> f32) -> f32 {
    let title = if desc.bias_secondary.is_finite() { desc.bias_secondary.clamp(-2.0, 1.9375) } else { 0.0 };
    let world = desc.min >= 2 && desc.mip >= 2;
    if desc.unnormalized || !world && title == 0.0 {
        return desc.bias;
    }
    let offset = offset();
    let ours = offset != 0.0 || crate::frame::external_upscaler();
    desc.bias + if ours { offset } else { title }
}

pub(crate) fn to_vk_sampler_desc(desc: &SamplerDesc) -> crate::vk::SamplerDesc {
    use crate::vk::ffi::{
        VK_SAMPLER_REDUCTION_MODE_MAX, VK_SAMPLER_REDUCTION_MODE_MIN,
        VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE,
    };
    let vk_addr = |i: usize| address_mode(desc.address[i]).1;
    desc.warn_custom_border();
    let max_lod = if desc.mip == 0 { desc.min_lod } else { desc.max_lod };
    crate::vk::SamplerDesc {
        // GFX10/CreateSamplerX filter values: 0=point, 1=bilinear, 2=aniso_point, 3=aniso_bilinear.
        mag_filter: u32::from(desc.mag == 1 || desc.mag == 3),
        min_filter: u32::from(desc.min == 1 || desc.min == 3),
        mipmap_mode: u32::from(desc.mip >= 2),
        address_u: vk_addr(0),
        address_v: vk_addr(1),
        address_w: vk_addr(2),
        mip_lod_bias_bits: crate::vk::descriptors::canonical_f32_bits(world_bias(desc, crate::frame::world_mip_bias)),
        anisotropy_enable: desc.anisotropy > 1 && (desc.mag >= 2 || desc.min >= 2),
        max_anisotropy_bits: crate::vk::descriptors::canonical_f32_bits(
            desc.anisotropy.clamp(1, 16) as f32,
        ),
        compare_enable: desc.compare != 0,
        compare_op: compare_op(desc.compare),
        min_lod_bits: crate::vk::descriptors::canonical_f32_bits(desc.min_lod.clamp(0.0, 1000.0)),
        max_lod_bits: crate::vk::descriptors::canonical_f32_bits(max_lod.clamp(0.0, 1000.0)),
        border_color: 2 * border_code(desc.border),
        unnormalized_coordinates: desc.unnormalized,
        reduction_mode: match desc.mode {
            1 => VK_SAMPLER_REDUCTION_MODE_MIN,
            2 => VK_SAMPLER_REDUCTION_MODE_MAX,
            _ => VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE,
        },
        preserve_anisotropy: false,
    }
}

fn unsigned_fixed(v: f32, hi: f32) -> u32 {
    ((v.clamp(0.0, hi) * 256.0) as u32) & 0xFFF
}

fn signed_fixed(v: f32, lo: f32, hi: f32) -> u32 {
    ((v.clamp(lo, hi) * 256.0) as i32 as u32) & 0x3FFF
}

pub(crate) fn encode_gfx10_ssharp(s: &SamplerDesc) -> [u32; 4] {
    s.warn_custom_border();
    let ratio = match s.anisotropy {
        0 | 1 => 0,
        2..=3 => 1,
        4..=7 => 2,
        8..=15 => 3,
        _ => 4,
    };
    let ratio = if s.mag >= 2 || s.min >= 2 { ratio } else { 0 };
    let address = |i: usize| address_mode(s.address[i]).0;
    let perf_mip = s.perf_mip.unwrap_or(if ratio != 0 { ratio + 6 } else { 0 });
    let bias_secondary = (s.bias_secondary.clamp(-2.0, 1.9375) * 16.0) as i32 as u32 & 0x3F;
    [
        address(0)
            | (address(1) << 3)
            | (address(2) << 6)
            | (ratio << 9)
            | ((s.compare.saturating_sub(1) & 7) << 12)
            | (u32::from(s.unnormalized) << 15)
            | ((ratio >> 1) << 16)
            | (ratio << 21)
            | (u32::from(s.truncate) << 27)
            | (u32::from(!s.cube_wrap) << 28)
            | ((s.mode & 3) << 29),
        unsigned_fixed(s.min_lod, 15.0)
            | (unsigned_fixed(s.max_lod, 15.0) << 12)
            | ((perf_mip & 0xF) << 24)
            | ((s.perf_z & 0xF) << 28),
        signed_fixed(s.bias, -32.0, 31.0)
            | (bias_secondary << 14)
            | ((s.mag & 3) << 20)
            | ((s.min & 3) << 22)
            | ((s.z & 3) << 24)
            | ((s.mip & 3) << 26)
            | (u32::from(s.aniso_override) << 29),
        border_code(s.border) << 30,
    ]
}

/// The caller checks the raw clamp and border fields before using their fallbacks.
fn decode_gfx10_ssharp(w: [u32; 4]) -> SamplerDesc {
    let field = |word: u32, at: u32, bits: u32| (word >> at) & ((1 << bits) - 1);
    let signed = |value: u32, bits: u32| ((value << (32 - bits)) as i32 >> (32 - bits)) as f32;
    let address = |at| d3d12_address_mode(field(w[0], at, 3));
    SamplerDesc {
        mag: field(w[2], 20, 2),
        min: field(w[2], 22, 2),
        mip: field(w[2], 26, 2),
        z: field(w[2], 24, 2),
        mode: field(w[0], 29, 2),
        address: [address(0), address(3), address(6)],
        min_lod: field(w[1], 0, 12) as f32 / 256.0,
        max_lod: field(w[1], 12, 12) as f32 / 256.0,
        bias: signed(field(w[2], 0, 14), 14) / 256.0,
        bias_secondary: signed(field(w[2], 14, 6), 6) / 16.0,
        anisotropy: 1 << field(w[0], 9, 3).min(4),
        compare: field(w[0], 12, 3) + 1,
        border: BORDERS
            .get(field(w[3], 30, 2) as usize)
            .copied()
            .unwrap_or([0.0; 4]),
        unnormalized: field(w[0], 15, 1) != 0,
        truncate: field(w[0], 27, 1) != 0,
        cube_wrap: field(w[0], 28, 1) == 0,
        aniso_override: field(w[2], 29, 1) != 0,
        perf_mip: Some(field(w[1], 24, 4)),
        perf_z: field(w[1], 28, 4),
    }
}

fn create_view(
    ctx: &VkContext,
    mut info: VkImageViewCreateInfo,
    usage: Option<VkFlags>,
    min_lod: f32,
) -> Result<VkImageView, VkError> {
    use crate::vk::ffi::{
        VK_NULL_HANDLE, VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT,
        VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO, VkImageViewMinLodCreateInfoEXT,
        VkImageViewUsageCreateInfo,
    };
    let clamp = VkImageViewMinLodCreateInfoEXT {
        sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT,
        pNext: std::ptr::null(),
        minLod: min_lod,
    };
    let clamped: *const std::ffi::c_void = if min_lod > 0.0 && ctx.extensions.image_view_min_lod {
        (&raw const clamp).cast()
    } else {
        std::ptr::null()
    };
    let shown = usage;
    let usage = usage.map(|usage| VkImageViewUsageCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
        pNext: clamped,
        usage,
    });
    info.pNext = usage
        .as_ref()
        .map_or(clamped, |usage| std::ptr::from_ref(usage).cast());
    let mut view = VK_NULL_HANDLE;
    // SAFETY: a view of a live image, of levels and layers inside it.
    let res =
        unsafe { (ctx.dev.create_image_view)(ctx.device, &info, std::ptr::null(), &mut view) };
    VkError::check("vkCreateImageView", res)?;
    if let Some(usage) = shown {
        indexed::heap::viewed(view, &info, usage);
    }
    Ok(view)
}

pub(crate) enum DescriptorBackend {
    Native(native::NativeDescriptors),
    Indexed(Arc<indexed::IndexedDescriptors>),
}

impl DescriptorBackend {
    pub(crate) fn new(ctx: &'static VkContext, mode: Descriptors) -> Result<Self, VkError> {
        match mode {
            Descriptors::Native => Ok(Self::Native(native::NativeDescriptors::new(ctx))),
            Descriptors::Indexed => indexed::IndexedDescriptors::new(ctx).map(|i| {
                crate::d3d12x::slot_map::heaps_hold_indexed_handles();
                Self::Indexed(Arc::new(i))
            }),
        }
    }

    pub(crate) fn set_layouts(&self) -> &[VkDescriptorSetLayout] {
        match self {
            Self::Native(native) => native.set_layouts(),
            Self::Indexed(indexed) => indexed.set_layouts(),
        }
    }

    pub(crate) fn placed<'a>(&self, words: &'a [u32]) -> std::borrow::Cow<'a, [u32]> {
        match self {
            Self::Native(_) => std::borrow::Cow::Borrowed(words),
            Self::Indexed(indexed) => indexed.placed(words),
        }
    }

    #[inline]
    pub(crate) fn roots(&self) -> Option<&indexed::roots::Roots> {
        match self {
            Self::Native(_) => None,
            Self::Indexed(indexed) => indexed.roots(),
        }
    }

    #[inline]
    pub(crate) fn cells(&self) -> Option<&indexed::cells::Cells> {
        match self {
            Self::Native(_) => None,
            Self::Indexed(indexed) => indexed.cells(),
        }
    }

    pub(crate) fn indexed(&self) -> bool {
        matches!(self, Self::Indexed(_))
    }

    pub(crate) fn layout_description(&self) -> Vec<u8> {
        match self {
            Self::Native(_) => b"native: no set layouts".to_vec(),
            Self::Indexed(indexed) => indexed.layout_description(),
        }
    }

    pub(crate) fn native(&self) -> Option<&native::NativeDescriptors> {
        match self {
            Self::Native(native) => Some(native),
            Self::Indexed(indexed) => indexed.native(),
        }
    }

    #[inline]
    pub(crate) fn bind(
        &self,
        cmd: VkCommandBuffer,
        bind_point: u32,
        pipeline_layout: VkPipelineLayout,
    ) {
        match self {
            Self::Native(_) => {}
            Self::Indexed(indexed) => indexed.bind(cmd, bind_point, pipeline_layout),
        }
    }

    #[inline]
    pub(crate) fn regain(&self, cmd: VkCommandBuffer, seen: &mut Option<u32>) -> bool {
        match self {
            Self::Native(_) => false,
            Self::Indexed(indexed) => indexed.regain(cmd, seen),
        }
    }

    pub(crate) fn heap(&self) -> Option<&'static indexed::heap::Heap> {
        match self {
            Self::Native(_) => None,
            Self::Indexed(indexed) => indexed.heap(),
        }
    }

    #[inline]
    pub(crate) fn atomic_uav_key(&self, key: ImageViewKey) -> Option<ImageViewKey> {
        match self {
            Self::Native(_) => None,
            Self::Indexed(_) => indexed::atomic_uav_key(key),
        }
    }

    pub(crate) fn zero_image_slot(
        &self,
        res: &ResourceDesc,
        key: ImageViewKey,
    ) -> Option<ImageSlotWords> {
        match self {
            Self::Native(native) => native.zero_image_slot(res, key),
            Self::Indexed(_) => None,
        }
    }

    pub(crate) fn sampled_image_slot(
        &self,
        view: VkImageView,
        key: ImageViewKey,
        vk_format: VkFormat,
        samples: u32,
        extent: [u32; 3],
    ) -> Option<ImageSlotWords> {
        match self {
            Self::Native(native) => native.sampled_image_slot(view, key, vk_format, samples),
            Self::Indexed(indexed) => indexed.sampled_image_slot(view, key, vk_format, samples, extent),
        }
    }

    pub(crate) fn storage_image_slot(
        &self,
        view: VkImageView,
        atomic_view: Option<VkImageView>,
        key: ImageViewKey,
        vk_format: VkFormat,
        samples: u32,
        extent: [u32; 3],
    ) -> Option<ImageSlotWords> {
        match self {
            Self::Native(native) => {
                native.storage_image_slot(view, atomic_view, key, vk_format, samples)
            }
            Self::Indexed(indexed) => {
                indexed.storage_image_slot(view, atomic_view, key, vk_format, samples, extent)
            }
        }
    }

    pub(crate) fn sampler_slot(
        &self,
        desc: &SamplerDesc,
        fallback_ssharp: [u32; 4],
    ) -> (VkSampler, [u32; 4]) {
        match self {
            Self::Native(native) => native.sampler_slot(desc, fallback_ssharp),
            Self::Indexed(indexed) => indexed.sampler_slot(desc),
        }
    }

    pub(crate) fn literal_sampler_slot(&self, ssharp: [u32; 4], compare: bool) -> Option<u32> {
        match self {
            Self::Native(_) => None,
            Self::Indexed(indexed) => indexed.literal_sampler_slot(ssharp, compare),
        }
    }

    #[inline]
    pub(crate) fn unregister_image_view(&self, view: VkImageView) {
        match self {
            Self::Native(_) => {}
            Self::Indexed(indexed) => indexed.unregister_image_view(view),
        }
    }

    pub(crate) fn resolve_uav_clear_image(
        &self,
        address: u64,
        primary: NativeImageHandle,
        cpu_handle: u64,
    ) -> NativeImageHandle {
        match self {
            Self::Native(native) => native.resolve_uav_clear_image(address, primary, cpu_handle),
            Self::Indexed(indexed) => indexed.resolve_uav_clear_image(address, primary, cpu_handle),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn to_vk_sampler_desc_maps_address_compare_border_and_clamps_lod() {
        let d = SamplerDesc {
            mag: 1,
            min: 0,
            mip: 2,
            z: 0,
            mode: 0,
            address: [2, 3, 4],
            min_lod: -5.0,
            max_lod: 5000.0,
            bias: -0.0,
            bias_secondary: 0.0,
            anisotropy: 32,
            compare: 5,
            border: [1.0, 1.0, 1.0, 1.0],
            unnormalized: true,
            truncate: false,
            cube_wrap: true,
            aniso_override: true,
            perf_mip: None,
            perf_z: 0,
        };
        let vk = to_vk_sampler_desc(&d);
        assert_eq!(vk.mag_filter, 1);
        assert_eq!(vk.min_filter, 0);
        assert_eq!(vk.mipmap_mode, 1);
        assert_eq!((vk.address_u, vk.address_v, vk.address_w), (1, 2, 3));
        assert_eq!(vk.mip_lod_bias_bits, 0.0f32.to_bits());
        assert!(!vk.anisotropy_enable);
        assert_eq!(vk.max_anisotropy_bits, 16.0f32.to_bits());
        assert!(vk.compare_enable);
        assert_eq!(vk.compare_op, 4);
        assert_eq!(vk.min_lod_bits, 0.0f32.to_bits());
        assert_eq!(vk.max_lod_bits, 1000.0f32.to_bits());
        assert_eq!(vk.border_color, 4);
        assert!(vk.unnormalized_coordinates);
    }
}

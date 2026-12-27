//! Set 0 ([`pengvin_shader::indexed_abi`]): binding 0 globals, 1 samplers (slots 0-1 defaults, `2..LITERAL_SAMPLERS` the programs' own `S#`), 2..=28 sampled image arrays, 29..=63 storage image arrays.
//! Slot 0 of every image array is a 1x1 zeroed image: a released slot points back at it and is reused only once every list recording then is reset and the card passed those submissions ([`give_back`]).
//! Rewriting an entry a pending command buffer uses is outside the Vulkan spec (`UPDATE_UNUSED_WHILE_PENDING` covers only unused entries); the README's debt says what it costs.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;
use pengvin_probe::{Condvar, Mutex, MutexGuard};

use super::native::NativeDescriptors;
use super::{ImageSlotWords, create_view, decode_gfx10_ssharp, mirror, to_vk_sampler_desc};
use crate::d3d12x::backend::{LANE, NativeImageHandle, SamplerDesc, VkCommandBuffer, VkPipelineLayout};
use crate::d3d12x::textures::{self, ImageViewKey};
use crate::vk::context::DescriptorIndexing;
use crate::vk::descriptors::canonical_f32_bits;
use crate::vk::ffi::{
    VK_ACCESS_2_SHADER_READ_BIT, VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
    VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
    VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT,
    VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
    VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
    VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_FILTER_NEAREST, VK_FORMAT_D16_UNORM_S8_UINT,
    VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_FORMAT_R8_UINT, VK_FORMAT_R16_UINT,
    VK_FORMAT_R32_SINT, VK_FORMAT_R32_UINT, VK_FORMAT_R32G32B32A32_SFLOAT,
    VK_FORMAT_R32G32B32A32_SINT, VK_FORMAT_R32G32B32A32_UINT, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_TYPE_1D,
    VK_IMAGE_TYPE_2D, VK_IMAGE_TYPE_3D, VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_USAGE_STORAGE_BIT,
    VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_VIEW_TYPE_1D, VK_IMAGE_VIEW_TYPE_1D_ARRAY,
    VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_VIEW_TYPE_3D,
    VK_IMAGE_VIEW_TYPE_CUBE, VK_IMAGE_VIEW_TYPE_CUBE_ARRAY,
    VK_NULL_HANDLE,
    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_CLEAR_BIT,
    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
    VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE,
    VK_SHADER_STAGE_ALL,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
    VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, VkComponentMapping,
    VkDescriptorBufferInfo, VkDescriptorImageInfo, VkDescriptorPool, VkDescriptorPoolCreateInfo,
    VkDescriptorPoolSize, VkDescriptorSet, VkDescriptorSetAllocateInfo, VkDescriptorSetLayout,
    VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutBindingFlagsCreateInfo,
    VkDescriptorSetLayoutCreateInfo, VkDescriptorType, VkFlags,
    VkFormat, VkImage, VkImageMemoryBarrier2, VkImageSubresourceRange,
    VkImageView, VkImageViewCreateInfo, VkMemoryBarrier2,
    VkSampler, VkWriteDescriptorSet,
};
use crate::vk::host::TitleMemory;
use crate::vk::image::DedicatedImage;
use crate::vk::{VkBufferAlloc, VkContext, VkError};
use pengvin_shader::indexed_abi::{
    BINDING_CELLS, BINDING_GLOBALS, BINDING_SAMPLED_BASE, BINDING_SAMPLERS, BINDING_STORAGE_BASE,
    BINDING_STORED_CELLS, HEADER_PACKED, MAX_CELLS,
    IMG_ATOMIC_NUMBER_WORD, IMG_FLAG_IS_CUBE_ARRAY, IMG_FLAG_IS_R32_ATOMIC, IMG_FLAG_IS_UAV, IMG_MAGIC_HI, IMG_MIN_LOD_WORD,
    IMG_NUMBER_WORD, IMG_SLOT_MASK, IMG_WIDE, MAX_SAMPLED_IMAGES, MAX_SAMPLERS, MAX_STORAGE_IMAGES, NUM_COUNT, NUM_F32, NUM_I32,
    NUM_U32, RuntimeGlobals, SDIM_1D, SDIM_1D_ARRAY, SDIM_2D, SDIM_2D_ARRAY, SDIM_2DMS, SDIM_2DMS_ARRAY,
    SDIM_3D, SDIM_COUNT, SDIM_CUBE, SDIM_CUBE_ARRAY, TOTAL_BINDINGS, UAV_B5G5R5A1, UDIM_1D,
    UDIM_1D_ARRAY, UDIM_2D_ARRAY, UDIM_2DMS, UDIM_2DMS_ARRAY, UDIM_3D, UDIM_COUNT, UFAM_F32_UNKNOWN, UFAM_I32_UNKNOWN,
    UFAM_R32I, UFAM_R32UI, UFAM_U32_UNKNOWN, dxgi_numeric_class, encode_image_handle,
    encode_sampler_handle_lod, joined_sampled_capacity, joined_sampled_slot, joined_storage_capacity, joined_storage_slot, flat_word, joined_word, JOINED_WORD, sampled_binding, sampled_binding_capacity, sampler_lod_words,
    sdim_to_udim, storage_binding, view_type_to_sdim,
};

const DEFAULT_LITERAL_SLOT: u32 = 0;
const DEFAULT_COMPARE_LITERAL_SLOT: u32 = 1;
const FIRST_LITERAL_SLOT: u32 = 2;
const LITERAL_SAMPLERS: u32 = 1024;

/// Where the programs' own `S#` are kept, in [`object_store::shaders_dir`]: [`LITERALS_MAGIC`], then each `S#`
/// as four little-endian words followed by a comparison byte, in slot order starting at 2.
const LITERALS_FILE: &str = "literal-samplers.bin";
const LITERALS_MAGIC: &[u8; 8] = b"VLITSMP3";
const LITERAL_RECORD_SIZE: usize = 17;
const WANTED: &str = "wanted";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct LiteralKey {
    ssharp: [u32; 4],
    compare: bool,
}

impl LiteralKey {
    fn default_slot(self) -> u32 {
        if self.compare {
            DEFAULT_COMPARE_LITERAL_SLOT
        } else {
            DEFAULT_LITERAL_SLOT
        }
    }

    fn sampler_or_default(self, sampler: Option<VkSampler>, defaults: [VkSampler; 2]) -> VkSampler {
        sampler.unwrap_or_else(|| defaults[self.default_slot() as usize])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Globals {
    abi: RuntimeGlobals,
    trail: u64,
}

const _: () = assert!(std::mem::offset_of!(Globals, trail) == crate::vk::warps::GLOBAL);

fn globals(memory: TitleMemory) -> RuntimeGlobals {
    let (arena_gpu_va, space_size) = match memory {
        TitleMemory::Identity => (0, 1 << 37),
        TitleMemory::Rebased { base, size } => (base, size),
    };
    RuntimeGlobals {
        arena_gpu_va,
        space_size,
        ..RuntimeGlobals::default()
    }
}

pengvin_core::switch!(JOINED_IMAGES = "dev.gpu.joined_images", Never, Launch, "Finds images of every number type in one table.");

#[derive(Clone, Copy)]
pub(crate) struct Room {
    most: u32,
    joined: bool,
    cells: bool,
    flat: bool,
}

impl Room {
    fn array(self, binding: u32) -> u32 {
        match (self.flat, binding >= BINDING_STORAGE_BASE) {
            (false, _) => binding,
            (true, false) => BINDING_SAMPLED_BASE,
            (true, true) => BINDING_STORAGE_BASE,
        }
    }
}

impl From<u32> for Room {
    fn from(most: u32) -> Self {
        Self { most, joined: false, cells: false, flat: false }
    }
}

fn capacity(binding: u32, room: impl Into<Room>) -> u32 {
    let Room { most, joined, .. } = room.into();
    let slots = if binding >= BINDING_STORAGE_BASE {
        let family = (binding - BINDING_STORAGE_BASE) / UDIM_COUNT;
        if joined { joined_storage_capacity(family) } else { MAX_STORAGE_IMAGES }
    } else {
        let array = binding - BINDING_SAMPLED_BASE;
        let (class, dim) = (array / SDIM_COUNT, array % SDIM_COUNT);
        if joined { joined_sampled_capacity(class, dim) } else { sampled_binding_capacity(class, dim) }
    };
    slots.min(most)
}

fn joined(binding: u32, slot: u32) -> Option<(u32, u32)> {
    if binding >= BINDING_STORAGE_BASE {
        let array = binding - BINDING_STORAGE_BASE;
        let (family, dim) = (array / UDIM_COUNT, array % UDIM_COUNT);
        return matches!(family, UFAM_U32_UNKNOWN | UFAM_I32_UNKNOWN)
            .then(|| (storage_binding(UFAM_F32_UNKNOWN, dim), joined_storage_slot(family) + slot));
    }
    let array = binding - BINDING_SAMPLED_BASE;
    let (class, dim) = (array / SDIM_COUNT, array % SDIM_COUNT);
    (class != NUM_F32).then(|| (sampled_binding(NUM_F32, dim), joined_sampled_slot(class, dim) + slot))
}

fn given(binding: u32, room: Room) -> u32 {
    if room.flat {
        return if binding >= BINDING_STORAGE_BASE { MAX_STORAGE_IMAGES } else { MAX_SAMPLED_IMAGES };
    }
    if room.joined && joined(binding, 0).is_none() {
        capacity(binding, room.most)
    } else {
        capacity(binding, room)
    }
}

fn image_slots(ty: VkDescriptorType, room: impl Into<Room>) -> u32 {
    let room = room.into();
    (BINDING_SAMPLED_BASE..TOTAL_BINDINGS)
        .filter(|&b| kind(b) == ty)
        .map(|b| capacity(b, room))
        .sum()
}

fn sampler_slots(most: u32) -> u32 {
    MAX_SAMPLERS.min(LITERAL_SAMPLERS.saturating_add(most))
}

fn unsupported(indexing: &DescriptorIndexing, room: impl Into<Room>) -> Option<String> {
    let room = room.into();
    let mut missing: Vec<_> = indexing.missing.iter().map(|s| (*s).to_owned()).collect();
    let l = &indexing.limits;
    let samplers = sampler_slots(room.most);
    let cells = if room.cells { MAX_CELLS } else { 0 };
    let sampled = image_slots(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, room) + cells;
    let storage = image_slots(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, room) + cells;
    // a sampler is a descriptor but not a resource
    let resources = 1 + sampled + storage;
    let all = resources + samplers;
    missing.extend(
        [
            ("maxPerStageDescriptorUpdateAfterBindUniformBuffers", l.max_per_stage_descriptor_update_after_bind_uniform_buffers, 1),
            ("maxDescriptorSetUpdateAfterBindUniformBuffers", l.max_descriptor_set_update_after_bind_uniform_buffers, 1),
            ("maxPerStageDescriptorUpdateAfterBindSamplers", l.max_per_stage_descriptor_update_after_bind_samplers, samplers),
            ("maxDescriptorSetUpdateAfterBindSamplers", l.max_descriptor_set_update_after_bind_samplers, samplers),
            ("maxPerStageDescriptorUpdateAfterBindSampledImages", l.max_per_stage_descriptor_update_after_bind_sampled_images, sampled),
            ("maxDescriptorSetUpdateAfterBindSampledImages", l.max_descriptor_set_update_after_bind_sampled_images, sampled),
            ("maxPerStageDescriptorUpdateAfterBindStorageImages", l.max_per_stage_descriptor_update_after_bind_storage_images, storage),
            ("maxDescriptorSetUpdateAfterBindStorageImages", l.max_descriptor_set_update_after_bind_storage_images, storage),
            ("maxPerStageUpdateAfterBindResources", l.max_per_stage_update_after_bind_resources, resources),
            ("maxUpdateAfterBindDescriptorsInAllPools", l.max_update_after_bind_descriptors_in_all_pools, all),
        ]
        .into_iter()
        .filter(|&(_, limit, need)| limit < need)
        .map(|(name, limit, need)| format!("{name} of {need}, not {limit}")),
    );
    (!missing.is_empty()).then(|| format!("indexed descriptors need {}", missing.join(", ")))
}

fn kind(binding: u32) -> VkDescriptorType {
    if binding >= BINDING_STORAGE_BASE {
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
    } else {
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
    }
}

/// The DXGI format a handle is classed by: a stencil plane is `R8_UINT` (62).
fn handle_format(key: ImageViewKey, vk_format: crate::d3d12x::backend::VkFormat) -> u32 {
    let vk_format = vk_format as VkFormat;
    let stencil = key.is_stencil()
        || vk_format == VK_FORMAT_R8_UINT
        || matches!(
            vk_format,
            VK_FORMAT_D16_UNORM_S8_UINT
                | VK_FORMAT_D24_UNORM_S8_UINT
                | VK_FORMAT_D32_SFLOAT_S8_UINT
        ) && matches!(key.dxgi_format, 60..=62);
    if stencil { 62 } else { key.dxgi_format }
}

fn storage_class(key: ImageViewKey, vk_format: crate::d3d12x::backend::VkFormat) -> (u32, u32) {
    if key.dxgi_format == 86 && vk_format == VK_FORMAT_R16_UINT {
        return (UAV_B5G5R5A1, UFAM_U32_UNKNOWN);
    }
    let class = dxgi_numeric_class(handle_format(key, vk_format));
    (class, class)
}

// The title reads GFX10 T# dimensions directly for palettes, depth reduction, water culling and
// the haze and wind volumes, and the levels to choose one of the depth pyramid's in hidden object
// tests. Only a gather reads a minimum LOD from word 4, and no gather takes a volume, so there the
// word holds the depth.
fn set_extent(words: &mut [u32; 8], [width, height, depth]: [u32; 3], base_mip: u32, last_mip: u32) {
    let last_x = width.clamp(1, 1 << 14) - 1;
    let last_y = match words[0] & 0xF {
        SDIM_1D | SDIM_1D_ARRAY => 0,
        _ => height.clamp(1, 1 << 14) - 1,
    };
    words[1] |= last_x << 30;
    words[2] = (last_x >> 2) | (last_y << 14);
    words[3] = base_mip.min(0xF) << 12 | last_mip.min(0xF) << 16;
    if words[0] & 0xF == SDIM_3D {
        words[4] = depth.clamp(1, 1 << 13) - 1;
    }
}

fn four_floats(vk_format: crate::d3d12x::backend::VkFormat) -> u32 {
    u32::from(vk_format as VkFormat == VK_FORMAT_R32G32B32A32_SFLOAT) << IMG_WIDE.1
}

fn storage_handle(
    dim: u32,
    class: u32,
    slot: u32,
    atomic: u32,
    extent: [u32; 3],
    base_mip: u32,
) -> [u32; 8] {
    let mut words = encode_image_handle(dim, class, true, false, slot, atomic);
    set_extent(&mut words, extent, base_mip, base_mip);
    words
}

fn sampled_handle(dim: u32, class: u32, slot: u32, extent: [u32; 3], key: ImageViewKey) -> [u32; 8] {
    let mut words = encode_image_handle(dim, class, false, dim == SDIM_CUBE_ARRAY, slot, 0);
    set_extent(&mut words, extent, key.base_mip, key.base_mip + key.mip_count.max(1) - 1);
    if dim != SDIM_3D {
        let min_lod = (f32::from_bits(key.min_lod) - key.base_mip as f32).max(0.0);
        words[IMG_MIN_LOD_WORD] = (min_lod.clamp(0.0, 4095.0 / 256.0) * 256.0).round() as u32;
    }
    words
}

pub(crate) fn is_image_handle(words: &[u32; 8]) -> bool {
    let w0 = words[0];
    if w0 >> 16 != IMG_MAGIC_HI
        || w0 & 0xFE00 != 0
        || w0 & 0xF >= SDIM_COUNT
        || words[IMG_NUMBER_WORD..JOINED_WORD].iter().any(|&word| !numbers::is_number(word))
        || words[JOINED_WORD] != 0 && !JOINED_IMAGES.on() && !LANE.on()
    {
        return false;
    }
    let [_, slots, dimensions, mip, tail, ..] = *words;
    let class = (w0 >> 4) & 3;
    let dim = w0 & 0xF;
    let storage = w0 & IMG_FLAG_IS_UAV != 0;
    let mask = match dim {
        SDIM_1D | SDIM_1D_ARRAY => 0xFFF,
        _ => 0x0FFF_CFFF,
    };
    if dimensions & !mask != 0 || mip & !(0xF_F000 | 1 << IMG_WIDE.1) != 0 {
        return false;
    }
    let slot = slots & IMG_SLOT_MASK;
    if storage {
        let atomic = slot >> 16;
        w0 & IMG_FLAG_IS_CUBE_ARRAY == 0
            && (1..MAX_STORAGE_IMAGES).contains(&(slot & 0xFFFF))
            && (class != UAV_B5G5R5A1 || atomic == 0)
            && (w0 & IMG_FLAG_IS_R32_ATOMIC != 0) == (atomic != 0)
            && (dim == SDIM_3D && tail < 1 << 13 || tail == 0)
    } else {
        class < NUM_COUNT
            && w0 & IMG_FLAG_IS_R32_ATOMIC == 0
            && (1..MAX_SAMPLED_IMAGES).contains(&slot)
            && tail < if dim == SDIM_3D { 1 << 13 } else { 4096 }
    }
}

/// Whether a storage handle's word 0 is of a stencil plane, which reads as `NUM_U32`.
fn stencil_handle(w0: u32) -> bool {
    w0 >> 16 == IMG_MAGIC_HI && w0 & IMG_FLAG_IS_UAV != 0 && (w0 >> 4) & 3 == NUM_U32
}

/// [`sampler_lod_words`] of `desc`: its LOD range as u4.8 and its bias as s6.8.
fn lod_words(desc: &crate::vk::SamplerDesc) -> [u32; 2] {
    let u48 = |bits: u32| (f32::from_bits(bits).clamp(0.0, 4095.0 / 256.0) * 256.0).round() as u32;
    let bias = (f32::from_bits(desc.mip_lod_bias_bits).clamp(-32.0, 8191.0 / 256.0) * 256.0).round()
        as i32 as u32;
    sampler_lod_words(
        u48(desc.min_lod_bits),
        u48(desc.max_lod_bits),
        bias,
        desc.unnormalized_coordinates,
    )
}

fn dummy_view(binding: u32) -> (usize, u32, VkFormat, u32) {
    if binding < BINDING_STORAGE_BASE {
        let array = binding - BINDING_SAMPLED_BASE;
        let format = match array / SDIM_COUNT {
            NUM_U32 => VK_FORMAT_R32G32B32A32_UINT,
            NUM_I32 => VK_FORMAT_R32G32B32A32_SINT,
            _ => VK_FORMAT_R32G32B32A32_SFLOAT,
        };
        let (image, view_type, layers) = match array % SDIM_COUNT {
            SDIM_1D => (0, VK_IMAGE_VIEW_TYPE_1D, 1),
            SDIM_3D => (2, VK_IMAGE_VIEW_TYPE_3D, 1),
            SDIM_CUBE => (1, VK_IMAGE_VIEW_TYPE_CUBE, 6),
            SDIM_1D_ARRAY => (0, VK_IMAGE_VIEW_TYPE_1D_ARRAY, 1),
            SDIM_2D_ARRAY => (1, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 1),
            SDIM_CUBE_ARRAY => (1, VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, 6),
            SDIM_2DMS => (3, VK_IMAGE_VIEW_TYPE_2D, 1),
            SDIM_2DMS_ARRAY => (3, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 1),
            _ => (1, VK_IMAGE_VIEW_TYPE_2D, 1),
        };
        return (image, view_type, format, layers);
    }
    let array = binding - BINDING_STORAGE_BASE;
    let (r32, format) = match array / UDIM_COUNT {
        UFAM_U32_UNKNOWN => (0, VK_FORMAT_R32G32B32A32_UINT),
        UFAM_I32_UNKNOWN => (0, VK_FORMAT_R32G32B32A32_SINT),
        UFAM_R32UI => (4, VK_FORMAT_R32_UINT),
        UFAM_R32I => (4, VK_FORMAT_R32_SINT),
        _ => (0, VK_FORMAT_R32G32B32A32_SFLOAT),
    };
    let (image, view_type) = match array % UDIM_COUNT {
        UDIM_1D => (0, VK_IMAGE_VIEW_TYPE_1D),
        UDIM_3D => (2, VK_IMAGE_VIEW_TYPE_3D),
        UDIM_1D_ARRAY => (0, VK_IMAGE_VIEW_TYPE_1D_ARRAY),
        UDIM_2D_ARRAY => (1, VK_IMAGE_VIEW_TYPE_2D_ARRAY),
        UDIM_2DMS => (3, VK_IMAGE_VIEW_TYPE_2D),
        UDIM_2DMS_ARRAY => (3, VK_IMAGE_VIEW_TYPE_2D_ARRAY),
        _ => (1, VK_IMAGE_VIEW_TYPE_2D),
    };
    (r32 + image, view_type, format, 1)
}

struct Slots {
    room: Room,
    small: bool,
    next: HashMap<u32, u32>,
    free: HashMap<u32, Vec<u32>>,
    retired: Arc<Mutex<Vec<(u32, u32)>>>,
    views: HashMap<VkImageView, Vec<(u32, u32)>>,
    samplers: HashMap<crate::vk::SamplerDesc, (VkSampler, u32)>,
    literals: HashMap<LiteralKey, u32>,
    next_literal: u32,
    live: HashMap<u32, u64>,
    full: HashMap<u32, u64>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ArraySlots {
    pub live: u64,
    pub held: u64,
    pub capacity: u64,
    pub full: u64,
}

impl std::iter::Sum for ArraySlots {
    fn sum<I: Iterator<Item = Self>>(arrays: I) -> Self {
        arrays.fold(Self::default(), |a, c| Self {
            live: a.live + c.live,
            held: a.held + c.held,
            capacity: a.capacity + c.capacity,
            full: a.full + c.full,
        })
    }
}

impl Slots {
    fn new(room: impl Into<Room>) -> Self {
        Self {
            room: room.into(),
            small: false,
            next: HashMap::new(),
            free: HashMap::new(),
            retired: Arc::default(),
            views: HashMap::new(),
            samplers: HashMap::new(),
            literals: HashMap::new(),
            next_literal: FIRST_LITERAL_SLOT,
            live: HashMap::new(),
            full: HashMap::new(),
        }
    }

    fn census(&self, binding: u32) -> ArraySlots {
        let given = u64::from(self.next.get(&binding).copied().unwrap_or(1).saturating_sub(1));
        let live = self.live.get(&binding).copied().unwrap_or(0);
        let free = self.free.get(&binding).map_or(0, Vec::len) as u64;
        let retired = self
            .retired
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(b, _)| b == binding)
            .count() as u64;
        ArraySlots {
            live,
            held: given.saturating_sub(live + free + retired),
            capacity: u64::from(self.capacity(binding)),
            full: self.full.get(&binding).copied().unwrap_or(0),
        }
    }

    fn capacity(&self, binding: u32) -> u32 {
        given(binding, self.room).min(sets::capacity(binding).filter(|_| self.small).unwrap_or(u32::MAX))
    }

    fn image(&mut self, view: VkImageView, binding: u32) -> Option<(u32, bool)> {
        let most = self.capacity(binding);
        if let Some(&(_, slot)) = self
            .views
            .get(&view)
            .and_then(|held| held.iter().find(|&&(b, _)| b == binding))
        {
            return Some((slot, false));
        }
        for (binding, slot) in self
            .retired
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain(..)
        {
            self.free.entry(binding).or_default().push(slot);
        }
        let slot = match self.free.get_mut(&binding).and_then(Vec::pop) {
            Some(slot) => slot,
            None => {
                let next = self.next.entry(binding).or_insert(1);
                if *next >= most {
                    *self.full.entry(binding).or_default() += 1;
                    return None;
                }
                let slot = *next;
                *next += 1;
                slot
            }
        };
        self.views.entry(view).or_default().push((binding, slot));
        *self.live.entry(binding).or_default() += 1;
        Some((slot, true))
    }

    fn release(&mut self, view: VkImageView) -> Vec<(u32, u32)> {
        let freed = self.views.remove(&view).unwrap_or_default();
        for &(binding, _) in &freed {
            if let Some(live) = self.live.get_mut(&binding) {
                *live = live.saturating_sub(1);
            }
        }
        freed
    }

    fn repoint(&mut self, old: VkImageView, new: VkImageView) -> Vec<(u32, u32)> {
        if old == new {
            return Vec::new();
        }
        let moved = self.views.remove(&old).unwrap_or_default();
        if !moved.is_empty() {
            self.views.entry(new).or_default().extend(&moved);
        }
        moved
    }

    fn retiring(&self, freed: Vec<(u32, u32)>) -> Retiring {
        Retiring {
            freed,
            retired: self.retired.clone(),
        }
    }

    fn next_sampler(&self) -> u32 {
        LITERAL_SAMPLERS + self.samplers.len() as u32
    }

    /// `key`'s slot among the programs' own, and whether it was given just now. `None` when full: the program reads the default sampler's slot, not remembered past this run.
    fn literal(&mut self, key: LiteralKey) -> Option<(u32, bool)> {
        if let Some(&slot) = self.literals.get(&key) {
            return Some((slot, false));
        }
        let slot = self.next_literal;
        if slot >= LITERAL_SAMPLERS {
            return None;
        }
        self.next_literal += 1;
        self.literals.insert(key, slot);
        Some((slot, true))
    }

    fn unmade(&mut self, key: LiteralKey) {
        self.literals.remove(&key);
        self.next_literal -= 1;
    }

    /// The `i`th kept `S#` takes slot `i + FIRST_LITERAL_SLOT` whatever became of those before it, as the programs that run remembered read them.
    fn rekept(&mut self, key: LiteralKey, made: bool) -> Option<u32> {
        let slot = self.next_literal;
        if slot >= LITERAL_SAMPLERS {
            return None;
        }
        self.next_literal += 1;
        if made {
            self.literals.entry(key).or_insert(slot);
        }
        Some(slot)
    }
}

#[derive(Default)]
struct KeptFile {
    file: Option<std::fs::File>,
    backup: Option<std::path::PathBuf>,
    next_slot: u32,
    pending: BTreeMap<u32, LiteralKey>,
    stopped: Option<fn()>,
}

impl KeptFile {
    fn append(&mut self, slot: u32, key: LiteralKey) {
        let Some(file) = self.file.as_mut() else {
            return;
        };
        self.pending.insert(slot, key);
        while let Some(key) = self.pending.remove(&self.next_slot) {
            // each slot must survive a crash before the next one is written
            let written = file
                .write_all(&literal_record(key))
                .and_then(|()| file.sync_data())
                .and_then(|()| match &self.backup {
                    Some(path) => checkpoint(path, file),
                    None => Ok(()),
                });
            if let Err(e) = written {
                tracing::warn!(err = %e, "indexed descriptors: literal samplers no longer kept");
                self.stop();
                self.file = None;
                self.pending.clear();
                return;
            }
            self.next_slot += 1;
        }
    }

    fn waiting_for(&self, slot: u32) -> bool {
        self.file.is_some() && self.next_slot <= slot
    }

    fn stop(&mut self) {
        if let Some(stopped) = self.stopped.take() {
            stopped();
        }
    }
}

#[derive(Default)]
struct LiteralLedger {
    file: Mutex<KeptFile>,
    changed: Condvar,
}

impl LiteralLedger {
    fn intern(
        &self,
        slots: &Mutex<Slots>,
        key: LiteralKey,
        make: impl FnOnce(u32) -> bool,
    ) -> Result<u32, (u32, &'static str)> {
        let placed = {
            let mut slots = slots.lock().unwrap_or_else(|e| e.into_inner());
            match slots.literal(key) {
                Some((slot, new)) if !new || make(slot) => Ok((slot, new)),
                Some(_) => {
                    slots.unmade(key);
                    Err("a program's own sampler is not made and reads the default sampler")
                }
                None => {
                    tracing::warn!("indexed descriptors: literal sampler slots full");
                    Err(
                        "a program's own sampler finds the literal sampler slots full and reads the default sampler",
                    )
                }
            }
        };
        let (slot, new) = placed.inspect_err(|_| {
            self.file.lock().unwrap_or_else(|e| e.into_inner()).stop();
        }).map_err(|why| (key.default_slot(), why))?;
        self.keep(slot, new.then_some(key));
        Ok(slot)
    }

    fn keep(&self, slot: u32, new: Option<LiteralKey>) {
        let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(key) = new {
            file.append(slot, key);
            self.changed.notify_all();
        }
        self.wait_for(file, slot);
    }

    fn wait_for(&self, file: MutexGuard<'_, KeptFile>, slot: u32) {
        // even a second caller for the same slot must wait before it can save a program ID
        let _file = self
            .changed
            .wait_while(file, |file| file.waiting_for(slot))
            .unwrap_or_else(|e| e.into_inner());
    }

    #[cfg(test)]
    fn unlock(&self) {
        if let Some(file) = self.file.lock().unwrap_or_else(|e| e.into_inner()).file.as_ref() {
            let _ = file.unlock();
        }
    }
}

/// Released slots (pointed at their array's dummy) return to [`Slots`] only once every command buffer recording now is reset or released and the card passed every submission made by now (the sweep reads each lane's point under its lock).
/// Not since 0: a list the title closed once and keeps would hold every slot released after it opened, and a streamed tour releases more 1D textures than the 1D array holds, so it would fill.
fn give_back(retiring: Retiring) {
    crate::d3d12x::sync::retire_since(retiring, crate::d3d12x::sync::now());
}

struct Retiring {
    freed: Vec<(u32, u32)>,
    retired: Arc<Mutex<Vec<(u32, u32)>>>,
}

impl Drop for Retiring {
    fn drop(&mut self) {
        let mut retired = self.retired.lock().unwrap_or_else(|e| e.into_inner());
        retired.append(&mut self.freed);
        #[cfg(test)]
        {
            drop(retired);
            drop(SLOTS_DROPPED.0.lock().unwrap_or_else(|e| e.into_inner()));
            SLOTS_DROPPED.1.notify_all();
        }
    }
}

#[cfg(test)]
static SLOTS_DROPPED: (Mutex<()>, pengvin_probe::Condvar) = (Mutex::new(()), pengvin_probe::Condvar::new());

#[derive(Clone, Copy)]
struct LiteralFile<'a> {
    path: &'a Path,
    lost: fn() -> bool,
    held_elsewhere: fn(),
    stopped: fn(),
}

impl LiteralFile<'_> {
    fn open(&self) -> (Vec<LiteralKey>, Option<std::fs::File>) {
        if crate::d3d12x::compiler::is_beside() {
            return (numbered(self.path), None);
        }
        let (kept, file) = open_literals(self.path, self.lost, self.held_elsewhere);
        if file.is_none() {
            (self.stopped)();
        }
        (kept, file)
    }
}

pub(crate) mod heap;
pub(crate) mod numbers;
pub(crate) mod roots;
mod sets;
pub(in crate::d3d12x) mod cells;
mod texels;

pub(in crate::d3d12x) const TEXEL_LAYOUT_REVISION: u8 = 3;

pub(crate) struct IndexedDescriptors {
    ctx: &'static VkContext,
    layouts: Vec<VkDescriptorSetLayout>,
    owned: Vec<VkDescriptorSetLayout>,
    small: bool,
    texels: Option<texels::Table>,
    roots: Option<roots::Roots>,
    cells: Option<cells::Cells>,
    numbers: Option<numbers::Numbers>,
    heap: Option<&'static heap::Heap>,
    sets: [VkDescriptorSet; sets::COUNT],
    dummies: Vec<VkImageView>,
    pool: VkDescriptorPool,
    globals: VkBufferAlloc,
    images: Vec<DedicatedImage>,
    default_samplers: [VkSampler; 2],
    slots: Mutex<Slots>,
    ledger: LiteralLedger,
    native: Option<NativeDescriptors>,
}

impl IndexedDescriptors {
    #[inline]
    pub(crate) fn native(&self) -> Option<&NativeDescriptors> {
        self.native.as_ref()
    }

    pub(crate) fn new(ctx: &'static VkContext) -> Result<Self, VkError> {
        let path = crate::d3d12x::object_store::shaders_dir().join(LITERALS_FILE);
        let literals = Some(LiteralFile {
            path: &path,
            lost: crate::d3d12x::object_store::new_sampler_generation,
            held_elsewhere: crate::d3d12x::object_store::forget_here,
            stopped: crate::d3d12x::object_store::stop_keeping,
        });
        let official = ctx.host().shader_target().is_some_and(|target| {
            target.nvidia_shapes && !target.nvk_ir && target.addresses == pengvin_shader::spirv::Addresses::Rebased
        });
        let small = official && !LANE.on() && sets::SMALL_SETS.on() && ctx.properties.limits.max_bound_descriptor_sets >= sets::COUNT as u32;
        let whole = Room { most: u32::MAX, joined: true, cells: false, flat: false };
        if official && ctx.extensions.descriptor_heap {
            let mut descriptors = Self::with_most(ctx, Room { flat: true, ..whole }, literals, false)?;
            if let Some(heap) = descriptors.heap.filter(|_| roots::ROOT_BUFFERS.on() && crate::um::host_window().is_none()) {
                descriptors.roots = Some(roots::Roots::in_heap(ctx, heap)?);
            }
            return Ok(descriptors);
        }
        let joined = official && !small && (JOINED_IMAGES.on() || LANE.on()) && unsupported(&ctx.descriptor_indexing, whole).is_none();
        let room = Room { joined, ..whole };
        let cells = official
            && (cells::CARD_CELLS.on() || LANE.on())
            && ctx.descriptor_indexing.cells
            && crate::um::host_window().is_none()
            && unsupported(&ctx.descriptor_indexing, Room { cells: true, ..room }).is_none();
        let mut descriptors = Self::with_most(ctx, Room { cells, ..room }, literals, small)?;
        if cells {
            match cells::Cells::new(ctx, descriptors.home(BINDING_CELLS)) {
                Ok(cells) => descriptors.cells = Some(cells),
                Err(why) => tracing::info!(%why, "formatted buffers stay on device addresses"),
            }
        }
        if ctx.host().shader_target().is_some_and(|target| target.nvk_ir && target.addresses == pengvin_shader::spirv::Addresses::Direct) {
            descriptors.cells = descriptors.numbered().then(|| cells::Cells::numbered(ctx)).flatten();
            match texels::Table::new(ctx) {
                Ok(table) => {
                    descriptors.layouts.push(table.layout);
                    descriptors.texels = Some(table);
                }
                Err(why) => tracing::info!(%why, "formatted loads stay on device addresses"),
            }
        }
        if descriptors.texels.is_none()
            && roots::ROOT_BUFFERS.on()
            && crate::um::host_window().is_none()
            && official
        {
            match roots::Roots::new(ctx) {
                Ok(roots) => {
                    descriptors.layouts.truncate(1);
                    descriptors.layouts.push(roots.layout);
                    descriptors.layouts.extend(descriptors.owned.iter().skip(2));
                    descriptors.roots = Some(roots);
                }
                Err(why) => tracing::info!(%why, "constants stay on device addresses"),
            }
        }
        Ok(descriptors)
    }

    fn with_most(
        ctx: &'static VkContext,
        room: impl Into<Room>,
        literals: Option<LiteralFile>,
        small: bool,
    ) -> Result<Self, VkError> {
        let given: Room = room.into();
        // The heap holds the title's views, and set 0 only what stands in for none.
        let room = if given.flat { Room::from(2) } else { given };
        if let Some(why) = unsupported(&ctx.descriptor_indexing, room) {
            return Err(VkError::Unsupported(why));
        }
        let words = Globals { abi: globals(ctx.host().title_memory()), trail: crate::vk::warps::global() };
        let heap = if given.flat { Some(heap::start(ctx, words)?) } else { None };
        let globals = ctx.create_fed_buffer(size_of_val(&words) as u64, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true)?;
        unsafe { globals.mapped.cast::<Globals>().write(words) };
        let mut set_0 = Self {
            ctx,
            globals,
            layouts: Vec::new(),
            owned: Vec::new(),
            small,
            texels: None,
            roots: None,
            cells: None,
            numbers: numbers::Numbers::new(ctx, heap.is_some(), given.joined && given.cells && LANE.on()),
            heap,
            pool: VK_NULL_HANDLE,
            sets: [VK_NULL_HANDLE; sets::COUNT],
            dummies: Vec::new(),
            images: Vec::new(),
            default_samplers: [VK_NULL_HANDLE; 2],
            slots: Mutex::new(Slots { small, ..Slots::new(given) }),
            ledger: LiteralLedger::default(),
            native: ctx.descriptors().heap().map(|heap| {
                mirror::open(heap, ctx.host().shader_target().map_or_else(Default::default, |target| target.nvk_features));
                NativeDescriptors::new(ctx)
            }),
        };
        for index in 0..if small { sets::COUNT } else { 1 } {
            let bindings = layout_bindings(room);
            let layout = if small { set_layout(ctx, small_bindings(bindings, index))? } else { set_layout(ctx, bindings)? };
            set_0.owned.push(layout);
        }
        set_0.layouts.clone_from(&set_0.owned);
        set_0.pool = pool(ctx, room, set_0.owned.len() as u32)?;
        set_0.sets = [allocate_set(ctx, set_0.pool, set_0.owned[0])?; sets::COUNT];
        for index in (1..set_0.owned.len()).filter(|&index| index != pengvin_shader::spirv::ROOT_SET as usize) {
            set_0.sets[index] = allocate_set(ctx, set_0.pool, set_0.owned[index])?;
        }
        set_0.populate()?;
        tracing::info!(bindings = TOTAL_BINDINGS, small_sets = small, joined_images = given.joined, heap = given.flat, "indexed descriptors: set 0 made");
        if let Some(literals) = literals {
            set_0.keep_literals(literals);
        }
        mirror::ready();
        Ok(set_0)
    }

    fn keep_literals(&mut self, literals: LiteralFile) {
        let (kept, file) = literals.open();
        let (set, heap) = (self.home(BINDING_SAMPLERS), self.heap);
        let slots = self.slots.get_mut().unwrap_or_else(|e| e.into_inner());
        for &key in &kept {
            let ssharp = key.ssharp;
            let desc = literal_desc(self.ctx, key, |why| {
                report_sampler_approximation(why, format_args!("literal S# {ssharp:08x?}"));
            });
            let sampler = literal_sampler(self.ctx, key, &desc);
            let Some(slot) = slots.rekept(key, sampler.is_some()) else {
                tracing::warn!("indexed descriptors: literal sampler slots full");
                break;
            };
            let pointed = key.sampler_or_default(sampler, self.default_samplers);
            point_sampler(self.ctx, heap, set, slot, pointed);
            mirror::sampler_made(pointed, slot);
            if let Some(numbers) = &self.numbers {
                numbers.place_literal(slot, &if sampler.is_some() { desc } else { default_literal_desc(key.compare) });
            }
        }
        tracing::info!(
            literal_samplers = kept.len(),
            persistent = file.is_some(),
            "indexed descriptors: literal samplers"
        );
        *self.ledger.file.get_mut().unwrap_or_else(|e| e.into_inner()) = KeptFile {
            stopped: file.as_ref().map(|_| literals.stopped),
            backup: Some(literals.path.to_owned()),
            file,
            next_slot: slots.next_literal,
            ..KeptFile::default()
        };
        let wanted = literals.path.with_extension(WANTED);
        if self.ledger.file.get_mut().unwrap_or_else(|e| e.into_inner()).file.is_some() && wanted.exists() {
            for key in numbered(&wanted) {
                self.intern_literal_sampler(key.ssharp, key.compare);
            }
            let _ = std::fs::remove_file(wanted);
        }
    }

    pub(crate) fn literal_sampler_slot(&self, ssharp: [u32; 4], compare: bool) -> Option<u32> {
        if !crate::d3d12x::compiler::is_beside() {
            return Some(self.intern_literal_sampler(ssharp, compare));
        }
        let key = LiteralKey { ssharp, compare };
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&slot) = slots.literals.get(&key) {
            return Some(slot);
        }
        let path = crate::d3d12x::object_store::shaders_dir().join(LITERALS_FILE);
        let known = (slots.next_literal - FIRST_LITERAL_SLOT) as usize;
        for key in numbered(&path).into_iter().skip(known) {
            slots.rekept(key, true)?;
        }
        let slot = slots.literals.get(&key).copied();
        if slot.is_none()
            && let Err(why) = want(&path.with_extension(WANTED), key)
        {
            tracing::warn!(%why, "a sampler of a shader prepared beside the title was not asked for");
        }
        slot
    }

    pub(crate) fn set_layouts(&self) -> &[VkDescriptorSetLayout] {
        &self.layouts
    }

    pub(crate) fn layout_description(&self) -> Vec<u8> {
        let room = self.slots.lock().unwrap_or_else(|e| e.into_inner()).room;
        let mut bytes = layout_description(if room.flat { Room::from(2) } else { room });
        if self.texels.is_some() {
            bytes.extend_from_slice(format!("texel-windows-v{TEXEL_LAYOUT_REVISION}").as_bytes());
        }
        if self.roots.is_some() {
            bytes.extend_from_slice(b"root-buffers-v1");
        }
        if self.small {
            bytes.extend_from_slice(b"small-sets-v1");
        }
        if self.heap.is_some() {
            bytes.extend_from_slice(b"descriptor-heap-v1");
        }
        bytes
    }

    pub(crate) fn joined_images(&self) -> bool {
        self.slots.lock().unwrap_or_else(|e| e.into_inner()).room.joined
    }

    pub(crate) fn numbered(&self) -> bool {
        self.numbers.is_some()
    }

    pub(crate) fn lanes(&self) -> bool {
        self.numbers.is_some() && self.cells.as_ref().is_some_and(|cells| !cells.in_sets())
    }

    pub(crate) fn heap(&self) -> Option<&'static heap::Heap> {
        self.heap
    }

    /// Whether `cmd` was without the heap, or `seen` is of another command buffer, so what was pushed has to be pushed again.
    #[inline]
    pub(crate) fn regain(&self, cmd: VkCommandBuffer, seen: &mut Option<u32>) -> bool {
        let Some(heap) = self.heap else { return false };
        let losses = crate::vk::heap::losses(cmd);
        if *seen == Some(losses) {
            return false;
        }
        *seen = Some(losses);
        heap.bind(cmd);
        true
    }

    fn point(&self, room: Room, binding: u32, slot: u32, view: VkImageView) {
        if let Some(heap) = self.heap {
            heap.point(binding >= BINDING_STORAGE_BASE, slot, Some(view));
            return;
        }
        let twin = joined(binding, slot).filter(|_| room.joined);
        for (binding, slot) in std::iter::once((binding, slot)).chain(twin) {
            write_image(self.ctx, self.home(binding), binding, slot, kind(binding), VK_NULL_HANDLE, view);
        }
    }

    pub(crate) fn roots(&self) -> Option<&roots::Roots> {
        self.roots.as_ref()
    }

    pub(crate) fn cells(&self) -> Option<&cells::Cells> {
        self.cells.as_ref()
    }

    pub(crate) fn texel_windows(&self) -> bool {
        self.texels.is_some()
    }

    #[inline]
    pub(crate) fn bind(&self, cmd: VkCommandBuffer, bind_point: u32, layout: VkPipelineLayout) {
        if let Some(heap) = self.heap {
            heap.bind(cmd);
            return;
        }
        unsafe {
            (self.ctx.dev.cmd_bind_descriptor_sets)(
                cmd,
                bind_point,
                layout,
                0,
                1 + u32::from(self.texels.is_some()),
                [self.sets[0], self.texels.as_ref().map_or(0, |t| t.set)].as_ptr(),
                0,
                std::ptr::null(),
            );
        }
        if self.small {
            const FIRST: usize = pengvin_shader::spirv::ROOT_SET as usize + 1;
            let sets = &self.sets[FIRST..];
            // SAFETY: `cmd` is recording and `layout` has these sets from `FIRST` on.
            unsafe {
                (self.ctx.dev.cmd_bind_descriptor_sets)(
                    cmd, bind_point, layout, FIRST as u32, sets.len() as u32, sets.as_ptr(), 0, std::ptr::null(),
                );
            }
        }
    }

    pub(crate) fn placed<'a>(&self, words: &'a [u32]) -> std::borrow::Cow<'a, [u32]> {
        if self.small { sets::moved(words) } else { std::borrow::Cow::Borrowed(words) }
    }

    fn home(&self, binding: u32) -> VkDescriptorSet {
        self.sets[if self.small { sets::home(binding) } else { 0 }]
    }

    pub(crate) fn sampled_image_slot(
        &self,
        view: VkImageView,
        key: ImageViewKey,
        vk_format: crate::d3d12x::backend::VkFormat,
        samples: u32,
        extent: [u32; 3],
    ) -> Option<ImageSlotWords> {
        if let Some(native) = &self.native {
            return native.sampled_image_slot(view, key, vk_format, samples);
        }
        let dim = view_type_to_sdim(key.view_type, samples > 1);
        let class = dxgi_numeric_class(handle_format(key, vk_format));
        let slot = self.image_slot(view, sampled_binding(class, dim))?;
        let mut words = sampled_handle(dim, class, slot, extent, key);
        words[IMG_WIDE.0] |= four_floats(vk_format);
        self.join(&mut words, slot);
        if let Some(numbers) = &self.numbers {
            words[IMG_NUMBER_WORD] = numbers.image(view, false, slot, words[JOINED_WORD]);
            words[IMG_ATOMIC_NUMBER_WORD] = numbers::null();
        }
        Some(ImageSlotWords { slot: words })
    }

    pub(crate) fn storage_image_slot(
        &self,
        view: VkImageView,
        atomic_view: Option<VkImageView>,
        key: ImageViewKey,
        vk_format: crate::d3d12x::backend::VkFormat,
        samples: u32,
        extent: [u32; 3],
    ) -> Option<ImageSlotWords> {
        if let Some(native) = &self.native {
            let mut slot = native.storage_image_slot(view, atomic_view, key, vk_format, samples)?;
            if storage_class(key, vk_format).0 == UAV_B5G5R5A1 {
                slot.slot[HEADER_PACKED.0] |= 1 << HEADER_PACKED.1;
            }
            return Some(slot);
        }
        let dim = view_type_to_sdim(key.view_type, samples > 1);
        let udim = sdim_to_udim(dim);
        let (class, family) = storage_class(key, vk_format);
        let slot = self.image_slot(view, storage_binding(family, udim))?;
        let atomic_family = if class == NUM_I32 {
            UFAM_R32I
        } else {
            UFAM_R32UI
        };
        let wide = matches!(key.dxgi_format, 15..=18);
        let atomic = atomic_view
            .filter(|_| !wide)
            .and_then(|atomic| self.image_slot(atomic, storage_binding(atomic_family, udim)))
            .unwrap_or(0);
        let mut words = storage_handle(dim, class, slot, atomic, extent, key.base_mip);
        words[IMG_WIDE.0] |= four_floats(vk_format);
        self.join(&mut words, slot);
        if let Some(numbers) = &self.numbers {
            words[IMG_NUMBER_WORD] = numbers.image(view, true, slot, words[JOINED_WORD]);
            words[IMG_ATOMIC_NUMBER_WORD] = atomic_view
                .filter(|_| wide || atomic != 0)
                .map_or_else(numbers::null, |view| numbers.image(view, true, atomic, atomic));
        }
        Some(ImageSlotWords { slot: words })
    }

    fn join(&self, words: &mut [u32; 8], slot: u32) {
        if self.joined_images() {
            let w0 = words[0];
            let word = if self.heap.is_some() { flat_word } else { joined_word };
            words[JOINED_WORD] = word(w0 & 0xF, w0 >> 4 & 3, w0 & IMG_FLAG_IS_UAV != 0, slot);
        }
    }

    fn image_slot(&self, view: VkImageView, binding: u32) -> Option<u32> {
        if view == VK_NULL_HANDLE {
            return None;
        }
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let binding = slots.room.array(binding);
        let Some((slot, new)) = slots.image(view, binding) else {
            tracing::warn!(binding, "indexed descriptors: image array full");
            return None;
        };
        if new {
            self.point(slots.room, binding, slot, view);
        }
        Some(slot)
    }

    pub(crate) fn sampler_slot(&self, desc: &SamplerDesc) -> (VkSampler, [u32; 4]) {
        let mut desc = to_vk_sampler_desc(desc);
        indexed_reduction(
            &mut desc,
            self.ctx.sampler_filter_minmax,
            self.ctx.filter_minmax_image_component_mapping,
            |why| report_sampler_approximation(why, format_args!("indexed sampler")),
        );
        let lod = lod_words(&desc);
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&(sampler, slot)) = slots.samplers.get(&desc) {
            return (sampler, self.sampler_words(sampler, slot, lod));
        }
        let slot = slots.next_sampler();
        let most = sampler_slots(slots.room.most);
        if slot >= if self.heap.is_some() { most.min(crate::vk::heap::MOST_SAMPLERS) } else { most } {
            tracing::warn!("indexed descriptors: sampler array full");
            return (VK_NULL_HANDLE, self.default_sampler_words());
        }
        let sampler = match self.ctx.sampler_ssharp(&desc) {
            Ok((sampler, _)) => sampler,
            Err(e) => {
                tracing::warn!(err = %e, "indexed descriptors: sampler not made");
                return (VK_NULL_HANDLE, self.default_sampler_words());
            }
        };
        if let Some(heap) = self.heap {
            heap.sampled(sampler, &desc);
        }
        self.point_sampler(slot, sampler);
        mirror::sampler_made(sampler, slot);
        slots.samplers.insert(desc, (sampler, slot));
        (sampler, self.sampler_words(sampler, slot, lod))
    }

    fn sampler_words(&self, sampler: VkSampler, slot: u32, [range, bias]: [u32; 2]) -> [u32; 4] {
        let any = self.dummies[(sampled_binding(NUM_F32, SDIM_2D) - BINDING_SAMPLED_BASE) as usize];
        let number = self.numbers.as_ref().map_or(0, |numbers| numbers.sampler(any, sampler, slot));
        encode_sampler_handle_lod(slot, [range, bias | number])
    }

    fn point_sampler(&self, slot: u32, sampler: VkSampler) {
        point_sampler(self.ctx, self.heap, self.home(BINDING_SAMPLERS), slot, sampler);
    }

    fn default_sampler_words(&self) -> [u32; 4] {
        self.sampler_words(self.default_samplers[DEFAULT_LITERAL_SLOT as usize], DEFAULT_LITERAL_SLOT, [0; 2])
    }

    /// Falls back to the default sampler for this instruction's comparison mode.
    pub(crate) fn intern_literal_sampler(&self, ssharp: [u32; 4], compare: bool) -> u32 {
        let key = LiteralKey { ssharp, compare };
        let mut approximations = Vec::new();
        let placed = self.ledger.intern(&self.slots, key, |slot| {
            let desc = literal_desc(self.ctx, key, |why| approximations.push(why));
            let Some(sampler) = literal_sampler(self.ctx, key, &desc) else {
                return false;
            };
            self.point_sampler(slot, sampler);
            mirror::sampler_made(sampler, slot);
            self.numbers.as_ref().is_none_or(|numbers| numbers.place_literal(slot, &desc))
        });
        for why in approximations {
            report_sampler_approximation(why, format_args!("literal S# {ssharp:08x?}"));
        }
        match placed {
            Ok(slot) => slot,
            Err((fallback_slot, _)) => fallback_slot,
        }
    }

    /// Until the slots are given back (see [`give_back`]) a handle the title still holds reads the dummy, never the destroyed view.
    pub(crate) fn unregister_image_view(&self, view: VkImageView) {
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let freed = slots.release(view);
        if freed.is_empty() {
            return;
        }
        for &(binding, slot) in &freed {
            match self.heap {
                Some(heap) => heap.point(binding >= BINDING_STORAGE_BASE, slot, None),
                None => self.point(slots.room, binding, slot, self.dummies[(binding - BINDING_SAMPLED_BASE) as usize]),
            }
        }
        let retiring = slots.retiring(freed);
        drop(slots);
        give_back(retiring);
    }

    pub(crate) fn slot_line(&self) -> String {
        const DIMS: [&str; SDIM_COUNT as usize] = [
            "1d",
            "2d",
            "3d",
            "cube",
            "1d_array",
            "2d_array",
            "cube_array",
            "2dms",
            "2dms_array",
        ];
        let slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let sum = |bindings: &mut dyn Iterator<Item = u32>| -> ArraySlots {
            bindings.map(|b| slots.census(b)).sum()
        };
        let part = |name: &str, a: ArraySlots| {
            format!(
                " {name}={}+{}/{} full_{name}={}",
                a.live, a.held, a.capacity, a.full
            )
        };
        let mut line = String::from("stats: set0");
        for (sdim, name) in (0..SDIM_COUNT).zip(DIMS) {
            let classes = &mut (0..NUM_COUNT).map(|class| sampled_binding(class, sdim));
            line.push_str(&part(name, sum(classes)));
        }
        line.push_str(&part(
            "storage",
            sum(&mut (BINDING_STORAGE_BASE..TOTAL_BINDINGS)),
        ));
        line
    }

    /// Set 0's image bindings are `UPDATE_AFTER_BIND | PARTIALLY_BOUND | UPDATE_UNUSED_WHILE_PENDING`: a slot a submitted command buffer still reads may not be written, and `repoint` does not make sure of that; its caller must.
    /// `old` and its image are the caller's to keep until the card is past every submission made by now, then to destroy.
    pub(crate) fn repoint(&self, old: VkImageView, new: VkImageView) -> usize {
        if new == VK_NULL_HANDLE {
            return 0;
        }
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let moved = slots.repoint(old, new);
        for &(binding, slot) in &moved {
            self.point(slots.room, binding, slot, new);
        }
        moved.len()
    }

    /// A view of its array's dummy image of its own, for [`Self::repoint`] to point at a view made later; the caller's to destroy once it holds no slot.
    pub(crate) fn placeholder(
        &self,
        key: ImageViewKey,
        vk_format: crate::d3d12x::backend::VkFormat,
        samples: u32,
    ) -> Option<VkImageView> {
        let dim = view_type_to_sdim(key.view_type, samples > 1);
        let binding = sampled_binding(dxgi_numeric_class(handle_format(key, vk_format)), dim);
        let image = self.images.get(dummy_view(binding).0)?.image;
        view_of_dummy(self.ctx, image, binding, Some(VK_IMAGE_USAGE_SAMPLED_BIT)).ok()
    }

    #[cfg(test)]
    pub(crate) fn test_device() -> &'static VkContext {
        use crate::vk::host::Portable;
        static DEVICE: std::sync::LazyLock<VkContext> = std::sync::LazyLock::new(|| {
            let card = VkContext::select().expect("a Vulkan device");
            VkContext::open(card, Portable::Descriptors).expect("a device with indexed descriptors")
        });
        &DEVICE
    }

    #[cfg(test)]
    pub(crate) fn for_test(ctx: &'static VkContext, most: u32) -> Result<Self, VkError> {
        Self::with_most(ctx, most, None, false)
    }

    /// The plane a `ClearUnorderedAccessView*` clears is the one its handle reads: a stencil
    /// handle clears the stencil twin.
    pub(crate) fn resolve_uav_clear_image(
        &self,
        address: u64,
        primary: NativeImageHandle,
        cpu_handle: u64,
    ) -> NativeImageHandle {
        let stencil = cpu_handle != 0
            && if self.native.is_some() {
                mirror::is_unsigned(&unsafe { (cpu_handle as *const [u32; 8]).read_unaligned() })
            } else {
                stencil_handle(unsafe { (cpu_handle as *const u32).read_unaligned() })
            };
        textures::twin_for_plane(address, primary.image, stencil).unwrap_or(primary)
    }
}

pub(crate) fn atomic_uav_key(key: ImageViewKey) -> Option<ImageViewKey> {
    if key.is_stencil() {
        return None;
    }
    match key.dxgi_format {
        42 | 43 => Some(key),
        39 | 41 => Some(ImageViewKey {
            dxgi_format: 42,
            ..key
        }),
        17 | 18 if numbers::wide_atomics() => Some(key),
        15 | 16 if numbers::wide_atomics() => Some(ImageViewKey {
            dxgi_format: 17,
            ..key
        }),
        _ => None,
    }
}

fn report_sampler_approximation(why: &'static str, sampler: std::fmt::Arguments<'_>) {
    static REPORTED: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());
    let first = REPORTED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(why);
    if first {
        tracing::error!("{sampler}: {why}");
    }
}

fn indexed_reduction(
    desc: &mut crate::vk::SamplerDesc,
    sampler_filter_minmax: bool,
    filter_minmax_image_component_mapping: bool,
    late: impl FnOnce(&'static str),
) {
    if desc.reduction_mode == VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE {
        return;
    }
    let why = if desc.compare_enable {
        "min/max reduction with depth compare uses weighted average"
    } else if !sampler_filter_minmax {
        "min/max reduction needs samplerFilterMinmax and uses weighted average"
    } else if !filter_minmax_image_component_mapping {
        "min/max reduction needs filterMinmaxImageComponentMapping and uses weighted average"
    } else {
        return;
    };
    late(why);
    desc.reduction_mode = VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE;
}

fn default_literal_desc(compare: bool) -> crate::vk::SamplerDesc {
    crate::vk::SamplerDesc {
        mag_filter: VK_FILTER_NEAREST,
        min_filter: VK_FILTER_NEAREST,
        mipmap_mode: VK_SAMPLER_MIPMAP_MODE_NEAREST,
        address_u: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        address_v: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        address_w: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        max_lod_bits: canonical_f32_bits(1000.0),
        compare_enable: compare,
        compare_op: crate::vk::ffi::VK_COMPARE_OP_NEVER,
        ..crate::vk::SamplerDesc::default()
    }
}

fn literal_desc(ctx: &VkContext, key: LiteralKey, late: impl FnMut(&'static str)) -> crate::vk::SamplerDesc {
    literal_sampler_desc(
        key,
        ctx.properties.limits.max_sampler_lod_bias,
        ctx.sampler_filter_minmax,
        ctx.filter_minmax_image_component_mapping,
        late,
    )
}

fn literal_sampler(ctx: &VkContext, key: LiteralKey, desc: &crate::vk::SamplerDesc) -> Option<VkSampler> {
    match ctx.sampler_ssharp(desc) {
        Ok((sampler, _)) => {
            if let Some(heap) = heap::current() {
                heap.sampled(sampler, desc);
            }
            Some(sampler)
        }
        Err(e) => {
            tracing::warn!(err = %e, ?key, "indexed descriptors: literal sampler not made");
            None
        }
    }
}

fn literal_sampler_desc(
    LiteralKey { ssharp, compare }: LiteralKey,
    max_bias: f32,
    sampler_filter_minmax: bool,
    filter_minmax_image_component_mapping: bool,
    mut late: impl FnMut(&'static str),
) -> crate::vk::SamplerDesc {
    let mut guest = decode_gfx10_ssharp(ssharp);
    if !compare {
        guest.compare = 0;
    }
    let mut desc = to_vk_sampler_desc(&SamplerDesc { bias_secondary: 0.0, ..guest });
    indexed_reduction(
        &mut desc,
        sampler_filter_minmax,
        filter_minmax_image_component_mapping,
        &mut late,
    );
    if guest.mode == 3 {
        late("reserved FILTER_MODE uses weighted average");
    }
    if guest.mip == 3 {
        late("MIP_FILTER 3 uses nearest without anisotropic LOD adjustment");
        desc.mipmap_mode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    }
    // rounding before the clamp can change the mip only at a fractional LOD bound
    if !guest.unnormalized
        && guest.mip == 1
        && ssharp[2] & (1 << 28) != 0
        && (guest.min_lod.fract() != 0.0 || guest.max_lod.fract() != 0.0)
    {
        late("MIP_POINT_PRECLAMP with fractional LOD bounds is ignored");
    }
    for (word, bit, why) in [
        (ssharp[0], 19, "MC_COORD_TRUNC is ignored"),
        (ssharp[0], 20, "FORCE_DEGAMMA is ignored"),
        (ssharp[0], 31, "SKIP_DEGAMMA is ignored"),
        (ssharp[2], 30, "BLEND_ZERO_PRT is ignored"),
        (ssharp[2], 31, "DERIV_ADJUST_EN is ignored"),
    ] {
        if word & (1 << bit) != 0 {
            late(why);
        }
    }
    if (ssharp[0] >> 9) & 7 > 4 {
        late("reserved MAX_ANISO_RATIO is capped at 16:1");
    }
    if guest.truncate {
        late("TRUNC_COORD is ignored");
    }
    if !guest.cube_wrap {
        late("DISABLE_CUBE_WRAP is ignored");
    }
    let clamp_modes = [ssharp[0] & 7, (ssharp[0] >> 3) & 7, (ssharp[0] >> 6) & 7];
    if clamp_modes.iter().any(|mode| matches!(mode, 4 | 5 | 7)) {
        late("half-border and mirror-once border clamps use clamp to border");
    }
    if clamp_modes.iter().any(|&mode| mode >= 4) && ssharp[3] >> 30 == 3 {
        late("register border color uses transparent black");
    }
    if guest.bias_secondary != 0.0 {
        late("LOD_BIAS_SEC is ignored");
    }
    if guest.z != 0 && (guest.z != desc.mag_filter + 1 || guest.z != desc.min_filter + 1) {
        late("independent Z_FILTER uses the XY filters");
    }
    let default_perf_mip = if desc.anisotropy_enable {
        guest.anisotropy.ilog2() + 6
    } else {
        0
    };
    if guest.mip == 2
        && guest
            .perf_mip
            .is_some_and(|perf| perf != 0 && perf != default_perf_mip)
    {
        late("nondefault PERF_MIP snapping is ignored");
    }
    if guest.perf_z != 0
        && (guest.z == 2 || (guest.z == 0 && (desc.mag_filter == 1 || desc.min_filter == 1)))
    {
        late("PERF_Z snapping is ignored");
    }
    if !desc.unnormalized_coordinates {
        // A NaN limit is taken as 15 (clamp would keep the NaN, and the clamp below would panic).
        let most = if max_bias.is_nan() { 15.0 } else { max_bias.clamp(0.0, 15.0) };
        let bias = f32::from_bits(desc.mip_lod_bias_bits);
        if bias.abs() > most {
            late("LOD bias is clamped");
        }
        let min_lod = f32::from_bits(desc.min_lod_bits);
        if f32::from_bits(desc.max_lod_bits) < min_lod {
            late("maximum LOD is raised to the minimum LOD");
            desc.max_lod_bits = desc.min_lod_bits;
        }
        desc.mip_lod_bias_bits = canonical_f32_bits(bias.clamp(-most, most));
        return desc;
    }
    let clamp = |mode| {
        if mode == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER {
            mode
        } else {
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
        }
    };
    let unnormalized = crate::vk::SamplerDesc {
        min_filter: desc.mag_filter,
        mipmap_mode: VK_SAMPLER_MIPMAP_MODE_NEAREST,
        address_u: clamp(desc.address_u),
        address_v: clamp(desc.address_v),
        mip_lod_bias_bits: canonical_f32_bits(0.0),
        anisotropy_enable: false,
        max_anisotropy_bits: canonical_f32_bits(1.0),
        compare_enable: false,
        min_lod_bits: canonical_f32_bits(0.0),
        max_lod_bits: canonical_f32_bits(0.0),
        ..desc
    };
    if desc.min_filter != unnormalized.min_filter
        || desc.mipmap_mode != unnormalized.mipmap_mode
        || desc.address_u != unnormalized.address_u
        || desc.address_v != unnormalized.address_v
        || desc.mip_lod_bias_bits != unnormalized.mip_lod_bias_bits
        || desc.min_lod_bits != unnormalized.min_lod_bits
        || desc.max_lod_bits != unnormalized.max_lod_bits
        || desc.anisotropy_enable
        || desc.compare_enable
    {
        late(
            "unnormalized coordinates change filters, LOD, U/V clamp, bias, anisotropy or compare",
        );
    }
    unnormalized
}

fn literal_record(key: LiteralKey) -> [u8; LITERAL_RECORD_SIZE] {
    let mut record = [0; LITERAL_RECORD_SIZE];
    for (bytes, word) in record[..16].as_chunks_mut::<4>().0.iter_mut().zip(key.ssharp) {
        bytes.copy_from_slice(&word.to_le_bytes());
    }
    record[16] = u8::from(key.compare);
    record
}

fn literal_records(data: &[u8]) -> Option<&[[u8; LITERAL_RECORD_SIZE]]> {
    let (records, _) = data.strip_prefix(LITERALS_MAGIC)?.as_chunks::<LITERAL_RECORD_SIZE>();
    let valid = records.iter().position(|record| record[16] > 1).unwrap_or(records.len());
    Some(&records[..valid])
}

fn literal_key(record: &[u8; LITERAL_RECORD_SIZE]) -> LiteralKey {
    let ssharp = std::array::from_fn(|i| u32::from_le_bytes(record[i * 4..i * 4 + 4].try_into().unwrap()));
    LiteralKey { ssharp, compare: record[16] == 1 }
}

fn numbered(path: &Path) -> Vec<LiteralKey> {
    let data = std::fs::read(path).unwrap_or_default();
    literal_records(&data).unwrap_or_default().iter().map(literal_key).collect()
}

fn want(path: &Path, key: LiteralKey) -> std::io::Result<()> {
    if numbered(path).contains(&key) {
        return Ok(());
    }
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    let mut record = Vec::with_capacity(LITERALS_MAGIC.len() + LITERAL_RECORD_SIZE);
    if file.metadata()?.len() == 0 {
        record.extend_from_slice(LITERALS_MAGIC);
    }
    record.extend_from_slice(&literal_record(key));
    file.write_all(&record)
}

fn whole(data: &[u8]) -> bool {
    literal_records(data).is_some_and(|records| {
        LITERALS_MAGIC.len() + records.len() * LITERAL_RECORD_SIZE == data.len()
            && records.len() <= (LITERAL_SAMPLERS - FIRST_LITERAL_SLOT) as usize
    })
}

fn checkpoint(path: &Path, file: &std::fs::File) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    let mut bytes = vec![0; file.metadata()?.len() as usize];
    file.read_exact_at(&mut bytes, 0)?;
    let mut copy = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
    copy.write_all(blake3::hash(&bytes).as_bytes())?;
    copy.write_all(&bytes)?;
    copy.as_file().sync_data()?;
    copy.persist(path.with_extension("backup"))?;
    Ok(())
}

fn backup(path: &Path) -> Option<Vec<u8>> {
    let copy = std::fs::read(path.with_extension("backup")).ok()?;
    let (checksum, bytes) = copy.split_first_chunk::<32>()?;
    (whole(bytes) && blake3::hash(bytes).as_bytes() == checksum).then(|| bytes.to_vec())
}

pub(crate) fn literals_intact(dir: &Path) -> bool {
    let path = dir.join(LITERALS_FILE);
    std::fs::read(&path).is_ok_and(|data| whole(&data) && backup(&path).is_none_or(|copy| data.starts_with(&copy)))
}

fn open_literals(
    path: &Path,
    lost: fn() -> bool,
    held_elsewhere: fn(),
) -> (Vec<LiteralKey>, Option<std::fs::File>) {
    // written at its end without `append`, which on Windows gives no right to cut it
    let opened = (|| {
        std::fs::create_dir_all(path.parent()?).ok()?;
        std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path)
            .ok()
    })();
    let Some(mut file) = opened else {
        tracing::warn!("indexed descriptors: literal samplers cannot be opened");
        held_elsewhere();
        return (Vec::new(), None);
    };
    match file.try_lock() {
        Ok(()) => {}
        Err(std::fs::TryLockError::WouldBlock) => {
            tracing::warn!("indexed descriptors: literal samplers held by another run");
            held_elsewhere();
            return (Vec::new(), None);
        }
        Err(std::fs::TryLockError::Error(e)) => {
            tracing::warn!(err = %e, "indexed descriptors: literal samplers cannot be locked");
            held_elsewhere();
            return (Vec::new(), None);
        }
    }
    let mut data = Vec::new();
    if file.read_to_end(&mut data).is_err() {
        held_elsewhere();
        return (Vec::new(), None);
    }
    if let Some(copy) = backup(path)
        && (!whole(&data) || !data.starts_with(&copy))
    {
        let restored = (|| -> std::io::Result<()> {
            file.seek(SeekFrom::Start(0))?;
            file.write_all(&copy)?;
            file.set_len(copy.len() as u64)?;
            file.sync_data()
        })();
        if restored.is_err() {
            held_elsewhere();
            return (Vec::new(), None);
        }
        tracing::info!(
            slots = (copy.len() - LITERALS_MAGIC.len()) / LITERAL_RECORD_SIZE,
            "restored literal sampler positions"
        );
        data = copy;
    }
    let Some(records) = literal_records(&data) else {
        if !lost() {
            return (Vec::new(), None);
        }
        let begun = (|| {
            file.set_len(0)?;
            file.seek(SeekFrom::Start(0))?;
            file.write_all(LITERALS_MAGIC)?;
            file.sync_data()?;
            checkpoint(path, &file)
        })();
        return (Vec::new(), begun.is_ok().then_some(file));
    };
    let kept: Vec<LiteralKey> = records.iter().map(literal_key).collect();
    let whole = LITERALS_MAGIC.len() + kept.len() * LITERAL_RECORD_SIZE;
    if whole < data.len() && !lost() {
        return (Vec::new(), None);
    }
    let at_end = (|| {
        file.set_len(whole as u64)?;
        file.seek(SeekFrom::Start(whole as u64))?;
        checkpoint(path, &file)
    })();
    (kept, at_end.is_ok().then_some(file))
}

fn layout_bindings(room: impl Into<Room>) -> Vec<(VkDescriptorSetLayoutBinding, VkFlags)> {
    let room = room.into();
    let binding = |binding, ty, count| VkDescriptorSetLayoutBinding {
        binding,
        descriptorType: ty,
        descriptorCount: count,
        stageFlags: VK_SHADER_STAGE_ALL,
        pImmutableSamplers: std::ptr::null(),
    };
    let mut bindings = vec![
        binding(BINDING_GLOBALS, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1),
        binding(
            BINDING_SAMPLERS,
            VK_DESCRIPTOR_TYPE_SAMPLER,
            sampler_slots(room.most),
        ),
    ];
    bindings.extend(
        (BINDING_SAMPLED_BASE..TOTAL_BINDINGS).map(|b| binding(b, kind(b), capacity(b, room))),
    );
    if room.cells {
        bindings.extend([
            binding(BINDING_CELLS, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, MAX_CELLS),
            binding(BINDING_STORED_CELLS, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, MAX_CELLS),
        ]);
    }
    let indexed = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT
        | VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT
        | VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
    bindings
        .into_iter()
        .map(|b| {
            let flags = if b.binding == BINDING_GLOBALS { 0 } else { indexed };
            (b, flags)
        })
        .collect()
}

/// Set 0's layout as bytes: a stage object is created against it, so the object store is named for it.
pub(crate) fn layout_description(room: impl Into<Room>) -> Vec<u8> {
    let mut out = Vec::new();
    for (b, flags) in layout_bindings(room) {
        for word in [b.binding, b.descriptorType as u32, b.descriptorCount, b.stageFlags, flags] {
            out.extend_from_slice(&word.to_le_bytes());
        }
    }
    out
}

fn small_bindings(
    bindings: Vec<(VkDescriptorSetLayoutBinding, VkFlags)>,
    set: usize,
) -> Vec<(VkDescriptorSetLayoutBinding, VkFlags)> {
    let held = bindings.into_iter().filter(|(b, _)| sets::home(b.binding) == set);
    held.map(|(b, flags)| {
        let images = b.binding >= BINDING_SAMPLED_BASE;
        let count = if images { sets::capacity(b.binding) } else { None };
        (VkDescriptorSetLayoutBinding { descriptorCount: count.unwrap_or(b.descriptorCount), ..b }, flags)
    })
    .collect()
}

fn set_layout(ctx: &VkContext, bindings: Vec<(VkDescriptorSetLayoutBinding, VkFlags)>) -> Result<VkDescriptorSetLayout, VkError> {
    let (bindings, flags): (Vec<_>, Vec<VkFlags>) = bindings.into_iter().unzip();
    let flags_info = VkDescriptorSetLayoutBindingFlagsCreateInfo {
        sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
        pNext: std::ptr::null(),
        bindingCount: flags.len() as u32,
        pBindingFlags: flags.as_ptr(),
    };
    let info = VkDescriptorSetLayoutCreateInfo {
        sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        pNext: (&raw const flags_info).cast(),
        flags: VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
        bindingCount: bindings.len() as u32,
        pBindings: bindings.as_ptr(),
    };
    let mut layout = VK_NULL_HANDLE;
    let res = unsafe {
        (ctx.dev.create_descriptor_set_layout)(ctx.device, &info, std::ptr::null(), &mut layout)
    };
    VkError::check("vkCreateDescriptorSetLayout", res).map(|()| layout)
}

fn pool(ctx: &VkContext, room: Room, sets: u32) -> Result<VkDescriptorPool, VkError> {
    let mut sizes = vec![
        VkDescriptorPoolSize {
            r#type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            descriptorCount: 1,
        },
        VkDescriptorPoolSize {
            r#type: VK_DESCRIPTOR_TYPE_SAMPLER,
            descriptorCount: sampler_slots(room.most),
        },
        VkDescriptorPoolSize {
            r#type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            descriptorCount: image_slots(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, room),
        },
        VkDescriptorPoolSize {
            r#type: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            descriptorCount: image_slots(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, room),
        },
    ];
    if room.cells {
        sizes.extend(
            [VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER]
                .map(|kind| VkDescriptorPoolSize { r#type: kind, descriptorCount: MAX_CELLS }),
        );
    }
    let info = VkDescriptorPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
        maxSets: sets,
        poolSizeCount: sizes.len() as u32,
        pPoolSizes: sizes.as_ptr(),
    };
    let mut pool = VK_NULL_HANDLE;
    let res =
        unsafe { (ctx.dev.create_descriptor_pool)(ctx.device, &info, std::ptr::null(), &mut pool) };
    VkError::check("vkCreateDescriptorPool", res).map(|()| pool)
}

fn allocate_set(
    ctx: &VkContext,
    pool: VkDescriptorPool,
    layout: VkDescriptorSetLayout,
) -> Result<VkDescriptorSet, VkError> {
    let info = VkDescriptorSetAllocateInfo {
        sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        pNext: std::ptr::null(),
        descriptorPool: pool,
        descriptorSetCount: 1,
        pSetLayouts: &layout,
    };
    let mut set = VK_NULL_HANDLE;
    let res = unsafe { (ctx.dev.allocate_descriptor_sets)(ctx.device, &info, &mut set) };
    VkError::check("vkAllocateDescriptorSets", res).map(|()| set)
}

fn descriptor(
    set: VkDescriptorSet,
    binding: u32,
    slot: u32,
    kind: VkDescriptorType,
    image: *const VkDescriptorImageInfo,
    buffer: *const VkDescriptorBufferInfo,
) -> VkWriteDescriptorSet {
    VkWriteDescriptorSet {
        sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        pNext: std::ptr::null(),
        dstSet: set,
        dstBinding: binding,
        dstArrayElement: slot,
        descriptorCount: 1,
        descriptorType: kind,
        pImageInfo: image,
        pBufferInfo: buffer,
        pTexelBufferView: std::ptr::null(),
    }
}

fn write(ctx: &VkContext, writes: &[VkWriteDescriptorSet]) {
    unsafe {
        (ctx.dev.update_descriptor_sets)(
            ctx.device,
            writes.len() as u32,
            writes.as_ptr(),
            0,
            std::ptr::null(),
        );
    }
}

fn write_image(
    ctx: &VkContext,
    set: VkDescriptorSet,
    binding: u32,
    slot: u32,
    kind: VkDescriptorType,
    sampler: VkSampler,
    view: VkImageView,
) {
    let info = VkDescriptorImageInfo {
        sampler,
        imageView: view,
        imageLayout: if view == VK_NULL_HANDLE {
            VK_IMAGE_LAYOUT_UNDEFINED
        } else {
            VK_IMAGE_LAYOUT_GENERAL
        },
    };
    write(
        ctx,
        &[descriptor(
            set,
            binding,
            slot,
            kind,
            &info,
            std::ptr::null(),
        )],
    );
}

fn point_sampler(ctx: &VkContext, heap: Option<&heap::Heap>, set: VkDescriptorSet, slot: u32, sampler: VkSampler) {
    match heap {
        Some(heap) => heap.point_sampler(slot, sampler),
        None => write_image(ctx, set, BINDING_SAMPLERS, slot, VK_DESCRIPTOR_TYPE_SAMPLER, sampler, VK_NULL_HANDLE),
    }
}

fn view_of_dummy(ctx: &VkContext, image: VkImage, binding: u32, usage: Option<VkFlags>) -> Result<VkImageView, VkError> {
    let (_, view_type, format, layers) = dummy_view(binding);
    let info = VkImageViewCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        image,
        viewType: view_type,
        format,
        components: VkComponentMapping::default(),
        subresourceRange: VkImageSubresourceRange::whole(VK_IMAGE_ASPECT_COLOR_BIT, 1, layers),
    };
    create_view(ctx, info, usage, 0.0)
}

impl IndexedDescriptors {
    fn populate(&mut self) -> Result<(), VkError> {
        let ctx = self.ctx;
        let buffer = VkDescriptorBufferInfo {
            buffer: self.globals.buffer,
            offset: 0,
            range: self.globals.size,
        };
        write(
            ctx,
            &[descriptor(
                self.home(BINDING_GLOBALS),
                BINDING_GLOBALS,
                0,
                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                std::ptr::null(),
                &buffer,
            )],
        );

        for slot in [DEFAULT_LITERAL_SLOT, DEFAULT_COMPARE_LITERAL_SLOT] {
            let desc = default_literal_desc(slot == DEFAULT_COMPARE_LITERAL_SLOT);
            let (sampler, _) = ctx.sampler_ssharp(&desc)?;
            self.default_samplers[slot as usize] = sampler;
            if let Some(heap) = self.heap {
                heap.sampled(sampler, &desc);
            }
            self.point_sampler(slot, sampler);
            mirror::sampler_made(sampler, slot);
            if let Some(numbers) = &self.numbers {
                numbers.place_literal(slot, &desc);
            }
        }

        self.images = Self::dummy_images(ctx)?;
        for binding in BINDING_SAMPLED_BASE..TOTAL_BINDINGS {
            let image = self.images[dummy_view(binding).0].image;
            self.dummies.push(view_of_dummy(ctx, image, binding, None)?);
        }
        let infos: Vec<VkDescriptorImageInfo> = self
            .dummies
            .iter()
            .map(|&view| VkDescriptorImageInfo {
                sampler: VK_NULL_HANDLE,
                imageView: view,
                imageLayout: VK_IMAGE_LAYOUT_GENERAL,
            })
            .collect();
        let writes: Vec<VkWriteDescriptorSet> = (BINDING_SAMPLED_BASE..TOTAL_BINDINGS)
            .zip(&infos)
            .map(|(binding, info)| {
                descriptor(self.home(binding), binding, 0, kind(binding), info, std::ptr::null())
            })
            .collect();
        write(ctx, &writes);
        self.fill_joined();
        Ok(())
    }

    fn fill_joined(&mut self) {
        let room = self.slots.get_mut().unwrap_or_else(|e| e.into_inner()).room;
        if !room.joined || room.flat {
            return;
        }
        const STEP: usize = 16_384;
        let ctx = self.ctx;
        let fill = |binding: u32, count: u32, kind: VkDescriptorType, info: VkDescriptorImageInfo| {
            let infos = vec![info; STEP];
            for first in (0..count).step_by(STEP) {
                let one = descriptor(self.home(binding), binding, first, kind, infos.as_ptr(), std::ptr::null());
                write(ctx, &[VkWriteDescriptorSet { descriptorCount: (count - first).min(STEP as u32), ..one }]);
            }
        };
        let arrays = (0..SDIM_COUNT).map(|dim| sampled_binding(NUM_F32, dim)).chain((0..UDIM_COUNT).map(|dim| storage_binding(UFAM_F32_UNKNOWN, dim)));
        for binding in arrays {
            fill(binding, capacity(binding, room), kind(binding), VkDescriptorImageInfo {
                sampler: VK_NULL_HANDLE,
                imageView: self.dummies[(binding - BINDING_SAMPLED_BASE) as usize],
                imageLayout: VK_IMAGE_LAYOUT_GENERAL,
            });
        }
        fill(BINDING_SAMPLERS, sampler_slots(room.most), VK_DESCRIPTOR_TYPE_SAMPLER, VkDescriptorImageInfo {
            sampler: self.default_samplers[DEFAULT_LITERAL_SLOT as usize],
            imageView: VK_NULL_HANDLE,
            imageLayout: VK_IMAGE_LAYOUT_UNDEFINED,
        });
        for slot in [DEFAULT_LITERAL_SLOT, DEFAULT_COMPARE_LITERAL_SLOT] {
            write_image(ctx, self.home(BINDING_SAMPLERS), BINDING_SAMPLERS, slot, VK_DESCRIPTOR_TYPE_SAMPLER, self.default_samplers[slot as usize], VK_NULL_HANDLE);
        }
    }

    fn dummy_images(ctx: &'static VkContext) -> Result<Vec<DedicatedImage>, VkError> {
        let shapes = [
            (VK_IMAGE_TYPE_1D, 1, 1, 0),
            (VK_IMAGE_TYPE_2D, 6, 1, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT),
            (VK_IMAGE_TYPE_3D, 1, 1, 0),
            (VK_IMAGE_TYPE_2D, 1, 4, 0),
        ];
        let wide = VK_IMAGE_USAGE_SAMPLED_BIT
            | VK_IMAGE_USAGE_STORAGE_BIT
            | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        let narrow = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        let mut images = Vec::with_capacity(8);
        for (format, usage, r32) in [
            (VK_FORMAT_R32G32B32A32_UINT, wide, false),
            (VK_FORMAT_R32_UINT, narrow, true),
        ] {
            for (image_type, layers, samples, flags) in shapes {
                let (layers, flags) = if r32 { (1, 0) } else { (layers, flags) };
                images.push(DedicatedImage::placeholder(ctx, image_type, layers, samples, format, flags, usage)?);
            }
        }
        let range = |layers| VkImageSubresourceRange::whole(VK_IMAGE_ASPECT_COLOR_BIT, 1, layers);
        let barriers: Vec<VkImageMemoryBarrier2> = images
            .iter()
            .map(|entry| VkImageMemoryBarrier2::transition(
                entry.image,
                range(entry.layers),
                (VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0),
                (VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT),
            ))
            .collect();
        let cleared = VkMemoryBarrier2::between(
            (VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT),
            (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT),
        );
        ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
            unsafe { ctx.barriers(cmd, &[], &[], &barriers) };
            for entry in &images {
                unsafe {
                    (ctx.dev.cmd_clear_color_image)(
                        cmd,
                        entry.image,
                        VK_IMAGE_LAYOUT_GENERAL,
                        &crate::vk::ffi::VkClearColorValue { float32: [0.0; 4] },
                        1,
                        &range(entry.layers),
                    );
                }
            }
            unsafe { ctx.barriers(cmd, &[cleared], &[], &[]) };
            Ok(images)
        })
    }
}

impl Drop for IndexedDescriptors {
    fn drop(&mut self) {
        let ctx = self.ctx;
        unsafe {
            (ctx.dev.destroy_descriptor_pool)(ctx.device, self.pool, std::ptr::null());
            for layout in self.owned.drain(..) {
                (ctx.dev.destroy_descriptor_set_layout)(ctx.device, layout, std::ptr::null());
            }
            for view in self.dummies.drain(..) {
                (ctx.dev.destroy_image_view)(ctx.device, view, std::ptr::null());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vk::ffi::{
        VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE, VK_COMPARE_OP_LESS_OR_EQUAL,
        VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_MIPMAP_MODE_LINEAR,
    };
    use pengvin_shader::indexed_abi::{NUM_F32, SDIM_2D, UDIM_2D, UFAM_F32_UNKNOWN};

    const FULL: u32 = u32::MAX;

    #[test]
    fn set_0_rebases_by_the_layers_arena_and_by_nothing_where_the_driver_maps_the_title() {
        let arena = TitleMemory::Rebased { base: 0x7f12_3400_0000, size: 1 << 36 };
        let layer = globals(arena);
        assert_eq!((layer.arena_gpu_va, layer.space_size), (0x7f12_3400_0000, 1 << 36));

        let driver = globals(TitleMemory::Identity);
        assert_eq!((driver.arena_gpu_va, driver.space_size), (0, 1 << 37));

        for (words, memory) in [(layer, arena), (driver, TitleMemory::Identity)] {
            assert_eq!(words.arena_gpu_va, memory.card_base());
            assert!(memory.holds(0, words.space_size));
            assert_eq!((words.flags, words.code_dir_va, words.code_dir_mask), (0, 0, 0));
        }
    }

    /// The `S#` literals the title's programs carry: a shadow compare, a 4x anisotropic wrapping, and an opaque-white-border clamping sampler.
    const SHADOW: LiteralKey = LiteralKey {
        ssharp: [0x0000_3092, 0x00c0_0000, 0x1850_0000, 0],
        compare: true,
    };
    const ANISO: LiteralKey = LiteralKey {
        ssharp: [0x0001_0400, 0x08c0_0000, 0x18f0_0000, 0],
        compare: false,
    };
    const WHITE: LiteralKey = LiteralKey {
        ssharp: [0x0000_00b6, 0x00c0_0000, 0x1850_0000, 0x8000_0000],
        compare: false,
    };

    fn scratch(label: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("pengvin-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn key(dxgi_format: u32, view_type: u32) -> ImageViewKey {
        ImageViewKey {
            dxgi_format,
            view_type,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
            swizzle_mapping: 0,
            usage: VK_IMAGE_USAGE_SAMPLED_BIT,
            min_lod: 0,
            plane_slice: 0,
        }
    }

    #[test]
    fn handles_carry_dimension_class_flags_and_slots() {
        let sampled = encode_image_handle(SDIM_CUBE_ARRAY, NUM_U32, false, true, 7, 0);
        assert_eq!(
            sampled,
            [
                0x4E56_0000 | IMG_FLAG_IS_CUBE_ARRAY | (NUM_U32 << 4) | SDIM_CUBE_ARRAY,
                7,
                0,
                0,
                0,
                0,
                0,
                0
            ]
        );
        let storage = storage_handle(SDIM_2D, NUM_F32, 9, 11, [1024, 4096, 1], 1);
        let view = ImageViewKey { base_mip: 1, ..key(28, VK_IMAGE_VIEW_TYPE_2D) };
        let depth = sampled_handle(SDIM_2D, NUM_F32, 7, [1024, 4096, 1], view);
        for (words, slot) in [(storage, 9 | (11 << 16)), (depth, 7)] {
            let width = ((words[2] & 0xFFF) << 2 | (words[1] >> 30)) + 1;
            let height = ((words[2] >> 14) & 0x3FFF) + 1;
            let mip = (words[3] >> 12) & 15;
            assert_eq!([width >> mip, height >> mip], [512, 2048]);
            assert_eq!(words[1] & IMG_SLOT_MASK, slot);
            assert!(is_image_handle(&words));
        }
    }

    #[test]
    fn a_view_keeps_its_slot_and_a_released_slot_is_reused_once_retired() {
        let mut slots = Slots::new(FULL);
        let binding = sampled_binding(NUM_F32, SDIM_2D);
        assert_eq!(slots.image(10, binding), Some((1, true)));
        assert_eq!(slots.image(10, binding), Some((1, false)));
        assert_eq!(
            slots.image(10, storage_binding(UFAM_F32_UNKNOWN, UDIM_2D)),
            Some((1, true))
        );
        assert_eq!(slots.image(11, binding), Some((2, true)));

        let freed = slots.release(10);
        assert_eq!(
            freed,
            [
                (binding, 1),
                (storage_binding(UFAM_F32_UNKNOWN, UDIM_2D), 1)
            ]
        );
        let retiring = slots.retiring(freed);
        assert_eq!(slots.release(10), []);
        assert_eq!(slots.image(12, binding), Some((3, true)));
        drop(retiring);
        assert_eq!(slots.image(13, binding), Some((1, true)));
        assert_eq!(slots.image(14, binding), Some((4, true)));
    }

    fn released(slots: &Mutex<Slots>, view: VkImageView) {
        let mut held = slots.lock().unwrap();
        let freed = held.release(view);
        let retiring = held.retiring(freed);
        drop(held);
        give_back(retiring);
    }

    fn given_back(slots: &Mutex<Slots>, cmds: &[VkCommandBuffer], binding: u32) -> bool {
        let ours = slots.lock().unwrap().retired.clone();
        crate::d3d12x::sync::retire_passed::<Retiring>(cmds, |r| Arc::ptr_eq(&r.retired, &ours));
        let dropped = SLOTS_DROPPED.0.lock().unwrap_or_else(|e| e.into_inner());
        let (_dropped, wait) = SLOTS_DROPPED
            .1
            .wait_timeout_while(dropped, std::time::Duration::from_secs(5), |_| {
                slots.lock().unwrap().census(binding).held != 0
            })
            .unwrap_or_else(|e| e.into_inner());
        !wait.timed_out()
    }

    #[test]
    fn a_slot_released_while_a_list_records_waits_for_its_reset() {
        let slots = Mutex::new(Slots::new(3));
        let binding = sampled_binding(NUM_F32, SDIM_1D);
        assert_eq!(slots.lock().unwrap().image(10, binding), Some((1, true)));
        assert_eq!(slots.lock().unwrap().image(11, binding), Some((2, true)));
        let open: VkCommandBuffer = 0xD126_06C2;
        let turn = crate::d3d12x::sync::opened(open);
        released(&slots, 10);
        let ours = slots.lock().unwrap().retired.clone();
        let pass = || crate::d3d12x::sync::retire_passed::<Retiring>(&[open], |r| Arc::ptr_eq(&r.retired, &ours));
        pass();
        assert_eq!(slots.lock().unwrap().census(binding).held, 1, "while it records");
        crate::d3d12x::sync::closed(open);
        pass();
        assert_eq!(slots.lock().unwrap().census(binding).held, 1, "closed after the release");
        let later: VkCommandBuffer = 0xD126_06C3;
        crate::d3d12x::sync::opened(later);
        crate::d3d12x::sync::closed(later);
        crate::d3d12x::sync::abandoned(open, turn);
        let back = given_back(&slots, &[open, later], binding);
        crate::d3d12x::sync::discarded(&[later]);
        assert!(back, "reset, with a list opened after the release open");
        assert_eq!(slots.lock().unwrap().image(12, binding), Some((1, true)));
    }

    #[test]
    fn views_released_past_a_kept_list_never_fill_the_array() {
        let slots = Mutex::new(Slots::new(4));
        let binding = sampled_binding(NUM_F32, SDIM_1D);
        let kept: VkCommandBuffer = 0xD126_06C4;
        crate::d3d12x::sync::opened(kept);
        crate::d3d12x::sync::closed(kept);
        let mut refused = None;
        for view in 100..130 {
            if slots.lock().unwrap().image(view, binding).is_none() {
                refused = Some(view);
                break;
            }
            if view % 2 == 1 {
                released(&slots, view - 1);
                released(&slots, view);
                given_back(&slots, &[kept], binding);
            }
        }
        crate::d3d12x::sync::discarded(&[kept]);
        let census = slots.lock().unwrap().census(binding);
        assert_eq!(refused, None, "image array full: {census:?}");
        assert_eq!((census.held, census.full), (0, 0));
    }

    fn sampler_desc(words: [u32; 4], max_bias: f32) -> crate::vk::SamplerDesc {
        literal_sampler_desc(
            LiteralKey {
                ssharp: words,
                compare: false,
            },
            max_bias,
            true,
            true,
            |_| {},
        )
    }

    fn assert_reasons(reasons: &[&str], fields: &[&str]) {
        assert!(
            reasons.len() == fields.len()
                && reasons.iter().zip(fields).all(|(why, field)| why.contains(field)),
            "{reasons:?} should name {fields:?}"
        );
    }

    #[test]
    fn the_titles_literal_samplers_sample_as_their_ssharp_says() {
        let shadow = literal_sampler_desc(SHADOW, 15.0, true, true, |_| {});
        let edge = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        assert_eq!(
            (shadow.address_u, shadow.address_v, shadow.address_w),
            (edge, edge, edge)
        );
        assert!(shadow.compare_enable);
        assert_eq!(shadow.compare_op, VK_COMPARE_OP_LESS_OR_EQUAL);
        assert_eq!(
            (shadow.mag_filter, shadow.min_filter, shadow.mipmap_mode),
            (
                VK_FILTER_LINEAR,
                VK_FILTER_LINEAR,
                VK_SAMPLER_MIPMAP_MODE_LINEAR
            )
        );
        assert_eq!(f32::from_bits(shadow.max_lod_bits), 12.0);
        assert!(!shadow.anisotropy_enable);
        assert!(!shadow.unnormalized_coordinates);

        let aniso = sampler_desc(ANISO.ssharp, 15.0);
        let repeat = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        assert_eq!(
            (aniso.address_u, aniso.address_v, aniso.address_w),
            (repeat, repeat, repeat)
        );
        assert!(aniso.anisotropy_enable);
        assert_eq!(f32::from_bits(aniso.max_anisotropy_bits), 4.0);
        assert!(!aniso.compare_enable);

        let white = sampler_desc(WHITE.ssharp, 15.0);
        let border = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        assert_eq!(
            (white.address_u, white.address_v, white.address_w),
            (border, border, edge)
        );
        assert_eq!(white.border_color, VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE);
    }

    thread_local! {
        static LOST: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        static STOPPED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        static HELD: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    fn lost() -> bool {
        LOST.set(LOST.get() + 1);
        true
    }

    fn held_elsewhere() {
        HELD.set(HELD.get() + 1);
    }

    fn stopped() {
        STOPPED.set(STOPPED.get() + 1);
    }

    fn unlock_and_drop(file: Option<std::fs::File>) {
        if let Some(file) = file {
            let _ = file.unlock();
        }
    }

    #[test]
    fn derivative_adjustment_and_comparison_survive_literal_replay() {
        let dir = scratch("literal-derivative-adjustment");
        let path = dir.join(LITERALS_FILE);
        let literals = LiteralFile {
            path: &path,
            lost,
            held_elsewhere,
            stopped,
        };
        let (_, file) = literals.open();
        let ledger = LiteralLedger {
            file: Mutex::new(KeptFile {
                file,
                next_slot: FIRST_LITERAL_SLOT,
                ..KeptFile::default()
            }),
            ..LiteralLedger::default()
        };
        let slots = Mutex::new(Slots::new(FULL));
        let mut compare = SHADOW;
        compare.ssharp[2] |= 1 << 31;
        let ordinary = LiteralKey {
            compare: false,
            ..compare
        };
        assert_eq!(ledger.intern(&slots, compare, |_| true), Ok(FIRST_LITERAL_SLOT));
        assert_eq!(ledger.intern(&slots, ordinary, |_| true), Ok(FIRST_LITERAL_SLOT + 1));
        ledger.unlock();
        drop(ledger);

        let data = std::fs::read(&path).unwrap();
        let header = LITERALS_MAGIC.len();
        assert_eq!(data.len(), header + 2 * LITERAL_RECORD_SIZE);
        assert_eq!(data[header + 11], 0x98);
        assert_eq!(data[header + 16], 1);
        assert_eq!(data[header + LITERAL_RECORD_SIZE + 11], 0x98);
        assert_eq!(data[header + LITERAL_RECORD_SIZE + 16], 0);

        let (keys, file) = literals.open();
        assert_eq!(keys, [compare, ordinary]);
        for key in keys {
            let mut reasons = Vec::new();
            let desc = literal_sampler_desc(key, 15.0, true, true, |why| reasons.push(why));
            assert_reasons(&reasons, &["DERIV_ADJUST_EN"]);
            assert_eq!(desc.compare_enable, key.compare);
        }
        unlock_and_drop(file);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

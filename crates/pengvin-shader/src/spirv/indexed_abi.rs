pub const BINDING_GLOBALS: u32 = 0;

pub const BINDING_SAMPLERS: u32 = 1;

pub const BINDING_SAMPLED_BASE: u32 = 2;

pub const BINDING_STORAGE_BASE: u32 = 29;

pub const TOTAL_BINDINGS: u32 = 64;

pub const MAX_SAMPLERS: u32 = 16_384;

pub const MAX_SAMPLED_IMAGES: u32 = 262_144;

pub const MAX_STORAGE_IMAGES: u32 = 16_384;

#[inline]
pub const fn sampled_binding_capacity(num_class: u32, sdim: u32) -> u32 {
    match (num_class, sdim) {
        (NUM_F32, SDIM_2D) => 262_144,
        (NUM_U32, SDIM_2D)
        | (NUM_I32, SDIM_2D)
        | (NUM_F32, SDIM_2D_ARRAY)
        | (NUM_F32, SDIM_3D)
        | (NUM_F32, SDIM_CUBE)
        | (NUM_F32, SDIM_CUBE_ARRAY) => 32_768,
        _ => 16_384,
    }
}

pub const fn joined_class_slots(sdim: u32) -> u32 {
    if sdim == SDIM_2D { 32_768 } else { 4_096 }
}

pub const fn joined_sampled_slot(num_class: u32, sdim: u32) -> u32 {
    match num_class {
        NUM_U32 => sampled_binding_capacity(NUM_F32, sdim),
        NUM_I32 => sampled_binding_capacity(NUM_F32, sdim) + joined_class_slots(sdim),
        _ => 0,
    }
}

pub const fn joined_sampled_capacity(num_class: u32, sdim: u32) -> u32 {
    match num_class {
        NUM_F32 => sampled_binding_capacity(NUM_F32, sdim) + 2 * joined_class_slots(sdim),
        _ => joined_class_slots(sdim),
    }
}

pub const fn joined_storage_slot(ufam: u32) -> u32 {
    ufam * MAX_STORAGE_IMAGES
}

pub const fn joined_storage_capacity(ufam: u32) -> u32 {
    if ufam == UFAM_F32_UNKNOWN { 4 * MAX_STORAGE_IMAGES } else { MAX_STORAGE_IMAGES }
}

pub const BINDING_CELLS: u32 = TOTAL_BINDINGS;
pub const BINDING_STORED_CELLS: u32 = TOTAL_BINDINGS + 1;
pub const MAX_CELLS: u32 = 4_096;
pub const CELL_SLOT: usize = 4;
pub const CELL_FIRST: usize = 5;
pub const CELL_LIMIT: usize = 6;
pub const CELL_STATE: usize = 7;
pub const CELL_READY: u32 = 1;
pub const CELL_MISSED: u32 = 2;

/// The card's own number of the image a handle shows, bits 0-19: sampled in an SRV's handle, storage in a UAV's.
/// Word 6 is that of the view a UAV's atomics go through: its R32 view, or on NVK its R32G32_UINT view for 64-bit ones.
/// Where there is none it is the driver's null: 0 on NVK, all ones on NVIDIA's.
/// The bit, by its word and place, of an image that keeps four floats of 32 bits a texel.
pub const IMG_WIDE: (usize, u32) = (3, 20);
pub const IMG_NUMBER_WORD: usize = 5;
pub const IMG_ATOMIC_NUMBER_WORD: usize = 6;
/// The bits of a word that hold an image's number.
pub const IMAGE_NUMBER_MASK: u32 = 0xF_FFFF;
pub const IMAGE_NUMBER_STAMP: u32 = 0xE5A << 20;
/// Where word 3 of a sampler handle holds the card's own number of the sampler, 12 bits wide.
pub const SAMP_NUMBER_SHIFT: u32 = 16;

/// `VK_EXT_descriptor_heap`: every sampled view, then every storage view, then the title's own bindless pool, slot by slot.
/// Slot 0 reads as zeroes. A handle's number is its place here.
pub const HEAP_SAMPLED_AT: u32 = 0;
pub const HEAP_STORAGE_AT: u32 = HEAP_SAMPLED_AT + MAX_SAMPLED_IMAGES;
pub const HEAP_POOL_AT: u32 = HEAP_STORAGE_AT + MAX_STORAGE_IMAGES;
pub const HEAP_POOL_SLOTS: u32 = (10 << 20) / 32;
/// Descriptors of the buffers the lists name for one call, given out and taken back as the card finishes the lists.
pub const HEAP_BUFFERS_AT: u32 = HEAP_POOL_AT + HEAP_POOL_SLOTS;
pub const HEAP_BUFFERS: u32 = 1 << 17;
pub const HEAP_SLOTS: u32 = HEAP_BUFFERS_AT + HEAP_BUFFERS;

pub const JOINED_WORD: usize = 7;
pub const JOINED_PACKED: u32 = 1 << 31;
pub const JOINED_UAV: u32 = 1 << 30;
pub const JOINED_CUBE_ARRAY: u32 = 1 << 29;
pub const JOINED_PLAIN: u32 = 1 << 28;
pub const JOINED_STORAGE_MASK: u32 = 4 * MAX_STORAGE_IMAGES - 1;

pub const fn joined_word(sdim: u32, num_class: u32, is_uav: bool, slot: u32) -> u32 {
    if is_uav {
        let (ufam, packed) = if num_class == UAV_B5G5R5A1 { (UFAM_U32_UNKNOWN, JOINED_PACKED) } else { (num_class, 0) };
        let plain = if sdim == SDIM_2D { JOINED_PLAIN } else { 0 };
        JOINED_UAV | packed | plain | (joined_storage_slot(ufam) + slot)
    } else {
        let array = if sdim == SDIM_CUBE_ARRAY { JOINED_CUBE_ARRAY } else { 0 };
        array | (joined_sampled_slot(num_class, sdim) + slot)
    }
}

/// [`joined_word`] where the arrays of every type and shape begin at the same place.
pub const fn flat_word(sdim: u32, num_class: u32, is_uav: bool, slot: u32) -> u32 {
    let first = if !is_uav {
        joined_sampled_slot(num_class, sdim)
    } else if num_class == UAV_B5G5R5A1 {
        joined_storage_slot(UFAM_U32_UNKNOWN)
    } else {
        joined_storage_slot(num_class)
    };
    joined_word(sdim, num_class, is_uav, slot) - first
}

#[inline]
pub const fn total_sampled_image_descriptors() -> u32 {
    let mut total = 0;
    let mut nc = 0;
    while nc < NUM_COUNT {
        let mut sdim = 0;
        while sdim < SDIM_COUNT {
            total += sampled_binding_capacity(nc, sdim);
            sdim += 1;
        }
        nc += 1;
    }
    total
}

pub const SDIM_1D: u32 = 0;
pub const SDIM_2D: u32 = 1;
pub const SDIM_3D: u32 = 2;
pub const SDIM_CUBE: u32 = 3;
pub const SDIM_1D_ARRAY: u32 = 4;
pub const SDIM_2D_ARRAY: u32 = 5;
pub const SDIM_CUBE_ARRAY: u32 = 6;
pub const SDIM_2DMS: u32 = 7;
pub const SDIM_2DMS_ARRAY: u32 = 8;
pub const SDIM_COUNT: u32 = 9;

pub const UDIM_1D: u32 = 0;
pub const UDIM_2D: u32 = 1;
pub const UDIM_3D: u32 = 2;
pub const UDIM_1D_ARRAY: u32 = 3;
pub const UDIM_2D_ARRAY: u32 = 4;
pub const UDIM_2DMS: u32 = 5;
pub const UDIM_2DMS_ARRAY: u32 = 6;
pub const UDIM_COUNT: u32 = 7;

pub const NUM_F32: u32 = 0;
pub const NUM_U32: u32 = 1;
pub const NUM_I32: u32 = 2;
pub const NUM_COUNT: u32 = 3;

/// A storage-only class for normalized RGBA accessed through an R16_UINT view.
pub const UAV_B5G5R5A1: u32 = 3;

pub const UFAM_F32_UNKNOWN: u32 = 0;
pub const UFAM_U32_UNKNOWN: u32 = 1;
pub const UFAM_I32_UNKNOWN: u32 = 2;
pub const UFAM_R32UI: u32 = 3;
pub const UFAM_R32I: u32 = 4;
pub const UFAM_COUNT: u32 = 5;

#[inline]
pub const fn sampled_binding(num_class: u32, sdim: u32) -> u32 {
    BINDING_SAMPLED_BASE + num_class * SDIM_COUNT + sdim
}

#[inline]
pub const fn storage_binding(ufam: u32, udim: u32) -> u32 {
    BINDING_STORAGE_BASE + ufam * UDIM_COUNT + udim
}

pub const IMG_MAGIC_HI: u32 = 0x4E56;

/// Bit flags in the lower 16 bits of an indexed image handle's `w[0]`:
/// - bits `0..4`: `sdim` (`0..=8`)
/// - bits `4..6`: `num_class` (`0=f32, 1=u32, 2=i32, 3=B5G5R5A1 UAV`)
/// - bit  `6`: `is_uav`
/// - bit  `7`: `is_cube_array`
/// - bit  `8`: `is_r32_atomic` (true when `atomic_slot` is populated)
pub const IMG_FLAG_IS_UAV: u32 = 1 << 6;
pub const IMG_FLAG_IS_CUBE_ARRAY: u32 = 1 << 7;
pub const IMG_FLAG_IS_R32_ATOMIC: u32 = 1 << 8;

/// Word 1 reserves bits 30–31 for WIDTH. Below them is a sampled slot or
/// a storage slot in bits 0–13 and its optional atomic slot in bits 16–29.
pub const IMG_SLOT_MASK: u32 = (1 << 30) - 1;

pub const SAMP_MAGIC: u32 = 0x4E53_5052;

pub const HEADER_STAMP: [(usize, u32, u32, u32); 4] = [(1, 25, 6, 0), (3, 24, 3, 6), (4, 29, 3, 9), (7, 24, 8, 12)];
pub const HEADER_MARK: usize = 1;
pub const HEADER_PACKED: (usize, u32) = (3, 27);
pub const HEADER_UNSIGNED: u32 = 6;
pub const HEADER_SIGNED: u32 = 7;

pub const HEAP_SAMPLERS: u32 = 2048;
pub const HEAP_SAMPLER_BASE: u32 = 4096 - HEAP_SAMPLERS;

pub const CODE_DIR_CAPACITY: u32 = 4096;

/// Single 16-byte entry in the BDA code-table directory pointed to by `RuntimeGlobals.code_dir_va`.
/// `key == 0` marks an empty slot; non-zero `key` publishes `base_va` (written before `key` with Release).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CodeDirEntry {
    pub key: u64,
    pub base_va: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RuntimeGlobals {
    pub arena_gpu_va: u64,
    pub space_size: u64,
    pub flags: u32,
    pub _pad: u32,
    pub code_dir_va: u64,
    pub code_dir_mask: u32,
    /// How many slots of the title's bindless pool the heap follows, 0 where it follows none.
    pub mirror_slots: u32,
    /// `(address - mirror_va) / 32` is the number of the image a slot of that pool shows.
    pub mirror_va: u64,
}

#[inline]
pub const fn encode_image_handle(
    sdim: u32,
    num_class: u32,
    is_uav: bool,
    is_cube_array: bool,
    slot: u32,
    atomic_slot: u32,
) -> [u32; 8] {
    let mut w0 = (IMG_MAGIC_HI << 16) | (sdim & 0xF) | ((num_class & 3) << 4);
    if is_uav {
        w0 |= IMG_FLAG_IS_UAV;
    }
    if is_cube_array {
        w0 |= IMG_FLAG_IS_CUBE_ARRAY;
    }
    if atomic_slot != 0 {
        w0 |= IMG_FLAG_IS_R32_ATOMIC;
    }
    [w0, slot | (atomic_slot << 16), 0, 0, 0, 0, 0, 0]
}

#[inline]
pub const fn encode_sampler_handle(sampler_slot: u32) -> [u32; 4] {
    [SAMP_MAGIC, sampler_slot, 0, 0]
}

/// Word 4 of a sampled-image handle: the view's MIN_LOD relative to its first level, u4.8 in bits
/// 0-11 (`VK_EXT_image_view_min_lod` clamps the card's samples to it). 0 for no clamp.
pub const IMG_MIN_LOD_WORD: usize = 4;

pub const fn encode_sampler_handle_lod(sampler_slot: u32, lod: [u32; 2]) -> [u32; 4] {
    [SAMP_MAGIC, sampler_slot, lod[0], lod[1]]
}

/// Words 2 and 3 of an indexed sampler handle as the console's S# encodes them: word 2 = MIN_LOD (u4.8, bits 0-11) | MAX_LOD (u4.8, bits 12-23);
/// word 3 = LOD_BIAS (s6.8, bits 0-13) | unnormalized coordinates (bit 31).
pub const fn sampler_lod_words(
    min_lod_u48: u32,
    max_lod_u48: u32,
    bias_s68: u32,
    unnormalized: bool,
) -> [u32; 2] {
    [
        (min_lod_u48 & 0xFFF) | ((max_lod_u48 & 0xFFF) << 12),
        (bias_s68 & 0x3FFF) | ((unnormalized as u32) << 31),
    ]
}

pub const fn sampler_lod_words_from_ssharp(w: [u32; 4]) -> [u32; 2] {
    let min = w[1] & 0xFFF;
    let max = if (w[2] >> 26) & 3 == 0 {
        min
    } else {
        (w[1] >> 12) & 0xFFF
    };
    if (w[0] >> 15) & 1 != 0 {
        sampler_lod_words(0, 0, 0, true)
    } else {
        sampler_lod_words(min, max, w[2] & 0x3FFF, false)
    }
}

#[inline]
pub const fn dxgi_numeric_class(dxgi: u32) -> u32 {
    match dxgi {
        3 | 7 | 12 | 17 | 19 | 22 | 25 | 30 | 36 | 42 | 44 | 47 | 50 | 57 | 62 | 120 | 191 => {
            NUM_U32
        }
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => NUM_I32,
        _ => NUM_F32,
    }
}

#[inline]
pub const fn view_type_to_sdim(view_type: u32, multisampled: bool) -> u32 {
    match (view_type, multisampled) {
        (0, _) => SDIM_1D,
        (1, false) => SDIM_2D,
        (1, true) => SDIM_2DMS,
        (2, _) => SDIM_3D,
        (3, _) => SDIM_CUBE,
        (4, _) => SDIM_1D_ARRAY,
        (5, false) => SDIM_2D_ARRAY,
        (5, true) => SDIM_2DMS_ARRAY,
        (6, _) => SDIM_CUBE_ARRAY,
        _ => SDIM_2D,
    }
}

/// Maps an `SDIM_*` index to a `UDIM_*` index (`0..7`) for storage images.
/// Cube / CubeArray map to 2DArray because Vulkan storage images do not use Cube views.
#[inline]
pub const fn sdim_to_udim(sdim: u32) -> u32 {
    match sdim {
        SDIM_1D => UDIM_1D,
        SDIM_2D => UDIM_2D,
        SDIM_3D => UDIM_3D,
        SDIM_1D_ARRAY => UDIM_1D_ARRAY,
        SDIM_2D_ARRAY | SDIM_CUBE | SDIM_CUBE_ARRAY => UDIM_2D_ARRAY,
        SDIM_2DMS => UDIM_2DMS,
        SDIM_2DMS_ARRAY => UDIM_2DMS_ARRAY,
        _ => UDIM_2D,
    }
}

#[inline]
pub const fn gfx10_dim_to_sdim(dim: u8, is_cube_array: bool) -> u32 {
    match dim & 7 {
        0 => SDIM_1D,
        1 => SDIM_2D,
        2 => SDIM_3D,
        3 => {
            if is_cube_array {
                SDIM_CUBE_ARRAY
            } else {
                SDIM_CUBE
            }
        }
        4 => SDIM_1D_ARRAY,
        5 => SDIM_2D_ARRAY,
        6 => SDIM_2DMS,
        7 => SDIM_2DMS_ARRAY,
        _ => SDIM_2D,
    }
}

#[inline]
pub const fn gfx10_dim_to_udim(dim: u8) -> u32 {
    sdim_to_udim(gfx10_dim_to_sdim(dim, false))
}

const _: () = {
    assert!(sampled_binding(NUM_COUNT - 1, SDIM_COUNT - 1) == BINDING_STORAGE_BASE - 1);
    assert!(storage_binding(UFAM_COUNT - 1, UDIM_COUNT - 1) == TOTAL_BINDINGS - 1);
    assert!(MAX_STORAGE_IMAGES == 1 << 14);
    assert!(size_of::<RuntimeGlobals>() == 48);
    assert!(size_of::<CodeDirEntry>() == 16);
    assert!(CODE_DIR_CAPACITY.is_power_of_two());
};

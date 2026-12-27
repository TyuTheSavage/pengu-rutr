use super::handle_views::TITLE_SPACE;
use super::{ImageSlotWords, to_vk_sampler_desc};
use crate::d3d12x::backend::{
    self, NativeImageHandle, SamplerDesc, VK_IMAGE_LAYOUT_GENERAL,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_NULL_HANDLE, VkFormat, VkImageView, VkSampler,
};
use crate::d3d12x::textures::{self, ImageViewKey};
use crate::resource::{self, ResourceDesc};
use crate::vk::VkContext;
use pengvin_shader::indexed_abi::{CELL_MISSED, CELL_SLOT, CELL_STATE};
use crate::vk::ffi::{VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE, VkDescriptorSetLayout};

const RAW_BUFFER_FLAG: u32 = 1;
const STRUCTURE_VIEW: u32 = 11;
const R32_UINT: u32 = 42;

const SSHARP_TRUNC_COORD: u32 = 1 << 27;
const SSHARP_DISABLE_CUBE_WRAP: u32 = 1 << 28;
/// Bits 29..30 of GFX10 `S#` word 0 (`FILTER_MODE`: weighted / min / max).
const SSHARP_FILTER_MODE: u32 = 3 << 29;
/// Bits 26..27 of GFX10 `S#` word 2 (`MIP_FILTER`: none / point / linear).
const SSHARP_MIP_FILTER: u32 = 3 << 26;

pub(crate) struct NativeDescriptors {
    ctx: &'static VkContext,
}

impl NativeDescriptors {
    pub(crate) fn new(ctx: &'static VkContext) -> Self {
        Self { ctx }
    }

    pub(crate) fn set_layouts(&self) -> &[VkDescriptorSetLayout] {
        &[]
    }

    pub(crate) fn sampled_image_tsharp(&self, view: VkImageView) -> Option<[u32; 8]> {
        if view == VK_NULL_HANDLE || !self.ctx.descriptors().is_supported() {
            return None;
        }
        Some(self.ctx.sampled_image_tsharp(view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL))
    }

    pub(crate) fn zero_image_slot(
        &self,
        res: &ResourceDesc,
        key: ImageViewKey,
    ) -> Option<ImageSlotWords> {
        let view = textures::zero_view(res, key)?;
        self.sampled_image_tsharp(view).map(|slot| ImageSlotWords { slot })
    }

    pub(crate) fn sampled_image_slot(
        &self,
        view: VkImageView,
        _key: ImageViewKey,
        _vk_format: VkFormat,
        _samples: u32,
    ) -> Option<ImageSlotWords> {
        self.sampled_image_tsharp(view).map(|slot| ImageSlotWords { slot })
    }

    pub(crate) fn storage_image_slot(
        &self,
        view: VkImageView,
        atomic_view: Option<VkImageView>,
        _key: ImageViewKey,
        _vk_format: VkFormat,
        _samples: u32,
    ) -> Option<ImageSlotWords> {
        if view == VK_NULL_HANDLE || !self.ctx.descriptors().is_supported() {
            return None;
        }
        let atomics = atomic_view.unwrap_or(view);
        Some(ImageSlotWords { slot: self.ctx.descriptors().written_image_tsharp(view, atomics, VK_IMAGE_LAYOUT_GENERAL) })
    }

    pub(crate) fn sampler_slot(
        &self,
        desc: &SamplerDesc,
        fallback_ssharp: [u32; 4],
    ) -> (VkSampler, [u32; 4]) {
        let vk_desc = native_vk_sampler_desc(desc);
        match self.ctx.sampler_ssharp(&vk_desc) {
            Ok((sampler, ssharp)) if self.ctx.descriptors().is_supported() => {
                (sampler, merge_guest_ssharp_bits(ssharp, fallback_ssharp))
            }
            Ok((sampler, _)) => (sampler, fallback_ssharp),
            Err(_) => (VK_NULL_HANDLE, fallback_ssharp),
        }
    }

    pub(crate) fn resolve_uav_clear_image(
        &self,
        address: u64,
        primary: NativeImageHandle,
        cpu_handle: u64,
    ) -> NativeImageHandle {
        let descriptor_va = read_tsharp_base_va(cpu_handle);
        textures::twin_for_descriptor(address, primary.image, descriptor_va).unwrap_or(primary)
    }
}

#[inline]
fn native_vk_sampler_desc(desc: &SamplerDesc) -> crate::vk::SamplerDesc {
    let base = to_vk_sampler_desc(desc);
    crate::vk::SamplerDesc {
        reduction_mode: VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE,
        preserve_anisotropy: base.reduction_mode != VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE,
        ..base
    }
}

#[inline]
pub(crate) fn patch_native_ssharp(mut ssharp: [u32; 4], fallback: [u32; 4]) -> [u32; 4] {
    const WORD0_MASK: u32 = SSHARP_DISABLE_CUBE_WRAP | SSHARP_FILTER_MODE;
    ssharp[0] = (ssharp[0] & !WORD0_MASK) | (fallback[0] & WORD0_MASK);
    ssharp[2] = (ssharp[2] & !SSHARP_MIP_FILTER) | (fallback[2] & SSHARP_MIP_FILTER);
    ssharp
}

#[inline]
pub(crate) fn merge_guest_ssharp_bits(ssharp: [u32; 4], fallback: [u32; 4]) -> [u32; 4] {
    let mut out = patch_native_ssharp(ssharp, fallback);
    out[0] = (out[0] & !SSHARP_TRUNC_COORD) | (fallback[0] & SSHARP_TRUNC_COORD);
    out
}

#[inline(always)]
fn card_buffers() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    // 0 = uninitialized, 1 = false, 2 = true. Fast relaxed load keeps win64 callers free of
    // SysV OnceLock init calls (which otherwise force 10 callee-saved XMM spills per call).
    static CARD: AtomicU8 = AtomicU8::new(0);
    match CARD.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_card_buffers(&CARD),
    }
}

#[cold]
#[inline(never)]
extern "win64" fn init_card_buffers(slot: &std::sync::atomic::AtomicU8) -> bool {
    if backend::initialized().is_none() {
        return false;
    }
    let card = backend::shader_target().card_buffers();
    slot.store(if card { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    card
}

#[inline(always)]
fn for_card(words: [u32; 4]) -> [u32; 4] {
    if card_buffers() {
        let mut out = words;
        card_vsharp_in_place(&mut out);
        out
    } else {
        words
    }
}

#[inline(never)]
extern "win64" fn card_vsharp_in_place(words: &mut [u32; 4]) {
    const FORMAT: u32 = 0x7f << 12;
    const RESOURCE_LEVEL: u32 = 1 << 24;
    let kind = words[3];
    let format = pengvin_shader::spirv::gfx11_buffer_format(kind >> 12 & 0x7f);
    words[3] = kind & !(FORMAT | RESOURCE_LEVEL) | format << 12;
}

#[inline]
pub(crate) fn encode_cbv_vsharp(va: u64, size_in_bytes: u32) -> [u32; 4] {
    let q0 = va.wrapping_add(0x0010_0000_0000_0000);
    let q1 = u64::from(size_in_bytes.div_ceil(16)).wrapping_add(0x0002_403C_0000_0000);
    for_card([q0 as u32, (q0 >> 32) as u32, q1 as u32, (q1 >> 32) as u32])
}

#[inline]
pub(crate) fn encode_raw_buffer_vsharp(va: u64, bytes: u32) -> [u32; 4] {
    for_card([
        va as u32,
        (va >> 32) as u32 & 0xFFFF,
        bytes,
        0xFAC | (20 << 12) | (1 << 24) | (3 << 28),
    ])
}

pub(crate) fn encode_structured_buffer_vsharp(va: u64, num_records: u32, stride: u32) -> [u32; 4] {
    for_card([
        va as u32,
        ((va >> 32) as u32 & 0xFFFF) | ((stride & 0x3FFF) << 16),
        num_records,
        0xFAC | (20 << 12) | (1 << 24) | (1 << 28),
    ])
}

pub fn encode_typed_buffer_vsharp(
    va: u64,
    num_records: u32,
    stride: u32,
    dxgi_format: u32,
    mapping: u32,
) -> [u32; 4] {
    for_card(console_typed_vsharp(va, num_records, stride, dxgi_format, mapping))
}

#[inline]
fn console_typed_vsharp(
    va: u64,
    num_records: u32,
    stride: u32,
    dxgi_format: u32,
    mapping: u32,
) -> [u32; 4] {
    let (gfx_fmt, selects) = dxgi_to_gfx10_buf_format(dxgi_format);
    let dst_sel = apply_component_mapping(selects, mapping);
    [
        va as u32,
        ((va >> 32) as u32 & 0xFFFF) | ((stride & 0x3FFF) << 16),
        num_records,
        dst_sel | (gfx_fmt << 12) | (1 << 24) | (1 << 28),
    ]
}

pub fn encode_vertex_buffer_vsharp(va: u64, size_in_bytes: u32, stride: u32) -> [u32; 4] {
    let num_records = if va == 0 {
        0
    } else if stride == 0 {
        size_in_bytes
    } else {
        size_in_bytes.div_ceil(stride)
    };
    let oob_select = if stride == 0 { 3u32 << 28 } else { 1u32 << 28 };
    for_card([
        va as u32,
        ((va >> 32) as u32 & 0xFFFF) | ((stride & 0x3FFF) << 16),
        num_records,
        0xFAC | (22 << 12) | (1 << 24) | oob_select,
    ])
}

fn apply_component_mapping(base: [u32; 4], mapping: u32) -> u32 {
    let mut out = 0u32;
    for i in 0..4 {
        let sel = match (mapping >> (3 * i)) & 7 {
            0 => base[0],
            1 => base[1],
            2 => base[2],
            3 => base[3],
            4 => 0,
            5 => 1,
            _ => base[i],
        };
        out |= (sel & 7) << (3 * i);
    }
    out
}

/// DXGI format to the GFX10 buffer format (`V#` word 3 bits 12-18) and default channel selects
/// (4..7 = X..W, 0 = zero, 1 = one).
fn dxgi_to_gfx10_buf_format(dxgi: u32) -> (u32, [u32; 4]) {
    const XYZW: [u32; 4] = [4, 5, 6, 7];
    const XYZ1: [u32; 4] = [4, 5, 6, 1];
    const XY01: [u32; 4] = [4, 5, 0, 1];
    const X001: [u32; 4] = [4, 0, 0, 1];
    match dxgi {
        1 | 2 => (77, XYZW),
        3 => (75, XYZW),
        4 => (76, XYZW),
        5 | 6 => (74, XYZ1),
        7 => (72, XYZ1),
        8 => (73, XYZ1),
        9 | 10 => (71, XYZW),
        11 => (65, XYZW),
        12 => (69, XYZW),
        13 => (66, XYZW),
        14 => (70, XYZW),
        15 | 16 => (64, XY01),
        17 => (62, XY01),
        18 => (63, XY01),
        23 | 24 => (50, XYZW),
        25 => (54, XYZW),
        26 => (36, XYZ1),
        27..=29 => (56, XYZW),
        30 => (60, XYZW),
        31 => (57, XYZW),
        32 => (61, XYZW),
        33 | 34 => (29, XY01),
        35 => (23, XY01),
        36 => (27, XY01),
        37 => (24, XY01),
        38 => (28, XY01),
        39 | 41 => (22, X001),
        42 => (20, X001),
        43 => (21, X001),
        48 | 49 => (14, XY01),
        50 => (18, XY01),
        51 => (15, XY01),
        52 => (19, XY01),
        53 | 54 => (13, X001),
        56 => (7, X001),
        57 => (11, X001),
        58 => (8, X001),
        59 => (12, X001),
        60 | 61 => (1, X001),
        62 => (5, X001),
        63 => (2, X001),
        64 => (6, X001),
        87 | 88 | 90 | 91 => (56, [6, 5, 4, 7]),
        _ => (20, X001),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reach {
    Inside,
    Above,
    /// Below the title's space (`start`), with a length: nothing is bound there, so a read through
    /// it faults instead of reading zero (#1733). A view at 0 with no length reads nothing and is not
    /// counted.
    Below,
}

#[inline]
fn reach(at: u64, len: u64, start: u64) -> Reach {
    if at >= TITLE_SPACE {
        Reach::Above
    } else if at < start && len != 0 {
        Reach::Below
    } else {
        Reach::Inside
    }
}

/// `len` is the view's length in any unit; only whether it is 0 is read.
#[inline(always)]
pub(crate) fn available_bytes(what: &'static str, at: u64, len: u64, words: &[u32]) -> u64 {
    let reach = reach(at, len, crate::um::SPACE.0 as u64);
    if reach != Reach::Inside {
        tell_outside_space(what.as_ptr(), what.len(), at, reach as u8, words.as_ptr(), words.len());
        return 0;
    }
    TITLE_SPACE - at
}

#[inline]
pub(crate) fn records_within(available: u64, stride: u32, width: u64, count: u32) -> u32 {
    let step = u64::from(stride);
    if available < width || step == 0 || count == 0 {
        0
    } else if u64::from(count - 1) * step <= available - width {
        count
    } else {
        (1 + (available - width) / step) as u32
    }
}

#[cold]
#[inline(never)]
extern "win64" fn tell_outside_space(
    what_ptr: *const u8,
    what_len: usize,
    at: u64,
    reach: u8,
    words_ptr: *const u32,
    words_len: usize,
) {
    static TOLD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    static BELOW: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let (counter, message) = match reach {
        1 => (&TOLD, "a view above the title's space is empty"),
        2 => (&BELOW, "a view below the title's space is empty"),
        _ => return,
    };
    let what = unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(what_ptr, what_len)) };
    let words = unsafe { std::slice::from_raw_parts(words_ptr, words_len) };
    let times = counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if times <= 16 || times.is_power_of_two() {
        tracing::error!(
            what,
            at = format_args!("{at:#x}"),
            words = format_args!("{words:x?}"),
            times,
            "{message}"
        );
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Unusual {
    ConstantStep,
    TypedStride,
    StructuredStep,
}

#[cold]
#[inline(never)]
pub(crate) fn tell_unusual_view(what: Unusual, at: u64, words: &[u32]) {
    static TOLD: [std::sync::atomic::AtomicU32; 3] = [const { std::sync::atomic::AtomicU32::new(0) }; 3];
    let times = TOLD[what as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if times <= 16 || times.is_power_of_two() {
        let what = match what {
            Unusual::ConstantStep => "constant buffer view off a 16-byte step",
            Unusual::TypedStride => "typed view with a stride of its own",
            Unusual::StructuredStep => "structured view off its stride's own step",
        };
        tracing::error!(
            what,
            at = format_args!("{at:#x}"),
            words = format_args!("{words:x?}"),
            times,
            "a buffer view the card's own descriptors do not hold"
        );
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BufferPublication {
    pub words: [u32; 8],
    pub va: u64,
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_buffer_view(
    address: u64,
    bytes: u64,
    format: u32,
    first: u64,
    count: u32,
    stride: u32,
    flags: u32,
    mapping: u32,
) -> BufferPublication {
    let raw = flags & RAW_BUFFER_FLAG != 0;
    let structured = stride != 0 && (format == 0 || flags & 2 == 0);
    let elem = if raw {
        4
    } else if structured {
        stride
    } else {
        resource::element(format).map_or(4, |(bytes, _)| bytes as u32)
    };
    let step = if raw || stride == 0 { elem } else { stride };
    let offset = first.saturating_mul(u64::from(elem));
    let available = available_bytes(
        "buffer view",
        address,
        u64::from(count),
        &[format, first as u32, (first >> 32) as u32, count, stride, flags],
    );
    let available = available.min(bytes).saturating_sub(offset);
    let count = records_within(available, step, u64::from(step.max(elem)), count);
    if count == 0 || step > 0x3fff {
        return BufferPublication { words: [0; 8], va: 0 };
    }
    let va = address + offset;
    if !raw && !structured && card_buffers() && !card_reads_typed(va, step, elem) {
        tell_untyped(va, format, step);
        return BufferPublication { words: [0; 8], va: 0 };
    }
    if structured && !raw && crate::d3d12x::backend::CARD_WINDOWS.on() && !va.is_multiple_of(1 << stride.trailing_zeros().min(4)) {
        tell_untyped(va, format, step);
        return BufferPublication { words: [0; 8], va: 0 };
    }
    if structured && card_buffers() && va & u64::from((1 << step.trailing_zeros().min(4)) - 1u32) != 0 {
        tell_unusual_view(Unusual::StructuredStep, va, &[format, count, stride, flags]);
    }
    let words = if raw {
        encode_raw_buffer_vsharp(va, count.min(u32::MAX / 4) * 4)
    } else if structured {
        encode_structured_buffer_vsharp(va, count, stride)
    } else {
        let mut words = console_typed_vsharp(va, count, step, format, mapping);
        if card_buffers() {
            if !super::mirror::buffer::holds(words) {
                tell_unusual_view(Unusual::TypedStride, va, &[format, count, stride, flags]);
            }
            card_vsharp_in_place(&mut words);
        }
        words
    };
    let mut words = widen(words);
    if !raw && (!structured || step == 4)
        && let Some(cells) = backend::initialized().and_then(|vk| vk.descriptors.cells())
    {
        let format = if structured { R32_UINT } else { format };
        let placed = (structured || in_order(mapping)).then(|| cells.words(format, elem, step, va, count)).flatten();
        if placed.is_none() {
            tell_untyped(va, format, step);
        }
        words[CELL_SLOT..=CELL_STATE].copy_from_slice(&placed.unwrap_or([0, 0, 0, CELL_MISSED]));
    }
    BufferPublication { words, va }
}

fn in_order(mapping: u32) -> bool {
    (0..4).all(|channel| mapping >> (3 * channel) & 7 == channel)
}

fn card_reads_typed(va: u64, step: u32, elem: u32) -> bool {
    let unit = elem.clamp(1, 4);
    step >= elem && step.is_multiple_of(unit) && va.is_multiple_of(u64::from(unit))
}

#[cold]
#[inline(never)]
extern "win64" fn tell_untyped(va: u64, format: u32, step: u32) {
    static TOLD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
        tracing::error!(at = format_args!("{va:#x}"), format, step, "a buffer view the card cannot read is empty");
    }
}

#[inline]
pub(crate) fn widen(v: [u32; 4]) -> [u32; 8] {
    [v[0], v[1], v[2], v[3], 0, 0, 0, 0]
}

pub(crate) fn encode_structure_view(view: Option<&[u32; 10]>) -> Option<BufferPublication> {
    let v = view.filter(|v| v[1] == STRUCTURE_VIEW)?;
    let at = u64::from(v[4]) | u64::from(v[5]) << 32;
    let available = if at == 0 { 0 } else { available_bytes("structure view", at, u64::from(u32::MAX), v) };
    if available == 0 {
        return Some(BufferPublication { words: [0; 8], va: 0 });
    }
    Some(BufferPublication {
        words: widen(encode_raw_buffer_vsharp(at, available.min(u64::from(u32::MAX)) as u32)),
        va: at,
    })
}

pub(crate) fn encode_offline_image_tsharp(
    address: u64,
    res: &ResourceDesc,
    key: ImageViewKey,
) -> [u32; 8] {
    let base256 = address >> 8;
    [
        base256 as u32,
        ((base256 >> 32) as u32 & 0xFF)
            | ((backend::dxgi_to_vk_format(key.dxgi_format) & 0x1FF) << 20)
            | (((res.width.saturating_sub(1)) as u32 & 3) << 30),
        (((res.width.saturating_sub(1)) as u32 >> 2) & 0xFFF)
            | ((res.height.saturating_sub(1) & 0x3FFF) << 14),
        0xFAC | (9 << 28),
        (res.depth_or_array_size.saturating_sub(1) as u32) & 0x1FFF,
        (key.base_layer & 0x1FFF) | ((key.base_mip & 0xF) << 20),
        0,
        0,
    ]
}

pub(crate) fn decode_vsharp_range(v: [u32; 4]) -> Option<(u64, u64, u32)> {
    let base = u64::from(v[0]) | (u64::from(v[1] & 0xffff) << 32);
    let stride = (v[1] >> 16) & 0x3fff;
    let bytes = u64::from(v[2]) * u64::from(stride.max(1));
    (base != 0 && bytes != 0).then_some((base, bytes, stride.max(4)))
}

pub(crate) fn read_uav_buffer_range(descriptor: u64) -> Option<(u64, u64, u32)> {
    if descriptor == 0 {
        return None;
    }
    let part = |at: u64| unsafe { (at as *const [u32; 4]).read_unaligned() };
    let v = super::mirror::buffer::view(part(descriptor), || part(descriptor + 16));
    if v[3] >> 30 != 0 {
        return None;
    }
    let (va, bytes, stride) = decode_vsharp_range(v)?;
    (bytes <= available_bytes("buffer clear", va, bytes, &v)).then_some((va, bytes, stride))
}

#[inline]
pub(crate) fn decode_tsharp_base_va(w: [u32; 2]) -> u64 {
    (u64::from(w[0]) | (u64::from(w[1] & 0xff) << 32)) << 8
}

#[inline]
pub(crate) fn read_tsharp_base_va(handle: u64) -> u64 {
    if handle == 0 {
        return 0;
    }
    let w = unsafe { (handle as *const [u32; 2]).read_unaligned() };
    decode_tsharp_base_va(w)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::d3d12x::views::DEFAULT_MAPPING;

    #[test]
    fn cbv_vsharp_layout_matches_gfx10_contract() {
        let va = 0x0000_0001_2345_6780u64;
        let v = encode_cbv_vsharp(va, 257);
        assert_eq!(v[0], va as u32);
        assert_eq!(v[1], ((va >> 32) as u32) | (16 << 16));
        assert_eq!(v[2], 17);
        assert_eq!(v[3], 0x0002_403C);
    }

    #[test]
    fn raw_structured_and_typed_vsharp_roundtrip_range() {
        let va = 0x0000_0002_1000_0000u64;

        let raw = encode_raw_buffer_vsharp(va, 512);
        assert_eq!(decode_vsharp_range(raw), Some((va, 512, 4)));
        assert_eq!(raw[3] >> 28, 3);

        let structured = encode_structured_buffer_vsharp(va, 64, 32);
        assert_eq!(decode_vsharp_range(structured), Some((va, 64 * 32, 32)));
        assert_eq!(structured[3] >> 28, 1);

        let typed = encode_typed_buffer_vsharp(va, 128, 16, 2, DEFAULT_MAPPING);
        assert_eq!(decode_vsharp_range(typed), Some((va, 128 * 16, 16)));
        assert_eq!((typed[3] >> 12) & 0x7F, 77);
    }

    #[test]
    fn encode_buffer_view_places_raw_structured_and_typed_views() {
        let base = 0x1000_0000u64;

        let raw = encode_buffer_view(base, 4096, 39, 4, 16, 0, RAW_BUFFER_FLAG, DEFAULT_MAPPING);
        assert_eq!(raw.va, base + 16);
        assert_eq!(raw.words[4..8], [0; 4]);

        let structured = encode_buffer_view(base, 4096, 0, 2, 10, 48, 0, DEFAULT_MAPPING);
        assert_eq!(structured.va, base + 96);

        let typed = encode_buffer_view(base, 4096, 2, 3, 8, 0, 0, DEFAULT_MAPPING);
        assert_eq!(typed.va, base + 48);
    }
}

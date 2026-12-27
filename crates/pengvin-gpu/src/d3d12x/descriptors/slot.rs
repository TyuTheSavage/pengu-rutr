use super::native::{BufferPublication, encode_cbv_vsharp, widen};
use super::{ImageSlotWords, mirror};

pub(crate) const CBV_SRV_UAV_INCREMENT: u32 = 32;
pub(crate) const SAMPLER_INCREMENT: u32 = 16;
pub(crate) const RTV_INCREMENT: u32 = 64;
pub(crate) const DSV_INCREMENT: u32 = 64;

const INCREMENTS: [u32; 4] = [
    CBV_SRV_UAV_INCREMENT,
    SAMPLER_INCREMENT,
    RTV_INCREMENT,
    DSV_INCREMENT,
];

pub(crate) fn increment(kind: u32) -> Option<u32> {
    INCREMENTS.get(kind as usize).copied()
}

pub(crate) fn heap_created(desc: [u32; 4], start: u64, size: u64, placed: bool) {
    crate::d3d12x::slot_map::heap_made(desc, start, size, placed);
    if desc[2] & 1 != 0 {
        mirror::heap_made(desc[0], start, size);
    }
    if desc[0] == 0 && desc[2] & 1 != 0 {
        crate::d3d12x::bindless_split::heap_made(start, size, placed);
    }
}

pub(crate) fn heap_destroyed(desc: [u32; 4], start: u64) {
    if desc[0] == 0 && desc[2] & 1 != 0 {
        crate::d3d12x::bindless_split::heap_gone(start);
    }
    crate::d3d12x::slot_map::heap_gone(desc[0], start);
}

pub(crate) fn write_slot32(handle: u64, slot: &[u32; 8]) -> bool {
    if handle == 0 {
        return true;
    }
    let store = || unsafe { (handle as *mut [u32; 8]).write_unaligned(*slot) };
    let stored = crate::d3d12x::slot_map::written(handle, slot, store);
    if stored {
        crate::d3d12x::bindless_split::mark_dirty_slot(handle);
    }
    stored
}

pub(crate) fn write_slot16(handle: u64, words: [u32; 4]) {
    if handle != 0 {
        unsafe { (handle as *mut [u32; 4]).write_unaligned(words) };
        mirror::samplers_written(handle, u64::from(SAMPLER_INCREMENT));
    }
}

fn write_non_image_slot32(handle: u64, slot: &[u32; 8]) {
    if handle == 0 {
        return;
    }
    let store = || unsafe { (handle as *mut [u32; 8]).write_unaligned(*slot) };
    if crate::d3d12x::slot_map::written_non_image(handle, store) {
        crate::d3d12x::bindless_split::mark_dirty_slot(handle);
    }
}

pub(crate) fn publish_null_slot(handle: u64) -> [u32; 8] {
    let words = super::null_words();
    write_non_image_slot32(handle, &words);
    words
}

pub(crate) fn publish_cbv_slot(handle: u64, va: u64, size: u32) {
    write_non_image_slot32(handle, &mirror::buffer_slot(&widen(encode_cbv_vsharp(va, size))));
}

pub(crate) fn publish_words(handle: u64, words: &[u32; 8]) {
    write_non_image_slot32(handle, words);
}

pub(crate) fn publish_buffer_slot(handle: u64, info: Option<&BufferPublication>) {
    write_non_image_slot32(handle, &info.map_or([0; 8], |info| mirror::buffer_slot(&info.words)));
}

pub(crate) fn publish_image_slot(
    handle: u64,
    address: u64,
    first: u32,
    id: u64,
    words: ImageSlotWords,
    before_dirty: impl FnOnce(),
) -> Option<[u32; 8]> {
    crate::d3d12x::release_slots::view_written(&words.slot, address, first, id);
    if handle != 0 {
        let store = || unsafe { (handle as *mut [u32; 8]).write_unaligned(words.slot) };
        let visible = crate::d3d12x::slot_map::publish_view(handle, address, first, id, store)?;
        if visible && !crate::d3d12x::bindless_split::contains(handle) {
            crate::d3d12x::textures::read_through_unmirrored_slot(address);
        }
        before_dirty();
        crate::d3d12x::bindless_split::mark_dirty_slot(handle);
    } else {
        before_dirty();
    }
    Some(words.slot)
}

pub(crate) fn publish_handle_slot(
    at: u64,
    words: ImageSlotWords,
    store: &mut dyn FnMut(&mut dyn FnMut()),
) -> [u32; 8] {
    if at == 0 {
        return words.slot;
    }
    let mut stored = 0u32;
    store(&mut || {
        stored += 1;
        // SAFETY: `at` is a slot of the title's descriptor heap, 32 bytes, which the title gave
        // the view call to write.
        unsafe { (at as *mut [u32; 8]).write_unaligned(words.slot) };
    });
    debug_assert_eq!(
        stored, 1,
        "a descriptor arm's store hook stores exactly once"
    );
    if stored != 0 {
        crate::d3d12x::bindless_split::mark_dirty_slot(at);
    }
    words.slot
}

pub(crate) fn publish_untracked(handle: u64, words: [u32; 8]) -> [u32; 8] {
    write_slot32(handle, &words);
    words
}

pub(crate) fn copy_slots_simple(count: u32, dst: u64, src: u64, kind: u32) {
    let Some(step) = increment(kind) else {
        return;
    };
    if count == 0 || dst == 0 || src == 0 || dst == src {
        return;
    }
    let bytes = count as usize * step as usize;
    if kind != 0 {
        unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, bytes) };
        if kind == 1 {
            mirror::samplers_written(dst, bytes as u64);
        }
        return;
    }
    crate::d3d12x::slot_map::copy(dst, src, bytes);
    if count == 1 {
        crate::d3d12x::bindless_split::mark_dirty_slot(dst);
    } else {
        crate::d3d12x::bindless_split::mark_dirty_range(dst, bytes);
    }
}

pub(crate) fn copy_slot_ranges(
    dst_starts: &[u64],
    dst_sizes: Option<&[u32]>,
    src_starts: &[u64],
    src_sizes: Option<&[u32]>,
    kind: u32,
) {
    let Some(step) = increment(kind).map(u64::from) else {
        return;
    };
    let mut destinations = dst_starts.iter().enumerate();
    let (mut dst, mut left) = (0, 0);
    for (i, &start) in src_starts.iter().enumerate() {
        let mut src = start;
        let mut remaining = src_sizes.map_or(1, |sizes| sizes[i]);
        while remaining != 0 {
            while left == 0 {
                let Some((j, &at)) = destinations.next() else {
                    return;
                };
                dst = at;
                left = dst_sizes.map_or(1, |sizes| sizes[j]);
            }
            let mut count = left.min(remaining);
            if dst == 0 || src == 0 {
                count = 1;
            } else if dst != src {
                if dst > src && dst - src < u64::from(count) * step {
                    count = 1;
                } else if kind == 0 {
                    count = count.min(64);
                }
                copy_slots_simple(count, dst, src, kind);
            }
            left -= count;
            remaining -= count;
            let bytes = u64::from(count) * step;
            dst = dst.wrapping_add(bytes);
            src = src.wrapping_add(bytes);
        }
    }
}

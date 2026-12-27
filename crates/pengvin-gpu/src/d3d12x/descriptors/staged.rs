use super::native::{available_bytes, encode_buffer_view, encode_cbv_vsharp, records_within, widen};
use super::slot;
use crate::d3d12x::{bindless_split, slot_map};

const RAW: u32 = 1;
const R32_TYPELESS: u32 = 39;
const IDENTITY: u32 = 0x1688;

#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe extern "win64" fn stage_win64(handle: u64, w01: u64, w23: u64, w45: u64, w67: u64) {
    use std::arch::x86_64::{__m256i, _mm256_set_epi64x, _mm256_storeu_si256};

    if !slot_map::unnamed(handle) || bindless_split::contains(handle) {
        let halves = |w: u64| [w as u32, (w >> 32) as u32];
        let ([a, b], [c, d], [e, f], [g, h]) = (halves(w01), halves(w23), halves(w45), halves(w67));
        return tracked(handle, &[a, b, c, d, e, f, g, h]);
    }
    unsafe {
        _mm256_storeu_si256(
            handle as *mut __m256i,
            _mm256_set_epi64x(w67 as i64, w45 as i64, w23 as i64, w01 as i64),
        )
    };
}

#[inline(always)]
unsafe fn stage(handle: u64, words: [u32; 8]) {
    let pair = |i: usize| u64::from(words[i]) | u64::from(words[i + 1]) << 32;
    unsafe { stage_win64(handle, pair(0), pair(2), pair(4), pair(6)) };
}

#[cold]
#[inline(never)]
extern "win64" fn tracked(handle: u64, words: &[u32; 8]) {
    slot::publish_words(handle, words);
}

#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn constants(handle: u64, address: u64, size: u64) {
    let available = available_bytes("constant buffer view", address, size, &[]);
    let words = if available < 16 {
        [0; 4]
    } else {
        encode_cbv_vsharp(address, size.min(available & !15) as u32)
    };
    unsafe { stage(handle, widen(words)) };
}

#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn raw(handle: u64, address: u64, size: u64) {
    let available = available_bytes("buffer view", address, size, &[]).min(size);
    let count = records_within(available, 4, 4, (size / 4) as u32);
    let words = if count == 0 {
        [0; 4]
    } else {
        super::native::encode_raw_buffer_vsharp(address, count.min(u32::MAX / 4) * 4)
    };
    unsafe { stage(handle, widen(words)) };
}

#[inline(never)]
#[target_feature(enable = "avx2")]
pub unsafe extern "win64" fn buffer(
    handle: u64,
    address: u64,
    size: u64,
    format: u32,
    count: u32,
    stride: u32,
) {
    let flags = if stride == 0 && format == R32_TYPELESS {
        RAW
    } else {
        0
    };
    let view = encode_buffer_view(address, size, format, 0, count, stride, flags, IDENTITY);
    unsafe { stage(handle, view.words) };
}

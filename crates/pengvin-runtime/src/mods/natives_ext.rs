//! ABI v1.2 `natives_ext` table.

use pengvin_mod::Utf8;

use super::natives;

pub(super) unsafe extern "C" fn count_ffi(_: usize) -> usize {
    natives::count()
}

pub(super) unsafe extern "C" fn name_of_ffi(_: usize, hash: u64, out: *mut u8, cap: usize) -> usize {
    // SAFETY: forwarded under the FFI caller's contract.
    unsafe { write_name(natives::name_of(hash), out, cap) }
}

pub(super) unsafe extern "C" fn find_pattern_all_ffi(
    _: usize,
    start: usize,
    len: usize,
    pattern: Utf8,
    out: *mut usize,
    cap: usize,
) -> usize {
    // SAFETY: forwarded under the FFI caller's contract.
    unsafe { find_all(start, len, pattern, out, cap) }
}

/// Copies `name` when it fits in `cap`; returns its full length, 0 when unknown or `out` is unusable.
///
/// # Safety
/// `out` is writable for `cap` bytes when non-null.
unsafe fn write_name(name: Option<&str>, out: *mut u8, cap: usize) -> usize {
    let Some(name) = name else {
        return 0;
    };
    if cap != 0 && out.is_null() {
        return 0;
    }
    let n = name.len().min(cap);
    if n > 0 {
        // SAFETY: `n <= cap` bytes of the caller's writable buffer.
        unsafe { std::ptr::copy_nonoverlapping(name.as_ptr(), out, n) };
    }
    name.len()
}

/// Every match of `pattern`, with the first `cap` addresses written to `out`; returns the total.
///
/// # Safety
/// `pattern` is a valid byte view, and `out` is writable for `cap` addresses when non-null.
unsafe fn find_all(start: usize, len: usize, pattern: Utf8, out: *mut usize, cap: usize) -> usize {
    if cap != 0 && (out.is_null() || !out.is_aligned()) {
        return 0;
    }
    // SAFETY: caller lends the pattern bytes for this synchronous scan.
    let Some(pattern) = (unsafe { pattern.text(super::MAX_PATTERN_BYTES) }) else {
        return 0;
    };
    if pattern.is_empty() {
        return 0;
    }
    let mut total = 0usize;
    pengvin_loader::title_read::for_each_pattern_match(start, len, pattern, |at| {
        if total < cap {
            // SAFETY: `total < cap` addresses of the caller's writable, aligned buffer.
            unsafe { out.add(total).write(at) };
        }
        total += 1;
        true
    });
    total
}

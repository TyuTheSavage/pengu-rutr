#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]

use std::cell::{Cell, UnsafeCell};
use std::ffi::{CStr, CString, c_char, c_double, c_float, c_int, c_longlong, c_uint, c_ulonglong, c_void};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, OnceLock};
use std::time::Instant;

use crate::fs::Text;

macro_rules! host_calls {
    ($($name:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)?;)+) => {
        mod host {
            use super::*;
            unsafe extern "C" {
                $(pub(super) fn $name($($arg: $ty),*) $(-> $ret)?;)+
            }
        }
        $(
            pub(crate) unsafe extern "win64" fn $name($($arg: $ty),*) $(-> $ret)? {
                unsafe { host::$name($($arg),*) }
            }
        )+
    };
}

pub(crate) use host_calls;

thread_local! {
    static CRT_ERRNO: Cell<c_int> = const { Cell::new(0) };
    static CRT_DOSERRNO: Cell<u32> = const { Cell::new(0) };
    static RAND_SEED: Cell<u32> = const { Cell::new(1) };
}

pub(crate) unsafe extern "win64" fn _errno() -> *mut c_int {
    CRT_ERRNO.with(|e| e.as_ptr())
}

/// MSVC's `errno` value for a host (glibc) one: the two agree up to `ERANGE` (34), past it MSVC
/// numbers its own (`ENAMETOOLONG` 38, `ENOTEMPTY` 41, the POSIX supplement from 100).
pub fn msvc_errno(host: c_int) -> c_int {
    match host {
        libc::ETXTBSY => 139,
        0..=34 => host,
        libc::EDEADLK => 36,
        libc::ENAMETOOLONG => 38,
        libc::ENOLCK => 39,
        libc::ENOSYS => 40,
        libc::ENOTEMPTY => 41,
        libc::EILSEQ => 42,
        libc::EADDRINUSE => 100,
        libc::EADDRNOTAVAIL => 101,
        libc::EAFNOSUPPORT => 102,
        libc::EALREADY => 103,
        libc::EBADMSG => 104,
        libc::ECANCELED => 105,
        libc::ECONNABORTED => 106,
        libc::ECONNREFUSED => 107,
        libc::ECONNRESET => 108,
        libc::EDESTADDRREQ => 109,
        libc::EHOSTUNREACH => 110,
        libc::EIDRM => 111,
        libc::EINPROGRESS => 112,
        libc::EISCONN => 113,
        libc::ELOOP => 114,
        libc::EMSGSIZE => 115,
        libc::ENETDOWN => 116,
        libc::ENETRESET => 117,
        libc::ENETUNREACH => 118,
        libc::ENOBUFS => 119,
        libc::ENODATA => 120,
        libc::ENOLINK => 121,
        libc::ENOMSG => 122,
        libc::ENOPROTOOPT => 123,
        libc::ENOTCONN => 126,
        libc::ENOTRECOVERABLE => 127,
        libc::ENOTSOCK => 128,
        libc::EOPNOTSUPP => 130,
        libc::EOVERFLOW => 132,
        libc::EOWNERDEAD => 133,
        libc::EPROTO => 134,
        libc::EPROTONOSUPPORT => 135,
        libc::EPROTOTYPE => 136,
        libc::ETIME => 137,
        libc::ETIMEDOUT => 138,
        _ => 131,
    }
}

pub fn set_host_errno(host: c_int) {
    CRT_ERRNO.with(|e| e.set(msvc_errno(host)));
}

pub fn errno() -> c_int {
    CRT_ERRNO.with(Cell::get)
}

pub(crate) unsafe extern "win64" fn __doserrno() -> *mut u32 {
    CRT_DOSERRNO.with(|e| e.as_ptr())
}

const MSVC_ERRLIST: [&str; 43] = [
    "No error",
    "Operation not permitted",
    "No such file or directory",
    "No such process",
    "Interrupted function call",
    "Input/output error",
    "No such device or address",
    "Arg list too long",
    "Exec format error",
    "Bad file descriptor",
    "No child processes",
    "Resource temporarily unavailable",
    "Not enough space",
    "Permission denied",
    "Bad address",
    "Unknown error",
    "Resource device",
    "File exists",
    "Improper link",
    "No such device",
    "Not a directory",
    "Is a directory",
    "Invalid argument",
    "Too many open files in system",
    "Too many open files",
    "Inappropriate I/O control operation",
    "Unknown error",
    "File too large",
    "No space left on device",
    "Invalid seek",
    "Read-only file system",
    "Too many links",
    "Broken pipe",
    "Domain error",
    "Result too large",
    "Unknown error",
    "Resource deadlock avoided",
    "Unknown error",
    "Filename too long",
    "No locks available",
    "Function not implemented",
    "Directory not empty",
    "Illegal byte sequence",
];

fn msvc_error_text(errnum: c_int) -> &'static str {
    usize::try_from(errnum)
        .ok()
        .and_then(|i| MSVC_ERRLIST.get(i))
        .copied()
        .unwrap_or("Unknown error")
}

thread_local! {
    static STRERROR: UnsafeCell<[u8; 64]> = const { UnsafeCell::new([0; 64]) };
}

pub(crate) unsafe extern "win64" fn strerror(errnum: c_int) -> *mut c_char {
    let text = msvc_error_text(errnum).as_bytes();
    STRERROR.with(|buf| {
        let p = buf.get().cast::<u8>();
        // SAFETY: every message is shorter than the buffer; only this thread uses it.
        unsafe {
            std::ptr::copy_nonoverlapping(text.as_ptr(), p, text.len());
            p.add(text.len()).write(0);
        }
        p.cast()
    })
}

pub(crate) unsafe extern "win64" fn malloc(size: usize) -> *mut c_void {
    // SAFETY: standard libc allocator call.
    unsafe { libc::malloc(size.max(1)) }
}

pub(crate) unsafe extern "win64" fn calloc(count: usize, size: usize) -> *mut c_void {
    // SAFETY: standard libc allocator call.
    unsafe { libc::calloc(count.max(1), size.max(1)) }
}

pub(crate) unsafe extern "win64" fn realloc(ptr: *mut c_void, size: usize) -> *mut c_void {
    let saved = crate::winmem::take_heap_size(ptr);
    // SAFETY: standard libc allocator call.
    let next = unsafe { libc::realloc(ptr, size) };
    if next.is_null()
        && size > 0
        && let Some(old) = saved
    {
        crate::winmem::restore_heap_size(ptr, old);
    }
    next
}

pub(crate) unsafe fn resize(ptr: *mut c_void, size: usize, zero_growth: bool) -> *mut c_void {
    let saved = crate::winmem::take_heap_size(ptr);
    let old = if ptr.is_null() {
        0
    } else {
        saved.unwrap_or_else(|| unsafe { libc::malloc_usable_size(ptr) })
    };
    let next = unsafe { libc::realloc(ptr, size.max(1)) };
    if next.is_null() {
        if let Some(prev) = saved {
            crate::winmem::restore_heap_size(ptr, prev);
        }
        return null_mut();
    }
    if zero_growth && size > old {
        unsafe { std::ptr::write_bytes(next.cast::<u8>().add(old), 0, size - old) };
    }
    next
}

pub(crate) unsafe extern "win64" fn _recalloc(ptr: *mut c_void, count: usize, size: usize) -> *mut c_void {
    let Some(total) = count.checked_mul(size) else {
        CRT_ERRNO.with(|e| e.set(libc::ENOMEM));
        return null_mut();
    };
    unsafe { resize(ptr, total, true) }
}

pub(crate) unsafe extern "win64" fn free(ptr: *mut c_void) {
    if !ptr.is_null() {
        let _ = crate::winmem::take_heap_size(ptr);
        // SAFETY: caller passes a pointer returned by `malloc`/`calloc`/`realloc`.
        unsafe { libc::free(ptr) };
    }
}

pub(crate) unsafe extern "win64" fn _msize(ptr: *mut c_void) -> usize {
    if ptr.is_null() {
        return 0;
    }
    // SAFETY: caller passes a live heap allocation.
    unsafe { libc::malloc_usable_size(ptr) }
}

/// Header stored immediately before the aligned pointer returned by `_aligned_malloc`.
#[repr(C)]
struct AlignedHeader {
    raw: *mut u8,
    size: usize,
}

pub(crate) unsafe extern "win64" fn _aligned_malloc(size: usize, alignment: usize) -> *mut c_void {
    let align = alignment.max(align_of::<AlignedHeader>());
    if !align.is_power_of_two() {
        CRT_ERRNO.with(|e| e.set(libc::EINVAL));
        return null_mut();
    }
    let header_sz = size_of::<AlignedHeader>();
    let Some(total) = size
        .checked_add(align)
        .and_then(|v| v.checked_add(header_sz))
    else {
        CRT_ERRNO.with(|e| e.set(libc::ENOMEM));
        return null_mut();
    };
    // SAFETY: standard libc malloc.
    let raw = unsafe { libc::malloc(total) }.cast::<u8>();
    if raw.is_null() {
        return null_mut();
    }
    let start = (raw as usize) + header_sz;
    let aligned = (start + align - 1) & !(align - 1);
    let hdr = (aligned - header_sz) as *mut AlignedHeader;
    // SAFETY: `aligned - header_sz >= raw` and fits within `total`.
    unsafe {
        hdr.write_unaligned(AlignedHeader { raw, size });
    }
    aligned as *mut c_void
}

unsafe fn aligned_header(ptr: *mut c_void) -> AlignedHeader {
    unsafe {
        (((ptr as usize) - size_of::<AlignedHeader>()) as *const AlignedHeader).read_unaligned()
    }
}

pub(crate) unsafe extern "win64" fn _aligned_free(ptr: *mut c_void) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: `raw` was allocated by `libc::malloc`.
    unsafe { libc::free(aligned_header(ptr).raw.cast()) };
}

pub(crate) unsafe extern "win64" fn _aligned_msize(
    ptr: *mut c_void,
    _alignment: usize,
    _offset: usize,
) -> usize {
    if ptr.is_null() {
        return 0;
    }
    // SAFETY: `ptr` was returned by `_aligned_malloc`.
    unsafe { aligned_header(ptr).size }
}

pub(crate) unsafe extern "win64" fn _aligned_realloc(
    ptr: *mut c_void,
    size: usize,
    alignment: usize,
) -> *mut c_void {
    if ptr.is_null() {
        // SAFETY: forwarded.
        return unsafe { _aligned_malloc(size, alignment) };
    }
    if size == 0 {
        // SAFETY: forwarded.
        unsafe { _aligned_free(ptr) };
        return null_mut();
    }
    // SAFETY: `ptr` was returned by `_aligned_malloc`.
    let old_size = unsafe { _aligned_msize(ptr, alignment, 0) };
    // SAFETY: allocate replacement block.
    let next = unsafe { _aligned_malloc(size, alignment) };
    if next.is_null() {
        return null_mut();
    }
    // SAFETY: non-overlapping valid buffers of at least `old_size.min(size)` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), next.cast::<u8>(), old_size.min(size));
        _aligned_free(ptr);
    }
    next
}

pub(crate) unsafe extern "win64" fn memcpy_s(
    dst: *mut c_void,
    dst_size: usize,
    src: *const c_void,
    count: usize,
) -> c_int {
    if count == 0 {
        return 0;
    }
    if dst.is_null() || src.is_null() || count > dst_size {
        if !dst.is_null() && dst_size > 0 {
            // SAFETY: clear destination on bounds error per Annex K / MSVC CRT.
            unsafe { std::ptr::write_bytes(dst.cast::<u8>(), 0, dst_size) };
        }
        return if count > dst_size {
            libc::ERANGE
        } else {
            libc::EINVAL
        };
    }
    // SAFETY: bounds checked above.
    unsafe { std::ptr::copy(src.cast::<u8>(), dst.cast::<u8>(), count) };
    0
}

pub(crate) unsafe extern "win64" fn memmove(
    dst: *mut c_void,
    src: *const c_void,
    count: usize,
) -> *mut c_void {
    // SAFETY: the caller's promise (`count` bytes each).
    unsafe { std::ptr::copy(src.cast::<u8>(), dst.cast::<u8>(), count) };
    dst
}

pub(crate) unsafe extern "win64" fn memset(
    dst: *mut c_void,
    value: c_int,
    count: usize,
) -> *mut c_void {
    // SAFETY: the caller's promise (`count` writable bytes at `dst`).
    unsafe { std::ptr::write_bytes(dst.cast::<u8>(), value as u8, count) };
    dst
}

pub(crate) unsafe extern "win64" fn memcmp(
    a: *const c_void,
    b: *const c_void,
    count: usize,
) -> c_int {
    for i in 0..count {
        // SAFETY: the caller's promise (`count` readable bytes each).
        let (x, y) = unsafe { (*(a.cast::<u8>().add(i)), *(b.cast::<u8>().add(i))) };
        if x != y {
            return c_int::from(x) - c_int::from(y);
        }
    }
    0
}

pub(crate) unsafe extern "win64" fn strchr(s: *const c_char, c: c_int) -> *mut c_char {
    let needle = c as u8;
    let mut i = 0usize;
    loop {
        // SAFETY: `s` is NUL-terminated; the terminator itself matches a NUL needle.
        let byte = unsafe { *s.add(i) } as u8;
        if byte == needle {
            // SAFETY: offset within the caller's string.
            return unsafe { s.add(i) as *mut c_char };
        }
        if byte == 0 {
            return null_mut();
        }
        i += 1;
    }
}

pub(crate) unsafe extern "win64" fn strrchr(s: *const c_char, c: c_int) -> *mut c_char {
    let needle = c as u8;
    let mut found: *const c_char = null();
    for i in 0.. {
        // SAFETY: `s` is NUL-terminated; the terminator itself matches a NUL needle.
        let byte = unsafe { *s.add(i) } as u8;
        if byte == needle {
            // SAFETY: offset within the caller's string.
            found = unsafe { s.add(i) };
        }
        if byte == 0 {
            break;
        }
    }
    found as *mut c_char
}

pub(crate) unsafe extern "win64" fn strstr(
    haystack: *const c_char,
    needle: *const c_char,
) -> *mut c_char {
    // SAFETY: both are NUL-terminated strings.
    let hay = unsafe { CStr::from_ptr(haystack) }.to_bytes();
    let want = unsafe { CStr::from_ptr(needle) }.to_bytes();
    if want.is_empty() {
        return haystack as *mut c_char;
    }
    if want.len() > hay.len() {
        return null_mut();
    }
    for start in 0..=(hay.len() - want.len()) {
        if &hay[start..start + want.len()] == want {
            // SAFETY: offset within the caller's string.
            return unsafe { haystack.add(start) as *mut c_char };
        }
    }
    null_mut()
}

host_calls! {
    ldexp(x: c_double, exp: c_int) -> c_double;
    ldexpf(x: c_float, exp: c_int) -> c_float;
    strncat(dst: *mut c_char, src: *const c_char, n: usize) -> *mut c_char;
}

fn fold_u16(c: u16) -> u16 {
    if (b'A' as u16..=b'Z' as u16).contains(&c) {
        c + 32
    } else {
        c
    }
}

unsafe fn length<T: Text>(s: *const T, max: usize) -> usize {
    if size_of::<T>() == 1 {
        return unsafe {
            match max {
                usize::MAX => libc::strlen(s.cast()),
                _ => libc::strnlen(s.cast(), max),
            }
        };
    }
    (0..max)
        .take_while(|&i| unsafe { *s.add(i) } != T::default())
        .count()
}

unsafe fn compare<T: Text>(a: *const T, b: *const T, n: usize, ignore_case: bool) -> c_int {
    if size_of::<T>() == 1 {
        let (a, b) = (a.cast(), b.cast());
        return unsafe {
            match (ignore_case, n) {
                (false, usize::MAX) => libc::strcmp(a, b),
                (true, usize::MAX) => libc::strcasecmp(a, b),
                (false, _) => libc::strncmp(a, b, n),
                (true, _) => libc::strncasecmp(a, b, n),
            }
        };
    }
    let fold = |c| if ignore_case { fold_u16(c) } else { c };
    for i in 0..n {
        let (x, y) = unsafe { (fold((*a.add(i)).to_wide()), fold((*b.add(i)).to_wide())) };
        if x != y {
            return if x < y { -1 } else { 1 };
        }
        if x == 0 {
            break;
        }
    }
    0
}

unsafe fn copy_s<T: Text>(dst: *mut T, dst_size: usize, src: *const T, limit: usize) -> c_int {
    if dst.is_null() || dst_size == 0 {
        return libc::EINVAL;
    }
    if src.is_null() {
        unsafe { *dst = T::default() };
        return libc::EINVAL;
    }
    let len = unsafe { length(src, limit) };
    if len + 1 > dst_size {
        unsafe { *dst = T::default() };
        return libc::ERANGE;
    }
    unsafe {
        std::ptr::copy(src, dst, len);
        *dst.add(len) = T::default();
    }
    0
}

// Numbers are read as the UCRT reads them, not by glibc: Windows' `long` is 32 bits, a range
// error and a bad argument land in the title's `errno` (glibc's is another variable), a `0x` with
// no hex digit after it is no number at all, and nothing depends on the host's locale.

struct Number {
    negative: bool,
    value: u64,
    overflow: bool,
    end: usize,
}

fn digit(u: u32, base: u32) -> Option<u32> {
    char::from_u32(u)?.to_digit(base)
}

fn narrow_space(u: u32) -> bool {
    matches!(u, 0x20 | 0x09..=0x0d)
}

fn wide_space(u: u32) -> bool {
    char::from_u32(u).is_some_and(char::is_whitespace)
}

fn parse_number(at: impl Fn(usize) -> u32, space: fn(u32) -> bool, base: u32) -> Number {
    let mut i = 0;
    while space(at(i)) {
        i += 1;
    }
    let negative = at(i) == u32::from(b'-');
    if negative || at(i) == u32::from(b'+') {
        i += 1;
    }
    let mut base = base;
    // `at(i + 1)` is read only past a `0`, inside the string.
    let hex_prefix = at(i) == u32::from(b'0') && (at(i + 1) | 0x20) == u32::from(b'x');
    if (base == 0 || base == 16) && hex_prefix {
        base = 16;
        i += 2;
    }
    if base == 0 {
        base = if at(i) == u32::from(b'0') { 8 } else { 10 };
    }
    let start = i;
    let mut value: u64 = 0;
    let mut overflow = false;
    while let Some(d) = digit(at(i), base) {
        i += 1;
        match value
            .checked_mul(u64::from(base))
            .and_then(|v| v.checked_add(u64::from(d)))
        {
            Some(v) => value = v,
            None => {
                overflow = true;
                value = u64::MAX;
            }
        }
    }
    Number {
        negative,
        value,
        overflow,
        end: if i == start { 0 } else { i },
    }
}

/// # Safety
/// `s` is null or NUL-terminated; `end` is null or writable.
unsafe fn integer<T: Text>(
    s: *const T,
    end: *mut *mut T,
    base: c_int,
    bits: u32,
    signed: bool,
) -> u64 {
    if !end.is_null() {
        // SAFETY: the caller's out pointer.
        unsafe { *end = s.cast_mut() };
    }
    if s.is_null() || !(base == 0 || (2..=36).contains(&base)) {
        return refuse(libc::EINVAL, 0);
    }
    let space: fn(u32) -> bool = if size_of::<T>() == 1 {
        narrow_space
    } else {
        wide_space
    };
    // SAFETY: the caller's NUL-terminated string, read no further than its NUL.
    let n = parse_number(
        |i| u32::from(unsafe { *s.add(i) }.to_wide()),
        space,
        base as u32,
    );
    if !end.is_null() && n.end != 0 {
        // SAFETY: `n.end` units were read from `s`.
        unsafe { *end = s.add(n.end).cast_mut() };
    }
    integer_result(&n, bits, signed)
}

fn integer_result(n: &Number, bits: u32, signed: bool) -> u64 {
    let max = u64::MAX >> (64 - bits);
    let limit = if !signed {
        max
    } else if n.negative {
        (max >> 1) + 1
    } else {
        max >> 1
    };
    if n.overflow || n.value > limit {
        CRT_ERRNO.with(|e| e.set(libc::ERANGE));
        return if signed && n.negative {
            (max >> 1) + 1
        } else {
            limit
        };
    }
    if n.negative {
        n.value.wrapping_neg() & max
    } else {
        n.value
    }
}

text_pairs! {
    fn strlen, wcslen(s: *const T) -> usize {
        unsafe { length(s, usize::MAX) }
    }

    fn strnlen, wcsnlen(s: *const T, max: usize) -> usize {
        unsafe { length(s, max) }
    }

    fn strcpy, wcscpy(dst: *mut T, src: *const T) -> *mut T {
        unsafe { std::ptr::copy(src, dst, length(src, usize::MAX) + 1) };
        dst
    }

    fn strncpy, wcsncpy(dst: *mut T, src: *const T, n: usize) -> *mut T {
        unsafe {
            let len = length(src, n);
            std::ptr::copy(src, dst, len);
            std::ptr::write_bytes(dst.add(len), 0, n - len);
        }
        dst
    }

    fn strcat, wcscat(dst: *mut T, src: *const T) -> *mut T {
        unsafe {
            let end = dst.add(length(dst, usize::MAX));
            std::ptr::copy(src, end, length(src, usize::MAX) + 1);
        }
        dst
    }

    fn strcmp, wcscmp(a: *const T, b: *const T) -> c_int {
        unsafe { compare(a, b, usize::MAX, false) }
    }

    fn strncmp, wcsncmp(a: *const T, b: *const T, n: usize) -> c_int {
        unsafe { compare(a, b, n, false) }
    }

    fn _stricmp, _wcsicmp(a: *const T, b: *const T) -> c_int {
        unsafe { compare(a, b, usize::MAX, true) }
    }

    fn _strnicmp, _wcsnicmp(a: *const T, b: *const T, n: usize) -> c_int {
        unsafe { compare(a, b, n, true) }
    }

    fn strcpy_s, wcscpy_s(dst: *mut T, dst_size: usize, src: *const T) -> c_int {
        unsafe { copy_s(dst, dst_size, src, usize::MAX) }
    }

    fn strncpy_s, wcsncpy_s(dst: *mut T, dst_size: usize, src: *const T, count: usize) -> c_int {
        if count == 0 && !dst.is_null() && dst_size != 0 {
            unsafe { *dst = T::default() };
            return 0;
        }
        let limit = if count == TRUNCATE {
            dst_size.saturating_sub(1)
        } else {
            count
        };
        unsafe { copy_s(dst, dst_size, src, limit) }
    }

    fn strcat_s, wcscat_s(dst: *mut T, dst_size: usize, src: *const T) -> c_int {
        if dst.is_null() || dst_size == 0 || src.is_null() {
            return libc::EINVAL;
        }
        let (dlen, slen) = unsafe { (length(dst, dst_size), length(src, usize::MAX)) };
        if dlen + slen + 1 > dst_size {
            unsafe { *dst = T::default() };
            return libc::ERANGE;
        }
        unsafe { std::ptr::copy(src, dst.add(dlen), slen + 1) };
        0
    }

    fn strtol, wcstol(s: *const T, end: *mut *mut T, base: c_int) -> i32 {
        unsafe { integer(s, end, base, 32, true) as u32 as i32 }
    }

    fn strtoul, wcstoul(s: *const T, end: *mut *mut T, base: c_int) -> u32 {
        unsafe { integer(s, end, base, 32, false) as u32 }
    }

    fn strtoll, wcstoll(s: *const T, end: *mut *mut T, base: c_int) -> c_longlong {
        unsafe { integer(s, end, base, 64, true) as i64 }
    }

    /// `wcstoull`, `_wcstoui64`: past 64 bits it is `ULLONG_MAX` and `ERANGE`; a `-` negates the
    /// value as an unsigned one. `end` gets the first unit not read, or `s` when there were no digits.
    fn strtoull, wcstoull(s: *const T, end: *mut *mut T, base: c_int) -> c_ulonglong {
        unsafe { integer(s, end, base, 64, false) }
    }

    /// `atoi`: the UCRT reads it as a `long` (32 bits), so out of range it is `INT_MIN`/`INT_MAX`
    /// and `ERANGE`, not glibc's truncated 64-bit value.
    fn atoi, _wtoi(s: *const T) -> c_int {
        unsafe { integer(s, null_mut(), 10, 32, true) as u32 as i32 }
    }

    fn atoll, _wtoll(s: *const T) -> c_longlong {
        unsafe { integer(s, null_mut(), 10, 64, true) as i64 }
    }
}

pub(crate) use wide_exports::wcslen;

unsafe extern "C" {
    fn strtod_l(s: *const c_char, end: *mut *mut c_char, locale: libc::locale_t) -> c_double;
    fn strtof_l(s: *const c_char, end: *mut *mut c_char, locale: libc::locale_t) -> c_float;
}

/// The title's CRT is always in "C", so host number and date calls use it, not the process locale.
pub(crate) fn c_locale() -> libc::locale_t {
    static C: OnceLock<usize> = OnceLock::new();
    // SAFETY: `newlocale` with no base locale; the result is kept for the process.
    *C.get_or_init(
        || unsafe { libc::newlocale(libc::LC_ALL_MASK, c"C".as_ptr(), null_mut()) } as usize,
    ) as libc::locale_t
}

pub(crate) fn in_c_locale<R>(f: impl FnOnce() -> R) -> R {
    let c = c_locale();
    if c.is_null() {
        return f();
    }
    // SAFETY: a valid locale object; the previous one is restored below.
    let previous = unsafe { libc::uselocale(c) };
    let result = f();
    // SAFETY: what `uselocale` returned for this thread.
    unsafe { libc::uselocale(previous) };
    result
}

/// # Safety
/// `s` is null or NUL-terminated; `end` is null or writable.
unsafe fn read_float<T: Default>(
    s: *const c_char,
    end: *mut *mut c_char,
    parse: unsafe extern "C" fn(*const c_char, *mut *mut c_char, libc::locale_t) -> T,
    plain: unsafe extern "C" fn(*const c_char, *mut *mut c_char) -> T,
) -> T {
    if !end.is_null() {
        // SAFETY: the caller's out pointer.
        unsafe { *end = s.cast_mut() };
    }
    if s.is_null() {
        return refuse(libc::EINVAL, T::default());
    }
    // SAFETY: this thread's glibc `errno`, put back below; the caller's string and out pointer.
    unsafe {
        let host = libc::__errno_location();
        let saved = *host;
        *host = 0;
        let locale = c_locale();
        let value = if locale.is_null() {
            plain(s, end)
        } else {
            parse(s, end, locale)
        };
        if *host == libc::ERANGE {
            CRT_ERRNO.with(|e| e.set(libc::ERANGE));
        }
        *host = saved;
        value
    }
}

pub(crate) unsafe extern "win64" fn strtod(s: *const c_char, end: *mut *mut c_char) -> c_double {
    // SAFETY: the caller's string and out pointer.
    unsafe { read_float(s, end, strtod_l, libc::strtod) }
}

pub(crate) unsafe extern "win64" fn strtof(s: *const c_char, end: *mut *mut c_char) -> c_float {
    // SAFETY: the caller's string and out pointer.
    unsafe { read_float(s, end, strtof_l, libc::strtof) }
}

pub(crate) unsafe extern "win64" fn atof(s: *const c_char) -> c_double {
    // SAFETY: the caller's string.
    unsafe { strtod(s, null_mut()) }
}

const TRUNCATE: usize = usize::MAX;
const STRUNCATE: c_int = 80;

pub(crate) unsafe extern "win64" fn wcstombs_s(
    converted: *mut usize,
    dst: *mut c_char,
    size: usize,
    src: *const u16,
    count: usize,
) -> c_int {
    if !converted.is_null() {
        // SAFETY: the caller's out pointer.
        unsafe { *converted = 0 };
    }
    if dst.is_null() != (size == 0) || src.is_null() {
        return refuse(libc::EINVAL, libc::EINVAL);
    }
    let mut text = Vec::new();
    // SAFETY: the caller's NUL-terminated wide string, read up to `count` characters.
    while text.len() < count
        && !(count == TRUNCATE && text.len() + 1 == size)
        && unsafe { *src.add(text.len()) } != 0
    {
        let u = unsafe { *src.add(text.len()) };
        if u > 0xFF {
            if !dst.is_null() {
                // SAFETY: `size > 0`.
                unsafe { *dst = 0 };
            }
            CRT_ERRNO.with(|e| e.set(libc::EILSEQ));
            return libc::EILSEQ;
        }
        text.push(u as c_char);
    }
    let write = |n: usize| {
        if !converted.is_null() {
            // SAFETY: the caller's out pointer.
            unsafe { *converted = n };
        }
    };
    if dst.is_null() {
        write(text.len() + 1);
        return 0;
    }
    let cut = count == TRUNCATE && text.len() + 1 == size && unsafe { *src.add(text.len()) } != 0;
    if text.len() + 1 > size {
        // SAFETY: `size > 0`.
        unsafe { *dst = 0 };
        return refuse(libc::ERANGE, libc::ERANGE);
    }
    // SAFETY: `dst` holds `size > text.len()` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(text.as_ptr(), dst, text.len());
        *dst.add(text.len()) = 0;
    }
    write(text.len() + 1);
    if cut { STRUNCATE } else { 0 }
}

pub(crate) unsafe extern "win64" fn wcstombs(dst: *mut c_char, src: *const u16, n: usize) -> usize {
    if src.is_null() {
        return refuse(libc::EINVAL, usize::MAX);
    }
    if dst.is_null() {
        // SAFETY: the caller's NUL-terminated wide string.
        return unsafe { wcslen(src) };
    }
    for i in 0..n {
        // SAFETY: `src` is read up to its NUL, `dst` written up to `n` bytes.
        unsafe {
            let u = *src.add(i);
            if u > 0xFF {
                set_host_errno(libc::EILSEQ);
                return usize::MAX;
            }
            *dst.add(i) = u as c_char;
            if u == 0 {
                return i;
            }
        }
    }
    n
}

pub(crate) unsafe extern "win64" fn tolower(c: c_int) -> c_int {
    if (b'A' as c_int..=b'Z' as c_int).contains(&c) {
        c + 32
    } else {
        c
    }
}

pub(crate) unsafe extern "win64" fn toupper(c: c_int) -> c_int {
    if (b'a' as c_int..=b'z' as c_int).contains(&c) {
        c - 32
    } else {
        c
    }
}

pub(crate) unsafe extern "win64" fn towlower(c: u16) -> u16 {
    fold_u16(c)
}

pub(crate) unsafe extern "win64" fn towupper(c: u16) -> u16 {
    if (b'a' as u16..=b'z' as u16).contains(&c) {
        c - 32
    } else {
        c
    }
}

pub(crate) unsafe extern "win64" fn isdigit(c: c_int) -> c_int {
    c_int::from((b'0' as c_int..=b'9' as c_int).contains(&c))
}

pub(crate) unsafe extern "win64" fn isspace(c: c_int) -> c_int {
    c_int::from(matches!(c, 0x20 | 0x09..=0x0d))
}

pub(crate) unsafe extern "win64" fn isalpha(c: c_int) -> c_int {
    c_int::from(
        (b'A' as c_int..=b'Z' as c_int).contains(&c)
            || (b'a' as c_int..=b'z' as c_int).contains(&c),
    )
}

pub(crate) unsafe extern "win64" fn isalnum(c: c_int) -> c_int {
    c_int::from(unsafe { isalpha(c) != 0 || isdigit(c) != 0 })
}

pub(crate) unsafe extern "win64" fn isxdigit(c: c_int) -> c_int {
    c_int::from(
        (b'0' as c_int..=b'9' as c_int).contains(&c)
            || (b'A' as c_int..=b'F' as c_int).contains(&c)
            || (b'a' as c_int..=b'f' as c_int).contains(&c),
    )
}

pub(crate) unsafe extern "win64" fn isprint(c: c_int) -> c_int {
    c_int::from((0x20..=0x7e).contains(&c))
}

pub(crate) unsafe extern "win64" fn isupper(c: c_int) -> c_int {
    c_int::from((b'A' as c_int..=b'Z' as c_int).contains(&c))
}

pub(crate) unsafe extern "win64" fn islower(c: c_int) -> c_int {
    c_int::from((b'a' as c_int..=b'z' as c_int).contains(&c))
}

pub(crate) unsafe extern "win64" fn qsort(
    base: *mut c_void,
    num: usize,
    size: usize,
    compar: unsafe extern "win64" fn(*const c_void, *const c_void) -> c_int,
) {
    if base.is_null() || num <= 1 || size == 0 {
        return;
    }
    let bytes = base.cast::<u8>();
    if num > isize::MAX as usize / (2 * size_of::<usize>())
        || num.checked_mul(size).is_none_or(|len| len > isize::MAX as usize)
    {
        return;
    }
    thread_local! {
        static SORT_SPACE: Cell<(Vec<usize>, Vec<u8>)> = const { Cell::new((Vec::new(), Vec::new())) };
    }
    let (mut work, mut sorted) = SORT_SPACE.try_with(Cell::take).unwrap_or_default();
    if work.len() < 2 * num {
        work.resize(2 * num, 0);
    }
    let (mut indices, mut scratch) = work[..2 * num].split_at_mut(num);
    for (i, slot) in indices.iter_mut().enumerate() {
        *slot = i;
    }
    // It keeps equal items in place, which the title's ranked streaming list relies on once replaced.
    // A merge sort of our own, not `sort_by`: Rust's sort panics on a comparator that is not a total order,
    // which a title's may not be (a float compare meeting a NaN), and the panic would end the process.
    // MSVC's qsort returns some order for any comparator; so does this.
    // SAFETY: `ia, ib < num`, each element is `size` bytes inside `base`.
    let less_or_equal = |ia: usize, ib: usize| unsafe { compar(bytes.add(ia * size).cast(), bytes.add(ib * size).cast()) } <= 0;
    let mut width = 1;
    while width < num {
        for lo in (0..num).step_by(2 * width) {
            let mid = (lo + width).min(num);
            let hi = (lo + 2 * width).min(num);
            let (mut i, mut j) = (lo, mid);
            for slot in &mut scratch[lo..hi] {
                let take_left = j >= hi || (i < mid && less_or_equal(indices[i], indices[j]));
                if take_left {
                    *slot = indices[i];
                    i += 1;
                } else {
                    *slot = indices[j];
                    j += 1;
                }
            }
        }
        std::mem::swap(&mut indices, &mut scratch);
        width *= 2;
    }
    let len = num * size;
    sorted.reserve(len);
    let dst = sorted.as_mut_ptr();
    for (i, &src) in indices.iter().enumerate() {
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.add(src * size), dst.add(i * size), size);
        }
    }
    unsafe {
        std::ptr::copy_nonoverlapping(dst, bytes, len);
    }
    if work.capacity() * size_of::<usize>() + sorted.capacity() <= 65536 {
        let _ = SORT_SPACE.try_with(|space| space.set((work, sorted)));
    }
}

pub(crate) unsafe extern "win64" fn bsearch(
    key: *const c_void,
    base: *const c_void,
    num: usize,
    size: usize,
    compar: unsafe extern "win64" fn(*const c_void, *const c_void) -> c_int,
) -> *mut c_void {
    if base.is_null() || num == 0 || size == 0 {
        return null_mut();
    }
    let bytes = base.cast::<u8>();
    let (mut lo, mut hi) = (0usize, num);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        // SAFETY: `mid < num`.
        let elem = unsafe { bytes.add(mid * size) };
        // SAFETY: caller's comparator.
        let cmp = unsafe { compar(key, elem.cast()) };
        if cmp < 0 {
            hi = mid;
        } else if cmp > 0 {
            lo = mid + 1;
        } else {
            return elem.cast_mut().cast();
        }
    }
    null_mut()
}

macro_rules! float_pairs {
    ($(fn $double:ident, $float:ident($($arg:ident: $ty:ty),*) -> $ret:ty = $body:expr;)+) => {
        mod double {
            use super::*;
            type F = f64;
            $(
                pub(crate) unsafe extern "win64" fn $double($($arg: $ty),*) -> $ret {
                    $body
                }
            )+
        }
        mod float {
            use super::*;
            type F = f32;
            $(
                pub(crate) unsafe extern "win64" fn $float($($arg: $ty),*) -> $ret {
                    $body
                }
            )+
        }
        pub(crate) use {double::*, float::*};
    };
}

float_pairs! {
    fn sin, sinf(x: F) -> F = x.sin();
    fn cos, cosf(x: F) -> F = x.cos();
    fn tan, tanf(x: F) -> F = x.tan();
    fn asin, asinf(x: F) -> F = x.asin();
    fn acos, acosf(x: F) -> F = x.acos();
    fn atan, atanf(x: F) -> F = x.atan();
    fn sinh, sinhf(x: F) -> F = x.sinh();
    fn cosh, coshf(x: F) -> F = x.cosh();
    fn tanh, tanhf(x: F) -> F = x.tanh();
    fn exp, expf(x: F) -> F = x.exp();
    fn exp2, exp2f(x: F) -> F = x.exp2();
    fn log, logf(x: F) -> F = x.ln();
    fn log2, log2f(x: F) -> F = x.log2();
    fn log10, log10f(x: F) -> F = x.log10();
    fn sqrt, sqrtf(x: F) -> F = x.sqrt();
    fn cbrt, cbrtf(x: F) -> F = x.cbrt();
    fn ceil, ceilf(x: F) -> F = x.ceil();
    fn floor, floorf(x: F) -> F = x.floor();
    fn trunc, truncf(x: F) -> F = x.trunc();
    fn round, roundf(x: F) -> F = x.round();
    fn fabs, fabsf(x: F) -> F = x.abs();
    fn atan2, atan2f(y: F, x: F) -> F = y.atan2(x);
    fn pow, powf(x: F, y: F) -> F = x.powf(y);
    fn fmod, fmodf(x: F, y: F) -> F = x % y;
    fn copysign, copysignf(x: F, y: F) -> F = x.copysign(y);
    fn hypot, hypotf(x: F, y: F) -> F = x.hypot(y);
    fn fma, fmaf(a: F, b: F, c: F) -> F = a.mul_add(b, c);
    fn _isnan, _isnanf(x: F) -> c_int = c_int::from(x.is_nan());
    fn _finite, _finitef(x: F) -> c_int = c_int::from(x.is_finite());
    fn _dsign, _fdsign(x: F) -> c_int = c_int::from(x.is_sign_negative());
    fn _dclass, _fdclass(x: F) -> i16 = float_class(x.classify());
}

fn float_class(class: std::num::FpCategory) -> i16 {
    // MSVC FP_* constants: FP_INFINITE=1, FP_NAN=2, FP_NORMAL=-1, FP_SUBNORMAL=-2, FP_ZERO=0
    match class {
        std::num::FpCategory::Nan => 2,
        std::num::FpCategory::Infinite => 1,
        std::num::FpCategory::Zero => 0,
        std::num::FpCategory::Subnormal => -2,
        std::num::FpCategory::Normal => -1,
    }
}

#[repr(C)]
pub struct _onexit_table_t {
    pub _first: *mut usize,
    pub _last: *mut usize,
    pub _end: *mut usize,
}

unsafe fn run_table<F: Copy>(
    first: *const Option<F>,
    last: *const Option<F>,
    call: impl Fn(F) -> c_int,
) -> c_int {
    if first.is_null() || last.is_null() {
        return 0;
    }
    let mut cur = first;
    while cur < last {
        // SAFETY: `cur` is inside `[first, last)`.
        if let Some(f) = unsafe { *cur } {
            let rc = call(f);
            if rc != 0 {
                return rc;
            }
        }
        // SAFETY: advancing within `[first, last)`.
        cur = unsafe { cur.add(1) };
    }
    0
}

pub(crate) unsafe extern "win64" fn _initterm(
    first: *const Option<unsafe extern "win64" fn()>,
    last: *const Option<unsafe extern "win64" fn()>,
) {
    unsafe {
        run_table(first, last, |f| {
            f();
            0
        })
    };
}

pub(crate) unsafe extern "win64" fn _initterm_e(
    first: *const Option<unsafe extern "win64" fn() -> c_int>,
    last: *const Option<unsafe extern "win64" fn() -> c_int>,
) -> c_int {
    unsafe { run_table(first, last, |f| f()) }
}

pub(crate) unsafe extern "win64" fn _initialize_onexit_table(table: *mut _onexit_table_t) -> c_int {
    if table.is_null() {
        return -1;
    }
    // SAFETY: caller passes a valid table pointer.
    unsafe {
        (*table)._first = null_mut();
        (*table)._last = null_mut();
        (*table)._end = null_mut();
    }
    0
}

pub(crate) unsafe extern "win64" fn _register_onexit_function(
    table: *mut _onexit_table_t,
    func: Option<unsafe extern "win64" fn() -> c_int>,
) -> c_int {
    let (Some(func), false) = (func, table.is_null()) else {
        return -1;
    };
    let _held = ONEXIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: the caller's table, laid out as `_initialize_onexit_table` left it.
    unsafe {
        let t = &mut *table;
        let used = if t._first.is_null() { 0 } else { t._last.offset_from(t._first) as usize };
        let room = if t._first.is_null() { 0 } else { t._end.offset_from(t._first) as usize };
        if used == room {
            let grown = (room * 2).max(32);
            let first = libc::realloc(t._first.cast(), grown * size_of::<usize>()).cast::<usize>();
            if first.is_null() {
                return -1;
            }
            t._first = first;
            t._last = first.add(used);
            t._end = first.add(grown);
        }
        t._last.write(func as usize);
        t._last = t._last.add(1);
    }
    0
}

pub(crate) unsafe extern "win64" fn _execute_onexit_table(table: *mut _onexit_table_t) -> c_int {
    if table.is_null() {
        return -1;
    }
    let (first, mut last) = {
        let _held = ONEXIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the caller's table; it is emptied before any function runs, as the CRT does.
        unsafe {
            let t = &mut *table;
            let range = (t._first, t._last);
            t._first = null_mut();
            t._last = null_mut();
            t._end = null_mut();
            range
        }
    };
    while !first.is_null() && last > first {
        // SAFETY: entries `_register_onexit_function` wrote.
        unsafe {
            last = last.sub(1);
            let f: unsafe extern "win64" fn() -> c_int = std::mem::transmute(last.read());
            f();
        }
    }
    // SAFETY: allocated with `realloc` above (or null).
    unsafe { libc::free(first.cast()) };
    0
}

static ONEXIT_LOCK: pengvin_probe::Mutex<()> = pengvin_probe::Mutex::new(());

type ExitList = pengvin_probe::Mutex<Vec<usize>>;

static ATEXIT: ExitList = pengvin_probe::Mutex::new(Vec::new());

static AT_QUICK_EXIT: ExitList = pengvin_probe::Mutex::new(Vec::new());

fn register_exit(list: &ExitList, func: Option<unsafe extern "win64" fn()>) -> c_int {
    let Some(func) = func else {
        return -1;
    };
    crate::locked(list).push(func as usize);
    0
}

fn run_exits(list: &ExitList) {
    loop {
        let Some(f) = crate::locked(list).pop() else {
            return;
        };
        // SAFETY: a function `_crt_atexit` or `_crt_at_quick_exit` was given.
        unsafe {
            let f: unsafe extern "win64" fn() = std::mem::transmute(f);
            f();
        }
    }
}

pub(crate) unsafe extern "win64" fn _crt_atexit(func: Option<unsafe extern "win64" fn()>) -> c_int {
    register_exit(&ATEXIT, func)
}

pub(crate) unsafe extern "win64" fn _crt_at_quick_exit(
    func: Option<unsafe extern "win64" fn()>,
) -> c_int {
    register_exit(&AT_QUICK_EXIT, func)
}

pub(crate) unsafe extern "win64" fn quick_exit(code: c_int) -> ! {
    run_exits(&AT_QUICK_EXIT);
    pengvin_linux::sys::exit_now(code)
}

static THREAD_EXIT_CALLBACK: AtomicUsize = AtomicUsize::new(0);

pub(crate) unsafe extern "win64" fn _register_thread_local_exe_atexit_callback(callback: usize) {
    THREAD_EXIT_CALLBACK.store(callback, Ordering::Release);
}

pub fn thread_local_exit_callback() -> Option<usize> {
    Some(THREAD_EXIT_CALLBACK.load(Ordering::Acquire)).filter(|&f| f != 0)
}

struct CommandLine {
    narrow: CString,
    wide: Vec<u16>,
    narrow_ptr: AtomicUsize,
    wide_ptr: AtomicUsize,
}

static COMMAND_LINE: OnceLock<CommandLine> = OnceLock::new();

pub fn set_command_line(line: &str) {
    let narrow = CString::new(line.replace('\0', " ")).unwrap_or_default();
    let wide: Vec<u16> = line.encode_utf16().chain([0]).collect();
    let cmd = COMMAND_LINE.get_or_init(|| CommandLine {
        narrow,
        wide,
        narrow_ptr: AtomicUsize::new(0),
        wide_ptr: AtomicUsize::new(0),
    });
    cmd.narrow_ptr.store(cmd.narrow.as_ptr() as usize, Ordering::Release);
    cmd.wide_ptr.store(cmd.wide.as_ptr() as usize, Ordering::Release);
}

fn command_line() -> &'static CommandLine {
    if COMMAND_LINE.get().is_none() {
        set_command_line("");
    }
    COMMAND_LINE.get().expect("set above")
}

pub(crate) unsafe extern "win64" fn _get_narrow_winmain_command_line() -> *const c_char {
    let line = command_line().narrow.as_bytes_with_nul();
    let mut at = 0;
    let mut quoted = false;
    while at < line.len() - 1 && (quoted || line[at] > b' ') {
        if line[at] == b'"' {
            quoted = !quoted;
        }
        at += 1;
    }
    while at < line.len() - 1 && line[at] <= b' ' {
        at += 1;
    }
    // SAFETY: `at` is inside the NUL-terminated command line.
    unsafe { command_line().narrow.as_ptr().add(at) }
}

pub(crate) unsafe extern "win64" fn GetCommandLineA() -> *const c_char {
    command_line().narrow.as_ptr()
}

pub(crate) unsafe extern "win64" fn GetCommandLineW() -> *const u16 {
    command_line().wide.as_ptr()
}

pub(crate) unsafe extern "win64" fn __p__acmdln() -> *mut usize {
    command_line().narrow_ptr.as_ptr()
}

pub(crate) unsafe extern "win64" fn __p__wcmdln() -> *mut usize {
    command_line().wide_ptr.as_ptr()
}

pub(crate) unsafe extern "win64" fn _configure_narrow_argv(_mode: c_int) -> c_int {
    0
}

pub(crate) unsafe extern "win64" fn _initialize_narrow_environment() -> c_int {
    0
}

pub(crate) unsafe extern "win64" fn _c_exit() {}

pub(crate) unsafe extern "win64" fn _cexit() {
    run_exits(&ATEXIT);
}

pub(crate) unsafe extern "win64" fn exit(code: c_int) -> ! {
    run_exits(&ATEXIT);
    std::process::exit(code)
}

pub(crate) unsafe extern "win64" fn _exit(code: c_int) -> ! {
    pengvin_linux::sys::exit_now(code)
}

pub(crate) unsafe extern "win64" fn abort() -> ! {
    pengvin_linux::sys::abort_now()
}

/// # Safety
/// `expr` and `file` are null or NUL-terminated.
unsafe fn assert_message(expr: *const u16, file: *const u16, line: c_uint) -> String {
    // SAFETY: the caller's contract.
    let [expr, file] = [expr, file].map(|text| {
        unsafe { crate::fs::wide_to_string(text) }.unwrap_or_else(|| "(null)".to_owned())
    });
    format!("Assertion failed: {expr}, file {file}, line {line}\n\n")
}

pub(crate) unsafe extern "win64" fn _wassert(expr: *const u16, file: *const u16, line: c_uint) -> ! {
    // SAFETY: the title's wide strings.
    let text = unsafe { assert_message(expr, file, line) };
    let _ = std::io::Write::write_all(&mut std::io::stderr(), text.as_bytes());
    // SAFETY: the CRT aborts after the report.
    unsafe { abort() }
}

pub(crate) unsafe extern "win64" fn _invoke_watson(
    _expr: *const u16,
    _func: *const u16,
    _file: *const u16,
    _line: c_uint,
    _reserved: usize,
) -> ! {
    let _ = std::io::Write::write_all(
        &mut std::io::stderr(),
        b"[crt] _invoke_watson: an invalid parameter ended the process (fast fail)\n",
    );
    pengvin_linux::sys::abort_now()
}

type InvalidParameterHandler =
    unsafe extern "win64" fn(*const u16, *const u16, *const u16, c_uint, usize);

static INVALID_PARAMETER_HANDLER: AtomicUsize = AtomicUsize::new(0);

pub(crate) unsafe extern "win64" fn _set_invalid_parameter_handler(handler: usize) -> usize {
    INVALID_PARAMETER_HANDLER.swap(handler, Ordering::AcqRel)
}

pub(crate) unsafe extern "win64" fn _get_invalid_parameter_handler() -> usize {
    INVALID_PARAMETER_HANDLER.load(Ordering::Acquire)
}

pub(crate) unsafe extern "win64" fn _invalid_parameter_noinfo() {
    match INVALID_PARAMETER_HANDLER.load(Ordering::Acquire) {
        0 => {
            let _ = std::io::Write::write_all(
                &mut std::io::stderr(),
                b"[crt] an invalid parameter reached the CRT and the title set no handler - aborting\n",
            );
            pengvin_linux::sys::abort_now()
        }
        // SAFETY: the handler the title registered.
        h => unsafe {
            let h: InvalidParameterHandler = std::mem::transmute(h);
            h(null(), null(), null(), 0, 0);
        },
    }
}

pub(crate) fn invalid_parameter() {
    unsafe { _invalid_parameter_noinfo() };
}

pub(crate) fn refuse<T>(host_errno: c_int, answer: T) -> T {
    set_host_errno(host_errno);
    invalid_parameter();
    answer
}

pub(crate) unsafe extern "win64" fn _invalid_parameter_noinfo_noreturn() -> ! {
    invalid_parameter();
    pengvin_linux::sys::abort_now()
}

pub(crate) unsafe extern "win64" fn _set_app_type(_kind: c_int) {}

static NEW_MODE: AtomicUsize = AtomicUsize::new(0);

pub(crate) unsafe extern "win64" fn _set_new_mode(mode: c_int) -> c_int {
    NEW_MODE.swap(mode as usize, Ordering::Relaxed) as c_int
}

pub(crate) unsafe extern "win64" fn _get_errno(out: *mut c_int) -> c_int {
    if out.is_null() {
        return libc::EINVAL;
    }
    // SAFETY: caller's writable pointer.
    unsafe { *out = errno() };
    0
}

pub(crate) unsafe extern "win64" fn _set_errno(value: c_int) -> c_int {
    CRT_ERRNO.with(|e| e.set(value));
    0
}

pub(crate) unsafe extern "win64" fn _seh_filter_exe(_code: u32, _info: *mut c_void) -> c_int {
    const EXCEPTION_CONTINUE_SEARCH: c_int = 0;
    EXCEPTION_CONTINUE_SEARCH
}

pub(crate) unsafe extern "win64" fn setlocale(_cat: c_int, locale: *const c_char) -> *const c_char {
    if locale.is_null() {
        return c"C".as_ptr();
    }
    // SAFETY: the caller's NUL-terminated name.
    match unsafe { CStr::from_ptr(locale) }.to_bytes() {
        b"" | b"C" => c"C".as_ptr(),
        _ => null(),
    }
}

pub(crate) unsafe extern "win64" fn _time64(out: *mut i64) -> i64 {
    // SAFETY: standard POSIX `time(NULL)`.
    let now = unsafe { libc::time(null_mut()) } as i64;
    if !out.is_null() {
        // SAFETY: caller's writable pointer.
        unsafe { *out = now };
    }
    now
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct WinTm {
    pub tm_sec: c_int,
    pub tm_min: c_int,
    pub tm_hour: c_int,
    pub tm_mday: c_int,
    pub tm_mon: c_int,
    pub tm_year: c_int,
    pub tm_wday: c_int,
    pub tm_yday: c_int,
    pub tm_isdst: c_int,
}

impl WinTm {
    pub const ZERO: Self = Self {
        tm_sec: 0,
        tm_min: 0,
        tm_hour: 0,
        tm_mday: 0,
        tm_mon: 0,
        tm_year: 0,
        tm_wday: 0,
        tm_yday: 0,
        tm_isdst: 0,
    };

    pub(crate) fn from_host(t: &libc::tm) -> Self {
        Self {
            tm_sec: t.tm_sec,
            tm_min: t.tm_min,
            tm_hour: t.tm_hour,
            tm_mday: t.tm_mday,
            tm_mon: t.tm_mon,
            tm_year: t.tm_year,
            tm_wday: t.tm_wday,
            tm_yday: t.tm_yday,
            tm_isdst: t.tm_isdst,
        }
    }

    pub(crate) fn host(&self) -> libc::tm {
        // SAFETY: a zeroed `tm`, its fields set below.
        let mut t: libc::tm = unsafe { std::mem::zeroed() };
        t.tm_sec = self.tm_sec;
        t.tm_min = self.tm_min;
        t.tm_hour = self.tm_hour;
        t.tm_mday = self.tm_mday;
        t.tm_mon = self.tm_mon;
        t.tm_year = self.tm_year;
        t.tm_wday = self.tm_wday;
        t.tm_yday = self.tm_yday;
        t.tm_isdst = self.tm_isdst;
        t
    }
}

pub(crate) type BrokenDown =
    unsafe extern "C" fn(*const libc::time_t, *mut libc::tm) -> *mut libc::tm;

pub(crate) unsafe fn broken_down(timer: *const i64, convert: BrokenDown) -> Option<WinTm> {
    let t = unsafe { *timer } as libc::time_t;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    (!unsafe { convert(&t, &mut tm) }.is_null()).then(|| WinTm::from_host(&tm))
}

unsafe fn time_s(out: *mut WinTm, timer: *const i64, convert: BrokenDown) -> c_int {
    if out.is_null() || timer.is_null() {
        return libc::EINVAL;
    }
    match unsafe { broken_down(timer, convert) } {
        Some(tm) => {
            unsafe { *out = tm };
            0
        }
        None => libc::EINVAL,
    }
}

pub(crate) unsafe extern "win64" fn _gmtime64_s(out: *mut WinTm, timer: *const i64) -> c_int {
    unsafe { time_s(out, timer, libc::gmtime_r) }
}

pub(crate) unsafe extern "win64" fn _localtime64_s(out: *mut WinTm, timer: *const i64) -> c_int {
    unsafe { time_s(out, timer, libc::localtime_r) }
}

static PROCESS_START: LazyLock<Instant> = LazyLock::new(Instant::now);

pub(crate) unsafe extern "win64" fn clock() -> i32 {
    // Windows CLOCKS_PER_SEC is 1000.
    PROCESS_START.elapsed().as_millis() as i32
}

pub(crate) unsafe extern "win64" fn srand(seed: c_uint) {
    RAND_SEED.with(|s| s.set(seed));
}

pub(crate) unsafe extern "win64" fn rand() -> c_int {
    RAND_SEED.with(|s| {
        let next = s.get().wrapping_mul(214_013).wrapping_add(2_531_011);
        s.set(next);
        ((next >> 16) & 0x7fff) as c_int
    })
}

pub(crate) unsafe extern "win64" fn rand_s(out: *mut c_uint) -> c_int {
    if out.is_null() {
        return libc::EINVAL;
    }
    let mut val = 0u32;
    // SAFETY: 4-byte stack buffer passed to Linux `getrandom`.
    let n = unsafe { libc::getrandom((&raw mut val).cast(), 4, 0) };
    if n != 4 {
        return libc::EIO;
    }
    // SAFETY: caller's writable pointer.
    unsafe { *out = val };
    0
}

/// `msvcp140*`, `vcruntime140*` and `concrt140` are the title's own DLLs; nothing here answers them.
pub fn resolve(_dll: &str, name: &str) -> Option<usize> {
    resolve_exports! { name;
        _errno, __doserrno,
        malloc, calloc, realloc, _recalloc, free, _msize,
        _aligned_malloc, _aligned_free, _aligned_msize, _aligned_realloc,
        memset, memcmp,
        strchr, strrchr, strstr, strlen, strcpy, strncpy, strcat, strncat, strcmp, strncmp,
        _stricmp, _strnicmp, strcpy_s, strncpy_s, strcat_s,
        wcslen, wcsnlen, wcscpy, wcsncpy, wcscat, wcsncmp, _wcsnicmp, wcscpy_s,
        wcsncpy_s, wcscat_s,
        strtol, strtoul, strtod, strtof, atof,
        wcstol, wcstoul, wcstombs, wcstombs_s,
        tolower, toupper, towlower, towupper,
        isdigit, isspace, isalpha, isalnum, isxdigit, isprint, isupper, islower,
        qsort, bsearch,
        sin, cos, tan, asin, acos, atan, atan2,
        sinh, cosh, tanh,
        exp, exp2, log, log2, log10, pow, sqrt, cbrt,
        ceil, floor, trunc, round, fmod, fabs, copysign, hypot, fma, ldexp,
        sinf, cosf, tanf, asinf, acosf, atanf, atan2f,
        sinhf, coshf, tanhf,
        expf, exp2f, logf, log2f, log10f, powf, sqrtf, cbrtf,
        ceilf, floorf, truncf, roundf, fmodf, fabsf, copysignf, fmaf, ldexpf,
        _isnan, _isnanf, _finite, _finitef, _dsign, _fdsign, _dclass, _fdclass,
        _initterm, _initterm_e, _initialize_onexit_table, _register_onexit_function,
        _execute_onexit_table, _crt_atexit, _crt_at_quick_exit, quick_exit,
        _register_thread_local_exe_atexit_callback, _get_narrow_winmain_command_line, __p__acmdln,
        GetCommandLineA, GetCommandLineW, __p__wcmdln,
        _set_invalid_parameter_handler, _get_invalid_parameter_handler, _set_app_type, _set_new_mode,
        _get_errno, _set_errno,
        _c_exit, _cexit, exit, _exit,
        _wassert, _invoke_watson, strerror, _invalid_parameter_noinfo,
        _invalid_parameter_noinfo_noreturn,
        setlocale, clock, srand, rand, rand_s;
        "memcpy_s" | "memmove_s" => memcpy_s as *const () as usize,
        "memcpy" | "memmove" => memmove as *const () as usize,
        "strnlen" | "__strncnt" => strnlen as *const () as usize,
        "wcscmp" | "wcscoll" => wcscmp as *const () as usize,
        "_wcsicmp" | "_wcsicoll" => _wcsicmp as *const () as usize,
        "atoi" | "atol" => atoi as *const () as usize,
        "strtoll" | "_strtoi64" => strtoll as *const () as usize,
        "strtoull" | "_strtoui64" => strtoull as *const () as usize,
        "atoll" | "_atoi64" => atoll as *const () as usize,
        "_wtoi" | "_wtol" => _wtoi as *const () as usize,
        "_wtoll" | "_wtoi64" => _wtoll as *const () as usize,
        "wcstoll" | "_wcstoi64" => wcstoll as *const () as usize,
        "wcstoull" | "_wcstoui64" => wcstoull as *const () as usize,
        "hypotf" | "_hypotf" => hypotf as *const () as usize,
        // MSVC's `long double` is `double`.
        "_ldsign" => _dsign as *const () as usize,
        // MSVC's `long double` is `double`.
        "_ldclass" => _dclass as *const () as usize,
        "time" | "_time64" => _time64 as *const () as usize,
        "gmtime_s" | "_gmtime64_s" => _gmtime64_s as *const () as usize,
        "localtime_s" | "_localtime64_s" => _localtime64_s as *const () as usize,
        "_configure_narrow_argv" | "_configure_wide_argv" => {
            _configure_narrow_argv as *const () as usize
        }
        "_initialize_narrow_environment" | "_initialize_wide_environment" => {
            _initialize_narrow_environment as *const () as usize
        }
        "abort" | "terminate" => abort as *const () as usize,
        "_seh_filter_exe" | "_seh_filter_dll" => _seh_filter_exe as *const () as usize,
        _ => return crate::printf::resolve(_dll, name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qsort_takes_a_comparator_that_is_not_a_total_order() {
        use std::sync::atomic::{AtomicU32, Ordering};
        static CALLS: AtomicU32 = AtomicU32::new(0);
        unsafe extern "win64" fn inconsistent(_: *const c_void, _: *const c_void) -> c_int {
            (CALLS.fetch_add(1, Ordering::Relaxed) % 3) as c_int - 1
        }
        unsafe extern "win64" fn by_value(a: *const c_void, b: *const c_void) -> c_int {
            let (a, b) = unsafe { (*a.cast::<u32>(), *b.cast::<u32>()) };
            a.cmp(&b) as c_int
        }
        for n in [2usize, 7, 20, 33, 64, 500] {
            let mut v: Vec<u32> = (0..n as u32).map(|i| i.wrapping_mul(2_654_435_761) % 97).collect();
            let mut want = v.clone();
            want.sort();
            unsafe { qsort(v.as_mut_ptr().cast(), n, 4, inconsistent) };
            let mut got = v.clone();
            got.sort();
            assert_eq!(got, want, "a permutation of what was given (n={n})");
            unsafe { qsort(v.as_mut_ptr().cast(), n, 4, by_value) };
            assert_eq!(v, want, "a total order still sorts (n={n})");
        }
    }

    #[test]
    #[ignore = "kernel: needs the de_AT.UTF-8 locale installed on the host"]
    fn numbers_and_dates_are_the_c_locales_whatever_the_hosts() {
        // SAFETY: a locale object made, used by this thread only, and freed.
        unsafe {
            let german = libc::newlocale(libc::LC_ALL_MASK, c"de_AT.UTF-8".as_ptr(), null_mut());
            assert!(!german.is_null(), "no de_AT.UTF-8 locale");
            struct Restore(libc::locale_t, libc::locale_t);
            impl Drop for Restore {
                fn drop(&mut self) {
                    // SAFETY: puts this thread's locale back before freeing the one it replaced.
                    unsafe {
                        libc::uselocale(self.0);
                        libc::freelocale(self.1);
                    }
                }
            }
            let _restore = Restore(libc::uselocale(german), german);
            assert_eq!(libc::strtod(c"0.5".as_ptr(), null_mut()), 0.0);

            assert_eq!(strtod(c"0.5".as_ptr(), null_mut()), 0.5);
            assert_eq!(strtof(c"0.25".as_ptr(), null_mut()), 0.25);
            type Common<B> = unsafe extern "win64" fn(
                u64,
                B,
                usize,
                *const c_char,
                *mut c_void,
                *const u64,
            ) -> c_int;
            let vsprintf: Common<*mut c_char> =
                std::mem::transmute(resolve("ucrtbase.dll", "__stdio_common_vsprintf").unwrap());
            let vsscanf: Common<*const c_char> =
                std::mem::transmute(resolve("ucrtbase.dll", "__stdio_common_vsscanf").unwrap());
            let mut buf = [0 as c_char; 32];
            let args = [2.5f64.to_bits()];
            let n = vsprintf(
                0,
                buf.as_mut_ptr(),
                buf.len(),
                c"%.2f".as_ptr(),
                null_mut(),
                args.as_ptr(),
            );
            assert_eq!(CStr::from_ptr(buf.as_ptr()).to_bytes(), b"2.50", "{n}");
            let mut v = 0f64;
            let out = [(&raw mut v) as u64];
            let read = vsscanf(
                0,
                c"1.75".as_ptr(),
                usize::MAX,
                c"%lf".as_ptr(),
                null_mut(),
                out.as_ptr(),
            );
            assert_eq!((read, v), (1, 1.75));
            let tm = WinTm {
                tm_sec: 0,
                tm_min: 0,
                tm_hour: 0,
                tm_mday: 1,
                tm_mon: 0,
                tm_year: 124,
                tm_wday: 1,
                tm_yday: 0,
                tm_isdst: 0,
            };
            let n = crate::ucrt::win_strftime(buf.as_mut_ptr(), buf.len(), c"%a %b".as_ptr(), &tm);
            assert_eq!(CStr::from_ptr(buf.as_ptr()).to_bytes(), b"Mon Jan", "{n}");
        }
    }
}

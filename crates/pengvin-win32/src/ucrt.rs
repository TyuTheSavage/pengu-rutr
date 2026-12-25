#![allow(non_snake_case, non_camel_case_types)]

use std::cell::Cell;
use std::ffi::{CStr, c_char, c_double, c_float, c_int, c_long, c_uint, c_void};
use std::ptr::{null, null_mut};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::crt::{WinTm, invalid_parameter, refuse};

unsafe extern "C" {
    fn lroundf(x: c_float) -> c_long;
    fn timegm(tm: *mut libc::tm) -> libc::time_t;
}

crate::crt::host_calls! {
    erff(x: c_float) -> c_float;
    expm1(x: c_double) -> c_double;
    frexp(x: c_double, e: *mut c_int) -> c_double;
    log1p(x: c_double) -> c_double;
    modf(x: c_double, i: *mut c_double) -> c_double;
    modff(x: c_float, i: *mut c_float) -> c_float;
    nextafterf(x: c_float, y: c_float) -> c_float;
    remainderf(x: c_float, y: c_float) -> c_float;
    strcspn(s: *const c_char, reject: *const c_char) -> usize;
    strpbrk(s: *const c_char, accept: *const c_char) -> *mut c_char;
}

/// `lroundf`: MSVC's `long` is 32 bits; out of its range the result is unspecified, as in C.
pub(crate) unsafe extern "win64" fn win_lroundf(x: c_float) -> c_int {
    // SAFETY: scalar libm call on by-value float arguments; no pointer preconditions.
    unsafe { lroundf(x) as c_int }
}

/// `nexttowardf`: MSVC's `long double` is a `double`.
pub(crate) unsafe extern "win64" fn nexttowardf(x: c_float, y: c_double) -> c_float {
    if y.is_nan() || x.is_nan() {
        return x + y as f32;
    }
    if f64::from(x) == y {
        return y as f32;
    }
    let toward = if y > f64::from(x) { f32::INFINITY } else { f32::NEG_INFINITY };
    // SAFETY: scalar libm call on by-value float arguments; no pointer preconditions.
    unsafe { host::nextafterf(x, toward) }
}

pub(crate) unsafe extern "win64" fn _dtest(x: *const c_double) -> i16 {
    // SAFETY: the caller's double.
    unsafe { crate::crt::_dclass(*x) }
}

pub(crate) unsafe extern "win64" fn _fdtest(x: *const c_float) -> i16 {
    // SAFETY: the caller's float.
    unsafe { crate::crt::_fdclass(*x) }
}

/// `__setusermatherr`: the handler `_matherr` would call. glibc's math reports errors through
/// `errno` and floating-point flags, never through such a handler, so none is called.
pub(crate) unsafe extern "win64" fn __setusermatherr(_handler: usize) {}

pub(crate) unsafe extern "win64" fn _itoa(value: c_int, buf: *mut c_char, radix: c_int) -> *mut c_char {
    if buf.is_null() || !(2..=36).contains(&radix) {
        invalid_parameter();
        return buf;
    }
    let negative = radix == 10 && value < 0;
    let mut n = if negative { (value as i64).unsigned_abs() } else { u64::from(value as u32) };
    let mut digits = Vec::new();
    loop {
        let d = (n % radix as u64) as u8;
        digits.push(if d < 10 { b'0' + d } else { b'a' + d - 10 });
        n /= radix as u64;
        if n == 0 {
            break;
        }
    }
    if negative {
        digits.push(b'-');
    }
    digits.reverse();
    // SAFETY: the caller's buffer holds the digits and the NUL (33 bytes for base 2).
    unsafe {
        std::ptr::copy_nonoverlapping(digits.as_ptr(), buf.cast::<u8>(), digits.len());
        buf.add(digits.len()).write(0);
    }
    buf
}

thread_local! {
    static STRTOK: Cell<*mut c_char> = const { Cell::new(null_mut()) };
}

pub(crate) unsafe extern "win64" fn strtok(s: *mut c_char, delim: *const c_char) -> *mut c_char {
    STRTOK.with(|ctx| {
        let mut at = ctx.get();
        // SAFETY: as `strtok_s`, with this thread's context.
        let out = unsafe { strtok_s(s, delim, &mut at) };
        ctx.set(at);
        out
    })
}

text_pairs! {
    fn strtok_s, wcstok_s(s: *mut T, delim: *const T, context: *mut *mut T) -> *mut T {
        if delim.is_null() || context.is_null() || (s.is_null() && unsafe { (*context).is_null() }) {
            return refuse(libc::EINVAL, null_mut());
        }
        // SAFETY: the caller's NUL-terminated delimiters.
        let delims = unsafe { std::slice::from_raw_parts(delim, crate::fs::text_len(delim)) };
        let end = T::default();
        // SAFETY: the caller's string, or the place the last call left in it, NUL-terminated.
        unsafe {
            let mut at = if s.is_null() { *context } else { s };
            while *at != end && delims.contains(&*at) {
                at = at.add(1);
            }
            if *at == end {
                *context = at;
                return null_mut();
            }
            let token = at;
            while *at != end && !delims.contains(&*at) {
                at = at.add(1);
            }
            if *at != end {
                *at = end;
                at = at.add(1);
            }
            *context = at;
            token
        }
    }

    fn _Getdays, _W_Getdays() -> *mut T {
        malloc_text(&names(&DAYS))
    }

    fn _Getmonths, _W_Getmonths() -> *mut T {
        malloc_text(&names(&MONTHS))
    }
}

pub(crate) unsafe extern "win64" fn _wcsdup(s: *const u16) -> *mut u16 {
    if s.is_null() {
        return null_mut();
    }
    // SAFETY: the caller's NUL-terminated wide string; the copy is ours to `free`.
    unsafe {
        let n = crate::crt::wcslen(s) + 1;
        let p = libc::malloc(n * 2).cast::<u16>();
        if !p.is_null() {
            std::ptr::copy_nonoverlapping(s, p, n);
        }
        p
    }
}

const UPPER: u16 = 0x1;
const LOWER: u16 = 0x2;
const DIGIT: u16 = 0x4;
const SPACE: u16 = 0x8;
const PUNCT: u16 = 0x10;
const CONTROL: u16 = 0x20;
const BLANK: u16 = 0x40;
const HEX: u16 = 0x80;
const ALPHA: u16 = 0x100;

const fn ctype(c: u8) -> u16 {
    let mut f = 0;
    if c.is_ascii_uppercase() {
        f |= UPPER | ALPHA;
    }
    if c.is_ascii_lowercase() {
        f |= LOWER | ALPHA;
    }
    if c.is_ascii_digit() {
        f |= DIGIT;
    }
    if c.is_ascii_hexdigit() {
        f |= HEX;
    }
    if matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        f |= SPACE;
    }
    if c == b' ' || c == b'\t' {
        f |= BLANK;
    }
    if c.is_ascii_punctuation() {
        f |= PUNCT;
    }
    if c < 0x20 || c == 0x7f {
        f |= CONTROL;
    }
    f
}

/// The "C" locale's `_pctype` table: index -1 (EOF) to 255; past 0x7F nothing is classed.
static PCTYPE: [u16; 257] = {
    let mut t = [0u16; 257];
    let mut c = 0;
    while c < 128 {
        t[c + 1] = ctype(c as u8);
        c += 1;
    }
    t
};

pub(crate) unsafe extern "win64" fn __pctype_func() -> *const u16 {
    PCTYPE[1..].as_ptr()
}

fn wide_class(c: u32) -> Option<char> {
    char::from_u32(c & 0xFFFF)
}

pub(crate) unsafe extern "win64" fn iswalnum(c: u32) -> c_int {
    c_int::from(wide_class(c).is_some_and(char::is_alphanumeric))
}

pub(crate) unsafe extern "win64" fn iswdigit(c: u32) -> c_int {
    c_int::from(wide_class(c).is_some_and(|c| c.is_ascii_digit()))
}

pub(crate) unsafe extern "win64" fn iswspace(c: u32) -> c_int {
    c_int::from(wide_class(c).is_some_and(char::is_whitespace))
}

pub(crate) unsafe extern "win64" fn iswxdigit(c: u32) -> c_int {
    c_int::from(wide_class(c).is_some_and(|c| c.is_ascii_hexdigit()))
}

pub(crate) unsafe extern "win64" fn btowc(c: c_int) -> u32 {
    if (0..=0xFF).contains(&c) { c as u32 } else { 0xFFFF }
}

pub(crate) unsafe extern "win64" fn ___mb_cur_max_func() -> c_int {
    1
}

pub(crate) unsafe extern "win64" fn ___lc_codepage_func() -> c_uint {
    0
}

static LOCALE_NAMES: [usize; 6] = [0; 6];

pub(crate) unsafe extern "win64" fn ___lc_locale_name_func() -> *const usize {
    LOCALE_NAMES.as_ptr()
}

thread_local! {
    static THREAD_LOCALE: Cell<c_int> = const { Cell::new(_DISABLE_PER_THREAD_LOCALE) };
}

const _ENABLE_PER_THREAD_LOCALE: c_int = 1;
const _DISABLE_PER_THREAD_LOCALE: c_int = 2;

pub(crate) unsafe extern "win64" fn _configthreadlocale(flag: c_int) -> c_int {
    THREAD_LOCALE.with(|t| {
        let old = t.get();
        match flag {
            0 | -1 => {}
            _ENABLE_PER_THREAD_LOCALE | _DISABLE_PER_THREAD_LOCALE => t.set(flag),
            _ => {
                invalid_parameter();
                return -1;
            }
        }
        old
    })
}

pub(crate) unsafe extern "win64" fn _lock_locales() {}

#[repr(C)]
pub struct Lconv {
    decimal_point: *const c_char,
    thousands_sep: *const c_char,
    grouping: *const c_char,
    int_curr_symbol: *const c_char,
    currency_symbol: *const c_char,
    mon_decimal_point: *const c_char,
    mon_thousands_sep: *const c_char,
    mon_grouping: *const c_char,
    positive_sign: *const c_char,
    negative_sign: *const c_char,
    int_frac_digits: c_char,
    frac_digits: c_char,
    p_cs_precedes: c_char,
    p_sep_by_space: c_char,
    n_cs_precedes: c_char,
    n_sep_by_space: c_char,
    p_sign_posn: c_char,
    n_sign_posn: c_char,
    w_decimal_point: *const u16,
    w_thousands_sep: *const u16,
    w_int_curr_symbol: *const u16,
    w_currency_symbol: *const u16,
    w_mon_decimal_point: *const u16,
    w_mon_thousands_sep: *const u16,
    w_positive_sign: *const u16,
    w_negative_sign: *const u16,
}

struct Sync<T>(T);
// SAFETY: points only at static, never written data.
unsafe impl<T> std::marker::Sync for Sync<T> {}

static W_DOT: [u16; 2] = [b'.' as u16, 0];
static W_EMPTY: [u16; 1] = [0];

static C_LCONV: Sync<Lconv> = Sync(Lconv {
    decimal_point: c".".as_ptr(),
    thousands_sep: c"".as_ptr(),
    grouping: c"".as_ptr(),
    int_curr_symbol: c"".as_ptr(),
    currency_symbol: c"".as_ptr(),
    mon_decimal_point: c"".as_ptr(),
    mon_thousands_sep: c"".as_ptr(),
    mon_grouping: c"".as_ptr(),
    positive_sign: c"".as_ptr(),
    negative_sign: c"".as_ptr(),
    int_frac_digits: 127,
    frac_digits: 127,
    p_cs_precedes: 127,
    p_sep_by_space: 127,
    n_cs_precedes: 127,
    n_sep_by_space: 127,
    p_sign_posn: 127,
    n_sign_posn: 127,
    w_decimal_point: W_DOT.as_ptr(),
    w_thousands_sep: W_EMPTY.as_ptr(),
    w_int_curr_symbol: W_EMPTY.as_ptr(),
    w_currency_symbol: W_EMPTY.as_ptr(),
    w_mon_decimal_point: W_EMPTY.as_ptr(),
    w_mon_thousands_sep: W_EMPTY.as_ptr(),
    w_positive_sign: W_EMPTY.as_ptr(),
    w_negative_sign: W_EMPTY.as_ptr(),
});

pub(crate) unsafe extern "win64" fn localeconv() -> *const Lconv {
    &C_LCONV.0
}

pub(crate) unsafe extern "win64" fn _difftime64(end: i64, start: i64) -> c_double {
    (end - start) as c_double
}

#[repr(C)]
pub struct Timeb64 {
    time: i64,
    millitm: u16,
    timezone: i16,
    dstflag: i16,
}

/// `_timeb`'s `timezone` and `dstflag` for a clock `ahead` seconds ahead of UTC: the zone is its
/// standard time's, in minutes west, and the flag alone tells of the hour summer time adds.
fn zone_and_summer(ahead: i64, summer: bool) -> (i16, i16) {
    let standard = if summer { ahead - 3600 } else { ahead };
    ((-standard / 60) as i16, i16::from(summer))
}

pub(crate) unsafe extern "win64" fn _ftime64(out: *mut Timeb64) {
    if out.is_null() {
        invalid_parameter();
        return;
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    // SAFETY: zeroed `tm` filled by `localtime_r`.
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    let secs = now.as_secs() as libc::time_t;
    unsafe { libc::localtime_r(&secs, &mut tm) };
    let (timezone, dstflag) = zone_and_summer(tm.tm_gmtoff, tm.tm_isdst > 0);
    // SAFETY: the caller's struct.
    unsafe {
        *out = Timeb64 {
            time: now.as_secs() as i64,
            millitm: now.subsec_millis() as u16,
            timezone,
            dstflag,
        };
    }
}

thread_local! {
    static GMTIME: Cell<WinTm> = const { Cell::new(WinTm::ZERO) };
}

pub(crate) unsafe extern "win64" fn _gmtime64(timer: *const i64) -> *mut WinTm {
    if timer.is_null() {
        invalid_parameter();
        return null_mut();
    }
    let Some(tm) = (unsafe { crate::crt::broken_down(timer, libc::gmtime_r) }) else {
        crate::crt::set_host_errno(libc::EINVAL);
        return null_mut();
    };
    GMTIME.with(|g| {
        g.set(tm);
        g.as_ptr()
    })
}

unsafe fn normalized(
    tm: *mut WinTm,
    convert: unsafe extern "C" fn(*mut libc::tm) -> libc::time_t,
) -> i64 {
    if tm.is_null() {
        invalid_parameter();
        return -1;
    }
    // SAFETY: the caller's `tm`.
    let mut t = unsafe { (*tm).host() };
    let r = unsafe { convert(&mut t) };
    if r != -1 {
        // SAFETY: as above.
        unsafe { *tm = WinTm::from_host(&t) };
    }
    r
}

pub(crate) unsafe extern "win64" fn _mktime64(tm: *mut WinTm) -> i64 {
    unsafe { normalized(tm, libc::mktime) }
}

pub(crate) unsafe extern "win64" fn _mkgmtime64(tm: *mut WinTm) -> i64 {
    unsafe { normalized(tm, timegm) }
}

/// The format with MSVC's `#` flag (alternate forms) dropped: glibc's alternate forms differ.
fn c_time_format(format: &[u8]) -> std::ffi::CString {
    let mut out = Vec::with_capacity(format.len());
    let mut i = 0;
    while i < format.len() {
        out.push(format[i]);
        if format[i] == b'%' && format.get(i + 1) == Some(&b'#') {
            i += 1;
        }
        i += 1;
    }
    std::ffi::CString::new(out).unwrap_or_default()
}

pub(crate) unsafe extern "win64" fn win_strftime(
    buf: *mut c_char,
    max: usize,
    format: *const c_char,
    tm: *const WinTm,
) -> usize {
    if buf.is_null() || format.is_null() || tm.is_null() || max == 0 {
        invalid_parameter();
        return 0;
    }
    // SAFETY: the caller's format and `tm`; glibc writes at most `max` bytes.
    unsafe {
        let fmt = c_time_format(CStr::from_ptr(format).to_bytes());
        let t = (*tm).host();
        crate::crt::in_c_locale(|| libc::strftime(buf, max, fmt.as_ptr(), &t))
    }
}

pub(crate) unsafe extern "win64" fn _Wcsftime(
    buf: *mut u16,
    max: usize,
    format: *const u16,
    tm: *const WinTm,
    _time_data: *mut c_void,
) -> usize {
    if buf.is_null() || format.is_null() || tm.is_null() || max == 0 {
        invalid_parameter();
        return 0;
    }
    // SAFETY: the caller's NUL-terminated wide format.
    let wide = unsafe { std::slice::from_raw_parts(format, crate::crt::wcslen(format)) };
    let fmt = c_time_format(String::from_utf16_lossy(wide).as_bytes());
    let mut narrow = vec![0u8; max.saturating_mul(4).max(1)];
    // SAFETY: the caller's `tm`.
    let t = unsafe { (*tm).host() };
    // SAFETY: our buffer of `narrow.len()` bytes.
    let n = crate::crt::in_c_locale(|| unsafe {
        libc::strftime(narrow.as_mut_ptr().cast(), narrow.len(), fmt.as_ptr(), &t)
    });
    let text: Vec<u16> = String::from_utf8_lossy(&narrow[..n]).encode_utf16().collect();
    if text.len() >= max {
        // SAFETY: `max` is at least 1.
        unsafe { buf.write(0) };
        return 0;
    }
    // SAFETY: the caller's buffer of `max` units.
    unsafe {
        std::ptr::copy_nonoverlapping(text.as_ptr(), buf, text.len());
        buf.add(text.len()).write(0);
    }
    text.len()
}

const DAYS: [(&str, &str); 7] = [
    ("Sun", "Sunday"),
    ("Mon", "Monday"),
    ("Tue", "Tuesday"),
    ("Wed", "Wednesday"),
    ("Thu", "Thursday"),
    ("Fri", "Friday"),
    ("Sat", "Saturday"),
];
const MONTHS: [(&str, &str); 12] = [
    ("Jan", "January"),
    ("Feb", "February"),
    ("Mar", "March"),
    ("Apr", "April"),
    ("May", "May"),
    ("Jun", "June"),
    ("Jul", "July"),
    ("Aug", "August"),
    ("Sep", "September"),
    ("Oct", "October"),
    ("Nov", "November"),
    ("Dec", "December"),
];

fn names(list: &[(&str, &str)]) -> String {
    list.iter().map(|(a, f)| format!(":{a}:{f}")).collect()
}

fn malloc_text<T: crate::fs::Text>(s: &str) -> *mut T {
    let units = T::encode(s);
    unsafe {
        let p = libc::malloc((units.len() + 1) * size_of::<T>()).cast::<T>();
        if !p.is_null() {
            std::ptr::copy_nonoverlapping(units.as_ptr(), p, units.len());
            p.add(units.len()).write(T::default());
        }
        p
    }
}

#[repr(C)]
struct LcTimeData {
    wday_abbr: [*const c_char; 7],
    wday: [*const c_char; 7],
    month_abbr: [*const c_char; 12],
    month: [*const c_char; 12],
    ampm: [*const c_char; 2],
    ww_sdatefmt: *const c_char,
    ww_ldatefmt: *const c_char,
    ww_timefmt: *const c_char,
    ww_caltype: c_int,
    /// MSVC's `long`: 32 bits.
    refcount: i32,
    w_wday_abbr: [*const u16; 7],
    w_wday: [*const u16; 7],
    w_month_abbr: [*const u16; 12],
    w_month: [*const u16; 12],
    w_ampm: [*const u16; 2],
    w_ww_sdatefmt: *const u16,
    w_ww_ldatefmt: *const u16,
    w_ww_timefmt: *const u16,
    w_ww_locale_name: *const u16,
}

fn c_time_data() -> &'static LcTimeData {
    struct Held(LcTimeData);
    // SAFETY: points only at leaked strings, never written.
    unsafe impl std::marker::Sync for Held {}
    unsafe impl Send for Held {}
    static DATA: OnceLock<Held> = OnceLock::new();
    let n = |s: &str| std::ffi::CString::new(s).unwrap_or_default().into_raw().cast_const();
    let w = |s: &str| -> *const u16 {
        Box::leak(s.encode_utf16().chain([0]).collect::<Vec<u16>>().into_boxed_slice()).as_ptr()
    };
    &DATA
        .get_or_init(|| {
            Held(LcTimeData {
                wday_abbr: DAYS.map(|d| n(d.0)),
                wday: DAYS.map(|d| n(d.1)),
                month_abbr: MONTHS.map(|m| n(m.0)),
                month: MONTHS.map(|m| n(m.1)),
                ampm: [n("AM"), n("PM")],
                ww_sdatefmt: n("MM/dd/yy"),
                ww_ldatefmt: n("dddd, MMMM dd, yyyy"),
                ww_timefmt: n("HH:mm:ss"),
                ww_caltype: 1,
                refcount: 0,
                w_wday_abbr: DAYS.map(|d| w(d.0)),
                w_wday: DAYS.map(|d| w(d.1)),
                w_month_abbr: MONTHS.map(|m| w(m.0)),
                w_month: MONTHS.map(|m| w(m.1)),
                w_ampm: [w("AM"), w("PM")],
                w_ww_sdatefmt: w("MM/dd/yy"),
                w_ww_ldatefmt: w("dddd, MMMM dd, yyyy"),
                w_ww_timefmt: w("HH:mm:ss"),
                w_ww_locale_name: null(),
            })
        })
        .0
}

pub(crate) unsafe extern "win64" fn _Gettnames() -> *mut c_void {
    let data = c_time_data();
    // SAFETY: a block the caller frees, holding a copy of the table.
    unsafe {
        let p = libc::malloc(size_of::<LcTimeData>()).cast::<LcTimeData>();
        if !p.is_null() {
            std::ptr::copy_nonoverlapping(data, p, 1);
        }
        p.cast()
    }
}

type ThreadStart = unsafe extern "win64" fn(*mut c_void) -> u32;

pub(crate) unsafe extern "win64" fn _beginthreadex(
    security: *mut c_void,
    stack: c_uint,
    start: Option<ThreadStart>,
    arg: *mut c_void,
    flags: c_uint,
    id: *mut c_uint,
) -> usize {
    if start.is_none() {
        return refuse(libc::EINVAL, 0);
    }
    // SAFETY: N04's `CreateThread` with the caller's start routine.
    let h = unsafe {
        crate::thread::CreateThread(security, stack as usize, start, arg, flags, id)
    };
    h as usize
}

pub(crate) unsafe extern "win64" fn _endthreadex(code: c_uint) -> ! {
    crate::thread::ExitThread(code)
}

static NEW_HANDLER: AtomicUsize = AtomicUsize::new(0);

pub(crate) unsafe extern "win64" fn _set_new_handler(handler: usize) -> usize {
    NEW_HANDLER.swap(handler, Ordering::AcqRel)
}

pub(crate) unsafe extern "win64" fn _callnewh(size: usize) -> c_int {
    match NEW_HANDLER.load(Ordering::Acquire) {
        0 => 0,
        // SAFETY: the handler the title set, `int (*)(size_t)`.
        h => unsafe {
            let h: unsafe extern "win64" fn(usize) -> c_int = std::mem::transmute(h);
            c_int::from(h(size) != 0)
        },
    }
}

pub fn resolve(_dll: &str, name: &str) -> Option<usize> {
    resolve_exports! { name;
        erff, expm1, frexp, log1p, modf, modff, nextafterf, nexttowardf, remainderf,
        _dtest, _fdtest, __setusermatherr, _itoa, strcspn, strpbrk, strtok, strtok_s, wcstok_s,
        _wcsdup, __pctype_func, btowc, ___mb_cur_max_func, ___lc_locale_name_func,
        _configthreadlocale, localeconv, iswalnum, iswdigit, iswspace, iswxdigit,
        _difftime64, _ftime64, _gmtime64, _mktime64, _mkgmtime64,
        _Wcsftime, _Getdays, _Getmonths, _W_Getdays, _W_Getmonths,
        _beginthreadex, _endthreadex, _set_new_handler, _callnewh;
        "lroundf" => win_lroundf as *const () as usize,
        "___lc_codepage_func" | "___lc_collate_cp_func" => {
            ___lc_codepage_func as *const () as usize
        }
        "_lock_locales" | "_unlock_locales" => _lock_locales as *const () as usize,
        "strftime" | "_Strftime" => win_strftime as *const () as usize,
        "_Gettnames" | "_W_Gettnames" => _Gettnames as *const () as usize,
        _ => return None,
    }
}

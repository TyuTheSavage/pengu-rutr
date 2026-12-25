
#![allow(non_snake_case)]

use std::borrow::Cow;
use std::ffi::{CStr, c_int, c_void};

use crate::crt::{invalid_parameter, refuse};
use crate::fs::{Text, text_len};

const LEGACY_NULL_TERMINATION: u64 = 1;
const STANDARD_SNPRINTF: u64 = 2;
/// `_CRT_INTERNAL_PRINTF_LEGACY_WIDE_SPECIFIERS`: in the wide functions `%s` and `%c` are wide.
const LEGACY_WIDE_SPECIFIERS: u64 = 4;
const SCANF_SECURE: u64 = 1;
const SCANF_LEGACY_WIDE: u64 = 2;

const TRUNCATE: usize = usize::MAX;

/// The Windows x64 `va_list`: the next 8-byte argument slot.
struct Args(*const u64);

impl Args {
    fn next(&mut self) -> u64 {
        // SAFETY: the caller's `va_list` holds an argument for each conversion of its format.
        unsafe {
            let v = self.0.read_unaligned();
            self.0 = self.0.add(1);
            v
        }
    }

    fn next_f64(&mut self) -> f64 {
        f64::from_bits(self.next())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Length {
    Default,
    Char,
    Short,
    /// MSVC's `long` and `I32`: 32 bits.
    Long32,
    Wide64,
    /// `L` (MSVC's `long double` is a `double`).
    LongDouble,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Chars {
    Narrow,
    Wide,
}

struct Spec {
    flags: String,
    width: Option<i64>,
    precision: Option<i64>,
    length: Length,
    size: Option<Chars>,
    conversion: u32,
}

fn parse(ch: impl Fn(usize) -> u32, mut at: usize, args: &mut Args) -> Option<(Spec, usize)> {
    let mut flags = String::new();
    while let Some(f) = char::from_u32(ch(at)).filter(|c| "-+ #0".contains(*c)) {
        flags.push(f);
        at += 1;
    }
    let number = |at: &mut usize, args: &mut Args| -> Option<i64> {
        if ch(*at) == u32::from(b'*') {
            *at += 1;
            return Some(i64::from(args.next() as i32));
        }
        let start = *at;
        let mut n: i64 = 0;
        while (u32::from(b'0')..=u32::from(b'9')).contains(&ch(*at)) {
            n = n.saturating_mul(10).saturating_add(i64::from(ch(*at) - u32::from(b'0')));
            *at += 1;
        }
        (*at > start).then_some(n)
    };
    let mut width = number(&mut at, args);
    if let Some(w) = width.filter(|w| *w < 0) {
        flags.push('-');
        width = Some(-w);
    }
    let precision = if ch(at) == u32::from(b'.') {
        at += 1;
        Some(number(&mut at, args).unwrap_or(0)).filter(|p| *p >= 0)
    } else {
        None
    };
    let mut length = Length::Default;
    let mut size = None;
    loop {
        let c = ch(at);
        let rest = |s: &str| {
            s.bytes()
                .enumerate()
                .all(|(i, b)| ch(at + i) == u32::from(b))
        };
        if rest("I64") {
            length = Length::Wide64;
            at += 3;
        } else if rest("I32") {
            length = Length::Long32;
            at += 3;
        } else if c == u32::from(b'I') {
            length = Length::Wide64;
            at += 1;
        } else if rest("hh") {
            length = Length::Char;
            at += 2;
        } else if rest("ll") {
            length = Length::Wide64;
            at += 2;
        } else if c == u32::from(b'h') {
            length = Length::Short;
            size = Some(Chars::Narrow);
            at += 1;
        } else if c == u32::from(b'l') || c == u32::from(b'w') {
            length = Length::Long32;
            size = Some(Chars::Wide);
            at += 1;
        } else if c == u32::from(b'L') {
            length = Length::LongDouble;
            at += 1;
        } else if c == u32::from(b'j') || c == u32::from(b'z') || c == u32::from(b't') {
            length = Length::Wide64;
            at += 1;
        } else {
            break;
        }
    }
    let conversion = ch(at);
    if conversion == 0 {
        return None;
    }
    Some((
        Spec {
            flags,
            width,
            precision,
            length,
            size,
            conversion,
        },
        at + 1,
    ))
}

fn short_number<T>(out: &mut Vec<T>, unit: &impl Fn(u16) -> T, args: std::fmt::Arguments<'_>) {
    use std::io::Write;

    let mut buf = [0u8; 20];
    let mut tail = &mut buf[..];
    tail.write_fmt(args).unwrap();
    let len = 20 - tail.len();
    out.extend(buf[..len].iter().map(|&b| unit(u16::from(b))));
}

fn c_format<T: Copy, U>(
    spec: &Spec,
    length: &str,
    conv: char,
    value: T,
    out: &mut Vec<U>,
    unit: &impl Fn(u16) -> U,
) {
    use std::io::Write;

    let mut head = [0u8; 64];
    let mut extended;
    let format = if spec.flags.len() <= 16 {
        &mut head[..]
    } else {
        extended = vec![0u8; 48 + spec.flags.len()];
        &mut extended[..]
    };
    let mut tail = &mut format[..];
    tail.write_all(b"%").unwrap();
    tail.write_all(spec.flags.as_bytes()).unwrap();
    if let Some(w) = spec.width {
        write!(tail, "{w}").unwrap();
    }
    if let Some(p) = spec.precision {
        write!(tail, ".{p}").unwrap();
    }
    tail.write_all(length.as_bytes()).unwrap();
    tail.write_all(&[conv as u8, 0]).unwrap();
    let fmt = CStr::from_bytes_until_nul(format).unwrap();
    let mut local = [0u8; 64];
    let mut long = Vec::new();
    let mut buf = &mut local[..];
    loop {
        // SAFETY: `fmt` names exactly one conversion whose argument type is `T`.
        let n = crate::crt::in_c_locale(|| unsafe {
            libc::snprintf(buf.as_mut_ptr().cast(), buf.len(), fmt.as_ptr(), value)
        });
        if n < 0 {
            return;
        }
        if (n as usize) < buf.len() {
            let text = String::from_utf8_lossy(&buf[..n as usize]);
            out.extend(text.encode_utf16().map(unit));
            return;
        }
        long.resize(n as usize + 1, 0);
        buf = &mut long;
    }
}

fn string_arg<T>(out: &mut Vec<T>, ptr: u64, chars: Chars, limit: Option<i64>, unit: &impl Fn(u16) -> T) {
    let limit = limit.map_or(usize::MAX, |l| l.max(0) as usize);
    if ptr == 0 {
        out.extend("(null)".encode_utf16().take(limit).map(unit));
        return;
    }
    match chars {
        Chars::Narrow => {
            let p = ptr as *const u8;
            for i in 0..limit {
                // SAFETY: the caller's NUL-terminated string, read up to the precision.
                let b = unsafe { p.add(i).read() };
                if b == 0 {
                    break;
                }
                out.push(unit(u16::from(b)));
            }
        }
        Chars::Wide => {
            let p = ptr as *const u16;
            for i in 0..limit {
                // SAFETY: as above, wide.
                let u = unsafe { p.add(i).read() };
                if u == 0 {
                    break;
                }
                out.push(unit(u));
            }
        }
    }
}

fn render_as<T: Copy>(
    format: &[impl Text],
    mut args: Args,
    wide: bool,
    options: u64,
    unit: impl Fn(u16) -> T,
) -> Option<Vec<T>> {
    let ch = |i: usize| format.get(i).map_or(0, |c| u32::from(c.to_wide()));
    let mut out = Vec::with_capacity(format.len());
    let mut at = 0;
    while at < format.len() {
        let c = ch(at);
        at += 1;
        if c != u32::from(b'%') {
            out.push(unit(c as u16));
            continue;
        }
        if ch(at) == u32::from(b'%') {
            out.push(unit(u16::from(b'%')));
            at += 1;
            continue;
        }
        let (spec, next) = parse(ch, at, &mut args)?;
        at = next;
        // In the wide functions with the legacy specifiers (the default), `%s`/`%c` are wide
        // and `%S`/`%C` narrow; in the narrow ones the other way round.
        let default_chars = if wide && options & LEGACY_WIDE_SPECIFIERS != 0 {
            Chars::Wide
        } else {
            Chars::Narrow
        };
        let other = |c: Chars| match c {
            Chars::Narrow => Chars::Wide,
            Chars::Wide => Chars::Narrow,
        };
        let conv = char::from_u32(spec.conversion).unwrap_or('\0');
        let start = out.len();
        match conv {
            'd' | 'i' => {
                let raw = args.next();
                let v: i64 = match spec.length {
                    Length::Char => i64::from(raw as i8),
                    Length::Short => i64::from(raw as i16),
                    Length::Default | Length::Long32 | Length::LongDouble => i64::from(raw as i32),
                    Length::Wide64 => raw as i64,
                };
                if spec.flags.is_empty() && spec.precision.is_none() && spec.width.is_none() {
                    short_number(&mut out, &unit, format_args!("{v}"));
                } else {
                    c_format(&spec, "ll", 'd', v, &mut out, &unit);
                }
                continue;
            }
            'u' | 'o' | 'x' | 'X' => {
                let raw = args.next();
                let v: u64 = match spec.length {
                    Length::Char => u64::from(raw as u8),
                    Length::Short => u64::from(raw as u16),
                    Length::Default | Length::Long32 | Length::LongDouble => u64::from(raw as u32),
                    Length::Wide64 => raw,
                };
                if conv == 'u' && spec.flags.is_empty() && spec.precision.is_none() && spec.width.is_none() {
                    short_number(&mut out, &unit, format_args!("{v}"));
                } else {
                    c_format(&spec, "ll", conv, v, &mut out, &unit);
                }
                continue;
            }
            'e' | 'E' | 'f' | 'F' | 'g' | 'G' | 'a' | 'A' => {
                let v = args.next_f64();
                c_format(&spec, "", conv, v, &mut out, &unit);
                continue;
            }
            'p' => {
                let v = args.next();
                short_number(&mut out, &unit, format_args!("{v:016X}"));
            }
            'c' | 'C' => {
                let chars = spec.size.unwrap_or(if conv == 'c' {
                    default_chars
                } else {
                    other(default_chars)
                });
                let raw = args.next();
                let c = match chars {
                    Chars::Narrow => u16::from(raw as u8),
                    Chars::Wide => raw as u16,
                };
                out.push(unit(c));
            }
            's' | 'S' => {
                let chars = spec.size.unwrap_or(if conv == 's' {
                    default_chars
                } else {
                    other(default_chars)
                });
                let ptr = args.next();
                string_arg(&mut out, ptr, chars, spec.precision, &unit);
            }
            // `%n` is off in the UCRT unless the title turned it on, and `%Z` and the rest are
            // not conversions: the CRT refuses the format.
            _ => return None,
        }
        let width = spec.width.unwrap_or(0).max(0) as usize;
        let missing = width.saturating_sub(out.len() - start);
        if missing != 0 {
            out.resize(out.len() + missing, unit(u16::from(b' ')));
            if !spec.flags.contains('-') {
                out[start..].rotate_right(missing);
            }
        }
    }
    Some(out)
}

/// # Safety
/// `format` is NUL-terminated.
unsafe fn format_units<T: Text>(format: *const T) -> Vec<u32> {
    // SAFETY: the caller's contract.
    (0..unsafe { text_len(format) })
        .map(|i| u32::from(unsafe { format.add(i).read_unaligned() }.to_wide()))
        .collect()
}

unsafe fn units<'a, T: Text>(text: *const T) -> Cow<'a, [T]> {
    let len = unsafe { text_len(text) };
    if text.is_aligned() {
        Cow::Borrowed(unsafe { std::slice::from_raw_parts(text, len) })
    } else {
        Cow::Owned(
            (0..len)
                .map(|i| unsafe { text.add(i).read_unaligned() })
                .collect(),
        )
    }
}

/// Narrow output of a narrow format: each unit is one byte. The "C" locale, the only one
/// `setlocale` gives the title, has no byte for a wide character past 0xFF (`wcstombs` refuses
/// it with `EILSEQ`). Here such a character is written as `?`, on purpose, in place of failing
/// the call: the text is never longer than its units, so a buffer the title sized by `wcslen`
/// or `wcstombs`, or a `%.Nls` precision, holds it, and the title gets no `-1` it may not check.
fn narrow_byte(u: u16) -> u8 {
    u8::try_from(u).unwrap_or(b'?')
}

unsafe fn render<T: Text>(format: *const T, args: *const u64, options: u64) -> Option<Vec<T>> {
    if format.is_null() {
        return None;
    }
    let wide = size_of::<T>() == 2;
    let unit = |u: u16| T::from_wide(if wide { u } else { u16::from(narrow_byte(u)) });
    render_as(&unsafe { units(format) }, Args(args), wide, options, unit)
}

/// # Safety
/// `buffer` is null or writable for `count` units.
unsafe fn store<T: Copy + Default>(text: &[T], buffer: *mut T, count: usize, options: u64) -> c_int {
    let n = text.len();
    if buffer.is_null() || count == 0 {
        return n as c_int;
    }
    // SAFETY: the caller's contract.
    unsafe {
        if n < count {
            std::ptr::copy_nonoverlapping(text.as_ptr(), buffer, n);
            buffer.add(n).write(T::default());
            return n as c_int;
        }
        if options & STANDARD_SNPRINTF != 0 {
            std::ptr::copy_nonoverlapping(text.as_ptr(), buffer, count - 1);
            buffer.add(count - 1).write(T::default());
            return n as c_int;
        }
        std::ptr::copy_nonoverlapping(text.as_ptr(), buffer, count);
        if n == count && options & LEGACY_NULL_TERMINATION != 0 {
            return n as c_int;
        }
        if n > count {
            buffer.add(count - 1).write(T::default());
        }
        -1
    }
}

/// `_s` variants: the text fits with its NUL, or the buffer is emptied and the CRT refuses.
/// # Safety
/// `buffer` is null or writable for `size` units.
unsafe fn store_s<T: Copy + Default>(text: &[T], buffer: *mut T, size: usize) -> c_int {
    if buffer.is_null() || size == 0 {
        invalid_parameter();
        return -1;
    }
    // SAFETY: the caller's contract.
    unsafe {
        if text.len() < size {
            std::ptr::copy_nonoverlapping(text.as_ptr(), buffer, text.len());
            buffer.add(text.len()).write(T::default());
            return text.len() as c_int;
        }
        buffer.write(T::default());
    }
    refuse(libc::ERANGE, -1)
}

pub(crate) fn format_insert(format: &[u8], args: &[u64; 5]) -> Option<Vec<u8>> {
    render_as(format, Args(args.as_ptr()), false, 0, narrow_byte)
}

pub(crate) fn format_insert_wide(format: &[u8], args: &[u64; 5]) -> Option<Vec<u16>> {
    render_as(format, Args(args.as_ptr()), true, LEGACY_WIDE_SPECIFIERS, std::convert::identity)
}

unsafe extern "C" {
    fn fwrite(ptr: *const c_void, size: usize, n: usize, file: *mut c_void) -> usize;
}

text_pairs! {
    fn __stdio_common_vsprintf, __stdio_common_vswprintf(
        options: u64,
        buffer: *mut T,
        count: usize,
        format: *const T,
        _locale: *mut c_void,
        args: *const u64,
    ) -> c_int {
        match unsafe { render(format, args, options) } {
            Some(text) => unsafe { store(&text, buffer, count, options) },
            None => refused(),
        }
    }

    fn __stdio_common_vsprintf_s, __stdio_common_vswprintf_s(
        options: u64,
        buffer: *mut T,
        size: usize,
        format: *const T,
        _locale: *mut c_void,
        args: *const u64,
    ) -> c_int {
        match unsafe { render(format, args, options) } {
            Some(text) => unsafe { store_s(&text, buffer, size) },
            None => refused(),
        }
    }

    /// `_vsnprintf_s`: at most `count` bytes (`_TRUNCATE`: as many as fit), and a NUL, in a buffer
    /// of `size`. Cut short by `count` or `_TRUNCATE` it returns -1; when `count` does not fit the
    /// buffer and the text does not either, the buffer is emptied and the CRT refuses (`ERANGE`).
    fn __stdio_common_vsnprintf_s, __stdio_common_vsnwprintf_s(
        options: u64,
        buffer: *mut T,
        size: usize,
        count: usize,
        format: *const T,
        _locale: *mut c_void,
        args: *const u64,
    ) -> c_int {
        if format.is_null() {
            return refuse(libc::EINVAL, -1);
        }
        // Nothing to write and nowhere to write it: the UCRT returns 0.
        if count == 0 && buffer.is_null() && size == 0 {
            return 0;
        }
        if buffer.is_null() || size == 0 {
            return refuse(libc::EINVAL, -1);
        }
        let Some(text) = (unsafe { render(format, args, options) }) else {
            return refuse(libc::EINVAL, -1);
        };
        let n = text.len();
        let room = if count == TRUNCATE { size - 1 } else { count.min(size - 1) };
        if n > room && count != TRUNCATE && count >= size {
            // SAFETY: `size` is at least 1.
            unsafe { buffer.write(T::default()) };
            return refuse(libc::ERANGE, -1);
        }
        let kept = n.min(room);
        // SAFETY: `kept` + 1 units fit in `size`.
        unsafe {
            std::ptr::copy_nonoverlapping(text.as_ptr(), buffer, kept);
            buffer.add(kept).write(T::default());
        }
        if n > room { -1 } else { n as c_int }
    }

    fn __stdio_common_vfprintf, __stdio_common_vfwprintf(
        options: u64,
        file: *mut c_void,
        format: *const T,
        _locale: *mut c_void,
        args: *const u64,
    ) -> c_int {
        if file.is_null() || format.is_null() {
            return refused();
        }
        let wide = size_of::<T>() == 2;
        let Some(bytes) = render_as(&unsafe { units(format) }, Args(args), wide, options, narrow_byte)
        else {
            return refused();
        };
        // SAFETY: a stream `fopen` or `__acrt_iob_func` gave the title (glibc's).
        if unsafe { fwrite(bytes.as_ptr().cast(), 1, bytes.len(), file) } != bytes.len() {
            return -1;
        }
        bytes.len() as c_int
    }

    fn __stdio_common_vsscanf, __stdio_common_vswscanf(
        options: u64,
        buffer: *const T,
        count: usize,
        format: *const T,
        _locale: *mut c_void,
        args: *const u64,
    ) -> c_int {
        if buffer.is_null() || format.is_null() {
            return refused();
        }
        let wide = size_of::<T>() == 2;
        // SAFETY: the caller's input, `count` units or NUL-terminated.
        let source: Vec<u16> = (0..count)
            .map(|i| unsafe { buffer.add(i).read_unaligned() }.to_wide())
            .take_while(|&unit| unit != 0)
            .collect();
        let bytes: Vec<u8> = source
            .iter()
            .map(|&u| if u < 0x80 || !wide { u as u8 } else { 0x7f })
            .collect();
        // SAFETY: the caller's NUL-terminated format.
        let format = unsafe { format_units(format) };
        scan(&bytes, &source, &format, Args(args), wide, options)
    }
}

fn refused() -> c_int {
    invalid_parameter();
    -1
}

fn scan(
    input: &[u8],
    source: &[u16],
    format: &[u32],
    mut args: Args,
    wide: bool,
    options: u64,
) -> c_int {
    let mut at = 0usize;
    let mut f = 0usize;
    let mut assigned = 0;
    let mut converted_any = false;
    let is_space = |b: u8| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c);
    while f < format.len() {
        let c = format[f];
        if c < 0x80 && is_space(c as u8) {
            while at < input.len() && is_space(input[at]) {
                at += 1;
            }
            f += 1;
            continue;
        }
        if c != u32::from(b'%') || format.get(f + 1) == Some(&u32::from(b'%')) {
            let want = if c == u32::from(b'%') { f += 1; b'%' } else { c.min(0x7f) as u8 };
            if at >= input.len() {
                return if converted_any { assigned } else { -1 };
            }
            if input[at] != want {
                return assigned;
            }
            at += 1;
            f += 1;
            continue;
        }
        f += 1;
        let suppress = format.get(f) == Some(&u32::from(b'*'));
        if suppress {
            f += 1;
        }
        let mut width: Option<usize> = None;
        while let Some(d) = format.get(f).filter(|d| (u32::from(b'0')..=u32::from(b'9')).contains(d)) {
            width = Some(width.unwrap_or(0) * 10 + (*d - u32::from(b'0')) as usize);
            f += 1;
        }
        let mut no_args = Args(std::ptr::null());
        let Some((spec, next)) = parse(|i| format.get(i).copied().unwrap_or(0), f, &mut no_args)
        else {
            return assigned;
        };
        f = next;
        let conv = char::from_u32(spec.conversion).unwrap_or('\0');
        // `%[`: the set runs to its `]` (a `]` first is part of it).
        let mut set = String::new();
        if conv == '[' {
            if format.get(f) == Some(&u32::from(b'^')) {
                set.push('^');
                f += 1;
            }
            if format.get(f) == Some(&u32::from(b']')) {
                set.push(']');
                f += 1;
            }
            while let Some(&u) = format.get(f) {
                f += 1;
                if u == u32::from(b']') {
                    break;
                }
                set.push(char::from_u32(u).unwrap_or('?'));
            }
        }
        if conv != 'c' && conv != '[' && conv != 'n' {
            while at < input.len() && is_space(input[at]) {
                at += 1;
            }
        }
        if conv == 'n' {
            if !suppress {
                let p = args.next() as *mut i32;
                // SAFETY: the caller's pointer for `%n`.
                unsafe { p.write(at as i32) };
            }
            continue;
        }
        if at >= input.len() {
            return if converted_any { assigned } else { -1 };
        }
        let default_chars = if wide && options & SCANF_LEGACY_WIDE != 0 {
            Chars::Wide
        } else {
            Chars::Narrow
        };
        let chars = spec.size.unwrap_or(match conv {
            'S' | 'C' => match default_chars {
                Chars::Narrow => Chars::Wide,
                Chars::Wide => Chars::Narrow,
            },
            _ => default_chars,
        });
        let target = if suppress { 0 } else { args.next() };
        let mut room = usize::MAX;
        if !suppress && options & SCANF_SECURE != 0 && matches!(conv, 's' | 'S' | 'c' | 'C' | '[') {
            room = args.next() as u32 as usize;
        }
        let rest = &input[at..];
        let consumed = match conv {
            'c' | 'C' => {
                let n = width.unwrap_or(1);
                if rest.len() < n {
                    return if converted_any { assigned } else { -1 };
                }
                if !suppress {
                    if n > room {
                        return assigned;
                    }
                    copy_out(target, chars, &rest[..n], &source[at..at + n], false);
                }
                n
            }
            's' | 'S' | '[' => {
                let accept = |b: u8| -> bool {
                    if conv != '[' {
                        return !is_space(b);
                    }
                    let (neg, body) = match set.strip_prefix('^') {
                        Some(b) => (true, b),
                        None => (false, set.as_str()),
                    };
                    let bytes = body.as_bytes();
                    let mut hit = false;
                    let mut i = 0;
                    while i < bytes.len() {
                        if i + 2 < bytes.len() && bytes[i + 1] == b'-' {
                            hit |= (bytes[i]..=bytes[i + 2]).contains(&b);
                            i += 3;
                        } else {
                            hit |= bytes[i] == b;
                            i += 1;
                        }
                    }
                    hit != neg
                };
                let limit = width.unwrap_or(usize::MAX);
                let n = rest.iter().take(limit).take_while(|b| accept(**b)).count();
                if n == 0 {
                    return assigned;
                }
                if !suppress {
                    if n + 1 > room {
                        return assigned;
                    }
                    copy_out(target, chars, &rest[..n], &source[at..at + n], true);
                }
                n
            }
            'd' | 'i' | 'u' | 'o' | 'x' | 'X' | 'p' | 'e' | 'E' | 'f' | 'F' | 'g' | 'G' | 'a' | 'A' => {
                let text: Vec<u8> = rest.iter().take(width.unwrap_or(usize::MAX)).copied().collect();
                let Ok(text) = std::ffi::CString::new(text.split(|b| *b == 0).next().unwrap_or(&[]).to_vec()) else {
                    return assigned;
                };
                let mut n: c_int = 0;
                let ok = match conv {
                    'e' | 'E' | 'f' | 'F' | 'g' | 'G' | 'a' | 'A' => {
                        let mut v: f64 = 0.0;
                        // SAFETY: one `%lf` and one `%n`, with their pointers.
                        let r = crate::crt::in_c_locale(|| unsafe {
                            libc::sscanf(text.as_ptr(), c"%lf%n".as_ptr(), &mut v, &mut n)
                        });
                        if r == 1 && !suppress {
                            // SAFETY: the caller's pointer, `float` without `l`/`L`.
                            unsafe {
                                if spec.length == Length::Default {
                                    (target as *mut f32).write(v as f32);
                                } else {
                                    (target as *mut f64).write(v);
                                }
                            }
                        }
                        r == 1
                    }
                    _ => {
                        let cfmt = match conv {
                            'd' => c"%lld%n",
                            'i' => c"%lli%n",
                            'u' => c"%llu%n",
                            'o' => c"%llo%n",
                            'p' => c"%llx%n",
                            _ => c"%llx%n",
                        };
                        let mut v: u64 = 0;
                        // SAFETY: one 64-bit integer conversion and one `%n`.
                        let r = crate::crt::in_c_locale(|| unsafe {
                            libc::sscanf(text.as_ptr(), cfmt.as_ptr(), &mut v, &mut n)
                        });
                        if r == 1 && !suppress {
                            let length = if conv == 'p' { Length::Wide64 } else { spec.length };
                            // SAFETY: the caller's pointer, as wide as its length modifier.
                            unsafe {
                                match length {
                                    Length::Char => (target as *mut u8).write(v as u8),
                                    Length::Short => (target as *mut u16).write(v as u16),
                                    Length::Wide64 => (target as *mut u64).write(v),
                                    _ => (target as *mut u32).write(v as u32),
                                }
                            }
                        }
                        r == 1
                    }
                };
                if !ok {
                    return assigned;
                }
                n as usize
            }
            _ => return assigned,
        };
        at += consumed;
        converted_any = true;
        if !suppress {
            assigned += 1;
        }
    }
    assigned
}

fn copy_out(target: u64, chars: Chars, bytes: &[u8], units: &[u16], terminate: bool) {
    // SAFETY: the caller's buffer, large enough by the title's contract (or its `_s` size).
    unsafe {
        match chars {
            Chars::Narrow => {
                let p = target as *mut u8;
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
                if terminate {
                    p.add(bytes.len()).write(0);
                }
            }
            Chars::Wide => {
                let p = target as *mut u16;
                std::ptr::copy_nonoverlapping(units.as_ptr(), p, units.len());
                if terminate {
                    p.add(units.len()).write(0);
                }
            }
        }
    }
}

aligned_trampolines! {
    pengvin_vsprintf_align => __stdio_common_vsprintf(2),
    pengvin_vsprintf_s_align => __stdio_common_vsprintf_s(2),
    pengvin_vsnprintf_s_align => __stdio_common_vsnprintf_s(3),
    pengvin_vswprintf_align => __stdio_common_vswprintf(2),
    pengvin_vswprintf_s_align => __stdio_common_vswprintf_s(2),
    pengvin_vsnwprintf_s_align => __stdio_common_vsnwprintf_s(3),
    pengvin_vfprintf_align => __stdio_common_vfprintf(1),
    pengvin_vfwprintf_align => __stdio_common_vfwprintf(1),
    pengvin_vsscanf_align => __stdio_common_vsscanf(2),
    pengvin_vswscanf_align => __stdio_common_vswscanf(2),
}

pub fn resolve(dll: &str, name: &str) -> Option<usize> {
    aligned_export(name).or_else(|| crate::stdio::resolve(dll, name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vsprintf_trampoline_survives_a_misaligned_caller() {
        // Guests reached through fiber switches have been observed
        // entering with rsp off by 8; the implementation's aligned
        // SSE spills then fault (#GP on vmovaps). Enter the exported
        // trampoline deliberately misaligned by 8 and require the
        // formatted output anyway.
        let trampoline = resolve("api-ms-win-crt-stdio-l1-1-0.dll", "__stdio_common_vsprintf")
            .expect("vsprintf resolves to its trampoline");
        let mut buf = [0u8; 32];
        let args = [42u64];
        let mut n: i32 = -1;
        // SAFETY: the format is a literal; buffer/args outlive the call;
        // the manual sub/add keeps rsp balanced around the call. The
        // stack slots are written at the offsets the misaligned call
        // frame implies (arg5/arg6 after the extra 8).
        unsafe {
            std::arch::asm!(
                "sub rsp, 8",
                "mov qword ptr [rsp + 32], {locale}",
                "mov qword ptr [rsp + 40], {args}",
                "call {f}",
                "add rsp, 8",
                f = in(reg) trampoline,
                locale = in(reg) 0usize,
                args = in(reg) args.as_ptr(),
                inout("rcx") 0u64 => _,
                inout("rdx") buf.as_mut_ptr() => _,
                inout("r8") buf.len() => _,
                inout("r9") c"%d".as_ptr() => _,
                out("rax") n,
                out("r10") _,
                out("r11") _,
            );
        }
        assert_eq!(n, 2);
        assert_eq!(&buf[..2], b"42");
    }
}

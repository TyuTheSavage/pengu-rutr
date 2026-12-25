#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]

use pengvin_probe::Mutex;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::ffi::{c_char, c_int, c_void};
use std::ptr::{null, null_mut};
use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering};


pub type HANDLE = *mut c_void;
pub type BOOL = i32;
pub type HRESULT = i32;
pub type NTSTATUS = i32;

const STATUS_SUCCESS: NTSTATUS = 0;
const STATUS_INVALID_PARAMETER: NTSTATUS = 0xC000_000D_u32 as i32;
const STATUS_INVALID_HANDLE: NTSTATUS = 0xC000_0008_u32 as i32;
const STATUS_NOT_SUPPORTED: NTSTATUS = 0xC000_00BB_u32 as i32;

const CRYPT_E_NOT_FOUND: u32 = 0x8009_2004;

pub const CP_ACP: u32 = 0;
pub const CP_OEMCP: u32 = 1;
pub const CP_MACCP: u32 = 2;
pub const CP_THREAD_ACP: u32 = 3;
pub const CP_UTF7: u32 = 65000;
pub const CP_UTF8: u32 = 65001;

const CSTR_LESS_THAN: c_int = 1;
const CSTR_EQUAL: c_int = 2;
const CSTR_GREATER_THAN: c_int = 3;

use crate::winerror::{
    ERROR_ENVVAR_NOT_FOUND, ERROR_FILE_NOT_FOUND, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_FLAGS,
    ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_MR_MID_NOT_FOUND, ERROR_NO_DATA,
    ERROR_NO_MORE_ITEMS, ERROR_NO_WORK_DONE, ERROR_NOT_ENOUGH_MEMORY,
    ERROR_RESOURCE_LANG_NOT_FOUND, ERROR_RESOURCE_TYPE_NOT_FOUND, ERROR_SUCCESS,
    ERROR_WINHTTP_CANNOT_CONNECT, ERROR_WINHTTP_HEADER_NOT_FOUND,
    ERROR_WINHTTP_INCORRECT_HANDLE_TYPE, ERROR_WINHTTP_INVALID_URL,
    ERROR_WINHTTP_UNRECOGNIZED_SCHEME,
};
use crate::com::{E_INVALIDARG, Guid, S_OK};
use crate::fs::{Text, read_lossy, text_len, wide_to_string};
use crate::locked;
use crate::thread::set_last_error;

const LANG_EN_US: u32 = 0x0409;
const EN_US: [u16; 6] = [101, 110, 45, 85, 83, 0];

fn fail<R: Default>(code: u32) -> R {
    set_last_error(code);
    R::default()
}

fn wide_nul(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

fn write_units<T: Copy>(units: &[T], dst: *mut T, cap: c_int) -> c_int {
    if cap <= 0 {
        return units.len() as c_int;
    }
    if dst.is_null() || (cap as usize) < units.len() {
        return fail(ERROR_INSUFFICIENT_BUFFER);
    }
    unsafe { std::ptr::copy(units.as_ptr(), dst, units.len()) };
    units.len() as c_int
}

unsafe fn wide_slice<'a>(ptr: *const u16, len: c_int) -> Option<&'a [u16]> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: caller's contract.
    unsafe {
        let count = if len < 0 {
            let mut n = 0usize;
            while *ptr.add(n) != 0 {
                n += 1;
            }
            n
        } else {
            len as usize
        };
        Some(std::slice::from_raw_parts(ptr, count))
    }
}


pub(crate) unsafe extern "win64" fn MultiByteToWideChar(
    code_page: u32,
    _flags: u32,
    src: *const c_char,
    src_len: c_int,
    dst: *mut u16,
    dst_len: c_int,
) -> c_int {
    if src.is_null() || src_len == 0 || dst_len < 0 {
        return fail(ERROR_INVALID_PARAMETER);
    }
    // SAFETY: `src` is valid for `src_len` bytes or NUL-terminated.
    let (bytes, include_nul) = unsafe {
        if src_len < 0 {
            let len = libc::strlen(src);
            (std::slice::from_raw_parts(src.cast::<u8>(), len), true)
        } else {
            (
                std::slice::from_raw_parts(src.cast::<u8>(), src_len as usize),
                false,
            )
        }
    };
    let text: String = match code_page {
        CP_UTF8 => String::from_utf8_lossy(bytes).into_owned(),
        _ => match std::str::from_utf8(bytes) {
            Ok(s) => s.to_owned(),
            Err(_) => bytes.iter().map(|&b| b as char).collect(),
        },
    };
    let mut wide: Vec<u16> = text.encode_utf16().collect();
    if include_nul {
        wide.push(0);
    }
    write_units(&wide, dst, dst_len)
}

pub(crate) unsafe extern "win64" fn WideCharToMultiByte(
    _code_page: u32,
    _flags: u32,
    src: *const u16,
    src_len: c_int,
    dst: *mut c_char,
    dst_len: c_int,
    _default_char: *const c_char,
    used_default: *mut BOOL,
) -> c_int {
    if !used_default.is_null() {
        // SAFETY: caller's writable pointer.
        unsafe { *used_default = 0 };
    }
    if src.is_null() || src_len == 0 || dst_len < 0 {
        return fail(ERROR_INVALID_PARAMETER);
    }
    // SAFETY: caller passes valid UTF-16 string.
    let (units, include_nul) = unsafe {
        if src_len < 0 {
            let len = crate::crt::wcslen(src);
            (std::slice::from_raw_parts(src, len), true)
        } else {
            (std::slice::from_raw_parts(src, src_len as usize), false)
        }
    };
    let mut out = String::from_utf16_lossy(units).into_bytes();
    if include_nul {
        out.push(0);
    }
    write_units(&out, dst.cast::<u8>(), dst_len)
}

pub(crate) unsafe extern "win64" fn CompareStringOrdinal(
    s1: *const u16,
    c1: c_int,
    s2: *const u16,
    c2: c_int,
    ignore_case: BOOL,
) -> c_int {
    // SAFETY: caller's contract.
    let (Some(a), Some(b)) = (unsafe { wide_slice(s1, c1) }, unsafe { wide_slice(s2, c2) }) else {
        return fail(ERROR_INVALID_PARAMETER);
    };
    let fold = |u: u16| {
        if ignore_case != 0 && (b'a' as u16..=b'z' as u16).contains(&u) {
            u - 32
        } else {
            u
        }
    };
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (fx, fy) = (fold(x), fold(y));
        if fx < fy {
            return CSTR_LESS_THAN;
        }
        if fx > fy {
            return CSTR_GREATER_THAN;
        }
    }
    match a.len().cmp(&b.len()) {
        std::cmp::Ordering::Less => CSTR_LESS_THAN,
        std::cmp::Ordering::Equal => CSTR_EQUAL,
        std::cmp::Ordering::Greater => CSTR_GREATER_THAN,
    }
}

pub(crate) unsafe extern "win64" fn CompareStringEx(
    _locale: *const u16,
    flags: u32,
    s1: *const u16,
    c1: c_int,
    s2: *const u16,
    c2: c_int,
    _ver: *const c_void,
    _reserved: *const c_void,
    _lparam: isize,
) -> c_int {
    const NORM_IGNORECASE: u32 = 1;
    // SAFETY: forwarded.
    unsafe { CompareStringOrdinal(s1, c1, s2, c2, BOOL::from(flags & NORM_IGNORECASE != 0)) }
}

stubs! {
    fn GetUserDefaultLocaleName(buf: *mut u16, cap: c_int) -> c_int =
        write_units(&EN_US, buf, cap);
    fn GetUserDefaultGeoName(buf: *mut u16, cap: c_int) -> c_int =
        write_units(&wide_nul("US"), buf, cap);
    fn GetSystemDefaultLocaleName(buf: *mut u16, cap: c_int) -> c_int =
        write_units(&EN_US, buf, cap);
    fn IsValidLocaleName(locale: *const u16) -> BOOL = BOOL::from(!locale.is_null());
    fn LocaleNameToLCID(_locale: *const u16, _flags: u32) -> u32 = LANG_EN_US;
    fn GetACP() -> u32 = CP_UTF8;
    fn GetOEMCP() -> u32 = CP_UTF8;
}

text_pairs! {
    fn lstrlenA, lstrlenW(s: *const T) -> c_int {
        if s.is_null() {
            return 0;
        }
        unsafe { text_len(s) as c_int }
    }

    fn lstrcpynA, lstrcpynW(dst: *mut T, src: *const T, max: c_int) -> *mut T {
        if dst.is_null() || src.is_null() || max <= 0 {
            return null_mut();
        }
        let len = (0..max as usize - 1)
            .take_while(|&i| unsafe { src.add(i).read() } != T::default())
            .count();
        unsafe {
            std::ptr::copy(src, dst, len);
            *dst.add(len) = T::default();
        }
        dst
    }

    fn FormatMessageA, FormatMessageW(
        flags: u32,
        source: *const c_void,
        msg_id: u32,
        lang_id: u32,
        buffer: *mut T,
        size: u32,
        args: *mut *const u64,
    ) -> u32 {
        let allocate = flags & FORMAT_MESSAGE_ALLOCATE_BUFFER != 0;
        if allocate {
            if buffer.is_null() {
                return fail(ERROR_NOT_ENOUGH_MEMORY);
            }
            unsafe { *buffer.cast::<*mut u8>() = null_mut() };
        }
        match unsafe { format_message_units::<T>(flags, source, msg_id, lang_id, size, args) } {
            Ok(out) => unsafe { store_message(&out, allocate, buffer, size) },
            Err(e) => fail(e),
        }
    }

    fn SetEnvironmentVariableA, SetEnvironmentVariableW(
        name: *const T,
        value: *const T,
    ) -> BOOL {
        let (key, value) = unsafe { (read_lossy(name), read_lossy(value)) };
        if key.is_some_and(|key| set_env_var(&key, value)) {
            return 1;
        }
        fail(ERROR_INVALID_PARAMETER)
    }

    /// The CRT's `getenv_s` over the title's environment: the value and its NUL into `buffer`, and
    /// `*required` its size with the NUL (0 and "" for a variable that is not set); `ERANGE` with
    /// "" when `count` is short, `EINVAL` for a null name or `required`.
    fn getenv_s, _wgetenv_s(
        required: *mut usize,
        buffer: *mut T,
        count: usize,
        name: *const T,
    ) -> c_int {
        let value = unsafe { read_lossy(name) }.and_then(|key| env_var(&key));
        unsafe { copy_env(value.map(|v| T::encode(&v)), name.is_null(), required, buffer, count) }
    }

    fn GetEnvironmentVariableA, GetEnvironmentVariableW(
        name: *const T,
        buf: *mut T,
        size: u32,
    ) -> u32 {
        let Some(key) = (unsafe { read_lossy(name) }) else {
            return fail(ERROR_INVALID_PARAMETER);
        };
        let Some(val) = env_var(&key) else {
            return fail(ERROR_ENVVAR_NOT_FOUND);
        };
        crate::fs::write_text(&val, buf, size)
    }
}

/// Windows' `lstrcmpW`: `CompareStringW` in the user's locale (not ordinal), as -1/0/1; a NULL
/// string sorts before any other.
pub(crate) unsafe extern "win64" fn lstrcmpW(s1: *const u16, s2: *const u16) -> c_int {
    match (s1.is_null(), s2.is_null()) {
        (true, true) => 0,
        (true, false) => -1,
        (false, true) => 1,
        // SAFETY: both NUL-terminated.
        _ => unsafe { CompareStringEx(null(), 0, s1, -1, s2, -1, null(), null(), 0) - 2 },
    }
}


const FORMAT_MESSAGE_ALLOCATE_BUFFER: u32 = 0x100;
const FORMAT_MESSAGE_IGNORE_INSERTS: u32 = 0x200;
const FORMAT_MESSAGE_FROM_STRING: u32 = 0x400;
const FORMAT_MESSAGE_FROM_HMODULE: u32 = 0x800;
const FORMAT_MESSAGE_FROM_SYSTEM: u32 = 0x1000;
const FORMAT_MESSAGE_ARGUMENT_ARRAY: u32 = 0x2000;
const FORMAT_MESSAGE_MAX_WIDTH_MASK: u32 = 0xff;

fn system_message(code: u32) -> Option<&'static str> {
    Some(match code {
        0 => "The operation completed successfully.\r\n",
        1 => "Incorrect function.\r\n",
        2 => "The system cannot find the file specified.\r\n",
        3 => "The system cannot find the path specified.\r\n",
        4 => "The system cannot open the file.\r\n",
        5 => "Access is denied.\r\n",
        6 => "The handle is invalid.\r\n",
        8 => "Not enough memory resources are available to process this command.\r\n",
        11 => "An attempt was made to load a program with an incorrect format.\r\n",
        13 => "The data is invalid.\r\n",
        14 => "Not enough memory resources are available to complete this operation.\r\n",
        15 => "The system cannot find the drive specified.\r\n",
        18 => "There are no more files.\r\n",
        19 => "The media is write protected.\r\n",
        21 => "The device is not ready.\r\n",
        31 => "A device attached to the system is not functioning.\r\n",
        32 => "The process cannot access the file because it is being used by another process.\r\n",
        33 => {
            "The process cannot access the file because another process has locked a portion of the file.\r\n"
        }
        38 => "Reached the end of the file.\r\n",
        39 => "The disk is full.\r\n",
        50 => "The request is not supported.\r\n",
        80 => "The file exists.\r\n",
        87 => "The parameter is incorrect.\r\n",
        109 => "The pipe has been ended.\r\n",
        112 => "There is not enough space on the disk.\r\n",
        120 => "This function is not supported on this system.\r\n",
        121 => "The semaphore timeout period has expired.\r\n",
        122 => "The data area passed to a system call is too small.\r\n",
        123 => "The filename, directory name, or volume label syntax is incorrect.\r\n",
        145 => "The directory is not empty.\r\n",
        170 => "The requested resource is in use.\r\n",
        183 => "Cannot create a file when that file already exists.\r\n",
        206 => "The filename or extension is too long.\r\n",
        234 => "More data is available.\r\n",
        258 => "The wait operation timed out.\r\n",
        259 => "No more data is available.\r\n",
        317 => {
            "The system cannot find message text for message number 0x%1 in the message file for %2.\r\n"
        }
        487 => "Attempt to access invalid address.\r\n",
        534 => "Arithmetic result exceeded 32 bits.\r\n",
        995 => {
            "The I/O operation has been aborted because of either a thread exit or an application request.\r\n"
        }
        997 => "Overlapped I/O operation is in progress.\r\n",
        1004 => "Invalid flags.\r\n",
        1113 => {
            "No mapping for the Unicode character exists in the target multi-byte code page.\r\n"
        }
        1167 => "The device is not connected.\r\n",
        1168 => "Element not found.\r\n",
        1223 => "The operation was canceled by the user.\r\n",
        1460 => "This operation returned because the timeout period expired.\r\n",
        _ => return None,
    })
}

struct InsertArgs {
    array: *const usize,
    list: *mut *const u64,
    last: usize,
    fetched: Vec<u64>,
}

impl InsertArgs {
    unsafe fn list_arg(&mut self, nr: isize) -> u64 {
        let nr = if nr == -1 { self.last as isize + 1 } else { nr };
        if nr <= 0 {
            return 0;
        }
        let nr = nr as usize;
        while nr > self.last {
            // SAFETY: the caller's `va_list` holds an argument for each insert.
            let v = unsafe {
                let p = *self.list;
                *self.list = p.add(1);
                p.read_unaligned()
            };
            if self.last < self.fetched.len() {
                self.fetched[self.last] = v;
            } else {
                self.fetched.push(v);
            }
            self.last += 1;
        }
        self.fetched[nr - 1]
    }
}

unsafe fn format_insert(
    src: &[u16],
    i: &mut usize,
    nr: usize,
    args: &mut InsertArgs,
    wide: bool,
) -> Result<Vec<u16>, u32> {
    let mut spec = vec![b'%'];
    let mut stars = 0;
    if src.get(*i) == Some(&u16::from(b'!')) {
        let start = *i + 1;
        let Some(len) = src[start..].iter().position(|&u| u == u16::from(b'!')) else {
            return Err(ERROR_INVALID_PARAMETER);
        };
        let Ok(inner) = src[start..start + len].iter().map(|&u| u8::try_from(u)).collect::<Result<Vec<u8>, _>>() else {
            return Err(ERROR_INVALID_PARAMETER);
        };
        let inner = inner.as_slice();
        if len > 30 || inner.contains(&b'%') {
            return Err(ERROR_INVALID_PARAMETER);
        }
        stars = inner
            .iter()
            .take_while(|b| b"0123456789 +-*#.".contains(b))
            .filter(|&&b| b == b'*')
            .count();
        if stars > 2 {
            return Err(ERROR_INVALID_PARAMETER);
        }
        spec.extend_from_slice(inner);
        *i = start + len + 1;
    } else {
        spec.push(b's');
    }
    let mut slots = [0u64; 5];
    if !args.list.is_null() {
        // SAFETY: the caller's `va_list`.
        unsafe {
            args.list_arg(nr as isize - 1);
            let mut at = nr as isize;
            for slot in slots.iter_mut().take(stars) {
                *slot = args.list_arg(at);
                at = -1;
            }
            // As Windows: a `*` width or precision read from a `va_list` drops an argument.
            if at == -1 {
                args.last -= 1;
            }
            slots[stars] = args.list_arg(at);
        }
    } else if !args.array.is_null() {
        // SAFETY: the caller's array holds every argument its inserts name.
        unsafe {
            slots[0] = *args.array.add(nr - 1) as u64;
            args.last = args.last.max(nr);
            for slot in slots.iter_mut().skip(1).take(stars) {
                *slot = *args.array.add(args.last) as u64;
                args.last += 1;
            }
        }
    } else {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let text = if wide {
        crate::printf::format_insert_wide(&spec, &slots)
    } else {
        crate::printf::format_insert(&spec, &slots).map(|b| b.into_iter().map(u16::from).collect())
    };
    text.ok_or(ERROR_INVALID_PARAMETER)
}

unsafe fn format_message(
    src: &[u16],
    width: usize,
    ignore_inserts: bool,
    args: &mut InsertArgs,
    wide: bool,
) -> Result<Vec<u16>, u32> {
    const CR: u16 = b'\r' as u16;
    const LF: u16 = b'\n' as u16;
    const SPACE: u16 = b' ' as u16;
    const TAB: u16 = b'\t' as u16;
    const PERCENT: u16 = b'%' as u16;
    let crlf = [CR, LF];
    let mut out = Vec::new();
    let mut line = 0usize;
    let mut space: Option<usize> = None;
    let mut i = 0usize;
    while i < src.len() {
        let c = src[i];
        i += 1;
        match c {
            CR | LF => {
                if c == CR && src.get(i) == Some(&LF) {
                    i += 1;
                }
                if width == 0 {
                    out.extend_from_slice(&crlf);
                    line = out.len();
                    space = None;
                } else {
                    space = Some(out.len());
                    out.push(SPACE);
                }
            }
            SPACE => {
                space = Some(out.len());
                out.push(SPACE);
            }
            TAB => {
                if space.is_some_and(|s| s + 1 == out.len()) {
                    space = Some(out.len());
                }
                out.push(TAB);
            }
            PERCENT => {
                let Some(&e) = src.get(i) else {
                    return Err(ERROR_INVALID_PARAMETER);
                };
                i += 1;
                match u8::try_from(e).unwrap_or(0) {
                    b't' if width == 0 => out.push(TAB),
                    b't' | b'n' => {
                        out.extend_from_slice(&crlf);
                        line = out.len();
                        space = None;
                    }
                    b'r' => {
                        out.push(CR);
                        line = out.len();
                        space = None;
                    }
                    // `%0` ends the message without a line break.
                    b'0' => break,
                    b'1'..=b'9' if !ignore_inserts => {
                        let mut nr = usize::from(e - u16::from(b'0'));
                        if let Some(&d) = src.get(i).filter(|&&d| (u16::from(b'0')..=u16::from(b'9')).contains(&d)) {
                            nr = nr * 10 + usize::from(d - u16::from(b'0'));
                            i += 1;
                        }
                        // SAFETY: the caller's arguments.
                        let text = unsafe { format_insert(src, &mut i, nr, args, wide) }?;
                        out.extend_from_slice(&text);
                    }
                    _ if ignore_inserts => out.extend_from_slice(&[PERCENT, e]),
                    _ => out.push(e),
                }
            }
            _ => out.push(c),
        }
        if width != 0 && out.len() - line >= width {
            let (at, next) = match space {
                Some(s) => {
                    let mut at = s;
                    while at > line && matches!(out[at - 1], SPACE | TAB) {
                        at -= 1;
                    }
                    (at, s + 1)
                }
                None => (out.len(), out.len()),
            };
            let tail = out.split_off(next);
            out.truncate(at);
            out.extend_from_slice(&crlf);
            out.extend_from_slice(&tail);
            line = at + 2;
            space = None;
        }
    }
    Ok(out)
}

unsafe fn format_message_units<T: Text>(
    flags: u32,
    source: *const c_void,
    msg_id: u32,
    lang_id: u32,
    size: u32,
    args: *mut *const u64,
) -> Result<Vec<T>, u32> {
    if size >= 32768 {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let width = match flags & FORMAT_MESSAGE_MAX_WIDTH_MASK {
        0xff => usize::MAX,
        w => w as usize,
    };
    let text: Vec<u16> = if flags & FORMAT_MESSAGE_FROM_STRING != 0 {
        if source.is_null() {
            return Err(ERROR_INVALID_PARAMETER);
        }
        let source = source.cast::<T>();
        // SAFETY: FROM_STRING: `source` is a NUL-terminated string.
        (0..unsafe { text_len(source) })
            .map(|i| unsafe { source.add(i).read_unaligned() }.to_wide())
            .collect()
    } else if flags & FORMAT_MESSAGE_FROM_SYSTEM != 0 {
        // A Win32 HRESULT (0x8007xxxx) folds to its error code.
        let code = if msg_id & 0xffff_0000 == 0x8007_0000 {
            msg_id & 0xffff
        } else {
            msg_id
        };
        // The table is English: neutral (0) or any English sublanguage.
        if !matches!(lang_id & 0x3ff, 0x00 | 0x09) {
            return Err(ERROR_RESOURCE_LANG_NOT_FOUND);
        }
        let Some(message) = system_message(code) else {
            return Err(ERROR_MR_MID_NOT_FOUND);
        };
        message.encode_utf16().collect()
    } else if flags & FORMAT_MESSAGE_FROM_HMODULE != 0 {
        // No module carries a message table here.
        return Err(ERROR_RESOURCE_TYPE_NOT_FOUND);
    } else {
        return Err(ERROR_INVALID_PARAMETER);
    };
    let mut inserts = InsertArgs {
        array: null(),
        list: null_mut(),
        last: 0,
        fetched: Vec::new(),
    };
    if flags & FORMAT_MESSAGE_ARGUMENT_ARRAY != 0 {
        inserts.array = args.cast();
    } else {
        inserts.list = args;
    }
    let ignore_inserts = flags & FORMAT_MESSAGE_IGNORE_INSERTS != 0;
    let wide = size_of::<T>() == 2;
    // SAFETY: the caller's arguments.
    let out = unsafe { format_message(&text, width, ignore_inserts, &mut inserts, wide) }?;
    // kernelbase formats into a 64 KiB scratch buffer.
    if out.len() >= 32768 {
        return Err(ERROR_INSUFFICIENT_BUFFER);
    }
    if out.is_empty() {
        return Err(ERROR_NO_WORK_DONE);
    }
    Ok(out.into_iter().map(T::from_wide).collect())
}

unsafe fn store_message<T: Copy>(out: &[T], allocate: bool, buffer: *mut T, size: u32) -> u32 {
    let unit = std::mem::size_of::<T>();
    if allocate {
        let buf = crate::winmem::local_alloc((out.len() + 1).max(size as usize) * unit, true);
        if buf.is_null() {
            return fail(ERROR_NOT_ENOUGH_MEMORY);
        }
        // SAFETY: `buf` holds `out.len() + 1` zeroed units; `buffer` takes its address.
        unsafe {
            std::ptr::copy_nonoverlapping(out.as_ptr(), buf.cast::<T>(), out.len());
            *buffer.cast::<*mut u8>() = buf.cast();
        }
    } else {
        if out.len() + 1 > size as usize {
            return fail(ERROR_INSUFFICIENT_BUFFER);
        }
        if buffer.is_null() {
            return fail(ERROR_INVALID_PARAMETER);
        }
        // SAFETY: `buffer` holds `size > out.len()` units; the one after the text is zeroed.
        unsafe {
            std::ptr::copy_nonoverlapping(out.as_ptr(), buffer, out.len());
            std::ptr::write_bytes(buffer.add(out.len()), 0, 1);
        }
    }
    out.len() as u32
}


#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CPINFO {
    pub MaxCharSize: u32,
    pub DefaultChar: [u8; 2],
    pub LeadByte: [u8; 12],
}

const NO_LEAD_BYTES: &[u8] = &[];
const LEAD_BYTES_932: &[u8] = &[0x81, 0x9f, 0xe0, 0xfc];
const LEAD_BYTES_DBCS: &[u8] = &[0x81, 0xfe];

/// CP_ACP and CP_OEMCP are what `GetACP`/`GetOEMCP` answer (UTF-8).
fn code_page_info(code_page: u32) -> Option<(u32, &'static [u8])> {
    let code_page = match code_page {
        // SAFETY: plain getters.
        CP_ACP | CP_THREAD_ACP => unsafe { GetACP() },
        // SAFETY: as above.
        CP_OEMCP => unsafe { GetOEMCP() },
        CP_MACCP => 10000,
        cp => cp,
    };
    Some(match code_page {
        CP_UTF8 => (4, NO_LEAD_BYTES),
        CP_UTF7 => (5, NO_LEAD_BYTES),
        932 => (2, LEAD_BYTES_932),
        936 | 949 | 950 => (2, LEAD_BYTES_DBCS),
        437 | 737 | 775 | 850 | 852 | 855 | 857 | 858 | 860..=866 | 869 | 874 | 1250..=1258
        | 10000 | 20127 | 20866 | 21866 | 28591..=28599 | 28603 | 28605 => (1, NO_LEAD_BYTES),
        _ => return None,
    })
}

pub(crate) unsafe extern "win64" fn GetCPInfo(code_page: u32, info: *mut CPINFO) -> BOOL {
    let Some((max, lead)) = code_page_info(code_page).filter(|_| !info.is_null()) else {
        return fail(ERROR_INVALID_PARAMETER);
    };
    let mut lead_bytes = [0u8; 12];
    lead_bytes[..lead.len()].copy_from_slice(lead);
    // SAFETY: caller's writable `CPINFO`.
    unsafe {
        *info = CPINFO {
            MaxCharSize: max,
            DefaultChar: [b'?', 0],
            LeadByte: lead_bytes,
        };
    }
    1
}


#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Locale {
    EnUs,
    Invariant,
}

/// The locale a name names: NULL (`LOCALE_NAME_USER_DEFAULT`), `LOCALE_NAME_SYSTEM_DEFAULT`
/// and `en-US` are en-US; "" is `LOCALE_NAME_INVARIANT`. Other names have no data here.
unsafe fn locale_by_name(name: *const u16) -> Option<Locale> {
    // SAFETY: NULL or a NUL-terminated name.
    let Some(name) = (unsafe { wide_to_string(name) }) else {
        return Some(Locale::EnUs);
    };
    let en_us = ["en-US", "!x-sys-default-locale"];
    if name.is_empty() {
        Some(Locale::Invariant)
    } else if en_us.iter().any(|n| name.eq_ignore_ascii_case(n)) {
        Some(Locale::EnUs)
    } else {
        None
    }
}

const LCMAP_LOWERCASE: u32 = 0x100;
const LCMAP_UPPERCASE: u32 = 0x200;
const LCMAP_SORTKEY: u32 = 0x400;
const LCMAP_BYTEREV: u32 = 0x800;
const LCMAP_LINGUISTIC_CASING: u32 = 0x0100_0000;
const LOCALE_USE_CP_ACP: u32 = 0x4000_0000;
const NORM_IGNORECASE: u32 = 0x1;
const SORTKEY_FLAGS: u32 = 0x3f | 0x1000 | 0x1_0000 | 0x2_0000 | 0x0800_0000 | LCMAP_BYTEREV;

fn single_char(mut chars: impl Iterator<Item = char>) -> Option<char> {
    let c = chars.next()?;
    chars.next().is_none().then_some(c)
}

/// Windows' simple case mapping: one UTF-16 unit to one (a unit whose mapping is longer or
/// leaves the BMP, and a surrogate, stays as it is).
fn map_case(unit: u16, upper: bool) -> u16 {
    let Some(c) = char::from_u32(u32::from(unit)) else {
        return unit;
    };
    let mapped = if upper {
        single_char(c.to_uppercase())
    } else {
        single_char(c.to_lowercase())
    };
    mapped
        .and_then(|m| u16::try_from(u32::from(m)).ok())
        .unwrap_or(unit)
}

/// A sort key whose byte order is `CompareStringEx`'s order: each UTF-16 unit, folded as
/// `CompareStringEx` folds it, as three bytes of 2..=129 (so a shorter string's key sorts
/// first), then Windows' empty diacritic, case and special sections (`01 01 01 01 00`).
fn sort_key(units: &[u16], ignore_case: bool) -> Vec<u8> {
    let mut key = Vec::with_capacity(units.len() * 3 + 5);
    for &u in units {
        let u = if ignore_case && (u16::from(b'a')..=u16::from(b'z')).contains(&u) {
            u - 32
        } else {
            u
        };
        key.extend_from_slice(&[
            (u >> 14) as u8 + 2,
            ((u >> 7) & 0x7f) as u8 + 2,
            (u & 0x7f) as u8 + 2,
        ]);
    }
    key.extend_from_slice(&[1, 1, 1, 1, 0]);
    key
}

pub(crate) unsafe extern "win64" fn LCMapStringEx(
    locale: *const u16,
    flags: u32,
    src: *const u16,
    src_len: c_int,
    dst: *mut u16,
    dst_len: c_int,
    _ver: *const c_void,
    _reserved: *const c_void,
    _sort_handle: isize,
) -> c_int {
    let bad_dst = dst_len < 0 || (dst_len > 0 && dst.is_null());
    if src.is_null() || src_len == 0 || src_len < -1 || bad_dst {
        return fail(ERROR_INVALID_PARAMETER);
    }
    // SAFETY: NULL or a NUL-terminated name.
    if unsafe { locale_by_name(locale) }.is_none() {
        return fail(ERROR_INVALID_PARAMETER);
    }
    let flags = flags & !LOCALE_USE_CP_ACP;
    if std::ptr::eq(src, dst) && flags & !(LCMAP_LOWERCASE | LCMAP_UPPERCASE) != 0 {
        return fail(ERROR_INVALID_FLAGS);
    }
    // SAFETY: `src` holds `src_len` units, or is NUL-terminated (its NUL counted).
    let units = unsafe {
        let len = if src_len < 0 {
            crate::crt::wcslen(src) + 1
        } else {
            src_len as usize
        };
        std::slice::from_raw_parts(src, len)
    };

    if flags & LCMAP_SORTKEY != 0 {
        if flags & !(LCMAP_SORTKEY | SORTKEY_FLAGS) != 0 {
            return fail(ERROR_INVALID_FLAGS);
        }
        // A NUL-terminated string's key stops at its NUL, as `CompareStringEx` does.
        let units = if src_len < 0 {
            &units[..units.len() - 1]
        } else {
            units
        };
        let mut key = sort_key(units, flags & NORM_IGNORECASE != 0);
        if flags & LCMAP_BYTEREV != 0 {
            for pair in key.as_chunks_mut::<2>().0 {
                pair.swap(0, 1);
            }
        }
        return write_units(&key, dst.cast::<u8>(), dst_len);
    }

    let case = flags & (LCMAP_LOWERCASE | LCMAP_UPPERCASE);
    let byterev = flags & LCMAP_BYTEREV != 0;
    let mapping = LCMAP_LOWERCASE | LCMAP_UPPERCASE | LCMAP_LINGUISTIC_CASING | LCMAP_BYTEREV;
    let rest = flags & !mapping;
    // Title case (both) and the kana, width, Chinese and NORM_* mappings are not here.
    if rest != 0 || case == LCMAP_LOWERCASE | LCMAP_UPPERCASE || (case == 0 && !byterev) {
        return fail(ERROR_INVALID_FLAGS);
    }
    let mapped: Vec<u16> = units
        .iter()
        .map(|&u| {
            let u = match case {
                LCMAP_LOWERCASE => map_case(u, false),
                LCMAP_UPPERCASE => map_case(u, true),
                _ => u,
            };
            if byterev { u.swap_bytes() } else { u }
        })
        .collect();
    write_units(&mapped, dst, dst_len)
}

const LOCALE_RETURN_NUMBER: u32 = 0x2000_0000;

enum LocaleValue {
    Text(&'static str),
    Number(u32),
    LangId(u32),
}

const DAY_NAMES: [&str; 7] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
];
const ABBREV_DAY_NAMES: [&str; 7] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
const SHORTEST_DAY_NAMES: [&str; 7] = ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"];
const MONTH_NAMES: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];
const ABBREV_MONTH_NAMES: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

fn locale_value(locale: Locale, lctype: u32) -> Option<LocaleValue> {
    use LocaleValue::{LangId, Number, Text};
    let inv = locale == Locale::Invariant;
    let pick = |en_us, invariant| Text(if inv { invariant } else { en_us });
    let pick_number = |en_us: u32, invariant: u32| Number(if inv { invariant } else { en_us });
    Some(match lctype {
        0x0001 => LangId(if inv { 0x007f } else { LANG_EN_US }), // ILANGUAGE
        0x0009 => LangId(if inv { 0x007f } else { LANG_EN_US }), // IDEFAULTLANGUAGE
        0x000b => Number(437),                              // IDEFAULTCODEPAGE (OEM)
        0x1004 => Number(1252),                             // IDEFAULTANSICODEPAGE
        0x1011 => Number(10000),                            // IDEFAULTMACCODEPAGE
        0x000c => Text(","),                                // SLIST
        0x000d => pick_number(1, 0),                        // IMEASURE (1: U.S.)
        0x000e => Text("."),                                // SDECIMAL
        0x000f => Text(","),                                // STHOUSAND
        0x0010 => Text("3;0"),                              // SGROUPING
        0x0011 => Number(2),                                // IDIGITS
        0x0012 => Number(1),                                // ILZERO
        0x0013 => Text("0123456789"),                       // SNATIVEDIGITS
        0x0014 => pick("$", "\u{a4}"),                      // SCURRENCY
        0x0015 => pick("USD", "XDR"),                       // SINTLSYMBOL
        0x0016 => Text("."),                                // SMONDECIMALSEP
        0x0017 => Text(","),                                // SMONTHOUSANDSEP
        0x0018 => Text("3;0"),                              // SMONGROUPING
        0x0019 => Number(2),                                // ICURRDIGITS
        0x001d => Text("/"),                                // SDATE
        0x001e => Text(":"),                                // STIME
        0x001f => pick("M/d/yyyy", "MM/dd/yyyy"),           // SSHORTDATE
        0x0020 => pick("dddd, MMMM d, yyyy", "dddd, dd MMMM yyyy"), // SLONGDATE
        0x0021 => Number(0),                                // IDATE (M/D/Y)
        0x0022 => pick_number(0, 1),                        // ILDATE
        0x0023 => pick_number(0, 1),                        // ITIME (1: 24-hour)
        0x0028 => Text("AM"),                               // S1159
        0x0029 => Text("PM"),                               // S2359
        0x002a..=0x0030 => Text(DAY_NAMES[(lctype - 0x2a) as usize]), // SDAYNAME1 (Monday)..
        0x0031..=0x0037 => Text(ABBREV_DAY_NAMES[(lctype - 0x31) as usize]),
        0x0038..=0x0043 => Text(MONTH_NAMES[(lctype - 0x38) as usize]),
        0x0044..=0x004f => Text(ABBREV_MONTH_NAMES[(lctype - 0x44) as usize]),
        0x100e | 0x100f => Text(""), // SMONTHNAME13, SABBREVMONTHNAME13
        0x0050 => Text(""),          // SPOSITIVESIGN
        0x0051 => Text("-"),         // SNEGATIVESIGN
        0x0059 => pick("en", "iv"),  // SISO639LANGNAME
        0x005a => pick("US", "IV"),  // SISO3166CTRYNAME
        0x005c => pick("en-US", ""), // SNAME
        0x0060..=0x0066 => Text(SHORTEST_DAY_NAMES[(lctype - 0x60) as usize]),
        0x0067 => pick("eng", "ivl"), // SISO639LANGNAME2
        0x0068 => pick("USA", "ivc"), // SISO3166CTRYNAME2
        0x0072 => pick(
            "English (United States)",
            "Invariant Language (Invariant Country)",
        ),
        0x0079 => pick("h:mm tt", "HH:mm"), // SSHORTTIME
        0x1001 => pick("English", "Invariant Language"), // SENGLISHLANGUAGENAME
        0x1002 => pick("United States", "Invariant Country"), // SENGLISHCOUNTRYNAME
        0x1003 => pick("h:mm:ss tt", "HH:mm:ss"), // STIMEFORMAT
        0x1006 => pick("MMMM yyyy", "yyyy MMMM"), // SYEARMONTH
        0x1009 => Number(1),          // ICALENDARTYPE (Gregorian)
        0x100a => pick_number(1, 9),  // IPAPERSIZE (letter / A4)
        0x100c => Number(6),          // IFIRSTDAYOFWEEK (Sunday)
        0x100d => Number(0),          // IFIRSTWEEKOFYEAR
        0x1010 => Number(1),          // INEGNUMBER
        0x1014 => Number(1),          // IDIGITSUBSTITUTION
        _ => return None,
    })
}

pub(crate) unsafe extern "win64" fn GetLocaleInfoEx(
    name: *const u16,
    lctype: u32,
    buf: *mut u16,
    len: c_int,
) -> c_int {
    // SAFETY: NULL or a NUL-terminated name.
    let Some(locale) = (unsafe { locale_by_name(name) }) else {
        return fail(ERROR_INVALID_PARAMETER);
    };
    if len < 0 || (len > 0 && buf.is_null()) {
        return fail(ERROR_INVALID_PARAMETER);
    }
    // The high word holds flags (NOUSEROVERRIDE, USE_CP_ACP, RETURN_NUMBER, ...).
    let Some(value) = locale_value(locale, lctype & 0xffff) else {
        return fail(ERROR_INVALID_FLAGS);
    };
    let units = match (value, lctype & LOCALE_RETURN_NUMBER != 0) {
        (LocaleValue::Text(_), true) => return fail(ERROR_INVALID_FLAGS),
        (LocaleValue::Number(n) | LocaleValue::LangId(n), true) => vec![n as u16, (n >> 16) as u16],
        (LocaleValue::Text(s), false) => wide_nul(s),
        (LocaleValue::Number(n), false) => wide_nul(&n.to_string()),
        (LocaleValue::LangId(n), false) => wide_nul(&format!("{n:04x}")),
    };
    write_units(&units, buf, len)
}

// GetStringTypeW: ASCII and Latin-1 as Windows' tables have them; past Latin-1 from Rust's
// char properties and the main punctuation and format blocks (unassigned code points read as
// defined, combining marks as letters where Unicode counts them alphabetic).

const CT_CTYPE1: u32 = 1;
const CT_CTYPE2: u32 = 2;
const CT_CTYPE3: u32 = 4;

const C1_UPPER: u16 = 0x1;
const C1_LOWER: u16 = 0x2;
const C1_DIGIT: u16 = 0x4;
const C1_SPACE: u16 = 0x8;
const C1_PUNCT: u16 = 0x10;
const C1_CNTRL: u16 = 0x20;
const C1_BLANK: u16 = 0x40;
const C1_XDIGIT: u16 = 0x80;
const C1_ALPHA: u16 = 0x100;
const C1_DEFINED: u16 = 0x200;

const C2_LEFTTORIGHT: u16 = 1;
const C2_RIGHTTOLEFT: u16 = 2;
const C2_EUROPENUMBER: u16 = 3;
const C2_EUROPESEPARATOR: u16 = 4;
const C2_EUROPETERMINATOR: u16 = 5;
const C2_ARABICNUMBER: u16 = 6;
const C2_COMMONSEPARATOR: u16 = 7;
const C2_BLOCKSEPARATOR: u16 = 8;
const C2_SEGMENTSEPARATOR: u16 = 9;
const C2_WHITESPACE: u16 = 10;
const C2_OTHERNEUTRAL: u16 = 11;

const C3_NONSPACING: u16 = 0x1;
const C3_DIACRITIC: u16 = 0x2;
const C3_SYMBOL: u16 = 0x8;
const C3_KATAKANA: u16 = 0x10;
const C3_HIRAGANA: u16 = 0x20;
const C3_HALFWIDTH: u16 = 0x40;
const C3_FULLWIDTH: u16 = 0x80;
const C3_IDEOGRAPH: u16 = 0x100;
const C3_LEXICAL: u16 = 0x400;
const C3_HIGHSURROGATE: u16 = 0x800;
const C3_LOWSURROGATE: u16 = 0x1000;
const C3_ALPHA: u16 = 0x8000;

fn is_format(u: u16) -> bool {
    matches!(
        u,
        0xad | 0x600..=0x605
            | 0x61c
            | 0x6dd
            | 0x70f
            | 0x8e2
            | 0x180e
            | 0x200b..=0x200f
            | 0x202a..=0x202e
            | 0x2060..=0x2064
            | 0x2066..=0x206f
            | 0xfeff
            | 0xfff9..=0xfffb
    )
}

fn is_punctuation(u: u16) -> bool {
    matches!(
        u,
        0x37e | 0x387 | 0x55a..=0x55f | 0x589 | 0x58a | 0x5be | 0x5c0 | 0x5c3 | 0x5c6
            | 0x5f3 | 0x5f4 | 0x609 | 0x60a | 0x60c | 0x60d | 0x61b | 0x61d..=0x61f
            | 0x66a..=0x66d | 0x6d4 | 0x700..=0x70d | 0x964 | 0x965 | 0x970 | 0xe4f
            | 0xe5a | 0xe5b | 0x2010..=0x2027 | 0x2030..=0x2043 | 0x2045..=0x2051
            | 0x2053..=0x205e | 0x207d | 0x207e | 0x208d | 0x208e | 0x2308..=0x230b
            | 0x2329 | 0x232a | 0x2768..=0x2775 | 0x27c5 | 0x27c6 | 0x27e6..=0x27ef
            | 0x2983..=0x2998 | 0x29d8..=0x29db | 0x29fc | 0x29fd | 0x2e00..=0x2e2e
            | 0x2e30..=0x2e4f | 0x3001..=0x3003 | 0x3008..=0x3011 | 0x3014..=0x301f
            | 0x3030 | 0x303d | 0x30a0 | 0x30fb | 0xfe10..=0xfe19 | 0xfe30..=0xfe52
            | 0xfe54..=0xfe61 | 0xfe63 | 0xfe68 | 0xfe6a | 0xfe6b | 0xff01..=0xff03
            | 0xff05..=0xff0a | 0xff0c..=0xff0f | 0xff1a | 0xff1b | 0xff1f | 0xff20
            | 0xff3b..=0xff3d | 0xff3f | 0xff5b | 0xff5d | 0xff5f..=0xff65
    )
}

fn is_noncharacter(u: u16) -> bool {
    matches!(u, 0xfdd0..=0xfdef | 0xfffe | 0xffff)
}

/// Latin-1 letters whose canonical decomposition starts with an ASCII letter: Windows gives
/// them that letter's types too (so `é` is a hex digit, as `e` is).
fn decomposes_from_ascii(u: u16) -> bool {
    matches!(
        u,
        0xc0..=0xc5 | 0xc7..=0xcf | 0xd1..=0xd6 | 0xd9..=0xdd | 0xe0..=0xe5 | 0xe7..=0xef
            | 0xf1..=0xf6 | 0xf9..=0xfd | 0xff
    )
}

fn ascii_base(u: u16) -> u16 {
    let lower = u >= 0xe0;
    let base = match u | 0x20 {
        0xe0..=0xe5 => b'a',
        0xe7 => b'c',
        0xe8..=0xeb => b'e',
        0xec..=0xef => b'i',
        0xf1 => b'n',
        0xf2..=0xf6 => b'o',
        0xf9..=0xfc => b'u',
        _ => b'y',
    };
    u16::from(if lower { base } else { base.to_ascii_uppercase() })
}

fn ctype1(u: u16) -> u16 {
    const D: u16 = C1_DEFINED;
    match u {
        0x09 => D | C1_CNTRL | C1_SPACE | C1_BLANK,
        0x0a..=0x0d | 0x85 => D | C1_CNTRL | C1_SPACE,
        0x00..=0x1f | 0x7f..=0x9f => D | C1_CNTRL,
        0x20 | 0xa0 | 0x3000 => D | C1_SPACE | C1_BLANK,
        0x30..=0x39 => D | C1_DIGIT | C1_XDIGIT,
        0x41..=0x46 => D | C1_ALPHA | C1_UPPER | C1_XDIGIT,
        0x47..=0x5a | 0xc6 | 0xd0 | 0xd8 | 0xde => D | C1_ALPHA | C1_UPPER,
        0x61..=0x66 => D | C1_ALPHA | C1_LOWER | C1_XDIGIT,
        0x67..=0x7a | 0xdf | 0xe6 | 0xf0 | 0xf8 | 0xfe => D | C1_ALPHA | C1_LOWER,
        0x21..=0x7e => D | C1_PUNCT,
        // Latin-1 signs are all punctuation to Windows, some more as well.
        0xaa | 0xb5 | 0xba => D | C1_PUNCT | C1_ALPHA | C1_LOWER,
        0xad => D | C1_PUNCT | C1_CNTRL,
        0xb2 | 0xb3 | 0xb9 => D | C1_PUNCT | C1_DIGIT,
        0xa1..=0xbf | 0xd7 | 0xf7 => D | C1_PUNCT,
        _ if decomposes_from_ascii(u) => ctype1(ascii_base(u)),
        0xd800..=0xdfff => D,
        0x2028 | 0x2029 => D | C1_SPACE,
        0xfeff => D | C1_CNTRL | C1_BLANK,
        0xff10..=0xff19 => D | C1_DIGIT | C1_XDIGIT,
        0xff21..=0xff26 => D | C1_ALPHA | C1_UPPER | C1_XDIGIT,
        0xff41..=0xff46 => D | C1_ALPHA | C1_LOWER | C1_XDIGIT,
        _ if is_noncharacter(u) => 0,
        _ if is_format(u) => D | C1_CNTRL,
        _ if is_punctuation(u) => D | C1_PUNCT,
        _ => {
            let Some(c) = char::from_u32(u32::from(u)) else {
                return 0;
            };
            if c.is_whitespace() {
                D | C1_SPACE | C1_BLANK
            } else if c.is_alphabetic() {
                let (upper, lower) = (c.is_uppercase(), c.is_lowercase());
                // Titlecase letters (`ǅ`) are both.
                let title = !upper
                    && !lower
                    && single_char(c.to_uppercase()) != Some(c)
                    && single_char(c.to_lowercase()) != Some(c);
                let mut t = D | C1_ALPHA;
                if upper || title {
                    t |= C1_UPPER;
                }
                if lower || title {
                    t |= C1_LOWER;
                }
                t
            } else if c.is_numeric() {
                D | C1_DIGIT
            } else {
                D
            }
        }
    }
}

fn ctype2(u: u16) -> u16 {
    match u {
        0x09 | 0x0b | 0x1f => C2_SEGMENTSEPARATOR,
        0x0a | 0x0d | 0x1c..=0x1e | 0x85 | 0x2029 => C2_BLOCKSEPARATOR,
        0x0c | 0x20 | 0x2028 => C2_WHITESPACE,
        0x00..=0x1f | 0x7f..=0x9f | 0xad => 0,
        0x23..=0x25 | 0xa2..=0xa5 | 0xb0 | 0xb1 => C2_EUROPETERMINATOR,
        0x2b | 0x2d => C2_EUROPESEPARATOR,
        0x2c | 0x2e | 0x2f | 0x3a | 0xa0 => C2_COMMONSEPARATOR,
        0x30..=0x39 | 0xb2 | 0xb3 | 0xb9 => C2_EUROPENUMBER,
        0x41..=0x5a | 0x61..=0x7a | 0xaa | 0xb5 | 0xba => C2_LEFTTORIGHT,
        0xc0..=0xd6 | 0xd8..=0xf6 | 0xf8..=0xff => C2_LEFTTORIGHT,
        0x21..=0xbf | 0xd7 | 0xf7 => C2_OTHERNEUTRAL,
        0xd800..=0xdfff | 0x200e => C2_LEFTTORIGHT,
        0x200f => C2_RIGHTTOLEFT,
        0x0660..=0x0669 | 0x066b | 0x066c | 0x0600..=0x0605 => C2_ARABICNUMBER,
        0x06f0..=0x06f9 | 0x2070 | 0x2074..=0x2079 | 0x2080..=0x2089 | 0xff10..=0xff19 => {
            C2_EUROPENUMBER
        }
        0x202a..=0x202e | 0x2066..=0x2069 => C2_OTHERNEUTRAL,
        _ if is_noncharacter(u) || is_format(u) => 0,
        _ => {
            let Some(c) = char::from_u32(u32::from(u)) else {
                return 0;
            };
            let rtl = matches!(u, 0x0590..=0x08ff | 0xfb1d..=0xfdff | 0xfe70..=0xfefe);
            if c.is_whitespace() {
                C2_WHITESPACE
            } else if c.is_alphanumeric() {
                if rtl { C2_RIGHTTOLEFT } else { C2_LEFTTORIGHT }
            } else {
                C2_OTHERNEUTRAL
            }
        }
    }
}

fn ctype3(u: u16) -> u16 {
    const SH: u16 = C3_SYMBOL | C3_HALFWIDTH;
    const LEX: u16 = C3_LEXICAL | C3_HALFWIDTH;
    match u {
        0x09..=0x0d => C3_SYMBOL,
        0x00..=0x1f | 0x7f..=0x9f => 0,
        0x30..=0x39 => C3_HALFWIDTH,
        0x41..=0x5a | 0x61..=0x7a => C3_ALPHA | C3_HALFWIDTH,
        // ASCII signs: symbols, but `'` and `-` are only lexical.
        0x27 | 0x2d => LEX,
        0x22 | 0x24 | 0x2f | 0x3d | 0x40 | 0x5c | 0x5f | 0x7e => SH | LEX,
        0x5e | 0x60 => SH | LEX | C3_DIACRITIC,
        0x20..=0x7e => SH,
        0xa2 | 0xa3 | 0xa5 | 0xa6 | 0xac => SH,
        0xa8 | 0xb4 | 0xb8 => C3_SYMBOL | C3_LEXICAL | C3_DIACRITIC,
        0xaf => SH | C3_LEXICAL | C3_DIACRITIC,
        0xad => C3_SYMBOL | C3_LEXICAL,
        0xb7 => C3_SYMBOL | C3_DIACRITIC,
        0xaa | 0xba => C3_ALPHA | C3_LEXICAL,
        0xb5 | 0xc6 | 0xd0 | 0xde | 0xdf | 0xe6 | 0xf0 | 0xfe => C3_ALPHA,
        0xd8 | 0xf8 => C3_ALPHA | C3_NONSPACING | C3_DIACRITIC,
        0xb2 | 0xb3 | 0xb9 | 0xbc..=0xbe => 0,
        0xa0..=0xbf | 0xd7 | 0xf7 => C3_SYMBOL,
        _ if decomposes_from_ascii(u) => C3_ALPHA | C3_HALFWIDTH | C3_NONSPACING,
        0xd800..=0xdbff => C3_HIGHSURROGATE,
        0xdc00..=0xdfff => C3_LOWSURROGATE,
        0x0300..=0x036f => C3_NONSPACING | C3_DIACRITIC,
        0x3041..=0x3096 | 0x309d..=0x309f => C3_HIRAGANA | C3_ALPHA,
        0x30a1..=0x30fa | 0x30fd..=0x30ff => C3_KATAKANA | C3_ALPHA,
        0xff66..=0xff9d => C3_KATAKANA | C3_HALFWIDTH | C3_ALPHA,
        0x3400..=0x4dbf | 0x4e00..=0x9fff | 0xf900..=0xfaff => C3_IDEOGRAPH | C3_ALPHA,
        0xff01..=0xff5e => {
            let alpha = char::from_u32(u32::from(u)).is_some_and(char::is_alphabetic);
            C3_FULLWIDTH | if alpha { C3_ALPHA } else { 0 }
        }
        _ => {
            let alpha = char::from_u32(u32::from(u)).is_some_and(char::is_alphabetic);
            if alpha && !is_noncharacter(u) { C3_ALPHA } else { 0 }
        }
    }
}

pub(crate) unsafe extern "win64" fn GetStringTypeW(
    info_type: u32,
    src: *const u16,
    count: c_int,
    types: *mut u16,
) -> BOOL {
    let classify: fn(u16) -> u16 = match info_type {
        CT_CTYPE1 => ctype1,
        CT_CTYPE2 => ctype2,
        CT_CTYPE3 => ctype3,
        _ => {
            return fail(ERROR_INVALID_PARAMETER);
        }
    };
    if src.is_null() || types.is_null() || count < -1 {
        return fail(ERROR_INVALID_PARAMETER);
    }
    // SAFETY: `src` holds `count` units or is NUL-terminated (its NUL typed too); `types`
    // holds as many.
    unsafe {
        let len = if count == -1 {
            crate::crt::wcslen(src) + 1
        } else {
            count as usize
        };
        for i in 0..len {
            *types.add(i) = classify(*src.add(i));
        }
    }
    1
}


fn fill_random(mut out: &mut [u8]) -> bool {
    while !out.is_empty() {
        // SAFETY: Linux `getrandom` into valid mutable slice.
        let n = unsafe { libc::getrandom(out.as_mut_ptr().cast(), out.len(), 0) };
        if n < 0 {
            if std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return false;
        }
        out = &mut out[n as usize..];
    }
    true
}

pub(crate) unsafe extern "win64" fn BCryptGenRandom(
    _alg: HANDLE,
    buf: *mut u8,
    len: u32,
    _flags: u32,
) -> NTSTATUS {
    if buf.is_null() && len > 0 {
        return STATUS_INVALID_PARAMETER;
    }
    if len == 0 {
        return STATUS_SUCCESS;
    }
    // SAFETY: caller promises `buf` is writable for `len` bytes.
    let slice = unsafe { std::slice::from_raw_parts_mut(buf, len as usize) };
    // `getrandom(2)` writes into the title's buffer: write-watched card pages are opened for it.
    let _opened = pengvin_linux::mem::dirty::open(buf as usize, len as usize);
    if fill_random(slice) {
        STATUS_SUCCESS
    } else {
        STATUS_INVALID_PARAMETER
    }
}

/// # Safety
/// `buf` is writable for `len` bytes.
pub(crate) unsafe extern "win64" fn ProcessPrng(buf: *mut u8, len: usize) -> BOOL {
    if len == 0 {
        return 1;
    }
    if buf.is_null() {
        return 0;
    }
    // SAFETY: the caller's promise.
    let slice = unsafe { std::slice::from_raw_parts_mut(buf, len) };
    // As in `BCryptGenRandom`.
    let _opened = pengvin_linux::mem::dirty::open(buf as usize, len);
    BOOL::from(fill_random(slice))
}

/// The desktop's Direct3D 12, which is not here: the title's own is `d3d12_xs.dll`, whose objects
/// have other method tables. The answer is a Windows machine's whose adapter cannot do it.
///
/// # Safety
/// `device` is null or valid to write a pointer.
pub(crate) unsafe extern "win64" fn D3D12CreateDevice(
    _adapter: *mut c_void,
    minimum_feature_level: u32,
    _iid: *const crate::com::Guid,
    device: *mut *mut c_void,
) -> i32 {
    const DXGI_ERROR_UNSUPPORTED: i32 = 0x887A_0004_u32 as i32;
    if !device.is_null() {
        // SAFETY: checked non-null; the caller promises the rest.
        unsafe { device.write(std::ptr::null_mut()) };
    }
    tracing::info!(
        minimum_feature_level = format_args!("{minimum_feature_level:#x}"),
        "D3D12CreateDevice: there is no desktop Direct3D 12 here, answered unsupported"
    );
    DXGI_ERROR_UNSUPPORTED
}

#[derive(Clone, Copy)]
enum BcryptAlg {
    Rng,
    Sha256,
}

static NEXT_BCRYPT: AtomicUsize = AtomicUsize::new(0x5000_0000);
static BCRYPT_ALGS: LazyLock<Mutex<HashMap<usize, BcryptAlg>>> = LazyLock::new(Mutex::default);
static BCRYPT_HASHES: LazyLock<Mutex<HashMap<usize, Sha256>>> = LazyLock::new(Mutex::default);

fn is_sha256(alg: HANDLE) -> bool {
    matches!(locked(&BCRYPT_ALGS).get(&(alg as usize)), Some(BcryptAlg::Sha256))
}

pub(crate) unsafe extern "win64" fn BCryptOpenAlgorithmProvider(
    out: *mut HANDLE,
    alg_id: *const u16,
    _impl: *const u16,
    _flags: u32,
) -> NTSTATUS {
    if out.is_null() || alg_id.is_null() {
        return STATUS_INVALID_PARAMETER;
    }
    // SAFETY: NUL-terminated UTF-16 algorithm id.
    let Some(name) = (unsafe { wide_to_string(alg_id) }) else {
        return STATUS_INVALID_PARAMETER;
    };
    let alg = match name.to_ascii_uppercase().as_str() {
        "RNG" => BcryptAlg::Rng,
        "SHA256" => BcryptAlg::Sha256,
        _ => return STATUS_NOT_SUPPORTED,
    };
    let id = NEXT_BCRYPT.fetch_add(4, Ordering::Relaxed);
    locked(&BCRYPT_ALGS).insert(id, alg);
    // SAFETY: caller's writable handle pointer.
    unsafe { *out = id as HANDLE };
    STATUS_SUCCESS
}

pub(crate) unsafe extern "win64" fn BCryptCloseAlgorithmProvider(alg: HANDLE, _flags: u32) -> NTSTATUS {
    match locked(&BCRYPT_ALGS).remove(&(alg as usize)) {
        Some(_) => STATUS_SUCCESS,
        None => STATUS_INVALID_HANDLE,
    }
}

pub(crate) unsafe extern "win64" fn BCryptGetProperty(
    obj: HANDLE,
    prop: *const u16,
    out: *mut u8,
    out_len: u32,
    written: *mut u32,
    _flags: u32,
) -> NTSTATUS {
    if prop.is_null() || written.is_null() {
        return STATUS_INVALID_PARAMETER;
    }
    if !is_sha256(obj) {
        return STATUS_INVALID_HANDLE;
    }
    // SAFETY: NUL-terminated UTF-16 property name.
    let Some(name) = (unsafe { wide_to_string(prop) }) else {
        return STATUS_INVALID_PARAMETER;
    };
    let val: u32 = match name.as_str() {
        "HashDigestLength" => 32,
        "ObjectLength" => 128,
        _ => return STATUS_NOT_SUPPORTED,
    };
    // SAFETY: caller's writable pointers.
    unsafe {
        *written = 4;
        if !out.is_null() && out_len >= 4 {
            std::ptr::copy_nonoverlapping(val.to_le_bytes().as_ptr(), out, 4);
        }
    }
    STATUS_SUCCESS
}

pub(crate) unsafe extern "win64" fn BCryptCreateHash(
    alg: HANDLE,
    out: *mut HANDLE,
    _obj_buf: *mut u8,
    _obj_len: u32,
    _secret: *const u8,
    _secret_len: u32,
    _flags: u32,
) -> NTSTATUS {
    if out.is_null() {
        return STATUS_INVALID_PARAMETER;
    }
    if !is_sha256(alg) {
        return STATUS_INVALID_HANDLE;
    }
    let id = NEXT_BCRYPT.fetch_add(4, Ordering::Relaxed);
    locked(&BCRYPT_HASHES).insert(id, Sha256::new());
    // SAFETY: caller's writable handle pointer.
    unsafe { *out = id as HANDLE };
    STATUS_SUCCESS
}

pub(crate) unsafe extern "win64" fn BCryptHashData(
    hash: HANDLE,
    input: *const u8,
    len: u32,
    _flags: u32,
) -> NTSTATUS {
    if input.is_null() && len > 0 {
        return STATUS_INVALID_PARAMETER;
    }
    let mut table = locked(&BCRYPT_HASHES);
    let Some(state) = table.get_mut(&(hash as usize)) else {
        return STATUS_INVALID_HANDLE;
    };
    if len > 0 {
        // SAFETY: caller promises `input` is readable for `len` bytes.
        state.update(unsafe { std::slice::from_raw_parts(input, len as usize) });
    }
    STATUS_SUCCESS
}

pub(crate) unsafe extern "win64" fn BCryptFinishHash(
    hash: HANDLE,
    out: *mut u8,
    len: u32,
    _flags: u32,
) -> NTSTATUS {
    if out.is_null() || len < 32 {
        return STATUS_INVALID_PARAMETER;
    }
    let mut table = locked(&BCRYPT_HASHES);
    let Some(state) = table.remove(&(hash as usize)) else {
        return STATUS_INVALID_HANDLE;
    };
    let digest = state.finalize();
    // SAFETY: `len >= 32`.
    unsafe { std::ptr::copy_nonoverlapping(digest.as_ptr(), out, 32) };
    STATUS_SUCCESS
}

stubs! {
    fn BCryptDestroyHash(hash: HANDLE) -> NTSTATUS = {
        locked(&BCRYPT_HASHES).remove(&(hash as usize));
        STATUS_SUCCESS
    };
    fn CoInitialize(_reserved: *mut c_void) -> HRESULT = S_OK;
    fn CoInitializeEx(_reserved: *mut c_void, _coinit: u32) -> HRESULT = S_OK;
    fn CoUninitialize();
    fn RoInitialize(_init_type: c_int) -> HRESULT = S_OK;
    fn RoUninitialize();
    fn CoTaskMemAlloc(size: usize) -> *mut c_void = unsafe { crate::crt::malloc(size) };
    fn CoTaskMemRealloc(ptr: *mut c_void, size: usize) -> *mut c_void =
        unsafe { crate::crt::realloc(ptr, size) };
    fn CoTaskMemFree(ptr: *mut c_void) = unsafe { crate::crt::free(ptr) };
}

pub(crate) unsafe extern "win64" fn CoCreateGuid(out: *mut Guid) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let mut bytes = [0u8; 16];
    if !fill_random(&mut bytes) {
        return E_INVALIDARG;
    }
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    // SAFETY: caller's writable `GUID`.
    unsafe {
        *out = Guid::from_fields(
            u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            u16::from_le_bytes(bytes[4..6].try_into().unwrap()),
            u16::from_le_bytes(bytes[6..8].try_into().unwrap()),
            bytes[8..16].try_into().unwrap(),
        );
    }
    S_OK
}

pub(crate) unsafe extern "win64" fn StringFromGUID2(
    guid: *const Guid,
    out: *mut u16,
    cap: c_int,
) -> c_int {
    if guid.is_null() || out.is_null() || cap < 39 {
        return 0;
    }
    // SAFETY: readable `guid`.
    let Guid { data1, data2, data3, data4 } = unsafe { *guid };
    let [hi, lo, node @ ..] = data4;
    let node: String = node.iter().map(|b| format!("{b:02X}")).collect();
    let text = format!("{{{data1:08X}-{data2:04X}-{data3:04X}-{hi:02X}{lo:02X}-{node}}}");
    write_units(&wide_nul(&text), out, cap)
}

/// `PROPVARIANT` (24 bytes on x64): the type, three reserved words, then the value, whose
/// counted forms (`CA*`, `BLOB`) are a `u32` count at 8 and a pointer at 16.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PROPVARIANT {
    pub vt: u16,
    pub reserved: [u16; 3],
    pub value: [u64; 2],
}

const STG_E_INVALIDPARAMETER: HRESULT = 0x8003_0057_u32 as i32;

const VT_BSTR: u16 = 8;
const VT_DISPATCH: u16 = 9;
const VT_VARIANT: u16 = 12;
const VT_UNKNOWN: u16 = 13;
const VT_LPSTR: u16 = 30;
const VT_LPWSTR: u16 = 31;
const VT_BLOB: u16 = 65;
const VT_STREAM: u16 = 66;
const VT_STORAGE: u16 = 67;
const VT_STREAMED_OBJECT: u16 = 68;
const VT_STORED_OBJECT: u16 = 69;
const VT_BLOB_OBJECT: u16 = 70;
const VT_CF: u16 = 71;
const VT_CLSID: u16 = 72;
const VT_VECTOR: u16 = 0x1000;
const VT_ARRAY: u16 = 0x2000;

fn propvariant_type_valid(vt: u16) -> bool {
    let scalar = matches!(vt, 0..=11 | 13 | 14 | 16..=23);
    let pointer = matches!(vt, VT_LPSTR | VT_LPWSTR | VT_BLOB..=VT_CLSID) || vt == 64;
    let vector = vt & VT_VECTOR != 0
        && matches!(vt & !VT_VECTOR, 2..=8 | 10..=12 | 16..=21 | 30 | 31 | 64 | 71 | 72);
    let array = vt & VT_ARRAY != 0 && matches!(vt & !VT_ARRAY, 2..=14 | 16..=19 | 22 | 23);
    scalar || pointer || vector || array
}

unsafe fn release(obj: *mut c_void) {
    if obj.is_null() {
        return;
    }
    // SAFETY: a COM object: its first word is its vtable.
    unsafe {
        let vtable = *obj.cast::<*const usize>();
        let release =
            std::mem::transmute::<usize, extern "win64" fn(*mut c_void) -> u32>(*vtable.add(2));
        release(obj);
    }
}

/// `PropVariantClear` (combase): frees what the value owns by its type, then zeroes it (type
/// VT_EMPTY). An unknown type is zeroed too, with STG_E_INVALIDPARAMETER, as Windows does.
/// BSTRs and SAFEARRAYs are left alone: nothing here allocates them (no `SysAllocString` or
/// `SafeArrayCreate`), so there is no allocator to give them back to.
pub(crate) unsafe extern "win64" fn PropVariantClear(pv: *mut PROPVARIANT) -> HRESULT {
    if pv.is_null() {
        return S_OK;
    }
    // SAFETY: caller's `PROPVARIANT`.
    let var = unsafe { &mut *pv };
    let vt = var.vt;
    if !propvariant_type_valid(vt) {
        *var = PROPVARIANT::default();
        return STG_E_INVALIDPARAMETER;
    }
    let ptr = var.value[0] as *mut c_void;
    let count = var.value[0] as u32 as usize;
    let elems = var.value[1] as *mut c_void;
    // SAFETY: the value is what its type says, allocated with CoTaskMemAlloc where it owns
    // memory.
    unsafe {
        match vt {
            VT_DISPATCH | VT_UNKNOWN | VT_STREAM | VT_STORAGE | VT_STREAMED_OBJECT
            | VT_STORED_OBJECT => release(ptr),
            VT_LPSTR | VT_LPWSTR | VT_CLSID => CoTaskMemFree(ptr),
            VT_BLOB | VT_BLOB_OBJECT => CoTaskMemFree(elems),
            VT_CF => {
                if !ptr.is_null() {
                    CoTaskMemFree(*ptr.cast::<*mut c_void>().add(1));
                    CoTaskMemFree(ptr);
                }
            }
            _ if vt & VT_VECTOR != 0 => {
                match vt & !VT_VECTOR {
                    VT_VARIANT => {
                        for i in 0..count {
                            PropVariantClear(elems.cast::<PROPVARIANT>().add(i));
                        }
                    }
                    VT_LPSTR | VT_LPWSTR => {
                        for i in 0..count {
                            CoTaskMemFree(*elems.cast::<*mut c_void>().add(i));
                        }
                    }
                    VT_CF => {
                        // CLIPDATA is 16 bytes: its data pointer at 8.
                        for i in 0..count {
                            CoTaskMemFree(*elems.cast::<*mut c_void>().add(i * 2 + 1));
                        }
                    }
                    _ => {}
                }
                CoTaskMemFree(elems);
            }
            VT_BSTR => {}
            _ => {}
        }
    }
    *var = PROPVARIANT::default();
    S_OK
}


pub(crate) unsafe extern "win64" fn EventRegister(
    _provider: *const Guid,
    _cb: *const c_void,
    _ctx: *mut c_void,
    handle: *mut u64,
) -> u32 {
    if !handle.is_null() {
        // SAFETY: caller's writable handle pointer.
        unsafe { *handle = 1 };
    }
    ERROR_SUCCESS
}

stubs! {
    fn EventUnregister(_handle: u64) -> u32 = ERROR_SUCCESS;
    fn EventWrite(_handle: u64, _desc: *const c_void, _count: u32, _data: *const c_void) -> u32 =
        ERROR_SUCCESS;
    fn EventWriteTransfer(
        _handle: u64,
        _desc: *const c_void,
        _act: *const Guid,
        _rel: *const Guid,
        _count: u32,
        _data: *const c_void,
    ) -> u32 = ERROR_SUCCESS;
    fn EventEnabled(_handle: u64, _desc: *const c_void) -> u8 = 0;
    fn EventProviderEnabled(_handle: u64, _level: u8, _kw: u64) -> u8 = 0;
    fn EventSetInformation(_handle: u64, _class: u32, _info: *const c_void, _len: u32) -> u32 =
        ERROR_SUCCESS;
    fn GetAdaptersAddresses(
        _family: u32,
        _flags: u32,
        _reserved: *mut c_void,
        _addrs: *mut c_void,
        _size: *mut u32,
    ) -> u32 = ERROR_NO_DATA;
}

// WinHTTP offline, as the Wine path's network guard leaves it (`pengvin-hle` `net`): a session
// opens, no proxy is used, and a connection to any server fails with
// `ERROR_WINHTTP_CANNOT_CONNECT`, so no connect or request handle ever exists.

const WINHTTP_ACCESS_TYPE_NO_PROXY: u32 = 1;
const WINHTTP_FLAG_ASYNC: u32 = 0x1000_0000;
const WINHTTP_OPTION_CONTEXT_VALUE: u32 = 45;
const WINHTTP_OPTION_PROXY: u32 = 38;
const WINHTTP_CALLBACK_STATUS_HANDLE_CLOSING: u32 = 0x0000_0800;
const WINHTTP_CALLBACK_STATUS_HEADERS_AVAILABLE: u32 = 0x0002_0000;
const WINHTTP_CALLBACK_STATUS_DATA_AVAILABLE: u32 = 0x0004_0000;
const WINHTTP_CALLBACK_STATUS_READ_COMPLETE: u32 = 0x0008_0000;
const WINHTTP_CALLBACK_STATUS_WRITE_COMPLETE: u32 = 0x0010_0000;
const WINHTTP_CALLBACK_STATUS_SENDREQUEST_COMPLETE: u32 = 0x0040_0000;
const WINHTTP_QUERY_CONTENT_TYPE: u32 = 1;
const WINHTTP_QUERY_CONTENT_LENGTH: u32 = 5;
const WINHTTP_QUERY_STATUS_CODE: u32 = 19;
const WINHTTP_QUERY_STATUS_TEXT: u32 = 20;
const WINHTTP_QUERY_RAW_HEADERS_CRLF: u32 = 22;
const WINHTTP_QUERY_FLAG_NUMBER: u32 = 0x2000_0000;
const WINHTTP_QUERY_MODIFIER_MASK: u32 = 0xFFFF_0000;

type WinHttpCallback = unsafe extern "win64" fn(HANDLE, usize, u32, *mut c_void, u32);

#[derive(Default)]
enum HttpKind {
    #[default]
    Session,
    Connect,
    Request(HttpRequest),
}

impl HttpKind {
    fn is_session(&self) -> bool {
        matches!(self, Self::Session)
    }

    fn is_connect(&self) -> bool {
        matches!(self, Self::Connect)
    }

    fn is_request(&self) -> bool {
        matches!(self, Self::Request(_))
    }
}

#[derive(Clone, Copy, Default)]
struct HttpEvents {
    async_mode: bool,
    callback: usize,
    notify: u32,
}

#[derive(Default)]
struct HttpHandle {
    kind: HttpKind,
    events: HttpEvents,
    context: usize,
    options: HashMap<u32, Vec<u8>>,
}

impl HttpHandle {
    fn request(&mut self) -> Option<&mut HttpRequest> {
        match &mut self.kind {
            HttpKind::Request(req) => Some(req),
            _ => None,
        }
    }
}

struct HttpRequest {
    state_home: std::path::PathBuf,
    verb: String,
    object: String,
    req_body: Vec<u8>,
    total_len: usize,
    status_code: u16,
    resp_body: Vec<u8>,
    resp_pos: usize,
    dispatched: bool,
}

static HTTP_HANDLES: LazyLock<Mutex<HashMap<usize, HttpHandle>>> = LazyLock::new(Mutex::default);
static NEXT_HTTP_HANDLE: AtomicUsize = AtomicUsize::new(0x5100_0000);

fn insert_http_handle(handle: HttpHandle) -> HANDLE {
    let key = NEXT_HTTP_HANDLE.fetch_add(4, Ordering::Relaxed);
    locked(&HTTP_HANDLES).insert(key, handle);
    key as HANDLE
}

fn http_events(handle: HANDLE, kind: fn(&HttpKind) -> bool) -> Option<HttpEvents> {
    locked(&HTTP_HANDLES).get(&(handle as usize)).filter(|h| kind(&h.kind)).map(|h| h.events)
}

fn is_any_http_handle(handle: HANDLE) -> bool {
    locked(&HTTP_HANDLES).contains_key(&(handle as usize))
}

fn dispatch_achievements_request(req: &mut HttpRequest) {
    if req.dispatched {
        return;
    }
    req.dispatched = true;
    let verb = req.verb.to_ascii_uppercase();
    let (status, body) = crate::achievements::xsapi_request(&req.state_home, &verb, &req.req_body);
    tracing::info!(
        verb = %verb,
        object = %req.object,
        status,
        resp_bytes = body.len(),
        "achievements: virtual WinHTTP response"
    );
    req.status_code = status;
    req.resp_body = body.into_bytes();
    req.resp_pos = 0;
}

#[derive(Clone, Copy)]
enum WinHttpInfo {
    Empty,
    Value(usize, u32),
    Buffer(usize, u32),
}

struct WinHttpJob {
    handle: usize,
    dispatch_request: bool,
    events: HttpEvents,
    context: usize,
    status: u32,
    info: WinHttpInfo,
}

struct WinHttpQueue {
    jobs: std::collections::VecDeque<WinHttpJob>,
    started: bool,
}

static WINHTTP_QUEUE: LazyLock<(Mutex<WinHttpQueue>, pengvin_probe::Condvar)> = LazyLock::new(|| {
    (
        Mutex::new(WinHttpQueue {
            jobs: std::collections::VecDeque::new(),
            started: false,
        }),
        pengvin_probe::Condvar::new(),
    )
});

unsafe fn run_winhttp_job(job: WinHttpJob) {
    if job.dispatch_request
        && let Some(req) = locked(&HTTP_HANDLES).get_mut(&job.handle).and_then(HttpHandle::request)
    {
        dispatch_achievements_request(req);
    }
    if job.events.callback == 0 || job.events.notify & job.status == 0 {
        return;
    }
    let mut value = match job.info {
        WinHttpInfo::Value(value, _) => value,
        _ => 0,
    };
    let (info, len): (*mut c_void, u32) = match job.info {
        WinHttpInfo::Empty => (null_mut(), 0),
        WinHttpInfo::Value(_, len) => ((&raw mut value).cast(), len),
        WinHttpInfo::Buffer(buffer, len) => (buffer as *mut c_void, len),
    };
    // SAFETY: caller-registered WinHTTP status callback.
    let callback: WinHttpCallback = unsafe { std::mem::transmute(job.events.callback) };
    // SAFETY: standard WinHTTP status callback signature.
    unsafe { callback(job.handle as HANDLE, job.context, job.status, info, len) };
}

fn winhttp_worker() {
    let (lock, cv) = &*WINHTTP_QUEUE;
    loop {
        let job = {
            let mut state = locked(lock);
            while state.jobs.is_empty() {
                state = cv.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.jobs.pop_front().unwrap()
        };
        // SAFETY: executes caller's WinHTTP status callback off the caller's stack on a Win32 worker thread.
        unsafe { run_winhttp_job(job) };
    }
}

/// Dispatches `WINHTTP_FLAG_ASYNC` completion callbacks on a dedicated Win32 worker thread so
/// WinHTTP calls return before invoking the caller's callback and chained `ReadData`/`SendRequest`
/// loops never recurse on the caller's or a small fiber's stack.
unsafe fn enqueue_winhttp_job(job: WinHttpJob) {
    let (lock, cv) = &*WINHTTP_QUEUE;
    let need_spawn = {
        let mut state = locked(lock);
        if job.status != WINHTTP_CALLBACK_STATUS_HANDLE_CLOSING
            && http_events(job.handle as HANDLE, HttpKind::is_request).is_none()
        {
            return;
        }
        let first = !state.started;
        state.started = true;
        state.jobs.push_back(job);
        cv.notify_one();
        first
    };
    if need_spawn && let Err(why) = crate::thread::spawn_title_thread("pengvin-winhttp", 0, winhttp_worker) {
        tracing::error!(%why, "winhttp: failed to spawn async callback worker; running inline");
        loop {
            let next = {
                let mut state = locked(lock);
                let Some(next) = state.jobs.pop_front() else {
                    state.started = false;
                    break;
                };
                next
            };
            unsafe { run_winhttp_job(next) };
        }
    }
}

/// A call on a handle that is not what it takes: a session where a connect or request handle
/// belongs is `ERROR_WINHTTP_INCORRECT_HANDLE_TYPE`; anything else is no handle, as in Wine
/// when `grab_object` fails.
fn winhttp_bad_handle(handle: HANDLE) -> BOOL {
    fail(if is_any_http_handle(handle) {
        ERROR_WINHTTP_INCORRECT_HANDLE_TYPE
    } else {
        ERROR_INVALID_HANDLE
    })
}

fn winhttp_once(what: &str, detail: String) {
    static SEEN: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(Mutex::default);
    if locked(&SEEN).insert(format!("{what}: {detail}")) {
        tracing::info!(detail, "{what}");
    }
}

fn on_request(
    request: HANDLE,
    status: u32,
    act: impl FnOnce(&mut HttpRequest, &mut usize) -> (bool, WinHttpInfo),
) -> BOOL {
    let job = {
        let mut handles = locked(&HTTP_HANDLES);
        let Some(HttpHandle { kind: HttpKind::Request(req), events, context, .. }) =
            handles.get_mut(&(request as usize))
        else {
            drop(handles);
            return winhttp_bad_handle(request);
        };
        let (complete, info) = act(req, context);
        if !events.async_mode {
            if complete {
                dispatch_achievements_request(req);
            }
            return 1;
        }
        WinHttpJob {
            handle: request as usize,
            dispatch_request: complete,
            events: *events,
            context: *context,
            status,
            info,
        }
    };
    // SAFETY: queued to run on the WinHTTP async worker after this call returns.
    unsafe { enqueue_winhttp_job(job) };
    1
}

pub(crate) unsafe extern "win64" fn WinHttpOpen(
    _agent: *const u16,
    access: u32,
    _proxy: *const u16,
    _bypass: *const u16,
    flags: u32,
) -> HANDLE {
    if access != WINHTTP_ACCESS_TYPE_NO_PROXY {
        winhttp_once("HTTP proxy ignored", format!("access type {access}"));
    }
    let async_mode = flags & WINHTTP_FLAG_ASYNC != 0;
    let events = HttpEvents { async_mode, ..HttpEvents::default() };
    insert_http_handle(HttpHandle { events, ..HttpHandle::default() })
}

/// Refuses all external servers except `achievements.xboxlive.com`, which is answered locally by
/// `crate::achievements` so Xbox/GDK achievement updates and queries work offline.
pub(crate) unsafe extern "win64" fn WinHttpConnect(
    session: HANDLE,
    server: *const u16,
    port: u16,
    _reserved: u32,
) -> HANDLE {
    if server.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return null_mut();
    }
    let Some(events) = http_events(session, HttpKind::is_session) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return null_mut();
    };
    // SAFETY: a NUL-terminated server name.
    let name = unsafe { wide_to_string(server) }.unwrap_or_default();
    if name.eq_ignore_ascii_case("achievements.xboxlive.com") {
        let connect = HttpHandle { kind: HttpKind::Connect, events, ..HttpHandle::default() };
        let connect = insert_http_handle(connect);
        tracing::info!(host = %name, port, "achievements: virtual WinHttpConnect opened");
        return connect;
    }
    winhttp_once("HTTP connection refused, offline", format!("{name}:{port}"));
    set_last_error(ERROR_WINHTTP_CANNOT_CONNECT);
    null_mut()
}

pub(crate) unsafe extern "win64" fn WinHttpOpenRequest(
    connect: HANDLE,
    verb: *const u16,
    object: *const u16,
    _version: *const u16,
    _referrer: *const u16,
    _types: *const *const u16,
    _flags: u32,
) -> HANDLE {
    let Some(events) = http_events(connect, HttpKind::is_connect) else {
        winhttp_bad_handle(connect);
        return null_mut();
    };
    let request = HttpRequest {
        state_home: pengvin_core::paths::state_home(),
        // SAFETY: NULL or a NUL-terminated UTF-16 verb.
        verb: unsafe { wide_to_string(verb) }.unwrap_or_else(|| "GET".to_owned()),
        // SAFETY: NULL or a NUL-terminated UTF-16 path.
        object: unsafe { wide_to_string(object) }.unwrap_or_else(|| "/".to_owned()),
        req_body: Vec::new(),
        total_len: 0,
        status_code: 200,
        resp_body: Vec::new(),
        resp_pos: 0,
        dispatched: false,
    };
    let request = HttpHandle { kind: HttpKind::Request(request), events, ..HttpHandle::default() };
    insert_http_handle(request)
}

pub(crate) unsafe extern "win64" fn WinHttpSendRequest(
    request: HANDLE,
    _headers: *const u16,
    _headers_len: u32,
    optional: *mut c_void,
    optional_len: u32,
    total_len: u32,
    context: usize,
) -> BOOL {
    on_request(request, WINHTTP_CALLBACK_STATUS_SENDREQUEST_COMPLETE, |req, req_context| {
        if context != 0 {
            *req_context = context;
        }
        req.total_len = total_len as usize;
        if !optional.is_null() && optional_len > 0 {
            // SAFETY: caller's `optional_len` bytes.
            let body =
                unsafe { std::slice::from_raw_parts(optional.cast::<u8>(), optional_len as usize) };
            req.req_body.extend_from_slice(body);
        }
        (req.req_body.len() >= req.total_len && !req.dispatched, WinHttpInfo::Empty)
    })
}

stubs! {
    fn WinHttpReceiveResponse(request: HANDLE, _reserved: *mut c_void) -> BOOL =
        on_request(request, WINHTTP_CALLBACK_STATUS_HEADERS_AVAILABLE, |req, _| {
            (!req.dispatched, WinHttpInfo::Empty)
        });
}

pub(crate) unsafe extern "win64" fn WinHttpReadData(
    request: HANDLE,
    buf: *mut c_void,
    to_read: u32,
    read: *mut u32,
) -> BOOL {
    on_request(request, WINHTTP_CALLBACK_STATUS_READ_COMPLETE, |req, _| {
        let n = (to_read as usize).min(req.resp_body.len().saturating_sub(req.resp_pos));
        if n > 0 && !buf.is_null() {
            // SAFETY: caller buffer holds `to_read >= n` bytes.
            unsafe {
                let unread = req.resp_body[req.resp_pos..].as_ptr();
                std::ptr::copy_nonoverlapping(unread, buf.cast::<u8>(), n);
            }
            req.resp_pos += n;
        }
        if !read.is_null() {
            // SAFETY: caller's output pointer.
            unsafe { *read = n as u32 };
        }
        (false, WinHttpInfo::Buffer(buf as usize, n as u32))
    })
}

pub(crate) unsafe extern "win64" fn WinHttpWriteData(
    request: HANDLE,
    buf: *const c_void,
    to_write: u32,
    written: *mut u32,
) -> BOOL {
    on_request(request, WINHTTP_CALLBACK_STATUS_WRITE_COMPLETE, |req, _| {
        if !buf.is_null() && to_write > 0 {
            // SAFETY: caller's `to_write` bytes.
            let body = unsafe { std::slice::from_raw_parts(buf.cast::<u8>(), to_write as usize) };
            req.req_body.extend_from_slice(body);
        }
        if !written.is_null() {
            // SAFETY: caller's output pointer.
            unsafe { *written = to_write };
        }
        let complete = req.req_body.len() >= req.total_len && !req.dispatched;
        (complete, WinHttpInfo::Value(to_write as usize, size_of::<u32>() as u32))
    })
}

pub(crate) unsafe extern "win64" fn WinHttpQueryDataAvailable(
    request: HANDLE,
    available: *mut u32,
) -> BOOL {
    on_request(request, WINHTTP_CALLBACK_STATUS_DATA_AVAILABLE, |req, _| {
        let remaining = req.resp_body.len().saturating_sub(req.resp_pos) as u32;
        if !available.is_null() {
            // SAFETY: caller's output pointer.
            unsafe { *available = remaining };
        }
        (false, WinHttpInfo::Value(remaining as usize, size_of::<u32>() as u32))
    })
}

unsafe fn copy_sized(value: &[u8], buf: *mut c_void, buf_len: *mut u32) -> BOOL {
    // SAFETY: the caller's size.
    let room = unsafe { *buf_len } as usize;
    // SAFETY: as above.
    unsafe { *buf_len = value.len() as u32 };
    if buf.is_null() || room < value.len() {
        return fail(ERROR_INSUFFICIENT_BUFFER);
    }
    // SAFETY: `buf` holds `room >= value.len()` bytes.
    unsafe { std::ptr::copy_nonoverlapping(value.as_ptr(), buf.cast::<u8>(), value.len()) };
    1
}

pub(crate) unsafe extern "win64" fn WinHttpQueryHeaders(
    request: HANDLE,
    level: u32,
    _name: *const u16,
    buf: *mut c_void,
    buf_len: *mut u32,
    _index: *mut u32,
) -> BOOL {
    let mut handles = locked(&HTTP_HANDLES);
    let Some(req) = handles.get_mut(&(request as usize)).and_then(HttpHandle::request) else {
        drop(handles);
        return winhttp_bad_handle(request);
    };
    if buf_len.is_null() {
        return fail(ERROR_INVALID_PARAMETER);
    }
    let query = level & !WINHTTP_QUERY_MODIFIER_MASK;
    if level & WINHTTP_QUERY_FLAG_NUMBER != 0 {
        let value: u32 = match query {
            WINHTTP_QUERY_STATUS_CODE => u32::from(req.status_code),
            WINHTTP_QUERY_CONTENT_LENGTH => req.resp_body.len() as u32,
            _ => return fail(ERROR_WINHTTP_HEADER_NOT_FOUND),
        };
        // SAFETY: the caller's buffer and size.
        return unsafe { copy_sized(&value.to_le_bytes(), buf, buf_len) };
    }
    let text = match query {
        WINHTTP_QUERY_STATUS_CODE => req.status_code.to_string(),
        WINHTTP_QUERY_STATUS_TEXT => match req.status_code {
            200 => "OK".into(),
            304 => "Not Modified".into(),
            _ => "Bad Request".into(),
        },
        WINHTTP_QUERY_CONTENT_LENGTH => req.resp_body.len().to_string(),
        WINHTTP_QUERY_CONTENT_TYPE => "application/json; charset=utf-8".into(),
        WINHTTP_QUERY_RAW_HEADERS_CRLF => {
            let reason = if req.status_code == 304 {
                "Not Modified"
            } else if req.status_code >= 400 {
                "Bad Request"
            } else {
                "OK"
            };
            format!(
                "HTTP/1.1 {} {reason}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\n\r\n",
                req.status_code,
                req.resp_body.len()
            )
        }
        _ => return fail(ERROR_WINHTTP_HEADER_NOT_FOUND),
    };
    let wide = wide_nul(&text);
    let needed_bytes = (wide.len() * 2) as u32;
    // SAFETY: caller's size pointer.
    let room = unsafe { *buf_len };
    if buf.is_null() || room < needed_bytes {
        // SAFETY: as above.
        unsafe { *buf_len = needed_bytes };
        return fail(ERROR_INSUFFICIENT_BUFFER);
    }
    // SAFETY: `buf` holds `needed_bytes`.
    unsafe {
        std::ptr::copy_nonoverlapping(wide.as_ptr(), buf.cast::<u16>(), wide.len());
        *buf_len = ((wide.len() - 1) * 2) as u32;
    }
    1
}

/// A session's option as `WinHttpSetOption` set it; one it never set is
/// `ERROR_INVALID_PARAMETER`. Too small a buffer is `ERROR_INSUFFICIENT_BUFFER` with the size
/// it needs. NULL is no session (Wine takes no global option on it).
pub(crate) unsafe extern "win64" fn WinHttpQueryOption(
    handle: HANDLE,
    option: u32,
    buf: *mut c_void,
    buf_len: *mut u32,
) -> BOOL {
    let handles = locked(&HTTP_HANDLES);
    let Some(session) = handles.get(&(handle as usize)).filter(|h| h.kind.is_session()) else {
        drop(handles);
        return winhttp_bad_handle(handle);
    };
    if buf_len.is_null() {
        return fail(ERROR_INVALID_PARAMETER);
    }
    let Some(value) = session.options.get(&option) else {
        return fail(ERROR_INVALID_PARAMETER);
    };
    // SAFETY: the caller's buffer and size.
    unsafe { copy_sized(value, buf, buf_len) }
}

pub(crate) unsafe extern "win64" fn WinHttpSetOption(
    handle: HANDLE,
    option: u32,
    buf: *mut c_void,
    buf_len: u32,
) -> BOOL {
    if option == WINHTTP_OPTION_PROXY {
        if is_any_http_handle(handle) {
            winhttp_once("HTTP proxy ignored", "WINHTTP_OPTION_PROXY".into());
            return 1;
        }
        return winhttp_bad_handle(handle);
    }
    if buf.is_null() && buf_len != 0 {
        return fail(ERROR_INVALID_PARAMETER);
    }
    let len = if option == WINHTTP_OPTION_CONTEXT_VALUE { size_of::<usize>() } else { buf_len as usize };
    let value = if buf.is_null() {
        Vec::new()
    } else {
        // SAFETY: the caller's `len` bytes.
        unsafe { std::slice::from_raw_parts(buf.cast::<u8>(), len) }.to_vec()
    };
    let mut handles = locked(&HTTP_HANDLES);
    let Some(target) = handles.get_mut(&(handle as usize)) else {
        drop(handles);
        return winhttp_bad_handle(handle);
    };
    if option == WINHTTP_OPTION_CONTEXT_VALUE {
        if let Ok(context) = value.as_slice().try_into() {
            target.context = usize::from_le_bytes(context);
        } else if !matches!(target.kind, HttpKind::Request(_)) {
            target.context = 0;
        }
    }
    target.options.insert(option, value);
    1
}

pub(crate) unsafe extern "win64" fn WinHttpSetTimeouts(
    handle: HANDLE,
    resolve: c_int,
    connect: c_int,
    send: c_int,
    receive: c_int,
) -> BOOL {
    if [resolve, connect, send, receive].iter().any(|&t| t < -1) {
        return fail(ERROR_INVALID_PARAMETER);
    }
    if is_any_http_handle(handle) {
        return 1;
    }
    winhttp_bad_handle(handle)
}

pub(crate) unsafe extern "win64" fn WinHttpAddRequestHeaders(
    request: HANDLE,
    headers: *const u16,
    len: u32,
    _flags: u32,
) -> BOOL {
    if headers.is_null() || len == 0 {
        return fail(ERROR_INVALID_PARAMETER);
    }
    if http_events(request, HttpKind::is_request).is_some() {
        return 1;
    }
    winhttp_bad_handle(request)
}

/// Closes a session, connect, or request handle; a callback that asked for `HANDLE_CLOSING`
/// hears of it first, on this thread, with the handle's context value.
pub(crate) unsafe extern "win64" fn WinHttpCloseHandle(handle: HANDLE) -> BOOL {
    let key = handle as usize;
    let Some(closed) = locked(&HTTP_HANDLES).remove(&key) else {
        return fail(ERROR_INVALID_HANDLE);
    };
    let job = WinHttpJob {
        handle: key,
        dispatch_request: false,
        events: closed.events,
        context: closed.context,
        status: WINHTTP_CALLBACK_STATUS_HANDLE_CLOSING,
        info: WinHttpInfo::Value(key, size_of::<HANDLE>() as u32),
    };
    if closed.events.callback == 0 || closed.events.notify & job.status == 0 {
        return 1;
    }
    if closed.events.async_mode {
        // SAFETY: queued on the FIFO worker so it runs after prior request callbacks.
        unsafe { enqueue_winhttp_job(job) };
    } else {
        // SAFETY: invokes caller's registered status callback in sync mode.
        unsafe { run_winhttp_job(job) };
    }
    1
}

// WebSockets. libHttpClient looks these up by name, not through its imports; natively
// `GetProcAddress` gave it NULL, under Wine the host's functions. No request handle exists here
// (connects fail), so no WebSocket handle can either: each answers as Wine's does for a handle
// that is not one, a session being the wrong kind of handle.

fn websocket_bad_handle(handle: HANDLE) -> u32 {
    if http_events(handle, HttpKind::is_session).is_some() {
        ERROR_WINHTTP_INCORRECT_HANDLE_TYPE
    } else {
        ERROR_INVALID_HANDLE
    }
}

stubs! {
    fn WinHttpWebSocketCompleteUpgrade(request: HANDLE, _context: usize) -> HANDLE = {
        set_last_error(websocket_bad_handle(request));
        null_mut()
    };
    fn WinHttpWebSocketSend(socket: HANDLE, _kind: u32, _buffer: *const c_void, _len: u32) -> u32 =
        websocket_bad_handle(socket);
    fn WinHttpWebSocketReceive(
        socket: HANDLE,
        _buffer: *mut c_void,
        _len: u32,
        _read: *mut u32,
        _kind: *mut u32,
    ) -> u32 = websocket_bad_handle(socket);
    fn WinHttpWebSocketShutdown(
        socket: HANDLE,
        _status: u16,
        _reason: *const c_void,
        _len: u32,
    ) -> u32 = websocket_bad_handle(socket);
    fn WinHttpWebSocketClose(
        socket: HANDLE,
        _status: u16,
        _reason: *const c_void,
        _len: u32,
    ) -> u32 = websocket_bad_handle(socket);
    fn WinHttpWebSocketQueryCloseStatus(
        socket: HANDLE,
        _status: *mut u16,
        _reason: *mut c_void,
        _len: u32,
        _consumed: *mut u32,
    ) -> u32 = websocket_bad_handle(socket);
}

const WINHTTP_INVALID_STATUS_CALLBACK: *mut c_void = usize::MAX as *mut c_void;

pub(crate) unsafe extern "win64" fn WinHttpSetStatusCallback(
    handle: HANDLE,
    callback: *mut c_void,
    flags: u32,
    _reserved: usize,
) -> *mut c_void {
    if let Some(target) = locked(&HTTP_HANDLES).get_mut(&(handle as usize)) {
        target.events.notify = flags;
        return std::mem::replace(&mut target.events.callback, callback as usize) as *mut c_void;
    }
    winhttp_bad_handle(handle);
    WINHTTP_INVALID_STATUS_CALLBACK
}

const ICU_DECODE: u32 = 0x1000_0000;
const ICU_ESCAPE: u32 = 0x8000_0000;
const INTERNET_SCHEME_HTTP: c_int = 1;
const INTERNET_SCHEME_HTTPS: c_int = 2;

#[repr(C)]
pub struct URL_COMPONENTS {
    pub dwStructSize: u32,
    pub lpszScheme: *mut u16,
    pub dwSchemeLength: u32,
    pub nScheme: c_int,
    pub lpszHostName: *mut u16,
    pub dwHostNameLength: u32,
    pub nPort: u16,
    pub lpszUserName: *mut u16,
    pub dwUserNameLength: u32,
    pub lpszPassword: *mut u16,
    pub dwPasswordLength: u32,
    pub lpszUrlPath: *mut u16,
    pub dwUrlPathLength: u32,
    pub lpszExtraInfo: *mut u16,
    pub dwExtraInfoLength: u32,
}

const _: () = assert!(std::mem::size_of::<URL_COMPONENTS>() == 104);

const fn wch(c: u8) -> u16 {
    c as u16
}

fn find_wch(text: &[u16], c: u8, from: usize, to: usize) -> Option<usize> {
    let to = to.min(text.len());
    if from >= to {
        return None;
    }
    text[from..to]
        .iter()
        .position(|&u| u == wch(c))
        .map(|i| from + i)
}

fn ascii_ieq(text: &[u16], word: &str) -> bool {
    text.len() == word.len()
        && text
            .iter()
            .zip(word.bytes())
            .all(|(&u, b)| u < 128 && (u as u8).eq_ignore_ascii_case(&b))
}

fn hex_digit(u: Option<&u16>) -> Option<u32> {
    char::from_u32(u32::from(*u?))?.to_digit(16)
}

fn url_decode(src: &[u16]) -> Vec<u16> {
    let mut out = Vec::with_capacity(src.len());
    let mut i = 0;
    while i < src.len() {
        if src[i] == wch(b'%')
            && let (Some(hi), Some(lo)) = (hex_digit(src.get(i + 1)), hex_digit(src.get(i + 2)))
        {
            out.push((hi * 16 + lo) as u16);
            i += 3;
        } else {
            out.push(src[i]);
            i += 1;
        }
    }
    out
}

fn url_needs_escape(u: u16) -> bool {
    const ESCAPED: &str = " \"#%<>[\\]^`{|}~";
    !(32..127).contains(&u) || ESCAPED.encode_utf16().any(|c| c == u)
}

// `escape_url` in Wine's url.c: escapes from the last `/` on; `None` for a
// code unit above 0xff.
fn url_escape(src: &[u16]) -> Option<Vec<u16>> {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let Some(slash) = src.iter().rposition(|&u| u == wch(b'/')) else {
        return Some(src.to_vec());
    };
    let mut out = src[..slash].to_vec();
    for &u in &src[slash..] {
        if u > 0xff {
            return None;
        }
        if url_needs_escape(u) {
            out.extend([
                wch(b'%'),
                wch(HEX[usize::from(u >> 4)]),
                wch(HEX[usize::from(u & 0xf)]),
            ]);
        } else {
            out.push(u);
        }
    }
    Some(out)
}

struct CrackedUrl<'a> {
    text: &'a [u16],
    url: *const u16,
    url_len: usize,
    transformed: bool,
    flags: u32,
    overflow: bool,
}

impl CrackedUrl<'_> {
    // `set_component` in Wine's url.c. A zero length skips the part; a NULL
    // buffer gets a pointer into the caller's URL; a buffer gets a copy.
    unsafe fn set(
        &mut self,
        buf: &mut *mut u16,
        cap: &mut u32,
        at: Option<usize>,
        n: usize,
    ) -> u32 {
        if !buf.is_null() && *cap == 0 {
            return ERROR_INVALID_PARAMETER;
        }
        if *cap == 0 {
            return ERROR_SUCCESS;
        }
        if buf.is_null() {
            if n != 0 && self.flags & (ICU_DECODE | ICU_ESCAPE) != 0 {
                return ERROR_INVALID_PARAMETER;
            }
            // Wine points an empty part into its freed copy; the URL's end
            // is the same empty string and stays valid.
            *buf = match at {
                None => null_mut(),
                // SAFETY: within or one past the caller's URL.
                Some(_) if self.transformed => unsafe { self.url.add(self.url_len) }.cast_mut(),
                // SAFETY: as above.
                Some(i) => unsafe { self.url.add(i) }.cast_mut(),
            };
            *cap = n as u32;
        } else if n >= *cap as usize {
            *cap = n as u32 + 1;
            self.overflow = true;
        } else {
            // SAFETY: `text[at..at + n]` is in bounds and the caller's buffer
            // holds `*cap > n` code units.
            unsafe {
                std::ptr::copy_nonoverlapping(self.text.as_ptr().add(at.unwrap_or(0)), *buf, n);
                *buf.add(n) = 0;
            }
            *cap = n as u32;
        }
        ERROR_SUCCESS
    }
}

fn parse_port(text: &[u16], from: usize, to: usize) -> Result<u16, u32> {
    let mut port = 0u32;
    for &u in text.get(from..to.min(text.len())).unwrap_or(&[]) {
        if !(wch(b'0')..=wch(b'9')).contains(&u) {
            break;
        }
        port = port * 10 + u32::from(u - wch(b'0'));
        if port > 65535 {
            return Err(ERROR_WINHTTP_INVALID_URL);
        }
    }
    Ok(port as u16)
}

macro_rules! crack_set {
    ($c:expr, $buf:expr, $cap:expr, $at:expr, $n:expr) => {
        // SAFETY: `$buf` and `$cap` are the caller's component pair.
        match unsafe { $c.set(&mut $buf, &mut $cap, $at, $n) } {
            ERROR_SUCCESS => {}
            err => return Err(err),
        }
    };
}

fn crack_url(c: &mut CrackedUrl, uc: &mut URL_COMPONENTS, colon: usize) -> Result<c_int, u32> {
    let t = c.text;
    let n = t.len();
    let ch = |i: usize| t.get(i).copied().unwrap_or(0);
    let (scheme, default_port) = if ascii_ieq(&t[..colon], "http") {
        (INTERNET_SCHEME_HTTP, 80)
    } else if ascii_ieq(&t[..colon], "https") {
        (INTERNET_SCHEME_HTTPS, 443)
    } else {
        return Err(ERROR_WINHTTP_UNRECOGNIZED_SCHEME);
    };
    crack_set!(c, uc.lpszScheme, uc.dwSchemeLength, Some(0), colon);

    let mut p = colon + 1;
    if ch(p) != wch(b'/') || ch(p + 1) != wch(b'/') {
        return Err(ERROR_WINHTTP_INVALID_URL);
    }
    p += 2;
    if ch(p) == 0 {
        return Err(ERROR_WINHTTP_INVALID_URL);
    }

    match find_wch(t, b'@', p, n) {
        Some(q) if find_wch(t, b'/', p, q).is_none() => {
            if let Some(r) = find_wch(t, b':', p, q) {
                crack_set!(c, uc.lpszUserName, uc.dwUserNameLength, Some(p), r - p);
                let r = r + 1;
                crack_set!(c, uc.lpszPassword, uc.dwPasswordLength, Some(r), q - r);
            } else {
                crack_set!(c, uc.lpszUserName, uc.dwUserNameLength, Some(p), q - p);
                crack_set!(c, uc.lpszPassword, uc.dwPasswordLength, None, 0);
            }
            p = q + 1;
        }
        _ => {
            crack_set!(c, uc.lpszUserName, uc.dwUserNameLength, None, 0);
            crack_set!(c, uc.lpszPassword, uc.dwPasswordLength, None, 0);
        }
    }

    if let Some(q) = find_wch(t, b'/', p, n) {
        if let Some(r) = find_wch(t, b':', p, q) {
            crack_set!(c, uc.lpszHostName, uc.dwHostNameLength, Some(p), r - p);
            uc.nPort = if q == r + 1 {
                default_port
            } else {
                parse_port(t, r + 1, q)?
            };
        } else {
            crack_set!(c, uc.lpszHostName, uc.dwHostNameLength, Some(p), q - p);
            uc.nPort = default_port;
        }
        if let Some(r) = find_wch(t, b'?', q, n) {
            // With no room asked for extra info the query stays in the path.
            if uc.dwExtraInfoLength != 0 {
                crack_set!(c, uc.lpszUrlPath, uc.dwUrlPathLength, Some(q), r - q);
                crack_set!(c, uc.lpszExtraInfo, uc.dwExtraInfoLength, Some(r), n - r);
            } else {
                crack_set!(c, uc.lpszUrlPath, uc.dwUrlPathLength, Some(q), n - q);
            }
        } else {
            crack_set!(c, uc.lpszUrlPath, uc.dwUrlPathLength, Some(q), n - q);
            crack_set!(c, uc.lpszExtraInfo, uc.dwExtraInfoLength, Some(n), 0);
        }
    } else {
        if let Some(r) = find_wch(t, b':', p, n) {
            crack_set!(c, uc.lpszHostName, uc.dwHostNameLength, Some(p), r - p);
            uc.nPort = if ch(r + 1) == 0 {
                default_port
            } else {
                parse_port(t, r + 1, n)?
            };
        } else {
            crack_set!(c, uc.lpszHostName, uc.dwHostNameLength, Some(p), n - p);
            uc.nPort = default_port;
        }
        crack_set!(c, uc.lpszUrlPath, uc.dwUrlPathLength, Some(n), 0);
        crack_set!(c, uc.lpszExtraInfo, uc.dwExtraInfoLength, Some(n), 0);
    }
    Ok(scheme)
}

pub(crate) unsafe extern "win64" fn WinHttpCrackUrl(
    url: *const u16,
    len: u32,
    flags: u32,
    uc: *mut URL_COMPONENTS,
) -> BOOL {
    // SAFETY: `uc` is null or the caller's `URL_COMPONENTS`.
    let Some(uc) = (unsafe { uc.as_mut() }) else {
        return fail(ERROR_INVALID_PARAMETER);
    };
    if url.is_null() || uc.dwStructSize as usize != std::mem::size_of::<URL_COMPONENTS>() {
        return fail(ERROR_INVALID_PARAMETER);
    }
    let url_len = if len == 0 {
        // SAFETY: with no length the URL is NUL-terminated.
        unsafe { crate::crt::wcslen(url) }
    } else {
        len as usize
    };
    // SAFETY: the caller's URL holds `url_len` code units.
    let raw = unsafe { std::slice::from_raw_parts(url, url_len) };
    let owned = if flags & ICU_ESCAPE != 0 {
        let Some(escaped) = url_escape(raw) else {
            return fail(ERROR_INVALID_PARAMETER);
        };
        Some(escaped)
    } else if flags & ICU_DECODE != 0 {
        Some(url_decode(raw))
    } else {
        None
    };
    let text = owned.as_deref().unwrap_or(raw);
    let Some(colon) = find_wch(text, b':', 0, text.len()) else {
        return fail(ERROR_WINHTTP_UNRECOGNIZED_SCHEME);
    };
    let mut c = CrackedUrl {
        text,
        url,
        url_len,
        transformed: owned.is_some(),
        flags,
        overflow: false,
    };
    let err = match crack_url(&mut c, uc, colon) {
        Ok(scheme) => {
            uc.nScheme = scheme;
            if c.overflow {
                ERROR_INSUFFICIENT_BUFFER
            } else {
                ERROR_SUCCESS
            }
        }
        Err(err) => err,
    };
    set_last_error(err);
    BOOL::from(err == ERROR_SUCCESS)
}

static CERT_STORE_IDS: LazyLock<Mutex<HashSet<usize>>> = LazyLock::new(Mutex::default);
static NEXT_CERT_STORE: AtomicUsize = AtomicUsize::new(0x5300_0000);

pub(crate) unsafe extern "win64" fn CertOpenSystemStoreW(_prov: usize, protocol: *const u16) -> HANDLE {
    if protocol.is_null() {
        set_last_error(E_INVALIDARG as u32);
        return null_mut();
    }
    let id = NEXT_CERT_STORE.fetch_add(4, Ordering::Relaxed);
    locked(&CERT_STORE_IDS).insert(id);
    id as HANDLE
}

const POINTER_COOKIE: usize = 0x5A3C_96E1_74D2_B805;

stubs! {
    /// An empty store holds no chain; Wine's is a bare stub that returns NULL.
    fn CertFindChainInStore(
        _store: HANDLE,
        _encoding: u32,
        _find_flags: u32,
        _find_type: u32,
        _find_para: *const c_void,
        _prev: *const c_void,
    ) -> *const c_void = {
        set_last_error(CRYPT_E_NOT_FOUND);
        null()
    };
    fn CertFreeCertificateChain(_chain: *const c_void);
    fn CertCloseStore(store: HANDLE, _flags: u32) -> BOOL =
        BOOL::from(store.is_null() || locked(&CERT_STORE_IDS).remove(&(store as usize)));
    fn OutputDebugStringA(_s: *const c_char);
    fn OutputDebugStringW(_s: *const u16);
    fn IsDebuggerPresent() -> BOOL = 0;
    /// `DebugBreak`: a breakpoint exception where it was called, as on Windows; with no debugger
    /// the title's handlers see it, then the process ends on it.
    fn DebugBreak() = unsafe { std::arch::asm!("int3", options(nomem, nostack)) };
    fn EncodePointer(ptr: *mut c_void) -> *mut c_void = ((ptr as usize) ^ POINTER_COOKIE) as _;
    fn DecodePointer(ptr: *mut c_void) -> *mut c_void = ((ptr as usize) ^ POINTER_COOKIE) as _;
}

pub(crate) unsafe extern "win64" fn CheckRemoteDebuggerPresent(_proc: HANDLE, out: *mut BOOL) -> BOOL {
    if !out.is_null() {
        // SAFETY: caller's writable pointer.
        unsafe { *out = 0 };
    }
    1
}

/// What the title set in its environment (`SetEnvironmentVariable`, `_putenv_s`), by upper-case
/// name as Windows matches names: a value, or `None` for one it removed. It reads it before the
/// process's own, which it never writes: our threads read that environment too.
static TITLE_ENV: LazyLock<Mutex<HashMap<String, Option<String>>>> = LazyLock::new(Mutex::default);

fn env_var(key: &str) -> Option<String> {
    let key = key.to_uppercase();
    let set = locked(&TITLE_ENV).get(&key).cloned();
    match set {
        Some(value) => value,
        None => host_env_var(&key),
    }
}

fn host_env_var(key: &str) -> Option<String> {
    find_env(std::env::vars_os(), key)
}

fn find_env(mut vars: impl Iterator<Item = (std::ffi::OsString, std::ffi::OsString)>, key: &str) -> Option<String> {
    vars.find(|(k, _)| k.to_string_lossy().to_uppercase() == key)?.1
        .into_string().ok()
}

/// Sets (or with `None` removes) the title's environment variable `key`; false for a name
/// Windows refuses (empty, or with `=` past its first character).
fn set_env_var(key: &str, value: Option<String>) -> bool {
    if key.is_empty() || key.chars().skip(1).any(|c| c == '=') {
        return false;
    }
    locked(&TITLE_ENV).insert(key.to_uppercase(), value);
    true
}

pub(crate) unsafe extern "win64" fn _putenv_s(name: *const c_char, value: *const c_char) -> c_int {
    // SAFETY: NUL-terminated C strings or null.
    let (key, value) = unsafe { (read_lossy(name), read_lossy(value)) };
    if let (Some(key), Some(value)) = (key, value)
        && set_env_var(&key, Some(value).filter(|v| !v.is_empty()))
    {
        return 0;
    }
    crate::crt::set_host_errno(libc::EINVAL);
    libc::EINVAL
}

/// # Safety
/// `required` is null or writable; `buffer` holds `count` elements or is null.
unsafe fn copy_env<T: Copy + Default>(value: Option<Vec<T>>, no_name: bool, required: *mut usize, buffer: *mut T, count: usize) -> c_int {
    if no_name || required.is_null() || (buffer.is_null() && count != 0) {
        crate::crt::set_host_errno(libc::EINVAL);
        return libc::EINVAL;
    }
    let need = value.as_ref().map_or(0, |v| v.len() + 1);
    // SAFETY: the caller's contract.
    unsafe { *required = need };
    if count == 0 {
        return 0;
    }
    let value = value.unwrap_or_default();
    // SAFETY: `count` > 0 elements at `buffer`; `need` <= `count` before the copy.
    unsafe {
        *buffer = T::default();
        if need > count {
            return libc::ERANGE;
        }
        std::ptr::copy_nonoverlapping(value.as_ptr(), buffer, value.len());
        *buffer.add(value.len()) = T::default();
    }
    0
}

#[repr(C)]
pub struct SYSTEM_INFO {
    pub wProcessorArchitecture: u16,
    pub wReserved: u16,
    pub dwPageSize: u32,
    pub lpMinimumApplicationAddress: *mut c_void,
    pub lpMaximumApplicationAddress: *mut c_void,
    pub dwActiveProcessorMask: usize,
    pub dwNumberOfProcessors: u32,
    pub dwProcessorType: u32,
    pub dwAllocationGranularity: u32,
    pub wProcessorLevel: u16,
    pub wProcessorRevision: u16,
}

pub(crate) unsafe extern "win64" fn GetSystemInfo(out: *mut SYSTEM_INFO) {
    if out.is_null() {
        return;
    }
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
    let mask = if cpus >= 64 {
        usize::MAX
    } else {
        (1usize << cpus) - 1
    };
    // SAFETY: caller's writable `SYSTEM_INFO`.
    unsafe {
        *out = SYSTEM_INFO {
            wProcessorArchitecture: 9, // PROCESSOR_ARCHITECTURE_AMD64
            wReserved: 0,
            dwPageSize: 4096,
            lpMinimumApplicationAddress: 0x1_0000 as *mut c_void,
            lpMaximumApplicationAddress: 0x0000_7fff_fffe_ffffusize as *mut c_void,
            dwActiveProcessorMask: mask,
            dwNumberOfProcessors: cpus,
            dwProcessorType: 8664,
            dwAllocationGranularity: 65536,
            wProcessorLevel: 6,
            wProcessorRevision: 0,
        };
    }
}

const RRF_RT_REG_EXPAND_SZ: u32 = 0x4;
const RRF_RT_ANY: u32 = 0xffff;
const RRF_WOW64_MASK: u32 = 0x3_0000;
const RRF_NOEXPAND: u32 = 0x1000_0000;

/// No key has a value, as in the Wine path's prefix (`ERROR_FILE_NOT_FOUND`); arguments Wine's
/// kernelbase refuses before opening the key are `ERROR_INVALID_PARAMETER`.
///
/// # Safety
///
/// Nothing is dereferenced; the arguments are those of Windows' `RegGetValueW`.
pub unsafe extern "win64" fn RegGetValueW(
    _key: HANDLE,
    _sub_key: *const u16,
    _value: *const u16,
    flags: u32,
    _kind: *mut u32,
    data: *mut c_void,
    size: *mut u32,
) -> u32 {
    let expands = flags & RRF_RT_REG_EXPAND_SZ != 0 && flags & RRF_NOEXPAND == 0;
    if (!data.is_null() && size.is_null())
        || (expands && flags & RRF_RT_ANY != RRF_RT_ANY)
        || flags & RRF_WOW64_MASK == RRF_WOW64_MASK
    {
        return ERROR_INVALID_PARAMETER;
    }
    ERROR_FILE_NOT_FOUND
}

/// `GetPackagesByPackageFamily`: no package of any family is installed, as in the Wine path's
/// prefix: no names and no buffer needed. Only missing counts are refused, as in Wine's
/// kernelbase.
///
/// # Safety
///
/// `count` and `buffer_len` are each null or valid to write.
pub unsafe extern "win64" fn GetPackagesByPackageFamily(
    _family: *const u16,
    count: *mut u32,
    _names: *mut *mut u16,
    buffer_len: *mut u32,
    _buffer: *mut u16,
) -> u32 {
    if count.is_null() || buffer_len.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    // SAFETY: the caller's two counts.
    unsafe {
        *count = 0;
        *buffer_len = 0;
    }
    ERROR_SUCCESS
}

const APPMODEL_ERROR_NO_PACKAGE: u32 = 15700;

stubs! {
    fn SymInitialize(_proc: HANDLE, _search_path: *const c_char, _invade: BOOL) -> BOOL = 1;
    fn SymCleanup(_proc: HANDLE) -> BOOL = 1;
    /// `GetCurrentPackageId`: the process has no package identity, as in the Wine path's prefix.
    /// `msvcp140` looks it up by name to ask whether it runs packaged; natively `GetProcAddress`
    /// gave it NULL. Neither count nor buffer is touched.
    fn GetCurrentPackageId(_buffer_len: *mut u32, _buffer: *mut u8) -> u32 =
        APPMODEL_ERROR_NO_PACKAGE;
    fn MiniDumpWriteDump(
        _proc: HANDLE,
        _pid: u32,
        _file: HANDLE,
        _kind: u32,
        _exc: *const c_void,
        _user: *const c_void,
        _cb: *const c_void,
    ) -> BOOL = 0;
}


/// Whether `dll` has a function called `name` among N08's: a whole DLL only its own family
/// (`advapi32.dll` has no `socket`, `dbghelp.dll` no `malloc`), so `GetProcAddress` misses there
/// as on Windows. API sets and `kernel32`/`kernelbase`/`ntdll` are sorted by name by `owner`.
pub fn exports(dll: &str, name: &str) -> bool {
    let has = |prefixes: &[&str]| prefixes.iter().any(|p| name.starts_with(p));
    match dll.to_ascii_lowercase().as_str() {
        "ws2_32.dll" => crate::winsock::resolve(dll, name).is_some(),
        "winhttp.dll" => has(&["WinHttp"]),
        "crypt32.dll" => has(&["Cert", "Crypt"]),
        "bcrypt.dll" => has(&["BCrypt"]),
        "bcryptprimitives.dll" => name == "ProcessPrng",
        "d3d12.dll" => name == "D3D12CreateDevice",
        "oleaut32.dll" => crate::com::resolve(dll, name).is_some(),
        "advapi32.dll" => has(&["Event", "Reg"]),
        "dbghelp.dll" => has(&["Sym", "MiniDump"]),
        "iphlpapi.dll" => name == "GetAdaptersAddresses",
        "vulkan-1.dll" => has(&["vk"]),
        _ => true,
    }
}

stubs! {
    /// LCID form of [`CompareStringEx`]; user-default locale.
    fn CompareStringW(
        _locale: u32,
        flags: u32,
        s1: *const u16,
        c1: c_int,
        s2: *const u16,
        c2: c_int,
    ) -> c_int = unsafe { CompareStringEx(null(), flags, s1, c1, s2, c2, null(), null(), 0) };
    /// LCID form of [`LCMapStringEx`]; user-default locale.
    fn LCMapStringW(
        _locale: u32,
        flags: u32,
        src: *const u16,
        src_len: c_int,
        dst: *mut u16,
        dst_len: c_int,
    ) -> c_int =
        unsafe { LCMapStringEx(null(), flags, src, src_len, dst, dst_len, null(), null(), 0) };
    /// LCID form of `crate::time::GetDateFormatEx`; user-default locale.
    fn GetDateFormatW(
        _locale: u32,
        flags: u32,
        date: *const crate::time::SYSTEMTIME,
        format: *const u16,
        out: *mut u16,
        out_len: c_int,
    ) -> c_int =
        unsafe { crate::time::GetDateFormatEx(null(), flags, date, format, out, out_len, null()) };
    fn IsValidLocale(lcid: u32, _flags: u32) -> BOOL =
        BOOL::from(lcid == 0 || lcid == 0x7F || lcid & 0x3FF != 0);
    fn GetUserDefaultLCID() -> u32 = LANG_EN_US;
    fn GetUserDefaultUILanguage() -> u16 = LANG_EN_US as u16;
    fn FreeEnvironmentStringsW(_strings: *mut u16) -> BOOL = 1;
    /// x86 cache coherence is hardware-enforced and our mappings are already
    /// executable-visible; there is nothing to flush.
    fn FlushInstructionCache(_process: *mut c_void, _base: *const c_void, _size: usize) -> BOOL = 1;
}

/// LCID form of [`GetLocaleInfoEx`]. Only the user default, en-US and the
/// invariant locale are named; anything else is ERR_INVALID_PARAMETER.
pub(crate) unsafe extern "win64" fn GetLocaleInfoW(
    lcid: u32,
    lctype: u32,
    buf: *mut u16,
    len: c_int,
) -> c_int {
    const INVARIANT: [u16; 1] = [0];
    let name: *const u16 = if lcid == 0 {
        null()
    } else if lcid & 0x3FF == 0x09 {
        EN_US.as_ptr()
    } else if lcid == 0x7F {
        INVARIANT.as_ptr()
    } else {
        return fail(ERROR_INVALID_PARAMETER);
    };
    // SAFETY: forwarded; the name buffers outlive the call.
    unsafe { GetLocaleInfoEx(name, lctype, buf, len) }
}

/// # Safety
/// `proc` is a valid `ENUMLOCALESPROC` when non-null.
pub(crate) unsafe extern "win64" fn EnumSystemLocalesW(proc_: usize, _flags: u32) -> BOOL {
    if proc_ == 0 {
        return fail(ERROR_INVALID_PARAMETER);
    }
    type EnumProc = unsafe extern "win64" fn(*mut u16) -> BOOL;
    // SAFETY: the caller's callback; the wide name outlives the call.
    let callback: EnumProc = unsafe { std::mem::transmute(proc_) };
    // SAFETY: forwarded per the caller's contract.
    unsafe { callback(EN_US.as_ptr() as *mut u16) };
    1
}

/// The whole environment as one double-NUL-terminated wide block. The block
/// is leaked (bounded by call count); freeing is a no-op success.
pub(crate) unsafe extern "win64" fn GetEnvironmentStringsW() -> *mut u16 {
    let mut units: Vec<u16> = Vec::new();
    for (key, value) in std::env::vars_os() {
        units.extend(wide_nul(&format!("{}={}", key.to_string_lossy(), value.to_string_lossy())));
    }
    units.push(0);
    Box::leak(units.into_boxed_slice()).as_mut_ptr()
}

pub(crate) unsafe extern "win64" fn IsValidCodePage(code_page: u32) -> BOOL {
    let valid = matches!(
        code_page,
        37 | 437 | 708 | 720 | 737 | 775 | 850 | 852 | 855 | 857 | 858 | 860 | 861 | 862 | 863
            | 864 | 865 | 866 | 869 | 874 | 932 | 936 | 949 | 950 | 1250..=1258 | 20866 | 21866
            | 10000..=10010 | 28591..=28605 | 50220..=50222 | 57002..=57011 | 65000 | 65001
    );
    BOOL::from(valid)
}

struct Dc {
    bitmap: Option<usize>,
    stretch: i32,
    font: Option<usize>,
    text_color: u32,
    bk_mode: i32,
}

struct Dib {
    data: Box<[u8]>,
    width: i32,
    height: i32,
    top_down: bool,
    bit_count: u16,
}

enum GdiObj {
    Dc(Dc),
    Dib(Dib),
    Font { em_px: i32 },
}

type GdiObjects = HashMap<usize, Box<GdiObj>>;

static GDI_OBJECTS: LazyLock<Mutex<GdiObjects>> = LazyLock::new(Mutex::default);

fn gdi_insert(obj: GdiObj) -> usize {
    let boxed = Box::new(obj);
    let handle = &*boxed as *const GdiObj as usize;
    locked(&GDI_OBJECTS).insert(handle, boxed);
    handle
}

fn gdi_remove(handle: usize, kind: fn(&GdiObj) -> bool) -> bool {
    let mut objects = locked(&GDI_OBJECTS);
    let found = objects.get(&handle).is_some_and(|object| kind(object));
    if found {
        objects.remove(&handle);
    }
    found
}

fn dc_of(objects: &mut GdiObjects, dc: usize) -> Option<&mut Dc> {
    match objects.get_mut(&dc).map(|object| &mut **object) {
        Some(GdiObj::Dc(dc)) => Some(dc),
        _ => None,
    }
}

fn selected_dib(objects: &mut GdiObjects, dc: usize) -> Option<&mut Dib> {
    let bitmap = dc_of(objects, dc)?.bitmap?;
    match objects.get_mut(&bitmap).map(|object| &mut **object) {
        Some(GdiObj::Dib(dib)) => Some(dib),
        _ => None,
    }
}

fn with_dc<R>(dc: *mut c_void, f: impl FnOnce(&mut Dc) -> R) -> Option<R> {
    dc_of(&mut locked(&GDI_OBJECTS), dc as usize).map(f)
}

pub(crate) fn new_dc() -> usize {
    let dc = Dc { bitmap: None, stretch: 1, font: None, text_color: 0, bk_mode: 2 };
    gdi_insert(GdiObj::Dc(dc))
}

pub(crate) fn delete_dc(handle: usize) -> bool {
    gdi_remove(handle, |object| matches!(object, GdiObj::Dc(_)))
}

fn dib_stride(width: i32, bit_count: u16) -> Option<usize> {
    (width > 0).then(|| (width as usize * bit_count as usize).div_ceil(32) * 4)
}

fn insert_dib(width: i32, height: i32, top_down: bool) -> Option<(*mut c_void, *mut c_void)> {
    let Some(size) = dib_stride(width, 32)?.checked_mul(height.unsigned_abs() as usize) else {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return None;
    };
    let mut data = vec![0u8; size].into_boxed_slice();
    let bits = data.as_mut_ptr().cast();
    let dib = gdi_insert(GdiObj::Dib(Dib { data, width, height, top_down, bit_count: 32 }));
    Some((dib as *mut c_void, bits))
}

stubs! {
    fn CreateCompatibleDC(_existing: *mut c_void) -> *mut c_void = new_dc() as *mut c_void;
    fn DeleteDC(dc: *mut c_void) -> BOOL = BOOL::from(delete_dc(dc as usize));
    fn DeleteObject(obj: *mut c_void) -> BOOL =
        BOOL::from(gdi_remove(obj as usize, |object| matches!(object, GdiObj::Dib(_))));
    fn SetBkMode(dc: *mut c_void, mode: i32) -> i32 =
        with_dc(dc, |target| std::mem::replace(&mut target.bk_mode, mode)).unwrap_or(0);
    fn SetTextColor(dc: *mut c_void, color: u32) -> u32 =
        with_dc(dc, |target| std::mem::replace(&mut target.text_color, color)).unwrap_or(0);
    fn SetStretchBltMode(dc: *mut c_void, mode: i32) -> i32 =
        with_dc(dc, |target| std::mem::replace(&mut target.stretch, mode)).unwrap_or(0);
    fn GdiFlush();
}

pub(crate) unsafe extern "win64" fn CreateCompatibleBitmap(
    _dc: *mut c_void,
    width: i32,
    height: i32,
) -> *mut c_void {
    if width <= 0 || height == 0 {
        return null_mut();
    }
    insert_dib(width, height, false).map_or(null_mut(), |(dib, _)| dib)
}

/// # Safety
/// `info` is a readable `BITMAPINFO` (40-byte header at minimum);
/// `bits_out` is null or writable.
pub(crate) unsafe extern "win64" fn CreateDIBSection(
    _dc: *mut c_void,
    info: *const u8,
    _usage: u32,
    bits_out: *mut *mut c_void,
    _section: *mut c_void,
    _offset: u32,
) -> *mut c_void {
    if info.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return null_mut();
    }
    // SAFETY: the caller's contract (BITMAPINFOHEADER at `info`).
    let (header_size, width, height, bit_count) = unsafe {
        (
            (info as *const u32).read_unaligned(),
            (info.add(4) as *const i32).read_unaligned(),
            (info.add(8) as *const i32).read_unaligned(),
            (info.add(14) as *const u16).read_unaligned(),
        )
    };
    if header_size < 40 || width <= 0 || height == 0 || bit_count != 32 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return null_mut();
    }
    let Some((dib, bits)) = insert_dib(width, height, height < 0) else {
        return null_mut();
    };
    if !bits_out.is_null() {
        // SAFETY: the caller's contract.
        unsafe { *bits_out = bits };
    }
    dib
}

/// # Safety
/// `dc` is a DC from this slice; `obj` is a DIB from this slice.
pub(crate) unsafe extern "win64" fn SelectObject(dc: *mut c_void, obj: *mut c_void) -> *mut c_void {
    let mut objects = locked(&GDI_OBJECTS);
    let is_font = match objects.get(&(obj as usize)).map(|object| &**object) {
        Some(GdiObj::Font { .. }) => true,
        Some(GdiObj::Dib(_)) => false,
        _ => {
            set_last_error(ERROR_INVALID_HANDLE);
            return null_mut();
        }
    };
    let Some(target) = dc_of(&mut objects, dc as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return null_mut();
    };
    let slot = if is_font { &mut target.font } else { &mut target.bitmap };
    slot.replace(obj as usize).map_or(null_mut(), |prev| prev as *mut c_void)
}

/// Only the em height is kept: one embedded face serves every request (see `crate::dwrite`).
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe extern "win64" fn CreateFontW(
    height: i32,
    _width: i32,
    _escapement: i32,
    _orientation: i32,
    _weight: i32,
    _italic: u8,
    _underline: u8,
    _strikeout: u8,
    _charset: u8,
    _out_precision: u8,
    _clip_precision: u8,
    _quality: u8,
    _pitch_and_family: u8,
    _face: *const u16,
) -> *mut c_void {
    let em_px = if height < 0 {
        -height
    } else {
        ((height as f32) * 0.8) as i32
    }
    .max(1);
    gdi_insert(GdiObj::Font { em_px }) as *mut c_void
}

fn dc_font_em(objects: &GdiObjects, dc: usize) -> i32 {
    let Some(GdiObj::Dc(Dc { font: Some(font), .. })) = objects.get(&dc).map(|object| &**object)
    else {
        return 16;
    };
    match objects.get(font).map(|object| &**object) {
        Some(GdiObj::Font { em_px }) => *em_px,
        _ => 16,
    }
}

/// # Safety
/// `dc` is a DC from this slice; `string` holds `count` UTF-16 units.
pub(crate) unsafe extern "win64" fn GetTextExtentPoint32W(
    dc: *mut c_void,
    string: *const u16,
    count: i32,
    size: *mut [i32; 2],
) -> BOOL {
    if string.is_null() || size.is_null() || count < 0 {
        return fail(ERROR_INVALID_PARAMETER);
    }
    let em = dc_font_em(&locked(&GDI_OBJECTS), dc as usize);
    // SAFETY: the caller's contract.
    let slice = unsafe { std::slice::from_raw_parts(string, count as usize) };
    let text = String::from_utf16_lossy(slice);
    let raster = crate::dwrite::rasterize(&text, em as f32, [0, 0, 0, 0]);
    // SAFETY: the caller's contract.
    unsafe { *size = [raster.width, raster.height] };
    1
}

/// # Safety
/// `dc` carries a selected DIB from this slice; `string` follows `TextOutW`.
pub(crate) unsafe extern "win64" fn TextOutW(
    dc: *mut c_void,
    x: i32,
    y: i32,
    string: *const u16,
    count: i32,
) -> BOOL {
    if string.is_null() || count < 0 {
        return fail(ERROR_INVALID_PARAMETER);
    }
    // SAFETY: the caller's contract.
    let text = unsafe { std::slice::from_raw_parts(string, count as usize) };
    BOOL::from(draw_text(dc as usize, x, y, text, None, false))
}

/// A `COLORREF` (red in the low byte) as an opaque pixel of a DIB.
fn color_to_bgra(color: u32) -> [u8; 4] {
    let [red, green, blue, _] = color.to_le_bytes();
    [blue, green, red, 0xFF]
}

const BK_TRANSPARENT: i32 = 1;

/// Draws one line with its cell's corner at (`x`, `y`), only inside `clip` when there is one. It
/// goes over what is there when the DC's mode says so or `filled`: the background is drawn.
fn draw_text(
    dc: usize,
    x: i32,
    y: i32,
    text: &[u16],
    clip: Option<[i32; 4]>,
    filled: bool,
) -> bool {
    let (em, color, transparent) = {
        let mut objects = locked(&GDI_OBJECTS);
        let em = dc_font_em(&objects, dc);
        let Some(target) = dc_of(&mut objects, dc) else {
            return false;
        };
        (em, target.text_color, filled || target.bk_mode == BK_TRANSPARENT)
    };
    let text = String::from_utf16_lossy(text);
    let raster = crate::dwrite::rasterize(&text, em as f32, color_to_bgra(color));
    let Some([left, top, right, bottom]) = dc_clip(dc, clip) else {
        return false;
    };
    let cell = raster.pixels.as_chunks::<4>().0;
    edit_dc_pixels(
        dc,
        [
            left.max(x),
            top.max(y),
            right.min(x.saturating_add(raster.width)),
            bottom.min(y.saturating_add(raster.height)),
        ],
        |at_x, at_y, pixel| {
            let drawn = cell[((at_y - y) * raster.width + at_x - x) as usize];
            if !transparent {
                *pixel = drawn;
                return;
            }
            crate::d2d1::composite(pixel, drawn);
        },
    )
}

/// `clip` (left, top, right, bottom) within a DC's selected DIB.
fn dc_clip(dc: usize, clip: Option<[i32; 4]>) -> Option<[i32; 4]> {
    let (width, height) = dc_bitmap_size(dc)?;
    let [left, top, right, bottom] = clip.unwrap_or([0, 0, width, height]);
    Some([
        left.max(0),
        top.max(0),
        right.min(width),
        bottom.min(height),
    ])
}

/// Calls `edit` with each pixel of `area` (left, top, right, bottom), which lies within the DC's
/// selected 32-bit DIB. An empty area is none.
fn edit_dc_pixels(
    dc: usize,
    [left, top, right, bottom]: [i32; 4],
    mut edit: impl FnMut(i32, i32, &mut [u8; 4]),
) -> bool {
    let mut objects = locked(&GDI_OBJECTS);
    let Some(dib) = selected_dib(&mut objects, dc).filter(|dib| dib.bit_count == 32) else {
        return false;
    };
    let rows = dib.height.unsigned_abs() as i32;
    let pixels = dib.data.as_chunks_mut::<4>().0;
    for y in top..bottom {
        let row = if dib.top_down { y } else { rows - 1 - y };
        for x in left..right {
            edit(x, y, &mut pixels[(row * dib.width + x) as usize]);
        }
    }
    true
}

const ETO_OPAQUE: u32 = 0x0002;
const ETO_CLIPPED: u32 = 0x0004;
const ETO_GLYPH_INDEX: u32 = 0x0010;

/// `spacing` is not used: the text keeps its font's own advances. Glyph indices are refused, as
/// they name glyphs of a font we do not have.
///
/// # Safety
/// `dc` carries a selected DIB from this slice; `rect` is null or four readable `i32`s; `string`
/// holds `count` UTF-16 units, and may be null when that is 0.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe extern "win64" fn ExtTextOutW(
    dc: *mut c_void,
    x: i32,
    y: i32,
    options: u32,
    rect: *const [i32; 4],
    string: *const u16,
    count: u32,
    _spacing: *const i32,
) -> BOOL {
    if options & ETO_GLYPH_INDEX != 0 || (string.is_null() && count > 0) {
        return fail(ERROR_INVALID_PARAMETER);
    }
    // SAFETY: the caller's contract.
    let rect = unsafe { rect.as_ref() }.copied();
    let fill = rect.filter(|_| options & ETO_OPAQUE != 0);
    if let Some(rect) = fill {
        // A DC's background color is white until it is set, which nothing here does.
        let filled = dc_clip(dc as usize, Some(rect)).is_some_and(|area| {
            edit_dc_pixels(dc as usize, area, |_, _, pixel| *pixel = [0xFF; 4])
        });
        if !filled {
            return 0;
        }
    }
    if count == 0 {
        return 1;
    }
    // SAFETY: the caller's contract; checked non-null.
    let text = unsafe { std::slice::from_raw_parts(string, count as usize) };
    let clip = rect.filter(|_| options & ETO_CLIPPED != 0);
    BOOL::from(draw_text(dc as usize, x, y, text, clip, fill.is_some()))
}

pub(crate) fn dc_bitmap_size(dc: usize) -> Option<(i32, i32)> {
    let mut objects = locked(&GDI_OBJECTS);
    selected_dib(&mut objects, dc).map(|dib| (dib.width, dib.height.unsigned_abs() as i32))
}

/// Copy top-down rows into a DC's selected DIB at a display offset.
pub(crate) fn blit_to_dc_at(
    dc: usize,
    pixels: &[u8],
    width: i32,
    height: i32,
    origin_x: i32,
    origin_y: i32,
) -> bool {
    let mut objects = locked(&GDI_OBJECTS);
    let Some(dib) = selected_dib(&mut objects, dc) else {
        return false;
    };
    let rows = dib.height.unsigned_abs() as i32;
    let stride = dib_stride(dib.width, 32).unwrap_or(0);
    let src_stride = dib_stride(width, 32).unwrap_or(0);
    if stride == 0 || src_stride == 0 {
        return false;
    }
    for row in 0..height {
        let target_y = origin_y + row;
        if target_y < 0 || target_y >= rows {
            continue;
        }
        let memory_row = if dib.top_down {
            target_y
        } else {
            rows - 1 - target_y
        };
        let copy = (width.min(dib.width - origin_x.max(0))).max(0) as usize * 4;
        if copy == 0 {
            continue;
        }
        let from = row as usize * src_stride;
        let to = memory_row as usize * stride + origin_x.max(0) as usize * 4;
        if from + copy <= pixels.len() && to + copy <= dib.data.len() {
            dib.data[to..to + copy].copy_from_slice(&pixels[from..from + copy]);
        }
    }
    true
}

/// Top-down BGRA rows of a DC's selected DIB, cloned for presentation.
pub(crate) fn dc_pixels(dc: usize) -> Option<(Vec<u8>, i32, i32)> {
    let mut objects = locked(&GDI_OBJECTS);
    let dib = selected_dib(&mut objects, dc).filter(|dib| dib.bit_count == 32)?;
    let (width, rows) = (dib.width, dib.height.unsigned_abs() as i32);
    let stride = dib_stride(width, 32)?;
    let data = &dib.data;
    let mut out = vec![0u8; (stride * rows as usize).min(data.len())];
    for row in 0..rows as usize {
        let src_row = if dib.top_down {
            row
        } else {
            rows as usize - 1 - row
        };
        let copy = stride.min(data.len().saturating_sub(src_row * stride));
        out[row * stride..row * stride + copy]
            .copy_from_slice(&data[src_row * stride..src_row * stride + copy]);
    }
    Some((out, width, rows))
}

/// # Safety
/// `info` is null or a writable `BITMAPINFO`; `bits_out` follows `GetDIBits`.
pub(crate) unsafe extern "win64" fn GetDIBits(
    _dc: *mut c_void,
    bitmap: *mut c_void,
    start_line: u32,
    lines: u32,
    bits_out: *mut c_void,
    info: *mut u8,
    _usage: u32,
) -> i32 {
    let objects = locked(&GDI_OBJECTS);
    let Some(GdiObj::Dib(dib)) = objects.get(&(bitmap as usize)).map(|object| &**object) else {
        return fail(ERROR_INVALID_HANDLE);
    };
    let rows = dib.height.unsigned_abs() as usize;
    let stride = dib_stride(dib.width, dib.bit_count).unwrap_or(0);
    if !info.is_null() {
        // SAFETY: the caller guarantees a BITMAPINFO at `info`.
        unsafe {
            (info.cast::<u32>()).write_unaligned(40);
            (info.add(4) as *mut i32).write_unaligned(dib.width);
            (info.add(8) as *mut i32).write_unaligned(dib.height);
            (info.add(12) as *mut u16).write_unaligned(1);
            (info.add(14) as *mut u16).write_unaligned(dib.bit_count);
            (info.add(16) as *mut u32).write_unaligned(0);
            (info.add(20) as *mut u32).write_unaligned((stride * rows) as u32);
        }
    }
    if bits_out.is_null() {
        return rows as i32;
    }
    let wanted = if lines == 0 { rows } else { lines as usize };
    let count = wanted.min(rows.saturating_sub(start_line as usize));
    // Orientation: stored rows are bottom-up unless top_down; the output
    // follows the sign of the height we just wrote into `info`.
    let flip = !info.is_null() && (dib.top_down == (dib.height >= 0));
    for row in 0..count {
        let src = if flip {
            rows - 1 - (start_line as usize + row)
        } else {
            start_line as usize + row
        };
        let from = src * stride;
        let copy = stride.min(dib.data.len().saturating_sub(from));
        // SAFETY: the caller guarantees `count` rows of stride at `bits_out`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                dib.data.as_ptr().add(from),
                bits_out.cast::<u8>().add(row * stride),
                copy,
            );
        }
    }
    count as i32
}

/// # Safety
/// Both DCs carry selected DIBs from this slice; rects follow `StretchBlt`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe extern "win64" fn StretchBlt(
    dst_dc: *mut c_void,
    dst_x: i32,
    dst_y: i32,
    dst_w: i32,
    dst_h: i32,
    src_dc: *mut c_void,
    src_x: i32,
    src_y: i32,
    src_w: i32,
    src_h: i32,
    _rop: u32,
) -> BOOL {
    let Some((pixels, sw, sh)) = dc_pixels(src_dc as usize) else {
        return fail(ERROR_INVALID_HANDLE);
    };
    if dst_w <= 0 || dst_h <= 0 || src_w <= 0 || src_h <= 0 {
        return 0;
    }
    let mut objects = locked(&GDI_OBJECTS);
    let Some(dib) = selected_dib(&mut objects, dst_dc as usize) else {
        if dc_of(&mut objects, dst_dc as usize).and_then(|dc| dc.bitmap).is_some() {
            return 0;
        }
        return fail(ERROR_INVALID_HANDLE);
    };
    let dst_rows = dib.height.unsigned_abs() as i32;
    let stride = dib_stride(dib.width, 32).unwrap_or(0);
    for dy in 0..dst_h {
        let sy = src_y + (dy * src_h / dst_h.max(1));
        if sy < 0 || sy >= sh {
            continue;
        }
        for dx in 0..dst_w {
            let sx = src_x + (dx * src_w / dst_w.max(1));
            if sx < 0 || sx >= sw {
                continue;
            }
            let at = (sy as usize * sw as usize + sx as usize) * 4;
            let target_x = dst_x + dx;
            let target_y = dst_y + dy;
            if target_x < 0 || target_y < 0 || target_x >= dib.width || target_y >= dst_rows {
                continue;
            }
            let memory_row = if dib.top_down {
                target_y
            } else {
                dst_rows - 1 - target_y
            } as usize;
            let to = memory_row * stride + target_x as usize * 4;
            if at + 4 <= pixels.len() && to + 4 <= dib.data.len() {
                dib.data[to..to + 4].copy_from_slice(&pixels[at..at + 4]);
            }
        }
    }
    1
}

/// # Safety
/// `out` holds `size` bytes when non-null.
pub(crate) unsafe extern "win64" fn DwmGetWindowAttribute(
    _hwnd: usize,
    _attribute: u32,
    out: *mut c_void,
    size: u32,
) -> i32 {
    if out.is_null() || size == 0 {
        return ERROR_INVALID_PARAMETER as i32;
    }
    // SAFETY: the caller guarantees `size` writable bytes at `out`.
    unsafe { std::ptr::write_bytes(out.cast::<u8>(), 0, size.min(64) as usize) };
    0
}

stubs! {
    /// The guest SEH machinery owns real exception codes; filters that read
    /// this (ViceHook's fault logs) get the access-violation code they expect
    /// for the common case.
    fn GetExceptionCode() -> u32 = 0xC000_0005;
    fn HidD_GetAttributes(_handle: *mut c_void, _attrs: *mut u8) -> BOOL =
        fail(ERROR_NO_MORE_ITEMS);
    fn HidD_FreePreparsedData(_preparsed: *mut c_void) -> BOOL = 1;
    /// SetupAPI device enumeration is empty on this host (pads come through
    /// evdev/gameinput, not SetupAPI): every query ends immediately.
    fn SetupDiGetClassDevsW(
        _guid: *const c_void,
        _enumerator: *const u16,
        _hwnd: usize,
        _flags: u32,
    ) -> *mut c_void = {
        set_last_error(ERROR_NO_MORE_ITEMS);
        usize::MAX as *mut c_void
    };
    fn SetupDiEnumDeviceInterfaces(
        _devinfo: *mut c_void,
        _instance: *mut c_void,
        _guid: *const c_void,
        _member_index: u32,
        _interface_data: *mut u8,
    ) -> BOOL = fail(ERROR_NO_MORE_ITEMS);
    fn SetupDiGetDeviceInterfaceDetailW(
        _devinfo: *mut c_void,
        _interface_data: *const u8,
        _detail: *mut u8,
        _required: *mut u32,
        _device_info_data: *mut u8,
    ) -> BOOL = fail(ERROR_NO_MORE_ITEMS);
    fn SetupDiDestroyDeviceInfoList(_devinfo: *mut c_void) -> BOOL = 1;
}

/// No HID devices are enumerated on this host: the GUID query is answered
/// (it is a constant), device opens fail as "no more items".
pub(crate) unsafe extern "win64" fn HidD_GetHidGuid(out: *mut u8) {
    if !out.is_null() {
        // GUID {4D1E55B2-F16F-11CF-88CB-001111000030} in memory layout.
        const HID_GUID: [u8; 16] = [
            0xB2, 0x55, 0x1E, 0x4D, 0x6F, 0xF1, 0xCF, 0x11, 0x88, 0xCB, 0x00, 0x11, 0x11, 0x00,
            0x00, 0x30,
        ];
        // SAFETY: the caller guarantees 16 writable bytes.
        unsafe { std::ptr::copy_nonoverlapping(HID_GUID.as_ptr(), out, 16) };
    }
}

pub(crate) unsafe extern "win64" fn HidD_GetPreparsedData(
    _handle: *mut c_void,
    out: *mut *mut c_void,
) -> BOOL {
    if !out.is_null() {
        unsafe { *out = std::ptr::null_mut() };
    }
    fail(ERROR_NO_MORE_ITEMS)
}

/// # Safety
/// `caps` holds a 36-byte `HIDP_CAPS` when non-null.
pub(crate) unsafe extern "win64" fn HidP_GetCaps(preparsed: *mut c_void, caps: *mut u8) -> u32 {
    if preparsed.is_null() || caps.is_null() {
        return STATUS_INVALID_PARAMETER as u32;
    }
    // SAFETY: the caller guarantees the caps buffer.
    unsafe { std::ptr::write_bytes(caps, 0, 36) };
    0
}

aligned_trampolines! {
    pengvin_gdi_settextcolor_align => SetTextColor(0),
    pengvin_gdi_setbkmode_align => SetBkMode(0),
    pengvin_gdi_textoutw_align => TextOutW(1),
    pengvin_gdi_exttextoutw_align => ExtTextOutW(4),
    pengvin_gdi_gettextextent_align => GetTextExtentPoint32W(0),
    pengvin_gdi_selectobject_align => SelectObject(0),
    pengvin_gdi_createdibsection_align => CreateDIBSection(2),
    pengvin_gdi_createcompatibledc_align => CreateCompatibleDC(0),
    pengvin_gdi_deleteobject_align => DeleteObject(0),
    pengvin_gdi_deletedc_align => DeleteDC(0),
}

pub fn resolve(dll: &str, name: &str) -> Option<usize> {
    if let Some(address) = crate::winsock::resolve(dll, name) {
        return Some(address);
    }
    if let Some(address) = crate::wic::resolve(dll, name) {
        return Some(address);
    }
    if name.starts_with('#') {
        return None;
    }
    resolve_exports! { name;
        MultiByteToWideChar, WideCharToMultiByte, CompareStringOrdinal, CompareStringEx,
        GetUserDefaultLocaleName, GetUserDefaultGeoName, GetSystemDefaultLocaleName,
        IsValidLocaleName, LocaleNameToLCID,
        GetACP, GetOEMCP, lstrlenW, lstrlenA, lstrcpynW, lstrcpynA, lstrcmpW,
        FormatMessageA, FormatMessageW, GetCPInfo, LCMapStringEx, GetLocaleInfoEx, CompareStringW,
        LCMapStringW, GetLocaleInfoW, IsValidLocale, GetUserDefaultLCID, GetUserDefaultUILanguage,
        EnumSystemLocalesW,
        GetEnvironmentStringsW, FreeEnvironmentStringsW, GetDateFormatW, IsValidCodePage,
        FlushInstructionCache,
        CreateCompatibleBitmap, GetDIBits, SetStretchBltMode, StretchBlt, CreateFontW, GdiFlush,
        DwmGetWindowAttribute,
        HidD_GetHidGuid, HidD_GetAttributes, HidD_GetPreparsedData, HidD_FreePreparsedData,
        HidP_GetCaps,
        SetupDiGetClassDevsW, SetupDiEnumDeviceInterfaces, SetupDiGetDeviceInterfaceDetailW,
        SetupDiDestroyDeviceInfoList,
        GetExceptionCode, GetStringTypeW,
        BCryptGenRandom, ProcessPrng, D3D12CreateDevice,
        BCryptOpenAlgorithmProvider, BCryptCloseAlgorithmProvider, BCryptGetProperty,
        BCryptCreateHash, BCryptHashData, BCryptFinishHash, BCryptDestroyHash, CoInitialize,
        CoInitializeEx, CoUninitialize, RoInitialize, RoUninitialize, CoCreateGuid, StringFromGUID2,
        CoTaskMemAlloc, CoTaskMemRealloc, CoTaskMemFree, PropVariantClear,
        EventRegister, EventUnregister, EventWrite, EventWriteTransfer, EventEnabled,
        EventProviderEnabled, EventSetInformation, GetAdaptersAddresses,
        WinHttpOpen, WinHttpConnect, WinHttpOpenRequest,
        WinHttpSendRequest, WinHttpReceiveResponse, WinHttpReadData, WinHttpWriteData,
        WinHttpQueryDataAvailable,
        WinHttpQueryHeaders, WinHttpQueryOption, WinHttpSetOption, WinHttpSetTimeouts,
        WinHttpAddRequestHeaders, WinHttpCloseHandle, WinHttpSetStatusCallback, WinHttpCrackUrl,
        WinHttpWebSocketCompleteUpgrade, WinHttpWebSocketSend, WinHttpWebSocketReceive,
        WinHttpWebSocketShutdown, WinHttpWebSocketClose, WinHttpWebSocketQueryCloseStatus,
        CertOpenSystemStoreW, CertFindChainInStore, CertFreeCertificateChain, CertCloseStore,
        OutputDebugStringA, OutputDebugStringW, IsDebuggerPresent, DebugBreak,
        CheckRemoteDebuggerPresent, EncodePointer, DecodePointer, GetEnvironmentVariableW,
        GetEnvironmentVariableA, SetEnvironmentVariableA, SetEnvironmentVariableW, _putenv_s,
        getenv_s, _wgetenv_s, GetSystemInfo,
        SymInitialize, SymCleanup, MiniDumpWriteDump, RegGetValueW, GetPackagesByPackageFamily,
        GetCurrentPackageId;
        // psapi names are the K32 implementations under their unprefixed imports.
        "EnumProcessModules" => crate::thread::K32EnumProcessModules as *const () as usize,
        "EnumProcessModulesEx" => crate::thread::K32EnumProcessModules as *const () as usize,
        "GetModuleBaseNameW" => crate::thread::K32GetModuleBaseNameW as *const () as usize,
        "GetModuleBaseNameA" => crate::thread::K32GetModuleBaseNameA as *const () as usize,
        "GetModuleFileNameExW" => crate::thread::K32GetModuleFileNameExW as *const () as usize,
        "GetModuleFileNameExA" => crate::thread::K32GetModuleFileNameExA as *const () as usize,
        "GetModuleInformation" => crate::thread::K32GetModuleInformation as *const () as usize,
        _ => return aligned_export(name),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn winhttp_async_callbacks_stream_a_request_off_the_caller_stack() {
        struct Driver {
            statuses: Vec<u32>,
            body: Vec<u8>,
            chunk: [u8; 32],
            callback_depth: usize,
            max_depth: usize,
            done: std::sync::mpsc::Sender<Box<Driver>>,
        }

        unsafe extern "win64" fn cb(
            req: HANDLE,
            ctx: usize,
            status: u32,
            info: *mut c_void,
            info_len: u32,
        ) {
            let state = unsafe { &mut *(ctx as *mut Driver) };
            state.callback_depth += 1;
            state.max_depth = state.max_depth.max(state.callback_depth);
            state.statuses.push(status);

            match status {
                0x0040_0000 => {
                    // WINHTTP_CALLBACK_STATUS_SENDREQUEST_COMPLETE -> WinHttpReceiveResponse
                    assert_eq!(unsafe { WinHttpReceiveResponse(req, null_mut()) }, 1);
                }
                0x0002_0000 => {
                    // WINHTTP_CALLBACK_STATUS_HEADERS_AVAILABLE -> QueryHeaders + QueryDataAvailable
                    let mut code: u32 = 0;
                    let mut len: u32 = size_of::<u32>() as u32;
                    assert_eq!(
                        unsafe {
                            WinHttpQueryHeaders(
                                req,
                                WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                                null(),
                                (&raw mut code).cast(),
                                &raw mut len,
                                null_mut(),
                            )
                        },
                        1
                    );
                    assert_eq!(code, 200);
                    assert_eq!(unsafe { WinHttpQueryDataAvailable(req, null_mut()) }, 1);
                }
                0x0004_0000 => {
                    let avail = unsafe { *(info as *const u32) };
                    if avail > 0 {
                        let to_read = (avail as usize).min(state.chunk.len()) as u32;
                        assert_eq!(
                            unsafe {
                                WinHttpReadData(
                                    req,
                                    state.chunk.as_mut_ptr().cast(),
                                    to_read,
                                    null_mut(),
                                )
                            },
                            1
                        );
                    } else {
                        assert_eq!(unsafe { WinHttpCloseHandle(req) }, 1);
                    }
                }
                0x0008_0000 => {
                    let n = info_len as usize;
                    state.body.extend_from_slice(&state.chunk[..n]);
                    assert_eq!(unsafe { WinHttpQueryDataAvailable(req, null_mut()) }, 1);
                }
                0x0000_0800 => {
                    state.callback_depth -= 1;
                    let finished = unsafe { Box::from_raw(ctx as *mut Driver) };
                    let _ = finished.done.clone().send(finished);
                    return;
                }
                other => panic!("unexpected WinHTTP status {other:#x}"),
            }

            state.callback_depth -= 1;
        }

        let (done, finished) = std::sync::mpsc::channel();
        let driver = Box::new(Driver {
            statuses: Vec::new(),
            body: Vec::new(),
            chunk: [0; 32],
            callback_depth: 0,
            max_depth: 0,
            done,
        });
        let ctx_ptr = Box::into_raw(driver) as usize;

        let driver = unsafe {
            let agent = wide_nul("Test");
            let no_proxy = WINHTTP_ACCESS_TYPE_NO_PROXY;
            let session = WinHttpOpen(agent.as_ptr(), no_proxy, null(), null(), WINHTTP_FLAG_ASYNC);
            assert!(!session.is_null());
            let server = wide_nul("achievements.xboxlive.com");
            let conn = WinHttpConnect(session, server.as_ptr(), 443, 0);
            assert!(!conn.is_null());
            let (verb, object) = (wide_nul("GET"), wide_nul("/users/xuid(0)/achievements"));
            let req =
                WinHttpOpenRequest(conn, verb.as_ptr(), object.as_ptr(), null(), null(), null(), 0);
            assert!(!req.is_null());
            let dir = tempfile::tempdir().unwrap();
            let mut handles = locked(&HTTP_HANDLES);
            handles.get_mut(&(req as usize)).and_then(HttpHandle::request).unwrap().state_home =
                dir.path().to_owned();
            drop(handles);
            assert_eq!(
                WinHttpSetStatusCallback(req, cb as *mut c_void, u32::MAX, 0),
                null_mut()
            );
            assert_eq!(WinHttpSendRequest(req, null(), 0, null_mut(), 0, 0, ctx_ptr), 1);

            let driver = finished.recv_timeout(std::time::Duration::from_secs(5)).expect("async WinHTTP sequence must complete");
            assert_eq!(WinHttpCloseHandle(conn), 1);
            assert_eq!(WinHttpCloseHandle(session), 1);
            driver
        };

        assert_eq!(
            driver.max_depth, 1,
            "async WinHTTP callbacks must unwind instead of recursing on the same stack"
        );
        assert_eq!(driver.statuses.first().copied(), Some(0x0040_0000));
        assert_eq!(driver.statuses.last().copied(), Some(0x0000_0800));
        assert!(driver.body.len() > 200, "multi-chunk GET body must stream completely");
    }
}

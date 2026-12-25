#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]

use std::collections::HashMap;
use std::ffi::{CString, c_void};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use std::ops::Range;

use pengvin_linux::mem::{self, Access, Owner, PAGE, Place, Refused, State, Table};

use crate::fail;
use crate::winerror::{
    ERROR_ACCESS_DENIED, ERROR_BAD_LENGTH, ERROR_FILE_NOT_FOUND, ERROR_INVALID_HANDLE,
    ERROR_INVALID_PARAMETER, ERROR_NOACCESS, ERROR_NOT_ENOUGH_MEMORY,
};
use crate::watch;

pub const GRANULARITY: usize = 64 << 10;

pub(crate) const NOTE_PLACEHOLDER: u64 = 1;
pub(crate) const NOTE_FREE: u64 = 2;
pub(crate) const NOTE_WATCHED: u64 = 4;
const NOTE_ORIGIN_SHIFT: u32 = 8;

fn free_placeholder(note: u64) -> bool {
    note & (NOTE_PLACEHOLDER | NOTE_FREE) == NOTE_PLACEHOLDER | NOTE_FREE
}

pub fn access_of(page: PAGE_PROTECTION_FLAGS) -> Option<Access> {
    Some(match page {
        PAGE_NOACCESS => Access::None,
        PAGE_READONLY => Access::Read,
        PAGE_READWRITE => Access::ReadWrite,
        PAGE_EXECUTE_READ => Access::ReadExecute,
        PAGE_EXECUTE_READWRITE => Access::ReadWriteExecute,
        _ => return None,
    })
}

pub fn protection_of(access: Access) -> PAGE_PROTECTION_FLAGS {
    match access {
        Access::None => PAGE_NOACCESS,
        Access::Read => PAGE_READONLY,
        Access::ReadWrite => PAGE_READWRITE,
        Access::ReadExecute => PAGE_EXECUTE_READ,
        Access::ReadWriteExecute => PAGE_EXECUTE_READWRITE,
    }
}

pub(crate) fn set_errno(code: libc::c_int) {
    unsafe { *libc::__errno_location() = code };
}

fn taken<T>(result: Result<T, Refused>) -> Option<T> {
    result.map_err(|refused| set_errno(refused.errno())).ok()
}

fn whole_pages(at: usize, len: usize) -> Result<Range<usize>, Refused> {
    let end = at
        .checked_add(len)
        .and_then(|end| end.checked_next_multiple_of(PAGE))
        .filter(|_| len > 0)
        .ok_or(Refused::Asked)?;
    Ok(at - at % PAGE..end)
}

fn reserve(place: Place, len: usize, align: usize, note: u64) -> Option<usize> {
    let len = len
        .checked_next_multiple_of(GRANULARITY)
        .filter(|&len| len != 0);
    taken(len.ok_or(Refused::Asked).and_then(|len| {
        mem::transact(|table| table.reserve(place, len, align.max(GRANULARITY), Owner::Title, note))
    }))
}

fn commit(at: usize, len: usize, access: Access) -> bool {
    taken(mem::transact(|table| {
        let range = whole_pages(at, len)?;
        let reservation = table.reservation(range.start).ok_or(Refused::NotReserved)?;
        if range.end <= reservation.range.end
            && free_placeholder(reservation.shell)
            && table.over(range).iter().any(|row| !row.source.shown())
        {
            return Err(Refused::Shape);
        }
        table.commit(at, len, access)
    }))
    .is_some()
}

fn decommit(at: usize, len: usize) -> bool {
    taken(mem::transact(|table| {
        let reservation = table.reservation(at).ok_or(Refused::NotReserved)?;
        if free_placeholder(reservation.shell) {
            return Err(Refused::Shape);
        }
        table.decommit(at, len)
    }))
    .is_some()
}

fn placeholder_over(table: &Table, at: usize, len: usize) -> Result<(Range<usize>, u64), Refused> {
    let end = at
        .checked_add(len)
        .filter(|_| len != 0)
        .ok_or(Refused::Asked)?;
    let reservation = table.reservation(at).ok_or(Refused::NotReserved)?;
    if end > reservation.range.end {
        return Err(Refused::NotReserved);
    }
    if reservation.shell & NOTE_PLACEHOLDER == 0 {
        return Err(Refused::Shape);
    }
    Ok((reservation.range, reservation.shell))
}

fn preserve(at: usize, len: usize) -> bool {
    taken(mem::transact(|table| {
        if !at.is_multiple_of(GRANULARITY) || !len.is_multiple_of(GRANULARITY) {
            return Err(Refused::Asked);
        }
        let (held, note) = placeholder_over(table, at, len)?;
        let whole = held == (at..at + len);
        if note & NOTE_FREE != 0 {
            return if whole {
                Err(Refused::Shape)
            } else {
                table.split(at..at + len)
            };
        }
        if !whole {
            return Err(Refused::Shape);
        }
        let rows = table.over(held);
        if rows.iter().any(|row| row.source.shown()) {
            return Err(Refused::Stores);
        }
        if rows.iter().any(|row| row.state == State::Committed) {
            table.decommit(at, len)?;
        }
        table.mark(at, note | NOTE_FREE)
    }))
    .is_some()
}

fn coalesce(at: usize, len: usize) -> bool {
    taken(mem::transact(|table| {
        let end = at.checked_add(len).ok_or(Refused::Asked)?;
        let first = table
            .reservation(at)
            .filter(|first| first.range.start == at);
        if !first.is_some_and(|first| free_placeholder(first.shell)) {
            return Err(Refused::Shape);
        }
        table.join(at..end)
    }))
    .is_some()
}

fn replace(at: usize, len: usize, committed: Option<Access>) -> bool {
    taken(mem::transact(|table| {
        let (held, note) = placeholder_over(table, at, len)?;
        if held != (at..at + len) || note & NOTE_FREE == 0 {
            return Err(Refused::Shape);
        }
        if table
            .over(held)
            .iter()
            .any(|row| row.state == State::Committed)
        {
            return Err(Refused::Shape);
        }
        if let Some(access) = committed {
            table.commit(at, len, access)?;
        }
        table.mark(at, note & !NOTE_FREE)
    }))
    .is_some()
}

fn release(base: usize) -> bool {
    taken(mem::release(base)).is_some()
}

pub type HANDLE = *mut c_void;
pub type BOOL = i32;
pub type VIRTUAL_ALLOCATION_TYPE = u32;
pub type VIRTUAL_FREE_TYPE = u32;
pub type PAGE_PROTECTION_FLAGS = u32;
pub type PAGE_TYPE = u32;
pub type UNMAP_VIEW_OF_FILE_FLAGS = u32;
pub type MEM_EXTENDED_PARAMETER_TYPE = i32;

pub const MEM_COMMIT: VIRTUAL_ALLOCATION_TYPE = 4096u32;
pub const MEM_RESERVE: VIRTUAL_ALLOCATION_TYPE = 8192u32;
pub const MEM_DECOMMIT: VIRTUAL_FREE_TYPE = 16384u32;
pub const MEM_RELEASE: VIRTUAL_FREE_TYPE = 32768u32;
pub const MEM_FREE: VIRTUAL_ALLOCATION_TYPE = 65536u32;
pub const MEM_PRIVATE: PAGE_TYPE = 131072u32;
pub const MEM_IMAGE: PAGE_TYPE = 16777216u32;
pub const MEM_MAPPED: PAGE_TYPE = 262144u32;
pub const MEM_RESERVE_PLACEHOLDER: VIRTUAL_ALLOCATION_TYPE = 262144u32;
pub const MEM_REPLACE_PLACEHOLDER: VIRTUAL_ALLOCATION_TYPE = 16384u32;
pub const MEM_PRESERVE_PLACEHOLDER: UNMAP_VIEW_OF_FILE_FLAGS = 2u32;
pub const MEM_COALESCE_PLACEHOLDERS: VIRTUAL_FREE_TYPE = 1u32;
pub const MEM_LARGE_PAGES: VIRTUAL_ALLOCATION_TYPE = 536870912u32;
pub const MEM_WRITE_WATCH: VIRTUAL_ALLOCATION_TYPE = 0x0020_0000;
pub const WRITE_WATCH_FLAG_RESET: u32 = 1;
pub const MEM_RESET: VIRTUAL_ALLOCATION_TYPE = 524288u32;
pub const MEM_RESET_UNDO: VIRTUAL_ALLOCATION_TYPE = 16777216u32;
pub const MEM_TOP_DOWN: VIRTUAL_ALLOCATION_TYPE = 1048576u32;
pub const PAGE_NOACCESS: PAGE_PROTECTION_FLAGS = 1u32;
pub const PAGE_READONLY: PAGE_PROTECTION_FLAGS = 2u32;
pub const PAGE_READWRITE: PAGE_PROTECTION_FLAGS = 4u32;
pub const PAGE_EXECUTE: PAGE_PROTECTION_FLAGS = 16u32;
pub const PAGE_EXECUTE_READ: PAGE_PROTECTION_FLAGS = 32u32;
pub const PAGE_EXECUTE_READWRITE: PAGE_PROTECTION_FLAGS = 64u32;
pub const PAGE_WRITECOPY: PAGE_PROTECTION_FLAGS = 8u32;
pub const PAGE_EXECUTE_WRITECOPY: PAGE_PROTECTION_FLAGS = 128u32;
pub const PAGE_GUARD: PAGE_PROTECTION_FLAGS = 256u32;
pub const PAGE_NOCACHE: PAGE_PROTECTION_FLAGS = 512u32;
pub const PAGE_WRITECOMBINE: PAGE_PROTECTION_FLAGS = 1024u32;
pub const MemExtendedParameterAddressRequirements: MEM_EXTENDED_PARAMETER_TYPE = 1i32;

const USER_END: usize = 1 << 47;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MEMORY_BASIC_INFORMATION {
    pub BaseAddress: *mut c_void,
    pub AllocationBase: *mut c_void,
    pub AllocationProtect: PAGE_PROTECTION_FLAGS,
    pub PartitionId: u16,
    pub RegionSize: usize,
    pub State: VIRTUAL_ALLOCATION_TYPE,
    pub Protect: PAGE_PROTECTION_FLAGS,
    pub Type: PAGE_TYPE,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MEM_ADDRESS_REQUIREMENTS {
    pub LowestStartingAddress: *mut c_void,
    pub HighestEndingAddress: *mut c_void,
    pub Alignment: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MEM_EXTENDED_PARAMETER {
    pub Anonymous1: MEM_EXTENDED_PARAMETER_0,
    pub Anonymous2: MEM_EXTENDED_PARAMETER_1,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MEM_EXTENDED_PARAMETER_0 {
    pub _bitfield: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union MEM_EXTENDED_PARAMETER_1 {
    pub ULong64: u64,
    pub Pointer: *mut c_void,
    pub Size: usize,
    pub Handle: HANDLE,
    pub ULong: u32,
}

macro_rules! zeroed_default {
    ($($ty:ty),+) => {
        $(
            impl Default for $ty {
                fn default() -> Self {
                    // SAFETY: integers and raw pointers; all zero is valid.
                    unsafe { core::mem::zeroed() }
                }
            }
        )+
    };
}

zeroed_default!(
    MEMORY_BASIC_INFORMATION,
    MEM_ADDRESS_REQUIREMENTS,
    MEM_EXTENDED_PARAMETER,
    MEM_EXTENDED_PARAMETER_1
);

fn errno() -> libc::c_int {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

/// Runs a call with `errno` cleared; if it is `refused` and nothing in it set
/// `errno` (no failing system call, no more fitting code set on the way), sets
/// `EINVAL`, so a caller logging [`std::io::Error::last_os_error`] after a
/// refusal reads why, not a stale error.
fn explained<T>(refused: impl Fn(&T) -> bool, call: impl FnOnce() -> T) -> T {
    set_errno(0);
    let got = call();
    if refused(&got) && errno() == 0 {
        set_errno(libc::EINVAL);
    }
    got
}

/// # Safety
///
/// None needed; `unsafe` only to match `windows-sys`, whose callers wrap it
/// in `unsafe {}`.
pub unsafe fn GetCurrentProcess() -> HANDLE {
    usize::MAX as HANDLE
}

fn is_current(process: HANDLE) -> bool {
    process.is_null() || process as usize == usize::MAX
}

/// `PAGE_NOCACHE` and `PAGE_WRITECOMBINE` are dropped, as Wine does; `PAGE_GUARD` stays refused.
fn protection(page: PAGE_PROTECTION_FLAGS) -> Option<Access> {
    access_of(page & !(PAGE_NOCACHE | PAGE_WRITECOMBINE))
}

/// Both are no-ops: `MEM_RESET` only allows dropping contents, so keeping them is legal and
/// `MEM_RESET_UNDO` honestly succeeds; a range over the allocation's end fails (`ERROR_INVALID_ADDRESS`).
fn reset(at: usize, size: usize) -> *mut c_void {
    let page = at - at % PAGE;
    let inside = at
        .checked_add(size)
        .and_then(|end| end.checked_next_multiple_of(PAGE))
        .zip(mem::reservation(at))
        .is_some_and(|(end, held)| end <= held.range.end);
    if inside {
        page as *mut c_void
    } else {
        std::ptr::null_mut()
    }
}

/// # Safety
///
/// `params` points to `count` readable parameters (or `count` is 0), and an
/// address-requirements parameter's `Pointer` to a readable
/// [`MEM_ADDRESS_REQUIREMENTS`].
unsafe fn placement(params: *const MEM_EXTENDED_PARAMETER, count: u32) -> Option<(Place, usize)> {
    if count == 0 {
        return Some((Place::Anywhere, GRANULARITY));
    }
    if params.is_null() {
        return None;
    }
    // SAFETY: the caller's promise.
    let params = unsafe { std::slice::from_raw_parts(params, count as usize) };
    let mut place = Place::Anywhere;
    let mut align = GRANULARITY;
    for param in params {
        let kind = (param.Anonymous1._bitfield & 0xff) as MEM_EXTENDED_PARAMETER_TYPE;
        if kind != MemExtendedParameterAddressRequirements || !matches!(place, Place::Anywhere) {
            return None;
        }
        // SAFETY: every field of the union is plain data of pointer size.
        let req = unsafe { param.Anonymous2.Pointer } as *const MEM_ADDRESS_REQUIREMENTS;
        if req.is_null() {
            return None;
        }
        // SAFETY: the caller's promise.
        let req = unsafe { *req };
        let lowest = req.LowestStartingAddress as usize;
        let highest = match req.HighestEndingAddress as usize {
            0 => USER_END,
            end => end.checked_add(1)?,
        };
        if lowest >= highest {
            return None;
        }
        place = Place::Within { lowest, highest };
        align = req.Alignment.max(GRANULARITY);
    }
    Some((place, align))
}

/// # Safety
///
/// `extendedparameters` points to `parametercount` readable parameters, and
/// committing or reserving over `baseaddress` must not pull memory from
/// under live Rust references.
pub unsafe fn VirtualAlloc2(
    process: HANDLE,
    baseaddress: *const c_void,
    size: usize,
    allocationtype: VIRTUAL_ALLOCATION_TYPE,
    pageprotection: u32,
    extendedparameters: *mut MEM_EXTENDED_PARAMETER,
    parametercount: u32,
) -> *mut c_void {
    explained(
        |got: &*mut c_void| got.is_null(),
        // SAFETY: the caller's promise.
        || unsafe {
            alloc2(
                process,
                baseaddress,
                size,
                allocationtype,
                pageprotection,
                extendedparameters,
                parametercount,
            )
        },
    )
}

/// # Safety
///
/// As [`VirtualAlloc2`].
unsafe fn alloc2(
    process: HANDLE,
    baseaddress: *const c_void,
    size: usize,
    allocationtype: VIRTUAL_ALLOCATION_TYPE,
    pageprotection: u32,
    extendedparameters: *mut MEM_EXTENDED_PARAMETER,
    parametercount: u32,
) -> *mut c_void {
    let null = std::ptr::null_mut();
    // Only a placement hint: where a reservation goes is the kernel's (or
    // the address requirements') choice here.
    let allocationtype = allocationtype & !MEM_TOP_DOWN;
    if allocationtype == MEM_RESET || allocationtype == MEM_RESET_UNDO {
        if !is_current(process) || baseaddress.is_null() || size == 0 || parametercount != 0 {
            return null;
        }
        return reset(baseaddress as usize, size);
    }
    let reserve = allocationtype & MEM_RESERVE != 0;
    let commit = allocationtype & MEM_COMMIT != 0;
    let placeholder = allocationtype & MEM_RESERVE_PLACEHOLDER != 0;
    let replace = allocationtype & MEM_REPLACE_PLACEHOLDER != 0;
    let watch = allocationtype & MEM_WRITE_WATCH != 0;
    if !is_current(process)
        || allocationtype
            & !(MEM_RESERVE
                | MEM_COMMIT
                | MEM_RESERVE_PLACEHOLDER
                | MEM_REPLACE_PLACEHOLDER
                | MEM_WRITE_WATCH)
            != 0
        || (watch && !reserve)
        // Write watch over placeholders: no caller asks; not modelled.
        || (watch && (placeholder || replace))
        || !(reserve || commit)
        || size == 0
        || size > USER_END
    {
        return null;
    }
    let Some(prot) = protection(pageprotection) else {
        return null;
    };
    let base = baseaddress as usize;
    if placeholder && (!reserve || commit || replace || pageprotection != PAGE_NOACCESS) {
        return null;
    }
    if replace {
        if !reserve || base == 0 || parametercount != 0 {
            return null;
        }
        return if self::replace(base, size, commit.then_some(prot)) {
            baseaddress as *mut c_void
        } else {
            null
        };
    }
    if base == 0 || reserve {
        let (place, align, len) = if base == 0 {
            // SAFETY: the caller's promise.
            match unsafe { placement(extendedparameters, parametercount) } {
                Some((place, align)) => (place, align, size),
                None => return null,
            }
        } else {
            if parametercount != 0 {
                return null;
            }
            let start = base - base % GRANULARITY;
            let Some(end) = base.checked_add(size) else {
                return null;
            };
            (Place::At(start), GRANULARITY, end - start)
        };
        let note = if placeholder {
            static ORIGINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let origin = ORIGINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            NOTE_PLACEHOLDER | NOTE_FREE | origin << NOTE_ORIGIN_SHIFT
        } else if watch {
            NOTE_WATCHED
        } else {
            0
        };
        let Some(start) = self::reserve(place, len, align, note) else {
            return null;
        };
        if commit && !self::commit(start, len, prot) {
            let why = errno();
            release(start);
            set_errno(why);
            return null;
        }
        if watch && let Some(held) = mem::reservation(start) {
            watch::reserved(held.range.start, held.range.end);
        }
        return start as *mut c_void;
    }
    if parametercount != 0 || !self::commit(base, size, prot) {
        return null;
    }
    (base - base % PAGE) as *mut c_void
}

struct FileMapping {
    fd: OwnedFd,
    len: usize,
    max_prot: i32,
    copy_on_write: bool,
}

static MAPPED_VIEWS: LazyLock<Mutex<HashMap<usize, usize>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn mapping_protect(protect: PAGE_PROTECTION_FLAGS) -> Option<(i32, bool)> {
    // Equality chain (not a match): PAGE_* constants overlap as bit
    // patterns, which made later match arms unreachable. First match wins,
    // in the same order as before.
    let protect = protect & 0xFF;
    if protect == PAGE_NOACCESS {
        Some((libc::PROT_NONE, false))
    } else if protect == PAGE_READONLY {
        Some((libc::PROT_READ, false))
    } else if protect == PAGE_READWRITE {
        Some((libc::PROT_READ | libc::PROT_WRITE, false))
    } else if protect == PAGE_WRITECOPY {
        Some((libc::PROT_READ | libc::PROT_WRITE, true))
    } else if protect == PAGE_EXECUTE {
        Some((libc::PROT_EXEC, false))
    } else if protect == PAGE_EXECUTE_READ {
        Some((libc::PROT_READ | libc::PROT_EXEC, false))
    } else if protect == PAGE_EXECUTE_READWRITE {
        Some((libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC, false))
    } else if protect == PAGE_EXECUTE_WRITECOPY {
        Some((libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC, true))
    } else {
        None
    }
}

/// # Safety
///
/// `file` is null/`INVALID_HANDLE_VALUE` (anonymous) or a file handle from
/// the fs slice. The returned handle is closed with [`crate::sync::CloseHandle`];
/// views mapped from it remain valid until [`UnmapViewOfFile`].
pub unsafe extern "win64" fn CreateFileMappingW(
    file: *mut c_void,
    _attrs: *const c_void,
    protect: PAGE_PROTECTION_FLAGS,
    max_hi: u32,
    max_lo: u32,
    _name: *const u16,
) -> *mut c_void {
    let Some((max_prot, copy_on_write)) = mapping_protect(protect) else {
        return fail(ERROR_INVALID_PARAMETER, std::ptr::null_mut());
    };
    let size = ((u64::from(max_hi)) << 32) | u64::from(max_lo);
    let (fd, len) = if file.is_null() || file as usize == usize::MAX {
        if size == 0 {
            return fail(ERROR_INVALID_PARAMETER, std::ptr::null_mut());
        }
        let Ok(len) = usize::try_from(size) else {
            return fail(ERROR_NOT_ENOUGH_MEMORY, std::ptr::null_mut());
        };
        let Ok(off_len) = libc::off_t::try_from(len) else {
            return fail(ERROR_NOT_ENOUGH_MEMORY, std::ptr::null_mut());
        };
        // SAFETY: valid static NUL-terminated name and MFD_CLOEXEC flag.
        let raw_fd =
            unsafe { libc::memfd_create(c"pengvin-file-mapping".as_ptr(), libc::MFD_CLOEXEC) };
        if raw_fd < 0 {
            return fail(ERROR_NOT_ENOUGH_MEMORY, std::ptr::null_mut());
        }
        // SAFETY: `raw_fd` is a newly created owned descriptor.
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        // SAFETY: sizing the anonymous memfd backing store.
        if unsafe { libc::ftruncate(fd.as_raw_fd(), off_len) } < 0 {
            return fail(ERROR_NOT_ENOUGH_MEMORY, std::ptr::null_mut());
        }
        (fd, len)
    } else {
        // `PAGE_WRITECOPY` / `PAGE_EXECUTE_WRITECOPY` views map `MAP_PRIVATE`, so the
        // backing file must be opened read-only and never truncated or mutated.
        let writable_file = !copy_on_write && (max_prot & libc::PROT_WRITE != 0);
        let path = match crate::fs::handle_path(file, writable_file) {
            Ok(path) => path,
            Err(code) => return fail(code, std::ptr::null_mut()),
        };
        let Ok(cpath) = CString::new(path.as_os_str().as_bytes()) else {
            return fail(ERROR_INVALID_PARAMETER, std::ptr::null_mut());
        };
        let open_flags =
            (if writable_file { libc::O_RDWR } else { libc::O_RDONLY }) | libc::O_CLOEXEC;
        // SAFETY: `cpath` is a valid C string for the call.
        let raw_fd = unsafe { libc::open(cpath.as_ptr(), open_flags) };
        if raw_fd < 0 {
            // SAFETY: `__errno_location` returns the calling thread's errno slot.
            let err = unsafe { *libc::__errno_location() };
            let win_err = if matches!(err, libc::EACCES | libc::EPERM | libc::EROFS) {
                ERROR_ACCESS_DENIED
            } else {
                ERROR_FILE_NOT_FOUND
            };
            return fail(win_err, std::ptr::null_mut());
        }
        // SAFETY: `raw_fd` is a newly opened owned descriptor.
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: `st` is a valid out-pointer.
        if unsafe { libc::fstat(fd.as_raw_fd(), &mut st) } < 0 {
            return fail(ERROR_INVALID_HANDLE, std::ptr::null_mut());
        }
        let file_len = st.st_size.max(0) as usize;
        let len = if size == 0 {
            file_len
        } else {
            let Ok(n) = usize::try_from(size) else {
                return fail(ERROR_NOT_ENOUGH_MEMORY, std::ptr::null_mut());
            };
            n
        };
        if len == 0 {
            return fail(ERROR_INVALID_PARAMETER, std::ptr::null_mut());
        }
        if len > file_len {
            if !writable_file {
                // Non-writable mappings (`PAGE_READONLY`, `PAGE_WRITECOPY`, etc.) cannot extend
                // the backing file; mapping past EOF on Linux would raise `SIGBUS` on access.
                return fail(ERROR_NOT_ENOUGH_MEMORY, std::ptr::null_mut());
            }
            let Ok(off_len) = libc::off_t::try_from(len) else {
                return fail(ERROR_NOT_ENOUGH_MEMORY, std::ptr::null_mut());
            };
            // SAFETY: extending a writable file mapping's backing store.
            if unsafe { libc::ftruncate(fd.as_raw_fd(), off_len) } < 0 {
                return fail(ERROR_NOT_ENOUGH_MEMORY, std::ptr::null_mut());
            }
        }
        (fd, len)
    };
    let mapping = Arc::new(FileMapping {
        fd,
        len,
        max_prot,
        copy_on_write,
    });
    let Some(handle) = crate::sync::register_external_handle(mapping) else {
        return fail(ERROR_NOT_ENOUGH_MEMORY, std::ptr::null_mut());
    };
    handle
}

fn map_view(
    handle: *mut c_void,
    access: u32,
    offset: usize,
    size: usize,
    preferred: *mut c_void,
) -> *mut c_void {
    let Some(mapping) = crate::sync::lookup_external_handle::<FileMapping>(handle) else {
        return fail(ERROR_INVALID_HANDLE, std::ptr::null_mut());
    };
    let Some(remaining) = mapping.len.checked_sub(offset) else {
        return fail(ERROR_NOACCESS, std::ptr::null_mut());
    };
    let len = if size == 0 { remaining } else { size };
    if len == 0 || len > remaining {
        return fail(ERROR_NOACCESS, std::ptr::null_mut());
    }
    let Ok(off) = libc::off_t::try_from(offset) else {
        return fail(ERROR_NOACCESS, std::ptr::null_mut());
    };
    const FILE_MAP_COPY: u32 = 0x0001;
    const FILE_MAP_WRITE: u32 = 0x0002;
    const FILE_MAP_READ: u32 = 0x0004;
    const FILE_MAP_EXECUTE: u32 = 0x0020;
    const VALID_ACCESS: u32 = FILE_MAP_COPY | FILE_MAP_WRITE | FILE_MAP_READ | FILE_MAP_EXECUTE;
    if access & VALID_ACCESS == 0 {
        return fail(ERROR_INVALID_PARAMETER, std::ptr::null_mut());
    }
    // `FILE_MAP_ALL_ACCESS` (`0x000F_001F`) includes bit `0x0001` (`SECTION_QUERY`),
    // so copy-on-write applies when `FILE_MAP_COPY` is requested without `FILE_MAP_WRITE`.
    // `FILE_MAP_WRITE` / `FILE_MAP_ALL_ACCESS` require a shared-writable section
    // (`PAGE_READWRITE` / `PAGE_EXECUTE_READWRITE`), never a `PAGE_*WRITECOPY` section.
    let shared_write = access & FILE_MAP_WRITE != 0;
    let copy_access = access & FILE_MAP_COPY != 0 && !shared_write;
    let is_copy = mapping.copy_on_write || copy_access;
    let mut prot = libc::PROT_NONE;
    if access & (FILE_MAP_READ | FILE_MAP_WRITE) != 0 || copy_access {
        prot |= libc::PROT_READ;
    }
    if shared_write || copy_access {
        prot |= libc::PROT_WRITE;
    }
    if access & FILE_MAP_EXECUTE != 0 {
        prot |= libc::PROT_EXEC;
    }
    if (shared_write && (mapping.copy_on_write || mapping.max_prot & libc::PROT_WRITE == 0))
        || ((prot & libc::PROT_READ != 0) && (mapping.max_prot & libc::PROT_READ == 0))
        || ((prot & libc::PROT_EXEC != 0) && (mapping.max_prot & libc::PROT_EXEC == 0))
    {
        return fail(ERROR_ACCESS_DENIED, std::ptr::null_mut());
    }
    let flags = if is_copy {
        libc::MAP_PRIVATE
    } else {
        libc::MAP_SHARED
    };
    // SAFETY: offset/len bounds checked; `mapping` keeps `fd` alive across the syscall.
    let ptr = unsafe {
        libc::mmap(
            preferred,
            len,
            prot,
            flags,
            mapping.fd.as_raw_fd(),
            off,
        )
    };
    if ptr == libc::MAP_FAILED {
        return fail(ERROR_NOT_ENOUGH_MEMORY, std::ptr::null_mut());
    }
    MAPPED_VIEWS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(ptr as usize, len);
    ptr
}

/// # Safety
/// `handle` came from `CreateFileMappingW`.
pub unsafe extern "win64" fn MapViewOfFile(
    handle: *mut c_void,
    access: u32,
    offset_hi: u32,
    offset_lo: u32,
    size: usize,
) -> *mut c_void {
    unsafe {
        MapViewOfFileEx(
            handle,
            access,
            offset_hi,
            offset_lo,
            size,
            std::ptr::null_mut(),
        )
    }
}

/// # Safety
/// `handle` came from `CreateFileMappingW`; `preferred` is a hint only.
pub unsafe extern "win64" fn MapViewOfFileEx(
    handle: *mut c_void,
    access: u32,
    offset_hi: u32,
    offset_lo: u32,
    size: usize,
    preferred: *mut c_void,
) -> *mut c_void {
    map_view(
        handle,
        access,
        ((u64::from(offset_hi)) << 32 | u64::from(offset_lo)) as usize,
        size,
        preferred,
    )
}

/// # Safety
/// `ptr` came from `MapViewOfFile`/`MapViewOfFileEx`.
pub unsafe extern "win64" fn UnmapViewOfFile(ptr: *const c_void) -> BOOL {
    let view = MAPPED_VIEWS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&(ptr as usize));
    if let Some(len) = view {
        // SAFETY: `ptr` is a live `mmap` view of `len` bytes removed from `MAPPED_VIEWS`.
        unsafe { libc::munmap(ptr as *mut c_void, len) };
        1
    } else {
        fail(ERROR_INVALID_PARAMETER, 0)
    }
}

/// # Safety
///
/// As [`VirtualAlloc2`].
pub unsafe extern "win64" fn VirtualAlloc(
    lpaddress: *const c_void,
    dwsize: usize,
    flallocationtype: VIRTUAL_ALLOCATION_TYPE,
    flprotect: PAGE_PROTECTION_FLAGS,
) -> *mut c_void {
    // SAFETY: no extended parameters; the rest is the caller's promise.
    unsafe {
        VirtualAlloc2(
            std::ptr::null_mut(),
            lpaddress,
            dwsize,
            flallocationtype,
            flprotect,
            std::ptr::null_mut(),
            0,
        )
    }
}

/// # Safety
///
/// Nothing may still use the memory given back.
pub unsafe extern "win64" fn VirtualFree(
    lpaddress: *mut c_void,
    dwsize: usize,
    dwfreetype: VIRTUAL_FREE_TYPE,
) -> BOOL {
    const PRESERVE: VIRTUAL_FREE_TYPE = MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER;
    const COALESCE: VIRTUAL_FREE_TYPE = MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS;
    let at = lpaddress as usize;
    let ok = explained(
        |ok| !ok,
        || match dwfreetype {
            MEM_RELEASE => dwsize == 0 && release(at),
            MEM_DECOMMIT => {
                let len = if dwsize == 0 {
                    match mem::reservation(at) {
                        Some(held) => held.range.end - at,
                        None => return false,
                    }
                } else {
                    dwsize
                };
                decommit(at, len)
            }
            PRESERVE => dwsize != 0 && preserve(at, dwsize),
            COALESCE => dwsize != 0 && coalesce(at, dwsize),
            _ => false,
        },
    );
    ok as BOOL
}

/// # Safety
///
/// `lpfloldprotect` is writable, and no live Rust reference may rely on
/// the access taken away.
pub unsafe extern "win64" fn VirtualProtect(
    lpaddress: *const c_void,
    dwsize: usize,
    flnewprotect: PAGE_PROTECTION_FLAGS,
    lpfloldprotect: *mut PAGE_PROTECTION_FLAGS,
) -> BOOL {
    let old = explained(Option::is_none, || {
        if lpfloldprotect.is_null() {
            return None;
        }
        let (at, access) = (lpaddress as usize, protection(flnewprotect)?);
        taken(match mem::protect(at, dwsize, access) {
            // Our DLLs are code and tables of the host's images.
            Err(Refused::NotReserved) => mem::protect_host(at, dwsize, access),
            answer => answer,
        })
    });
    let Some(old) = old else {
        return 0;
    };
    // SAFETY: the caller's promise.
    unsafe { lpfloldprotect.write(protection_of(old)) };
    1
}

/// # Safety
///
/// `lpbuffer` is writable for `dwlength` bytes.
pub unsafe extern "win64" fn VirtualQuery(
    lpaddress: *const c_void,
    lpbuffer: *mut MEMORY_BASIC_INFORMATION,
    dwlength: usize,
) -> usize {
    let at = lpaddress as usize;
    if lpbuffer.is_null() || dwlength < size_of::<MEMORY_BASIC_INFORMATION>() || at >= USER_END {
        set_errno(libc::EINVAL);
        return 0;
    }
    let (info, _) = describe(at);
    // SAFETY: the caller's promise; the length was checked above.
    unsafe { lpbuffer.write(info) };
    size_of::<MEMORY_BASIC_INFORMATION>()
}

/// Who a region [`describe_all`] answers for belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Holder {
    Free,
    /// The title's own reservations.
    Title,
    /// The title's image, the host's images, PengVIn's own code near the title.
    Image,
    /// Any other mapping: the heap, stacks, the drivers' memory.
    Host,
}

/// What the title's `VirtualQuery` answers for `at`, below `USER_END`.
fn describe(at: usize) -> (MEMORY_BASIC_INFORMATION, Holder) {
    let page = at - at % PAGE;
    match mem::query(at) {
        Some(info) => (MEMORY_BASIC_INFORMATION {
            BaseAddress: page as *mut c_void,
            AllocationBase: info.reservation.range.start as *mut c_void,
            // An image's is PAGE_EXECUTE_WRITECOPY whatever its sections have, as Wine reports.
            AllocationProtect: if info.reservation.owner != Owner::Title {
                PAGE_EXECUTE_WRITECOPY
            } else {
                PAGE_NOACCESS
            },
            RegionSize: info.run.end - page,
            State: match info.state {
                State::Committed => MEM_COMMIT,
                State::Reserved => MEM_RESERVE,
            },
            Protect: match info.state {
                State::Committed => protection_of(info.access),
                State::Reserved => 0,
            },
            Type: if info.reservation.owner != Owner::Title {
                MEM_IMAGE
            } else {
                MEM_PRIVATE
            },
            ..Default::default()
        }, match info.reservation.owner {
            Owner::Title => Holder::Title,
            Owner::Image | Owner::Ours => Holder::Image,
        }),
        None => match mem::host_run(at) {
            // Our DLLs are code and tables of the host's images.
            Some(host) => (MEMORY_BASIC_INFORMATION {
                BaseAddress: page as *mut c_void,
                AllocationBase: host.image.start as *mut c_void,
                AllocationProtect: PAGE_EXECUTE_WRITECOPY,
                RegionSize: host.run.end - page,
                State: MEM_COMMIT,
                Protect: protection_of(host.access),
                Type: MEM_IMAGE,
                ..Default::default()
            }, Holder::Image),
            None => (MEMORY_BASIC_INFORMATION {
                BaseAddress: page as *mut c_void,
                RegionSize: [mem::next_reservation(at), mem::next_host_segment(at)]
                    .into_iter()
                    .flatten()
                    .fold(USER_END, usize::min)
                    - page,
                State: MEM_FREE,
                Protect: PAGE_NOACCESS,
                ..Default::default()
            }, Holder::Free),
        },
    }
}

/// `VirtualQuery` over the whole process: the title's memory as [`VirtualQuery`] answers it, and
/// every other mapping the kernel has as Windows would show it. `None` past user space.
///
/// Space held for the title but not reserved by it is free, as the title sees it.
pub fn describe_all(at: usize) -> Option<(MEMORY_BASIC_INFORMATION, Holder)> {
    if at >= USER_END {
        return None;
    }
    let (info, holder) = describe(at);
    if holder != Holder::Free {
        return Some((info, holder));
    }
    let page = info.BaseAddress as usize;
    let around = mem::around(page);
    let mapping = around.held.is_none().then(|| mem::mapping_at(page)).flatten();
    let Some(mapping) = mapping else {
        return Some((
            MEMORY_BASIC_INFORMATION {
                RegionSize: free_end(page) - page,
                ..info
            },
            Holder::Free,
        ));
    };
    // The kernel merges neighbouring mappings alike, ours among them: the host's part is what
    // lies between the table's and the images' edges.
    let gap = mem::host_gap(page);
    let start = mapping.range.start.max(around.before).max(gap.start);
    let end = [mapping.range.end, around.after, gap.end, USER_END]
        .into_iter()
        .fold(usize::MAX, usize::min);
    let protect = protection_of(mapping.access());
    let committed = mapping.prot != libc::PROT_NONE;
    let info = MEMORY_BASIC_INFORMATION {
        BaseAddress: page as *mut c_void,
        AllocationBase: start as *mut c_void,
        AllocationProtect: protect,
        RegionSize: end - page,
        State: if committed { MEM_COMMIT } else { MEM_RESERVE },
        Protect: if committed { protect } else { 0 },
        Type: if mapping.shared || mapping.inode != 0 {
            MEM_MAPPED
        } else {
            MEM_PRIVATE
        },
        ..Default::default()
    };
    Some((info, Holder::Host))
}

/// The end of the free run from `page`, which nothing holds: the first reservation, host image
/// segment or kernel mapping after it, past space held for the title.
fn free_end(page: usize) -> usize {
    let mut at = page;
    loop {
        if at >= USER_END {
            return USER_END;
        }
        if at != page && (mem::reservation(at).is_some() || mem::host_run(at).is_some()) {
            return at;
        }
        let around = mem::around(at);
        if let Some(hold) = around.held {
            at = hold.end.min(around.after);
            continue;
        }
        if at != page && mem::mapping_at(at).is_some() {
            return at;
        }
        let stop = [around.after, mem::host_gap(at).end, USER_END]
            .into_iter()
            .fold(usize::MAX, usize::min);
        let next = mem::next_mapping(at).map_or(USER_END, |mapping| mapping.range.start);
        if next < stop {
            return next;
        }
        at = stop;
    }
}

/// # Safety
///
/// As [`VirtualQuery`].
pub unsafe fn VirtualQueryEx(
    hprocess: HANDLE,
    lpaddress: *const c_void,
    lpbuffer: *mut MEMORY_BASIC_INFORMATION,
    dwlength: usize,
) -> usize {
    if !is_current(hprocess) {
        set_errno(libc::EINVAL);
        return 0;
    }
    // SAFETY: the caller's promise.
    unsafe { VirtualQuery(lpaddress, lpbuffer, dwlength) }
}

const WATCH_FAILED: u32 = u32::MAX;

/// # Safety
///
/// `lpdwcount` and `lpdwgranularity` are writable, and `lpaddresses` has
/// room for `*lpdwcount` addresses.
pub unsafe fn GetWriteWatch(
    dwflags: u32,
    lpbaseaddress: *const c_void,
    dwregionsize: usize,
    lpaddresses: *mut *mut c_void,
    lpdwcount: *mut usize,
    lpdwgranularity: *mut u32,
) -> u32 {
    let listed = explained(Option::is_none, || {
        if dwflags & !WRITE_WATCH_FLAG_RESET != 0
            || lpdwcount.is_null()
            || lpdwgranularity.is_null()
        {
            return None;
        }
        // SAFETY: the caller's promise.
        let room = unsafe { lpdwcount.read() };
        if room > 0 && lpaddresses.is_null() {
            return None;
        }
        let reset = dwflags & WRITE_WATCH_FLAG_RESET != 0;
        watch::listed(lpbaseaddress as usize, dwregionsize, reset, room)
    });
    let Some(pages) = listed else {
        return WATCH_FAILED;
    };
    // SAFETY: the caller's promise; `listed` returns at most `room` pages.
    unsafe {
        for (i, &page) in pages.iter().enumerate() {
            lpaddresses.add(i).write(page as *mut c_void);
        }
        lpdwcount.write(pages.len());
        lpdwgranularity.write(PAGE as u32);
    }
    0
}

/// # Safety
///
/// None needed; `unsafe` only to match `windows-sys`.
pub unsafe fn ResetWriteWatch(lpbaseaddress: *const c_void, dwregionsize: usize) -> u32 {
    if explained(
        |ok| !ok,
        || watch::clear(lpbaseaddress as usize, dwregionsize),
    ) {
        0
    } else {
        WATCH_FAILED
    }
}

static LOCAL: pengvin_probe::Mutex<std::collections::BTreeMap<usize, usize>> =
    pengvin_probe::Mutex::new(std::collections::BTreeMap::new());

const HEAP_SIZE_SHARDS: usize = 64;

#[repr(align(64))]
struct HeapSizeShard {
    count: AtomicUsize,
    entries: Mutex<Option<HashMap<usize, usize>>>,
}

impl HeapSizeShard {
    const fn new() -> Self {
        Self {
            count: AtomicUsize::new(0),
            entries: Mutex::new(None),
        }
    }
}

static HEAP_SIZES: [HeapSizeShard; HEAP_SIZE_SHARDS] =
    [const { HeapSizeShard::new() }; HEAP_SIZE_SHARDS];

#[inline]
fn heap_size_shard(addr: usize) -> &'static HeapSizeShard {
    let idx = ((addr >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) & (HEAP_SIZE_SHARDS - 1);
    &HEAP_SIZES[idx]
}

fn insert_heap_size(ptr: *mut c_void, size: usize) {
    if ptr.is_null() {
        return;
    }
    let addr = ptr as usize;
    let shard = heap_size_shard(addr);
    let mut entries = shard.entries.lock().unwrap_or_else(|e| e.into_inner());
    let map = entries.get_or_insert_with(HashMap::new);
    if map.insert(addr, size).is_none() {
        shard.count.fetch_add(1, Ordering::Release);
    }
}

fn get_heap_size(ptr: *const c_void) -> Option<usize> {
    if ptr.is_null() {
        return None;
    }
    let addr = ptr as usize;
    let shard = heap_size_shard(addr);
    if shard.count.load(Ordering::Acquire) == 0 {
        return None;
    }
    let entries = shard.entries.lock().unwrap_or_else(|e| e.into_inner());
    entries.as_ref().and_then(|map| map.get(&addr).copied())
}

pub(crate) fn take_heap_size(ptr: *mut c_void) -> Option<usize> {
    if ptr.is_null() {
        return None;
    }
    let addr = ptr as usize;
    let shard = heap_size_shard(addr);
    if shard.count.load(Ordering::Acquire) == 0 {
        return None;
    }
    let mut entries = shard.entries.lock().unwrap_or_else(|e| e.into_inner());
    let removed = entries.as_mut().and_then(|map| map.remove(&addr));
    if removed.is_some() {
        shard.count.fetch_sub(1, Ordering::Release);
    }
    removed
}

pub(crate) fn restore_heap_size(ptr: *mut c_void, size: usize) {
    insert_heap_size(ptr, size);
}

fn heap_block(bytes: usize, zeroed: bool) -> *mut c_void {
    // SAFETY: allocator contract as in `crate::crt`.
    unsafe {
        if zeroed {
            crate::crt::calloc(1, bytes)
        } else {
            crate::crt::malloc(bytes)
        }
    }
}

pub fn local_alloc(bytes: usize, zeroed: bool) -> *mut c_void {
    let p = heap_block(bytes, zeroed);
    if !p.is_null() {
        crate::locked(&LOCAL).insert(p as usize, bytes);
    }
    p
}

fn local_free(p: *mut c_void) -> bool {
    let ours = crate::locked(&LOCAL).remove(&(p as usize)).is_some();
    if ours {
        // SAFETY: `malloc`/`calloc` memory, taken out of the map once.
        unsafe { libc::free(p) };
    }
    ours
}

pub mod exports {
    use super::*;

    /// stays null. Anything else is not freed: it comes back, with
    /// `ERROR_INVALID_HANDLE` (Wine, `LocalFree`). Moveable handles are
    /// never handed out here, so there are none to free.
    /// # Safety
    ///
    /// Nothing may use the block after it is freed.
    pub unsafe extern "win64" fn LocalFree(hMem: *mut c_void) -> *mut c_void {
        if hMem.is_null() || local_free(hMem) {
            return std::ptr::null_mut();
        }
        fail(ERROR_INVALID_HANDLE, hMem)
    }

    /// # Safety
    ///
    /// `lpBuffer` is writable for `dwLength` bytes.
    pub unsafe extern "win64" fn VirtualQueryEx(
        hProcess: HANDLE,
        lpAddress: *const c_void,
        lpBuffer: *mut MEMORY_BASIC_INFORMATION,
        dwLength: usize,
    ) -> usize {
        let error = if hProcess as usize != usize::MAX {
            ERROR_INVALID_HANDLE
        } else if dwLength < size_of::<MEMORY_BASIC_INFORMATION>() {
            ERROR_BAD_LENGTH
        } else if lpBuffer.is_null() {
            ERROR_NOACCESS
        } else if lpAddress as usize >= USER_END {
            ERROR_INVALID_PARAMETER
        } else {
            // SAFETY: the caller's promise; the checks above are
            // `VirtualQuery`'s refusals.
            return unsafe { VirtualQuery(lpAddress, lpBuffer, dwLength) };
        };
        crate::thread::set_last_error(error);
        0
    }

    const HEAP_ZERO_MEMORY: u32 = 0x0000_0008;
    const GMEM_ZEROINIT: u32 = 0x40;
    const PROCESS_HEAP: usize = 1;

    /// The one heap every handle names; allocations delegate to the CRT slices.
    ///
    /// # Safety
    /// None needed; `unsafe` matches `windows-sys`.
    pub unsafe extern "win64" fn GetProcessHeap() -> *mut c_void {
        PROCESS_HEAP as *mut c_void
    }

    /// # Safety
    ///
    /// `dwbytes` bytes are writable at the returned pointer until freed.
    pub unsafe extern "win64" fn HeapAlloc(
        _heap: *mut c_void,
        flags: u32,
        dwbytes: usize,
    ) -> *mut c_void {
        let p = heap_block(dwbytes, flags & HEAP_ZERO_MEMORY != 0);
        if !p.is_null() {
            insert_heap_size(p, dwbytes);
        }
        p
    }

    /// # Safety
    ///
    /// `mem` came from `HeapAlloc` on this heap.
    pub unsafe extern "win64" fn HeapFree(
        _heap: *mut c_void,
        _flags: u32,
        mem: *mut c_void,
    ) -> BOOL {
        // SAFETY: the caller's promise (`crt::free` removes any `HEAP_SIZES` entry).
        unsafe { crate::crt::free(mem) };
        1
    }

    /// # Safety
    ///
    /// `mem` came from `HeapAlloc` on this heap; the result is writable for
    /// `dwbytes` bytes.
    pub unsafe extern "win64" fn HeapReAlloc(
        _heap: *mut c_void,
        flags: u32,
        mem: *mut c_void,
        dwbytes: usize,
    ) -> *mut c_void {
        // SAFETY: the caller's promise; `calloc`/`realloc` are the CRT slice's.
        unsafe {
            let tracked = take_heap_size(mem);
            let old = if mem.is_null() {
                0
            } else {
                tracked.unwrap_or_else(|| crate::crt::_msize(mem))
            };
            let next = libc::realloc(mem, dwbytes.max(1));
            if next.is_null() {
                if let Some(prev) = tracked {
                    restore_heap_size(mem, prev);
                }
                return std::ptr::null_mut();
            }
            insert_heap_size(next, dwbytes);
            if flags & HEAP_ZERO_MEMORY != 0 && dwbytes > old {
                std::ptr::write_bytes(next.cast::<u8>().add(old), 0, dwbytes - old);
            }
            next
        }
    }

    /// # Safety
    ///
    /// The returned block holds `dwbytes` bytes until `GlobalFree`.
    pub unsafe extern "win64" fn GlobalAlloc(flags: u32, dwbytes: usize) -> *mut c_void {
        local_alloc(dwbytes, flags & GMEM_ZEROINIT != 0)
    }

    /// # Safety
    ///
    /// `hmem` came from `GlobalAlloc`; the block is already at its final address.
    pub unsafe extern "win64" fn GlobalLock(hmem: *mut c_void) -> *mut c_void {
        hmem
    }

    /// # Safety
    ///
    /// `hmem` came from `GlobalAlloc`.
    pub unsafe extern "win64" fn GlobalUnlock(hmem: *mut c_void) -> BOOL {
        if hmem.is_null() {
            return fail(ERROR_INVALID_PARAMETER, 0);
        }
        1
    }

    /// # Safety
    ///
    /// `mem` came from `GlobalAlloc`; `flags & GMEM_ZEROINIT` zeroes growth.
    pub unsafe extern "win64" fn GlobalReAlloc(
        mem: *mut c_void,
        bytes: usize,
        flags: u32,
    ) -> *mut c_void {
        if mem.is_null() {
            return local_alloc(bytes, flags & GMEM_ZEROINIT != 0);
        }
        let Some(old) = crate::locked(&LOCAL).remove(&(mem as usize)) else {
            return fail(ERROR_INVALID_HANDLE, std::ptr::null_mut());
        };
        // SAFETY: `mem` was allocated by `libc::malloc`/`calloc` via `local_alloc`.
        let next = unsafe { libc::realloc(mem, bytes.max(1)) };
        if next.is_null() {
            crate::locked(&LOCAL).insert(mem as usize, old);
            return fail(ERROR_NOT_ENOUGH_MEMORY, std::ptr::null_mut());
        }
        crate::locked(&LOCAL).insert(next as usize, bytes);
        if flags & GMEM_ZEROINIT != 0 && bytes > old {
            // SAFETY: `next` holds at least `bytes` writable bytes; `old < bytes`.
            unsafe { std::ptr::write_bytes(next.cast::<u8>().add(old), 0, bytes - old) };
        }
        next
    }

    /// # Safety
    ///
    /// `mem` came from `HeapAlloc` on this heap.
    pub unsafe extern "win64" fn HeapSize(
        _heap: *mut c_void,
        _flags: u32,
        mem: *const c_void,
    ) -> usize {
        if mem.is_null() {
            return 0;
        }
        if let Some(size) = get_heap_size(mem) {
            return size;
        }
        // SAFETY: the caller's promise (a heap pointer from HeapAlloc).
        unsafe { crate::crt::_msize(mem.cast_mut()) }
    }
}

pub fn resolve(_dll: &str, name: &str) -> Option<usize> {
    use exports::*;
    resolve_exports! { name;
        VirtualAlloc, VirtualFree,
        CreateFileMappingW, MapViewOfFile, MapViewOfFileEx, UnmapViewOfFile, VirtualProtect,
        VirtualQuery,
        HeapAlloc, HeapFree, HeapReAlloc, HeapSize,
        GlobalAlloc, GlobalLock, GlobalUnlock, GlobalReAlloc, VirtualQueryEx;
        "LocalFree" | "GlobalFree" => LocalFree as *const () as usize,
        "GetProcessHeap" | "HeapCreate" => GetProcessHeap as *const () as usize,
        "GlobalMemoryStatusEx" => crate::thread::GlobalMemoryStatusEx as *const () as usize,
        _ => return None,
    }
}

#[cfg(test)]
#[path = "../../../tests/write_probe.rs"]
mod write_probe;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn serial() -> pengvin_probe::MutexGuard<'static, ()> {
        static SERIAL: pengvin_probe::Mutex<()> = pengvin_probe::Mutex::new(());
        SERIAL.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn write_faults(at: usize) -> bool {
        let _forking = crate::forks::starting();
        write_probe::write_faults(at)
    }

    pub(crate) struct DriverPages {
        pub(crate) at: usize,
        base: usize,
    }

    impl DriverPages {
        pub(crate) const LEN: usize = 4 * PAGE;

        pub(crate) fn new() -> DriverPages {
            let base = watched_alloc(GRANULARITY);
            let at = base + 4 * PAGE;
            let flags = libc::MAP_DROPPABLE | libc::MAP_ANONYMOUS | libc::MAP_FIXED;
            let prot = libc::PROT_READ | libc::PROT_WRITE;
            // SAFETY: over our own committed pages, nothing refers into them.
            let got = unsafe { libc::mmap(at as *mut c_void, Self::LEN, prot, flags, -1, 0) };
            assert_eq!(got as usize, at);
            watched(
                base,
                GRANULARITY,
                WRITE_WATCH_FLAG_RESET,
                GRANULARITY / PAGE,
            )
            .expect("GetWriteWatch");
            DriverPages { at, base }
        }

        pub(crate) fn listed(&self) -> Vec<usize> {
            watched(self.base, GRANULARITY, 0, GRANULARITY / PAGE)
                .expect("GetWriteWatch")
                .0
                .into_iter()
                .filter_map(|o| o.checked_sub(self.at - self.base))
                .collect()
        }
    }

    impl Drop for DriverPages {
        fn drop(&mut self) {
            assert_eq!(free(self.base, 0, MEM_RELEASE), 1);
        }
    }

    // Far above where the kernel places mappings, and a fresh slot per call: no other thread lands in it.
    fn quiet_range(len: usize) -> usize {
        static SLOT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let flags = libc::MAP_PRIVATE
            | libc::MAP_ANONYMOUS
            | libc::MAP_NORESERVE
            | libc::MAP_FIXED_NOREPLACE;
        for _ in 0..64 {
            let slot = SLOT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let at = (1usize << 44) + slot * (1 << 36);
            // SAFETY: FIXED_NOREPLACE never maps over anything.
            let got = unsafe { libc::mmap(at as *mut c_void, len, libc::PROT_NONE, flags, -1, 0) };
            if got as usize == at {
                // SAFETY: the mapping just made.
                unsafe { libc::munmap(got, len) };
                return at;
            }
        }
        panic!("no free range of {len:#x} bytes");
    }

    fn query(at: usize) -> MEMORY_BASIC_INFORMATION {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: a local buffer of the right size.
        let n = unsafe { VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
        assert_eq!(n, size_of::<MEMORY_BASIC_INFORMATION>());
        info
    }

    fn alloc(at: usize, size: usize, kind: u32, prot: u32) -> usize {
        // SAFETY: fresh or test-owned memory only.
        unsafe { VirtualAlloc(at as *const c_void, size, kind, prot) as usize }
    }

    fn free(at: usize, size: usize, kind: u32) -> BOOL {
        // SAFETY: test-owned memory, no references into it.
        unsafe { VirtualFree(at as *mut c_void, size, kind) }
    }

    fn watched_alloc(len: usize) -> usize {
        let at = alloc(
            0,
            len,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
        );
        assert_ne!(at, 0);
        at
    }

    fn requirements(req: &mut MEM_ADDRESS_REQUIREMENTS) -> MEM_EXTENDED_PARAMETER {
        let mut param = MEM_EXTENDED_PARAMETER::default();
        param.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
        param.Anonymous2.Pointer = req as *mut _ as *mut c_void;
        param
    }

    struct Hole {
        raw: usize,
        total: usize,
        at: usize,
        len: usize,
    }

    impl Hole {
        fn new(len: usize) -> Hole {
            let total = len + 3 * GRANULARITY;
            let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
            // SAFETY: a fresh inaccessible mapping.
            let raw =
                unsafe { libc::mmap(std::ptr::null_mut(), total, libc::PROT_NONE, flags, -1, 0) };
            assert_ne!(raw, libc::MAP_FAILED);
            let raw = raw as usize;
            let at = (raw + GRANULARITY).next_multiple_of(GRANULARITY);
            // SAFETY: the middle of our own mapping.
            assert_eq!(unsafe { libc::munmap(at as *mut c_void, len) }, 0);
            Hole {
                raw,
                total,
                at,
                len,
            }
        }
    }

    impl Drop for Hole {
        fn drop(&mut self) {
            let end = self.at + self.len;
            // SAFETY: the two sides, ours; not the hole, which others may
            // have mapped since.
            unsafe {
                libc::munmap(self.raw as *mut c_void, self.at - self.raw);
                libc::munmap(end as *mut c_void, self.raw + self.total - end);
            }
        }
    }

    #[test]
    fn reserve_commit_with_address_requirements_lands_in_range() {
        let _serial = serial();
        let align = 16 * GRANULARITY;
        let len = 4 * align;
        let at = quiet_range(len);
        let (lowest, highest) = (at + PAGE, at + len);
        let mut req = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: lowest as *mut c_void,
            HighestEndingAddress: (highest - 1) as *mut c_void,
            Alignment: align,
        };
        let mut param = requirements(&mut req);
        let size = 3 * PAGE;
        // SAFETY: one valid parameter pointing at `req`.
        let got = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                size,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
                &mut param,
                1,
            )
        } as usize;
        assert_ne!(got, 0);
        assert!(got >= lowest && got + size <= highest, "{got:#x}");
        assert!(got.is_multiple_of(align), "{got:#x}");
        // SAFETY: just committed read-write.
        unsafe { std::ptr::write_volatile((got + size - 1) as *mut u8, 9) };
        let info = query(got);
        assert_eq!(
            (info.State, info.Protect, info.RegionSize, info.Type),
            (MEM_COMMIT, PAGE_READWRITE, size, MEM_PRIVATE)
        );
        assert!(write_faults(got + size));
        assert_eq!(free(got, 0, MEM_RELEASE), 1);
    }

    #[test]
    fn commit_only_inside_a_reservation() {
        let _serial = serial();
        let base = alloc(0, 4 * GRANULARITY, MEM_RESERVE, PAGE_NOACCESS);
        assert_ne!(base, 0);
        assert!(base.is_multiple_of(GRANULARITY));
        let info = query(base);
        assert_eq!(
            (
                info.State,
                info.Protect,
                info.RegionSize,
                info.AllocationBase as usize
            ),
            (MEM_RESERVE, 0, 4 * GRANULARITY, base)
        );
        assert!(write_faults(base + 5 * PAGE));
        let got = alloc(base + 5 * PAGE + 10, PAGE, MEM_COMMIT, PAGE_READWRITE);
        assert_eq!(got, base + 5 * PAGE);
        assert!(!write_faults(base + 5 * PAGE));
        let info = query(base + 5 * PAGE + 100);
        assert_eq!(
            (info.BaseAddress as usize, info.State, info.RegionSize),
            (base + 5 * PAGE, MEM_COMMIT, 2 * PAGE)
        );
        assert_eq!(query(base + 7 * PAGE).State, MEM_RESERVE);
        let end = base + 4 * GRANULARITY;
        assert_eq!(alloc(end - PAGE, 2 * PAGE, MEM_COMMIT, PAGE_READWRITE), 0);
        assert_eq!(free(base, 0, MEM_RELEASE), 1);
        let hole = Hole::new(GRANULARITY);
        assert_eq!(alloc(hole.raw, PAGE, MEM_COMMIT, PAGE_READWRITE), 0);
        assert!(write_faults(hole.raw));
    }

    #[test]
    fn protect_reports_the_old_value_and_holds() {
        let _serial = serial();
        let base = alloc(0, 2 * PAGE, MEM_COMMIT, PAGE_READWRITE);
        assert_ne!(base, 0);
        assert_eq!(query(base).State, MEM_COMMIT);
        assert_eq!(protect(base, PAGE, PAGE_READONLY), (1, PAGE_READWRITE));
        assert!(write_faults(base));
        assert!(!write_faults(base + PAGE));
        assert_eq!(query(base).Protect, PAGE_READONLY);
        assert_eq!(
            protect(base, PAGE, PAGE_EXECUTE_READ),
            (1, PAGE_READONLY)
        );
        let past = base + 2 * PAGE;
        assert_eq!(protect(past, PAGE, PAGE_READWRITE).0, 0);
        assert_eq!(protect(base, PAGE, 0x104).0, 0);
        // SAFETY: no references into the page.
        unsafe {
            assert_eq!(
                VirtualProtect(
                    base as *const c_void,
                    PAGE,
                    PAGE_READWRITE,
                    std::ptr::null_mut()
                ),
                0
            );
        }
        assert_eq!(query(base).Protect, PAGE_EXECUTE_READ);
        assert_eq!(free(base, 0, MEM_RELEASE), 1);
    }

    const PRESERVE: u32 = MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER;
    const COALESCE: u32 = MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS;
    const PLACEHOLDER: u32 = MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
    const REPLACE: u32 = MEM_RESERVE | MEM_REPLACE_PLACEHOLDER;

    fn region(at: usize) -> (usize, usize, usize, u32, u32) {
        let info = query(at);
        (
            info.AllocationBase as usize,
            info.BaseAddress as usize,
            info.RegionSize,
            info.State,
            info.Type,
        )
    }

    #[test]
    fn placeholders_split_replace_preserve_and_coalesce() {
        let _serial = serial();
        let k = GRANULARITY;
        let base = alloc(0, 6 * k, PLACEHOLDER, PAGE_NOACCESS);
        assert_ne!(base, 0);
        assert_eq!(region(base), (base, base, 6 * k, MEM_RESERVE, MEM_PRIVATE));
        assert_eq!(alloc(base, PAGE, MEM_COMMIT, PAGE_READWRITE), 0);
        assert_eq!(free(base, PAGE, MEM_DECOMMIT), 0);
        assert_eq!(free(base + k, 2 * k, PRESERVE), 1);
        let parts = [(base, k), (base + k, 2 * k), (base + 3 * k, 3 * k)];
        for (at, len) in parts {
            assert_eq!(region(at), (at, at, len, MEM_RESERVE, MEM_PRIVATE));
            assert_eq!(query(at + len - 1).AllocationBase as usize, at);
        }
        let mid = base + k;
        assert_eq!(alloc(mid, 2 * k, REPLACE | MEM_COMMIT, PAGE_READWRITE), mid);
        let info = query(mid);
        assert_eq!(
            (info.State, info.Protect, info.RegionSize),
            (MEM_COMMIT, PAGE_READWRITE, 2 * k)
        );
        let byte = (mid + k + 5) as *mut u8;
        // SAFETY: just committed read-write.
        unsafe { byte.write_volatile(42) };
        assert!(!write_faults(mid + 2 * k - 1));
        assert!(write_faults(base + k - 1));
        assert!(write_faults(base + 3 * k));
        assert_eq!(free(base, 6 * k, COALESCE), 0);
        assert_eq!(free(mid, 2 * k, PRESERVE), 1);
        assert_eq!(region(mid), (mid, mid, 2 * k, MEM_RESERVE, MEM_PRIVATE));
        assert!(write_faults(mid + k + 5));
        assert_eq!(alloc(mid, 2 * k, REPLACE | MEM_COMMIT, PAGE_READWRITE), mid);
        // SAFETY: committed read-write again.
        assert_eq!(unsafe { byte.read_volatile() }, 0);
        assert_eq!(free(mid, 2 * k, PRESERVE), 1);
        assert_eq!(free(base, 6 * k, COALESCE), 1);
        assert_eq!(region(base), (base, base, 6 * k, MEM_RESERVE, MEM_PRIVATE));
        assert_eq!(query(base + 6 * k - 1).AllocationBase as usize, base);
        assert_eq!(alloc(base, 6 * k, REPLACE, PAGE_READWRITE), base);
        assert_eq!(
            alloc(base + PAGE, PAGE, MEM_COMMIT, PAGE_READWRITE),
            base + PAGE
        );
        assert!(!write_faults(base + PAGE));
        assert_eq!(free(base, 0, MEM_RELEASE), 1);
        assert_eq!(query(base).State, MEM_FREE);
    }

    fn watched(at: usize, len: usize, flags: u32, room: usize) -> Option<(Vec<usize>, u32)> {
        let mut pages = vec![std::ptr::null_mut(); room];
        let (mut count, mut granularity) = (room, 0);
        // SAFETY: room for `room` addresses, and writable counters.
        let failed = unsafe {
            GetWriteWatch(
                flags,
                at as *const c_void,
                len,
                pages.as_mut_ptr(),
                &mut count,
                &mut granularity,
            )
        };
        (failed == 0).then(|| {
            let offsets = pages[..count]
                .iter()
                .map(|&p| (p as usize).wrapping_sub(at))
                .collect();
            (offsets, granularity)
        })
    }

    fn protect(at: usize, len: usize, prot: u32) -> (BOOL, u32) {
        let mut old = 0;
        // SAFETY: test-owned memory, no references into it.
        let ok = unsafe { VirtualProtect(at as *const c_void, len, prot, &mut old) };
        (ok, old)
    }
}

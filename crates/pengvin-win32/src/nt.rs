//! `ntdll.dll`'s file calls and its status codes. The file calls go through [`crate::fs`]'s
//! `ReadFile` and `WriteFile`, which finish before they return: no call here answers
//! `STATUS_PENDING`.

#![allow(non_snake_case)]

use std::ffi::c_void;

use crate::fail;
use crate::winerror::ERROR_MR_MID_NOT_FOUND;
use crate::apc::IoApcRoutine;
use crate::fs::{self, HANDLE, OVERLAPPED};

pub type NTSTATUS = i32;

const fn status(code: u32) -> NTSTATUS {
    code as i32
}

pub const STATUS_SUCCESS: NTSTATUS = 0;
pub const STATUS_UNSUCCESSFUL: NTSTATUS = status(0xC000_0001);
pub const STATUS_ACCESS_VIOLATION: NTSTATUS = status(0xC000_0005);
pub const STATUS_INVALID_HANDLE: NTSTATUS = status(0xC000_0008);
pub const STATUS_INVALID_PARAMETER: NTSTATUS = status(0xC000_000D);
pub const STATUS_END_OF_FILE: NTSTATUS = status(0xC000_0011);
pub const STATUS_ACCESS_DENIED: NTSTATUS = status(0xC000_0022);
pub const STATUS_DISK_FULL: NTSTATUS = status(0xC000_007F);

/// (status, Win32 error), sorted by status.
const DOS_ERRORS: &[(u32, u32)] = &[
    (0x0000_0000, 0),    // SUCCESS
    (0x0000_0102, 1460), // TIMEOUT
    (0x0000_0103, 997),  // PENDING
    (0x8000_0005, 234),  // BUFFER_OVERFLOW
    (0x8000_0006, 18),   // NO_MORE_FILES
    (0x8000_001A, 259),  // NO_MORE_ENTRIES
    (0xC000_0001, 31),   // UNSUCCESSFUL
    (0xC000_0002, 1),    // NOT_IMPLEMENTED
    (0xC000_0003, 87),   // INVALID_INFO_CLASS
    (0xC000_0004, 24),   // INFO_LENGTH_MISMATCH
    (0xC000_0005, 998),  // ACCESS_VIOLATION
    (0xC000_0008, 6),    // INVALID_HANDLE
    (0xC000_000D, 87),   // INVALID_PARAMETER
    (0xC000_000F, 2),    // NO_SUCH_FILE
    (0xC000_0010, 1),    // INVALID_DEVICE_REQUEST
    (0xC000_0011, 38),   // END_OF_FILE
    (0xC000_0017, 8),    // NO_MEMORY
    (0xC000_0018, 487),  // CONFLICTING_ADDRESSES
    (0xC000_0022, 5),    // ACCESS_DENIED
    (0xC000_0023, 122),  // BUFFER_TOO_SMALL
    (0xC000_0024, 6),    // OBJECT_TYPE_MISMATCH
    (0xC000_0033, 123),  // OBJECT_NAME_INVALID
    (0xC000_0034, 2),    // OBJECT_NAME_NOT_FOUND
    (0xC000_0035, 183),  // OBJECT_NAME_COLLISION
    (0xC000_003A, 3),    // OBJECT_PATH_NOT_FOUND
    (0xC000_0043, 32),   // SHARING_VIOLATION
    (0xC000_0054, 33),   // FILE_LOCK_CONFLICT
    (0xC000_0056, 5),    // DELETE_PENDING
    (0xC000_0061, 1314), // PRIVILEGE_NOT_HELD
    (0xC000_007F, 112),  // DISK_FULL
    (0xC000_009A, 1450), // INSUFFICIENT_RESOURCES
    (0xC000_00B5, 121),  // IO_TIMEOUT
    (0xC000_00BA, 5),    // FILE_IS_A_DIRECTORY
    (0xC000_00BB, 50),   // NOT_SUPPORTED
    (0xC000_00D4, 17),   // NOT_SAME_DEVICE
    (0xC000_00FD, 1001), // STACK_OVERFLOW
    (0xC000_0101, 145),  // DIRECTORY_NOT_EMPTY
    (0xC000_0103, 267),  // NOT_A_DIRECTORY
    (0xC000_011F, 4),    // TOO_MANY_OPENED_FILES
    (0xC000_0120, 995),  // CANCELLED
    (0xC000_0128, 6),    // FILE_CLOSED
    (0xC000_0135, 126),  // DLL_NOT_FOUND
    (0xC000_0139, 127),  // ENTRYPOINT_NOT_FOUND
    (0xC000_0142, 1114), // DLL_INIT_FAILED
    (0xC000_014B, 109),  // PIPE_BROKEN
    (0xC000_0185, 1117), // IO_DEVICE_ERROR
];

pub extern "win64" fn RtlNtStatusToDosError(status: NTSTATUS) -> u32 {
    const CUSTOMER: u32 = 0x2000_0000;
    let mut code = status as u32;
    if code & CUSTOMER != 0 {
        return code;
    }
    // 0xDxxxxxxx says what 0xCxxxxxxx does.
    if code & 0xF000_0000 == 0xD000_0000 {
        code &= !0x1000_0000;
    }
    // A Win32 error carried in an `HRESULT` or a status.
    if matches!(code >> 16, 0x8007 | 0xC001) {
        return code & 0xFFFF;
    }
    DOS_ERRORS
        .binary_search_by_key(&code, |&(status, _)| status)
        .map_or(ERROR_MR_MID_NOT_FOUND, |at| DOS_ERRORS[at].1)
}

/// The status for an error `ReadFile` or `WriteFile` leaves.
fn status_of(error: u32) -> NTSTATUS {
    match error {
        fs::ERROR_INVALID_HANDLE => STATUS_INVALID_HANDLE,
        fs::ERROR_ACCESS_DENIED => STATUS_ACCESS_DENIED,
        fs::ERROR_INVALID_PARAMETER => STATUS_INVALID_PARAMETER,
        fs::ERROR_HANDLE_EOF => STATUS_END_OF_FILE,
        fs::ERROR_DISK_FULL => STATUS_DISK_FULL,
        _ => STATUS_UNSUCCESSFUL,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct IO_STATUS_BLOCK {
    /// A status in a pointer's room.
    pub Status: NTSTATUS,
    pub Information: usize,
}
const _: () = assert!(size_of::<IO_STATUS_BLOCK>() == 16);

/// `FILE_USE_FILE_POINTER_POSITION`: the offset that means the file's own position.
const USE_FILE_POSITION: i64 = -2;

/// The part `NtReadFile` and `NtWriteFile` share: `transfer` is the Win32 call, given the count
/// to fill in and the `OVERLAPPED` that carries the offset (null for the file's own position).
///
/// # Safety
/// `io` and `offset` are null or valid, the first to write and the second to read; `routine` is
/// callable.
unsafe fn file_call(
    file: HANDLE,
    event: HANDLE,
    routine: IoApcRoutine,
    context: usize,
    io: *mut IO_STATUS_BLOCK,
    offset: *const i64,
    transfer: impl FnOnce(*mut u32, *mut OVERLAPPED) -> i32,
) -> NTSTATUS {
    if io.is_null() {
        return STATUS_ACCESS_VIOLATION;
    }
    if !event.is_null() && crate::sync::ResetEvent(event) == 0 {
        return STATUS_INVALID_HANDLE;
    }
    // SAFETY: the caller's promise.
    let at = unsafe { offset.as_ref() }
        .copied()
        .filter(|&at| at != USE_FILE_POSITION);
    let mut overlapped = OVERLAPPED::default();
    if let Some(at) = at {
        overlapped.Anonymous.Anonymous.Offset = at as u32;
        overlapped.Anonymous.Anonymous.OffsetHigh = (at >> 32) as u32;
    }
    // A set low bit keeps the call from posting `overlapped`, which is ours, to the file's port.
    overlapped.hEvent = 1 as HANDLE;
    let mut count = 0u32;
    // The calls of `ntdll.dll` leave the thread's last error alone.
    let before = fs::last_error();
    let ok = transfer(
        &mut count,
        if at.is_some() {
            &mut overlapped
        } else {
            std::ptr::null_mut()
        },
    );
    let error = fs::last_error();
    if ok != 0
        && let Some(at) = at
    {
        fs::move_position(file, at, count);
    }
    fs::set_last_error(before);

    let status = if ok != 0 {
        STATUS_SUCCESS
    } else {
        status_of(error)
    };
    finish(file, event, routine, context, io, status, count)
}

/// Tells everyone who waits for the call: the status block, then the event, the file's port and
/// the routine. A call that failed outright only answers its status.
fn finish(
    file: HANDLE,
    event: HANDLE,
    routine: IoApcRoutine,
    context: usize,
    io: *mut IO_STATUS_BLOCK,
    status: NTSTATUS,
    count: u32,
) -> NTSTATUS {
    // SAFETY: `file_call` checked it is not null, and its caller promises it is writable.
    unsafe {
        io.write(IO_STATUS_BLOCK {
            Status: status,
            Information: count as usize,
        });
    }
    if status != STATUS_SUCCESS && status != STATUS_END_OF_FILE {
        return status;
    }
    if !event.is_null() {
        crate::sync::SetEvent(event);
    }
    if routine.is_some() {
        crate::apc::queue_io(routine, context, io as usize);
    } else if status == STATUS_SUCCESS && context != 0 {
        fs::post_completion(file, context as *mut OVERLAPPED, count);
    }
    status
}

/// # Safety
/// `buffer` is writable for `length` bytes; `io` is writable; `offset` is null or readable;
/// `routine` is null or callable as an I/O completion routine.
pub unsafe extern "win64" fn NtReadFile(
    file: HANDLE,
    event: HANDLE,
    routine: IoApcRoutine,
    context: usize,
    io: *mut IO_STATUS_BLOCK,
    buffer: *mut c_void,
    length: u32,
    offset: *const i64,
    _key: *const u32,
) -> NTSTATUS {
    let read = |count: *mut u32, overlapped: *mut OVERLAPPED| {
        // SAFETY: the caller's buffer, and the count and `OVERLAPPED` of `file_call`.
        let ok = unsafe { fs::ReadFile(file, buffer, length, count, overlapped) };
        // `ReadFile` at the file's own position calls the end a read of nothing.
        // SAFETY: as above.
        if ok != 0 && length > 0 && unsafe { *count } == 0 {
            return fail(fs::ERROR_HANDLE_EOF, 0);
        }
        ok
    };
    // SAFETY: the caller's promise.
    unsafe { file_call(file, event, routine, context, io, offset, read) }
}

/// # Safety
/// `buffer` is readable for `length` bytes; the rest is as for [`NtReadFile`].
pub unsafe extern "win64" fn NtWriteFile(
    file: HANDLE,
    event: HANDLE,
    routine: IoApcRoutine,
    context: usize,
    io: *mut IO_STATUS_BLOCK,
    buffer: *const c_void,
    length: u32,
    offset: *const i64,
    _key: *const u32,
) -> NTSTATUS {
    let write = |count: *mut u32, overlapped: *mut OVERLAPPED| {
        // SAFETY: the caller's buffer, and the count and `OVERLAPPED` of `file_call`.
        unsafe { fs::WriteFile(file, buffer, length, count, overlapped) }
    };
    // SAFETY: the caller's promise.
    unsafe { file_call(file, event, routine, context, io, offset, write) }
}

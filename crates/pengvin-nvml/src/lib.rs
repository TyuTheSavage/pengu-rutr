//! A stand-in `libnvidia-ml.so.1` for NVIDIA's DLSS libraries on a driver without NVML.
//!
//! The libraries ask NVML for the GPU they run on. This answers with one GPU whose UUID is the one PengVIn's Vulkan
//! device reports: they match it against the device they are given. PengVIn sets that UUID with
//! [`pengvin_nvml_stub_set_uuid`] and loads this library by path before NVIDIA's, whose `dlopen("libnvidia-ml.so.1")`
//! then finds it by its soname (set by `build.rs`).
//!
//! The architecture is Blackwell (NVML's 10) unless PengVIn names another with
//! [`pengvin_nvml_stub_set_architecture`]: it makes frame generation run its PTX kernels, which nvxrt translates, and
//! offer Lite. NVK runs only the kernels compiled for its card, so there PengVIn names the card's own.
//!
//! Setup compiles this file into `deps/dlssg` and, for NVK, `deps/dlss`.

#![allow(non_snake_case)]

use std::ffi::{c_char, c_uint, c_void};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

type Return = i32;

const SUCCESS: Return = 0;
const INVALID_ARGUMENT: Return = 2;
const INSUFFICIENT_SIZE: Return = 7;
const NOT_SUPPORTED: Return = 3;
/// `NVML_DEVICE_ARCH_BLACKWELL`.
const BLACKWELL: c_uint = 10;
const DRIVER_VERSION: &str = "596.36";

static ARCHITECTURE: AtomicU32 = AtomicU32::new(BLACKWELL);
static DEVICE_UUID: Mutex<[u8; 16]> = Mutex::new([0; 16]);
/// What the one device handle points at.
static ONE_DEVICE: u8 = 0;

/// NVML's form of a UUID: `GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`, lower-case hex.
fn uuid_text(uuid: &[u8; 16]) -> String {
    let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
    format!("GPU-{}-{}-{}-{}-{}", hex(&uuid[0..4]), hex(&uuid[4..6]), hex(&uuid[6..8]), hex(&uuid[8..10]), hex(&uuid[10..16]))
}

/// Writes `text` NUL-terminated into `out` of `len` bytes, cut to fit, as `snprintf` does.
///
/// # Safety
/// `out` is null or writable for `len` bytes.
unsafe fn write_text(out: *mut c_char, len: c_uint, text: &str) -> Return {
    if out.is_null() || len == 0 {
        return INVALID_ARGUMENT;
    }
    let n = text.len().min(len as usize - 1);
    // SAFETY: the caller's contract; `n + 1 <= len`.
    unsafe {
        std::ptr::copy_nonoverlapping(text.as_ptr().cast::<c_char>(), out, n);
        out.add(n).write(0);
    }
    if n < text.len() { INSUFFICIENT_SIZE } else { SUCCESS }
}

/// Called by PengVIn with its device's `VkPhysicalDeviceIDProperties::deviceUUID` before NVIDIA's library loads.
///
/// # Safety
/// `uuid` is null or readable for 16 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pengvin_nvml_stub_set_uuid(uuid: *const u8) {
    if uuid.is_null() {
        return;
    }
    // SAFETY: the caller's contract.
    let bytes = unsafe { uuid.cast::<[u8; 16]>().read_unaligned() };
    *DEVICE_UUID.lock().unwrap_or_else(|e| e.into_inner()) = bytes;
}

/// Called by PengVIn with the card's `nvmlDeviceArchitecture_t` before NVIDIA's library loads.
#[unsafe(no_mangle)]
pub extern "C" fn pengvin_nvml_stub_set_architecture(architecture: c_uint) {
    ARCHITECTURE.store(architecture, Ordering::Relaxed);
}

#[unsafe(no_mangle)]
pub extern "C" fn nvmlInit() -> Return {
    SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn nvmlInit_v2() -> Return {
    SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn nvmlInitWithFlags(_flags: c_uint) -> Return {
    SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn nvmlShutdown() -> Return {
    SUCCESS
}

/// # Safety
/// `count` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nvmlDeviceGetCount(count: *mut c_uint) -> Return {
    if count.is_null() {
        return INVALID_ARGUMENT;
    }
    // SAFETY: the caller's contract.
    unsafe { count.write(1) };
    SUCCESS
}

/// # Safety
/// As [`nvmlDeviceGetCount`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nvmlDeviceGetCount_v2(count: *mut c_uint) -> Return {
    // SAFETY: the caller's contract.
    unsafe { nvmlDeviceGetCount(count) }
}

/// # Safety
/// `device` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nvmlDeviceGetHandleByIndex(index: c_uint, device: *mut *const u8) -> Return {
    if index != 0 || device.is_null() {
        return INVALID_ARGUMENT;
    }
    // SAFETY: the caller's contract.
    unsafe { device.write(&raw const ONE_DEVICE) };
    SUCCESS
}

/// # Safety
/// As [`nvmlDeviceGetHandleByIndex`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nvmlDeviceGetHandleByIndex_v2(index: c_uint, device: *mut *const u8) -> Return {
    // SAFETY: the caller's contract.
    unsafe { nvmlDeviceGetHandleByIndex(index, device) }
}

/// # Safety
/// `uuid` is null or writable for `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nvmlDeviceGetUUID(device: *const u8, uuid: *mut c_char, len: c_uint) -> Return {
    if device != &raw const ONE_DEVICE { return INVALID_ARGUMENT; }
    let text = uuid_text(&DEVICE_UUID.lock().unwrap_or_else(|e| e.into_inner()));
    // SAFETY: the caller's contract.
    unsafe { write_text(uuid, len, &text) }
}

/// # Safety
/// `arch` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nvmlDeviceGetArchitecture(device: *const u8, arch: *mut c_uint) -> Return {
    if device != &raw const ONE_DEVICE || arch.is_null() {
        return INVALID_ARGUMENT;
    }
    // SAFETY: the caller's contract.
    unsafe { arch.write(ARCHITECTURE.load(Ordering::Relaxed)) };
    SUCCESS
}

/// NVML's private table as NGX's core (620.85.02) reads it: its size in bytes, then functions.
#[repr(C)]
struct ExportTable {
    bytes: usize,
    unused: [unsafe extern "C" fn() -> Return; CHIP - 1],
    chip: unsafe extern "C" fn(*const u8, *mut c_uint) -> Return,
}

/// The entry NGX's core calls, at 0x808. It tells Blackwell's data centre chips from the others and is read on no
/// other architecture.
const CHIP: usize = 0x808 / size_of::<usize>();
const _: () = assert!(std::mem::offset_of!(ExportTable, chip) == 0x808);

static EXPORT_TABLE: ExportTable = ExportTable { bytes: size_of::<ExportTable>(), unused: [unused; CHIP - 1], chip };

unsafe extern "C" fn unused() -> Return {
    NOT_SUPPORTED
}

/// # Safety
/// `out` is null or writable.
unsafe extern "C" fn chip(device: *const u8, out: *mut c_uint) -> Return {
    if device != &raw const ONE_DEVICE || out.is_null() {
        return INVALID_ARGUMENT;
    }
    // SAFETY: the caller's contract. No data centre chip has the number 0.
    unsafe { out.write(0) };
    SUCCESS
}

/// # Safety
/// `table` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nvmlInternalGetExportTable(table: *mut *const c_void, _id: *const u8) -> Return {
    if table.is_null() {
        return INVALID_ARGUMENT;
    }
    // SAFETY: the caller's contract; the table lives as long as this library.
    unsafe { table.write((&raw const EXPORT_TABLE).cast()) };
    SUCCESS
}

/// # Safety
/// `version` is null or writable for `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nvmlSystemGetDriverVersion(version: *mut c_char, len: c_uint) -> Return {
    // SAFETY: the caller's contract.
    unsafe { write_text(version, len, DRIVER_VERSION) }
}

#[unsafe(no_mangle)]
pub extern "C" fn nvmlErrorString(_result: Return) -> *const c_char {
    c"stub".as_ptr()
}

//! Minimal `gdi32.dll` adapter queries for native FidelityFX DLLs.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::mem::size_of;

use crate::{HleModule, hle_export};

const STATUS_SUCCESS: i32 = 0;
const STATUS_INVALID_PARAMETER: i32 = 0xC000_000Du32 as i32;
const STATUS_BUFFER_TOO_SMALL: i32 = 0xC000_0023_u32 as i32;

const ADAPTER_HANDLE: u32 = 1;
// `amd_fidelityfx_upscaler_vk.dll` calls `D3DKMTQueryAdapterInfo(KMTQAITYPE_UMDRIVERPRIVATE)`
// and reads the AMDGPU family and external revision from the private driver blob at 0x30 and 0x34
// to decide whether the GPU supports native FSR 4 (including RDNA 2 / RDNA 3 INT8 fallback).
const KMTQAITYPE_UMDRIVERPRIVATE: u32 = 0;
const UMDRIVERPRIVATE_FAMILY_OFF: usize = 0x30;
const UMDRIVERPRIVATE_EXTERNAL_REV_OFF: usize = 0x34;
const UMDRIVERPRIVATE_MIN_SIZE: usize = 0x38;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Luid {
    pub low_part: u32,
    pub high_part: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct AdapterInfo {
    pub adapter: u32,
    pub adapter_luid: Luid,
    pub num_of_sources: u32,
    pub present_move_regions_preferred: i32,
}

const _: () = assert!(size_of::<AdapterInfo>() == 20);

#[repr(C)]
pub(crate) struct EnumAdapters {
    pub num_adapters: u32,
    pub adapters: [AdapterInfo; 16],
}

const _: () = assert!(size_of::<EnumAdapters>() == 0x144);

#[repr(C)]
pub(crate) struct QueryAdapterInfo {
    pub adapter: u32,
    pub kind: u32,
    pub private_driver_data: *mut u8,
    pub private_driver_data_size: u32,
}

const _: () = assert!(size_of::<QueryAdapterInfo>() == 24);

fn adapter_luid() -> Luid {
    let raw = match pengvin_win32::vk_thunk::active_luid() {
        0 => 1u64,
        v => v,
    };
    Luid {
        low_part: raw as u32,
        high_part: (raw >> 32) as i32,
    }
}

fn fill_enum_adapters(out: &mut EnumAdapters, has_kmd: bool, luid: Luid) -> i32 {
    out.adapters.fill(AdapterInfo::default());
    if has_kmd {
        out.num_adapters = 1;
        out.adapters[0] = AdapterInfo {
            adapter: ADAPTER_HANDLE,
            adapter_luid: luid,
            num_of_sources: 1,
            present_move_regions_preferred: 0,
        };
    } else {
        out.num_adapters = 0;
    }
    STATUS_SUCCESS
}

/// # Safety
/// `query` must point to a valid `QueryAdapterInfo`, and when `private_driver_data` is non-null it
/// must be writable for `private_driver_data_size` bytes.
unsafe fn query_adapter_info_inner(
    query: &QueryAdapterInfo,
    kmd: Option<(u32, u32)>,
) -> i32 {
    let Some((external_rev, family)) = kmd else {
        return STATUS_INVALID_PARAMETER;
    };
    if query.adapter != ADAPTER_HANDLE || query.kind != KMTQAITYPE_UMDRIVERPRIVATE {
        return STATUS_INVALID_PARAMETER;
    }
    let size = query.private_driver_data_size as usize;
    if size < UMDRIVERPRIVATE_MIN_SIZE {
        return STATUS_BUFFER_TOO_SMALL;
    }
    if query.private_driver_data.is_null() {
        return STATUS_INVALID_PARAMETER;
    }
    // SAFETY: caller ensures `private_driver_data` is writable for `size` bytes (>= 0x38).
    let buf = unsafe { std::slice::from_raw_parts_mut(query.private_driver_data, size) };
    buf.fill(0);
    buf[UMDRIVERPRIVATE_FAMILY_OFF..UMDRIVERPRIVATE_FAMILY_OFF + 4]
        .copy_from_slice(&family.to_le_bytes());
    buf[UMDRIVERPRIVATE_EXTERNAL_REV_OFF..UMDRIVERPRIVATE_EXTERNAL_REV_OFF + 4]
        .copy_from_slice(&external_rev.to_le_bytes());
    STATUS_SUCCESS
}

extern "win64" fn D3DKMTEnumAdapters(adapters: *mut c_void) -> i32 {
    if adapters.is_null() {
        return STATUS_INVALID_PARAMETER;
    }
    let has_kmd = pengvin_gpu::external::device().and_then(|d| d.kmd_adapter).is_some();
    // SAFETY: caller provides a writable `D3DKMT_ENUMADAPTERS` buffer.
    let out = unsafe { &mut *adapters.cast::<EnumAdapters>() };
    fill_enum_adapters(out, has_kmd, adapter_luid())
}

extern "win64" fn D3DKMTQueryAdapterInfo(info: *const c_void) -> i32 {
    if info.is_null() {
        return STATUS_INVALID_PARAMETER;
    }
    // SAFETY: caller provides a readable `D3DKMT_QUERYADAPTERINFO` struct.
    let query = unsafe { &*info.cast::<QueryAdapterInfo>() };
    let kmd = pengvin_gpu::external::device().and_then(|d| d.kmd_adapter);
    // SAFETY: `query`'s `private_driver_data` buffer comes from the caller's `D3DKMT_QUERYADAPTERINFO`.
    unsafe { query_adapter_info_inner(query, kmd) }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "gdi32",
        dlls: &["gdi32.dll"],
        exports: vec![
            hle_export!(D3DKMTEnumAdapters),
            hle_export!(D3DKMTQueryAdapterInfo),
        ],
    }
}

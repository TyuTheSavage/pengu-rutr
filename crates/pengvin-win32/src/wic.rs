//! Windows Imaging Component (`windowscodecs.dll`) slice: `IWICImagingFactory` /
//! `IWICImagingFactory2`, `IWICStream`, `IWICBitmapDecoder`, `IWICBitmapFrameDecode`,
//! and `IWICFormatConverter`. Decodes PNG, JPEG, and BMP via `image`.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::io::Read as _;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicU32;

use crate::com::{
    AddRefFn, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_POINTER, Guid, HResult as HRESULT,
    Interface, QueryFn, REGDB_E_CLASSNOTREG, ReleaseFn, S_FALSE, S_OK, interface, stub_notimpl,
};

const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
const STG_E_INVALIDFUNCTION: HRESULT = 0x8003_0001_u32 as i32;
const WINCODEC_ERR_WRONGSTATE: HRESULT = 0x8898_2F04_u32 as i32;
const WINCODEC_ERR_PALETTEUNAVAILABLE: HRESULT = 0x8898_2F45_u32 as i32;
const WINCODEC_ERR_COMPONENTNOTFOUND: HRESULT = 0x8898_2F50_u32 as i32;
const WINCODEC_ERR_BADIMAGE: HRESULT = 0x8898_2F60_u32 as i32;
const WINCODEC_ERR_FRAMEMISSING: HRESULT = 0x8898_2F62_u32 as i32;
const WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT: HRESULT = 0x8898_2F80_u32 as i32;
const WINCODEC_ERR_INSUFFICIENTBUFFER: HRESULT = 0x8898_2F8C_u32 as i32;

const MAX_STREAM_BYTES: usize = 128 * 1024 * 1024;
const MAX_IMAGE_DIM: u32 = 16_384;

pub const CLSID_WIC_IMAGING_FACTORY: Guid =
    Guid::from_fields(0xcaca_f262, 0x9370, 0x4615, [0xa1, 0x3b, 0x9f, 0x55, 0x39, 0xda, 0x4c, 0x0a]);
pub const CLSID_WIC_IMAGING_FACTORY2: Guid =
    Guid::from_fields(0x317d_06e8, 0x5f24, 0x433d, [0xbd, 0xf7, 0x79, 0xce, 0x68, 0xd8, 0xab, 0xc2]);
pub const IID_IWIC_IMAGING_FACTORY: Guid =
    Guid::from_fields(0xec5e_c8a9, 0xc395, 0x4314, [0x9c, 0x77, 0x54, 0xd7, 0xa9, 0x35, 0xff, 0x70]);
pub const IID_IWIC_IMAGING_FACTORY2: Guid =
    Guid::from_fields(0x7b81_6b45, 0x1996, 0x4476, [0xb1, 0x32, 0xde, 0x9e, 0x24, 0x7c, 0x8a, 0xf0]);
pub const IID_ISEQUENTIAL_STREAM: Guid =
    Guid::from_fields(0x0c73_3a30, 0x2a1c, 0x11ce, [0xad, 0xe5, 0x00, 0xaa, 0x00, 0x44, 0x77, 0x3d]);
pub const IID_ISTREAM: Guid =
    Guid::from_fields(0x0000_000c, 0x0000, 0x0000, [0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46]);
pub const IID_IWIC_STREAM: Guid =
    Guid::from_fields(0x135f_f860, 0x22b7, 0x4ddf, [0xb0, 0xf6, 0x21, 0x8f, 0x4f, 0x29, 0x9a, 0x43]);
pub const IID_IWIC_BITMAP_DECODER: Guid =
    Guid::from_fields(0x9edd_e9e7, 0x8dee, 0x47ea, [0x99, 0xdf, 0xe6, 0xfa, 0xf2, 0xed, 0x44, 0xbf]);
pub const IID_IWIC_BITMAP_SOURCE: Guid =
    Guid::from_fields(0x0000_0120, 0xa8f2, 0x4877, [0xba, 0x0a, 0xfd, 0x2b, 0x66, 0x45, 0xfb, 0x94]);
pub const IID_IWIC_BITMAP_FRAME_DECODE: Guid =
    Guid::from_fields(0x3b16_811b, 0x6a43, 0x4ec9, [0xa8, 0x13, 0x3d, 0x93, 0x0c, 0x13, 0xb9, 0x40]);
pub const IID_IWIC_FORMAT_CONVERTER: Guid =
    Guid::from_fields(0x0000_0301, 0xa8f2, 0x4877, [0xba, 0x0a, 0xfd, 0x2b, 0x66, 0x45, 0xfb, 0x94]);

pub const GUID_WIC_PIXEL_FORMAT_24BPP_BGR: Guid =
    Guid::from_fields(0x6fdd_c324, 0x4e03, 0x4bfe, [0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9, 0x0c]);
pub const GUID_WIC_PIXEL_FORMAT_24BPP_RGB: Guid =
    Guid::from_fields(0x6fdd_c324, 0x4e03, 0x4bfe, [0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9, 0x0d]);
pub const GUID_WIC_PIXEL_FORMAT_32BPP_BGR: Guid =
    Guid::from_fields(0x6fdd_c324, 0x4e03, 0x4bfe, [0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9, 0x0e]);
pub const GUID_WIC_PIXEL_FORMAT_32BPP_BGRA: Guid =
    Guid::from_fields(0x6fdd_c324, 0x4e03, 0x4bfe, [0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9, 0x0f]);
pub const GUID_WIC_PIXEL_FORMAT_32BPP_PBGRA: Guid =
    Guid::from_fields(0x6fdd_c324, 0x4e03, 0x4bfe, [0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9, 0x10]);
pub const GUID_WIC_PIXEL_FORMAT_32BPP_RGBA: Guid =
    Guid::from_fields(0xf5c7_ad2d, 0x6a8d, 0x43dd, [0xa7, 0xa8, 0xa2, 0x99, 0x35, 0x26, 0x1a, 0xe9]);
pub const GUID_WIC_PIXEL_FORMAT_32BPP_PRGBA: Guid =
    Guid::from_fields(0x3cc4_a650, 0xa527, 0x4d37, [0xa9, 0x16, 0x31, 0x42, 0xc7, 0xeb, 0xed, 0xba]);

pub const GUID_CONTAINER_FORMAT_BMP: Guid =
    Guid::from_fields(0x0af1_d87e, 0xfcfe, 0x4188, [0xbd, 0xeb, 0xa7, 0x90, 0x64, 0x71, 0xcb, 0xe3]);
pub const GUID_CONTAINER_FORMAT_PNG: Guid =
    Guid::from_fields(0x1b7c_faf4, 0x713f, 0x473c, [0xbb, 0xcd, 0x61, 0x37, 0x42, 0x5f, 0xae, 0xaf]);
pub const GUID_CONTAINER_FORMAT_JPEG: Guid =
    Guid::from_fields(0x19e4_a5aa, 0x5662, 0x4fc5, [0xa0, 0xc0, 0x17, 0x58, 0x02, 0x8e, 0x10, 0x57]);

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WicRect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

#[repr(C)]
pub struct StatStg {
    pub pwcsName: *mut u16,
    pub type_: u32,
    pub _pad0: u32,
    pub cbSize: u64,
    pub mtime: [u32; 2],
    pub ctime: [u32; 2],
    pub atime: [u32; 2],
    pub grfMode: u32,
    pub grfLocksSupported: u32,
    pub clsid: Guid,
    pub grfStateBits: u32,
    pub reserved: u32,
}

unsafe extern "win64" fn stub_out_notimpl<T>(_this: *mut T, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        unsafe { *out = std::ptr::null_mut() };
    }
    E_NOTIMPL
}

unsafe extern "win64" fn stub_no_palette<T>(_this: *mut T, _palette: *mut c_void) -> HRESULT {
    WINCODEC_ERR_PALETTEUNAVAILABLE
}

unsafe extern "win64" fn stub_no_color_contexts<T>(
    _this: *mut T,
    _count: u32,
    _contexts: *mut *mut c_void,
    actual_count: *mut u32,
) -> HRESULT {
    if actual_count.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *actual_count = 0 };
    S_OK
}

// --- Pixel format helpers --------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PixelFormat {
    Bgr24,
    Rgb24,
    Bgr32,
    Bgra32,
    Pbgra32,
    Rgba32,
    Prgba32,
}

const FORMAT_GUIDS: [(PixelFormat, Guid); 7] = [
    (PixelFormat::Bgr24, GUID_WIC_PIXEL_FORMAT_24BPP_BGR),
    (PixelFormat::Rgb24, GUID_WIC_PIXEL_FORMAT_24BPP_RGB),
    (PixelFormat::Bgr32, GUID_WIC_PIXEL_FORMAT_32BPP_BGR),
    (PixelFormat::Bgra32, GUID_WIC_PIXEL_FORMAT_32BPP_BGRA),
    (PixelFormat::Pbgra32, GUID_WIC_PIXEL_FORMAT_32BPP_PBGRA),
    (PixelFormat::Rgba32, GUID_WIC_PIXEL_FORMAT_32BPP_RGBA),
    (PixelFormat::Prgba32, GUID_WIC_PIXEL_FORMAT_32BPP_PRGBA),
];

impl PixelFormat {
    fn from_guid(guid: Guid) -> Option<Self> {
        FORMAT_GUIDS.iter().find(|&&(_, g)| g == guid).map(|&(f, _)| f)
    }

    fn to_guid(self) -> Guid {
        FORMAT_GUIDS.iter().find(|&&(f, _)| f == self).unwrap().1
    }

    fn bpp(self) -> usize {
        match self {
            Self::Bgr24 | Self::Rgb24 => 3,
            _ => 4,
        }
    }
}

#[inline]
fn premul(c: u8, a: u8) -> u8 {
    ((u16::from(c) * u16::from(a) + 127) / 255) as u8
}

#[inline]
fn unpremul(c: u8, a: u8) -> u8 {
    match a {
        0 => 0,
        255 => c,
        _ => ((u32::from(c) * 255 + u32::from(a) / 2) / u32::from(a)).min(255) as u8,
    }
}

fn convert_pixels(src: &[u8], src_fmt: PixelFormat, dst_fmt: PixelFormat) -> Vec<u8> {
    if src_fmt == dst_fmt {
        return src.to_vec();
    }
    let (sbpp, dbpp) = (src_fmt.bpp(), dst_fmt.bpp());
    let n = src.len() / sbpp;
    let mut out = vec![0u8; n * dbpp];
    for (s, d) in src.chunks_exact(sbpp).zip(out.chunks_exact_mut(dbpp)) {
        if matches!(
            (src_fmt, dst_fmt),
            (PixelFormat::Pbgra32, PixelFormat::Prgba32)
                | (PixelFormat::Prgba32, PixelFormat::Pbgra32)
        ) {
            d.copy_from_slice(&[s[2], s[1], s[0], s[3]]);
            continue;
        }
        let (r, g, b, a) = match src_fmt {
            PixelFormat::Bgr24 | PixelFormat::Bgr32 => (s[2], s[1], s[0], 255),
            PixelFormat::Rgb24 => (s[0], s[1], s[2], 255),
            PixelFormat::Bgra32 => (s[2], s[1], s[0], s[3]),
            PixelFormat::Rgba32 => (s[0], s[1], s[2], s[3]),
            PixelFormat::Pbgra32 => (unpremul(s[2], s[3]), unpremul(s[1], s[3]), unpremul(s[0], s[3]), s[3]),
            PixelFormat::Prgba32 => (unpremul(s[0], s[3]), unpremul(s[1], s[3]), unpremul(s[2], s[3]), s[3]),
        };
        match dst_fmt {
            PixelFormat::Bgr24 => d.copy_from_slice(&[b, g, r]),
            PixelFormat::Rgb24 => d.copy_from_slice(&[r, g, b]),
            PixelFormat::Bgr32 => d.copy_from_slice(&[b, g, r, 255]),
            PixelFormat::Bgra32 => d.copy_from_slice(&[b, g, r, a]),
            PixelFormat::Pbgra32 => d.copy_from_slice(&[premul(b, a), premul(g, a), premul(r, a), a]),
            PixelFormat::Rgba32 => d.copy_from_slice(&[r, g, b, a]),
            PixelFormat::Prgba32 => d.copy_from_slice(&[premul(r, a), premul(g, a), premul(b, a), a]),
        }
    }
    out
}

unsafe fn copy_rect_pixels(
    src: &[u8],
    (width, height): (u32, u32),
    bpp: usize,
    prc: *const WicRect,
    cb_stride: u32,
    cb_buffer_size: u32,
    pb_buffer: *mut u8,
) -> HRESULT {
    if pb_buffer.is_null() {
        return E_INVALIDARG;
    }
    let (rx, ry, rw, rh) = if prc.is_null() {
        (0, 0, width, height)
    } else {
        let r = unsafe { *prc };
        if r.x < 0 || r.y < 0 || r.width < 0 || r.height < 0 {
            return E_INVALIDARG;
        }
        let (rx, ry, rw, rh) = (r.x as u32, r.y as u32, r.width as u32, r.height as u32);
        if rx.saturating_add(rw) > width || ry.saturating_add(rh) > height {
            return E_INVALIDARG;
        }
        (rx, ry, rw, rh)
    };
    if rw == 0 || rh == 0 {
        return S_OK;
    }
    let Some(row_bytes) = (rw as usize).checked_mul(bpp) else {
        return E_INVALIDARG;
    };
    let stride = cb_stride as usize;
    if stride < row_bytes {
        return E_INVALIDARG;
    }
    let Some(needed) = (rh as usize - 1).checked_mul(stride).and_then(|v| v.checked_add(row_bytes))
    else {
        return E_INVALIDARG;
    };
    if (cb_buffer_size as usize) < needed {
        return WINCODEC_ERR_INSUFFICIENTBUFFER;
    }
    let src_stride = width as usize * bpp;
    for row in 0..rh as usize {
        let src_off = (ry as usize + row) * src_stride + rx as usize * bpp;
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr().add(src_off), pb_buffer.add(row * stride), row_bytes);
        }
    }
    S_OK
}

// --- File & image decoding helpers -----------------------------------------

fn read_host_or_win_file(path_str: &str) -> Result<Vec<u8>, HRESULT> {
    if let Ok(mut file) = crate::fs::open_std_file_read(path_str) {
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)
            .map_err(|e| crate::fs::hresult_from_win32(crate::fs::io_error_to_win32(&e)))?;
        return Ok(bytes);
    }
    std::fs::read(Path::new(path_str))
        .map_err(|e| crate::fs::hresult_from_win32(crate::fs::io_error_to_win32(&e)))
}

struct DecodedImage {
    container: Guid,
    width: u32,
    height: u32,
    /// Straight BGRA8, top-down, `width * height * 4` bytes.
    bgra: Vec<u8>,
}

fn decode_image_bytes(data: &[u8]) -> Result<DecodedImage, HRESULT> {
    let format = image::guess_format(data).map_err(|_err| WINCODEC_ERR_COMPONENTNOTFOUND)?;
    let container = match format {
        image::ImageFormat::Png => GUID_CONTAINER_FORMAT_PNG,
        image::ImageFormat::Jpeg => GUID_CONTAINER_FORMAT_JPEG,
        image::ImageFormat::Bmp => GUID_CONTAINER_FORMAT_BMP,
        _ => return Err(WINCODEC_ERR_COMPONENTNOTFOUND),
    };
    let (width, height) = image::ImageReader::with_format(std::io::Cursor::new(data), format)
        .into_dimensions()
        .map_err(|_err| WINCODEC_ERR_BADIMAGE)?;
    if width == 0 || height == 0 || width > MAX_IMAGE_DIM || height > MAX_IMAGE_DIM {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    let rgba = image::load_from_memory_with_format(data, format)
        .map_err(|_err| WINCODEC_ERR_BADIMAGE)?
        .to_rgba8();
    let (decoded_w, decoded_h) = rgba.dimensions();
    if decoded_w != width || decoded_h != height {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    Ok(DecodedImage {
        container,
        width,
        height,
        bgra: convert_pixels(rgba.as_raw(), PixelFormat::Rgba32, PixelFormat::Bgra32),
    })
}

// --- External IStream & IWICBitmapSource readers ---------------------------

#[repr(C)]
struct IStreamVtbl {
    QueryInterface: QueryFn<c_void>,
    AddRef: AddRefFn<c_void>,
    Release: ReleaseFn<c_void>,
    Read: unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, *mut u32) -> HRESULT,
    Write: unsafe extern "win64" fn(*mut c_void, *const c_void, u32, *mut u32) -> HRESULT,
    Seek: unsafe extern "win64" fn(*mut c_void, i64, u32, *mut u64) -> HRESULT,
}

unsafe fn read_all_from_istream(stream: *mut c_void) -> Result<Vec<u8>, HRESULT> {
    if stream.is_null() {
        return Err(E_INVALIDARG);
    }
    let vtbl = unsafe { *stream.cast::<*const IStreamVtbl>() };
    if vtbl.is_null() {
        return Err(E_INVALIDARG);
    }
    let mut pos = 0u64;
    let _ = unsafe { ((*vtbl).Seek)(stream, 0, 0, &mut pos) };
    let mut out = Vec::new();
    let mut chunk = [0u8; 16 * 1024];
    loop {
        let mut got = 0u32;
        let hr = unsafe { ((*vtbl).Read)(stream, chunk.as_mut_ptr().cast(), chunk.len() as u32, &mut got) };
        if hr < 0 {
            return Err(hr);
        }
        let n = (got as usize).min(chunk.len());
        if n == 0 {
            break;
        }
        if out.len().saturating_add(n) > MAX_STREAM_BYTES {
            return Err(E_FAIL);
        }
        out.extend_from_slice(&chunk[..n]);
        if hr == S_FALSE {
            break;
        }
    }
    Ok(out)
}

#[repr(C)]
pub(crate) struct BitmapSourceVtbl {
    pub QueryInterface: QueryFn<c_void>,
    pub AddRef: AddRefFn<c_void>,
    pub Release: ReleaseFn<c_void>,
    pub GetSize: unsafe extern "win64" fn(*mut c_void, *mut u32, *mut u32) -> HRESULT,
    pub GetPixelFormat: unsafe extern "win64" fn(*mut c_void, *mut Guid) -> HRESULT,
    pub GetResolution: unsafe extern "win64" fn(*mut c_void, *mut f64, *mut f64) -> HRESULT,
    pub CopyPalette: unsafe extern "win64" fn(*mut c_void, *mut c_void) -> HRESULT,
    pub CopyPixels:
        unsafe extern "win64" fn(*mut c_void, *const WicRect, u32, u32, *mut u8) -> HRESULT,
}

struct SourcePixels {
    width: u32,
    height: u32,
    dpi_x: f64,
    dpi_y: f64,
    format: PixelFormat,
    pixels: Vec<u8>,
}

unsafe fn read_source_raw(source: *mut c_void) -> Result<SourcePixels, HRESULT> {
    if source.is_null() {
        return Err(E_INVALIDARG);
    }
    let vtbl = unsafe { *source.cast::<*const BitmapSourceVtbl>() };
    if vtbl.is_null() {
        return Err(E_INVALIDARG);
    }
    let (mut width, mut height) = (0u32, 0u32);
    let hr = unsafe { ((*vtbl).GetSize)(source, &mut width, &mut height) };
    if hr < 0 {
        return Err(hr);
    }
    if width == 0 || height == 0 || width > MAX_IMAGE_DIM || height > MAX_IMAGE_DIM {
        return Err(E_INVALIDARG);
    }
    let mut fmt_guid = Guid::from_fields(0, 0, 0, [0; 8]);
    let hr = unsafe { ((*vtbl).GetPixelFormat)(source, &mut fmt_guid) };
    if hr < 0 {
        return Err(hr);
    }
    let format = PixelFormat::from_guid(fmt_guid).ok_or(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT)?;
    let (mut dpi_x, mut dpi_y) = (96.0f64, 96.0f64);
    let _ = unsafe { ((*vtbl).GetResolution)(source, &mut dpi_x, &mut dpi_y) };
    if !dpi_x.is_finite() || dpi_x <= 0.0 {
        dpi_x = 96.0;
    }
    if !dpi_y.is_finite() || dpi_y <= 0.0 {
        dpi_y = 96.0;
    }
    let stride = (width as usize)
        .checked_mul(format.bpp())
        .and_then(|v| u32::try_from(v).ok())
        .ok_or(E_INVALIDARG)?;
    let buf_size = (stride as usize)
        .checked_mul(height as usize)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or(E_INVALIDARG)?;
    let mut pixels = vec![0u8; buf_size as usize];
    let hr = unsafe {
        ((*vtbl).CopyPixels)(source, std::ptr::null(), stride, buf_size, pixels.as_mut_ptr())
    };
    if hr < 0 {
        return Err(hr);
    }
    Ok(SourcePixels { width, height, dpi_x, dpi_y, format, pixels })
}

/// Read any `IWICBitmapSource` COM pointer and return `(width, height, premultiplied_bgra8)`.
///
/// # Safety
/// `source` must be null or a valid COM pointer implementing `IWICBitmapSource`.
pub unsafe fn read_source_pbgra(source: *mut c_void) -> Option<(u32, u32, Vec<u8>)> {
    let raw = unsafe { read_source_raw(source) }.ok()?;
    Some((raw.width, raw.height, convert_pixels(&raw.pixels, raw.format, PixelFormat::Pbgra32)))
}

// --- IWICStream ------------------------------------------------------------

#[repr(C)]
pub struct WicStream {
    pub(crate) vtbl: *const WicStreamVtbl,
    refs: AtomicU32,
    data: Vec<u8>,
    pos: usize,
    initialized: bool,
}

interface! {
    WicStream: WicStreamVtbl = WIC_STREAM_VTBL [IID_IWIC_STREAM, IID_ISTREAM, IID_ISEQUENTIAL_STREAM] {
        Read(*mut c_void, u32, *mut u32) -> HRESULT = stream_read;
        Write(*const c_void, u32, *mut u32) -> HRESULT = stream_write;
        Seek(i64, u32, *mut u64) -> HRESULT = stream_seek;
        SetSize(u64) -> HRESULT = stream_set_size;
        CopyTo(*mut c_void, u64, *mut u64, *mut u64) -> HRESULT = stream_copy_to;
        Commit(u32) -> HRESULT = stream_commit;
        Revert() -> HRESULT = stub_notimpl;
        LockRegion(u64, u64, u32) -> HRESULT = stream_lock;
        UnlockRegion(u64, u64, u32) -> HRESULT = stream_lock;
        Stat(*mut StatStg, u32) -> HRESULT = stream_stat;
        Clone(*mut *mut c_void) -> HRESULT = stub_out_notimpl;
        InitializeFromIStream(*mut c_void) -> HRESULT = stream_init_from_istream;
        InitializeFromFilename(*const u16, u32) -> HRESULT = stream_init_from_filename;
        InitializeFromMemory(*const u8, u32) -> HRESULT = stream_init_from_memory;
        InitializeFromIStreamRegion(*mut c_void, u64, u64) -> HRESULT = stream_init_from_istream_region;
    }
}

unsafe extern "win64" fn stream_read(this: *mut WicStream, pv: *mut c_void, cb: u32, pcb_read: *mut u32) -> HRESULT {
    if pv.is_null() {
        return E_POINTER;
    }
    let stream = unsafe { &mut *this };
    let n = (cb as usize).min(stream.data.len().saturating_sub(stream.pos));
    if n > 0 {
        unsafe { std::ptr::copy_nonoverlapping(stream.data.as_ptr().add(stream.pos), pv.cast::<u8>(), n) };
        stream.pos += n;
    }
    if !pcb_read.is_null() {
        unsafe { *pcb_read = n as u32 };
    }
    if n < cb as usize { S_FALSE } else { S_OK }
}

unsafe extern "win64" fn stream_write(_: *mut WicStream, _: *const c_void, _: u32, _: *mut u32) -> HRESULT {
    STG_E_INVALIDFUNCTION
}

unsafe extern "win64" fn stream_seek(this: *mut WicStream, dlib_move: i64, dw_origin: u32, plib_new_pos: *mut u64) -> HRESULT {
    let stream = unsafe { &mut *this };
    let base: i64 = match dw_origin {
        0 => 0,
        1 => stream.pos as i64,
        2 => stream.data.len() as i64,
        _ => return E_INVALIDARG,
    };
    let Some(next) = base.checked_add(dlib_move).filter(|&v| v >= 0) else {
        return E_INVALIDARG;
    };
    stream.pos = (next as usize).min(stream.data.len());
    if !plib_new_pos.is_null() {
        unsafe { *plib_new_pos = stream.pos as u64 };
    }
    S_OK
}

unsafe extern "win64" fn stream_set_size(_: *mut WicStream, _: u64) -> HRESULT { E_NOTIMPL }
unsafe extern "win64" fn stream_copy_to(_: *mut WicStream, _: *mut c_void, _: u64, _: *mut u64, _: *mut u64) -> HRESULT { E_NOTIMPL }
unsafe extern "win64" fn stream_commit(_: *mut WicStream, _: u32) -> HRESULT { S_OK }
unsafe extern "win64" fn stream_lock(_: *mut WicStream, _: u64, _: u64, _: u32) -> HRESULT { E_NOTIMPL }

unsafe extern "win64" fn stream_stat(this: *mut WicStream, pstatstg: *mut StatStg, _: u32) -> HRESULT {
    if pstatstg.is_null() {
        return E_POINTER;
    }
    let stream = unsafe { &*this };
    unsafe {
        std::ptr::write_bytes(pstatstg, 0, 1);
        (*pstatstg).type_ = 2; // STGTY_STREAM
        (*pstatstg).cbSize = stream.data.len() as u64;
    }
    S_OK
}

unsafe fn stream_init(
    this: *mut WicStream,
    bytes: impl FnOnce() -> Result<Vec<u8>, HRESULT>,
) -> HRESULT {
    let stream = unsafe { &mut *this };
    if stream.initialized {
        return WINCODEC_ERR_WRONGSTATE;
    }
    match bytes() {
        Ok(bytes) => {
            stream.data = bytes;
            stream.pos = 0;
            stream.initialized = true;
            S_OK
        }
        Err(hr) => hr,
    }
}

unsafe extern "win64" fn stream_init_from_istream(this: *mut WicStream, p_istream: *mut c_void) -> HRESULT {
    unsafe { stream_init(this, || read_all_from_istream(p_istream)) }
}

unsafe extern "win64" fn stream_init_from_filename(this: *mut WicStream, filename: *const u16, _: u32) -> HRESULT {
    unsafe {
        stream_init(this, || {
            let path = crate::fs::wide_limited(filename, 32_768).ok_or(E_INVALIDARG)?;
            read_host_or_win_file(&path)
        })
    }
}

unsafe extern "win64" fn stream_init_from_memory(this: *mut WicStream, pb_buffer: *const u8, cb_buffer_size: u32) -> HRESULT {
    unsafe {
        stream_init(this, || match cb_buffer_size {
            0 => Ok(Vec::new()),
            _ if pb_buffer.is_null() => Err(E_INVALIDARG),
            len => Ok(std::slice::from_raw_parts(pb_buffer, len as usize).to_vec()),
        })
    }
}

unsafe extern "win64" fn stream_init_from_istream_region(
    this: *mut WicStream,
    p_istream: *mut c_void,
    ul_offset: u64,
    ul_max_size: u64,
) -> HRESULT {
    unsafe {
        stream_init(this, || {
            let bytes = read_all_from_istream(p_istream)?;
            let start = (ul_offset as usize).min(bytes.len());
            let end = start.saturating_add(ul_max_size as usize).min(bytes.len());
            Ok(bytes[start..end].to_vec())
        })
    }
}

// --- IWICBitmapFrameDecode -------------------------------------------------

#[repr(C)]
pub struct BitmapFrameDecode {
    pub(crate) vtbl: *const BitmapFrameDecodeVtbl,
    refs: AtomicU32,
    width: u32,
    height: u32,
    bgra: Arc<Vec<u8>>,
}

interface! {
    BitmapFrameDecode: BitmapFrameDecodeVtbl = FRAME_DECODE_VTBL [IID_IWIC_BITMAP_FRAME_DECODE, IID_IWIC_BITMAP_SOURCE] {
        GetSize(*mut u32, *mut u32) -> HRESULT = frame_get_size;
        GetPixelFormat(*mut Guid) -> HRESULT = frame_get_pixel_format;
        GetResolution(*mut f64, *mut f64) -> HRESULT = frame_get_resolution;
        CopyPalette(*mut c_void) -> HRESULT = stub_no_palette;
        CopyPixels(*const WicRect, u32, u32, *mut u8) -> HRESULT = frame_copy_pixels;
        GetMetadataQueryReader(*mut *mut c_void) -> HRESULT = stub_out_notimpl;
        GetColorContexts(u32, *mut *mut c_void, *mut u32) -> HRESULT = stub_no_color_contexts;
        GetThumbnail(*mut *mut c_void) -> HRESULT = stub_out_notimpl;
    }
}

unsafe extern "win64" fn frame_get_size(this: *mut BitmapFrameDecode, w: *mut u32, h: *mut u32) -> HRESULT {
    if w.is_null() || h.is_null() {
        return E_INVALIDARG;
    }
    let f = unsafe { &*this };
    unsafe { (*w, *h) = (f.width, f.height) };
    S_OK
}

unsafe extern "win64" fn frame_get_pixel_format(_: *mut BitmapFrameDecode, fmt: *mut Guid) -> HRESULT {
    if fmt.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *fmt = GUID_WIC_PIXEL_FORMAT_32BPP_BGRA };
    S_OK
}

unsafe extern "win64" fn frame_get_resolution(_: *mut BitmapFrameDecode, x: *mut f64, y: *mut f64) -> HRESULT {
    if x.is_null() || y.is_null() {
        return E_INVALIDARG;
    }
    unsafe { (*x, *y) = (96.0, 96.0) };
    S_OK
}

unsafe extern "win64" fn frame_copy_pixels(
    this: *mut BitmapFrameDecode,
    prc: *const WicRect,
    stride: u32,
    size: u32,
    buf: *mut u8,
) -> HRESULT {
    let f = unsafe { &*this };
    unsafe { copy_rect_pixels(&f.bgra, (f.width, f.height), 4, prc, stride, size, buf) }
}

// --- IWICBitmapDecoder -----------------------------------------------------

#[repr(C)]
pub struct BitmapDecoder {
    pub(crate) vtbl: *const BitmapDecoderVtbl,
    refs: AtomicU32,
    container: Guid,
    width: u32,
    height: u32,
    bgra: Arc<Vec<u8>>,
}

interface! {
    BitmapDecoder: BitmapDecoderVtbl = DECODER_VTBL [IID_IWIC_BITMAP_DECODER] {
        QueryCapability(*mut c_void, *mut u32) -> HRESULT = decoder_query_capability;
        Initialize(*mut c_void, u32) -> HRESULT = decoder_initialize;
        GetContainerFormat(*mut Guid) -> HRESULT = decoder_get_container_format;
        GetDecoderInfo(*mut *mut c_void) -> HRESULT = stub_out_notimpl;
        CopyPalette(*mut c_void) -> HRESULT = stub_no_palette;
        GetMetadataQueryReader(*mut *mut c_void) -> HRESULT = stub_out_notimpl;
        GetPreview(*mut *mut c_void) -> HRESULT = stub_out_notimpl;
        GetColorContexts(u32, *mut *mut c_void, *mut u32) -> HRESULT = stub_no_color_contexts;
        GetThumbnail(*mut *mut c_void) -> HRESULT = stub_out_notimpl;
        GetFrameCount(*mut u32) -> HRESULT = decoder_get_frame_count;
        GetFrame(u32, *mut *mut c_void) -> HRESULT = decoder_get_frame;
    }
}

unsafe extern "win64" fn decoder_query_capability(_: *mut BitmapDecoder, _: *mut c_void, cap: *mut u32) -> HRESULT {
    if cap.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *cap = 0x2 }; // WICBitmapDecoderCapabilityCanDecodeSomeImages
    S_OK
}

unsafe extern "win64" fn decoder_initialize(this: *mut BitmapDecoder, p_istream: *mut c_void, _: u32) -> HRESULT {
    let bytes = match unsafe { read_all_from_istream(p_istream) } {
        Ok(b) => b,
        Err(hr) => return hr,
    };
    let decoded = match decode_image_bytes(&bytes) {
        Ok(d) => d,
        Err(hr) => return hr,
    };
    let decoder = unsafe { &mut *this };
    decoder.container = decoded.container;
    decoder.width = decoded.width;
    decoder.height = decoded.height;
    decoder.bgra = Arc::new(decoded.bgra);
    S_OK
}

unsafe extern "win64" fn decoder_get_container_format(this: *mut BitmapDecoder, out: *mut Guid) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { *out = (*this).container };
    S_OK
}

unsafe extern "win64" fn decoder_get_frame_count(this: *mut BitmapDecoder, count: *mut u32) -> HRESULT {
    if count.is_null() {
        return E_INVALIDARG;
    }
    let d = unsafe { &*this };
    unsafe { *count = u32::from(d.width > 0 && d.height > 0) };
    S_OK
}

unsafe extern "win64" fn decoder_get_frame(this: *mut BitmapDecoder, index: u32, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    unsafe { *out = std::ptr::null_mut() };
    let d = unsafe { &*this };
    if index != 0 || d.width == 0 || d.height == 0 {
        return WINCODEC_ERR_FRAMEMISSING;
    }
    let frame = BitmapFrameDecode {
        vtbl: &FRAME_DECODE_VTBL,
        refs: AtomicU32::new(1),
        width: d.width,
        height: d.height,
        bgra: Arc::clone(&d.bgra),
    };
    unsafe { hand_out(out, frame) }
}

unsafe fn hand_out<T>(out: *mut *mut c_void, object: T) -> HRESULT {
    unsafe { *out = Box::into_raw(Box::new(object)).cast::<c_void>() };
    S_OK
}

unsafe fn decoder_into(
    out: *mut *mut c_void,
    bytes: impl FnOnce() -> Result<Vec<u8>, HRESULT>,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    unsafe { *out = std::ptr::null_mut() };
    match bytes().and_then(|bytes| decode_image_bytes(&bytes)) {
        Ok(decoded) => unsafe {
            hand_out(
                out,
                BitmapDecoder {
                    vtbl: &DECODER_VTBL,
                    refs: AtomicU32::new(1),
                    container: decoded.container,
                    width: decoded.width,
                    height: decoded.height,
                    bgra: Arc::new(decoded.bgra),
                },
            )
        },
        Err(hr) => hr,
    }
}

// --- IWICFormatConverter ---------------------------------------------------

#[repr(C)]
pub struct FormatConverter {
    pub(crate) vtbl: *const FormatConverterVtbl,
    refs: AtomicU32,
    initialized: bool,
    width: u32,
    height: u32,
    dpi_x: f64,
    dpi_y: f64,
    format: PixelFormat,
    pixels: Vec<u8>,
}

interface! {
    FormatConverter: FormatConverterVtbl = CONVERTER_VTBL [IID_IWIC_FORMAT_CONVERTER, IID_IWIC_BITMAP_SOURCE] {
        GetSize(*mut u32, *mut u32) -> HRESULT = converter_get_size;
        GetPixelFormat(*mut Guid) -> HRESULT = converter_get_pixel_format;
        GetResolution(*mut f64, *mut f64) -> HRESULT = converter_get_resolution;
        CopyPalette(*mut c_void) -> HRESULT = stub_no_palette;
        CopyPixels(*const WicRect, u32, u32, *mut u8) -> HRESULT = converter_copy_pixels;
        Initialize(*mut c_void, *const Guid, u32, *mut c_void, f64, u32) -> HRESULT = converter_initialize;
        CanConvert(*const Guid, *const Guid, *mut i32) -> HRESULT = converter_can_convert;
    }
}

unsafe extern "win64" fn converter_get_size(this: *mut FormatConverter, w: *mut u32, h: *mut u32) -> HRESULT {
    if w.is_null() || h.is_null() {
        return E_INVALIDARG;
    }
    let c = unsafe { &*this };
    if !c.initialized {
        return WINCODEC_ERR_WRONGSTATE;
    }
    unsafe { (*w, *h) = (c.width, c.height) };
    S_OK
}

unsafe extern "win64" fn converter_get_pixel_format(this: *mut FormatConverter, fmt: *mut Guid) -> HRESULT {
    if fmt.is_null() {
        return E_INVALIDARG;
    }
    let c = unsafe { &*this };
    if !c.initialized {
        return WINCODEC_ERR_WRONGSTATE;
    }
    unsafe { *fmt = c.format.to_guid() };
    S_OK
}

unsafe extern "win64" fn converter_get_resolution(this: *mut FormatConverter, x: *mut f64, y: *mut f64) -> HRESULT {
    if x.is_null() || y.is_null() {
        return E_INVALIDARG;
    }
    let c = unsafe { &*this };
    if !c.initialized {
        return WINCODEC_ERR_WRONGSTATE;
    }
    unsafe { (*x, *y) = (c.dpi_x, c.dpi_y) };
    S_OK
}

unsafe extern "win64" fn converter_copy_pixels(
    this: *mut FormatConverter,
    prc: *const WicRect,
    stride: u32,
    size: u32,
    buf: *mut u8,
) -> HRESULT {
    let c = unsafe { &*this };
    if !c.initialized {
        return WINCODEC_ERR_WRONGSTATE;
    }
    unsafe { copy_rect_pixels(&c.pixels, (c.width, c.height), c.format.bpp(), prc, stride, size, buf) }
}

unsafe extern "win64" fn converter_initialize(
    this: *mut FormatConverter,
    p_source: *mut c_void,
    dst_format: *const Guid,
    _: u32,
    _: *mut c_void,
    _: f64,
    _: u32,
) -> HRESULT {
    if p_source.is_null() || dst_format.is_null() {
        return E_INVALIDARG;
    }
    let c = unsafe { &mut *this };
    if c.initialized {
        return WINCODEC_ERR_WRONGSTATE;
    }
    let Some(dst_fmt) = PixelFormat::from_guid(unsafe { *dst_format }) else {
        return WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT;
    };
    let raw = match unsafe { read_source_raw(p_source) } {
        Ok(r) => r,
        Err(hr) => return hr,
    };
    c.width = raw.width;
    c.height = raw.height;
    c.dpi_x = raw.dpi_x;
    c.dpi_y = raw.dpi_y;
    c.format = dst_fmt;
    c.pixels = convert_pixels(&raw.pixels, raw.format, dst_fmt);
    c.initialized = true;
    S_OK
}

unsafe extern "win64" fn converter_can_convert(
    _: *mut FormatConverter,
    src_format: *const Guid,
    dst_format: *const Guid,
    pf_can_convert: *mut i32,
) -> HRESULT {
    if src_format.is_null() || dst_format.is_null() || pf_can_convert.is_null() {
        return E_INVALIDARG;
    }
    let ok = PixelFormat::from_guid(unsafe { *src_format }).is_some()
        && PixelFormat::from_guid(unsafe { *dst_format }).is_some();
    unsafe { *pf_can_convert = i32::from(ok) };
    S_OK
}

// --- IWICImagingFactory / IWICImagingFactory2 ------------------------------

#[repr(C)]
pub struct ImagingFactory {
    pub(crate) vtbl: *const ImagingFactoryVtbl,
    refs: AtomicU32,
}

interface! {
    ImagingFactory: ImagingFactoryVtbl = IMAGING_FACTORY_VTBL [IID_IWIC_IMAGING_FACTORY, IID_IWIC_IMAGING_FACTORY2] {
        CreateDecoderFromFilename(*const u16, *const Guid, u32, u32, *mut *mut c_void) -> HRESULT
            = factory_create_decoder_from_filename;
        CreateDecoderFromStream(*mut c_void, *const Guid, u32, *mut *mut c_void) -> HRESULT
            = factory_create_decoder_from_stream;
        CreateDecoderFromFileHandle() -> HRESULT = stub_notimpl;
        CreateComponentInfo() -> HRESULT = stub_notimpl;
        CreateDecoder() -> HRESULT = stub_notimpl;
        CreateEncoder() -> HRESULT = stub_notimpl;
        CreatePalette() -> HRESULT = stub_notimpl;
        CreateFormatConverter(*mut *mut c_void) -> HRESULT = factory_create_format_converter;
        CreateBitmapScaler() -> HRESULT = stub_notimpl;
        CreateBitmapClipper() -> HRESULT = stub_notimpl;
        CreateBitmapFlipRotator() -> HRESULT = stub_notimpl;
        CreateStream(*mut *mut c_void) -> HRESULT = factory_create_stream;
        CreateColorContext() -> HRESULT = stub_notimpl;
        CreateColorTransformer() -> HRESULT = stub_notimpl;
        CreateBitmap() -> HRESULT = stub_notimpl;
        CreateBitmapFromSource() -> HRESULT = stub_notimpl;
        CreateBitmapFromSourceRect() -> HRESULT = stub_notimpl;
        CreateBitmapFromMemory() -> HRESULT = stub_notimpl;
        CreateBitmapFromHBITMAP() -> HRESULT = stub_notimpl;
        CreateBitmapFromHICON() -> HRESULT = stub_notimpl;
        CreateComponentEnumerator() -> HRESULT = stub_notimpl;
        CreateFastMetadataEncoderFromDecoder() -> HRESULT = stub_notimpl;
        CreateFastMetadataEncoderFromFrameDecode() -> HRESULT = stub_notimpl;
        CreateQueryWriter() -> HRESULT = stub_notimpl;
        CreateQueryWriterFromReader() -> HRESULT = stub_notimpl;
        CreateImageEncoder() -> HRESULT = stub_notimpl;
    }
}

unsafe extern "win64" fn factory_create_decoder_from_filename(
    _: *mut ImagingFactory,
    wz_filename: *const u16,
    _: *const Guid,
    _: u32,
    _: u32,
    out: *mut *mut c_void,
) -> HRESULT {
    unsafe {
        decoder_into(out, || {
            let path = crate::fs::wide_limited(wz_filename, 32_768).ok_or(E_INVALIDARG)?;
            read_host_or_win_file(&path)
        })
    }
}

unsafe extern "win64" fn factory_create_decoder_from_stream(
    _: *mut ImagingFactory,
    p_istream: *mut c_void,
    _: *const Guid,
    _: u32,
    out: *mut *mut c_void,
) -> HRESULT {
    unsafe { decoder_into(out, || read_all_from_istream(p_istream)) }
}

unsafe extern "win64" fn factory_create_stream(_: *mut ImagingFactory, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    let stream = WicStream {
        vtbl: &WIC_STREAM_VTBL,
        refs: AtomicU32::new(1),
        data: Vec::new(),
        pos: 0,
        initialized: false,
    };
    unsafe { hand_out(out, stream) }
}

unsafe extern "win64" fn factory_create_format_converter(_: *mut ImagingFactory, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    let converter = FormatConverter {
        vtbl: &CONVERTER_VTBL,
        refs: AtomicU32::new(1),
        initialized: false,
        width: 0,
        height: 0,
        dpi_x: 96.0,
        dpi_y: 96.0,
        format: PixelFormat::Pbgra32,
        pixels: Vec::new(),
    };
    unsafe { hand_out(out, converter) }
}

// --- Entry points ----------------------------------------------------------

/// Create an `IWICImagingFactory` / `IWICImagingFactory2` instance for `CoCreateInstance`.
///
/// # Safety
/// `clsid`, `iid`, and `ppv` must be null or valid pointers following `CoCreateInstance`.
pub unsafe fn create_factory_instance(
    clsid: *const Guid,
    iid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() {
        return E_POINTER;
    }
    unsafe { *ppv = std::ptr::null_mut() };
    if clsid.is_null() || iid.is_null() {
        return E_POINTER;
    }
    let clsid_val = unsafe { *clsid };
    if clsid_val != CLSID_WIC_IMAGING_FACTORY && clsid_val != CLSID_WIC_IMAGING_FACTORY2 {
        return REGDB_E_CLASSNOTREG;
    }
    if !ImagingFactory::IDS.contains(unsafe { &*iid }) {
        return E_NOINTERFACE;
    }
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| {
        tracing::info!("win32/wic: IWICImagingFactory instantiated");
    });
    let factory = ImagingFactory {
        vtbl: &IMAGING_FACTORY_VTBL,
        refs: AtomicU32::new(1),
    };
    unsafe { hand_out(ppv, factory) }
}

/// # Safety
/// `clsid`, `iid`, and `ppv` must be non-null valid pointers.
pub(crate) unsafe fn try_create_factory_instance(
    clsid: *const Guid,
    iid: *const Guid,
    ppv: *mut *mut c_void,
) -> Option<HRESULT> {
    let clsid_val = unsafe { *clsid };
    (clsid_val == CLSID_WIC_IMAGING_FACTORY || clsid_val == CLSID_WIC_IMAGING_FACTORY2)
        .then(|| unsafe { create_factory_instance(clsid, iid, ppv) })
}

/// # Safety
/// Standard `WICCreateImagingFactory_Proxy` contract.
pub unsafe extern "win64" fn WICCreateImagingFactory_Proxy(_: u32, out: *mut *mut c_void) -> HRESULT {
    unsafe { create_factory_instance(&CLSID_WIC_IMAGING_FACTORY, &IID_IWIC_IMAGING_FACTORY, out) }
}

pub fn resolve(dll: &str, name: &str) -> Option<usize> {
    (dll.eq_ignore_ascii_case("windowscodecs.dll") && name == "WICCreateImagingFactory_Proxy")
        .then_some(WICCreateImagingFactory_Proxy as *const () as usize)
}

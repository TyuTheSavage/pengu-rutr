//! Minimal Direct2D slice: factory + DC render target (the only target
//! shape ViceHook-class overlays use), solid brushes, and bitmaps, all
//! painting premultiplied BGRA into an owned surface that `EndDraw`
//! blits into the bound GDI DIB. Unimplemented slots return E_NOTIMPL.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::sync::atomic::AtomicU32;

use crate::com::{
    E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_POINTER, Guid, HResult as HRESULT, Retained, S_OK,
    interface, stub_notimpl,
};

const IID_FACTORY: Guid = Guid::from_fields(
    0x0615_2247,
    0x6f50,
    0x465a,
    [0x92, 0x45, 0x11, 0x8b, 0xfd, 0x3b, 0x60, 0x07],
);
const IID_RESOURCE: Guid = Guid::from_fields(
    0x2cd9_0691,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
const IID_RENDER_TARGET: Guid = Guid::from_fields(
    0x2cd9_0694,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
const IID_DC_RENDER_TARGET: Guid = Guid::from_fields(
    0x1c51_bc64,
    0xde61,
    0x46fd,
    [0x98, 0x99, 0x63, 0xa5, 0xd8, 0xf0, 0x39, 0x50],
);
const IID_BRUSH: Guid = Guid::from_fields(
    0x2cd9_06a8,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
const IID_SOLID_COLOR_BRUSH: Guid = Guid::from_fields(
    0x2cd9_06a9,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
const IID_IMAGE: Guid = Guid::from_fields(
    0x6501_9f75,
    0x8da2,
    0x497c,
    [0xb3, 0x2c, 0xdf, 0xa3, 0x4e, 0x48, 0xed, 0xe6],
);
const IID_BITMAP: Guid = Guid::from_fields(
    0xa229_6057,
    0xea42,
    0x4099,
    [0x98, 0x3b, 0x53, 0x9f, 0xb6, 0x50, 0x54, 0x26],
);

const DXGI_FORMAT_UNKNOWN: u32 = 0;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;
const DXGI_FORMAT_B8G8R8X8_UNORM: u32 = 88;

const D2D1_ALPHA_MODE_UNKNOWN: u32 = 0;
const D2D1_ALPHA_MODE_PREMULTIPLIED: u32 = 1;
const D2D1_ALPHA_MODE_STRAIGHT: u32 = 2;
const D2D1_ALPHA_MODE_IGNORE: u32 = 3;

const D2D1_BITMAP_INTERPOLATION_MODE_NEAREST_NEIGHBOR: u32 = 0;

const IDENTITY_TRANSFORM: [f32; 6] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BitmapProperties {
    pub dxgi_format: u32,
    pub alpha_mode: u32,
    pub dpi_x: f32,
    pub dpi_y: f32,
}

fn premult(color: [f32; 4], opacity: f32) -> [u8; 4] {
    let alpha = (color[3] * opacity).clamp(0.0, 1.0);
    let channel = |value: f32| (value * alpha * 255.0).round().clamp(0.0, 255.0) as u8;
    [
        channel(color[2]),
        channel(color[1]),
        channel(color[0]),
        (alpha * 255.0).round() as u8,
    ]
}

pub(crate) fn composite(pixel: &mut [u8; 4], drawn: [u8; 4]) {
    // The cell is premultiplied.
    let rest = 255 - u32::from(drawn[3]);
    for (under, over) in pixel.iter_mut().zip(drawn) {
        *under = over.saturating_add(((u32::from(*under) * rest + 127) / 255) as u8);
    }
}

// --- Factory ---------------------------------------------------------------

#[repr(C)]
pub struct Factory {
    vtbl: *const FactoryVtbl,
    refs: AtomicU32,
}

interface! {
    Factory: FactoryVtbl = FACTORY_VTBL [IID_FACTORY] {
        ReloadSystemMetrics() -> HRESULT = factory_reload_metrics;
        GetDesktopDpi(*mut f32, *mut f32) = factory_get_dpi;
        CreateRectangleGeometry() -> HRESULT = stub_notimpl;
        CreateRoundedRectangleGeometry() -> HRESULT = stub_notimpl;
        CreateEllipseGeometry() -> HRESULT = stub_notimpl;
        CreateGeometryGroup() -> HRESULT = stub_notimpl;
        CreateTransformedGeometry() -> HRESULT = stub_notimpl;
        CreatePathGeometry() -> HRESULT = stub_notimpl;
        CreateStrokeStyle() -> HRESULT = stub_notimpl;
        CreateDrawingStateBlock() -> HRESULT = stub_notimpl;
        CreateWicBitmapRenderTarget() -> HRESULT = stub_notimpl;
        CreateHwndRenderTarget() -> HRESULT = stub_notimpl;
        CreateDxgiSurfaceRenderTarget() -> HRESULT = stub_notimpl;
        CreateDCRenderTarget(*const u8, *mut *mut c_void) -> HRESULT = factory_create_dc_target;
    }
}

unsafe extern "win64" fn factory_reload_metrics(_this: *mut Factory) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn factory_get_dpi(_this: *mut Factory, x: *mut f32, y: *mut f32) {
    unsafe {
        if !x.is_null() {
            *x = 96.0;
        }
        if !y.is_null() {
            *y = 96.0;
        }
    }
}

unsafe extern "win64" fn factory_create_dc_target(
    this: *mut Factory,
    _props: *const u8,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    let target = Box::new(DcRenderTarget {
        vtbl: &DC_RENDER_TARGET_VTBL,
        refs: AtomicU32::new(1),
        factory: unsafe { Retained::new(this) },
        surface: Vec::new(),
        width: 0,
        height: 0,
        dc: 0,
        sub_x: 0,
        sub_y: 0,
        in_draw: false,
        transform: IDENTITY_TRANSFORM,
        clip_stack: Vec::new(),
    });
    unsafe { *out = Box::into_raw(target).cast::<c_void>() };
    S_OK
}

/// # Safety
/// Standard `D2D1CreateFactory` contract (ordinal #1).
pub unsafe extern "win64" fn D2D1CreateFactory(
    _factory_type: u32,
    riid: *const Guid,
    _options: *const c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() && unsafe { *riid } != IID_FACTORY {
        unsafe { *out = std::ptr::null_mut() };
        return E_NOINTERFACE;
    }
    let factory = Box::new(Factory {
        vtbl: &FACTORY_VTBL,
        refs: AtomicU32::new(1),
    });
    unsafe { *out = Box::into_raw(factory).cast::<c_void>() };
    S_OK
}

pub fn resolve(dll: &str, name: &str) -> Option<usize> {
    if dll.eq_ignore_ascii_case("d2d1.dll") && (name == "#1" || name == "D2D1CreateFactory") {
        Some(D2D1CreateFactory as *const () as usize)
    } else {
        None
    }
}

// --- Brush -----------------------------------------------------------------

#[repr(C)]
pub struct SolidColorBrush {
    vtbl: *const SolidColorBrushVtbl,
    refs: AtomicU32,
    factory: Retained<Factory>,
    color: [f32; 4],
    opacity: f32,
}

interface! {
    SolidColorBrush: SolidColorBrushVtbl = BRUSH_VTBL [IID_SOLID_COLOR_BRUSH, IID_BRUSH, IID_RESOURCE] {
        GetFactory(*mut *mut c_void) = brush_get_factory;
        SetOpacity(f32) = brush_set_opacity;
        SetTransform(*const c_void) = brush_noop_transform;
        GetOpacity() -> f32 = brush_get_opacity;
        GetTransform(*mut c_void) = brush_get_transform;
        SetColor(*const [f32; 4]) = brush_set_color;
        GetColor(*mut [f32; 4]) -> *mut [f32; 4] = brush_get_color;
    }
}

unsafe extern "win64" fn brush_get_factory(this: *mut SolidColorBrush, out: *mut *mut c_void) {
    if out.is_null() {
        return;
    }
    let brush = unsafe { &*this };
    unsafe { *out = brush.factory.share() };
}

unsafe extern "win64" fn brush_set_opacity(this: *mut SolidColorBrush, opacity: f32) {
    unsafe { &mut *this }.opacity = opacity;
}

unsafe extern "win64" fn brush_noop_transform(
    _this: *mut SolidColorBrush,
    _transform: *const c_void,
) {
}

unsafe extern "win64" fn brush_get_opacity(this: *mut SolidColorBrush) -> f32 {
    unsafe { (*this).opacity }
}

unsafe extern "win64" fn brush_get_transform(_this: *mut SolidColorBrush, out: *mut c_void) {
    if !out.is_null() {
        // SAFETY: D2D1_MATRIX_3X2_F identity (6 floats).
        unsafe {
            let floats = out.cast::<f32>();
            *floats = 1.0;
            *floats.add(1) = 0.0;
            *floats.add(2) = 0.0;
            *floats.add(3) = 1.0;
            *floats.add(4) = 0.0;
            *floats.add(5) = 0.0;
        }
    }
}

unsafe extern "win64" fn brush_set_color(this: *mut SolidColorBrush, color: *const [f32; 4]) {
    if !color.is_null() {
        unsafe { &mut *this }.color = unsafe { *color };
    }
}

unsafe extern "win64" fn brush_get_color(
    this: *mut SolidColorBrush,
    out: *mut [f32; 4],
) -> *mut [f32; 4] {
    if !out.is_null() {
        unsafe { *out = (*this).color };
    }
    out
}

fn brush_premult(brush: *mut c_void) -> [u8; 4] {
    if brush.is_null() {
        return [0, 0, 0, 0];
    }
    let brush = unsafe { &*(brush.cast::<SolidColorBrush>()) };
    premult(brush.color, brush.opacity)
}

// --- Bitmap ----------------------------------------------------------------

#[inline]
fn premul_u8(c: u8, a: u8) -> u8 {
    ((u16::from(c) * u16::from(a) + 127) / 255) as u8
}

fn convert_row_to_pbgra(
    src_row: &[u8],
    dst_row: &mut [u8],
    dxgi_format: u32,
    alpha_mode: u32,
) {
    let px_count = (src_row.len() / 4).min(dst_row.len() / 4);
    let swap_rb = dxgi_format == DXGI_FORMAT_R8G8B8A8_UNORM;
    let ignore_alpha =
        alpha_mode == D2D1_ALPHA_MODE_IGNORE || dxgi_format == DXGI_FORMAT_B8G8R8X8_UNORM;
    let straight_alpha = alpha_mode == D2D1_ALPHA_MODE_STRAIGHT;

    for i in 0..px_count {
        let off = i * 4;
        let (b, g, r, a) = if swap_rb {
            (src_row[off + 2], src_row[off + 1], src_row[off], src_row[off + 3])
        } else {
            (src_row[off], src_row[off + 1], src_row[off + 2], src_row[off + 3])
        };
        if ignore_alpha {
            dst_row[off] = b;
            dst_row[off + 1] = g;
            dst_row[off + 2] = r;
            dst_row[off + 3] = 255;
        } else if straight_alpha {
            dst_row[off] = premul_u8(b, a);
            dst_row[off + 1] = premul_u8(g, a);
            dst_row[off + 2] = premul_u8(r, a);
            dst_row[off + 3] = a;
        } else {
            dst_row[off] = b;
            dst_row[off + 1] = g;
            dst_row[off + 2] = r;
            dst_row[off + 3] = a;
        }
    }
}

#[repr(C)]
pub struct Bitmap {
    vtbl: *const BitmapVtbl,
    refs: AtomicU32,
    factory: Retained<Factory>,
    width: u32,
    height: u32,
    dpi_x: f32,
    dpi_y: f32,
    dxgi_format: u32,
    alpha_mode: u32,
    pbgra: Vec<u8>,
}

interface! {
    Bitmap: BitmapVtbl = BITMAP_VTBL [IID_BITMAP, IID_IMAGE, IID_RESOURCE] {
        GetFactory(*mut *mut c_void) = bitmap_get_factory;
        GetSize(*mut [f32; 2]) -> *mut [f32; 2] = bitmap_get_size;
        GetPixelSize(*mut [u32; 2]) -> *mut [u32; 2] = bitmap_get_pixel_size;
        GetPixelFormat(*mut [u32; 2]) -> *mut [u32; 2] = bitmap_get_pixel_format;
        GetDpi(*mut f32, *mut f32) = bitmap_get_dpi;
        CopyFromBitmap(*const [u32; 2], *mut c_void, *const [u32; 4]) -> HRESULT = bitmap_copy_from_bitmap;
        CopyFromRenderTarget(*const [u32; 2], *mut c_void, *const [u32; 4]) -> HRESULT
            = bitmap_copy_from_render_target;
        CopyFromMemory(*const [u32; 4], *const c_void, u32) -> HRESULT = bitmap_copy_from_memory;
    }
}

unsafe extern "win64" fn bitmap_get_factory(this: *mut Bitmap, out: *mut *mut c_void) {
    if out.is_null() {
        return;
    }
    let bmp = unsafe { &*this };
    unsafe { *out = bmp.factory.share() };
}

unsafe extern "win64" fn bitmap_get_size(this: *mut Bitmap, out: *mut [f32; 2]) -> *mut [f32; 2] {
    if !out.is_null() {
        let bmp = unsafe { &*this };
        let w = bmp.width as f32 * 96.0 / bmp.dpi_x;
        let h = bmp.height as f32 * 96.0 / bmp.dpi_y;
        unsafe { *out = [w, h] };
    }
    out
}

unsafe extern "win64" fn bitmap_get_pixel_size(
    this: *mut Bitmap,
    out: *mut [u32; 2],
) -> *mut [u32; 2] {
    if !out.is_null() {
        let bmp = unsafe { &*this };
        unsafe { *out = [bmp.width, bmp.height] };
    }
    out
}

unsafe extern "win64" fn bitmap_get_pixel_format(
    this: *mut Bitmap,
    out: *mut [u32; 2],
) -> *mut [u32; 2] {
    if !out.is_null() {
        let bmp = unsafe { &*this };
        unsafe { *out = [bmp.dxgi_format, bmp.alpha_mode] };
    }
    out
}

unsafe extern "win64" fn bitmap_get_dpi(this: *mut Bitmap, x: *mut f32, y: *mut f32) {
    let bmp = unsafe { &*this };
    unsafe {
        if !x.is_null() {
            *x = bmp.dpi_x;
        }
        if !y.is_null() {
            *y = bmp.dpi_y;
        }
    }
}

impl Bitmap {
    unsafe fn write_memory_rect(
        &mut self,
        dst_rect: [u32; 4],
        src_data: *const c_void,
        pitch: u32,
    ) -> HRESULT {
        if src_data.is_null() {
            return E_INVALIDARG;
        }
        let [left, top, right, bottom] = dst_rect;
        if left > right || top > bottom || right > self.width || bottom > self.height {
            return E_INVALIDARG;
        }
        let rw = (right - left) as usize;
        let rh = (bottom - top) as usize;
        if rw == 0 || rh == 0 {
            return S_OK;
        }
        let row_bytes = rw * 4;
        if (pitch as usize) < row_bytes {
            return E_INVALIDARG;
        }
        let src_ptr = src_data.cast::<u8>();
        let dst_stride = self.width as usize * 4;
        for row in 0..rh {
            let src_row = unsafe { std::slice::from_raw_parts(src_ptr.add(row * pitch as usize), row_bytes) };
            let dst_off = (top as usize + row) * dst_stride + left as usize * 4;
            let dst_row = &mut self.pbgra[dst_off..dst_off + row_bytes];
            convert_row_to_pbgra(src_row, dst_row, self.dxgi_format, self.alpha_mode);
        }
        S_OK
    }

    #[inline]
    fn texel(&self, x: i32, y: i32) -> [f32; 4] {
        let cx = x.clamp(0, self.width as i32 - 1) as usize;
        let cy = y.clamp(0, self.height as i32 - 1) as usize;
        let at = (cy * self.width as usize + cx) * 4;
        [
            self.pbgra[at] as f32,
            self.pbgra[at + 1] as f32,
            self.pbgra[at + 2] as f32,
            self.pbgra[at + 3] as f32,
        ]
    }
}

unsafe extern "win64" fn bitmap_copy_from_bitmap(
    this: *mut Bitmap,
    dest_point: *const [u32; 2],
    bitmap: *mut c_void,
    src_rect: *const [u32; 4],
) -> HRESULT {
    if bitmap.is_null() {
        return E_INVALIDARG;
    }
    let dst = unsafe { &mut *this };
    let src = unsafe { &*(bitmap.cast::<Bitmap>()) };
    if std::ptr::eq(dst, src) {
        return E_INVALIDARG;
    }
    let [dx, dy] = if dest_point.is_null() {
        [0, 0]
    } else {
        unsafe { *dest_point }
    };
    let [sl, st, sr, sb] = if src_rect.is_null() {
        [0, 0, src.width, src.height]
    } else {
        unsafe { *src_rect }
    };
    if sl > sr || st > sb || sr > src.width || sb > src.height {
        return E_INVALIDARG;
    }
    let rw = sr - sl;
    let rh = sb - st;
    if dx.saturating_add(rw) > dst.width || dy.saturating_add(rh) > dst.height {
        return E_INVALIDARG;
    }
    let row_bytes = rw as usize * 4;
    let src_stride = src.width as usize * 4;
    let dst_stride = dst.width as usize * 4;
    for row in 0..rh as usize {
        let s_off = (st as usize + row) * src_stride + sl as usize * 4;
        let d_off = (dy as usize + row) * dst_stride + dx as usize * 4;
        dst.pbgra[d_off..d_off + row_bytes].copy_from_slice(&src.pbgra[s_off..s_off + row_bytes]);
    }
    S_OK
}

unsafe extern "win64" fn bitmap_copy_from_render_target(
    _this: *mut Bitmap,
    _dest_point: *const [u32; 2],
    _render_target: *mut c_void,
    _src_rect: *const [u32; 4],
) -> HRESULT {
    E_NOTIMPL
}

unsafe extern "win64" fn bitmap_copy_from_memory(
    this: *mut Bitmap,
    dst_rect: *const [u32; 4],
    src_data: *const c_void,
    pitch: u32,
) -> HRESULT {
    let bmp = unsafe { &mut *this };
    let rect = if dst_rect.is_null() {
        [0, 0, bmp.width, bmp.height]
    } else {
        unsafe { *dst_rect }
    };
    unsafe { bmp.write_memory_rect(rect, src_data, pitch) }
}

// --- DC render target ------------------------------------------------------

#[repr(C)]
pub struct DcRenderTarget {
    vtbl: *const DcRenderTargetVtbl,
    refs: AtomicU32,
    factory: Retained<Factory>,
    surface: Vec<u8>,
    width: i32,
    height: i32,
    dc: usize,
    sub_x: i32,
    sub_y: i32,
    in_draw: bool,
    transform: [f32; 6],
    clip_stack: Vec<[f32; 4]>,
}

interface! {
    DcRenderTarget: DcRenderTargetVtbl = DC_RENDER_TARGET_VTBL [IID_DC_RENDER_TARGET, IID_RENDER_TARGET, IID_RESOURCE] {
        GetFactory(*mut *mut c_void) = dcrt_get_factory;
        CreateBitmap(u64, *const c_void, u32, *const BitmapProperties, *mut *mut c_void) -> HRESULT
            = dcrt_create_bitmap;
        CreateBitmapFromWicBitmap(*mut c_void, *const BitmapProperties, *mut *mut c_void) -> HRESULT
            = dcrt_create_bitmap_from_wic;
        CreateSharedBitmap() -> HRESULT = stub_notimpl;
        CreateBitmapBrush() -> HRESULT = stub_notimpl;
        CreateSolidColorBrush(*const [f32; 4], *const c_void, *mut *mut c_void) -> HRESULT
            = dcrt_create_solid_brush;
        CreateGradientStopCollection() -> HRESULT = stub_notimpl;
        CreateLinearGradientBrush() -> HRESULT = stub_notimpl;
        CreateRadialGradientBrush() -> HRESULT = stub_notimpl;
        CreateCompatibleRenderTarget() -> HRESULT = stub_notimpl;
        CreateLayer() -> HRESULT = stub_notimpl;
        CreateMesh() -> HRESULT = stub_notimpl;
        DrawLine() -> HRESULT = stub_notimpl;
        DrawRectangle() -> HRESULT = stub_notimpl;
        FillRectangle(*const [f32; 4], *mut c_void) = dcrt_fill_rectangle;
        DrawRoundedRectangle() -> HRESULT = stub_notimpl;
        FillRoundedRectangle() -> HRESULT = stub_notimpl;
        DrawEllipse() -> HRESULT = stub_notimpl;
        FillEllipse() -> HRESULT = stub_notimpl;
        DrawGeometry() -> HRESULT = stub_notimpl;
        FillGeometry() -> HRESULT = stub_notimpl;
        FillMesh() -> HRESULT = stub_notimpl;
        FillOpacityMask() -> HRESULT = stub_notimpl;
        DrawBitmap(*mut c_void, *const [f32; 4], f32, u32, *const [f32; 4]) = dcrt_draw_bitmap;
        DrawText(*const u16, u32, *mut c_void, *const [f32; 4], *mut c_void, u32, u32) = dcrt_draw_text;
        DrawTextLayout(u64, *mut c_void, *mut c_void, u32) = dcrt_draw_text_layout;
        DrawGlyphRun() -> HRESULT = stub_notimpl;
        SetTransform(*const c_void) = dcrt_set_transform;
        GetTransform(*mut c_void) = dcrt_get_transform;
        SetAntialiasMode(u32) = dcrt_noop_u32;
        GetAntialiasMode() -> u32 = dcrt_zero_u32;
        SetTextAntialiasMode(u32) = dcrt_noop_u32;
        GetTextAntialiasMode() -> u32 = dcrt_zero_u32;
        SetTextRenderingParams() -> HRESULT = stub_notimpl;
        GetTextRenderingParams() -> HRESULT = stub_notimpl;
        SetTags() -> HRESULT = stub_notimpl;
        GetTags() -> HRESULT = stub_notimpl;
        PushLayer() -> HRESULT = stub_notimpl;
        PopLayer() -> HRESULT = stub_notimpl;
        Flush(*mut u64, *mut u64) -> HRESULT = dcrt_flush;
        SaveDrawingState() -> HRESULT = stub_notimpl;
        RestoreDrawingState() -> HRESULT = stub_notimpl;
        PushAxisAlignedClip(*const [f32; 4], u32) = dcrt_push_axis_aligned_clip;
        PopAxisAlignedClip() = dcrt_pop_axis_aligned_clip;
        Clear(*const [f32; 4]) = dcrt_clear;
        BeginDraw() = dcrt_begin_draw;
        EndDraw(*mut u64, *mut u64) -> HRESULT = dcrt_end_draw;
        GetPixelFormat(*mut [u32; 2]) -> *mut [u32; 2] = dcrt_get_pixel_format;
        SetDpi(f32, f32) = factory_noop_dpi;
        GetDpi(*mut f32, *mut f32) = dcrt_get_dpi;
        GetSize(*mut [f32; 2]) -> *mut [f32; 2] = dcrt_get_size;
        GetPixelSize(*mut [u32; 2]) -> *mut [u32; 2] = dcrt_get_pixel_size;
        GetMaximumBitmapSize() -> u32 = dcrt_max_bitmap;
        IsSupported(*const c_void) -> i32 = dcrt_is_supported;
        BindDC(*mut c_void, *const [i32; 4]) -> HRESULT = dcrt_bind_dc;
    }
}

unsafe extern "win64" fn factory_noop_dpi(_this: *mut DcRenderTarget, _x: f32, _y: f32) {}

unsafe extern "win64" fn dcrt_get_factory(this: *mut DcRenderTarget, out: *mut *mut c_void) {
    if out.is_null() {
        return;
    }
    let target = unsafe { &*this };
    unsafe { *out = target.factory.share() };
}

unsafe extern "win64" fn dcrt_create_solid_brush(
    this: *mut DcRenderTarget,
    color: *const [f32; 4],
    props: *const c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    let target = unsafe { &*this };
    let opacity = if props.is_null() {
        1.0
    } else {
        unsafe { *(props.cast::<f32>()) }
    };
    let brush = Box::new(SolidColorBrush {
        vtbl: &BRUSH_VTBL,
        refs: AtomicU32::new(1),
        factory: target.factory.clone(),
        color: if color.is_null() {
            [0.0, 0.0, 0.0, 1.0]
        } else {
            unsafe { *color }
        },
        opacity,
    });
    unsafe { *out = Box::into_raw(brush).cast::<c_void>() };
    S_OK
}

fn transform_point(m: [f32; 6], x: f32, y: f32) -> (f32, f32) {
    (x * m[0] + y * m[2] + m[4], x * m[1] + y * m[3] + m[5])
}

fn transform_aabb(m: [f32; 6], rect: [f32; 4]) -> [f32; 4] {
    let corners = [
        transform_point(m, rect[0], rect[1]),
        transform_point(m, rect[2], rect[1]),
        transform_point(m, rect[0], rect[3]),
        transform_point(m, rect[2], rect[3]),
    ];
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for (x, y) in corners {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    [min_x, min_y, max_x, max_y]
}

impl DcRenderTarget {
    fn effective_clip(&self) -> [f32; 4] {
        let mut clip = [0.0, 0.0, self.width as f32, self.height as f32];
        for r in &self.clip_stack {
            clip[0] = clip[0].max(r[0]);
            clip[1] = clip[1].max(r[1]);
            clip[2] = clip[2].min(r[2]);
            clip[3] = clip[3].min(r[3]);
        }
        clip
    }

    fn paint(&mut self, rect: [f32; 4], sample: impl Fn(f32, f32) -> Option<[u8; 4]>) {
        let clip = self.effective_clip();
        if clip[2] <= clip[0] || clip[3] <= clip[1] {
            return;
        }
        let m = self.transform;
        let det = m[0] * m[3] - m[1] * m[2];
        if det.abs() < 1e-12 {
            return;
        }
        let aabb = transform_aabb(m, rect);
        let x0 = (aabb[0].max(clip[0]).floor() as i32).max(0);
        let y0 = (aabb[1].max(clip[1]).floor() as i32).max(0);
        let x1 = (aabb[2].min(clip[2]).ceil() as i32).min(self.width);
        let y1 = (aabb[3].min(clip[3]).ceil() as i32).min(self.height);
        let pixels = self.surface.as_chunks_mut::<4>().0;
        for y in y0..y1 {
            let py = y as f32 + 0.5;
            if py < clip[1] || py >= clip[3] {
                continue;
            }
            for x in x0..x1 {
                let px = x as f32 + 0.5;
                if px < clip[0] || px >= clip[2] {
                    continue;
                }
                let tx = px - m[4];
                let ty = py - m[5];
                let lx = (tx * m[3] - ty * m[2]) / det;
                let ly = (-tx * m[1] + ty * m[0]) / det;
                let Some(color) = sample(lx, ly) else { continue };
                let at = y as usize * self.width as usize + x as usize;
                if let Some(pixel) = pixels.get_mut(at) {
                    composite(pixel, color);
                }
            }
        }
    }

    fn fill(&mut self, rect: [f32; 4], src: [u8; 4]) {
        self.paint(rect, |x, y| {
            (x >= rect[0] && x < rect[2] && y >= rect[1] && y < rect[3]).then_some(src)
        });
    }

    fn draw_text(
        &mut self,
        text: &[u16],
        format: &crate::dwrite::TextFormat,
        rect: [f32; 4],
        color: [u8; 4],
        options: u32,
    ) {
        let (raster, bounds) = format.rasterize(text, rect, color);
        let pixels = raster.pixels.as_chunks::<4>().0;
        let clip = (options & 0x2 != 0).then(|| rect.map(|edge| edge.ceil() as i32));
        self.paint(bounds, |x, y| {
            if let Some([left, top, right, bottom]) = clip {
                let (ix, iy) = (x.floor() as i32, y.floor() as i32);
                if ix < left || ix >= right || iy < top || iy >= bottom {
                    return None;
                }
            }
            let col = (x - bounds[0]).floor() as i32;
            let row = (y - bounds[1]).floor() as i32;
            if col < 0 || col >= raster.width || row < 0 || row >= raster.height {
                return None;
            }
            let pixel = pixels[row as usize * raster.width as usize + col as usize];
            (pixel[3] != 0).then_some(pixel)
        });
    }

    fn present(&mut self) {
        if self.dc != 0 && self.width > 0 && self.height > 0 {
            crate::stubs::blit_to_dc_at(
                self.dc,
                &self.surface,
                self.width,
                self.height,
                self.sub_x,
                self.sub_y,
            );
        }
    }
}

unsafe extern "win64" fn dcrt_fill_rectangle(
    this: *mut DcRenderTarget,
    rect: *const [f32; 4],
    brush: *mut c_void,
) {
    if rect.is_null() {
        return;
    }
    let target = unsafe { &mut *this };
    target.fill(unsafe { *rect }, brush_premult(brush));
}

unsafe extern "win64" fn dcrt_draw_bitmap(
    this: *mut DcRenderTarget,
    bitmap: *mut c_void,
    dst_rect: *const [f32; 4],
    opacity: f32,
    interpolation: u32,
    src_rect: *const [f32; 4],
) {
    if bitmap.is_null() {
        return;
    }
    let opacity = opacity.clamp(0.0, 1.0);
    if opacity <= 0.0 {
        return;
    }
    let target = unsafe { &mut *this };
    let bmp = unsafe { &*(bitmap.cast::<Bitmap>()) };
    if bmp.width == 0 || bmp.height == 0 || target.width <= 0 || target.height <= 0 {
        return;
    }

    let dip_to_px_x = bmp.dpi_x / 96.0;
    let dip_to_px_y = bmp.dpi_y / 96.0;
    let bmp_dip_w = bmp.width as f32 / dip_to_px_x;
    let bmp_dip_h = bmp.height as f32 / dip_to_px_y;

    let src_dip = if src_rect.is_null() {
        [0.0, 0.0, bmp_dip_w, bmp_dip_h]
    } else {
        unsafe { *src_rect }
    };
    let src_w_dip = src_dip[2] - src_dip[0];
    let src_h_dip = src_dip[3] - src_dip[1];
    if src_w_dip <= 0.0 || src_h_dip <= 0.0 {
        return;
    }

    let dst = if dst_rect.is_null() {
        [0.0, 0.0, src_w_dip, src_h_dip]
    } else {
        unsafe { *dst_rect }
    };
    let dst_w = dst[2] - dst[0];
    let dst_h = dst[3] - dst[1];
    if dst_w <= 0.0 || dst_h <= 0.0 {
        return;
    }

    let src_px = [
        src_dip[0] * dip_to_px_x,
        src_dip[1] * dip_to_px_y,
        src_dip[2] * dip_to_px_x,
        src_dip[3] * dip_to_px_y,
    ];
    let src_px_w = src_px[2] - src_px[0];
    let src_px_h = src_px[3] - src_px[1];
    let min_sx = (src_px[0].floor() as i32).clamp(0, bmp.width as i32 - 1);
    let max_sx = (src_px[2].ceil() as i32).saturating_sub(1).clamp(min_sx, bmp.width as i32 - 1);
    let min_sy = (src_px[1].floor() as i32).clamp(0, bmp.height as i32 - 1);
    let max_sy = (src_px[3].ceil() as i32).saturating_sub(1).clamp(min_sy, bmp.height as i32 - 1);

    let nearest = interpolation == D2D1_BITMAP_INTERPOLATION_MODE_NEAREST_NEIGHBOR;
    target.paint(dst, |lx, ly| {
        if lx < dst[0] || lx >= dst[2] || ly < dst[1] || ly >= dst[3] {
            return None;
        }
        let u = (lx - dst[0]) / dst_w;
        let v = (ly - dst[1]) / dst_h;
        let sx = src_px[0] + u * src_px_w;
        let sy = src_px[1] + v * src_px_h;

        let sampled = if nearest {
            let ix = (sx.floor() as i32).clamp(min_sx, max_sx);
            let iy = (sy.floor() as i32).clamp(min_sy, max_sy);
            bmp.texel(ix, iy)
        } else {
            let fx = sx - 0.5;
            let fy = sy - 0.5;
            let ix0 = fx.floor() as i32;
            let iy0 = fy.floor() as i32;
            let wx = fx - ix0 as f32;
            let wy = fy - iy0 as f32;
            let c00 = bmp.texel(ix0.clamp(min_sx, max_sx), iy0.clamp(min_sy, max_sy));
            let c10 = bmp.texel((ix0 + 1).clamp(min_sx, max_sx), iy0.clamp(min_sy, max_sy));
            let c01 = bmp.texel(ix0.clamp(min_sx, max_sx), (iy0 + 1).clamp(min_sy, max_sy));
            let c11 = bmp.texel(
                (ix0 + 1).clamp(min_sx, max_sx),
                (iy0 + 1).clamp(min_sy, max_sy),
            );
            let mut out = [0.0f32; 4];
            for c in 0..4 {
                let top = c00[c] + (c10[c] - c00[c]) * wx;
                let bot = c01[c] + (c11[c] - c01[c]) * wx;
                out[c] = top + (bot - top) * wy;
            }
            out
        };

        let pixel = sampled.map(|channel| (channel * opacity).round().clamp(0.0, 255.0) as u8);
        (pixel != [0; 4]).then_some(pixel)
    });
}

unsafe extern "win64" fn dcrt_draw_text(
    this: *mut DcRenderTarget,
    text: *const u16,
    text_length: u32,
    format: *mut c_void,
    layout_rect: *const [f32; 4],
    brush: *mut c_void,
    options: u32,
    _measuring_mode: u32,
) {
    if text.is_null() || format.is_null() || layout_rect.is_null() {
        return;
    }
    let target = unsafe { &mut *this };
    let format = unsafe { &*format.cast::<crate::dwrite::TextFormat>() };
    // SAFETY: the caller's string.
    let slice = unsafe { std::slice::from_raw_parts(text, text_length as usize) };
    target.draw_text(slice, format, unsafe { *layout_rect }, brush_premult(brush), options);
}

unsafe extern "win64" fn dcrt_draw_text_layout(
    this: *mut DcRenderTarget,
    origin: u64,
    layout: *mut c_void,
    brush: *mut c_void,
    options: u32,
) {
    // D2D1_POINT_2F origin travels packed in one register (x low, y high).
    let origin_x = f32::from_bits(origin as u32);
    let origin_y = f32::from_bits((origin >> 32) as u32);
    if layout.is_null() {
        return;
    }
    let target = unsafe { &mut *this };
    let layout = unsafe { &*layout.cast::<crate::dwrite::TextLayout>() };
    target.draw_text(
        &layout.text,
        &layout.base,
        [origin_x, origin_y, origin_x + layout.max_width, origin_y + layout.max_height],
        brush_premult(brush),
        options,
    );
}

unsafe extern "win64" fn dcrt_clear(this: *mut DcRenderTarget, color: *const [f32; 4]) {
    let target = unsafe { &mut *this };
    let src = if color.is_null() {
        [0, 0, 0, 0]
    } else {
        premult(unsafe { *color }, 1.0)
    };
    // Clear replaces the retained surface; it does not composite over it.
    for pixel in target.surface.as_chunks_mut::<4>().0 {
        *pixel = src;
    }
}

unsafe extern "win64" fn dcrt_begin_draw(this: *mut DcRenderTarget) {
    unsafe { &mut *this }.in_draw = true;
}

unsafe extern "win64" fn dcrt_end_draw(
    this: *mut DcRenderTarget,
    tag1: *mut u64,
    tag2: *mut u64,
) -> HRESULT {
    let target = unsafe { &mut *this };
    target.in_draw = false;
    target.present();
    if !tag1.is_null() {
        unsafe { *tag1 = 0 };
    }
    if !tag2.is_null() {
        unsafe { *tag2 = 0 };
    }
    S_OK
}

unsafe extern "win64" fn dcrt_flush(
    this: *mut DcRenderTarget,
    tag1: *mut u64,
    tag2: *mut u64,
) -> HRESULT {
    unsafe { &mut *this }.present();
    if !tag1.is_null() {
        unsafe { *tag1 = 0 };
    }
    if !tag2.is_null() {
        unsafe { *tag2 = 0 };
    }
    S_OK
}

fn unpack_bitmap_props(props: *const BitmapProperties) -> (u32, u32, f32, f32) {
    if props.is_null() {
        return (
            DXGI_FORMAT_B8G8R8A8_UNORM,
            D2D1_ALPHA_MODE_PREMULTIPLIED,
            96.0,
            96.0,
        );
    }
    let p = unsafe { *props };
    let dxgi_format = if p.dxgi_format == DXGI_FORMAT_UNKNOWN {
        DXGI_FORMAT_B8G8R8A8_UNORM
    } else {
        p.dxgi_format
    };
    let alpha_mode = if p.alpha_mode == D2D1_ALPHA_MODE_UNKNOWN {
        D2D1_ALPHA_MODE_PREMULTIPLIED
    } else {
        p.alpha_mode
    };
    let dpi_x = if p.dpi_x.is_finite() && p.dpi_x > 0.0 {
        p.dpi_x
    } else {
        96.0
    };
    let dpi_y = if p.dpi_y.is_finite() && p.dpi_y > 0.0 {
        p.dpi_y
    } else {
        96.0
    };
    (dxgi_format, alpha_mode, dpi_x, dpi_y)
}

unsafe extern "win64" fn dcrt_create_bitmap(
    this: *mut DcRenderTarget,
    size: u64,
    src_data: *const c_void,
    pitch: u32,
    props: *const BitmapProperties,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    unsafe { *out = std::ptr::null_mut() };
    let width = size as u32;
    let height = (size >> 32) as u32;
    if width == 0 || height == 0 || width > 16_384 || height > 16_384 {
        return E_INVALIDARG;
    }
    let (dxgi_format, alpha_mode, dpi_x, dpi_y) = unpack_bitmap_props(props);
    if !matches!(
        dxgi_format,
        DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8X8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM
    ) {
        return E_INVALIDARG;
    }
    let Some(byte_len) = (width as usize)
        .checked_mul(height as usize)
        .and_then(|v| v.checked_mul(4))
    else {
        return E_INVALIDARG;
    };
    let target = unsafe { &*this };
    let mut bmp = Box::new(Bitmap {
        vtbl: &BITMAP_VTBL,
        refs: AtomicU32::new(1),
        factory: target.factory.clone(),
        width,
        height,
        dpi_x,
        dpi_y,
        dxgi_format,
        alpha_mode,
        pbgra: vec![0u8; byte_len],
    });
    if !src_data.is_null() {
        let hr = unsafe { bmp.write_memory_rect([0, 0, width, height], src_data, pitch) };
        if hr < 0 {
            return hr;
        }
    }
    unsafe { *out = Box::into_raw(bmp).cast::<c_void>() };
    S_OK
}

unsafe extern "win64" fn dcrt_create_bitmap_from_wic(
    this: *mut DcRenderTarget,
    wic_bitmap: *mut c_void,
    props: *const BitmapProperties,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    unsafe { *out = std::ptr::null_mut() };
    let Some((width, height, mut pbgra)) = (unsafe { crate::wic::read_source_pbgra(wic_bitmap) })
    else {
        return E_INVALIDARG;
    };
    let (dxgi_format, alpha_mode, dpi_x, dpi_y) = unpack_bitmap_props(props);
    if alpha_mode == D2D1_ALPHA_MODE_IGNORE || dxgi_format == DXGI_FORMAT_B8G8R8X8_UNORM {
        for px in pbgra.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
    }
    let target = unsafe { &*this };
    let bmp = Box::new(Bitmap {
        vtbl: &BITMAP_VTBL,
        refs: AtomicU32::new(1),
        factory: target.factory.clone(),
        width,
        height,
        dpi_x,
        dpi_y,
        dxgi_format: DXGI_FORMAT_B8G8R8A8_UNORM,
        alpha_mode: if alpha_mode == D2D1_ALPHA_MODE_IGNORE {
            D2D1_ALPHA_MODE_IGNORE
        } else {
            D2D1_ALPHA_MODE_PREMULTIPLIED
        },
        pbgra,
    });
    unsafe { *out = Box::into_raw(bmp).cast::<c_void>() };
    S_OK
}

unsafe extern "win64" fn dcrt_set_transform(this: *mut DcRenderTarget, transform: *const c_void) {
    let target = unsafe { &mut *this };
    if transform.is_null() {
        target.transform = IDENTITY_TRANSFORM;
    } else {
        target.transform = unsafe { *(transform.cast::<[f32; 6]>()) };
    }
}

unsafe extern "win64" fn dcrt_get_transform(this: *mut DcRenderTarget, out: *mut c_void) {
    if !out.is_null() {
        let target = unsafe { &*this };
        unsafe { *(out.cast::<[f32; 6]>()) = target.transform };
    }
}

unsafe extern "win64" fn dcrt_noop_u32(_this: *mut DcRenderTarget, _value: u32) {}

unsafe extern "win64" fn dcrt_zero_u32(_this: *mut DcRenderTarget) -> u32 {
    0
}

unsafe extern "win64" fn dcrt_push_axis_aligned_clip(
    this: *mut DcRenderTarget,
    rect: *const [f32; 4],
    _mode: u32,
) {
    if rect.is_null() {
        return;
    }
    let target = unsafe { &mut *this };
    let transformed = transform_aabb(target.transform, unsafe { *rect });
    target.clip_stack.push(transformed);
}

unsafe extern "win64" fn dcrt_pop_axis_aligned_clip(this: *mut DcRenderTarget) {
    let target = unsafe { &mut *this };
    target.clip_stack.pop();
}

unsafe extern "win64" fn dcrt_get_dpi(_this: *mut DcRenderTarget, x: *mut f32, y: *mut f32) {
    unsafe { factory_get_dpi(std::ptr::null_mut(), x, y) };
}

unsafe extern "win64" fn dcrt_get_size(
    this: *mut DcRenderTarget,
    out: *mut [f32; 2],
) -> *mut [f32; 2] {
    if !out.is_null() {
        let target = unsafe { &*this };
        unsafe { *out = [target.width as f32, target.height as f32] };
    }
    out
}

unsafe extern "win64" fn dcrt_get_pixel_size(
    this: *mut DcRenderTarget,
    out: *mut [u32; 2],
) -> *mut [u32; 2] {
    if !out.is_null() {
        let target = unsafe { &*this };
        unsafe { *out = [target.width.max(0) as u32, target.height.max(0) as u32] };
    }
    out
}

unsafe extern "win64" fn dcrt_get_pixel_format(
    _this: *mut DcRenderTarget,
    out: *mut [u32; 2],
) -> *mut [u32; 2] {
    if !out.is_null() {
        // DXGI_FORMAT_B8G8R8A8_UNORM (87), D2D1_ALPHA_MODE_PREMULTIPLIED (1).
        unsafe { *out = [DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_PREMULTIPLIED] };
    }
    out
}

unsafe extern "win64" fn dcrt_max_bitmap(_this: *mut DcRenderTarget) -> u32 {
    16384
}

unsafe extern "win64" fn dcrt_is_supported(
    _this: *mut DcRenderTarget,
    _props: *const c_void,
) -> i32 {
    1
}

unsafe extern "win64" fn dcrt_bind_dc(
    this: *mut DcRenderTarget,
    dc: *mut c_void,
    subrect: *const [i32; 4],
) -> HRESULT {
    let target = unsafe { &mut *this };
    let Some((dib_w, dib_h)) = crate::stubs::dc_bitmap_size(dc as usize) else {
        return E_INVALIDARG;
    };
    let rect = if subrect.is_null() {
        [0, 0, dib_w, dib_h]
    } else {
        unsafe { *subrect }
    };
    let x = rect[0].max(0);
    let y = rect[1].max(0);
    let w = (rect[2] - rect[0]).min(dib_w - x).max(0);
    let h = (rect[3] - rect[1]).min(dib_h - y).max(0);
    if w == 0 || h == 0 {
        return E_INVALIDARG;
    }
    if target.width != w || target.height != h {
        target.surface = vec![0u8; (w * h * 4) as usize];
        target.width = w;
        target.height = h;
    }
    target.dc = dc as usize;
    target.sub_x = x;
    target.sub_y = y;
    S_OK
}

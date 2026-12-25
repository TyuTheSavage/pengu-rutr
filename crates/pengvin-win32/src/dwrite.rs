//! Minimal DirectWrite slice: factory, text formats/layouts, and software
//! text rasterization (embedded Inter SemiBold + JetBrains Mono Regular via
//! `ab_glyph`) for the Direct2D path in `crate::d2d1` and GDI `TextOutW` in
//! `crate::stubs`. Monospace families select JetBrains Mono; all other
//! families select Inter. CJK falls back to .notdef.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::AtomicU32;

use ab_glyph::{Font as _, FontRef, Glyph, PxScale, ScaleFont, point};

use crate::com::{
    E_INVALIDARG, E_NOINTERFACE, E_POINTER, Guid, HResult as HRESULT, Retained, S_OK, com_release,
    interface, query, stub_notimpl,
};

pub const IID_IDWRITE_FACTORY: Guid = Guid::from_fields(
    0xb859_ee5a,
    0xd838,
    0x4b5b,
    [0xa2, 0xe8, 0x1a, 0xdc, 0x7d, 0x93, 0xdb, 0x48],
);
pub const IID_IDWRITE_TEXT_FORMAT: Guid = Guid::from_fields(
    0x9c90_6818,
    0x31d7,
    0x4fd3,
    [0xa1, 0x51, 0x7c, 0x5e, 0x22, 0x5d, 0xb5, 0x5a],
);
pub const IID_IDWRITE_TEXT_LAYOUT: Guid = Guid::from_fields(
    0x5373_7037,
    0x6d14,
    0x410b,
    [0x9b, 0xfe, 0x0b, 0x18, 0x2b, 0xb7, 0x09, 0x61],
);

// Reuse the Inter SemiBold and JetBrains Mono fonts already shipped by pengvin-gui
// instead of duplicating the binaries.
static INTER_FONT_BYTES: &[u8] =
    include_bytes!("../../pengvin-gui/assets/fonts/inter/Inter-SemiBold.ttf");
static MONO_FONT_BYTES: &[u8] =
    include_bytes!("../../pengvin-gui/assets/fonts/jetbrains-mono/JetBrainsMono-Regular.ttf");

static INTER_FONT: OnceLock<FontRef<'static>> = OnceLock::new();
static MONO_FONT: OnceLock<FontRef<'static>> = OnceLock::new();

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u32)]
pub(crate) enum FontChoice {
    #[default]
    Inter = 0,
    Mono = 1,
}

fn font_for(choice: FontChoice) -> FontRef<'static> {
    match choice {
        FontChoice::Inter => INTER_FONT
            .get_or_init(|| {
                FontRef::try_from_slice(INTER_FONT_BYTES).expect("embedded Inter font parses")
            })
            .clone(),
        FontChoice::Mono => MONO_FONT
            .get_or_init(|| {
                FontRef::try_from_slice(MONO_FONT_BYTES)
                    .expect("embedded JetBrains Mono font parses")
            })
            .clone(),
    }
}

fn select_font_family(name: &str) -> FontChoice {
    let lower = name.trim().to_ascii_lowercase();
    if lower.contains("mono")
        || matches!(
            lower.as_str(),
            "consolas"
                | "courier"
                | "courier new"
                | "cascadia"
                | "cascadia code"
                | "jetbrains"
                | "menlo"
                | "monaco"
                | "fixedsys"
                | "terminal"
        )
        || lower.starts_with("consolas")
        || lower.starts_with("courier")
        || lower.starts_with("cascadia")
        || lower.starts_with("jetbrains")
    {
        FontChoice::Mono
    } else {
        FontChoice::Inter
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TextState {
    size_px: f32,
    align: u32,
    wrapping: u32,
    weight: u32,
    font: FontChoice,
}

pub(crate) struct Rasterized {
    pub pixels: Vec<u8>,
    pub width: i32,
    pub height: i32,
    #[allow(
        dead_code,
        reason = "baseline offset within the cell, read by tests and GDI text placement"
    )]
    pub ascent: f32,
}

fn blend_over(dst: &mut [u8], at: usize, src: [u8; 4], coverage: f32) {
    if coverage <= 0.0 || at + 4 > dst.len() {
        return;
    }
    let inv = 1.0 - coverage * (src[3] as f32 / 255.0);
    for channel in 0..4 {
        let value = src[channel] as f32 * coverage + dst[at + channel] as f32 * inv;
        dst[at + channel] = value.round().clamp(0.0, 255.0) as u8;
    }
}

/// Lay out one line by advances (no kerning) at `origin`, baseline y=0.
fn laid_out(text: &str, scale: PxScale, choice: FontChoice) -> (Vec<Glyph>, f32) {
    let font = font_for(choice);
    let scaled = font.as_scaled(scale);
    let mut pen_x = 0.0f32;
    let mut glyphs = Vec::with_capacity(text.len());
    for character in text.chars() {
        let id = font.glyph_id(character);
        glyphs.push(Glyph {
            id,
            scale,
            position: point(pen_x, 0.0),
        });
        pen_x += scaled.h_advance(id);
    }
    (glyphs, pen_x)
}

/// Rasterize one line into a fresh premultiplied BGRA cell whose top row is
/// `ascent` above the baseline. `brush_bgra` is premultiplied.
fn rasterize_with_font(
    text: &str,
    size_px: f32,
    brush_bgra: [u8; 4],
    choice: FontChoice,
) -> Rasterized {
    let font = font_for(choice);
    let scale = PxScale::from(size_px.max(1.0));
    let scaled = font.as_scaled(scale);
    let ascent = scaled.ascent();
    let descent = scaled.descent();
    // +1: a descender's last AA row can round past ascent - descent.
    let cell_h = (ascent - descent).ceil().max(1.0) as i32 + 1;
    let (glyphs, width_f) = laid_out(text, scale, choice);
    let width = width_f.ceil().max(0.0) as i32;
    let mut pixels = vec![0u8; (width.max(0) * cell_h.max(0) * 4) as usize];
    for glyph in glyphs {
        let Some(outline) = font.outline_glyph(glyph) else {
            continue;
        };
        let bounds = outline.px_bounds();
        outline.draw(|x, y, coverage| {
            let sx = bounds.min.x + x as f32;
            // px_bounds are y-down pixel coords from the baseline (min.y is
            // above it, negative), and the closure's y counts down from
            // min.y; the cell's row 0 is the ascent line.
            let sy = ascent + bounds.min.y + y as f32;
            let (px, py) = (sx.round() as i32, sy.round() as i32);
            if px < 0 || py < 0 || px >= width || py >= cell_h {
                return;
            }
            let at = (py as usize * width as usize + px as usize) * 4;
            blend_over(&mut pixels, at, brush_bgra, coverage);
        });
    }
    Rasterized {
        pixels,
        width,
        height: cell_h,
        ascent,
    }
}

/// Rasterize one line using the default proportional UI font (Inter).
pub(crate) fn rasterize(text: &str, size_px: f32, brush_bgra: [u8; 4]) -> Rasterized {
    rasterize_with_font(text, size_px, brush_bgra, FontChoice::Inter)
}

/// Advance width of one line at `size_px` using the selected font.
fn measure_with_font(text: &str, size_px: f32, choice: FontChoice) -> f32 {
    let scale = PxScale::from(size_px.max(1.0));
    laid_out(text, scale, choice).1
}

// --- COM objects -----------------------------------------------------------

#[repr(C)]
pub struct WriteFactory {
    pub(crate) vtbl: *const WriteFactoryVtbl,
    refs: AtomicU32,
}

interface! {
    WriteFactory: WriteFactoryVtbl = WRITE_FACTORY_VTBL [IID_IDWRITE_FACTORY] {
        GetSystemFontCollection() -> HRESULT = stub_notimpl;
        CreateCustomFontCollection() -> HRESULT = stub_notimpl;
        RegisterFontCollectionLoader() -> HRESULT = stub_notimpl;
        UnregisterFontCollectionLoader() -> HRESULT = stub_notimpl;
        CreateFontFileReference() -> HRESULT = stub_notimpl;
        CreateCustomFontFileReference() -> HRESULT = stub_notimpl;
        CreateFontFace() -> HRESULT = stub_notimpl;
        CreateRenderingParams() -> HRESULT = stub_notimpl;
        CreateMonitorRenderingParams() -> HRESULT = stub_notimpl;
        CreateCustomRenderingParams() -> HRESULT = stub_notimpl;
        RegisterFontFileLoader() -> HRESULT = stub_notimpl;
        UnregisterFontFileLoader() -> HRESULT = stub_notimpl;
        CreateTextFormat(*const u16, *const c_void, u32, u32, u32, f32, *const u16, *mut *mut c_void) -> HRESULT
            = create_text_format;
        CreateTypography() -> HRESULT = stub_notimpl;
        GetGdiInterop() -> HRESULT = stub_notimpl;
        CreateTextLayout(*const u16, u32, *mut c_void, f32, f32, *mut *mut c_void) -> HRESULT
            = create_text_layout;
        CreateGdiCompatibleTextLayout() -> HRESULT = stub_notimpl;
        CreateEllipsisTrimmingSign() -> HRESULT = stub_notimpl;
        CreateTextAnalyzer() -> HRESULT = stub_notimpl;
        CreateNumberSubstitution() -> HRESULT = stub_notimpl;
        CreateGlyphRunAnalysis() -> HRESULT = stub_notimpl;
    }
}

#[repr(C)]
pub struct TextFormat {
    pub(crate) vtbl: *const TextFormatVtbl,
    refs: AtomicU32,
    state: TextState,
}

interface! {
    TextFormat: TextFormatVtbl = TEXT_FORMAT_VTBL [IID_IDWRITE_TEXT_FORMAT] {
        SetTextAlignment(u32) -> HRESULT = format_set_alignment;
        SetParagraphAlignment(u32) -> HRESULT = format_noop_u32;
        SetWordWrapping(u32) -> HRESULT = format_set_wrapping;
        SetReadingDirection(u32) -> HRESULT = format_noop_u32;
        SetFlowDirection(u32) -> HRESULT = format_noop_u32;
        SetIncrementalTabStop(f32) -> HRESULT = format_noop_f32;
        SetTrimming() -> HRESULT = stub_notimpl;
        SetLineSpacing() -> HRESULT = stub_notimpl;
        GetTextAlignment() -> u32 = format_get_alignment;
        GetParagraphAlignment() -> u32 = format_zero_u32;
        GetWordWrapping() -> u32 = format_get_wrapping;
        GetReadingDirection() -> u32 = format_zero_u32;
        GetFlowDirection() -> u32 = format_zero_u32;
        GetIncrementalTabStop() -> f32 = format_zero_f32;
        GetTrimming() -> HRESULT = stub_notimpl;
        GetLineSpacing() -> HRESULT = stub_notimpl;
        GetFontCollection() -> HRESULT = stub_notimpl;
        GetFontFamilyNameLength() -> u32 = format_zero_u32;
        GetFontFamilyName() -> HRESULT = stub_notimpl;
        GetFontWeight() -> u32 = format_get_weight;
        GetFontStyle() -> u32 = format_zero_u32;
        GetFontStretch() -> u32 = format_normal;
        GetFontSize() -> f32 = format_get_size;
        GetLocaleNameLength() -> u32 = format_zero_u32;
        GetLocaleName() -> HRESULT = stub_notimpl;
    }
}

impl TextFormat {
    pub(crate) fn rasterize(
        &self,
        text: &[u16],
        rect: [f32; 4],
        color: [u8; 4],
    ) -> (Rasterized, [f32; 4]) {
        let text = String::from_utf16_lossy(text);
        let raster = rasterize_with_font(&text, self.state.size_px, color, self.state.font);
        let width = raster.width as f32;
        let height = raster.height as f32;
        let x = match self.state.align {
            1 => rect[2] - width,
            2 => rect[0] + (rect[2] - rect[0] - width) / 2.0,
            _ => rect[0],
        }
        .round();
        let y = rect[1].round();
        (raster, [x, y, x + width, y + height])
    }
}

unsafe extern "win64" fn format_set_alignment(this: *mut TextFormat, alignment: u32) -> HRESULT {
    unsafe { &mut *this }.state.align = alignment;
    S_OK
}

unsafe extern "win64" fn format_set_wrapping(this: *mut TextFormat, wrapping: u32) -> HRESULT {
    unsafe { &mut *this }.state.wrapping = wrapping;
    S_OK
}

unsafe extern "win64" fn format_noop_u32(_this: *mut TextFormat, _value: u32) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn format_noop_f32(_this: *mut TextFormat, _value: f32) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn format_get_alignment(this: *mut TextFormat) -> u32 {
    unsafe { (*this).state.align }
}

unsafe extern "win64" fn format_get_wrapping(this: *mut TextFormat) -> u32 {
    unsafe { (*this).state.wrapping }
}

unsafe extern "win64" fn format_get_size(this: *mut TextFormat) -> f32 {
    unsafe { (*this).state.size_px }
}

unsafe extern "win64" fn format_get_weight(this: *mut TextFormat) -> u32 {
    unsafe { (*this).state.weight }
}

unsafe extern "win64" fn format_zero_u32(_this: *mut TextFormat) -> u32 {
    0
}

unsafe extern "win64" fn format_zero_f32(_this: *mut TextFormat) -> f32 {
    0.0
}

unsafe extern "win64" fn format_normal(_this: *mut TextFormat) -> u32 {
    5 // DWRITE_FONT_STRETCH_NORMAL
}

#[repr(C)]
pub struct TextLayout {
    pub(crate) base: TextFormat,
    _format: Retained<TextFormat>,
    pub(crate) text: Vec<u16>,
    pub(crate) max_width: f32,
    pub(crate) max_height: f32,
}

interface! {
    @table TextLayout: TextLayoutVtbl = TEXT_LAYOUT_VTBL [IID_IDWRITE_TEXT_LAYOUT, IID_IDWRITE_TEXT_FORMAT] via base {
        base: TextFormatVtbl = TextFormatVtbl {
            QueryInterface: layout_qi,
            Release: format_release_layout,
            ..TEXT_FORMAT_VTBL
        },
    } {
        SetMaxWidth(f32) -> HRESULT = layout_set_max_width;
        SetMaxHeight(f32) -> HRESULT = layout_set_max_height;
        SetFontCollection() -> HRESULT = stub_notimpl;
        SetFontFamilyName() -> HRESULT = stub_notimpl;
        SetFontWeight() -> HRESULT = stub_notimpl;
        SetFontStyle() -> HRESULT = stub_notimpl;
        SetFontStretch() -> HRESULT = stub_notimpl;
        SetFontSize() -> HRESULT = stub_notimpl;
        SetUnderline() -> HRESULT = stub_notimpl;
        SetStrikethrough() -> HRESULT = stub_notimpl;
        SetDrawingEffect() -> HRESULT = stub_notimpl;
        SetInlineObject() -> HRESULT = stub_notimpl;
        SetTypography() -> HRESULT = stub_notimpl;
        SetLocaleName() -> HRESULT = stub_notimpl;
        GetMaxWidth() -> f32 = layout_get_max_width;
        GetMaxHeight() -> f32 = layout_get_max_height;
        GetFontCollection() -> HRESULT = stub_notimpl;
        GetFontFamilyNameLength(u32, *mut u32, *mut [u32; 2]) -> HRESULT = layout_zero_u32;
        GetFontFamilyName() -> HRESULT = stub_notimpl;
        GetFontWeight(u32, *mut u32, *mut [u32; 2]) -> HRESULT = layout_get_weight;
        GetFontStyle(u32, *mut u32, *mut [u32; 2]) -> HRESULT = layout_zero_u32;
        GetFontStretch(u32, *mut u32, *mut [u32; 2]) -> HRESULT = layout_normal;
        GetFontSize(u32, *mut f32, *mut [u32; 2]) -> HRESULT = layout_get_size;
        GetUnderline() -> HRESULT = stub_notimpl;
        GetStrikethrough() -> HRESULT = stub_notimpl;
        GetDrawingEffect() -> HRESULT = stub_notimpl;
        GetInlineObject() -> HRESULT = stub_notimpl;
        GetTypography() -> HRESULT = stub_notimpl;
        GetLocaleNameLength(u32, *mut u32, *mut [u32; 2]) -> HRESULT = layout_zero_u32;
        GetLocaleName() -> HRESULT = stub_notimpl;
        Draw(*mut c_void, *const c_void, f32, f32) -> HRESULT = layout_draw;
        GetLineMetrics() -> HRESULT = stub_notimpl;
        GetMetrics(*mut u8) -> HRESULT = layout_get_metrics;
        GetOverhangMetrics() -> HRESULT = stub_notimpl;
        GetClusterMetrics() -> HRESULT = stub_notimpl;
        DetermineMinWidth(*mut f32) -> HRESULT = layout_determine_min_width;
        HitTestPoint() -> HRESULT = stub_notimpl;
        HitTestTextPosition() -> HRESULT = stub_notimpl;
        HitTestTextRange() -> HRESULT = stub_notimpl;
    }
}

unsafe extern "win64" fn layout_qi(
    this: *mut TextFormat,
    riid: *const Guid,
    out: *mut *mut c_void,
) -> HRESULT {
    unsafe { query(this.cast::<TextLayout>(), riid, out) }
}

unsafe extern "win64" fn format_release_layout(this: *mut TextFormat) -> u32 {
    unsafe { com_release(this.cast::<TextLayout>()) }
}

unsafe extern "win64" fn layout_set_max_width(this: *mut TextLayout, value: f32) -> HRESULT {
    unsafe { &mut *this }.max_width = value;
    S_OK
}

unsafe extern "win64" fn layout_set_max_height(this: *mut TextLayout, value: f32) -> HRESULT {
    unsafe { &mut *this }.max_height = value;
    S_OK
}

unsafe extern "win64" fn layout_get_max_width(this: *mut TextLayout) -> f32 {
    unsafe { (*this).max_width }
}

unsafe extern "win64" fn layout_get_max_height(this: *mut TextLayout) -> f32 {
    unsafe { (*this).max_height }
}

unsafe fn write_text_range(this: *mut TextLayout, text_range: *mut [u32; 2]) {
    if !text_range.is_null() {
        let len = unsafe { (*this).text.len() as u32 };
        unsafe { text_range.write_unaligned([0, len]) };
    }
}

unsafe extern "win64" fn layout_get_weight(
    this: *mut TextLayout,
    _position: u32,
    out: *mut u32,
    text_range: *mut [u32; 2],
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    unsafe {
        *out = (*this).base.state.weight;
        write_text_range(this, text_range);
    }
    S_OK
}

unsafe extern "win64" fn layout_get_size(
    this: *mut TextLayout,
    _position: u32,
    out: *mut f32,
    text_range: *mut [u32; 2],
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    unsafe {
        *out = (*this).base.state.size_px;
        write_text_range(this, text_range);
    }
    S_OK
}

unsafe extern "win64" fn layout_draw(
    _this: *mut TextLayout,
    _context: *mut c_void,
    _renderer: *const c_void,
    _origin_x: f32,
    _origin_y: f32,
) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn layout_get_metrics(this: *mut TextLayout, out: *mut u8) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let layout = unsafe { &*this };
    let text = String::from_utf16_lossy(&layout.text);
    let state = layout.base.state;
    let width = measure_with_font(&text, state.size_px, state.font);
    let font = font_for(state.font);
    let scaled = font.as_scaled(PxScale::from(state.size_px.max(1.0)));
    let height = scaled.ascent() - scaled.descent();
    // SAFETY: DWRITE_TEXT_METRICS is 36 bytes at `out` (caller-guaranteed):
    // left(0), top(4), width(8), widthIncludingTrailingWhitespace(12), height(16),
    // layoutWidth(20), layoutHeight(24), maxBidiReorderingDepth(28), lineCount(32).
    unsafe {
        (out.cast::<f32>()).write_unaligned(0.0);
        (out.add(4).cast::<f32>()).write_unaligned(0.0);
        (out.add(8).cast::<f32>()).write_unaligned(width);
        (out.add(12).cast::<f32>()).write_unaligned(width);
        (out.add(16).cast::<f32>()).write_unaligned(height);
        (out.add(20).cast::<f32>()).write_unaligned(layout.max_width);
        (out.add(24).cast::<f32>()).write_unaligned(layout.max_height);
        (out.add(28).cast::<u32>()).write_unaligned(1);
        (out.add(32).cast::<u32>()).write_unaligned(1);
    }
    S_OK
}

unsafe extern "win64" fn layout_determine_min_width(
    this: *mut TextLayout,
    out: *mut f32,
) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let layout = unsafe { &*this };
    let text = String::from_utf16_lossy(&layout.text);
    let width = text
        .split_whitespace()
        .map(|word| measure_with_font(word, layout.base.state.size_px, layout.base.state.font))
        .fold(0.0f32, f32::max);
    unsafe { *out = width };
    S_OK
}

unsafe extern "win64" fn layout_zero_u32(
    this: *mut TextLayout,
    _position: u32,
    out: *mut u32,
    text_range: *mut [u32; 2],
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    unsafe {
        *out = 0;
        write_text_range(this, text_range);
    }
    S_OK
}

unsafe extern "win64" fn layout_normal(
    this: *mut TextLayout,
    _position: u32,
    out: *mut u32,
    text_range: *mut [u32; 2],
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    unsafe {
        *out = 5; // DWRITE_FONT_STRETCH_NORMAL
        write_text_range(this, text_range);
    }
    S_OK
}

unsafe extern "win64" fn create_text_format(
    _this: *mut WriteFactory,
    family: *const u16,
    _collection: *const c_void,
    weight: u32,
    _style: u32,
    _stretch: u32,
    size: f32,
    _locale: *const u16,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    let font = unsafe { crate::fs::wide_limited(family, 1024) }
        .map_or(FontChoice::Inter, |name| select_font_family(&name));
    let format = Box::new(TextFormat {
        vtbl: &TEXT_FORMAT_VTBL,
        refs: AtomicU32::new(1),
        state: TextState {
            size_px: size,
            align: 0,
            wrapping: 0,
            weight,
            font,
        },
    });
    unsafe { *out = Box::into_raw(format).cast::<c_void>() };
    S_OK
}

unsafe extern "win64" fn create_text_layout(
    _this: *mut WriteFactory,
    text: *const u16,
    text_len: u32,
    format: *mut c_void,
    max_width: f32,
    max_height: f32,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() || text.is_null() || format.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller's string and format object.
    let state = unsafe { (*format.cast::<TextFormat>()).state };
    let slice = unsafe { std::slice::from_raw_parts(text, text_len as usize) };
    let layout = Box::new(TextLayout {
        base: TextFormat {
            vtbl: (&raw const TEXT_LAYOUT_VTBL).cast(),
            refs: AtomicU32::new(1),
            state,
        },
        _format: unsafe { Retained::new(format.cast()) },
        text: slice.to_vec(),
        max_width,
        max_height,
    });
    unsafe { *out = Box::into_raw(layout).cast::<c_void>() };
    S_OK
}

/// # Safety
/// Standard `DWriteCreateFactory` contract.
pub unsafe extern "win64" fn DWriteCreateFactory(
    _factory_type: u32,
    riid: *const Guid,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() || riid.is_null() {
        return E_POINTER;
    }
    if unsafe { *riid } != IID_IDWRITE_FACTORY {
        return E_NOINTERFACE;
    }
    let factory = Box::new(WriteFactory {
        vtbl: &WRITE_FACTORY_VTBL,
        refs: AtomicU32::new(1),
    });
    unsafe { *out = Box::into_raw(factory).cast::<c_void>() };
    S_OK
}

pub fn resolve(dll: &str, name: &str) -> Option<usize> {
    if dll.eq_ignore_ascii_case("dwrite.dll") && name == "DWriteCreateFactory" {
        Some(DWriteCreateFactory as *const () as usize)
    } else {
        None
    }
}

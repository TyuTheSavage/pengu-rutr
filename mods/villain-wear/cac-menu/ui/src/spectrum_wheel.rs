//! Shared RGB/HSV spectrum colour wheel, live readout + recents bar, and shade-sorted title swatch deck
//! used by both the Hair ("Any colour") panel and the Fur zone colourway picker panel.

use cac_core::fur_palette::{oklab_dist2, PaletteTable, Swatch};

use crate::app::Key;
use crate::canvas::{Color, Rect};
use crate::gfx::{Align, Gfx};
use crate::text::Weight;
use crate::theme::*;

/// Hue ring segments (120 quads with slight angular overlap to avoid hairline cracks).
pub const HUE_SEGS: usize = 120;
/// Saturation x Brightness vertical gradient strips (`rrect_grad` top=hsv(h,s,1) -> bottom=black).
pub const SV_STRIPS: usize = 40;
/// Maximum number of recent colours shown as clickable dots.
pub const MAX_RECENTS: usize = 8;

const SWATCH_SIZE: f32 = 26.0;
const SWATCH_GAP: f32 = 5.0;
const SWATCH_STEP: f32 = SWATCH_SIZE + SWATCH_GAP;
const FAMILY_HEAD_H: f32 = 22.0;
const FAMILY_GAP: f32 = 8.0;
const CHIP_H: f32 = 24.0;
const CHIP_GAP: f32 = 4.0;
const FOOTER_H: f32 = 22.0;

pub fn rgb_color(rgb: [u8; 3]) -> Color {
    Color::rgb((rgb[0] as u32) << 16 | (rgb[1] as u32) << 8 | (rgb[2] as u32))
}

pub fn rgb_to_hex(rgb: [u8; 3]) -> String {
    format!("#{:02X}{:02X}{:02X}", rgb[0], rgb[1], rgb[2])
}

/// Standard sRGB HSV -> RGB conversion. `h` in degrees [0, 360), `s` and `v` in [0, 1].
pub fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [u8; 3] {
    let h = h.rem_euclid(360.0);
    let s = s.clamp(0.0, 1.0);
    let v = v.clamp(0.0, 1.0);
    let c = v * s;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let m = v - c;
    let (r1, g1, b1) = match (h / 60.0).floor() as i32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let b = |f: f32| ((f + m).clamp(0.0, 1.0) * 255.0).round() as u8;
    [b(r1), b(g1), b(b1)]
}

/// Standard sRGB RGB -> HSV conversion, preserving `fallback_h` when saturation is 0.
pub fn rgb_to_hsv(rgb: [u8; 3], fallback_h: f32) -> (f32, f32, f32) {
    let (r, g, b) = (rgb[0] as f32 / 255.0, rgb[1] as f32 / 255.0, rgb[2] as f32 / 255.0);
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let d = max - min;
    let v = max;
    let s = if max > 1e-6 { d / max } else { 0.0 };
    let h = if d < 1e-6 {
        fallback_h.rem_euclid(360.0)
    } else if (max - r).abs() < 1e-6 {
        60.0 * (((g - b) / d).rem_euclid(6.0))
    } else if (max - g).abs() < 1e-6 {
        60.0 * ((b - r) / d + 2.0)
    } else {
        60.0 * ((r - g) / d + 4.0)
    };
    (h.rem_euclid(360.0), s, v)
}

/// Angle in degrees [0, 360) for a vector from the wheel centre: 0 at top, clockwise.
pub fn hue_at(dx: f32, dy: f32) -> f32 {
    dx.atan2(-dy).to_degrees().rem_euclid(360.0)
}

pub fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        None => String::new(),
        Some(c) => c.to_uppercase().collect::<String>() + chars.as_str(),
    }
}

/// Representative swatch dot colour for a family chip.
pub fn family_dot_rgb(family: &str) -> [u8; 3] {
    match family {
        "black" => [0x1C, 0x1D, 0x20],
        "grey" => [0x88, 0x8D, 0x96],
        "white" => [0xED, 0xED, 0xEF],
        "brown" => [0x7E, 0x4E, 0x2D],
        "red" => [0xD6, 0x38, 0x38],
        "copper" => [0xD9, 0x6B, 0x27],
        "golden" => [0xE3, 0xB8, 0x38],
        "green" => [0x43, 0xA0, 0x55],
        "teal" => [0x2A, 0x9D, 0x8F],
        "blue" => [0x3B, 0x74, 0xD6],
        "purple" => [0x8A, 0x56, 0xC8],
        "pink" => [0xDB, 0x64, 0xA2],
        _ => [0x9A, 0xA2, 0xAE],
    }
}

/// Geometry of one HSV spectrum wheel (outer hue ring + inscribed S/V square).
/// The right stick at full tilt moves strength / brightness this share of their range a second (owner 12-12: sticks on
/// the wheel).
pub const STICK_RATE: f32 = 0.6;
/// The left stick picks a hue once tilted this far (a resting stick keeps the hue).
pub const STICK_HUE_TILT: f32 = 0.5;

/// The hue the left stick points at on the ring (`WheelGeo::ring_pos`: 0 at the top, clockwise), when tilted enough.
/// The stick's y is up positive.
pub fn stick_hue((x, y): (f32, f32)) -> Option<f32> {
    ((x * x + y * y).sqrt() >= STICK_HUE_TILT).then(|| x.atan2(y).to_degrees().rem_euclid(360.0))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WheelPart {
    Ring,
    Square,
}

#[derive(Clone, Copy, Debug)]
pub struct WheelGeo {
    pub cx: f32,
    pub cy: f32,
    pub r: f32,
    pub ring_w: f32,
    pub square: Rect,
}

impl WheelGeo {
    pub fn new(cx: f32, cy: f32, r: f32, ring_w: f32) -> Self {
        let inner = (r - ring_w - 6.0).max(20.0);
        let side = (inner * std::f32::consts::SQRT_2).max(36.0);
        let square = Rect::new(cx - side / 2.0, cy - side / 2.0, side, side);
        WheelGeo { cx, cy, r, ring_w, square }
    }

    pub fn ring_hue(&self, px: f32, py: f32, slack: f32) -> Option<f32> {
        ring_hue(self, px, py, slack)
    }

    pub fn part_at(&self, px: f32, py: f32, slack: f32) -> Option<WheelPart> {
        if self.ring_hue(px, py, slack).is_some() {
            Some(WheelPart::Ring)
        } else if self.square.contains(px, py) {
            Some(WheelPart::Square)
        } else {
            None
        }
    }

    pub fn square_sv(&self, px: f32, py: f32) -> (f32, f32) {
        square_sv(self.square, px, py)
    }

    pub fn ring_pos(&self, hue_deg: f32) -> (f32, f32) {
        let a = hue_deg.to_radians();
        let rm = self.r - self.ring_w / 2.0;
        (self.cx + a.sin() * rm, self.cy - a.cos() * rm)
    }

    pub fn square_pos(&self, s: f32, v: f32) -> (f32, f32) {
        (self.square.x + s.clamp(0.0, 1.0) * self.square.w, self.square.y + (1.0 - v.clamp(0.0, 1.0)) * self.square.h)
    }
}

pub struct GridSpec {
    pub split: f32,
    pub lw: (f32, f32),
    pub r: (f32, f32),
    pub gap: f32,
    pub chip: (f32, f32),
    pub head: f32,
}

pub struct PresetGrid {
    pub wheel: WheelGeo,
    pub x: f32,
    pub w: f32,
    pub top: f32,
    pub swatches: Vec<Rect>,
}

pub fn preset_grid(x: f32, w: f32, top_y: f32, n: usize, s: &GridSpec) -> PresetGrid {
    let (wheel, gx, gw, gy) = if w >= s.split {
        let lw = (w * s.lw.0).clamp(180.0, s.lw.1);
        let r = (lw * 0.5 - 6.0).clamp(s.r.0, s.r.1);
        (WheelGeo::new(x + lw * 0.5, top_y + r + 4.0, r, 20.0), x + lw + 18.0, (w - lw - 18.0).max(180.0), top_y)
    } else {
        let r = ((w * 0.42).min(96.0)).max(68.0);
        (WheelGeo::new(x + w * 0.5, top_y + r + 2.0, r, 20.0), x, w, top_y + r * 2.0 + 16.0)
    };
    let top = gy + s.head;
    let chip_w = ((gw - s.gap * 4.0) / 5.0).max(s.chip.1);
    let swatches = (0..n).map(|i| Rect::new(gx + (i % 5) as f32 * (chip_w + s.gap), top + (i / 5) as f32 * (s.chip.0 + s.gap), chip_w, s.chip.0)).collect();
    PresetGrid { wheel, x: gx, w: gw, top, swatches }
}

/// Hue in degrees [0, 360) if `(px, py)` lies on the hue ring (with `slack`), else None.
pub fn ring_hue(w: &WheelGeo, px: f32, py: f32, slack: f32) -> Option<f32> {
    let (dx, dy) = (px - w.cx, py - w.cy);
    let d = (dx * dx + dy * dy).sqrt();
    (d >= w.r - w.ring_w - slack && d <= w.r + slack).then(|| hue_at(dx, dy))
}

/// Saturation [0, 1] (left to right) and brightness [0, 1] (bottom to top) inside `sq`.
pub fn square_sv(sq: Rect, px: f32, py: f32) -> (f32, f32) {
    let s = ((px - sq.x) / sq.w).clamp(0.0, 1.0);
    let v = 1.0 - ((py - sq.y) / sq.h).clamp(0.0, 1.0);
    (s, v)
}

/// Draws a smooth 120-segment hue ring, 40-strip `rrect_grad` S/V square, and double-ring cursors.
pub fn draw_wheel(g: &mut Gfx, w: WheelGeo, h: f32, s: f32, v: f32, live: bool, show_cursor: bool, pad_focus: bool) {
    let dim = |c: Color| if live { c } else { c.faded(0.35) };
    let (ro, ri) = (w.r, w.r - w.ring_w);
    // Subtle dark backing disc behind wheel for contrast
    g.circle(w.cx, w.cy, ro + 2.0, GRAPHITE.faded(0.6));
    // 120-segment anti-aliased hue ring with slight angular overlap so no hairline cracks appear
    for i in 0..HUE_SEGS {
        let a0 = (i as f32 / HUE_SEGS as f32 * 360.0 - 0.45).to_radians();
        let a1 = ((i + 1) as f32 / HUE_SEGS as f32 * 360.0 + 0.45).to_radians();
        let pt = |a: f32, rad: f32| (w.cx + a.sin() * rad, w.cy - a.cos() * rad);
        let hue = (i as f32 + 0.5) / HUE_SEGS as f32 * 360.0;
        g.poly(&[pt(a0, ri), pt(a0, ro), pt(a1, ro), pt(a1, ri)], dim(rgb_color(hsv_to_rgb(hue, 1.0, 1.0))));
    }
    g.ring(w.cx, w.cy, ro, 1.0, Color::rgba(0xFFFFFF, 35));
    g.ring(w.cx, w.cy, ri, 1.0, Color::rgba(0x000000, 90));

    // Smooth Saturation x Brightness square via 40 vertical `rrect_grad` strips
    let sq = w.square;
    let sw = sq.w / SV_STRIPS as f32;
    let bot = dim(Color::rgb(0x000000));
    for i in 0..SV_STRIPS {
        let sat = i as f32 / (SV_STRIPS - 1) as f32;
        let top = dim(rgb_color(hsv_to_rgb(h, sat, 1.0)));
        let x = sq.x + i as f32 * sw;
        let width = sw + if i + 1 < SV_STRIPS { 0.6 } else { 0.0 };
        g.rrect_grad(Rect::new(x, sq.y, width, sq.h), 0.0, top, bot);
    }
    g.stroke(sq, 2.0, 1.0, Color::rgba(0xFFFFFF, 75));

    // High-contrast double-ring cursors (dark outer + ivory inner)
    if live && show_cursor {
        let (rx, ry) = w.ring_pos(h);
        let r_rad = (w.ring_w / 2.0 - 2.0).max(5.0);
        g.ring(rx, ry, r_rad + 1.0, 3.2, GRAPHITE);
        g.ring(rx, ry, r_rad, 2.0, IVORY);

        let (mx, my) = w.square_pos(s, v);
        g.ring(mx, my, 7.5, 3.2, GRAPHITE);
        g.ring(mx, my, 6.2, 2.0, IVORY);
    }
    if pad_focus {
        g.ring(w.cx, w.cy, ro + 4.5, 3.0, CHAMPAGNE_HI);
    }
}

/// Draws a single rounded swatch tile with a crisp 1 px contrast hairline (so pure blacks and pure whites stay
/// clearly separated from the dark background), plus hover, selection, and pad focus rings.
pub fn draw_swatch_chip(g: &mut Gfx, r: Rect, rgb: [u8; 3], selected: bool, hovered: bool, focused: bool, live: bool) {
    let c = if live { rgb_color(rgb) } else { rgb_color(rgb).faded(0.38) };
    g.rrect(r, 5.0, c);
    let luma = 0.299 * rgb[0] as f32 + 0.587 * rgb[1] as f32 + 0.114 * rgb[2] as f32;
    let hairline = if luma < 90.0 {
        Color::rgba(0xFFFFFF, 105)
    } else if luma > 180.0 {
        Color::rgba(0x000000, 130)
    } else {
        Color::rgba(0xFFFFFF, 60)
    };
    g.stroke(r, 5.0, 1.0, if live { hairline } else { hairline.faded(0.5) });
    if selected {
        g.stroke(r.inset(-1.8), 6.8, 2.4, if live { CHAMPAGNE } else { MIST_DIM });
    } else if hovered {
        g.stroke(r.inset(-1.2), 6.2, 1.8, MIST);
    }
    if focused {
        g.stroke(r.inset(-3.2), 8.2, 2.5, CHAMPAGNE_HI);
    }
}

/// Draws a split `Picked | Snapped` preview bar (used by Fur when the wheel snaps free RGB to a palette row).
pub fn draw_split_preview(g: &mut Gfx, r: Rect, picked: [u8; 3], snapped: [u8; 3], live: bool) {
    let dim = |c: Color| if live { c } else { c.faded(0.38) };
    let half = (r.w - 2.0) / 2.0;
    let left = Rect::new(r.x, r.y, half, r.h);
    let right = Rect::new(r.x + half + 2.0, r.y, r.w - half - 2.0, r.h);
    g.rrect(left, 5.0, dim(rgb_color(picked)));
    g.rrect(right, 5.0, dim(rgb_color(snapped)));
    g.stroke(r, 5.0, 1.0, Color::rgba(0xFFFFFF, 75));
    let label_col = |c: [u8; 3]| {
        if 0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32 > 145.0 {
            GRAPHITE
        } else {
            IVORY
        }
    };
    g.text_in("Picked", left, T_CAPTION - 3.0, Weight::Semibold, label_col(picked), Align::Center);
    g.text_in("Snapped", right, T_CAPTION - 3.0, Weight::Semibold, label_col(snapped), Align::Center);
}

/// Up to 8 recently picked RGB colours (deduplicated, newest first).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Recents {
    items: Vec<[u8; 3]>,
}

impl Recents {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, rgb: [u8; 3]) {
        if let Some(pos) = self.items.iter().position(|&c| c == rgb) {
            self.items.remove(pos);
        }
        self.items.insert(0, rgb);
        self.items.truncate(MAX_RECENTS);
    }

    pub fn items(&self) -> &[[u8; 3]] {
        &self.items
    }
}

/// Layout for the live colour readout (active tile + `#RRGGBB` + `R G B` + label) and up to 8 Recent dots.
pub struct ReadoutGeo {
    pub box_rect: Rect,
    pub tile: Rect,
    pub hex_rect: Rect,
    pub desc_rect: Rect,
    pub recents_label: Rect,
    pub recent_dots: Vec<Rect>,
}

impl ReadoutGeo {
    pub fn layout(area: Rect, recent_count: usize) -> Self {
        let pad = 8.0;
        let tile_s = 38.0;
        let tile = Rect::new(area.x + pad, area.y + pad, tile_s, tile_s);
        let tx = tile.right() + 10.0;
        let tw = (area.right() - pad - tx).max(60.0);
        let hex_rect = Rect::new(tx, tile.y, tw, 19.0);
        let desc_rect = Rect::new(tx, tile.y + 20.0, tw, 18.0);
        let ry = tile.bottom() + 7.0;
        let dot_d = 18.0;
        let recents_label = Rect::new(area.x + pad, ry, 48.0, dot_d);
        let mut recent_dots = Vec::with_capacity(recent_count.min(MAX_RECENTS));
        let start_x = recents_label.right() + 4.0;
        for i in 0..recent_count.min(MAX_RECENTS) {
            let x = start_x + i as f32 * (dot_d + 5.0);
            if x + dot_d <= area.right() - pad + 1.0 {
                recent_dots.push(Rect::new(x, ry, dot_d, dot_d));
            }
        }
        ReadoutGeo { box_rect: area, tile, hex_rect, desc_rect, recents_label, recent_dots }
    }

    pub fn hit_recent(&self, x: f32, y: f32) -> Option<usize> {
        self.recent_dots.iter().position(|r| r.inset(-2.0).contains(x, y))
    }
}

/// Draws the live readout card (rounded tile + `#RRGGBB  R G B` + descriptive name + clickable Recent dots).
pub fn draw_readout(
    g: &mut Gfx,
    area: Rect,
    rgb: [u8; 3],
    desc: &str,
    recents: &Recents,
    hover_recent: Option<usize>,
    live: bool,
) {
    let dim = |c: Color| if live { c } else { c.faded(0.38) };
    let geo = ReadoutGeo::layout(area, recents.items().len());
    g.rrect(geo.box_rect, 8.0, STEEL.faded(0.35));
    g.stroke(geo.box_rect, 8.0, 1.0, STEEL_HI.faded(0.55));
    g.rrect(geo.tile, 7.0, dim(rgb_color(rgb)));
    g.stroke(geo.tile, 7.0, 1.2, Color::rgba(0xFFFFFF, 70));
    let hex = format!("{}   {} {} {}", rgb_to_hex(rgb), rgb[0], rgb[1], rgb[2]);
    g.text_in(&hex, geo.hex_rect, T_CAPTION - 1.0, Weight::Semibold, if live { IVORY } else { MIST_DIM }, Align::Left);
    g.text_in(desc, geo.desc_rect, T_CAPTION - 2.0, Weight::Regular, MIST_DIM, Align::Left);
    let empty = Rect::new(geo.recents_label.right() + 4.0, geo.recents_label.y, (area.right() - geo.recents_label.right() - 12.0).max(40.0), geo.recents_label.h);
    draw_recents(g, geo.recents_label, empty, &geo.recent_dots, recents, hover_recent, live);
}

pub fn draw_recents(g: &mut Gfx, label: Rect, empty: Rect, dots: &[Rect], recents: &Recents, hover: Option<usize>, live: bool) {
    let dim = |c: Color| if live { c } else { c.faded(0.38) };
    g.text_in("Recent", label, T_CAPTION - 3.0, Weight::Regular, MIST_DIM, Align::Left);
    if recents.items().is_empty() {
        g.text_in("none yet", empty, T_CAPTION - 3.0, Weight::Regular, MIST_DIM.faded(0.7), Align::Left);
        return;
    }
    for (i, r) in dots.iter().enumerate() {
        let c = recents.items()[i];
        let (cx, cy, rad) = (r.x + r.w / 2.0, r.y + r.h / 2.0, r.w / 2.0);
        g.circle(cx, cy, rad, dim(rgb_color(c)));
        if hover == Some(i) {
            g.ring(cx, cy, rad + 1.5, 2.0, CHAMPAGNE_HI);
        } else {
            g.ring(cx, cy, rad, 1.0, Color::rgba(0xFFFFFF, 65));
        }
    }
}

/// Value returned when the user clicks a swatch in `SwatchDeck`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SwatchPick {
    /// Palette hash (record +0x1c) of the picked row: a deck can mix palettes (`PaletteTable::deck`).
    pub palette: u32,
    pub row: u8,
    pub mid: [u8; 3],
    pub label: String,
}

/// Reusable family-filterable, shade-sorted, scrollable title swatch deck.
#[derive(Clone, Debug, Default)]
pub struct SwatchDeck {
    /// None = All families, Some(family) = single family filter.
    pub filter: Option<String>,
    /// Vertical scroll offset inside the swatch viewport (design units).
    pub scroll: f32,
    /// Hovered filter chip: `Some(None)` = All, `Some(Some(fam_idx))` = family chip.
    pub hover_chip: Option<Option<usize>>,
    /// Hovered swatch index in the currently visible list.
    pub hover_swatch: Option<usize>,
}

struct DeckEntry<'a> {
    index: usize,
    swatch: &'a Swatch,
    rect: Rect,
}

struct DeckLayout<'a> {
    all_chip: Rect,
    fam_chips: Vec<(usize, String, [u8; 3], Rect)>,
    grid_view: Rect,
    scrollbar: Rect,
    footer: Rect,
    headers: Vec<(String, usize, Rect)>,
    entries: Vec<DeckEntry<'a>>,
    content_h: f32,
}

impl SwatchDeck {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.filter = None;
        self.scroll = 0.0;
        self.hover_chip = None;
        self.hover_swatch = None;
    }

    fn layout<'a>(&self, area: Rect, groups: &[(String, Vec<&'a Swatch>)]) -> DeckLayout<'a> {
        let mut x = area.x;
        let mut y = area.y;
        let all_w = 38.0;
        let all_chip = Rect::new(x, y, all_w, CHIP_H);
        x += all_w + CHIP_GAP;

        let chip_w = 24.0;
        let mut fam_chips = Vec::with_capacity(groups.len());
        for (i, (fam, swatches)) in groups.iter().enumerate() {
            if swatches.is_empty() {
                continue;
            }
            if x + chip_w > area.right() + 0.5 && x > area.x + 1.0 {
                x = area.x;
                y += CHIP_H + CHIP_GAP;
            }
            // Use the middle swatch of the family or the fallback family colour for the chip dot
            let dot = swatches
                .get(swatches.len() / 2)
                .map(|s| s.mid)
                .unwrap_or_else(|| family_dot_rgb(fam));
            fam_chips.push((i, fam.clone(), dot, Rect::new(x, y, chip_w, CHIP_H)));
            x += chip_w + CHIP_GAP;
        }
        let chips_bottom = y + CHIP_H;
        let gv_y = chips_bottom + 8.0;
        let footer = Rect::new(area.x, area.bottom() - FOOTER_H, area.w, FOOTER_H);
        let gv_h = (footer.y - 4.0 - gv_y).max(60.0);
        let grid_view = Rect::new(area.x, gv_y, (area.w - 12.0).max(80.0), gv_h);
        let scrollbar = Rect::new(grid_view.right() + 6.0, gv_y, 5.0, gv_h);

        let cols = (((grid_view.w + SWATCH_GAP) / SWATCH_STEP).floor() as usize).max(1);
        let mut headers = Vec::new();
        let mut entries = Vec::new();
        let mut sy = grid_view.y;
        let mut index = 0usize;
        for (fam, swatches) in groups {
            if swatches.is_empty() {
                continue;
            }
            if let Some(ref flt) = self.filter {
                if flt != fam {
                    continue;
                }
            }
            headers.push((fam.clone(), swatches.len(), Rect::new(grid_view.x, sy, grid_view.w, FAMILY_HEAD_H)));
            sy += FAMILY_HEAD_H;
            let rows = swatches.len().div_ceil(cols);
            for (k, sw) in swatches.iter().enumerate() {
                let (r, c) = (k / cols, k % cols);
                let rect = Rect::new(grid_view.x + c as f32 * SWATCH_STEP, sy + r as f32 * SWATCH_STEP, SWATCH_SIZE, SWATCH_SIZE);
                entries.push(DeckEntry { index, swatch: *sw, rect });
                index += 1;
            }
            sy += rows as f32 * SWATCH_STEP + FAMILY_GAP;
        }
        let content_h = (sy - grid_view.y - FAMILY_GAP).max(0.0);
        DeckLayout { all_chip, fam_chips, grid_view, scrollbar, footer, headers, entries, content_h }
    }

    pub fn visible_count(&self, area: Rect, groups: &[(String, Vec<&Swatch>)]) -> usize {
        self.layout(area, groups).entries.len()
    }

    pub fn entry_at<'a>(&self, area: Rect, groups: &[(String, Vec<&'a Swatch>)], idx: usize) -> Option<&'a Swatch> {
        let dl = self.layout(area, groups);
        dl.entries.get(idx).map(|e| e.swatch)
    }

    /// Index of palette `palette`'s row `row` in the visible list (rows repeat across palettes, so both are needed).
    pub fn index_of_row(&self, area: Rect, groups: &[(String, Vec<&Swatch>)], palette: u32, row: u8) -> Option<usize> {
        let dl = self.layout(area, groups);
        dl.entries.iter().position(|e| e.swatch.palette == palette && e.swatch.row == row)
    }

    /// Resolves `(palette, row)` to its visible index and kept `(palette, row)` in `groups`: exact match when kept,
    /// or the canonical kept deck swatch via `palettes` when deduped out by `DECK_DEDUP_DELTA`.
    pub fn resolve_row(
        &self,
        area: Rect,
        groups: &[(String, Vec<&Swatch>)],
        palettes: &PaletteTable,
        palette: u32,
        row: u8,
    ) -> Option<(usize, u32, u8)> {
        let dl = self.layout(area, groups);
        if let Some(i) = dl.entries.iter().position(|e| e.swatch.palette == palette && e.swatch.row == row) {
            return Some((i, palette, row));
        }
        let kept = palettes.deck_swatch_in(groups, palette, row)?;
        dl.entries
            .iter()
            .position(|e| e.swatch.palette == kept.palette && e.swatch.row == kept.row)
            .map(|i| (i, kept.palette, kept.row))
    }

    /// Nearest visible swatch to `rgb` in perceptual OKLab distance (matches `DECK_DEDUP_DELTA`).
    pub fn nearest_swatch(&self, area: Rect, groups: &[(String, Vec<&Swatch>)], rgb: [u8; 3]) -> Option<(usize, u32, u8)> {
        let dl = self.layout(area, groups);
        dl.entries
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| oklab_dist2(a.swatch.mid, rgb).total_cmp(&oklab_dist2(b.swatch.mid, rgb)))
            .map(|(i, e)| (i, e.swatch.palette, e.swatch.row))
    }

    pub fn scroll_into_view(&mut self, area: Rect, groups: &[(String, Vec<&Swatch>)], idx: usize) {
        let dl = self.layout(area, groups);
        let Some(e) = dl.entries.get(idx) else { return };
        let top = e.rect.y - dl.grid_view.y;
        let bot = e.rect.bottom() - dl.grid_view.y;
        if top < self.scroll {
            self.scroll = top;
        } else if bot > self.scroll + dl.grid_view.h {
            self.scroll = bot - dl.grid_view.h;
        }
        let max = (dl.content_h - dl.grid_view.h).max(0.0);
        self.scroll = self.scroll.clamp(0.0, max);
    }

    /// Moves focus inside the swatch grid by Left / Right / Up / Down. Returns `None` when Up leaves the top row.
    pub fn move_focus(&mut self, area: Rect, groups: &[(String, Vec<&Swatch>)], idx: usize, dir: Key) -> Option<usize> {
        let dl = self.layout(area, groups);
        let n = dl.entries.len();
        if n == 0 {
            return None;
        }
        let cur_idx = idx.min(n - 1);
        let next = match dir {
            Key::Left => Some(cur_idx.saturating_sub(1)),
            Key::Right => Some((cur_idx + 1).min(n - 1)),
            Key::Up | Key::Down => {
                let cells = crate::nav::Spots(dl.entries.iter().map(|e| (e.index, e.rect)).collect());
                match cells.row(dl.entries[cur_idx].index, dir == Key::Down) {
                    None if dir == Key::Up => return None,
                    found => Some(found.unwrap_or(cur_idx)),
                }
            }
            _ => Some(cur_idx),
        };
        if let Some(ni) = next {
            self.scroll_into_view(area, groups, ni);
        }
        next
    }

    /// Mouse update inside `area`. Returns `(consumed, picked_swatch)`.
    pub fn update(
        &mut self,
        area: Rect,
        groups: &[(String, Vec<&Swatch>)],
        mouse: Option<(f32, f32)>,
        click: bool,
        wheel: f32,
    ) -> (bool, Option<SwatchPick>) {
        let dl = self.layout(area, groups);
        let max_scroll = (dl.content_h - dl.grid_view.h).max(0.0);
        self.scroll = self.scroll.clamp(0.0, max_scroll);

        let Some((x, y)) = mouse else {
            self.hover_chip = None;
            self.hover_swatch = None;
            return (false, None);
        };

        self.hover_chip = if dl.all_chip.contains(x, y) {
            Some(None)
        } else {
            dl.fam_chips.iter().find(|(_, _, _, r)| r.contains(x, y)).map(|(i, _, _, _)| Some(*i))
        };

        self.hover_swatch = if dl.grid_view.contains(x, y) {
            let sy = y + self.scroll;
            dl.entries.iter().find(|e| e.rect.contains(x, sy)).map(|e| e.index)
        } else {
            None
        };

        if click {
            if let Some(chip) = self.hover_chip {
                match chip {
                    None => {
                        self.filter = None;
                        self.scroll = 0.0;
                    }
                    Some(fam_idx) => {
                        if let Some((fam, _)) = groups.get(fam_idx) {
                            if self.filter.as_deref() == Some(fam.as_str()) {
                                self.filter = None;
                            } else {
                                self.filter = Some(fam.clone());
                            }
                            self.scroll = 0.0;
                        }
                    }
                }
                return (true, None);
            }
            if let Some(idx) = self.hover_swatch {
                if let Some(e) = dl.entries.get(idx) {
                    return (true, Some(SwatchPick { palette: e.swatch.palette, row: e.swatch.row, mid: e.swatch.mid, label: e.swatch.label.clone() }));
                }
            }
        }

        if wheel != 0.0 && dl.grid_view.contains(x, y) {
            self.scroll = (self.scroll + wheel * 72.0).clamp(0.0, max_scroll);
            return (true, None);
        }

        (area.contains(x, y), None)
    }

    pub fn draw(
        &self,
        g: &mut Gfx,
        area: Rect,
        groups: &[(String, Vec<&Swatch>)],
        active: Option<(u32, u8)>,
        focus_swatch: Option<usize>,
        live: bool,
        outer_clip: Rect,
    ) {
        let dl = self.layout(area, groups);
        let dim = |c: Color| if live { c } else { c.faded(0.38) };

        // "All" filter chip
        let all_on = self.filter.is_none();
        let all_hov = self.hover_chip == Some(None);
        g.rrect(dl.all_chip, 11.0, if all_on { CHAMPAGNE.faded(0.22) } else if all_hov { STEEL_HI } else { STEEL.faded(0.55) });
        if all_on {
            g.stroke(dl.all_chip, 11.0, 1.4, CHAMPAGNE.faded(0.8));
        }
        g.text_in("All", dl.all_chip, T_CAPTION - 2.0, Weight::Semibold, if all_on { IVORY } else { MIST }, Align::Center);

        // Per-family colour-dot filter chips
        for (i, fam, dot, r) in &dl.fam_chips {
            let on = self.filter.as_deref() == Some(fam.as_str());
            let hov = self.hover_chip == Some(Some(*i));
            g.rrect(*r, 11.0, if on { CHAMPAGNE.faded(0.24) } else if hov { STEEL_HI } else { STEEL.faded(0.45) });
            if on {
                g.stroke(*r, 11.0, 1.5, CHAMPAGNE.faded(0.85));
            } else if hov {
                g.stroke(*r, 11.0, 1.0, MIST.faded(0.7));
            }
            let cx = r.x + r.w / 2.0;
            let cy = r.y + r.h / 2.0;
            g.circle(cx, cy, 6.5, dim(rgb_color(*dot)));
            g.ring(cx, cy, 6.5, 0.9, Color::rgba(0xFFFFFF, 75));
        }

        // Clipped scrollable swatch grid
        g.clip(dl.grid_view);
        for (fam, count, hr) in &dl.headers {
            let dr = Rect::new(hr.x, hr.y - self.scroll, hr.w, hr.h);
            if dr.bottom() < dl.grid_view.y || dr.y > dl.grid_view.bottom() {
                continue;
            }
            let text = format!("{} ({count})", capitalize(fam));
            g.text_in(&text, dr, T_CAPTION - 2.0, Weight::Semibold, if live { MIST } else { MIST_DIM }, Align::Left);
        }
        for e in &dl.entries {
            let dr = Rect::new(e.rect.x, e.rect.y - self.scroll, e.rect.w, e.rect.h);
            if dr.bottom() < dl.grid_view.y || dr.y > dl.grid_view.bottom() {
                continue;
            }
            let selected = active == Some((e.swatch.palette, e.swatch.row));
            let hovered = self.hover_swatch == Some(e.index);
            let focused = focus_swatch == Some(e.index);
            draw_swatch_chip(g, dr, e.swatch.mid, selected, hovered, focused, live);
        }
        g.clip(outer_clip);

        // Scrollbar
        if dl.content_h > dl.grid_view.h + 1.0 {
            let max = (dl.content_h - dl.grid_view.h).max(1.0);
            g.rrect(dl.scrollbar, 2.5, STEEL.faded(0.45));
            let th = (dl.grid_view.h / dl.content_h * dl.scrollbar.h).max(24.0);
            let ty = dl.scrollbar.y + (self.scroll / max).clamp(0.0, 1.0) * (dl.scrollbar.h - th);
            g.rrect(Rect::new(dl.scrollbar.x, ty, dl.scrollbar.w, th), 2.5, MIST);
        }

        // Footer readout: hovered chip -> hovered swatch -> active swatch -> hint
        let footer_text = if let Some(chip) = self.hover_chip {
            match chip {
                None => format!("Filter: All families ({} swatches)", groups.iter().map(|(_, v)| v.len()).sum::<usize>()),
                Some(idx) => groups
                    .get(idx)
                    .map(|(f, v)| format!("Filter: {} ({})", capitalize(f), v.len()))
                    .unwrap_or_default(),
            }
        } else if let Some(sw) = self.hover_swatch.and_then(|i| dl.entries.get(i)).map(|e| e.swatch) {
            format!("{}  {}  row 0x{:02x}", sw.label, rgb_to_hex(sw.mid), sw.row)
        } else if let Some(sw) = active.and_then(|a| dl.entries.iter().find(|e| (e.swatch.palette, e.swatch.row) == a)).map(|e| e.swatch) {
            format!("{}  {}  row 0x{:02x}", sw.label, rgb_to_hex(sw.mid), sw.row)
        } else {
            "Click any game swatch to apply".to_string()
        };
        g.text_in(&footer_text, dl.footer, T_CAPTION - 2.0, Weight::Regular, MIST_DIM, Align::Left);
    }

    /// Screen-space rect of palette `palette`'s row `row` (adjusted for scroll), for tests and drivers.
    pub fn swatch_rect(&self, area: Rect, groups: &[(String, Vec<&Swatch>)], palette: u32, row: u8) -> Option<Rect> {
        let dl = self.layout(area, groups);
        dl.entries
            .iter()
            .find(|e| e.swatch.palette == palette && e.swatch.row == row)
            .map(|e| Rect::new(e.rect.x, e.rect.y - self.scroll, e.rect.w, e.rect.h))
    }

    /// Screen-space rect of a filter chip (`None` = All, `Some("brown")` = brown family chip).
    pub fn filter_chip_rect(&self, area: Rect, groups: &[(String, Vec<&Swatch>)], family: Option<&str>) -> Option<Rect> {
        let dl = self.layout(area, groups);
        match family {
            None => Some(dl.all_chip),
            Some(f) => dl.fam_chips.iter().find(|(_, fam, _, _)| fam == f).map(|(_, _, _, r)| *r),
        }
    }
}

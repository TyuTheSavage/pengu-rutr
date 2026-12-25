//! The Fur tab's per-card zone colourway picker panel (findings/DX-colour-zones-live.md).
//!
//! Draws over the Fur tab's card grid when opened from a tintable Fur card ("Zones" button or keyboard/pad).
//! Shares `spectrum_wheel` with the Hair panel:
//! - Zone selector (`Main fur` / `Markings` / `Belly and limbs`) showing each zone's current palette colour
//! - Smooth 120-seg hue ring + 40-strip gradient S/V square colour wheel that snaps to the nearest palette row
//!   via OKLab `cac_core::colourway::pick_colour`
//! - Active zone readout with split `Picked | Snapped` preview chip when using the wheel, `#RRGGBB` + `R G B`,
//!   and up to 8 clickable Recent colour dots
//! - Family-filterable, shade-sorted scrollable title swatch deck (`SwatchDeck`, `PaletteTable::deck`): the five
//!   garment palettes on top, then `ped_tint_hair` by family; a swatch from another palette snaps to the item's own
//! - Reset / Default button to clear the current lead's colourway
//! - Clear notice ("Colourways apply to Jason or Lucia only") when targeting an NPC (`lead` is None)

use cac_core::colourway::{Colourway, Lead};
use cac_core::fur_palette::{PaletteTable, Swatch};

use crate::app::Key;
use crate::canvas::{Color, Rect};
use crate::gfx::{Align, Gfx};
use crate::page::{Env, Panel, Pointer};
use crate::spectrum_wheel::{self as sw, Recents, SwatchDeck, WheelGeo, WheelPart};
use crate::text::Weight;
use crate::theme::*;

use crate::spectrum_wheel::{hsv_to_rgb, rgb_to_hsv};

/// Prominent notice shown inside the panel when the edited target is an NPC (no lead).
pub const NPC_NOTICE: &str = "Colourways apply to Jason or Lucia only";

/// Human-friendly zone labels proven by modkit on fursuit zone maps.
pub const ZONE_LABELS: [&str; 3] = ["Main fur", "Markings", "Belly and limbs"];

const PAD: f32 = 16.0;
const HEAD_H: f32 = 40.0;
const NOTE_H: f32 = 26.0;
const ZONE_H: f32 = 44.0;
const RING_W: f32 = 22.0;

/// What an interaction with the Fur colourway panel asks `App` to perform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    None,
    Close,
    /// A deck swatch: `palette` is the swatch's own palette. The deck shows every palette (garment palettes on top,
    /// then `ped_tint_hair`); a row of a palette other than the item's is snapped to the item's palette by colour.
    PickRow { item: u32, zone: u8, palette: u32, row: u8 },
    PickColour { item: u32, zone: u8, rgb: [u8; 3] },
    Reset { item: u32 },
    ToggleMaskOnly,
    CycleEyeStyle { item: u32 },
}

/// How the Fur colour panel applies edits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PickerMode {
    /// Standard 3-zone palette tint (lead-only, snaps to item's palette).
    PaletteZones,
    /// Per-part full-RGB material override (applies to any character; painted eyes stay intact).
    MatRgb,
    /// Whole-suit preset (3 zones: Main / Accent / Trim — syncs mask RGB + body/gloves/shoes/tail palette).
    SuitPreset,
}

/// One selectable zone or sub-material part in the panel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZoneSlot {
    /// Zone index (0..=2) for 3-zone/preset items, or sub-material part id for `MatRgb`.
    pub id: u8,
    pub label: &'static str,
    pub rgb: [u8; 3],
    /// Palette row when in `PaletteZones` mode; `None` for free-RGB / whole-suit modes.
    pub row: Option<u8>,
}

/// Read-only snapshot of a Fur item's palette and current lead state for drawing and input.
pub struct PickerView<'a> {
    pub lead: Option<Lead>,
    pub mode: PickerMode,
    /// True when opened from a full-suit preset (`PRESET_FOX`/`PRESET_CAT`), enabling the Mask-only toggle.
    pub suit_toggle: bool,
    /// Current swappable eye style (1=Star, 2=Heart, 3=Round) when the mask supports interchangeable stamped eyes.
    pub eye_style: Option<u8>,
    pub current: Colourway,
    pub has_custom: bool,
    pub zones: Vec<ZoneSlot>,
    pub palettes: &'a PaletteTable,
    pub groups: Vec<(String, Vec<&'a Swatch>)>,
}

impl<'a> PickerView<'a> {
    fn swatch_by_row(&self, row: u8) -> Option<&'a Swatch> {
        if let Some(s) = self.palettes.row(self.current.palette, row) {
            return Some(s);
        }
        for (_, swatches) in &self.groups {
            if let Some(s) = swatches.iter().find(|s| s.palette == self.current.palette && s.row == row) {
                return Some(*s);
            }
        }
        None
    }

    fn is_live(&self) -> bool {
        self.mode == PickerMode::MatRgb || self.lead.is_some()
    }

    fn zone_at(&self, idx: u8) -> ZoneSlot {
        self.zones
            .get(idx as usize)
            .copied()
            .or_else(|| self.zones.first().copied())
            .unwrap_or(ZoneSlot { id: 0, label: ZONE_LABELS[0], rgb: [90, 90, 90], row: Some(0) })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Focus {
    Back,
    MaskToggle,
    EyeStyle,
    Reset,
    Zone(u8),
    Wheel,
    Swatch(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hover {
    Back,
    MaskToggle,
    EyeStyle,
    Reset,
    Zone(u8),
    Recent(usize),
}

pub struct FurColourPanel {
    /// Model index of the open card, if open.
    model: Option<usize>,
    /// Item id of the open card's selected variation, if open.
    item: Option<u32>,
    /// Display name of the open card.
    card_name: String,
    /// When editing a full-suit preset, true swaps the picker to per-part Mask-only RGB editing (+ Face camera).
    suit_mask_only: bool,
    /// Active zone (0, 1, or 2).
    zone: u8,
    /// Current colour wheel HSV state: hue [0..360), saturation [0..1], value [0..1].
    wheel_h: f32,
    wheel_s: f32,
    wheel_v: f32,
    /// Last free RGB picked on the wheel (for split `Picked | Snapped` comparison).
    last_picked_rgb: Option<[u8; 3]>,
    /// Up to 8 recently picked RGB colours (clickable dots).
    recents: Recents,
    /// Family-filterable, shade-sorted scrollable palette swatch deck.
    deck: SwatchDeck,
    /// Keyboard / gamepad focus element.
    focus: Focus,
    /// Active pointer drag on the wheel ring or square.
    drag: Option<WheelPart>,
    /// Hovered control under the mouse pointer.
    hover: Option<Hover>,
    act: Option<Action>,
}

impl Default for FurColourPanel {
    fn default() -> Self {
        Self::new()
    }
}

struct Layout {
    back: Rect,
    title: Rect,
    mask_toggle: Option<Rect>,
    eye_style: Option<Rect>,
    reset: Rect,
    note: Rect,
    zones: Vec<Rect>,
    wheel: WheelGeo,
    info: Rect,
    recent_dots: Vec<Rect>,
    deck_head: Rect,
    deck_area: Rect,
}

fn layout(view: Rect, recent_count: usize, zone_count: usize, has_mask_toggle: bool, has_eye_style: bool) -> Layout {
    let x = view.x + PAD;
    let w = (view.w - 2.0 * PAD).max(260.0);
    let y0 = view.y + 8.0;
    let back_w = 100.0;
    let reset_w = 96.0;
    let toggle_w = 112.0;
    let eye_w = 116.0;
    let back = Rect::new(x, y0, back_w, HEAD_H);
    let reset = Rect::new(x + w - reset_w, y0, reset_w, HEAD_H);
    let mut right_edge = reset.x;
    let eye_style = has_eye_style.then(|| {
        let r = Rect::new(right_edge - 8.0 - eye_w, y0, eye_w, HEAD_H);
        right_edge = r.x;
        r
    });
    let mask_toggle = has_mask_toggle.then(|| {
        let r = Rect::new(right_edge - 8.0 - toggle_w, y0, toggle_w, HEAD_H);
        right_edge = r.x;
        r
    });
    let title = Rect::new(back.right() + 10.0, y0, (right_edge - back.right() - 18.0).max(40.0), HEAD_H);

    let y1 = y0 + HEAD_H + 6.0;
    let note = Rect::new(x, y1, w, NOTE_H);

    let y2 = y1 + NOTE_H + 8.0;
    let n = zone_count.max(1);
    let zgap = 8.0;
    let mut zones = Vec::with_capacity(n);
    let zones_total_h = if n <= 3 {
        let zw = (w - (n.saturating_sub(1) as f32) * zgap) / n as f32;
        for i in 0..n {
            zones.push(Rect::new(x + i as f32 * (zw + zgap), y2, zw, ZONE_H));
        }
        ZONE_H
    } else {
        let cols = (n + 1) / 2;
        let row_h = 34.0;
        let row_gap = 6.0;
        for row in 0..2 {
            let start = row * cols;
            let count = (n - start).min(cols);
            if count == 0 {
                break;
            }
            let zw = (w - (count.saturating_sub(1) as f32) * zgap) / count as f32;
            let ry = y2 + row as f32 * (row_h + row_gap);
            for c in 0..count {
                zones.push(Rect::new(x + c as f32 * (zw + zgap), ry, zw, row_h));
            }
        }
        row_h * 2.0 + row_gap
    };

    let y3 = y2 + zones_total_h + 12.0;
    let r = (view.h * 0.132).clamp(64.0, 94.0).min((w * 0.22).max(60.0));
    let wheel = WheelGeo::new(x + r + 4.0, y3 + r + 2.0, r, RING_W);

    let info_x = x + r * 2.0 + 20.0;
    let info = Rect::new(info_x, y3 + 2.0, (x + w - info_x).max(160.0), r * 2.0);

    // Recent dots along the bottom inside `info`
    let dot_d = 18.0;
    let ry = info.bottom() - 26.0;
    let rx0 = info.x + 62.0;
    let mut recent_dots = Vec::with_capacity(recent_count.min(sw::MAX_RECENTS));
    for i in 0..recent_count.min(sw::MAX_RECENTS) {
        let rx = rx0 + i as f32 * (dot_d + 5.0);
        if rx + dot_d <= info.right() - 10.0 {
            recent_dots.push(Rect::new(rx, ry, dot_d, dot_d));
        }
    }

    let y4 = y3 + r * 2.0 + 14.0;
    let deck_head = Rect::new(x, y4, w, 20.0);
    let deck_y = deck_head.bottom() + 6.0;
    let deck_h = (view.bottom() - 8.0 - deck_y).max(110.0);
    let deck_area = Rect::new(x, deck_y, w, deck_h);

    Layout { back, title, mask_toggle, eye_style, reset, note, zones, wheel, info, recent_dots, deck_head, deck_area }
}

impl FurColourPanel {
    pub fn new() -> Self {
        FurColourPanel {
            model: None,
            item: None,
            card_name: String::new(),
            suit_mask_only: false,
            zone: 0,
            wheel_h: 24.0,
            wheel_s: 0.85,
            wheel_v: 0.85,
            last_picked_rgb: None,
            recents: Recents::new(),
            deck: SwatchDeck::new(),
            focus: Focus::Zone(0),
            drag: None,
            hover: None,
            act: None,
        }
    }

    pub(crate) fn take_action(&mut self) -> Option<Action> {
        self.act.take()
    }

    pub fn open(&mut self, model: usize, item: u32, card_name: String, initial_rgb: [u8; 3]) {
        self.model = Some(model);
        self.item = Some(item);
        self.card_name = card_name;
        self.suit_mask_only = false;
        self.zone = 0;
        (self.wheel_h, self.wheel_s, self.wheel_v) = rgb_to_hsv(initial_rgb, 24.0);
        self.last_picked_rgb = None;
        self.deck.reset();
        self.focus = Focus::Zone(0);
        self.drag = None;
        self.hover = None;
    }

    pub fn close(&mut self) {
        self.model = None;
        self.item = None;
        self.suit_mask_only = false;
        self.drag = None;
        self.hover = None;
        self.last_picked_rgb = None;
    }

    pub fn suit_mask_only(&self) -> bool {
        self.suit_mask_only
    }

    pub fn toggle_suit_mask_only(&mut self, initial_rgb: [u8; 3]) {
        self.suit_mask_only = !self.suit_mask_only;
        self.zone = 0;
        self.set_wheel(initial_rgb);
        self.last_picked_rgb = None;
        self.drag = None;
    }

    pub fn open_item(&self) -> Option<u32> {
        self.item
    }

    pub fn active_zone(&self) -> u8 {
        self.zone
    }

    pub fn focus(&self) -> Focus {
        self.focus
    }

    pub fn recents(&self) -> &[[u8; 3]] {
        self.recents.items()
    }

    fn set_wheel(&mut self, rgb: [u8; 3]) {
        (self.wheel_h, self.wheel_s, self.wheel_v) = rgb_to_hsv(rgb, self.wheel_h);
    }

    fn pick_wheel(&mut self, item: u32, zone: u8) -> Action {
        let rgb = hsv_to_rgb(self.wheel_h, self.wheel_s, self.wheel_v);
        self.last_picked_rgb = Some(rgb);
        Action::PickColour { item, zone, rgb }
    }

    fn pick_swatch(&mut self, pv: &PickerView<'_>, item: u32, zone: u8, palette: u32, row: u8, mid: [u8; 3]) -> Action {
        self.set_wheel(mid);
        self.last_picked_rgb = None;
        if pv.is_live() {
            self.recents.push(mid);
        }
        if pv.mode == PickerMode::PaletteZones {
            Action::PickRow { item, zone, palette, row }
        } else {
            Action::PickColour { item, zone, rgb: mid }
        }
    }

    fn select_zone(&mut self, z: u8, pv: &PickerView<'_>) {
        let max_z = pv.zones.len().saturating_sub(1) as u8;
        self.zone = z.min(max_z);
        self.set_wheel(pv.zone_at(self.zone).rgb);
        self.last_picked_rgb = None;
    }

    fn header(pv: &PickerView<'_>) -> Vec<Focus> {
        let mut v = vec![Focus::Back];
        if pv.suit_toggle {
            v.push(Focus::MaskToggle);
        }
        if pv.eye_style.is_some() {
            v.push(Focus::EyeStyle);
        }
        v.push(Focus::Reset);
        v
    }

    fn ensure_vibrant_for_hue_pick(&mut self) {
        if self.wheel_s < 0.25 {
            self.wheel_s = 0.85;
        }
        if self.wheel_v < 0.25 {
            self.wheel_v = 0.85;
        }
    }

    /// The sticks on the wheel (owner 12-12), as the Hair panel's: the left stick points at a hue on the outer ring,
    /// the right stick moves in the inner square (right: more saturation, up: brighter).
    fn stick_action(&mut self, pv: &PickerView<'_>, left: (f32, f32), right: (f32, f32), dt_s: f32) -> Option<Action> {
        let item = self.item?;
        if self.zone as usize >= pv.zones.len().max(1) {
            return None;
        }
        let active_id = pv.zone_at(self.zone).id;
        let (h0, s0, v0) = (self.wheel_h, self.wheel_s, self.wheel_v);
        if let Some(h) = sw::stick_hue(left) {
            self.wheel_h = h;
            if (h - h0).abs() > 0.5 {
                self.ensure_vibrant_for_hue_pick();
            }
        }
        self.wheel_s = (self.wheel_s + right.0 * sw::STICK_RATE * dt_s).clamp(0.0, 1.0);
        self.wheel_v = (self.wheel_v + right.1 * sw::STICK_RATE * dt_s).clamp(0.0, 1.0);
        let moved = (self.wheel_h - h0).abs() > 0.5 || (self.wheel_s - s0).abs() > 0.004 || (self.wheel_v - v0).abs() > 0.004;
        if !moved {
            (self.wheel_h, self.wheel_s, self.wheel_v) = (h0, s0, v0);
            return None;
        }
        Some(self.pick_wheel(item, active_id))
    }

    /// Keyboard / gamepad input while the panel is open. Returns the action for `App` (or `None` if unused).
    fn key_action(&mut self, view: Rect, pv: &PickerView<'_>, k: Key) -> Option<Action> {
        let item = self.item?;
        let n_zones = pv.zones.len().max(1) as u8;
        if self.zone >= n_zones {
            self.zone = 0;
        }
        let active_id = pv.zone_at(self.zone).id;
        let l = layout(view, self.recents.items().len(), pv.zones.len(), pv.suit_toggle, pv.eye_style.is_some());
        let n_swatches = self.deck.visible_count(l.deck_area, &pv.groups);

        match k {
            Key::Back => return Some(Action::Close),
            Key::Reset => {
                self.last_picked_rgb = None;
                return Some(Action::Reset { item });
            }
            Key::CatPrev | Key::CatNext => {
                let z = if k == Key::CatNext { (self.zone + 1) % n_zones } else if self.zone == 0 { n_zones - 1 } else { self.zone - 1 };
                self.select_zone(z, pv);
                if matches!(self.focus, Focus::Zone(_)) {
                    self.focus = Focus::Zone(z);
                }
                return Some(Action::None);
            }
            _ => {}
        }

        match (self.focus, k) {
            (Focus::Back | Focus::MaskToggle | Focus::EyeStyle | Focus::Reset, Key::Left | Key::Right) => {
                let head = Self::header(pv);
                let at = head.iter().position(|f| *f == self.focus)?;
                let to = if k == Key::Right { at + 1 } else { at.checked_sub(1)? };
                self.focus = *head.get(to)?;
                Some(Action::None)
            }
            (Focus::Back | Focus::MaskToggle | Focus::EyeStyle | Focus::Reset, Key::Down) => {
                self.focus = Focus::Zone(self.zone);
                Some(Action::None)
            }
            (Focus::Back, Key::Accept) => Some(Action::Close),
            (Focus::MaskToggle, Key::Accept) => Some(Action::ToggleMaskOnly),
            (Focus::EyeStyle, Key::Accept) => Some(Action::CycleEyeStyle { item }),
            (Focus::Reset, Key::Accept) => {
                self.last_picked_rgb = None;
                Some(Action::Reset { item })
            }

            (Focus::Zone(z), Key::Left | Key::Right) => {
                let nz = if k == Key::Right { (z + 1).min(n_zones - 1) } else { z.saturating_sub(1) };
                self.select_zone(nz, pv);
                self.focus = Focus::Zone(nz);
                Some(Action::None)
            }
            (Focus::Zone(z), Key::Up) => {
                self.focus = if z + 1 == n_zones {
                    Focus::Reset
                } else if pv.eye_style.is_some() && z > 0 {
                    Focus::EyeStyle
                } else if pv.suit_toggle && z > 0 {
                    Focus::MaskToggle
                } else {
                    Focus::Back
                };
                Some(Action::None)
            }
            (Focus::Zone(_), Key::Down) => {
                self.focus = Focus::Wheel;
                Some(Action::None)
            }
            (Focus::Zone(z), Key::Accept) => {
                self.select_zone(z, pv);
                if n_swatches > 0 {
                    let slot = pv.zone_at(self.zone);
                    let idx = slot
                        .row
                        .and_then(|r| self.deck.resolve_row(l.deck_area, &pv.groups, pv.palettes, pv.current.palette, r).map(|(i, _, _)| i))
                        .or_else(|| self.deck.nearest_swatch(l.deck_area, &pv.groups, slot.rgb).map(|(i, _, _)| i))
                        .unwrap_or(0);
                    self.focus = Focus::Swatch(idx);
                    self.deck.scroll_into_view(l.deck_area, &pv.groups, idx);
                } else {
                    self.focus = Focus::Wheel;
                }
                Some(Action::None)
            }

            (Focus::Wheel, Key::Left | Key::Right) => {
                let delta = if k == Key::Right { 12.0 } else { -12.0 };
                self.wheel_h = (self.wheel_h + delta).rem_euclid(360.0);
                self.ensure_vibrant_for_hue_pick();
                Some(self.pick_wheel(item, active_id))
            }
            (Focus::Wheel, Key::VarPrev | Key::VarNext) => {
                let delta = if k == Key::VarNext { 0.1 } else { -0.1 };
                self.wheel_s = (self.wheel_s + delta).clamp(0.0, 1.0);
                Some(self.pick_wheel(item, active_id))
            }
            (Focus::Wheel, Key::Up) if self.wheel_v < 0.99 => {
                self.wheel_v = (self.wheel_v + 0.15).min(1.0);
                Some(self.pick_wheel(item, active_id))
            }
            (Focus::Wheel, Key::Up) => {
                self.focus = Focus::Zone(self.zone);
                Some(Action::None)
            }
            (Focus::Wheel, Key::Down) if self.wheel_v > 0.01 => {
                self.wheel_v = (self.wheel_v - 0.15).max(0.0);
                Some(self.pick_wheel(item, active_id))
            }
            (Focus::Wheel, Key::Down) => {
                if n_swatches > 0 {
                    self.focus = Focus::Swatch(0);
                    self.deck.scroll_into_view(l.deck_area, &pv.groups, 0);
                }
                Some(Action::None)
            }
            (Focus::Wheel, Key::Accept) => {
                let act = self.pick_wheel(item, active_id);
                if pv.is_live() {
                    self.recents.push(hsv_to_rgb(self.wheel_h, self.wheel_s, self.wheel_v));
                }
                Some(act)
            }

            (Focus::Swatch(idx), Key::Left | Key::Right | Key::Up | Key::Down) if n_swatches > 0 => {
                match self.deck.move_focus(l.deck_area, &pv.groups, idx, k) {
                    Some(next) => self.focus = Focus::Swatch(next),
                    None if k == Key::Up => self.focus = Focus::Wheel,
                    None => {}
                }
                Some(Action::None)
            }
            (Focus::Swatch(idx), Key::Accept) if n_swatches > 0 => Some(match self.deck.entry_at(l.deck_area, &pv.groups, idx.min(n_swatches - 1)) {
                Some(s) => self.pick_swatch(pv, item, active_id, s.palette, s.row, s.mid),
                None => Action::None,
            }),
            _ => None,
        }
    }

    /// Mouse input in design units. Returns `(pointer_consumed, action)`.
    fn pointer_action(
        &mut self,
        view: Rect,
        pv: &PickerView<'_>,
        mouse: Option<(f32, f32)>,
        down: bool,
        click: bool,
        wheel: f32,
    ) -> (bool, Action) {
        let Some(item) = self.item else {
            self.drag = None;
            return (false, Action::None);
        };
        let n_zones = pv.zones.len().max(1);
        if self.zone as usize >= n_zones {
            self.zone = 0;
        }
        let active_id = pv.zone_at(self.zone).id;
        let l = layout(view, self.recents.items().len(), pv.zones.len(), pv.suit_toggle, pv.eye_style.is_some());

        // Release wheel drag: record picked colour in Recents
        if mouse.is_none() || !down {
            if let (Some(_), true, Some(rgb)) = (self.drag, pv.is_live(), self.last_picked_rgb) {
                self.recents.push(rgb);
            }
            self.drag = None;
        }
        let Some((x, y)) = mouse else {
            self.hover = None;
            return (false, Action::None);
        };

        // Hit-test header, zones, recents
        self.hover = if l.back.contains(x, y) {
            Some(Hover::Back)
        } else if l.mask_toggle.is_some_and(|r| r.contains(x, y)) {
            Some(Hover::MaskToggle)
        } else if l.eye_style.is_some_and(|r| r.contains(x, y)) {
            Some(Hover::EyeStyle)
        } else if l.reset.contains(x, y) {
            Some(Hover::Reset)
        } else if let Some(z) = l.zones.iter().position(|zr| zr.contains(x, y)) {
            Some(Hover::Zone(z as u8))
        } else if let Some(ri) = l.recent_dots.iter().position(|r| r.inset(-2.0).contains(x, y)) {
            Some(Hover::Recent(ri))
        } else {
            None
        };

        // Swatch deck (family filter chips, swatch clicks, scroll)
        if self.drag.is_none() {
            let (deck_used, pick) = self.deck.update(l.deck_area, &pv.groups, Some((x, y)), click, wheel);
            if let Some(pick) = pick {
                return (true, self.pick_swatch(pv, item, active_id, pick.palette, pick.row, pick.mid));
            }
            if deck_used && (click || wheel != 0.0) {
                return (true, Action::None);
            }
        }

        // Start drag or handle click (click-only drag start avoids accidental hijack while holding LMB)
        if click {
            if let Some(part) = l.wheel.part_at(x, y, 4.0) {
                self.drag = Some(part);
                self.focus = Focus::Wheel;
            } else {
                match self.hover {
                    Some(Hover::Back) => {
                        self.focus = Focus::Back;
                        return (true, Action::Close);
                    }
                    Some(Hover::MaskToggle) => {
                        self.focus = Focus::MaskToggle;
                        return (true, Action::ToggleMaskOnly);
                    }
                    Some(Hover::EyeStyle) => {
                        self.focus = Focus::EyeStyle;
                        return (true, Action::CycleEyeStyle { item });
                    }
                    Some(Hover::Reset) => {
                        self.focus = Focus::Reset;
                        self.last_picked_rgb = None;
                        return (true, Action::Reset { item });
                    }
                    Some(Hover::Zone(z)) => {
                        self.select_zone(z, pv);
                        self.focus = Focus::Zone(z);
                        return (true, Action::None);
                    }
                    Some(Hover::Recent(ri)) => {
                        if let Some(&rgb) = self.recents.items().get(ri) {
                            self.set_wheel(rgb);
                            self.last_picked_rgb = Some(rgb);
                            return (true, Action::PickColour { item, zone: active_id, rgb });
                        }
                    }
                    None => {}
                }
            }
        }

        // Active wheel drag
        match self.drag {
            Some(WheelPart::Ring) => {
                self.wheel_h = sw::hue_at(x - l.wheel.cx, y - l.wheel.cy);
                self.ensure_vibrant_for_hue_pick();
                return (true, self.pick_wheel(item, active_id));
            }
            Some(WheelPart::Square) => {
                (self.wheel_s, self.wheel_v) = l.wheel.square_sv(x, y);
                return (true, self.pick_wheel(item, active_id));
            }
            None => {}
        }

        // Mouse wheel over wheel rotates hue
        if wheel != 0.0 && l.wheel.part_at(x, y, 4.0).is_some() {
            let delta = if wheel > 0.0 { 6.0 } else { -6.0 };
            self.wheel_h = (self.wheel_h + delta).rem_euclid(360.0);
            self.ensure_vibrant_for_hue_pick();
            return (true, self.pick_wheel(item, active_id));
        }

        (view.contains(x, y), Action::None)
    }

    fn draw_view(&self, g: &mut Gfx, view: Rect, pv: &PickerView<'_>, pad: bool) {
        let l = layout(view, self.recents.items().len(), pv.zones.len(), pv.suit_toggle, pv.eye_style.is_some());
        let live = pv.is_live();
        let dim = |c: Color| if live { c } else { c.faded(0.38) };

        // Panel backdrop
        g.rrect(view, RADIUS, SLATE.mix(GRAPHITE, 0.25));
        g.stroke(view, RADIUS, 1.0, STEEL_HI.faded(0.7));

        // Header: Back, title, optional Mask-only toggle, Reset
        self.draw_pill(g, l.back, "< Back", false, true, self.hover == Some(Hover::Back), pad && self.focus == Focus::Back);
        g.text_in(&self.card_name, l.title, T_SECTION - 2.0, Weight::Semibold, IVORY, Align::Center);
        if let Some(tr) = l.mask_toggle {
            self.draw_pill(g, tr, "Mask only", self.suit_mask_only, true, self.hover == Some(Hover::MaskToggle), pad && self.focus == Focus::MaskToggle);
        }
        if let (Some(er), Some(st)) = (l.eye_style, pv.eye_style) {
            let label = match st {
                2 => "Eyes: Heart",
                3 => "Eyes: Round",
                _ => "Eyes: Star",
            };
            self.draw_pill(g, er, label, true, true, self.hover == Some(Hover::EyeStyle), pad && self.focus == Focus::EyeStyle);
        }
        self.draw_pill(g, l.reset, "Reset", pv.has_custom && live, live && pv.has_custom, self.hover == Some(Hover::Reset), pad && self.focus == Focus::Reset);

        // Status / Lead notice
        let status = match (pv.mode, pv.lead.map(crate::app::lead_name)) {
            (PickerMode::MatRgb, _) if pv.has_custom => Some("Full-RGB material override active. Painted eyes stay intact.".to_string()),
            (PickerMode::MatRgb, _) => Some("Pick any part & drag the wheel for exact RGB (painted eyes stay intact).".to_string()),
            (PickerMode::SuitPreset, Some(n)) => Some(format!("Editing whole suit for {n}: syncs mask RGB + body, gloves, shoes & tail.")),
            (PickerMode::PaletteZones, Some(n)) if pv.has_custom => Some(format!("{n}'s colourway active. Live on preview; Wear applies in the title.")),
            (PickerMode::PaletteZones, Some(n)) => Some(format!("Editing {n}'s colourway (default). Pick a swatch or drag the wheel.")),
            (_, None) => None,
        };
        match status {
            Some(s) => g.text_in(&s, l.note, T_CAPTION - 1.0, Weight::Regular, MIST_DIM, Align::Left),
            None => {
                g.rrect(l.note, 6.0, WARNING.faded(0.16));
                g.stroke(l.note, 6.0, 1.0, WARNING.faded(0.55));
                g.text_in(NPC_NOTICE, l.note, T_CAPTION, Weight::Semibold, WARNING, Align::Center);
            }
        }

        // Zone / part selector pills
        let compact = pv.zones.len() > 3;
        for (zi, &slot) in pv.zones.iter().enumerate() {
            let Some(&r) = l.zones.get(zi) else { break };
            let z = zi as u8;
            let active = self.zone == z;
            let hov = self.hover == Some(Hover::Zone(z));
            let fill = if active {
                CHAMPAGNE.faded(0.18)
            } else if hov {
                STEEL.faded(0.85)
            } else {
                STEEL.faded(0.45)
            };
            let rad = if compact { 11.0 } else { 14.0 };
            g.rrect(r, rad, fill);
            if active {
                g.stroke(r, rad, 1.5, CHAMPAGNE.faded(0.8));
            } else {
                g.stroke(r, rad, 1.0, STEEL_HI.faded(0.6));
            }
            let dot_r = if compact { 7.5 } else { 9.5 };
            let cx = r.x + if compact { 15.0 } else { 20.0 };
            let cy = r.y + r.h / 2.0;
            g.circle(cx, cy, dot_r, dim(sw::rgb_color(slot.rgb)));
            g.ring(cx, cy, dot_r, 1.1, Color::rgba(0xFFFFFF, 95));
            let tx = r.x + if compact { 28.0 } else { 36.0 };
            g.text_in(
                slot.label,
                Rect::new(tx, r.y, (r.right() - tx - 6.0).max(20.0), r.h),
                if compact { T_CAPTION - 1.0 } else { T_CAPTION + 1.0 },
                Weight::Semibold,
                if !live { MIST_DIM } else if active { IVORY } else { MIST },
                Align::Left,
            );
            if pad && self.focus == Focus::Zone(z) {
                g.stroke(r.inset(-3.0), rad + 3.0, 3.0, CHAMPAGNE_HI);
            }
        }

        // Shared smooth spectrum wheel
        sw::draw_wheel(g, l.wheel, self.wheel_h, self.wheel_s, self.wheel_v, live, true, pad && self.focus == Focus::Wheel);

        // Right info card
        g.rrect(l.info, 10.0, STEEL.faded(0.35));
        g.stroke(l.info, 10.0, 1.0, STEEL_HI.faded(0.6));
        let cur_slot = pv.zone_at(self.zone);
        let ix = l.info.x + 12.0;
        let iw = (l.info.w - 24.0).max(40.0);
        let bar_y = l.info.y + 36.0;
        let bar_h = 38.0;
        let bar_r = Rect::new(ix, bar_y, iw, bar_h);

        if pv.mode == PickerMode::PaletteZones {
            let cur_row = cur_slot.row.unwrap_or(0);
            let cur_sw = pv.swatch_by_row(cur_row);
            let title_str = match cur_sw {
                Some(s) => format!("Zone {} ({}): {}", self.zone + 1, cur_slot.label, s.label),
                None => format!("Zone {} ({}): Row 0x{:02x}", self.zone + 1, cur_slot.label, cur_row),
            };
            g.text_in(&title_str, Rect::new(ix, l.info.y + 8.0, iw, 24.0), T_BODY - 2.0, Weight::Semibold, if live { IVORY } else { MIST_DIM }, Align::Left);

            if let Some(s) = cur_sw {
                if let Some(picked) = self.last_picked_rgb.filter(|&p| p != s.mid) {
                    sw::draw_split_preview(g, bar_r, picked, s.mid, live);
                    let hex_line = format!("Snapped to {}  {}  row 0x{:02x}", s.label, sw::rgb_to_hex(s.mid), s.row);
                    g.text_in(&hex_line, Rect::new(ix, bar_y + bar_h + 6.0, iw, 20.0), T_CAPTION - 1.0, Weight::Regular, MIST, Align::Left);
                    let rgb_line = format!("Picked {}  ({} {} {})", sw::rgb_to_hex(picked), picked[0], picked[1], picked[2]);
                    g.text_in(&rgb_line, Rect::new(ix, bar_y + bar_h + 26.0, iw, 20.0), T_CAPTION - 2.0, Weight::Regular, MIST_DIM, Align::Left);
                } else {
                    let w_dark = iw * 0.22;
                    let w_mid = iw * 0.56;
                    let w_light = iw - w_dark - w_mid;
                    g.rrect(Rect::new(ix, bar_y, w_dark, bar_h), 5.0, dim(sw::rgb_color(s.dark)));
                    g.rrect(Rect::new(ix + w_dark + 3.0, bar_y, w_mid - 6.0, bar_h), 5.0, dim(sw::rgb_color(s.mid)));
                    g.rrect(Rect::new(ix + w_dark + w_mid, bar_y, w_light, bar_h), 5.0, dim(sw::rgb_color(s.light)));
                    g.stroke(bar_r, 5.0, 1.0, Color::rgba(0xFFFFFF, 55));
                    let hex_line = format!("{}   {} {} {}   row 0x{:02x}", sw::rgb_to_hex(s.mid), s.mid[0], s.mid[1], s.mid[2], s.row);
                    g.text_in(&hex_line, Rect::new(ix, bar_y + bar_h + 6.0, iw, 20.0), T_CAPTION - 1.0, Weight::Regular, MIST, Align::Left);
                    let fam_line = format!("Family: {}  |  Wheel snaps to nearest row", sw::capitalize(&s.family));
                    g.text_in(&fam_line, Rect::new(ix, bar_y + bar_h + 26.0, iw, 20.0), T_CAPTION - 2.0, Weight::Regular, MIST_DIM, Align::Left);
                }
            } else {
                g.rrect(bar_r, 5.0, STEEL.faded(0.5));
            }
        } else {
            let rgb = cur_slot.rgb;
            let shade = cac_core::mat_override::shade_for(rgb);
            let title_str = if pv.mode == PickerMode::MatRgb {
                format!("Part {}: {}", cur_slot.id, cur_slot.label)
            } else {
                format!("Suit Zone {} ({})", self.zone + 1, cur_slot.label)
            };
            g.text_in(&title_str, Rect::new(ix, l.info.y + 8.0, iw, 24.0), T_BODY - 2.0, Weight::Semibold, if live { IVORY } else { MIST_DIM }, Align::Left);
            let w_dark = iw * 0.28;
            let w_main = iw - w_dark - 3.0;
            g.rrect(Rect::new(ix, bar_y, w_dark, bar_h), 5.0, dim(sw::rgb_color(shade)));
            g.rrect(Rect::new(ix + w_dark + 3.0, bar_y, w_main, bar_h), 5.0, dim(sw::rgb_color(rgb)));
            g.stroke(bar_r, 5.0, 1.0, Color::rgba(0xFFFFFF, 55));
            let hex_line = format!("{}   R {}  G {}  B {}", sw::rgb_to_hex(rgb), rgb[0], rgb[1], rgb[2]);
            g.text_in(&hex_line, Rect::new(ix, bar_y + bar_h + 6.0, iw, 20.0), T_CAPTION - 1.0, Weight::Regular, MIST, Align::Left);
            let hint = if pv.mode == PickerMode::MatRgb {
                "Exact full-RGB override (no palette snapping)"
            } else {
                "Exact RGB on mask + nearest vibrant swatch on suit"
            };
            g.text_in(hint, Rect::new(ix, bar_y + bar_h + 26.0, iw, 20.0), T_CAPTION - 2.0, Weight::Regular, MIST_DIM, Align::Left);
        }

        // Recents row along the bottom of info card
        let ry = l.info.bottom() - 26.0;
        let hover_recent = match self.hover {
            Some(Hover::Recent(i)) => Some(i),
            _ => None,
        };
        sw::draw_recents(g, Rect::new(ix, ry, 48.0, 18.0), Rect::new(ix + 50.0, ry, (iw - 50.0).max(40.0), 18.0), &l.recent_dots, &self.recents, hover_recent, live);

        // Palette swatches header + shared SwatchDeck
        let total: usize = pv.groups.iter().map(|(_, v)| v.len()).sum();
        let sw_title = format!("GAME SWATCHES ({total})");
        g.text_in(&sw_title, l.deck_head, T_CAPTION - 2.0, Weight::Semibold, MIST_DIM, Align::Left);
        let pad_sw = match self.focus {
            Focus::Swatch(idx) if pad => Some(idx),
            _ => None,
        };
        let active_sw = cur_slot
            .row
            .and_then(|r| self.deck.resolve_row(l.deck_area, &pv.groups, pv.palettes, pv.current.palette, r).map(|(_, p, row)| (p, row)))
            .or_else(|| self.deck.nearest_swatch(l.deck_area, &pv.groups, cur_slot.rgb).map(|(_, p, r)| (p, r)));
        self.deck.draw(g, l.deck_area, &pv.groups, active_sw, pad_sw, live, view);
    }

    fn draw_pill(&self, g: &mut Gfx, r: Rect, label: &str, on: bool, live: bool, hover: bool, focused: bool) {
        let fill = if on {
            CHAMPAGNE.faded(0.18)
        } else if hover && live {
            STEEL.faded(0.85)
        } else {
            STEEL.faded(0.45)
        };
        g.rrect(r, 18.0, fill);
        if on {
            g.stroke(r, 18.0, 1.5, CHAMPAGNE.faded(0.75));
        } else if hover && live {
            g.stroke(r, 18.0, 1.2, MIST.faded(0.6));
        }
        g.text_in(label, r, T_BODY - 2.0, Weight::Semibold, if !live { MIST_DIM } else if on || hover { IVORY } else { MIST }, Align::Center);
        if focused {
            g.stroke(r.inset(-3.0), 21.0, 3.0, CHAMPAGNE_HI);
        }
    }

    // ---- Layout query helpers (for tests and scripted drivers)

    pub fn back_rect(&self, view: Rect) -> Rect {
        layout(view, self.recents.items().len(), 3, false, false).back
    }

    pub fn reset_rect(&self, view: Rect) -> Rect {
        layout(view, self.recents.items().len(), 3, false, false).reset
    }

    pub fn zone_rect(&self, view: Rect, zone: u8) -> Rect {
        layout(view, self.recents.items().len(), 3, false, false).zones[zone.min(2) as usize]
    }

    pub fn wheel_ring_pos(&self, view: Rect, hue_deg: f32) -> (f32, f32) {
        layout(view, self.recents.items().len(), 3, false, false).wheel.ring_pos(hue_deg)
    }

    pub fn wheel_square_pos(&self, view: Rect, s: f32, v: f32) -> (f32, f32) {
        layout(view, self.recents.items().len(), 3, false, false).wheel.square_pos(s, v)
    }

    /// Screen rect of palette `palette`'s row `row` in the deck.
    pub fn swatch_rect(&self, view: Rect, groups: &[(String, Vec<&Swatch>)], palette: u32, row: u8) -> Option<Rect> {
        let l = layout(view, self.recents.items().len(), 3, false, false);
        self.deck.swatch_rect(l.deck_area, groups, palette, row)
    }

    pub fn filter_chip_rect(&self, view: Rect, groups: &[(String, Vec<&Swatch>)], family: Option<&str>) -> Option<Rect> {
        let l = layout(view, self.recents.items().len(), 3, false, false);
        self.deck.filter_chip_rect(l.deck_area, groups, family)
    }

    pub fn recent_rect(&self, view: Rect, idx: usize) -> Option<Rect> {
        layout(view, self.recents.items().len(), 3, false, false).recent_dots.get(idx).copied()
    }
}

impl Panel for FurColourPanel {
    fn takes(&self, k: Key) -> bool {
        matches!(k, Key::Up | Key::Down | Key::Left | Key::Right | Key::Accept | Key::Back | Key::Reset | Key::VarPrev | Key::VarNext | Key::CatPrev | Key::CatNext)
    }

    fn marks_pad(&self, k: Key) -> bool {
        k != Key::Back
    }

    fn wheel_focused(&self) -> bool {
        self.focus == Focus::Wheel
    }

    fn card(&self) -> Option<usize> {
        self.model
    }

    fn key(&mut self, view: Rect, env: &Env, k: Key) -> bool {
        let Some(pv) = &env.fur else { return false };
        self.act = self.key_action(view, pv, k);
        self.act.is_some()
    }

    fn pointer(&mut self, view: Rect, env: &Env, p: Pointer) -> (bool, bool) {
        let Some(pv) = &env.fur else { return (false, false) };
        let (used, act) = self.pointer_action(view, pv, p.mouse, p.down, p.click, p.wheel);
        let acted = act != Action::None;
        if acted {
            self.act = Some(act);
        }
        (used, acted)
    }

    fn stick(&mut self, env: &Env, left: (f32, f32), right: (f32, f32), dt_s: f32) -> bool {
        let Some(pv) = &env.fur else { return false };
        self.act = self.stick_action(pv, left, right, dt_s);
        self.act.is_some()
    }

    fn draw(&self, g: &mut Gfx, view: Rect, env: &Env, pad: bool) {
        if let Some(pv) = &env.fur {
            self.draw_view(g, view, pv, pad);
        }
    }

    fn leave(&mut self) {
        self.close();
    }
}

pub(crate) fn picker_view<'a>(
    palettes: &'a PaletteTable,
    colourways: &cac_core::colourway::ColourwayBook,
    mat_overrides: &cac_core::mat_override::MatOverrideBook,
    lead: Option<Lead>,
    item: u32,
    mask_only: bool,
) -> Option<PickerView<'a>> {
    use cac_core::colourway::start_for;
    let palette_view = |current: Colourway, has_custom: bool, suit_toggle: bool| {
        let zones = (0..3)
            .map(|z| {
                let row = current.rows[z];
                let rgb = palettes.row(current.palette, row).map_or([90, 90, 90], |s| s.mid);
                ZoneSlot { id: z as u8, label: ZONE_LABELS[z], rgb, row: Some(row) }
            })
            .collect();
        PickerView { lead, mode: PickerMode::PaletteZones, suit_toggle, eye_style: None, current, has_custom, zones, palettes, groups: palettes.deck() }
    };
    if cac_core::mat_override::editable(item) {
        let zones = cac_core::mat_override::edit_parts(item)
            .map(|p| ZoneSlot {
                id: p.part,
                label: p.label,
                rgb: mat_overrides.effective_rgb(item, p.part).unwrap_or(p.default_rgb),
                row: None,
            })
            .collect();
        return Some(PickerView {
            lead,
            mode: PickerMode::MatRgb,
            suit_toggle: false,
            eye_style: cac_core::mat_override::supports_eye_style(item).then(|| mat_overrides.eye_style(item)),
            current: Colourway { palette: 0, rows: [0; 3] },
            has_custom: mat_overrides.has_any(item),
            zones,
            palettes,
            groups: palettes.deck(),
        });
    }
    if let Some(preset) = cac_core::mat_override::preset_of(item) {
        let mask_can_edit = cac_core::mat_override::editable(preset.mask)
            || palettes.palette_owned_by_item(preset.mask).is_some();
        if mask_only && mask_can_edit {
            if cac_core::mat_override::editable(preset.mask) {
                return picker_view(palettes, colourways, mat_overrides, lead, preset.mask, false).map(|v| PickerView { suit_toggle: true, ..v });
            }
            if let Some(p) = palettes.palette_owned_by_item(preset.mask) {
                let fallback = Colourway { palette: p.hash, rows: [0; 3] };
                let (current, has_custom) = match lead {
                    Some(lead) => (start_for(palettes, colourways, lead, preset.mask).unwrap_or(fallback), colourways.get(lead, preset.mask).is_some()),
                    None => (fallback, false),
                };
                return Some(palette_view(current, has_custom, true));
            }
        }
        let body_zone_rgb = |z: usize, fallback: [u8; 3]| -> [u8; 3] {
            let body = preset.zone_items.first().copied().unwrap_or(0);
            let cw = lead.and_then(|l| start_for(palettes, colourways, l, body));
            cw.and_then(|c| palettes.row(c.palette, c.rows[z])).map_or(fallback, |s| s.mid)
        };
        let z0 = preset.mask_z0_parts.first().and_then(|&p| mat_overrides.effective_rgb(preset.mask, p)).unwrap_or_else(|| body_zone_rgb(0, [188, 74, 0]));
        let z1 = preset.mask_z1_parts.first().and_then(|&p| mat_overrides.effective_rgb(preset.mask, p)).unwrap_or_else(|| body_zone_rgb(1, [172, 168, 124]));
        let z2 = preset.mask_z2_parts.first().and_then(|&p| mat_overrides.effective_rgb(preset.mask, p)).unwrap_or_else(|| body_zone_rgb(2, [34, 26, 21]));
        let has_custom = mat_overrides.has_any(preset.mask)
            || lead.is_some_and(|l| colourways.get(l, preset.mask).is_some() || preset.zone_items.iter().any(|&zi| colourways.get(l, zi).is_some()));
        let zones = vec![
            ZoneSlot { id: 0, label: "Main fur", rgb: z0, row: None },
            ZoneSlot { id: 1, label: "Accent / Ears", rgb: z1, row: None },
            ZoneSlot { id: 2, label: "Trim / Nose", rgb: z2, row: None },
        ];
        return Some(PickerView {
            lead,
            mode: PickerMode::SuitPreset,
            suit_toggle: mask_can_edit,
            eye_style: cac_core::mat_override::supports_eye_style(preset.mask).then(|| mat_overrides.eye_style(preset.mask)),
            current: Colourway { palette: 0x1a5e_6fbf, rows: [0; 3] },
            has_custom,
            zones,
            palettes,
            groups: palettes.deck(),
        });
    }
    let p = palettes.palette_owned_by_item(item)?;
    let (current, has_custom) = match lead {
        Some(lead) => (start_for(palettes, colourways, lead, item)?, colourways.get(lead, item).is_some()),
        None => (
            start_for(palettes, &cac_core::colourway::ColourwayBook::new(), Lead::Jason, item).unwrap_or(Colourway { palette: p.hash, rows: [0; 3] }),
            false,
        ),
    };
    Some(palette_view(current, has_custom, false))
}

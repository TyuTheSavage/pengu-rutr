use cac_body_pure::garment_rgb as gd;
use cac_body_pure::grillz_color as gc;

use crate::app::Key;
use crate::canvas::{Color, Rect};
use crate::gfx::{Align, Gfx};
use crate::page::{Env, Panel, Pointer};
use crate::spectrum_wheel::{self as sw, GridSpec, WheelGeo, WheelPart};
use crate::text::Weight;
use crate::theme::*;

const PAD: f32 = 16.0;
const GOLD: [u8; 3] = [0xFF, 0xD7, 0x00];

pub fn dye_enabled() -> bool {
    let g = gd::lock();
    g.enabled && !g.pieces.is_empty()
}

pub fn grillz_enabled() -> bool {
    gc::lock().enabled
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Dye,
    Grillz,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Focus {
    Top,
    Preset(usize),
    Bottom,
}

pub struct TintPanel {
    kind: Kind,
    open: bool,
    hue: f32,
    sat: f32,
    val: f32,
    drag: Option<WheelPart>,
    hover_preset: Option<usize>,
    hover_top: bool,
    hover_bottom: bool,
    focus: Focus,
    synced: Option<(u32, u32)>,
    target: Option<u32>,
    model: Option<usize>,
    title: String,
}

struct Lay {
    top: Rect,
    header: Rect,
    wheel: WheelGeo,
    swatches: Vec<Rect>,
    preview: Rect,
    button: Rect,
}

fn button(g: &mut Gfx, r: Rect, label: &str, lit: bool) {
    g.rrect(r, 8.0, if lit { STEEL_HI } else { STEEL });
    g.stroke(r, 8.0, if lit { 2.0 } else { 1.0 }, if lit { CHAMPAGNE } else { STEEL_HI });
    g.text_in(label, r, 13.0, Weight::Semibold, IVORY, Align::Center);
}

impl TintPanel {
    fn with(kind: Kind, (hue, sat, val): (f32, f32, f32), focus: Focus) -> TintPanel {
        TintPanel {
            kind,
            open: false,
            hue,
            sat,
            val,
            drag: None,
            hover_preset: None,
            hover_top: false,
            hover_bottom: false,
            focus,
            synced: None,
            target: None,
            model: None,
            title: String::new(),
        }
    }

    pub fn dye() -> TintPanel {
        TintPanel::with(Kind::Dye, (0.0, 0.0, 0.5), Focus::Top)
    }

    pub fn grillz() -> TintPanel {
        TintPanel::with(Kind::Grillz, sw::rgb_to_hsv(GOLD, 50.0), Focus::Preset(0))
    }

    pub fn is_open(&self) -> bool {
        self.open
    }

    pub fn set_open(&mut self, on: bool) {
        self.open = on;
    }

    pub fn open_for(&mut self, model: usize, title: &str) {
        self.open = true;
        self.model = Some(model);
        self.title = title.to_string();
        self.drag = None;
        if let Some(rgb) = gc::lock().rgb {
            (self.hue, self.sat, self.val) = sw::rgb_to_hsv(rgb, self.hue);
        }
    }

    pub fn reset_sync(&mut self) {
        self.synced = None;
    }

    pub fn set_target(&mut self, item: Option<u32>) {
        self.target = item;
        self.synced = None;
        self.focus = Focus::Top;
    }

    fn presets(&self) -> &'static [(&'static str, [u8; 3])] {
        match self.kind {
            Kind::Dye => &gd::PRESETS,
            Kind::Grillz => &gc::PRESETS,
        }
    }

    fn ready(&mut self) -> bool {
        if self.kind == Kind::Grillz {
            return true;
        }
        let Some(item) = self.target else { return false };
        {
            let mut g = gd::lock();
            let Some(i) = g.pieces.iter().position(|p| p.item == item) else { return false };
            g.selected = i;
        }
        let g = gd::lock();
        if let Some(p) = g.pieces.get(g.selected) {
            let key = (p.slot, p.item);
            if self.synced != Some(key) {
                self.synced = Some(key);
                (self.hue, self.sat, self.val) = sw::rgb_to_hsv(p.dyed_rgb.unwrap_or(p.base_rgb), self.hue);
            }
        }
        true
    }

    fn send(&self, rgb: [u8; 3]) {
        match self.kind {
            Kind::Dye => {
                gd::ui_set_selected(rgb);
            }
            Kind::Grillz => gc::ui_set_rgb(rgb),
        }
    }

    fn apply_rgb(&mut self, rgb: [u8; 3]) {
        (self.hue, self.sat, self.val) = sw::rgb_to_hsv(rgb, self.hue);
        self.send(rgb);
    }

    fn restore(&mut self) {
        match self.kind {
            Kind::Dye => {
                gd::ui_restore_selected();
                self.synced = None;
                self.ready();
            }
            Kind::Grillz => {
                gc::ui_reset();
                (self.hue, self.sat, self.val) = sw::rgb_to_hsv(GOLD, 50.0);
            }
        }
    }

    fn back(&mut self) {
        self.open = false;
        if self.kind == Kind::Grillz {
            self.model = None;
            self.drag = None;
        }
    }

    fn press(&mut self, l: &Lay, mx: f32, my: f32, click: bool) -> bool {
        self.hover_top = self.kind == Kind::Grillz && l.top.contains(mx, my);
        self.hover_bottom = l.button.contains(mx, my);
        self.hover_preset = l.swatches.iter().position(|r| r.contains(mx, my));
        if click {
            if self.hover_top {
                self.back();
                return true;
            }
            if self.hover_bottom {
                self.restore();
                return true;
            }
            if let Some(i) = self.hover_preset {
                self.focus = Focus::Preset(i);
                self.apply_rgb(self.presets()[i].1);
                return true;
            }
            if let Some(part) = l.wheel.part_at(mx, my, 8.0) {
                self.drag = Some(part);
            }
        }
        match self.drag {
            Some(WheelPart::Ring) => self.hue = sw::hue_at(mx - l.wheel.cx, my - l.wheel.cy),
            Some(WheelPart::Square) => (self.sat, self.val) = l.wheel.square_sv(mx, my),
            None => return false,
        }
        self.send(sw::hsv_to_rgb(self.hue, self.sat, self.val));
        true
    }

    fn lay(&self, area: Rect) -> Lay {
        let x = area.x + PAD;
        let w = (area.w - 2.0 * PAD).max(260.0);
        let dye = self.kind == Kind::Dye;
        let top = if dye { Rect::new(x, area.y + 10.0, w, 38.0) } else { Rect::new(x, area.y + 8.0, 148.0, 32.0) };
        let header = Rect::new(top.right() + 12.0, area.y + 8.0, (w - 160.0).max(100.0), 32.0);
        let (gap, chip, head) = if dye { (8.0, (30.0, 28.0), 22.0) } else { (10.0, (34.0, 32.0), 24.0) };
        let spec = GridSpec { split: 440.0, lw: (0.46, 244.0), r: (76.0, 116.0), gap, chip, head };
        let grid = sw::preset_grid(x, w, top.bottom() + 14.0, self.presets().len(), &spec);
        let below = grid.swatches.last().map_or(grid.top, |r| r.bottom() + if dye { 14.0 } else { 18.0 });
        let preview = Rect::new(grid.x, below, grid.w, if dye { 40.0 } else { 42.0 });
        let button = if dye { Rect::new(grid.x, preview.bottom() + 12.0, grid.w, 34.0) } else { Rect::new(grid.x, preview.bottom() + 14.0, grid.w.min(200.0), 36.0) };
        Lay { top, header, wheel: grid.wheel, swatches: grid.swatches, preview, button }
    }
}

impl Panel for TintPanel {
    fn takes(&self, k: Key) -> bool {
        matches!(k, Key::Up | Key::Down | Key::Left | Key::Right | Key::Accept | Key::Reset | Key::Back)
    }

    fn card(&self) -> Option<usize> {
        if self.open { self.model } else { None }
    }

    fn key(&mut self, _view: Rect, _env: &Env, k: Key) -> bool {
        if k == Key::Back {
            self.back();
            return true;
        }
        if !self.ready() {
            return false;
        }
        let dye = self.kind == Kind::Dye;
        let p = self.presets();
        let n = p.len();
        match k {
            Key::Up => {
                self.focus = match self.focus {
                    Focus::Top if dye => return false,
                    Focus::Top => Focus::Top,
                    Focus::Preset(i) if i >= 5 => Focus::Preset(i - 5),
                    Focus::Preset(_) => Focus::Top,
                    Focus::Bottom => Focus::Preset(n.saturating_sub(5)),
                };
                true
            }
            Key::Down => {
                self.focus = match self.focus {
                    Focus::Top => Focus::Preset(0),
                    Focus::Preset(i) if i + 5 < n => Focus::Preset(i + 5),
                    Focus::Preset(_) => Focus::Bottom,
                    Focus::Bottom if dye => return false,
                    Focus::Bottom => Focus::Bottom,
                };
                true
            }
            Key::Left | Key::Right => match self.focus {
                Focus::Preset(i) => {
                    let ni = if k == Key::Right { (i + 1) % n } else if i == 0 { n - 1 } else { i - 1 };
                    self.focus = Focus::Preset(ni);
                    self.apply_rgb(p[ni].1);
                    true
                }
                _ => false,
            },
            Key::Accept => match self.focus {
                Focus::Top if dye => false,
                Focus::Top => {
                    self.back();
                    true
                }
                Focus::Preset(i) => {
                    if let Some(&(_, rgb)) = p.get(i) {
                        self.apply_rgb(rgb);
                    }
                    true
                }
                Focus::Bottom => {
                    self.restore();
                    true
                }
            },
            Key::Reset => {
                self.restore();
                true
            }
            _ => false,
        }
    }

    fn pointer(&mut self, view: Rect, _env: &Env, p: Pointer) -> (bool, bool) {
        if !self.ready() {
            return (false, false);
        }
        if !p.down {
            self.drag = None;
        }
        let l = self.lay(view);
        let used = match p.mouse {
            Some((mx, my)) => self.press(&l, mx, my, p.click),
            None => {
                self.hover_preset = None;
                self.hover_top = false;
                self.hover_bottom = false;
                false
            }
        };
        (used, used)
    }

    fn draw(&self, g: &mut Gfx, view: Rect, _env: &Env, pad: bool) {
        let l = self.lay(view);
        let (rgb, chosen, (h, s, v)) = match self.kind {
            Kind::Dye => {
                let found = self.target.and_then(|t| gd::lock().pieces.iter().find(|p| p.item == t).cloned());
                let Some(piece) = found else {
                    let msg = if self.target.is_some() { "This piece can't be dyed." } else { "Wear this piece first, then dye it." };
                    g.text_in(msg, view, 18.0, Weight::Regular, MIST_DIM, Align::Center);
                    return;
                };
                let rgb = piece.dyed_rgb.unwrap_or(piece.base_rgb);
                let hsv = if self.synced == Some((piece.slot, piece.item)) { (self.hue, self.sat, self.val) } else { sw::rgb_to_hsv(rgb, self.hue) };
                g.rrect(view, RADIUS, SLATE);
                g.stroke(view, RADIUS, 1.0, STEEL);
                let lit = pad && self.focus == Focus::Top;
                g.rrect(l.top, 8.0, SLATE_HI);
                g.stroke(l.top, 8.0, if lit { 2.0 } else { 1.0 }, if lit { CHAMPAGNE } else { STEEL });
                g.text_in(&piece.label, l.top, 15.0, Weight::Semibold, IVORY, Align::Center);
                (rgb, piece.dyed_rgb, hsv)
            }
            Kind::Grillz => {
                let active = gc::lock().rgb;
                g.rrect(view, RADIUS, SLATE);
                g.stroke(view, RADIUS, 1.0, STEEL);
                button(g, l.top, "< Back to Grills", self.hover_top || (pad && self.focus == Focus::Top));
                let hdr = if self.title.is_empty() { "Grillz Colour".to_string() } else { format!("{} — Colour", self.title) };
                g.text_in(&hdr, l.header, 16.0, Weight::Semibold, IVORY, Align::Left);
                (active.unwrap_or_else(|| sw::hsv_to_rgb(self.hue, self.sat, self.val)), active, (self.hue, self.sat, self.val))
            }
        };
        let dye = self.kind == Kind::Dye;
        sw::draw_wheel(g, l.wheel, h, s, v, true, true, false);
        if let Some(first) = l.swatches.first() {
            let (text, dy, th) = if dye { ("COLOUR PRESETS", 20.0, 16.0) } else { ("METALLIC & GEM PRESETS", 22.0, 18.0) };
            g.text_in(text, Rect::new(l.preview.x, first.y - dy, l.preview.w, th), 11.0, Weight::Semibold, MIST_DIM, Align::Left);
        }
        for (i, (_, c)) in self.presets().iter().enumerate() {
            sw::draw_swatch_chip(g, l.swatches[i], *c, chosen == Some(*c), self.hover_preset == Some(i), pad && self.focus == Focus::Preset(i), true);
        }
        g.rrect(l.preview, 8.0, SLATE_HI);
        g.stroke(l.preview, 8.0, 1.0, STEEL);
        let chip = Rect::new(l.preview.x + 8.0, l.preview.y + if dye { 6.0 } else { 7.0 }, 44.0, 28.0);
        g.rrect(chip, 6.0, sw::rgb_color(rgb));
        g.stroke(chip, 6.0, 1.2, Color::rgba(0xFFFFFF, 70));
        let label = match (dye, chosen) {
            (true, Some(_)) => format!("Dyed  {}", sw::rgb_to_hex(rgb)),
            (true, None) => format!("Original  {}", sw::rgb_to_hex(rgb)),
            (false, Some(c)) => match self.presets().iter().find(|(_, p)| *p == c) {
                Some((n, _)) => format!("{n}  {}", sw::rgb_to_hex(c)),
                None => format!("Custom  {}", sw::rgb_to_hex(c)),
            },
            (false, None) => "Default Grillz Finish".to_string(),
        };
        g.text_in(&label, Rect::new(chip.right() + 12.0, l.preview.y, l.preview.w - 72.0, l.preview.h), 14.0, Weight::Semibold, IVORY, Align::Left);
        button(g, l.button, if dye { "Original colour" } else { "Reset to Default" }, self.hover_bottom || (pad && self.focus == Focus::Bottom));
    }
}

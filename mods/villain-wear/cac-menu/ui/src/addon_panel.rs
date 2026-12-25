//! Generic external add-on customizer panel: spectrum colour wheel, up to 10 hover-preview preset swatches,
//! 3 sliders, optional opt-in gate button, and Reset button backed by `cac_body_pure::addon_panel`.

use cac_body_pure::addon_panel::{self as ap, PanelValues};

use crate::app::Key;
use crate::canvas::{Color, Rect};
use crate::gfx::{Align, Gfx};
use crate::page::{Env, Page, Panel, Pointer};
use crate::spectrum_wheel::{self as sw, GridSpec, WheelGeo, WheelPart};
use crate::text::Weight;
use crate::theme::*;

const PAD: f32 = 16.0;
const MAX_SWATCHES: usize = 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Drag {
    Wheel(WheelPart),
    Slider(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Focus {
    Preset(usize),
    Slider(usize),
    Reset,
}

pub struct AddonPanel {
    last_idx: Option<usize>,
    hue: f32,
    sat: f32,
    val: f32,
    drag: Option<Drag>,
    hover_preset: Option<usize>,
    hover_reset: bool,
    focus: Focus,
}

impl Default for AddonPanel {
    fn default() -> Self {
        Self::new()
    }
}

struct Lay {
    header: Rect,
    wheel: WheelGeo,
    swatch_rects: Vec<Rect>,
    sliders: [Rect; 3],
    reset: Rect,
}

fn lay(view: Rect, preset_count: usize) -> Lay {
    let x = view.x + PAD;
    let w = (view.w - 2.0 * PAD).max(260.0);
    let header = Rect::new(x, view.y + 8.0, w, 24.0);
    let spec = GridSpec { split: 460.0, lw: (0.44, 240.0), r: (72.0, 114.0), gap: 8.0, chip: (30.0, 28.0), head: 20.0 };
    let grid = sw::preset_grid(x, w, header.bottom() + 10.0, preset_count.min(MAX_SWATCHES), &spec);
    let top = grid.swatches.last().map_or(grid.top, |r| r.bottom() + 20.0);
    let sliders = [0.0, 1.0, 2.0].map(|k| Rect::new(grid.x, top + 48.0 * k, grid.w, 22.0));
    let reset = Rect::new(grid.x, sliders[2].bottom() + 18.0, grid.w.min(180.0), 34.0);
    Lay { header, wheel: grid.wheel, swatch_rects: grid.swatches, sliders, reset }
}

impl AddonPanel {
    pub fn new() -> Self {
        Self {
            last_idx: None,
            hue: 10.0,
            sat: 0.45,
            val: 0.70,
            drag: None,
            hover_preset: None,
            hover_reset: false,
            focus: Focus::Preset(0),
        }
    }

    fn ensure_panel(&mut self, idx: usize) {
        if self.last_idx != Some(idx) {
            if let Some(prev) = self.last_idx {
                ap::ui_hover(prev, None);
            }
            self.last_idx = Some(idx);
            self.drag = None;
            self.hover_preset = None;
            self.hover_reset = false;
            if let Some(st) = ap::lock().get(idx) {
                let cur = st.value.unwrap_or(st.spec.defaults);
                let (h, s, v) = sw::rgb_to_hsv(cur.rgb, 10.0);
                self.hue = h;
                self.sat = s;
                self.val = v;
                self.focus = if st.spec.presets.is_empty() { Focus::Slider(0) } else { Focus::Preset(0) };
            }
        }
    }

    fn sync_hsv(&mut self, cur: PanelValues) {
        let (h, s, v) = sw::rgb_to_hsv(cur.rgb, self.hue);
        self.hue = h;
        self.sat = s;
        self.val = v;
    }

    fn current(idx: usize) -> Option<PanelValues> {
        ap::lock().get(idx).map(|st| st.value.unwrap_or(st.spec.defaults))
    }

    fn slider(cur: &mut PanelValues, k: usize) -> &mut u8 {
        match k {
            0 => &mut cur.s0,
            1 => &mut cur.s1,
            _ => &mut cur.s2,
        }
    }

    fn slider_val(r: Rect, mx: f32) -> u8 {
        if r.w <= 1.0 {
            return 50;
        }
        (((mx - r.x) / r.w).clamp(0.0, 1.0) * 100.0).round() as u8
    }

    fn state(&mut self, idx: usize) -> Option<(bool, bool, PanelValues, Vec<(String, [u8; 3])>)> {
        self.ensure_panel(idx);
        let g = ap::lock();
        let st = g.get(idx)?;
        Some((st.enabled && st.character.is_some(), st.opt_in_gated && st.value.is_none(), st.spec.defaults, st.spec.presets.clone()))
    }

    fn on_pointer(&mut self, idx: usize, view: Rect, mouse: Option<(f32, f32)>, down: bool, click: bool) -> bool {
        let Some((live_ok, gated, defaults, presets)) = self.state(idx) else { return false };
        let n_presets = presets.len().min(MAX_SWATCHES);
        let l = lay(view, n_presets);
        if !down {
            self.drag = None;
        }
        let Some((mx, my)) = mouse else {
            self.hover_preset = None;
            self.hover_reset = false;
            ap::ui_hover(idx, None);
            return false;
        };
        let inside = view.contains(mx, my);
        if !inside && self.drag.is_none() {
            self.hover_preset = None;
            self.hover_reset = false;
            ap::ui_hover(idx, None);
            return false;
        }

        if gated {
            self.hover_preset = None;
            let toggle = Rect::new(l.header.x, l.header.bottom() + 18.0, 290.0, 40.0);
            self.hover_reset = toggle.contains(mx, my);
            ap::ui_hover(idx, None);
            if click && live_ok && self.hover_reset {
                ap::ui_set(idx, Some(defaults));
                return true;
            }
            return inside;
        }

        if click && live_ok {
            if let Some(part) = l.wheel.part_at(mx, my, 4.0) {
                self.drag = Some(Drag::Wheel(part));
            } else if let Some(i) = l.swatch_rects.iter().position(|r| r.contains(mx, my)) {
                if let Some(mut cur) = Self::current(idx) {
                    cur.rgb = presets[i].1;
                    self.sync_hsv(cur);
                    self.focus = Focus::Preset(i);
                    ap::ui_set(idx, Some(cur));
                }
                return true;
            } else if let Some(si) = l.sliders.iter().position(|r| Rect::new(r.x, r.y - 6.0, r.w, r.h + 12.0).contains(mx, my)) {
                self.drag = Some(Drag::Slider(si));
                self.focus = Focus::Slider(si);
            } else if l.reset.contains(mx, my) {
                self.focus = Focus::Reset;
                ap::ui_set(idx, None);
                return true;
            }
        }

        if (down || click) && live_ok {
            if let Some(d) = self.drag {
                if let Some(mut cur) = Self::current(idx) {
                    match d {
                        Drag::Wheel(WheelPart::Ring) => {
                            self.hue = sw::hue_at(mx - l.wheel.cx, my - l.wheel.cy);
                            cur.rgb = sw::hsv_to_rgb(self.hue, self.sat, self.val);
                        }
                        Drag::Wheel(WheelPart::Square) => {
                            (self.sat, self.val) = l.wheel.square_sv(mx, my);
                            cur.rgb = sw::hsv_to_rgb(self.hue, self.sat, self.val);
                        }
                        Drag::Slider(k) => *Self::slider(&mut cur, k) = Self::slider_val(l.sliders[k], mx),
                    }
                    ap::ui_set(idx, Some(cur));
                }
                return true;
            }
        }

        self.hover_preset = l.swatch_rects.iter().position(|r| r.contains(mx, my));
        self.hover_reset = l.reset.contains(mx, my);
        if live_ok {
            if let Some(i) = self.hover_preset {
                if let Some(mut preview) = Self::current(idx) {
                    preview.rgb = presets[i].1;
                    ap::ui_hover(idx, Some(preview));
                }
            } else {
                ap::ui_hover(idx, None);
            }
        }
        inside
    }

    fn on_key(&mut self, idx: usize, k: Key) -> bool {
        let Some((live_ok, gated, defaults, presets)) = self.state(idx) else { return false };
        if !live_ok {
            return false;
        }
        if gated {
            if k == Key::Accept {
                ap::ui_set(idx, Some(defaults));
                return true;
            }
            return false;
        }
        let n_presets = presets.len().min(MAX_SWATCHES);
        match k {
            Key::Reset => {
                ap::ui_set(idx, None);
                true
            }
            Key::Up => {
                self.focus = match self.focus {
                    Focus::Preset(i) if i >= 5 => Focus::Preset(i - 5),
                    Focus::Preset(_) => return false,
                    Focus::Slider(0) => {
                        if n_presets == 0 {
                            return false;
                        }
                        Focus::Preset(if n_presets > 5 { 5 } else { 0 })
                    }
                    Focus::Slider(k) => Focus::Slider(k - 1),
                    Focus::Reset => Focus::Slider(2),
                };
                true
            }
            Key::Down => {
                self.focus = match self.focus {
                    Focus::Preset(i) if i + 5 < n_presets => Focus::Preset(i + 5),
                    Focus::Preset(_) => Focus::Slider(0),
                    Focus::Slider(k) if k < 2 => Focus::Slider(k + 1),
                    Focus::Slider(_) | Focus::Reset => Focus::Reset,
                };
                true
            }
            Key::Left | Key::Right => match self.focus {
                Focus::Preset(i) if k == Key::Left && i % 5 > 0 => {
                    self.focus = Focus::Preset(i - 1);
                    true
                }
                Focus::Preset(i) if k == Key::Right && i % 5 < 4 && i + 1 < n_presets => {
                    self.focus = Focus::Preset(i + 1);
                    true
                }
                Focus::Slider(si) => {
                    if let Some(mut cur) = Self::current(idx) {
                        let v = Self::slider(&mut cur, si);
                        *v = if k == Key::Left { v.saturating_sub(5) } else { (*v + 5).min(100) };
                        ap::ui_set(idx, Some(cur));
                    }
                    true
                }
                _ => false,
            },
            Key::Accept => match self.focus {
                Focus::Preset(i) if i < n_presets => {
                    if let Some(mut cur) = Self::current(idx) {
                        cur.rgb = presets[i].1;
                        self.sync_hsv(cur);
                        ap::ui_set(idx, Some(cur));
                    }
                    true
                }
                Focus::Reset => {
                    ap::ui_set(idx, None);
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }

    fn paint(&self, idx: usize, g: &mut Gfx, view: Rect, pad: bool) {
        let Some(shared) = ap::lock().get(idx).cloned() else {
            return;
        };
        let n_presets = shared.spec.presets.len().min(MAX_SWATCHES);
        let l = lay(view, n_presets);
        let live = shared.enabled && shared.character.is_some();
        let active = shared.value;
        let cur = active.unwrap_or(shared.spec.defaults);
        let (h, s, v) = if self.drag.is_some() && self.last_idx == Some(idx) {
            (self.hue, self.sat, self.val)
        } else if let Some(val) = active {
            sw::rgb_to_hsv(val.rgb, self.hue)
        } else {
            sw::rgb_to_hsv(cur.rgb, self.hue)
        };

        let title = if !shared.enabled {
            format!("{} requires texture_override = on", shared.spec.chip)
        } else if let Some(who) = &shared.character {
            match active {
                Some(st) => format!("{who} — {}  {}  (Wear saves)", shared.spec.title_active, sw::rgb_to_hex(st.rgb)),
                None => format!("{who} — {}", shared.spec.title_prompt),
            }
        } else {
            format!("{} is unavailable for this character", shared.spec.chip)
        };
        g.text(&title, l.header.x, l.header.y, 13.0, Weight::Semibold, if live { IVORY } else { MIST_DIM });

        if shared.opt_in_gated && active.is_none() {
            let toggle = Rect::new(l.header.x, l.header.bottom() + 18.0, 290.0, 40.0);
            g.rrect(toggle, 8.0, if self.hover_reset { STEEL_HI } else { STEEL });
            if pad {
                g.stroke(toggle, 8.0, 1.5, CHAMPAGNE_HI);
            }
            let lbl = shared.spec.opt_in_label.as_deref().unwrap_or("Enable");
            g.text_in(lbl, toggle, 13.0, Weight::Semibold, IVORY, Align::Center);
            return;
        }

        sw::draw_wheel(g, l.wheel, h, s, v, live, true, false);

        if !l.swatch_rects.is_empty() {
            let swatch_hdr = Rect::new(l.swatch_rects[0].x, l.swatch_rects[0].y - 18.0, 220.0, 16.0);
            let hovered_name = self.hover_preset.and_then(|i| shared.spec.presets.get(i)).map(|p| p.0.as_str());
            let hdr_lbl = match hovered_name {
                Some(n) => format!("{} — {n}", shared.spec.swatch_header),
                None => shared.spec.swatch_header.clone(),
            };
            g.text(&hdr_lbl, swatch_hdr.x, swatch_hdr.y, 12.0, Weight::Semibold, MIST_DIM);

            for (i, &r) in l.swatch_rects.iter().enumerate() {
                let rgb = shared.spec.presets[i].1;
                let selected = active.is_some_and(|val| val.rgb == rgb);
                let hovered = self.hover_preset == Some(i);
                let focused = pad && self.focus == Focus::Preset(i);
                sw::draw_swatch_chip(g, r, rgb, selected, hovered, focused, live);
            }
        }

        for (si, val) in [cur.s0, cur.s1, cur.s2].into_iter().enumerate() {
            let (label, r) = (&shared.spec.slider_labels[si], l.sliders[si]);
            let focused = pad && self.focus == Focus::Slider(si);
            g.text(label, r.x, r.y - 18.0, 12.0, Weight::Semibold, if focused { CHAMPAGNE } else { MIST_DIM });
            let pct = format!("{val}%");
            g.text_in(&pct, Rect::new(r.x, r.y - 20.0, r.w, 18.0), 12.0, Weight::Semibold, if live { IVORY } else { MIST_DIM }, Align::Right);

            let track = Rect::new(r.x, r.y + r.h * 0.5 - 4.0, r.w, 8.0);
            g.rrect(track, 4.0, STEEL_HI);
            let t = f32::from(val.min(100)) / 100.0;
            let fill_w = (track.w * t).max(0.0);
            if fill_w > 0.5 {
                let fill_col = if live { sw::rgb_color(cur.rgb) } else { MIST_DIM };
                g.rrect(Rect::new(track.x, track.y, fill_w, track.h), 4.0, fill_col);
            }
            let kx = track.x + fill_w;
            g.circle(kx, r.y + r.h * 0.5, 7.0, if focused { CHAMPAGNE_HI } else { Color::rgb(0xF5F5F8) });
        }

        let reset_foc = pad && self.focus == Focus::Reset;
        let bg = if !live || active.is_none() {
            STEEL
        } else if self.hover_reset || reset_foc {
            STEEL_HI
        } else {
            STEEL
        };
        g.rrect(l.reset, 8.0, bg);
        if reset_foc {
            g.stroke(l.reset, 8.0, 1.5, CHAMPAGNE_HI);
        }
        g.text_in(
            "Reset to Default",
            l.reset,
            13.0,
            Weight::Semibold,
            if live && active.is_some() { IVORY } else { MIST_DIM },
            Align::Center,
        );
    }
}

impl Panel for AddonPanel {
    fn takes(&self, k: Key) -> bool {
        matches!(k, Key::Up | Key::Down | Key::Left | Key::Right | Key::Accept | Key::Reset)
    }

    fn key(&mut self, _view: Rect, env: &Env, k: Key) -> bool {
        let Page::Addon(idx) = env.page else { return false };
        self.on_key(idx, k)
    }

    fn pointer(&mut self, view: Rect, env: &Env, p: Pointer) -> (bool, bool) {
        let Page::Addon(idx) = env.page else { return (false, false) };
        let used = self.on_pointer(idx, view, p.mouse, p.down, p.click);
        (used, used)
    }

    fn draw(&self, g: &mut Gfx, view: Rect, env: &Env, pad: bool) {
        if let Page::Addon(idx) = env.page {
            self.paint(idx, g, view, pad);
        }
    }

    fn leave(&mut self) {
        self.drag = None;
        self.hover_preset = None;
        self.hover_reset = false;
        if let Some(prev) = self.last_idx {
            ap::ui_hover(prev, None);
        }
    }
}

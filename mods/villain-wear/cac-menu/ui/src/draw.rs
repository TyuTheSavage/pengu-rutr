//! Drawing the shell and the browser screens from the state `App` computed this frame (`Geo`, `Hit`, `View`).

use cac_core::TryOnStatus;

use crate::app::*;
use crate::canvas::{Color, Rect};
use crate::gfx::{Align, Gfx};
use crate::page::Page;
use crate::model_confirm::ConfirmButton;
use crate::icons::{category_icon, icon, Icon};
use crate::models::{colour_of, is_swatch_category, swatch_of, variation_summary, with_game_colour, Pattern, Swatch};
use crate::text::Weight;
use crate::theme::*;
use crate::thumbs::{ImageKind, Plate};

/// Step of the clock the looping card animations read (~30 fps), see `anim_now`.
const ANIM_STEP_MS: u64 = 33;

impl App {
    pub(crate) fn tone_colour(t: Tone) -> Color {
        match t {
            Tone::Neutral => MIST_DIM,
            Tone::Active => CHAMPAGNE,
            Tone::Good => SUCCESS,
            Tone::Warn => WARNING,
            Tone::Bad => DANGER,
        }
    }

    pub(crate) fn model_name_of(&self, p: cac_core::Piece) -> String {
        self.backend.catalog().get(p.item).map(|i| i.display()).unwrap_or_else(|| format!("Item {:08X}", p.item))
    }

    /// The one line the status bar shows. A problem the session reports always wins over a transient note;
    /// otherwise a note first, then the session's state in plain words, with the words for the device in use.
    pub(crate) fn status_line(&self) -> (String, Tone) {
        let named = |p: &cac_core::Piece| self.model_name_of(*p);
        let back = match self.device {
            Device::Mouse => "right click",
            Device::Pad => "B",
        };
        let severe = match &self.view.status {
            TryOnStatus::Failed(_) => Some(("Couldn't try that on. Your look is unchanged.".to_string(), Tone::Bad)),
            TryOnStatus::RestoreFailed => Some((format!("Couldn't put your look back. Use {back} to try again."), Tone::Bad)),
            TryOnStatus::Unverified => Some((format!("Couldn't confirm your look. Use {back} to try again."), Tone::Bad)),
            TryOnStatus::Faulted => Some(("Villain Wear stopped after an error. Details are in villain-wear.log.".to_string(), Tone::Bad)),
            _ => None,
        };
        if let Some(s) = severe {
            return s;
        }
        if let Some((s, t, _)) = &self.note {
            return (s.clone(), *t);
        }
        match &self.view.status {
            TryOnStatus::Idle => ("Hover a piece to try it on. Nothing sticks until you keep it.".into(), Tone::Neutral),
            TryOnStatus::Waiting(p) => (format!("Trying on {}", named(p)), Tone::Active),
            TryOnStatus::Loading(p) => (format!("Trying on {}...", named(p)), Tone::Active),
            TryOnStatus::Previewing(p) => (format!("Previewing {}", named(p)), Tone::Active),
            TryOnStatus::Peeking => ("Showing your look from before".into(), Tone::Active),
            TryOnStatus::Suspended => ("Waiting for the title to finish loading...".into(), Tone::Neutral),
            s => (s.label().unwrap_or("").into(), Tone::Neutral),
        }
    }

    fn keycap(&self, g: &mut Gfx, x: f32, y: f32, label: &str) -> f32 {
        let w = (g.text_w(label, T_CAPTION, Weight::Semibold) + 20.0).max(34.0);
        let r = Rect::new(x, y, w, 26.0);
        g.rrect(r, 7.0, STEEL);
        g.stroke(r, 7.0, 1.5, STEEL_HI);
        g.text_in(label, r, T_CAPTION, Weight::Semibold, IVORY, Align::Center);
        w
    }

    /// The controls, both at once (mixed input works): the keyboard and mouse row on top, the controller row under
    /// it, with the controller's own button names (Xbox or PlayStation).
    fn hints(&self, g: &mut Gfx, left: f32, right: f32, bar_y: f32) {
        // on a card with variations A opens its strip first; inside the strip B returns to the grid
        let on_variations = self.area().is_some() && matches!(self.cursor(), Hit::Card(_)) && self.results.get(self.focus).is_some_and(|&m| self.opens_strip(m));
        let mouse_on_variations = matches!(self.hit, Hit::Card(i) if self.results.get(i).is_some_and(|&m| self.opens_strip(m)));
        let in_strip = self.area().is_some() && self.in_strip();
        let open = self.strip_for.is_some() && self.area().is_some();
        let keep = if in_strip { "Keep" } else if on_variations || mouse_on_variations { "Variations" } else { "Keep" };
        let back = if in_strip || open { "Close" } else { "Revert" };
        let mut kb: Vec<(&str, &str)> = vec![("Click / Enter", keep), ("Hold click", "Combine"), ("Right click / Esc", back), ("[ ]", "Undo / Redo"), ("Shift+\\", "Wear"), ("Tab", "Tabs")];
        if let Some(key) = &self.toggle_key {
            kb.push((key, "Close"));
        }
        let b = |x: PadButton| pad_label(self.pad_style, x);
        let close = self.toggle_pad.iter().map(|&x| b(x)).collect::<Vec<_>>().join("+");
        let tabs = format!("{} {}", b(PadButton::Lb), b(PadButton::Rb));
        let undo = format!("{} {}", b(PadButton::X), b(PadButton::Y));
        let hold_a = format!("Hold {}", b(PadButton::A));
        let hold_menu = format!("Hold {}", b(PadButton::Menu));
        let mut pad: Vec<(&str, &str)> = vec![(b(PadButton::A), keep), (&hold_a, "Combine"), (b(PadButton::B), back), (&undo, "Undo / Redo"), (&hold_menu, "Wear"), (&tabs, "Tabs"), (b(PadButton::View), "Categories")];
        if !close.is_empty() {
            pad.push((&close, "Close"));
        }
        // the Wear hint goes first when a row would run past the shell's left edge (small window, large scale)
        for row in [&mut kb, &mut pad] {
            if Self::hint_row_w(g, row) > right - left {
                row.retain(|(_, l)| *l != "Wear");
            }
        }
        self.hint_row(g, right, bar_y + 6.0, &kb);
        self.hint_row(g, right, bar_y + 36.0, &pad);
    }

    fn hint_row_w(g: &Gfx, items: &[(&str, &str)]) -> f32 {
        let mut total = 0.0;
        for (k, l) in items {
            total += (g.text_w(k, T_CAPTION, Weight::Semibold) + 20.0).max(34.0) + 8.0 + g.text_w(l, T_CAPTION + 1.0, Weight::Regular) + 22.0;
        }
        total
    }

    fn hint_row(&self, g: &mut Gfx, right: f32, y: f32, items: &[(&str, &str)]) {
        // measure first, draw right-aligned
        let total = Self::hint_row_w(g, items);
        let mut x = right - total + 22.0;
        for (k, l) in items {
            let w = self.keycap(g, x, y, k);
            g.text(l, x + w + 8.0, y + 3.0, T_CAPTION + 1.0, Weight::Regular, MIST);
            x += w + 8.0 + g.text_w(l, T_CAPTION + 1.0, Weight::Regular) + 22.0;
        }
    }

    fn button(&self, g: &mut Gfx, r: Rect, label: &str, ic: Icon, enabled: bool, hover: bool, primary: bool) {
        let (bg, fg) = if primary {
            if enabled { (if hover { CHAMPAGNE_HI } else { CHAMPAGNE }, GRAPHITE) } else { (STEEL.faded(0.55), MIST_DIM) }
        } else if enabled {
            (if hover { STEEL_HI } else { STEEL }, IVORY)
        } else {
            (STEEL.faded(0.55), MIST_DIM)
        };
        g.rrect(r, RADIUS, bg);
        if r.w <= ICON_BTN_W + 0.5 {
            icon(g, ic, r.x + r.w / 2.0, r.y + r.h / 2.0, 24.0, fg);
            return;
        }
        icon(g, ic, r.x + 28.0, r.y + r.h / 2.0, 24.0, fg);
        g.text_in(label, Rect::new(r.x + 52.0, r.y, r.w - 52.0 - 14.0, r.h), T_BODY, Weight::Semibold, fg, Align::Left);
    }

    pub(crate) fn draw(&self, g: &mut Gfx) {
        self.draw_base(g);
        // the stage stays in its own columns (the camera row can be wider than the centre at some sizes; the rail and
        // panel cover it there), then the panels and their shadows over it: the rest of them is in the base layer
        let (a, b) = self.centre_columns(g);
        g.cv.set_clip(Rect::new(a, 0.0, b - a, g.cv.h as f32));
        self.draw_viewport(g);
        g.cv.set_clip(Rect::new(a, 0.0, b - a, g.cv.h as f32));
        self.draw_chrome(g);
        g.cv.reset_clip();
        self.draw_rail(g);
        match self.tab {
            _ if self.area().is_some() => self.draw_browser(g),
            Tab::Looks => self.draw_looks(g),
            Tab::Body if !crate::body_panel::enabled() => self.draw_locked_sliders(g, "Body", "Shape and proportions", &["Height", "Torso", "Shoulders", "Arms", "Waist", "Hips", "Legs", "Chest"]),
            Tab::Face if !crate::body_panel::face_enabled() => {
                self.header(g, "Face", "Each feature is its own control");
                let r = self.face_notice_rect(self.page_panel());
                g.rrect(r, RADIUS, WARNING.faded(0.12));
                g.stroke(r, RADIUS, 1.5, WARNING.faded(0.5));
                icon(g, Icon::Lock, r.x + 36.0, r.y + 46.0, 28.0, WARNING);
                g.paragraph("Face editing is not available yet", Rect::new(r.x + 72.0, r.y + 16.0, r.w - 96.0, 60.0), T_BODY, Weight::Regular, IVORY, 3);
            }
            Tab::Character => self.draw_character(g),
            _ => {
                if let Some(p) = self.tab_page() {
                    let (title, sub) = self.pages.get(p).header();
                    self.header(g, title, sub);
                    self.draw_page(g, p);
                }
            }
        }
        // the studio panel is docked to the right (over the browser panel and the right third of the stage)
        self.studio_panel_slot(g);
        self.model_browser_slot(g);
        self.draw_top_bar(g);
        self.draw_status(g);
        self.draw_wear_confirm(g);
        self.draw_target_confirm(g);
        if self.overlay && !self.system_cursor {
            if let Some((mx, my)) = self.mouse_px {
                self.draw_pointer(g, mx / self.scale, my / self.scale);
            }
        }
        if let Some((text, x, y)) = &self.tooltip {
            let w = g.text_w(text, T_CAPTION, Weight::Regular) + 24.0;
            let r = Rect::new(*x, *y, w, 36.0);
            g.rrect(r, 8.0, GRAPHITE);
            g.stroke(r, 8.0, 1.5, STEEL_HI);
            g.text_in(text, r, T_CAPTION, Weight::Regular, MIST, Align::Center);
        }
    }

    /// The Wear confirm card over everything (owner 12-10: "Wear this look? Your character's outfit changes."). Wear is
    /// focused when it opens: A wears, B cancels. Nothing while it is not shown.
    fn draw_wear_confirm(&self, g: &mut Gfx) {
        let Some(focus) = self.wear_confirm_focus() else { return };
        let closing = self.wear_card_for_close();
        let (title, body, no) = if closing {
            ("Wear this look before leaving?", "Wear puts it on your character. Just exit leaves your character unchanged. Esc / B stays in the menu.", "Just exit")
        } else {
            ("Wear this look?", "Your character's outfit changes.", "Cancel")
        };
        let b = |x: PadButton| pad_label(self.pad_style, x);
        // closing: both buttons answer with A on the focused one; B / Esc stays in the menu
        let (wear, cancel) = match (self.device == Device::Pad, closing) {
            (true, false) => (format!("Wear ({})", b(PadButton::A)), format!("Cancel ({})", b(PadButton::B))),
            _ => ("Wear".to_string(), no.to_string()),
        };
        self.draw_confirm_card(g, focus, CHAMPAGNE, (title, body), 4, [(cancel.as_str(), STEEL, STEEL_HI, IVORY), (wear.as_str(), CHAMPAGNE, CHAMPAGNE_HI, GRAPHITE)]);
    }

    fn draw_confirm_card(&self, g: &mut Gfx, focus: ConfirmButton, edge: Color, text: (&str, &str), lines: usize, buttons: [(&str, Color, Color, Color); 2]) {
        g.rrect(Rect::new(0.0, 0.0, self.geo.w, self.geo.h), 0.0, Color::rgba(0, 150));
        let hover = match self.hit {
            Hit::Confirm(b) => Some(b),
            _ => None,
        };
        crate::model_confirm::draw(g, &self.wear_confirm_layout(), text, edge, lines, buttons, focus, hover);
    }

    /// The canvas columns that hold the stage (every pixel the centre rect touches), in whole pixels.
    fn centre_columns(&self, g: &Gfx) -> (f32, f32) {
        let c = self.geo.centre;
        let a = (c.x * g.s).floor().max(0.0);
        // a window narrower than the rail and panel leaves no stage (negative width): an empty range, so the bands
        // either side never overlap and nothing is drawn twice
        (a, (c.right() * g.s).ceil().min(g.cv.w as f32).max(a))
    }

    /// The panel and the rail with their shadows, under whatever clip is set.
    fn draw_chrome(&self, g: &mut Gfx) {
        let geo = &self.geo;
        // panels: 92% opaque with a soft edge, never over the character
        g.shadow(geo.panel, 0.0, 36.0, 0.0, Color::rgba(0, 150));
        g.rrect(geo.panel, 0.0, SLATE.with_alpha(235));
        g.shadow(geo.rail, 0.0, 30.0, 0.0, Color::rgba(0, 120));
        g.rrect(geo.rail, 0.0, SLATE.with_alpha(240));
        // the sunset wash over both, top to bottom of the canvas so rail and panel read as one gradient
        for r in [geo.rail, geo.panel] {
            let (t0, t1) = (r.y / geo.h.max(1.0), r.bottom() / geo.h.max(1.0));
            let at = |t: f32| SUNSET_TOP.mix(SUNSET_BOTTOM, t).with_alpha((SUNSET_TOP_ALPHA as f32 + (SUNSET_BOTTOM_ALPHA as f32 - SUNSET_TOP_ALPHA as f32) * t) as u8);
            g.rrect_grad(r, 0.0, at(t0), at(t1));
        }
        // On ultrawide screens where the shell floats inside the viewport, frame the outer edges cleanly.
        if geo.rail.x > 0.5 {
            g.rrect(Rect::new(geo.rail.x, geo.rail.y, 2.0, geo.rail.h), 0.0, STEEL);
            g.rrect(Rect::new(geo.panel.right() - 2.0, geo.panel.y, 2.0, geo.panel.h), 0.0, STEEL);
        }
    }

    /// The layer under everything that only changes with the canvas size, scale, mode and layout: drawn once, then
    /// copied in each frame. It holds the clear, the stage backdrop, and the panel and rail with their shadows outside
    /// the stage's columns. The stage (figure, labels, camera row) is drawn only inside those columns, and the panels'
    /// shadows are drawn over it there each frame (`draw`), so every pixel sees the same order as drawing it all.
    fn draw_base(&self, g: &mut Gfx) {
        let geo = &self.geo;
        let key: BaseKey = (g.cv.w, g.cv.h, g.s.to_bits(), self.overlay, geo.rail, geo.panel, geo.centre);
        let mut base = self.base.borrow_mut();
        if let Some((k, px)) = base.as_ref() {
            if *k == key && px.len() == g.cv.px.len() {
                g.cv.px.copy_from_slice(px);
                return;
            }
        }
        g.clear(if self.overlay { Color::rgba(0, 0) } else { GRAPHITE });
        if !self.overlay {
            // a soft pool of light behind the character; the real scene shows through in the title
            g.rrect_grad(geo.centre, 0.0, Color::rgb(0x1B1E24), Color::rgb(0x0F1114));
        }
        let (a, b) = self.centre_columns(g);
        let (w, h) = (g.cv.w as f32, g.cv.h as f32);
        for band in [Rect::new(0.0, 0.0, a, h), Rect::new(b, 0.0, w - b, h)] {
            if band.w > 0.0 {
                g.cv.set_clip(band);
                self.draw_chrome(g);
            }
        }
        g.cv.reset_clip();
        match base.as_mut() {
            Some((k, px)) if px.len() == g.cv.px.len() => {
                *k = key;
                px.copy_from_slice(&g.cv.px);
            }
            _ => *base = Some((key, g.cv.px.clone())),
        }
    }

    /// The studio's own pointer (the title's is unusable while the studio owns input).
    fn draw_pointer(&self, g: &mut Gfx, x: f32, y: f32) {
        let s = g.s;
        let u = 1.0;
        let pts = [(0.0, 0.0), (0.0, 22.0 * u), (5.5 * u, 17.0 * u), (9.5 * u, 26.0 * u), (13.0 * u, 24.5 * u), (9.0 * u, 16.0 * u), (16.0 * u, 16.0 * u)];
        let shadow: Vec<(f32, f32)> = pts.iter().map(|p| ((x + p.0 + 1.5) * s, (y + p.1 + 2.0) * s)).collect();
        g.cv.fill_poly(&shadow, Color::rgba(0, 110));
        let edge: Vec<(f32, f32)> = pts.iter().map(|p| ((x + p.0 - 1.2) * s, (y + p.1 - 1.2) * s)).collect();
        let body: Vec<(f32, f32)> = pts.iter().map(|p| ((x + p.0) * s, (y + p.1) * s)).collect();
        g.cv.fill_poly(&edge, GRAPHITE);
        g.cv.fill_poly(&body, IVORY);
    }

    fn draw_top_bar(&self, g: &mut Gfx) {
        let geo = &self.geo;
        let bar = Rect::new(0.0, 0.0, geo.w, TOP_BAR_H);
        g.shadow(bar, 0.0, 24.0, 4.0, Color::rgba(0, 130));
        g.rrect(bar, 0.0, SLATE);
        // the side bars' sunset wash, on the same canvas-high scale so the bar flows into the rail and panel below
        let at = |t: f32| SUNSET_TOP.mix(SUNSET_BOTTOM, t).with_alpha((SUNSET_TOP_ALPHA as f32 + (SUNSET_BOTTOM_ALPHA as f32 - SUNSET_TOP_ALPHA as f32) * t) as u8);
        g.rrect_grad(bar, 0.0, at(0.0), at(TOP_BAR_H / geo.h.max(1.0)));
        g.rrect(Rect::new(0.0, TOP_BAR_H - 2.0, geo.w, 2.0), 0.0, STEEL);
        // the logo, title and look chip sit centred in the bar (compact UI: the bar is 80 high, was 96)
        let (sx, _) = crate::theme::shell_bounds(geo.w, geo.h);
        let dy = (TOP_BAR_H - 96.0) / 2.0;
        let mark = Rect::new(sx + PAD, 24.0 + dy, 48.0, 48.0);
        g.rrect_grad(mark, 12.0, CHAMPAGNE_HI, CHAMPAGNE);
        g.text_in("VW", mark, T_BODY, Weight::Semibold, GRAPHITE, Align::Center);
        g.text("VILLAIN WEAR", sx + PAD + 62.0, 20.0 + dy, T_SECTION, Weight::Semibold, IVORY);
        let byline = crate::app::version().map_or_else(|| "BY VILLAIN (VILLAIN-GH)".to_string(), |v| format!("v{v}  \u{b7}  BY VILLAIN (VILLAIN-GH)"));
        g.text(&byline, sx + PAD + 62.0, 52.0 + dy, T_CAPTION, Weight::Regular, MIST_DIM);
        // current look and its state
        let lx = sx + self.geo.rail.w.max(RAIL_W) + 40.0;
        g.text(&self.lead.look_name, lx, 28.0 + dy, T_SECTION, Weight::Semibold, IVORY);
        let nw = g.text_w(&self.lead.look_name, T_SECTION, Weight::Semibold);
        let (chip, tone) = self.look_chip();
        let col = Self::tone_colour(tone);
        let cw = g.text_w(chip, T_CAPTION, Weight::Semibold) + 36.0;
        let cr = Rect::new(lx + nw + 18.0, 30.0 + dy, cw, 34.0);
        g.rrect(cr, 17.0, col.faded(0.18));
        g.circle(cr.x + 16.0, cr.y + 17.0, 4.0, col);
        g.text_in(chip, Rect::new(cr.x + 26.0, cr.y, cr.w - 26.0, cr.h), T_CAPTION, Weight::Semibold, col, Align::Left);
        // actions
        for (b, r0) in &geo.btns {
            let hover = self.hit == Hit::Btn(*b);
            // pressed: in for a moment (nudged down, darker), then lit, fading over a second
            let age = self.btn_flash.filter(|(fb, _)| fb == b).map(|(_, t)| self.now.saturating_sub(t));
            let pressed = age.is_some_and(|a| a < BTN_PRESS_MS);
            let lit = age.map_or(0.0, |a| 1.0 - (a as f32 / BTN_LIT_MS as f32).min(1.0));
            let r = &if pressed { Rect::new(r0.x + 1.0, r0.y + 2.0, r0.w - 2.0, r0.h - 2.0) } else { *r0 };
            match b {
                Btn::Undo => self.button(g, *r, "Undo", Icon::Undo, self.can_undo(), hover, false),
                Btn::Redo => self.button(g, *r, "Redo", Icon::Redo, self.can_redo(), hover, false),
                Btn::Reset => self.button(g, *r, "Reset", Icon::Reset, self.can_reset(), hover, false),
                Btn::Clean => self.button(g, *r, "Clean", Icon::Clean, true, hover, false),
                Btn::Save => self.button(g, *r, "Save custom outfit", Icon::Save, self.can_save(), hover, false),
                Btn::Wear => {
                    g.rrect(*r, RADIUS, if hover { WEAR_HI } else { WEAR });
                    icon(g, Icon::Hanger, r.x + 28.0, r.y + r.h / 2.0, 24.0, GRAPHITE);
                    g.text_in("Wear", Rect::new(r.x + 52.0, r.y, r.w - 52.0 - 14.0, r.h), T_BODY, Weight::Semibold, GRAPHITE, Align::Left);
                }
                Btn::RandomLook => self.button(g, *r, "Random look", Icon::Dice, true, hover, false),
                Btn::RandomCharacter => self.button(g, *r, "Random character", Icon::Dice, true, hover, false),
            }
            if pressed {
                g.rrect(*r, RADIUS, Color::rgba(0, 70));
            }
            if lit > 0.0 {
                g.rrect(*r, RADIUS, CHAMPAGNE.with_alpha((lit * 70.0) as u8));
                g.stroke(r.inset(-3.0), RADIUS + 3.0, 3.0, CHAMPAGNE_HI.with_alpha((lit * 255.0) as u8));
            }
        }
        if let Some((_, r)) = geo.btns.iter().find(|(b, _)| self.ring(Hit::Btn(*b))) {
            g.stroke(r.inset(-3.0), RADIUS + 3.0, 3.0, CHAMPAGNE_HI);
        }
    }

    fn draw_rail(&self, g: &mut Gfx) {
        for (i, r) in self.geo.tabs.iter().enumerate() {
            if r.w <= 0.0 {
                continue; // a hidden tab (e.g. add-on not loaded or gated)
            }
            let (tab, fallback, ic) = TABS[i];
            let label = Self::tab_label(tab, fallback);
            let sel = tab == self.tab;
            let hover = self.hit == Hit::Tab(tab);
            if sel {
                g.rrect(*r, RADIUS, SLATE_HI);
                g.rrect(Rect::new(r.x, r.y + 14.0, 5.0, r.h - 28.0), 2.5, CHAMPAGNE);
            } else if hover {
                g.rrect(*r, RADIUS, STEEL.faded(0.55));
            }
            if self.rail_pick == Some(tab) {
                g.stroke(r.inset(-3.0), RADIUS + 3.0, 3.0, CHAMPAGNE_HI);
            }
            let col = if sel { CHAMPAGNE } else if hover { IVORY } else { MIST };
            if self.rail_compact() {
                // icons only (the tooltip names the tab); owner 12-12: no padlocks on Body and Face, both work
                icon(g, ic, r.x + r.w / 2.0, r.y + r.h / 2.0, 30.0, col);
                continue;
            }
            icon(g, ic, r.x + 40.0, r.y + r.h / 2.0, 30.0, col);
            g.text_in(&label, Rect::new(r.x + 76.0, r.y, r.w - 76.0, r.h), T_BODY + 2.0, if sel { Weight::Semibold } else { Weight::Regular }, if sel { IVORY } else { MIST }, Align::Left);
        }
        // with a controller in use, say under the tabs which bumpers switch them
        if self.device == Device::Pad {
            if let Some(last) = self.geo.tabs.iter().rev().find(|r| r.w > 0.0) {
                let x = last.x + if self.rail_compact() { 0.0 } else { 8.0 };
                let mut y = last.bottom() + 16.0;
                let open = self.rail_pick.map(|_| (pad_label(self.pad_style, PadButton::A), "Open"));
                for (k, l) in [(pad_label(self.pad_style, PadButton::Lb), "Tab up"), (pad_label(self.pad_style, PadButton::Rb), "Tab down")].into_iter().chain(open) {
                    if y + 32.0 > self.geo.rail.bottom() {
                        break;
                    }
                    let w = self.keycap(g, x, y, k);
                    if !self.rail_compact() {
                        g.text(l, x + w + 10.0, y + 5.0, T_CAPTION + 1.0, Weight::Regular, MIST);
                    }
                    y += 40.0;
                }
            }
        }
    }

    fn draw_status(&self, g: &mut Gfx) {
        let geo = &self.geo;
        let bar = Rect::new(0.0, geo.h - STATUS_H, geo.w, STATUS_H);
        g.shadow(bar, 0.0, 24.0, -4.0, Color::rgba(0, 130));
        g.rrect(bar, 0.0, GRAPHITE.with_alpha(238));
        g.rrect(Rect::new(0.0, bar.y, geo.w, 1.5), 0.0, CHAMPAGNE.faded(0.45));
        let (text, tone) = self.status_line();
        let col = Self::tone_colour(tone);
        let busy = matches!(self.view.status, TryOnStatus::Loading(_) | TryOnStatus::Restoring | TryOnStatus::Verifying | TryOnStatus::Waiting(_));
        let cy = bar.y + bar.h / 2.0;
        let (sx, sw) = crate::theme::shell_bounds(geo.w, geo.h);
        if busy {
            self.spinner(g, sx + PAD + 14.0, cy, 11.0, col);
        } else {
            g.circle(sx + PAD + 14.0, cy, 6.0, col);
        }
        g.text_in(&text, Rect::new(sx + PAD + 40.0, bar.y, (sw - 1240.0).max(240.0), bar.h), T_BODY, Weight::Regular, IVORY, Align::Left);
        self.hints(g, sx + PAD, sx + sw - PAD, bar.y);
    }

    /// The clock the looping card animations read: stepped to ANIM_STEP_MS (~30 fps) so the frames in between draw the
    /// same picture and the presenter's unchanged-frame skip can drop them.
    pub(crate) fn anim_now(&self) -> u64 {
        self.now / ANIM_STEP_MS * ANIM_STEP_MS
    }

    pub(crate) fn spinner(&self, g: &mut Gfx, cx: f32, cy: f32, r: f32, c: Color) {
        let t = self.anim_now() as f32 / 900.0 * std::f32::consts::TAU;
        for k in 0..8 {
            let a = t + k as f32 * std::f32::consts::TAU / 8.0;
            let fade = 1.0 - k as f32 / 8.0;
            g.circle(cx + r * a.cos(), cy + r * a.sin(), 2.2 + 1.2 * fade, c.faded(0.15 + 0.85 * fade));
        }
    }

    fn draw_page(&self, g: &mut Gfx, p: Page) {
        self.pages.get(p).draw(g, self.geo.grid, &self.page_env(p), self.device == Device::Pad);
    }

    fn header(&self, g: &mut Gfx, title: &str, sub: &str) -> f32 {
        let p = self.geo.panel;
        g.text(title, p.x + PAD, p.y + PAD, T_TITLE, Weight::Semibold, IVORY);
        g.text(sub, p.x + PAD, p.y + PAD + 42.0, T_BODY, Weight::Regular, MIST_DIM);
        p.y + PAD + 90.0
    }

    // ---- browser (Clothing, Hair, Details)

    fn draw_browser(&self, g: &mut Gfx) {
        let geo = &self.geo;
        // search
        let focused = self.search_focus;
        let hov = self.hit == Hit::Search;
        g.rrect(geo.search, RADIUS, if hov || focused { STEEL_HI } else { STEEL });
        if focused {
            g.stroke(geo.search, RADIUS, 2.5, CHAMPAGNE);
        } else if self.ring(Hit::Search) {
            g.stroke(geo.search.inset(-3.0), RADIUS + 3.0, 3.0, CHAMPAGNE_HI);
        }
        icon(g, Icon::Search, geo.search.x + 30.0, geo.search.y + geo.search.h / 2.0, 24.0, if focused { CHAMPAGNE } else { MIST });
        let addon_word = cac_core::addon::tab_label().unwrap_or_else(|| "add-on".to_string());
        let area_word = match self.tab {
            Tab::Hair => "hair",
            Tab::Makeup => "makeup and nails",
            Tab::Headwear => "headwear",
            Tab::Accessories => "accessories",
            Tab::Tattoos => "tattoos",
            Tab::Addon => addon_word.as_str(),
            Tab::Fur => "fur and mascot items",
            _ => "clothing",
        };
        let tr = Rect::new(geo.search.x + 56.0, geo.search.y, geo.search.w - 110.0, geo.search.h);
        if let Some(dr) = geo.garment_dye_btn {
            let active = self.garment_dye_shown();
            let dhov = self.hit == Hit::GarmentDyeBtn;
            let fill = if active {
                CHAMPAGNE.faded(0.28)
            } else if dhov {
                STEEL_HI.mix(CHAMPAGNE, 0.25)
            } else {
                STEEL_HI.mix(CHAMPAGNE, 0.14)
            };
            let r = dr.h / 2.0;
            g.rrect(dr, r, fill);
            g.stroke(dr, r, if active || dhov { 2.0 } else { 1.5 }, CHAMPAGNE);
            if !active {
                let cy = dr.y + dr.h / 2.0;
                g.circle(dr.x + 17.0, cy, 5.5, Color::rgb(0xFF4D6D));
                g.circle(dr.x + 24.5, cy, 5.5, Color::rgb(0x4CC9F0));
                g.circle(dr.x + 20.8, cy - 3.2, 4.8, Color::rgb(0xFFD166));
                g.text_in("Garment Dye", Rect::new(dr.x + 34.0, dr.y, dr.w - 42.0, dr.h), T_CAPTION + 2.0, Weight::Semibold, IVORY, Align::Center);
            } else {
                g.text_in("< Back", dr, T_CAPTION + 2.0, Weight::Semibold, CHAMPAGNE_HI, Align::Center);
            }
        }
        if self.search.is_empty() {
            g.text_in(&format!("Search {area_word}"), tr, T_BODY, Weight::Regular, MIST_DIM, Align::Left);
        } else {
            g.text_in(&self.search, tr, T_BODY, Weight::Regular, IVORY, Align::Left);
        }
        if focused && (self.now / 530) % 2 == 0 {
            let w = if self.search.is_empty() { 0.0 } else { g.text_w(&self.search, T_BODY, Weight::Regular).min(tr.w) };
            g.rrect(Rect::new(tr.x + w + 2.0, geo.search.y + (geo.search.h - 28.0) / 2.0, 2.0, 28.0), 1.0, CHAMPAGNE);
        }
        if !focused && self.search.is_empty() {
            self.keycap(g, geo.search.right() - 50.0, geo.search.y + (geo.search.h - 30.0) / 2.0, "/");
        }
        // chips
        g.clip(Rect::new(geo.chips_clip.x - 2.0, geo.chips_clip.y - 4.0, geo.chips_clip.w + 4.0, geo.chips_clip.h + 8.0));
        for (i, r) in &geo.chips {
            let sel = if *i >= self.cats.len() { self.category.is_none() } else { self.cats.get(*i).is_some_and(|c| Some(&c.0) == self.category.as_ref()) };
            let hover = self.hit == Hit::Chip(*i);
            g.rrect(*r, r.h / 2.0, if sel { CHAMPAGNE } else if hover { STEEL_HI } else { STEEL });
            if self.ring(Hit::Chip(*i)) {
                g.stroke(r.inset(-3.0), 27.0, 3.0, CHAMPAGNE_HI);
            }
            let (name, count) = if *i >= self.cats.len() {
                ("All".to_string(), String::new())
            } else if self.cats[*i].0 == crate::hair_colour_panel::CHIP
                || (self.tab == Tab::Addon && cac_body_pure::addon_panel::find_by_chip(&self.cats[*i].0).is_some())
            {
                (self.cats[*i].0.clone(), String::new())
            } else {
                (self.cats[*i].0.clone(), self.cats[*i].1.to_string())
            };
            let fg = if sel { GRAPHITE } else { IVORY };
            let sz = T_BODY - 2.0;
            let nw = g.text_w(&name, sz, Weight::Semibold);
            // text top: 12 in the old 48-high chip, kept centred in the compact one
            let ty = r.y + (r.h - 24.0) / 2.0;
            // centred: a stretched chip (full rows reach the panel's edge) keeps its label in the middle
            let cw = if count.is_empty() { 0.0 } else { 8.0 + g.text_w(&count, sz, Weight::Regular) };
            let tx = r.x + ((r.w - nw - cw) / 2.0).max(crate::app::CHIP_PAD_X);
            g.text(&name, tx, ty, sz, Weight::Semibold, fg);
            if !count.is_empty() {
                g.text(&count, tx + nw + 8.0, ty, sz, Weight::Regular, if sel { GRAPHITE.faded(0.7) } else { MIST_DIM });
            }
        }
        g.unclip();
        // toggles
        let labels = crate::app::TOGGLE_LABELS;
        let states = [self.fits_body, self.in_look, self.show_unnamed, self.show_unavailable];
        for (i, r) in geo.toggles.iter().enumerate() {
            let on = states[i];
            let hover = self.hit == Hit::Toggle(i);
            g.rrect(*r, 22.0, if on { CHAMPAGNE.faded(0.16) } else if hover { STEEL.faded(0.8) } else { STEEL.faded(0.45) });
            if on {
                g.stroke(*r, 22.0, 1.5, CHAMPAGNE.faded(0.7));
                icon(g, Icon::Check, r.x + 22.0, r.y + r.h / 2.0, 16.0, CHAMPAGNE);
            } else {
                g.ring(r.x + 22.0, r.y + r.h / 2.0, 7.0, 1.5, MIST_DIM);
            }
            g.text_in(labels[i], Rect::new(r.x + 38.0, r.y, r.w - 44.0, r.h), T_CAPTION + 2.0, Weight::Regular, if on { IVORY } else { MIST }, Align::Left);
            if self.ring(Hit::Toggle(i)) {
                g.stroke(r.inset(-3.0), 25.0, 3.0, CHAMPAGNE_HI);
            }
        }
        let n = self.results.len();
        let outfits_chip = self.category.as_deref().is_some_and(crate::models::is_outfit_category);
        let count = if outfits_chip {
            // the Outfits chip counts outfits (its placeholder card is none)
            let k = self.results.iter().filter(|&&m| !self.models[m].items.iter().any(|i| cac_core::outfits::is_placeholder(*i))).count();
            match k {
                0 => "No outfits".to_string(),
                1 => "1 outfit".to_string(),
                _ => format!("{} outfits", group(k)),
            }
        } else {
            // (the None / Default cards are no pieces)
            let n = n - self.results.iter().filter(|&&m| crate::models::is_reset_card(&self.models[m])).count();
            match n {
                0 => "No pieces".to_string(),
                1 => "1 piece".to_string(),
                _ => format!("{} pieces", group(n)),
            }
        };
        if self.backend.catalog().bases().is_empty() && n > 0 {
            // no base table beside the DLL (or none of it loaded): cards group by name only; say so, quietly
            let c = geo.count;
            g.text_in(&count, Rect::new(c.x, c.y, c.w, c.h / 2.0 + 2.0), T_CAPTION, Weight::Regular, MIST_DIM, Align::Right);
            g.text_in("Basic grouping", Rect::new(c.x, c.y + c.h / 2.0, c.w, c.h / 2.0), T_CAPTION - 2.0, Weight::Semibold, WARNING.faded(0.9), Align::Right);
        } else {
            g.text_in(&count, geo.count, T_CAPTION + 2.0, Weight::Regular, MIST_DIM, Align::Right);
        }
        // wearing now
        if let Some(r) = geo.wear_label {
            g.text("WEARING NOW", r.x, r.y + 2.0, T_CAPTION, Weight::Semibold, MIST_DIM);
        }
        for (p, r) in &geo.wear {
            let hover = self.hit == Hit::Wear(*p);
            g.rrect(*r, RADIUS, STEEL);
            let name = self.worn_label(p.item);
            g.text_in(&name, Rect::new(r.x + 14.0, r.y, r.w - 70.0, r.h), T_CAPTION + 2.0, Weight::Regular, IVORY, Align::Left);
            let xr = Rect::new(r.right() - 48.0, r.y + 4.0, 40.0, r.h - 8.0);
            if hover {
                g.rrect(xr, 8.0, DANGER.faded(0.9));
            }
            icon(g, Icon::Close, xr.x + 20.0, xr.y + xr.h / 2.0, 16.0, if hover { GRAPHITE } else { MIST });
            if self.ring(Hit::Wear(*p)) {
                g.stroke(r.inset(-3.0), RADIUS + 3.0, 3.0, CHAMPAGNE_HI);
            }
        }
        if let Some((n, r)) = geo.wear_more {
            let hover = self.hit == Hit::WearMore;
            g.rrect(r, RADIUS, if hover { STEEL_HI } else { STEEL });
            g.text_in(&if n == 0 || self.wear_all { "Show less".to_string() } else { format!("+{n} more") }, r, T_CAPTION + 2.0, Weight::Semibold, CHAMPAGNE, Align::Center);
        }
        // grid
        g.clip(Rect::new(geo.grid.x - 6.0, geo.grid.y - 6.0, geo.grid.w + 12.0, geo.grid.h + 12.0));
        if let Some(p) = self.page() {
            self.draw_page(g, p);
            g.unclip();
            return;
        }
        let swatch_mode = self.category.as_deref().is_some_and(is_swatch_category);
        if self.results.is_empty() {
            let r = geo.grid;
            let msg = if self.search.is_empty() { "Nothing here yet".to_string() } else { format!("Nothing matches \"{}\"", self.search) };
            g.text_in(&msg, Rect::new(r.x, r.y + 40.0, r.w, 36.0), T_SECTION, Weight::Semibold, MIST, Align::Center);
            g.text_in("Try a different word, or clear the search and filters.", Rect::new(r.x, r.y + 84.0, r.w, 30.0), T_BODY, Weight::Regular, MIST_DIM, Align::Center);
            if let Some(b) = geo.empty_btns.first() {
                self.button(g, *b, "Clear search and filters", Icon::Reset, true, self.hit == Hit::ClearSearch, false);
            }
        }
        for (idx, r) in &geo.cards {
            let m = self.results[*idx];
            if swatch_mode {
                self.draw_swatch_tile(g, *idx, m, *r);
            } else {
                self.draw_card(g, *idx, m, *r);
            }
        }
        self.draw_strip(g);
        g.unclip();
        if !swatch_mode && self.thumbs.as_deref().is_some_and(|a| a.has_renders()) {
            // always there when the pictures are renders: a muted line in the margin under the grid
            g.text_in(RENDER_NOTE, Rect::new(geo.grid.x, geo.grid.bottom() + 6.0, geo.grid.w, 20.0), T_CAPTION - 3.0, Weight::Regular, MIST_DIM, Align::Left);
        }
        // scrollbar, and a fade where cards continue above or below the visible part of the grid
        if geo.content_h > geo.grid.h {
            let max = geo.content_h - geo.grid.h;
            let fr = Rect::new(geo.grid.x - 6.0, 0.0, geo.grid.w + 12.0, 28.0);
            if self.scroll > 0.5 {
                g.rrect_grad(Rect::new(fr.x, geo.grid.y - 6.0, fr.w, fr.h), 0.0, SLATE.with_alpha(235), SLATE.with_alpha(0));
            }
            if self.scroll < max - 0.5 {
                g.rrect_grad(Rect::new(fr.x, geo.grid.bottom() + 6.0 - fr.h, fr.w, fr.h), 0.0, SLATE.with_alpha(0), SLATE.with_alpha(235));
            }
            let track = Rect::new(geo.grid.right() + 6.0, geo.grid.y, 12.0, geo.grid.h);
            g.rrect(track, 6.0, STEEL.faded(0.5));
            let th = (geo.grid.h / geo.content_h * track.h).max(36.0);
            let ty = track.y + (self.scroll / max).clamp(0.0, 1.0) * (track.h - th);
            g.rrect(Rect::new(track.x, ty, 12.0, th), 6.0, MIST);
        }
    }

    /// The open card's variations, inline under its row: a notch pointing at the card, the header (the count and the
    /// shown variation's name), Colours (swatches) and Patterns (larger tiles) sections, and the exact identity of the
    /// variation shown. Drawn inside the grid's clip (it scrolls with the cards).
    fn draw_strip(&self, g: &mut Gfx) {
        let geo = &self.geo;
        let (Some(r), Some(m)) = (geo.strip, geo.strip_model) else { return };
        let model = &self.models[m];
        let bg = STEEL.mix(SLATE, 0.35);
        let edge = CHAMPAGNE.faded(0.55);
        let card = self.results.iter().position(|&x| x == m).and_then(|i| geo.cards.iter().find(|(c, _)| *c == i)).map(|x| x.1);
        g.shadow(r, RADIUS, 18.0, 4.0, Color::rgba(0, 90));
        if let Some(c) = card {
            // the open card and its strip read as one piece: a gold outline round the card and a bridge in the strip's
            // colour from the card's foot down into the strip
            g.stroke(c.inset(-1.0), RADIUS + 1.0, 2.0, edge);
            let bridge = Rect::new(c.x + 18.0, c.bottom() - 1.0, c.w - 36.0, r.y - c.bottom() + 2.0);
            g.rrect(bridge, 0.0, bg);
            g.rrect(Rect::new(bridge.x - 2.0, bridge.y, 2.0, bridge.h), 0.0, edge);
            g.rrect(Rect::new(bridge.right(), bridge.y, 2.0, bridge.h), 0.0, edge);
        }
        g.rrect(r, RADIUS, bg);
        g.stroke(r, RADIUS, 1.5, edge);
        if let Some(c) = card {
            // the bridge opens the strip's top edge under the card
            g.rrect(Rect::new(c.x + 18.0, r.y - 1.0, c.w - 36.0, 3.0), 0.0, bg);
        }
        let summary = variation_summary(model).to_uppercase();
        let head = g.text_w(&summary, T_CAPTION, Weight::Semibold).min(r.w * 0.5);
        g.text_in(&summary, Rect::new(r.x + 20.0, r.y + 12.0, head, 26.0), T_CAPTION, Weight::Semibold, MIST, Align::Left);
        // the pointer on a strip swatch, or on one of this model's chips on its card; else the pad's focus
        let hov_v = geo.swatches.iter().find(|(v, _)| self.hit == Hit::Swatch(*v)).map(|(v, _)| *v).or(match self.hit {
            Hit::CardChip(i, v) if self.results.get(i) == Some(&m) => Some(v),
            _ => None,
        });
        let pad_v = match self.cursor() {
            Hit::Swatch(v) if self.device == Device::Pad => Some(v),
            _ => None,
        };
        let shown = hov_v.or(pad_v).unwrap_or_else(|| self.variant_of(m)).min(model.items.len() - 1);
        let label = if model.variants[shown].is_empty() { format!("{} {}", model.name, shown + 1) } else { model.variants[shown].clone() };
        let label = match self.card_style(m, model.items[shown]) {
            Some(st) => format!("{label}, {st}"),
            None => label,
        };
        let lx = r.x + 20.0 + head + 16.0;
        g.text_in(&label, Rect::new(lx, r.y + 10.0, r.right() - 20.0 - lx, 30.0), T_CAPTION + 2.0, Weight::Semibold, IVORY, Align::Right);
        for (pattern, hr) in &geo.strip_heads {
            g.text_in(if *pattern { "PATTERNS" } else { "COLOURS" }, *hr, T_CAPTION - 2.0, Weight::Semibold, MIST_DIM, Align::Left);
        }
        let eq = self.equipped_variant(m);
        let sel = self.variant_of(m);
        for (v, sr) in &geo.swatches {
            let (cx, cy) = (sr.x + sr.w / 2.0, sr.y + sr.h / 2.0);
            let pattern = *v >= model.solid_count();
            if let Some(pt) = pattern.then(|| self.thumbs.as_deref().and_then(|a| a.pattern(model.items[*v]))).flatten() {
                // a pattern tile: the variation's own pattern cell at reading scale in a rounded square (plaid and
                // check, camo and leopard tell apart), the same ring language as the swatches
                let tile = Rect::new(sr.x + 2.0, sr.y + 2.0, sr.w - 4.0, sr.h - 4.0);
                image_in_rrect(g, pt.img, tile, tile, 12.0, Color::rgb(0xFFFFFF));
                if self.thumbs.as_deref().is_none_or(|a| a.swatch_verified(model.items[*v])) {
                    g.stroke(tile, 12.0, 1.0, Color::rgba(0xFFFFFF, 60));
                } else {
                    // a pattern the index does not vouch for (laid on graphite): a dotted edge instead of a solid one
                    g.dashed(tile, 12.0, 1.5, 3.0, 4.0, 0.0, Color::rgba(0xFFFFFF, 140));
                }
                if Some(*v) == eq {
                    g.stroke(tile.inset(-4.0), 15.0, 2.5, CHAMPAGNE);
                } else if Some(*v) == hov_v || (hov_v.is_none() && *v == sel) {
                    g.stroke(tile.inset(-4.0), 15.0, 2.0, MIST);
                }
            } else {
                // colours are 20-unit swatches, patterns without a pattern cell larger chips: a pattern needs the size
                let rad = sr.w / 2.0 - 8.0;
                let sw = swatch_of(&model.variants[*v], model.kinds[*v], *v);
                self.item_chip(g, cx, cy, if pattern { sr.w / 2.0 - 6.0 } else { rad }, model.items[*v], &sw, 1.0);
                let rad = if pattern { sr.w / 2.0 - 6.0 } else { rad };
                g.ring(cx, cy, rad, 1.0, Color::rgba(0xFFFFFF, 50));
                if Some(*v) == eq {
                    g.ring(cx, cy, rad + 6.0, 2.5, CHAMPAGNE);
                } else if Some(*v) == hov_v || (hov_v.is_none() && *v == sel) {
                    g.ring(cx, cy, rad + 6.0, 2.0, MIST);
                }
            }
            if pad_v == Some(*v) {
                g.stroke(Rect::new(sr.x - 3.0, sr.y - 3.0, sr.w + 6.0, sr.h + 6.0), RADIUS, 3.0, IVORY);
            }
        }
        self.draw_style_row(g, m);
        if let Some(zr) = self.geo.strip_zones {
            let hov = self.hit == Hit::StripZones;
            let pad = self.ring(Hit::StripZones);
            let fill = if pad || hov { STEEL_HI.mix(CHAMPAGNE, 0.28) } else { STEEL_HI.mix(CHAMPAGNE, 0.14) };
            g.rrect(zr, zr.h / 2.0, fill);
            g.stroke(zr, zr.h / 2.0, if pad || hov { 2.0 } else { 1.2 }, if pad || hov { CHAMPAGNE } else { Color::rgba(0xFFFFFF, 55) });
            g.text_in("Zones / Colour", zr, T_CAPTION, Weight::Semibold, if pad || hov { IVORY } else { MIST }, Align::Center);
            if pad {
                g.stroke(zr.inset(-4.0), zr.h / 2.0 + 4.0, 3.0, IVORY);
            }
        }
    }

    /// The strip's Style row (findings/CS-wear-styles.md): one pill per wear style of the selected variation, the
    /// current one (chosen, else worn, else the first) in gold, the hovered one ringed, the pad's focus outlined.
    fn draw_style_row(&self, g: &mut Gfx, m: usize) {
        let geo = &self.geo;
        let (Some(item), Some(hr)) = (geo.style_item, geo.style_head) else { return };
        g.text_in("STYLE", hr, T_CAPTION - 2.0, Weight::Semibold, MIST_DIM, Align::Left);
        let styles = self.styles_of(item);
        let cur = self.current_style(m, item);
        let hov = match self.hit {
            Hit::Style(k) => Some(k),
            _ => None,
        };
        let pad_k = match self.cursor() {
            Hit::Style(k) if self.device == Device::Pad => Some(k),
            _ => None,
        };
        for (k, pr) in &geo.styles {
            let Some(st) = styles.get(*k) else { continue };
            let on = Some(*k) == cur;
            let fill = if on { STEEL_HI.mix(CHAMPAGNE, 0.22) } else if Some(*k) == hov { STEEL_HI.mix(MIST, 0.18) } else { STEEL_HI };
            g.rrect(*pr, pr.h / 2.0, fill);
            if on {
                g.stroke(*pr, pr.h / 2.0, 2.0, CHAMPAGNE);
            } else if Some(*k) == hov {
                g.stroke(*pr, pr.h / 2.0, 1.5, MIST);
            } else {
                g.stroke(*pr, pr.h / 2.0, 1.0, Color::rgba(0xFFFFFF, 40));
            }
            g.text_in(&st.label, *pr, T_CAPTION, Weight::Semibold, if on { IVORY } else { MIST }, Align::Center);
            if pad_k == Some(*k) {
                g.stroke(pr.inset(-4.0), pr.h / 2.0 + 4.0, 3.0, IVORY);
            }
        }
    }

    /// The style a card names after its variation (findings/CS-wear-styles.md): the chosen or worn style of `item`,
    /// unless it is the item's first style and none was chosen.
    pub(crate) fn card_style(&self, m: usize, item: u32) -> Option<String> {
        let k = self.current_style(m, item)?;
        if k == 0 && self.chosen_style(m, item).is_none() {
            return None;
        }
        self.styles_of(item).get(k).map(|s| s.label.clone())
    }

    /// A variation chip for one exact item: its baked swatch (a fabric crop, `thumbs::Atlas::swatch`) when the atlas
    /// has one; else the chip below in the title's own swatch colour for the item (`thumbs::Atlas::colour`, a pattern
    /// keeps its procedural drawing on that ground); else the chip below as the label suggests.
    pub(crate) fn item_chip(&self, g: &mut Gfx, cx: f32, cy: f32, r: f32, item: u32, sw: &Swatch, fade: f32) {
        let atlas = self.thumbs.as_deref();
        if let Some(img) = atlas.and_then(|a| a.swatch(item)) {
            return g.image(img, Rect::new(cx - r, cy - r, 2.0 * r, 2.0 * r), Color::rgb(0xFFFFFF).faded(fade));
        }
        match atlas.and_then(|a| a.colour(item)) {
            Some(c) => self.chip(g, cx, cy, r, &with_game_colour(sw.clone(), c), fade),
            None => self.chip(g, cx, cy, r, sw, fade),
        }
    }

    /// One variation chip: a solid swatch, a procedural pattern placeholder (stripes, check, camo, spots, tiger
    /// stripes, scales, print, two-tone; never a photo), or a neutral chip with initials for a label that names neither.
    pub(crate) fn chip(&self, g: &mut Gfx, cx: f32, cy: f32, r: f32, sw: &Swatch, fade: f32) {
        let chord = |g: &mut Gfx, d: f32, nx: f32, ny: f32, w: f32, c: Color| {
            // a line across the circle at distance `d` from the centre along the normal (nx, ny), kept inside it
            let rr = r - w / 2.0 - 0.5;
            if d.abs() >= rr {
                return;
            }
            let h = (rr * rr - d * d).sqrt();
            let (px, py) = (cx + nx * d, cy + ny * d);
            let (tx, ty) = (-ny, nx);
            g.line(px - tx * h, py - ty * h, px + tx * h, py + ty * h, w, c);
        };
        match sw {
            Swatch::Solid(c) => g.circle(cx, cy, r, c.faded(fade)),
            Swatch::Unknown(init) => {
                g.circle(cx, cy, r, STEEL_HI.faded(fade));
                g.ring(cx, cy, r - 2.5, 1.0, MIST_DIM.faded(0.5 * fade));
                let size = if r >= 16.0 { T_CAPTION } else { T_CAPTION - 5.0 };
                g.text_in(init, Rect::new(cx - r, cy - r, 2.0 * r, 2.0 * r), size, Weight::Semibold, MIST.faded(fade), Align::Center);
            }
            Swatch::Pattern(p, a, b) => {
                let (a, b) = (a.faded(fade), b.faded(fade));
                g.circle(cx, cy, r, a);
                let s = std::f32::consts::FRAC_1_SQRT_2;
                match p {
                    Pattern::Stripes => {
                        let (w, step) = (r * 0.24, r * 0.52);
                        for k in -3..=3 {
                            chord(g, k as f32 * step, s, s, w, b);
                        }
                    }
                    Pattern::Check => {
                        let (w, step) = (r * 0.3, r * 0.66);
                        for k in -2..=2 {
                            chord(g, k as f32 * step, 1.0, 0.0, w, b.faded(0.6));
                            chord(g, k as f32 * step, 0.0, 1.0, w, b.faded(0.6));
                        }
                        // thin over-check, so it reads as plaid rather than a grid
                        for k in -2..=2 {
                            chord(g, (k as f32 + 0.5) * r * 0.66, 1.0, 0.0, r * 0.06, b.mix(Color::rgb(0xFFFFFF), 0.4).faded(0.7 * fade));
                        }
                    }
                    Pattern::Camo => {
                        let c3 = a.mix(Color::rgb(0x000000), 0.6);
                        let blobs: [(f32, f32, f32, u8); 9] =
                            [(-0.42, -0.38, 0.36, 0), (-0.12, -0.5, 0.28, 0), (0.38, -0.32, 0.34, 1), (0.52, 0.1, 0.26, 1), (-0.52, 0.22, 0.3, 1), (-0.22, 0.42, 0.3, 0), (0.2, 0.48, 0.32, 0), (0.0, -0.02, 0.26, 1), (0.45, 0.45, 0.22, 1)];
                        for (bx, by, br, k) in blobs {
                            let (br, d) = (br * r, (bx * bx + by * by).sqrt() * r);
                            let scale = if d + br > r - 1.0 { ((r - 1.0 - br) / d.max(0.01)).max(0.0) } else { 1.0 };
                            g.circle(cx + bx * r * scale, cy + by * r * scale, br, if k == 0 { b } else { c3 });
                        }
                    }
                    Pattern::Spots => {
                        let spots: [(f32, f32); 7] = [(-0.45, -0.3), (0.1, -0.5), (0.5, -0.1), (-0.1, 0.05), (-0.45, 0.4), (0.25, 0.45), (0.0, -0.05)];
                        for (k, (sx, sy)) in spots.iter().enumerate().take(6) {
                            let sr = r * if k % 2 == 0 { 0.17 } else { 0.13 };
                            let (x, y) = (cx + sx * r, cy + sy * r);
                            g.ring(x, y, sr, (r * 0.08).max(1.2), b);
                            g.circle(x + sr * 0.2, y, sr * 0.35, b.faded(0.6));
                        }
                    }
                    Pattern::TigerStripes => {
                        // broken, tapered vertical strokes
                        let strokes: [(f32, f32, f32); 5] = [(-0.55, -0.35, 0.3), (-0.2, -0.6, 0.0), (0.15, -0.2, 0.55), (0.48, -0.5, 0.1), (-0.05, 0.25, 0.7)];
                        for (sx, y0, y1) in strokes {
                            let (x, ya, yb) = (cx + sx * r, cy + y0 * r, cy + y1 * r);
                            g.line(x, ya, x + r * 0.15, yb, r * 0.2, b);
                        }
                    }
                    Pattern::Scales => {
                        let step = r * 0.5;
                        for row in -2..=2 {
                            for col in -2..=2 {
                                let x = cx + col as f32 * step + if row % 2 != 0 { step / 2.0 } else { 0.0 };
                                let y = cy + row as f32 * step * 0.8;
                                if ((x - cx).powi(2) + (y - cy).powi(2)).sqrt() + step * 0.45 < r {
                                    g.ring(x, y, step * 0.42, (r * 0.06).max(1.0), b);
                                }
                            }
                        }
                    }
                    Pattern::Print => {
                        // a small five-point star motif with dots: reads as "printed", not as any real print
                        let star: Vec<(f32, f32)> = (0..10)
                            .map(|k| {
                                let ang = -std::f32::consts::FRAC_PI_2 + k as f32 * std::f32::consts::PI / 5.0;
                                let rad = if k % 2 == 0 { r * 0.55 } else { r * 0.23 };
                                (cx + ang.cos() * rad, cy + ang.sin() * rad)
                            })
                            .collect();
                        g.poly(&star, b);
                        for k in 0..5 {
                            let ang = -std::f32::consts::FRAC_PI_2 + (k as f32 + 0.5) * 2.0 * std::f32::consts::PI / 5.0;
                            g.circle(cx + ang.cos() * r * 0.72, cy + ang.sin() * r * 0.72, r * 0.08, b.faded(0.8));
                        }
                    }
                    Pattern::Floral => {
                        // one flower: five petals round a centre
                        for k in 0..5 {
                            let ang = -std::f32::consts::FRAC_PI_2 + k as f32 * 2.0 * std::f32::consts::PI / 5.0;
                            g.circle(cx + ang.cos() * r * 0.33, cy + ang.sin() * r * 0.33, r * 0.24, b);
                        }
                        g.circle(cx, cy, r * 0.16, a.mix(Color::rgb(0xE3C84A), 0.7));
                    }
                    Pattern::Paisley => {
                        // two teardrops, head and tail turned opposite ways
                        for (ox, oy, flip) in [(-0.22f32, -0.2f32, 1.0f32), (0.25, 0.25, -1.0)] {
                            let (hx, hy) = (cx + ox * r, cy + oy * r);
                            let hr = r * 0.24;
                            let tail: Vec<(f32, f32)> = vec![
                                (hx - hr * 0.95 * flip, hy + hr * 0.3),
                                (hx + hr * 1.6 * flip, hy - hr * 1.5),
                                (hx + hr * 0.9 * flip, hy + hr * 0.55),
                            ];
                            g.poly(&tail, b);
                            g.circle(hx, hy, hr, b);
                            g.circle(hx, hy, hr * 0.4, a);
                        }
                    }
                    Pattern::Flames => {
                        // three tongues of flame rising from the bottom
                        for (fx, fh, fw) in [(-0.36f32, 0.75f32, 0.26f32), (0.0, 1.05, 0.32), (0.36, 0.8, 0.26)] {
                            let (bx, by) = (cx + fx * r, cy + r * 0.55);
                            let pts = vec![
                                (bx - fw * r, by),
                                (bx - fw * r * 0.7, by - fh * r * 0.45),
                                (bx - fw * r * 0.1, by - fh * r * 0.6),
                                (bx + fw * r * 0.15, by - fh * r * 1.05),
                                (bx + fw * r * 0.55, by - fh * r * 0.5),
                                (bx + fw * r, by),
                            ];
                            g.poly(&pts, b);
                        }
                    }
                    Pattern::Dots => {
                        let step = r * 0.46;
                        for row in -2i32..=2 {
                            for col in -2i32..=2 {
                                let x = cx + col as f32 * step + if row % 2 != 0 { step / 2.0 } else { 0.0 };
                                let y = cy + row as f32 * step * 0.87;
                                let d = r * 0.11;
                                if ((x - cx).powi(2) + (y - cy).powi(2)).sqrt() + d < r - 1.0 {
                                    g.circle(x, y, d, b);
                                }
                            }
                        }
                    }
                    Pattern::TwoTone => {
                        // diagonal split: the second colour fills the lower right half
                        let half: Vec<(f32, f32)> = (0..=24)
                            .map(|k| {
                                let ang = -std::f32::consts::FRAC_PI_4 + k as f32 * std::f32::consts::PI / 24.0;
                                (cx + ang.cos() * r, cy + ang.sin() * r)
                            })
                            .collect();
                        g.poly(&half, b);
                    }
                }
            }
        }
        g.ring(cx, cy, r, 1.3, Color::rgba(0xFFFFFF, (70.0 * fade) as u8));
    }

    /// The variation of card `idx` (model `m`) the card shows: the chip the pointer is on, else the strip swatch the
    /// pointer or the pad is on (only while this card's strip is open), else the variation the try-on shows (a preview
    /// or load of one of this card's items), else the card's selection. Always an exact item of the card.
    pub(crate) fn shown_variation(&self, idx: usize, m: usize) -> usize {
        let model = &self.models[m];
        let last = model.items.len() - 1;
        let strip_open = self.geo.strip_model == Some(m);
        let from_hit = match self.hit {
            Hit::CardChip(i, v) if i == idx => Some(v),
            Hit::Swatch(v) if strip_open => Some(v),
            _ => None,
        };
        let from_pad = match self.cursor() {
            Hit::Swatch(v) if strip_open && self.device == Device::Pad => Some(v),
            _ => None,
        };
        let from_try = match &self.view.status {
            TryOnStatus::Previewing(p) | TryOnStatus::Loading(p) => model.items.iter().position(|&i| i == p.item),
            _ => None,
        };
        from_hit.or(from_pad).or(from_try).unwrap_or_else(|| self.variant_of(m)).min(last)
    }

    /// The exact chip of the shown variation as a round badge at the plate's bottom right.
    fn plate_badge(&self, g: &mut Gfx, plate: Rect, item: u32, sw: &Swatch, fade: f32) {
        let (bx, by) = (plate.right() - PRINT_BADGE_R - 10.0, plate.bottom() - PRINT_BADGE_R - 10.0);
        g.circle(bx, by + 1.0, PRINT_BADGE_R + 2.5, Color::rgba(0, (110.0 * fade) as u8));
        self.item_chip(g, bx, by, PRINT_BADGE_R, item, sw, fade);
        g.ring(bx, by, PRINT_BADGE_R, 1.5, Color::rgba(0xFFFFFF, (150.0 * fade) as u8));
    }

    fn model_state(&self, m: usize) -> (bool, bool, bool) {
        let equipped = self.equipped_variant(m).is_some();
        let (mut previewing, mut loading) = (false, false);
        match &self.view.status {
            TryOnStatus::Previewing(p) if self.models[m].items.contains(&p.item) && !(equipped && self.equipped_items_has(p.item)) => previewing = true,
            TryOnStatus::Loading(p) if self.models[m].items.contains(&p.item) => loading = true,
            _ => {}
        }
        (equipped, previewing, loading)
    }

    fn draw_card(&self, g: &mut Gfx, idx: usize, m: usize, r0: Rect) {
        let model = &self.models[m];
        let t = self.hover_t(idx);
        let r = Rect::new(r0.x, r0.y - 3.0 * t, r0.w, r0.h);
        let fits = self.fits(m);
        let (equipped, previewing, loading) = self.model_state(m);
        let fade = if fits { 1.0 } else { 0.42 };
        if t > 0.02 {
            g.shadow(r, RADIUS, 22.0, 8.0, Color::rgba(0, (120.0 * t) as u8));
        }
        g.rrect(r, RADIUS, STEEL.mix(STEEL_HI, t).faded(fade));
        if previewing || loading {
            g.rrect(r, RADIUS, CHAMPAGNE.faded(0.10));
        }
        if equipped {
            g.rrect(Rect::new(r.x, r.y + 10.0, 5.0, r.h - 20.0), 2.5, CHAMPAGNE);
            g.stroke(r, RADIUS, 1.5, CHAMPAGNE.faded(0.55));
        } else if t > 0.02 {
            g.stroke(r, RADIUS, 1.5, CHAMPAGNE.faded(0.45 * t));
        } else {
            g.stroke(r, RADIUS, 1.5, STEEL_HI.faded(0.8 * fade));
        }
        if previewing || loading {
            let pulse = if loading { 0.55 + 0.45 * ((self.anim_now() as f32 / 300.0).sin() * 0.5 + 0.5) } else { 1.0 };
            g.dashed(r.inset(1.0), RADIUS, 2.5, 10.0, 7.0, (self.anim_now() as f32 / 45.0) % 17.0, CHAMPAGNE.faded(pulse));
        }
        if self.ring(Hit::Card(idx)) {
            // focus is ivory and set off the card, never gold: gold means trying (dashed) or worn (solid)
            g.stroke(r.inset(-5.0), RADIUS + 5.0, 3.0, IVORY);
        }
        // the plate, by image type (UI-SPEC 4 "Imagery", `thumbs::Atlas::plate_for`): a garment icon (the variation's
        // own, or shared inside its verified mesh/split base) fills the picture square; the variation's own print fills
        // the plate as a fabric panel with its exact chip as a badge; otherwise a medallion in the shown variation's
        // exact pattern texture, colour or label chip, with the category's art from the title
        // (`thumbs::Atlas::category`) or the drawn category glyph on it. Nothing is ever taken from a sibling here.
        let sel = self.variant_of(m);
        let shown = self.shown_variation(idx, m);
        let atlas = self.thumbs.as_deref();
        // an outfit card's label lists pieces, no colour: its medallion stays neutral
        let sw = if model.note.is_some() { swatch_of("", None, 0) } else { swatch_of(&model.variants[shown], model.kinds[shown], shown) };
        let sw = match atlas.and_then(|a| a.colour(model.items[shown])) {
            Some(c) => with_game_colour(sw, c),
            None => sw,
        };
        let main = match &sw {
            Swatch::Solid(c) | Swatch::Pattern(_, c, _) => *c,
            Swatch::Unknown(_) => STEEL_HI,
        };
        let plate = card_plate(r);
        g.rrect_grad(plate, RADIUS - 3.0, STEEL.mix(main, 0.30).faded(fade), GRAPHITE.mix(main, 0.12).faded(fade));
        let (pcx, pcy) = (plate.x + plate.w / 2.0, plate.y + plate.h / 2.0);
        // a game-native capture of exactly this variation on the loaded body wins over any atlas picture (findings/CI);
        // the call also tells the capture queue which cards are on screen and which variations the open card has.
        // Whole-suit presets (Fox/Cat) reuse their mask's cutout thumbnail.
        let preset_mask = model.items.first().copied().and_then(cac_core::mat_override::preset_of).map(|p| p.mask);
        let pic_items: &[u32] = match preset_mask.as_ref() {
            Some(mask) => std::slice::from_ref(mask),
            None => &model.items,
        };
        let pic_shown = if preset_mask.is_some() { 0 } else { shown };
        let plate_kind = if crate::models::is_unwearable_card(model) {
            atlas.map_or(Plate::Medallion, |a| a.plate_for(pic_items, pic_shown, model.base.is_some()))
        } else {
            match crate::capture_cache::picture_in(pic_items, pic_shown, self.strip_for == Some(m)) {
                Some(p) => Plate::Icon(p),
                None => atlas.map_or(Plate::Medallion, |a| a.plate_for(pic_items, pic_shown, model.base.is_some())),
            }
        };
        let white = Color::rgb(0xFFFFFF).faded(fade);
        match plate_kind {
            Plate::Icon(p) => {
                // a soft studio light behind the garment, in the variation's colour; the picture fitted (aspect kept) in
                // the picture square, so a 4:5 render and a square icon both sit centred with the same padding
                // (a game icon with its own opaque backdrop, like the head renders of the hairstyles, fills the plate
                // instead: fitted it would sit as a dark box on the light; renders are cut out, always fitted)
                // only an older, wider head card (12-14: the close hair-card captures fill the card already)
                if p.kind == ImageKind::GarmentIcon && opaque_backdrop(p.img.view()) {
                    if self.tab == Tab::Hair {
                        cover_in_top(g, p.img.view(), plate, RADIUS - 3.0, white);
                    } else {
                        cover_in(g, p.img.view(), plate, RADIUS - 3.0, white);
                    }
                } else if let Some(win) = if self.tab == Tab::Hair && p.kind == ImageKind::GarmentIcon && !p.head_framed { head_window(p.img.view()) } else { None } {
                    // a cut-out hair capture (owner 12-13): the same head-and-hair window on every card, scaled to fill
                    // the plate; everything below the chin falls outside it, so no card keeps shoulders or a top
                    let rl = (plate.h / 2.0 - 2.0).min(THUMB_D * 0.62);
                    g.circle(pcx, pcy, rl, main.mix(Color::rgb(0xFFFFFF), 0.35).faded(0.34 * fade));
                    let k = (plate.w / win.w).min(plate.h / win.h);
                    let img = p.img.view();
                    let dst = Rect::new(pcx - (win.x + win.w / 2.0) * k, pcy - (win.y + win.h / 2.0) * k, img.w as f32 * k, img.h as f32 * k);
                    image_in_rrect(g, img, dst, plate, RADIUS - 3.0, white);
                } else {
                    // the light stays inside the plate (its radius bounded by the plate's half height)
                    let rl = (plate.h / 2.0 - 2.0).min(THUMB_D * 0.62);
                    g.circle(pcx, pcy, rl, main.mix(Color::rgb(0xFFFFFF), 0.35).faded(0.34 * fade));
                    g.circle(pcx, pcy, rl * 0.7, main.mix(Color::rgb(0xFFFFFF), 0.45).faded(0.26 * fade));
                    // a shape-only render keeps its silhouette and takes the label's single plain colour as a tint (a
                    // label-derived approximation, never verified); anything else stays as baked
                    let tint = if p.mesh_only {
                        let name = self.backend.catalog().get(model.items[shown]).map(|i| i.name.clone()).unwrap_or_default();
                        shape_tint_for(&model.variants[shown], &name, model.kinds[shown], shown, atlas.and_then(|a| a.colour(model.items[shown])))
                    } else {
                        None
                    };
                    let pic_rect = fit_in(p.img.view(), Rect::new(pcx - THUMB_D / 2.0, pcy - THUMB_D / 2.0, THUMB_D, THUMB_D));
                    g.image(p.img.view(), pic_rect, tint.unwrap_or(Color::rgb(0xFFFFFF)).faded(fade));
                    // the untinted layer (a shoe's sock) over the tinted shape: same size and fit, never tinted
                    if let Some(sock) = p.sock.as_ref() {
                        g.image(sock.view(), pic_rect, white);
                    }
                }
                // a picture that does not itself show this variation's own fabric (a shape-only render, a shared picture,
                // or a garment whose variation is a pattern or print) carries the variation's exact chip as a badge
                let own_fabric = matches!(atlas.and_then(|a| a.chip_kind(model.items[shown])), Some(ImageKind::PatternTexture | ImageKind::PrintArtwork));
                if p.mesh_only || p.shared_from.is_some() || own_fabric {
                    self.plate_badge(g, plate, model.items[shown], &sw, fade);
                }
                // the tag (owner 2026-12-10: "keep uncertain mesh renders visibly marked as approximations"): every
                // picture the index does not vouch for says "approx."; a suspect render, a shared picture and an
                // unverified icon also get the dotted outline
                let strong = if p.kind == ImageKind::GarmentRender { p.suspect || p.shared_from.is_some() } else { !p.verified };
                if strong || !p.verified {
                    approx_mark(g, plate, fade, strong);
                }
            }
            Plate::Print(p) => {
                // the fabric panel: the print (on the variation's colour, baked) covers the plate, cropped to fit, under
                // a subtle dark gradient; the shown variation's exact chip sits on it as a badge
                cover_in(g, p.img.view(), plate, RADIUS - 3.0, white);
                g.rrect_grad(plate, RADIUS - 3.0, Color::rgba(0, (10.0 * fade) as u8), Color::rgba(0, (120.0 * fade) as u8));
                self.plate_badge(g, plate, model.items[shown], &sw, fade);
                if !p.verified {
                    approx_mark(g, plate, fade, true);
                }
            }
            Plate::Pattern(pt) => {
                // the variation's own pattern at reading scale fills the plate: repeated edge to edge when the cell is
                // one seamless period, else one window clipped to the plate
                if pt.tile {
                    let s = g.s;
                    let period = ((plate.h * 0.9 * s).round().max(8.0)) / s;
                    let (ox, oy) = ((plate.x * s).round() / s, (plate.y * s).round() / s);
                    let (cols, rows) = ((plate.w / period).ceil() as i32, (plate.h / period).ceil() as i32);
                    for ty in 0..rows {
                        for tx in 0..cols {
                            image_in_rrect(g, pt.img, Rect::new(ox + tx as f32 * period, oy + ty as f32 * period, period, period), plate, RADIUS - 3.0, white);
                        }
                    }
                } else {
                    cover_in(g, pt.img, plate, RADIUS - 3.0, white);
                }
                g.rrect_grad(plate, RADIUS - 3.0, Color::rgba(0, (6.0 * fade) as u8), Color::rgba(0, (90.0 * fade) as u8));
                // which garment the pattern is on: the category's mark, small, bottom left
                let (gx, gy) = (plate.x + 24.0, plate.bottom() - 24.0);
                icon(g, category_icon(&model.category), gx + 1.0, gy + 1.5, 28.0, Color::rgba(0, 150).faded(fade));
                icon(g, category_icon(&model.category), gx, gy, 28.0, IVORY.faded(fade));
                if !atlas.is_none_or(|a| a.swatch_verified(model.items[shown])) {
                    approx_mark(g, plate, fade, true);
                }
            }
            Plate::Medallion => {
                // the medallion: the variation itself, large, ringed so a dark one still reads on the plate
                self.item_chip(g, pcx, pcy, CARD_MEDALLION_R, model.items[shown], &sw, fade);
                g.ring(pcx, pcy, CARD_MEDALLION_R, 1.5, Color::rgba(0xFFFFFF, (70.0 * fade) as u8));
                // the garment mark in a colour that reads on the medallion: dark on light solids, light otherwise
                let light = matches!(sw, Swatch::Solid(c) if 0.299 * c.r as f32 + 0.587 * c.g as f32 + 0.114 * c.b as f32 > 150.0);
                let ink = if light { GRAPHITE } else { IVORY };
                if let Some(art) = atlas.and_then(|a| a.category(&model.category)) {
                    g.image(art.view(), Rect::new(pcx - CAT_ART_D / 2.0, pcy - CAT_ART_D / 2.0, CAT_ART_D, CAT_ART_D), ink.faded(fade));
                } else {
                    let halo = if light { Color::rgba(0xFFFFFF, 90) } else { Color::rgba(0, 120) };
                    icon(g, category_icon(&model.category), pcx + 1.0, pcy + 2.0, 40.0, halo.faded(fade));
                    icon(g, category_icon(&model.category), pcx, pcy, 40.0, ink.faded(fade));
                }
            }
        }
        // state tag: TRYING (a trial, not yours yet), WORN (part of your look), or a spinner while it loads
        let tag = |g: &mut Gfx, text: &str, fill: Color, fg: Color| {
            let w = g.text_w(text, T_CAPTION - 2.0, Weight::Semibold) + 20.0;
            let tr = Rect::new(r.right() - w - 12.0, r.y + 14.0, w, 26.0);
            g.rrect(tr, 13.0, fill);
            g.text_in(text, tr, T_CAPTION - 2.0, Weight::Semibold, fg, Align::Center);
        };
        if loading {
            self.spinner(g, r.right() - 30.0, r.y + 28.0, 9.0, CHAMPAGNE);
        } else if previewing {
            tag(g, "TRYING", CHAMPAGNE.faded(0.22), CHAMPAGNE_HI);
        } else if equipped {
            tag(g, "WORN", CHAMPAGNE, GRAPHITE);
        }
        if let Some(note) = self.wear_fail_note(m) {
            let size = T_CAPTION - 4.0;
            let w = g.text_w(note, size, Weight::Semibold) + 12.0;
            let tr = Rect::new(card_plate(r).x + 8.0, card_plate(r).y + 8.0, w, 18.0);
            g.rrect(tr, 9.0, Color::rgba(0x7A1F1F, 220));
            g.text_in(note, tr, size, Weight::Semibold, IVORY, Align::Center);
        }
        if let Some(note) = self.fur_note(m) {
            let size = T_CAPTION - 4.0;
            let w = g.text_w(note, size, Weight::Semibold) + 12.0;
            let tr = Rect::new(card_plate(r).x + 8.0, card_plate(r).bottom() - 26.0, w, 18.0);
            g.rrect(tr, 9.0, Color::rgba(0, (170.0 * fade) as u8));
            g.text_in(note, tr, size, Weight::Semibold, CHAMPAGNE_HI.faded(fade), Align::Center);
        }
        if let Some(note) = self.foreign_note(m) {
            // greyed: the played model takes none of the player catalog
            g.rrect(card_plate(r), 14.0, Color::rgba(0, (120.0 * fade) as u8));
            let size = T_CAPTION - 4.0;
            let w = g.text_w(note, size, Weight::Semibold) + 12.0;
            let tr = Rect::new(card_plate(r).x + 8.0, card_plate(r).bottom() - 26.0, w, 18.0);
            g.rrect(tr, 9.0, Color::rgba(0, (190.0 * fade) as u8));
            g.text_in(note, tr, size, Weight::Semibold, MIST.faded(fade), Align::Center);
        }
        let name_r = Rect::new(r.x + 16.0, r.y + CARD_NAME_Y, r.w - 32.0, 52.0);
        g.paragraph(&model.name, name_r, T_BODY, Weight::Semibold, IVORY.faded(fade), 2);
        let line = |g: &mut Gfx, y: f32, text: &str, c: Color, w: Weight| {
            g.text_in(text, Rect::new(r.x + 16.0, y, r.w - 32.0, 22.0), T_CAPTION, w, c, Align::Left);
        };
        let n = model.items.len();
        if let Some(note) = model.note.as_deref() {
            // an outfit card: how many pieces (or why none is listed), then its top pieces by name
            line(g, r.y + CARD_META_Y, note, MIST.faded(fade.max(0.8)), Weight::Regular);
            if !model.variants[0].is_empty() {
                line(g, r.y + CARD_LABEL_Y, &model.variants[0], IVORY.faded(0.92), Weight::Regular);
            }
        } else if n > 1 {
            // the count, the chip row (hover tries a variation, click keeps it), and the name of the one shown
            // a tattoo's place leads its line ("Chest, left  ·  3 styles"; Modmee ui1.inc)
            let summary = match &model.group {
                Some((_, place)) => format!("{place}  \u{b7}  {}", variation_summary(model)),
                None => variation_summary(model),
            };
            line(g, r.y + CARD_META_Y, &summary, MIST.faded(fade.max(0.8)), Weight::Regular);
            let eq = self.equipped_variant(m);
            let hov = match self.hit {
                Hit::CardChip(i, v) if i == idx => Some(v),
                _ => None,
            };
            for (i, v, cr) in &self.geo.card_chips {
                if *i != idx {
                    continue;
                }
                let (cx, cy) = (cr.x + cr.w / 2.0, cr.y + cr.h / 2.0 - 3.0 * t);
                self.item_chip(g, cx, cy, cr.w / 2.0, model.items[*v], &swatch_of(&model.variants[*v], model.kinds[*v], *v), fade);
                // a ring marks the worn variation (gold) and the one the card shows, but only while the card is in use
                // (hovered, focused or trying): an idle card's default variation is not a selection
                let active = t > 0.02 || previewing || loading || self.ring(Hit::Card(idx));
                if Some(*v) == eq {
                    g.ring(cx, cy, cr.w / 2.0 + 3.5, 2.0, CHAMPAGNE);
                } else if Some(*v) == hov || (hov.is_none() && *v == sel && active) {
                    g.ring(cx, cy, cr.w / 2.0 + 3.5, 1.6, MIST);
                }
            }
            if let Some((_, more, mr)) = self.geo.card_more.iter().find(|(i, _, _)| *i == idx) {
                // the rest of the variations: a pill that reads as more of the same (the strip opens on the card)
                let text = format!("+{more} \u{25be}");
                let pw = (g.text_w(&text, T_CAPTION - 2.0, Weight::Semibold) + 18.0).min(mr.w);
                let pr = Rect::new(mr.x, mr.y - 3.0 * t, pw, mr.h);
                g.rrect(pr, mr.h / 2.0, STEEL_HI.mix(MIST, 0.12).faded(fade));
                g.text_in(&text, pr, T_CAPTION - 2.0, Weight::Semibold, IVORY.faded(fade), Align::Center);
            } else if t > 0.02 || self.ring(Hit::Card(idx)) {
                // subtle affordance on hovered/focused multi-variation cards so clicking to open swatches is discoverable (M05)
                let text = "Swatches \u{25be}";
                let pw = g.text_w(text, T_CAPTION - 3.0, Weight::Semibold) + 14.0;
                let pr = Rect::new(r.right() - CARD_CHIP_X - pw, r.y + CARD_META_Y - 1.0, pw, 18.0);
                g.rrect(pr, 9.0, STEEL_HI.mix(MIST, 0.14).faded(fade));
                g.text_in(text, pr, T_CAPTION - 3.0, Weight::Semibold, IVORY.faded(fade), Align::Center);
            }
            let label = if model.variants[shown].is_empty() { format!("Variation {}", shown + 1) } else { model.variants[shown].clone() };
            let label = match self.card_style(m, model.items[shown]) {
                Some(st) => format!("{label}, {st}"),
                None => label,
            };
            if fits {
                line(g, r.y + CARD_LABEL_Y, &label, IVORY.faded(0.92), Weight::Regular);
            } else {
                line(g, r.y + CARD_LABEL_Y, "Made for the other body", WARNING, Weight::Regular);
            }
        } else {
            let label = if model.variants[0].is_empty() { model.category.clone() } else { model.variants[0].clone() };
            // a single version with wear styles says so (its strip opens on the card)
            let n_styles = self.styles_of(model.items[0]).len();
            let meta = if n_styles > 1 { format!("One version, {n_styles} styles") } else { "One version".to_string() };
            line(g, r.y + CARD_META_Y, &meta, MIST.faded(fade.max(0.8)), Weight::Regular);
            let style = self.card_style(m, model.items[0]);
            let label = match (&style, model.variants[0].is_empty()) {
                (Some(st), true) => st.clone(),
                (Some(st), false) => format!("{label}, {st}"),
                (None, _) => label,
            };
            if !model.variants[0].is_empty() {
                let (cx, cy) = (r.x + CARD_CHIP_X + CARD_CHIP_D / 2.0, r.y + CARD_CHIP_Y);
                self.item_chip(g, cx, cy, CARD_CHIP_D / 2.0, model.items[0], &swatch_of(&model.variants[0], model.kinds[0], 0), fade);
            }
            if !fits {
                line(g, r.y + CARD_LABEL_Y, "Made for the other body", WARNING, Weight::Regular);
            } else if !model.variants[0].is_empty() || style.is_some() {
                line(g, r.y + CARD_LABEL_Y, &label, IVORY.faded(0.92), Weight::Regular);
            }
        }
        if let Some((_, zr)) = self.geo.card_zones.iter().find(|(i, _)| *i == idx) {
            let pr = Rect::new(zr.x, zr.y - 3.0 * t, zr.w, zr.h);
            let hov = self.hit == Hit::CardZones(idx);
            let item = model.items[shown.min(model.items.len() - 1)];
            let dots = self.card_zone_dots(item);
            let fill = if dots.is_some() {
                CHAMPAGNE.faded(if hov { 0.28 } else { 0.18 })
            } else if hov {
                STEEL_HI.mix(MIST, 0.2)
            } else {
                STEEL_HI.faded(0.85)
            };
            g.rrect(pr, pr.h / 2.0, fill.faded(fade));
            if dots.is_some() {
                g.stroke(pr, pr.h / 2.0, 1.5, CHAMPAGNE.faded(0.8 * fade));
            } else if hov {
                g.stroke(pr, pr.h / 2.0, 1.5, MIST.faded(fade));
            } else {
                g.stroke(pr, pr.h / 2.0, 1.0, Color::rgba(0xFFFFFF, (45.0 * fade) as u8));
            }
            if let Some(dots) = dots {
                for (z, rgb) in dots.iter().enumerate() {
                    let dc = Color::rgb((rgb[0] as u32) << 16 | (rgb[1] as u32) << 8 | (rgb[2] as u32));
                    let cx = pr.x + 12.0 + z as f32 * 11.0;
                    let cy = pr.y + pr.h / 2.0;
                    g.circle(cx, cy, 4.5, dc.faded(fade));
                    g.ring(cx, cy, 4.5, 0.8, Color::rgba(0xFFFFFF, (90.0 * fade) as u8));
                }
                let btn_lbl = if self.tab == Tab::Accessories { "Colour" } else { "Zones" };
                let tr = Rect::new(pr.x + 42.0, pr.y, pr.w - 46.0, pr.h);
                g.text_in(btn_lbl, tr, T_CAPTION - 2.0, Weight::Semibold, IVORY.faded(fade), Align::Center);
            } else {
                let btn_lbl = if self.tab == Tab::Accessories { "Colour" } else { "Zones" };
                g.text_in(btn_lbl, pr, T_CAPTION - 2.0, Weight::Semibold, if hov { IVORY } else { MIST }.faded(fade), Align::Center);
            }
        }
    }

    fn draw_swatch_tile(&self, g: &mut Gfx, idx: usize, m: usize, r0: Rect) {
        let model = &self.models[m];
        let t = self.hover_t(idx);
        let r = Rect::new(r0.x, r0.y - 3.0 * t, r0.w, r0.h);
        let (equipped, previewing, loading) = self.model_state(m);
        g.rrect(r, RADIUS, STEEL.mix(STEEL_HI, t));
        let (cx, cy) = (r.x + r.w / 2.0, r.y + 52.0);
        let label = model.variants[0].clone();
        let c = self.thumbs.as_deref().and_then(|a| a.colour(model.items[0])).unwrap_or_else(|| colour_of(if label.is_empty() { &model.name } else { &label }));
        g.shadow(Rect::new(cx - 30.0, cy - 30.0, 60.0, 60.0), 30.0, 14.0, 4.0, Color::rgba(0, 120));
        match self.thumbs.as_deref().and_then(|a| a.swatch(model.items[0])) {
            Some(img) => g.image(img, Rect::new(cx - 30.0, cy - 30.0, 60.0, 60.0), Color::rgb(0xFFFFFF)),
            None => {
                g.circle(cx, cy, 30.0, c);
                let emblem = match model.category.as_str() {
                    "Fingernails" | "Toenails" | "Nails" => Some(Icon::Nails),
                    "Lipstick" | "Eyeshadow" | "Eyeliner" | "Blush" | "Brows" | "Lashes" | "Makeup" => Some(Icon::Makeup),
                    _ => None,
                };
                if let Some(ic) = emblem {
                    icon(g, ic, cx, cy, 24.0, Color::rgba(0xFFFFFF, 190));
                }
            }
        }
        g.ring(cx, cy, 30.0, 1.5, Color::rgba(0xFFFFFF, 60));
        if equipped {
            g.ring(cx, cy, 37.0, 3.0, CHAMPAGNE);
        } else if previewing || loading {
            g.dashed(Rect::new(cx - 38.0, cy - 38.0, 76.0, 76.0), 38.0, 2.5, 8.0, 6.0, (self.anim_now() as f32 / 45.0) % 14.0, CHAMPAGNE);
        } else if t > 0.05 {
            g.ring(cx, cy, 37.0, 2.0, MIST.faded(t));
        }
        if self.ring(Hit::Card(idx)) {
            // focus is ivory and set off the card, never gold: gold means trying (dashed) or worn (solid)
            g.stroke(r.inset(-5.0), RADIUS + 5.0, 3.0, IVORY);
        }
        g.paragraph(&model.name, Rect::new(r.x + 8.0, r.y + 100.0, r.w - 16.0, 40.0), T_CAPTION, Weight::Regular, IVORY, 2);
    }

    // ---- other screens

    fn draw_locked_sliders(&self, g: &mut Gfx, title: &str, sub: &str, rows: &[&str]) {
        self.header(g, title, sub);
        g.clip(self.geo.grid);
        let (banner, row_rects, _) = self.locked_layout(self.page_panel());
        g.rrect(banner, RADIUS, WARNING.faded(0.12));
        g.stroke(banner, RADIUS, 1.5, WARNING.faded(0.5));
        icon(g, Icon::Lock, banner.x + 36.0, banner.y + 46.0, 28.0, WARNING);
        g.paragraph("Not available yet in this version. Nothing here changes your character.", Rect::new(banner.x + 72.0, banner.y + 16.0, banner.w - 96.0, 60.0), T_BODY - 2.0, Weight::Regular, IVORY, 3);
        debug_assert_eq!(rows.len(), crate::app::LOCKED_ROWS);
        for (label, r) in rows.iter().zip(row_rects) {
            g.text(label, r.x, r.y + 18.0, T_BODY, Weight::Regular, MIST_DIM);
            let tx0 = r.x + 190.0;
            let tw = r.w - 190.0 - 120.0;
            g.rrect(Rect::new(tx0, r.y + 29.0, tw, 6.0), 3.0, STEEL.faded(0.7));
            g.circle(tx0 + tw / 2.0, r.y + 32.0, 11.0, STEEL_HI);
            g.text_in("--", Rect::new(r.right() - 110.0, r.y, 60.0, 64.0), T_BODY, Weight::Regular, MIST_DIM, Align::Right);
            icon(g, Icon::Lock, r.right() - 20.0, r.y + 32.0, 18.0, MIST_DIM);
        }
        g.unclip();
        self.page_scrollbar(g);
    }

    /// The thin scroll indicator at the right edge of a page screen that is taller than its view.
    fn page_scrollbar(&self, g: &mut Gfx) {
        let geo = &self.geo;
        if geo.content_h <= geo.grid.h + 0.5 {
            return;
        }
        let track = Rect::new(geo.panel.right() - 12.0, geo.grid.y + 8.0, 4.0, geo.grid.h - 16.0);
        g.rrect(track, 2.0, STEEL.faded(0.5));
        let th = (geo.grid.h / geo.content_h * track.h).max(36.0);
        let max = geo.content_h - geo.grid.h;
        let ty = track.y + (self.scroll / max).clamp(0.0, 1.0) * (track.h - th);
        g.rrect(Rect::new(track.x, ty, 4.0, th), 2.0, MIST_DIM);
    }

    fn focus_ring(&self, g: &mut Gfx, c: Ctl, r: Rect, rad: f32) {
        if self.ring(Hit::Ctl(c)) {
            g.stroke(r.inset(-3.0), rad + 3.0, 3.0, CHAMPAGNE_HI);
        }
    }

    fn switch(&self, g: &mut Gfx, x: f32, cy: f32, on: bool) {
        let r = Rect::new(x, cy - 20.0, 72.0, 40.0);
        g.rrect(r, 20.0, if on { CHAMPAGNE } else { STEEL_HI });
        g.circle(if on { r.right() - 20.0 } else { r.x + 20.0 }, cy, 14.0, if on { GRAPHITE } else { MIST });
    }

    fn draw_character(&self, g: &mut Gfx) {
        use crate::backend::{FrameWork, HookState};
        let p = self.geo.panel;
        let c = &self.controls;
        self.header(g, "Character", &format!("Which look {} wears, and who decides", self.who().0));
        g.clip(self.geo.grid);
        let l = self.char_layout(p);
        // hook state: a refused batch changed nothing, and the screen says so
        if let Some(r) = l.banner {
            let (tone, text) = match &c.hooks {
                HookState::Refused { other_tool: true, .. } => (WARNING, "Look handling is off this session. Another tool is using the same spot (Menyoo's appearance swap). Nothing was changed. Turn that off and restart the title.".to_string()),
                HookState::Refused { reason, .. } => (WARNING, format!("Look handling is off this session ({reason}). Nothing was changed.")),
                HookState::Disabled => (MIST_DIM, "Look handling is switched off in the settings file (character_hooks). Your look settings are saved but not applied.".to_string()),
                HookState::NotPlaced => (MIST_DIM, "Look handling is not in place yet. It starts once the title has loaded; see villain-wear.log if it stays this way.".to_string()),
                HookState::Degraded { stuck } => (WARNING, format!("Look handling works, but {stuck} title thread(s) did not resume cleanly after it was set up. It keeps trying. If the title feels stuck, restart it.")),
                HookState::Unsafe { reason } => (DANGER, format!("Look handling may be half set up ({reason}). Restart the title before playing on.")),
                HookState::Placed => (DANGER, "Look changes while playing stopped after an error. Settings still apply at the next load.".to_string()),
            };
            let tone = if c.frame_work == FrameWork::Faulted && c.hooks == HookState::Placed { DANGER } else { tone };
            g.rrect(r, RADIUS, tone.faded(0.12));
            g.stroke(r, RADIUS, 1.5, tone.faded(0.55));
            icon(g, Icon::Lock, r.x + 34.0, r.y + r.h / 2.0, 26.0, tone);
            g.paragraph(&text, Rect::new(r.x + 68.0, r.y + 14.0, r.w - 90.0, r.h - 20.0), T_BODY - 2.0, Weight::Regular, IVORY, 4);
        }
        // master switch
        let hov = self.hit == Hit::Ctl(Ctl::ModToggle);
        g.rrect(l.mod_row, RADIUS, if hov { STEEL_HI } else { STEEL });
        g.text("Wear another look", l.mod_row.x + 20.0, l.mod_row.y + 14.0, T_BODY + 2.0, Weight::Semibold, IVORY);
        g.text(&if c.mod_on { format!("On: {} is dressed in the chosen look", self.who().0) } else { format!("Off: {} as the title has {}", self.who().0, self.who().2) }, l.mod_row.x + 20.0, l.mod_row.y + 50.0, T_CAPTION + 1.0, Weight::Regular, MIST);
        self.switch(g, l.mod_row.right() - 92.0, l.mod_row.y + l.mod_row.h / 2.0, c.mod_on);
        self.focus_ring(g, Ctl::ModToggle, l.mod_row, RADIUS);
        // look picker (correlates to the chosen model's outfits)
        let look_hdr = if c.look_count > 0 { format!("LOOK ({})", c.look_count) } else { "LOOK".to_string() };
        g.text(&look_hdr, p.x + PAD, l.look_label + 2.0, T_CAPTION, Weight::Semibold, MIST_DIM);
        let when = if c.frame_work == FrameWork::On { "Changes at once" } else { "Shown at the next load" };
        g.text_in(when, Rect::new(p.x + PAD, l.look_label - 4.0, p.w - 2.0 * PAD, 28.0), T_CAPTION, Weight::Regular, MIST_DIM, Align::Right);
        if l.looks.is_empty() {
            g.text("Reading outfits for this model...", p.x + PAD, l.look_label + 44.0, T_BODY - 2.0, Weight::Regular, MIST_DIM);
        }
        for (i, r) in l.looks.iter().enumerate() {
            let sel = c.look == i;
            let hov = self.hit == Hit::Ctl(Ctl::LookPick(i));
            g.rrect(*r, RADIUS, if sel { CHAMPAGNE } else if hov { STEEL_HI } else { STEEL });
            g.text_in(&i.to_string(), *r, T_BODY + 2.0, Weight::Semibold, if sel { GRAPHITE } else { IVORY }, Align::Center);
            self.focus_ring(g, Ctl::LookPick(i), *r, RADIUS);
        }
        // wardrobe mode
        g.text("GAME WARDROBE", p.x + PAD, l.ward_label + 2.0, T_CAPTION, Weight::Semibold, MIST_DIM);
        for (m, label, r) in [(crate::backend::WardrobeMode::Off, "Off", l.ward[0]), (crate::backend::WardrobeMode::Auto, "Auto", l.ward[1]), (crate::backend::WardrobeMode::On, "On", l.ward[2])] {
            let sel = c.wardrobe == m;
            let hov = self.hit == Hit::Ctl(Ctl::Wardrobe(m));
            g.rrect(r, RADIUS, if sel { CHAMPAGNE } else if hov { STEEL_HI } else { STEEL });
            g.text_in(label, r, T_BODY + 2.0, Weight::Semibold, if sel { GRAPHITE } else { IVORY }, Align::Center);
            self.focus_ring(g, Ctl::Wardrobe(m), r, RADIUS);
        }
        let (name, he, him) = self.who();
        let desc = match c.wardrobe {
            crate::backend::WardrobeMode::Off => format!("Always the chosen look. The title's wardrobe, barber and shops do not change {him}."),
            crate::backend::WardrobeMode::Auto => format!("The title's wardrobe, barber and shops win, unless the look holds {name}'s own body."),
            crate::backend::WardrobeMode::On => format!("The title's wardrobe, barber and shops always win. The body is completed so {he} stays visible."),
        };
        g.paragraph(&desc, l.ward_desc, T_BODY - 2.0, Weight::Regular, MIST, 3);
        // the last look the title committed
        g.rrect(l.commit, RADIUS, STEEL.faded(0.6));
        g.text("LAST LOOK THE GAME BUILT", l.commit.x + 20.0, l.commit.y + 14.0, T_CAPTION, Weight::Semibold, MIST_DIM);
        match &c.commit {
            Some(ci) if ci.acted > 0 => {
                g.circle(l.commit.x + 28.0, l.commit.y + 60.0, 6.0, SUCCESS);
                g.text(&format!("{} pieces, {} body pieces added, {} left out for their category", ci.pieces, ci.body_added, ci.left_out), l.commit.x + 46.0, l.commit.y + 46.0, T_BODY - 2.0, Weight::Regular, IVORY);
                g.text(&format!("{} completed, {} left alone since the title started", ci.acted, ci.left_alone), l.commit.x + 46.0, l.commit.y + 70.0, T_CAPTION, Weight::Regular, MIST_DIM);
            }
            _ => {
                g.circle(l.commit.x + 28.0, l.commit.y + 60.0, 6.0, MIST_DIM);
                g.text("Nothing built yet this session", l.commit.x + 46.0, l.commit.y + 50.0, T_BODY - 2.0, Weight::Regular, MIST);
            }
        }
        // the entry to the model browser (UI-SPEC 9): what each model would do, before anything is applied. With the
        // studio entry it shares a row, so the descriptions are the short form.
        let two = l.studio.is_some() && l.models.y == l.studio.unwrap().y;
        let hov = self.hit == Hit::Ctl(Ctl::Models);
        g.rrect(l.models, RADIUS, if hov { STEEL_HI } else { STEEL });
        let inner = |r: Rect, dy: f32, h: f32| Rect::new(r.x + 20.0, r.y + dy, r.w - 40.0, h);
        g.text_in("Models", inner(l.models, 8.0, 30.0), T_BODY + 2.0, Weight::Semibold, IVORY, Align::Left);
        let sub = if two { "Browse, nothing is applied" } else { "Browse characters and see what works. Nothing is applied from here yet." };
        g.text_in(sub, inner(l.models, 40.0, 24.0), T_CAPTION, Weight::Regular, MIST, Align::Left);
        self.focus_ring(g, Ctl::Models, l.models, RADIUS);
        if let Some(r) = l.studio {
            let hov = self.hit == Hit::Ctl(Ctl::Studio);
            g.rrect(r, RADIUS, if hov { STEEL_HI } else { STEEL });
            g.text_in("Wardrobe Studio", inner(r, 8.0, 30.0), T_BODY + 2.0, Weight::Semibold, IVORY, Align::Left);
            let sub = if two { "World and environments" } else { "World status, environments and the entry check." };
            g.text_in(sub, inner(r, 40.0, 24.0), T_CAPTION, Weight::Regular, MIST, Align::Left);
            self.focus_ring(g, Ctl::Studio, r, RADIUS);
        }
        self.draw_target_block(g, &l);
        g.unclip();
        self.page_scrollbar(g);
    }

    /// Who the menu edits (owner 12-11): Me / Nearest NPC / Create NPC, the action buttons and one status line.
    fn draw_target_block(&self, g: &mut Gfx, l: &crate::app::CharLayout) {
        use crate::target_select as ts;
        let p = self.geo.panel;
        let v = self.target_view();
        g.text("WHO YOU EDIT", p.x + PAD, l.target_label + 2.0, T_CAPTION, Weight::Semibold, MIST_DIM);
        let asked = self.target_choice();
        for ((c, label), r) in ts::CHOICES.iter().zip(l.target.iter()) {
            let sel = asked == *c;
            let hov = self.hit == Hit::Ctl(Ctl::Target(*c));
            let fill = if !v.available { STEEL.faded(0.5) } else if sel { CHAMPAGNE } else if hov { STEEL_HI } else { STEEL };
            g.rrect(*r, RADIUS, fill);
            // Me is the played lead (not the lead edited after a swap)
            let me = match v.played {
                Some(cac_core::Gender::Male) => "Jason",
                Some(_) => "Lucia",
                None if v.playing_npc => "NPC",
                None => self.who().0,
            };
            let label = if *c == ts::Choice::Me { format!("Me ({me})") } else { label.to_string() };
            g.text_in(&label, *r, T_BODY, Weight::Semibold, if sel && v.available { GRAPHITE } else { IVORY }, Align::Center);
            self.focus_ring(g, Ctl::Target(*c), *r, RADIUS);
        }
        let male = self.who().0 == "Jason";
        for (a, r) in ts::actions(asked, v).iter().zip(l.target_actions.iter()) {
            let Some(a) = a else { continue };
            let hov = self.hit == Hit::Ctl(Ctl::TargetAction(*a));
            let warn = *a == ts::Action::PlayNpc;
            g.rrect(*r, RADIUS, if hov { STEEL_HI } else { STEEL });
            if warn {
                g.stroke(*r, RADIUS, 1.5, WARNING.faded(0.7));
            }
            g.text_in(&ts::action_text(*a, male, v), *r, T_BODY, Weight::Semibold, IVORY, Align::Center);
            self.focus_ring(g, Ctl::TargetAction(*a), *r, RADIUS);
        }
        g.paragraph(&ts::status_line(v, &self.npc_name()), l.target_note, T_CAPTION + 1.0, Weight::Regular, MIST, 2);
    }

    /// The Create NPC / Play as NPC confirm card over everything (owner 12-11: "Require a confirm on the NPC one").
    /// Cancel is focused when it opens: A on it changes nothing.
    fn draw_target_confirm(&self, g: &mut Gfx) {
        let (Some(c), Some(focus)) = (self.target_confirm_open(), self.target_confirm_focus()) else { return };
        let b = |x: PadButton| pad_label(self.pad_style, x);
        let (yes, cancel) = if self.device == Device::Pad { (format!("{} ({})", c.yes(), b(PadButton::A)), format!("Cancel ({})", b(PadButton::B))) } else { (c.yes().to_string(), "Cancel".to_string()) };
        self.draw_confirm_card(g, focus, WARNING, (c.title().as_str(), c.body().as_str()), 5, [(cancel.as_str(), CHAMPAGNE, CHAMPAGNE_HI, GRAPHITE), (yes.as_str(), DANGER.faded(0.8), DANGER, IVORY)]);
    }

    fn draw_looks(&self, g: &mut Gfx) {
        use crate::backend::FrameWork;
        let p = self.page_panel();
        self.header(g, "Saved outfits", "Keep an outfit, come back to it later");
        g.clip(self.geo.grid);
        // the saved outfit: put on at every start
        let (card, b) = self.outfit_layout(p);
        let c = &self.controls;
        g.rrect(card, RADIUS, STEEL.faded(0.6));
        g.text("Startup outfit", card.x + 20.0, card.y + 16.0, T_SECTION, Weight::Semibold, IVORY);
        let line = if c.saved_pieces == 0 {
            "None set. Save your current look here to apply it on startup, or save up to 16 looks below.".to_string()
        } else {
            format!("{} pieces. Put on at the start of every session, for its first 30 seconds.", c.saved_pieces)
        };
        g.paragraph(&line, Rect::new(card.x + 20.0, card.y + 58.0, card.w - 40.0, 60.0), T_BODY - 2.0, Weight::Regular, MIST, 2);
        if c.frame_work != FrameWork::On {
            g.text("Put on now needs the in-title thread test first.", card.x + 20.0, card.y + 120.0, T_CAPTION, Weight::Regular, MIST_DIM);
        }
        let can_put = c.saved_pieces > 0 && c.frame_work == FrameWork::On;
        // secondary: the top bar's "Save custom outfit" is the one primary action on screen
        self.button(g, b[0], "Set startup", Icon::Save, true, self.hit == Hit::Ctl(Ctl::SaveOutfit), false);
        self.button(g, b[1], "Put on now", Icon::Check, can_put, self.hit == Hit::Ctl(Ctl::PutOn), false);
        let clear_label = if self.confirming_clear() { "Press again" } else { "Clear outfit" };
        self.button(g, b[2], clear_label, Icon::Close, c.saved_pieces > 0, self.hit == Hit::Ctl(Ctl::ClearOutfit), false);
        self.focus_ring(g, Ctl::SaveOutfit, b[0], RADIUS);
        self.focus_ring(g, Ctl::PutOn, b[1], RADIUS);
        self.focus_ring(g, Ctl::ClearOutfit, b[2], RADIUS);
        // saved looks (up to 16 per character model: Lucia / Jason)
        let who = self.who().0.to_uppercase();
        let hdr = format!("SAVED LOOKS — {who} ({} / {})", self.lead.saved.len(), crate::app::MAX_LOOKS_PER_LEAD);
        g.text(&hdr, p.x + PAD, p.y + 358.0, T_CAPTION, Weight::Semibold, MIST_DIM);
        if self.lead.saved.is_empty() {
            let r = Rect::new(p.x + PAD, p.y + 392.0, p.w - 2.0 * PAD, 160.0);
            g.rrect(r, RADIUS, STEEL.faded(0.45));
            icon(g, Icon::Looks, r.x + r.w / 2.0, r.y + 44.0, 36.0, MIST_DIM);
            g.text_in("No saved looks yet", Rect::new(r.x, r.y + 76.0, r.w, 32.0), T_BODY + 2.0, Weight::Semibold, MIST, Align::Center);
            g.text_in("Save up to 16 looks for each character.", Rect::new(r.x, r.y + 114.0, r.w, 28.0), T_CAPTION + 1.0, Weight::Regular, MIST_DIM, Align::Center);
        }
        for (i, r) in self.geo.looks.iter().enumerate() {
            let sel = i == self.lead.look_sel && !matches!(self.cursor(), Hit::Ctl(c) if !matches!(c, Ctl::LookBtn(_)));
            let hover = self.hit == Hit::Look(i);
            g.rrect(*r, RADIUS, if sel { STEEL_HI } else if hover { STEEL } else { STEEL.faded(0.6) });
            if sel {
                g.stroke(*r, RADIUS, 2.0, CHAMPAGNE.faded(0.7));
            }
            let (name, look) = &self.lead.saved[i];
            g.text(name, r.x + 20.0, r.y + 12.0, T_BODY + 2.0, Weight::Semibold, IVORY);
            let pieces = look.outfit.len();
            let sub = match &look.model {
                Some(m) if !m.is_empty() => format!("{pieces} pieces · {m}"),
                _ => format!("{pieces} pieces"),
            };
            g.text(&sub, r.x + 20.0, r.y + 46.0, T_CAPTION + 1.0, Weight::Regular, MIST_DIM);
            if self.is_current_look(look) {
                g.text_in("Current", Rect::new(r.right() - 140.0, r.y, 120.0, r.h), T_CAPTION + 1.0, Weight::Semibold, SUCCESS, Align::Right);
            }
        }
        let full = self.lead.saved.len() >= crate::app::MAX_LOOKS_PER_LEAD;
        for (a, r) in &self.geo.look_btns {
            let hover = self.hit == Hit::Ctl(Ctl::LookBtn(*a));
            match a {
                LookAct::Apply => self.button(g, *r, "Apply", Icon::Check, true, hover, true),
                LookAct::Overwrite => self.button(g, *r, "Update", Icon::Save, self.can_save(), hover, false),
                LookAct::Delete => {
                    let label = if self.confirm_delete == Some(self.lead.look_sel) { "Confirm" } else { "Delete" };
                    self.button(g, *r, label, Icon::Close, true, hover, false)
                }
                LookAct::New if self.lead.saved.is_empty() => self.button(g, *r, "Save new look", Icon::Save, self.can_save(), hover, true),
                LookAct::New => {
                    let label = if full { "Full" } else { "Save new" };
                    self.button(g, *r, label, Icon::Save, !full && self.can_save(), hover, false)
                }
                LookAct::PhotoSpot => self.button(g, *r, "Set photo spot", Icon::Looks, true, hover, false),
                LookAct::Export => self.button(g, *r, "Export", Icon::Looks, true, hover, false),
                LookAct::Import => self.button(g, *r, "Import", Icon::Looks, true, hover, false),
            }
            self.focus_ring(g, Ctl::LookBtn(*a), *r, RADIUS);
        }
        g.unclip();
        self.page_scrollbar(g);
    }
}

fn group(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Radius of the exact-chip badge on a print-artwork plate (design units).
pub const PRINT_BADGE_R: f32 = 15.0;

/// The tint of a shape-only render for a variation: its label's single plain colour (`Swatch::Solid` from one colour
/// word: not two-tone, not a pattern, not unknown), pulled toward a mid grey so black and navy stay readable against
/// the backdrop. `None` (neutral, as baked) when the label names no single colour or when the item's game colour
/// (`game`: only a verified one reaches here, see `Atlas::colour`) clearly disagrees with it.
/// The tint of a shape-only render from its variation label, or, when the label names neither a colour nor a pattern
/// (empty, a number, a style word: most Menyoo items), from the item's own name ("Blue Blazer Jacket"). A label that names
/// a pattern or two colours never falls back to the name. Label-derived, never verified.
pub fn shape_tint_for(label: &str, name: &str, kind: Option<cac_core::VariantKind>, index: usize, game: Option<Color>) -> Option<Color> {
    match swatch_of(label, kind, index) {
        Swatch::Unknown(_) => shape_tint(name, None, index, game),
        _ => shape_tint(label, kind, index, game),
    }
}

pub fn shape_tint(label: &str, kind: Option<cac_core::VariantKind>, index: usize, game: Option<Color>) -> Option<Color> {
    let Swatch::Solid(c) = swatch_of(label, kind, index) else { return None };
    if let Some(g) = game {
        let d = (g.r as i32 - c.r as i32).abs() + (g.g as i32 - c.g as i32).abs() + (g.b as i32 - c.b as i32).abs();
        if d > 180 {
            return None;
        }
    }
    // a light pull towards grey only: the shape render is light, so the tint multiplies it; black stays dark (but not a
    // hole against the backdrop) and orange stays apart from brown
    Some(c.mix(Color::rgb(0x909090), 0.28))
}

/// `img` fitted inside `bx`, aspect kept, centred (design units).
/// Whether a picture brings its own opaque backdrop: its four corners and the middle of its top and bottom rows are
/// fully opaque (a cut-out garment has transparent corners).
fn opaque_backdrop(img: crate::thumbs::ImageRef) -> bool {
    let (w, h) = (img.w as usize, img.h as usize);
    if w == 0 || h == 0 || img.rgba.len() < w * h * 4 {
        return false;
    }
    let a = |x: usize, y: usize| img.rgba[(y * w + x) * 4 + 3];
    [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w / 2, 0), (w / 2, h - 1)].iter().all(|&(x, y)| a(x, y) == 255)
}

/// The head-and-hair window of a cut-out head capture (transparent background), in picture pixels: a square half the
/// picture's height (less for a small floating head), its top just above the first opaque row, centred on the head (the opaque texels of the top rows).
/// `None` for a picture with an opaque backdrop or nothing cut out.
fn head_window(img: crate::thumbs::ImageRef) -> Option<Rect> {
    let (w, h) = (img.w as usize, img.h as usize);
    if w == 0 || h == 0 || img.rgba.len() < w * h * 4 || opaque_backdrop(img) {
        return None;
    }
    let a = |x: usize, y: usize| img.rgba[(y * w + x) * 4 + 3] > 127;
    let row = |y: usize| (0..w).filter(|&x| a(x, y)).count() >= 3;
    let top = (0..h).find(|&y| row(y))?;
    let bottom = (0..h).rev().find(|&y| row(y))?;
    // a head captured from further away floats small (no shoulders reach the bottom): the window follows its height
    let tall = (bottom - top) as f32;
    let side = if tall < h as f32 * 0.6 { (tall * 1.2).clamp(h as f32 * 0.3, h as f32 * 0.5) } else { h as f32 * 0.5 };
    let rows = top..(top + (side * 0.5) as usize).min(h);
    let (mut sum, mut n) = (0usize, 0usize);
    for y in rows {
        for x in (0..w).filter(|&x| a(x, y)) {
            sum += x;
            n += 1;
        }
    }
    if n == 0 {
        return None;
    }
    let cx = sum as f32 / n as f32 + 0.5;
    Some(Rect::new(cx - side / 2.0, top as f32 - side * 0.08, side, side))
}

fn fit_in(img: crate::thumbs::ImageRef, bx: Rect) -> Rect {
    let k = (bx.w / img.w.max(1) as f32).min(bx.h / img.h.max(1) as f32);
    let (w, h) = (img.w as f32 * k, img.h as f32 * k);
    Rect::new(bx.x + (bx.w - w) / 2.0, bx.y + (bx.h - h) / 2.0, w, h)
}

/// `img` scaled to cover `area` (aspect kept, centred, the overflow cropped) inside its rounded corners.
fn cover_in(g: &mut Gfx, img: crate::thumbs::ImageRef, area: Rect, rad: f32, tint: Color) {
    let k = (area.w / img.w.max(1) as f32).max(area.h / img.h.max(1) as f32);
    let (w, h) = (img.w as f32 * k, img.h as f32 * k);
    image_in_rrect(g, img, Rect::new(area.x + (area.w - w) / 2.0, area.y + (area.h - h) / 2.0, w, h), area, rad, tint);
}

/// Fits an opaque hair capture inside `area` (full vertical height visible, no crown/chin clipping) with rounded corners.
fn cover_in_top(g: &mut Gfx, img: crate::thumbs::ImageRef, area: Rect, rad: f32, tint: Color) {
    let dst = fit_in(img, area);
    image_in_rrect(g, img, dst, dst, rad, tint);
}

/// The subtle "approx." mark of a picture the index does not vouch for (a shared picture, an unverified render or
/// composition): a small tag at the plate's top left and a dotted outline round the plate. A verified picture has none.
/// The persistent note of the clothing browser while the atlas holds garment renders.
pub const RENDER_NOTE: &str = "Garment previews are generated from game meshes; materials may be approximate.";
pub const APPROX_TEXT: &str = "approx.";
fn approx_mark(g: &mut Gfx, plate: Rect, fade: f32, outline: bool) {
    if outline {
        g.dashed(plate.inset(1.5), RADIUS - 4.0, 1.5, 3.0, 4.0, 0.0, Color::rgba(0xFFFFFF, (90.0 * fade) as u8));
    }
    let size = T_CAPTION - 4.0;
    let w = g.text_w(APPROX_TEXT, size, Weight::Semibold) + 12.0;
    let tr = Rect::new(plate.x + 8.0, plate.y + 8.0, w, 18.0);
    g.rrect(tr, 9.0, Color::rgba(0, (150.0 * fade) as u8));
    g.text_in(APPROX_TEXT, tr, size, Weight::Semibold, MIST.faded(fade), Align::Center);
}

/// Draws `img` scaled into `dst` but only inside the rounded rectangle `area` (radius `rad`), all in design units,
/// inside the current clip: the middle band in one blit, the rounded top and bottom rows one canvas pixel row at a
/// time. The clip is restored afterwards.
fn image_in_rrect(g: &mut Gfx, img: crate::thumbs::ImageRef, dst: Rect, area: Rect, rad: f32, tint: Color) {
    let s = g.s;
    let saved = g.cv.clip();
    let d = Rect::new(dst.x * s, dst.y * s, dst.w * s, dst.h * s);
    let (ax, ay, aw, ah) = (area.x * s, area.y * s, area.w * s, area.h * s);
    let rr = (rad * s).min(aw / 2.0).min(ah / 2.0).max(0.0);
    // Downsample once for the whole rounded-rect blit instead of ~23x inside the band loop.
    let ds = crate::canvas::Canvas::downsample_for_blit(img.rgba, img.w, img.h, d.w, d.h);
    let (src_px, sw, sh): (&[u8], u32, u32) = match &ds {
        Some((buf, nw, nh)) => (buf.as_slice(), *nw, *nh),
        None => (img.rgba, img.w, img.h),
    };
    let band = |g: &mut Gfx, r: Rect| {
        let c = r.intersect(&saved);
        if c.w > 0.0 && c.h > 0.0 {
            g.cv.set_clip(c);
            g.cv.blit(src_px, sw, sh, d, tint);
        }
    };
    band(g, Rect::new(ax, ay + rr, aw, ah - 2.0 * rr));
    let rows = rr.ceil() as i32;
    for k in 0..rows {
        let h = (rr - k as f32).min(1.0);
        let dy = rr - (k as f32 + h / 2.0);
        let dx = rr - (rr * rr - dy * dy).max(0.0).sqrt();
        band(g, Rect::new(ax + dx, ay + k as f32, aw - 2.0 * dx, h));
        band(g, Rect::new(ax + dx, ay + ah - k as f32 - h, aw - 2.0 * dx, h));
    }
    g.cv.set_clip(saved);
}

/// A top bar button stays pressed in this long after a press, then stays lit for `BTN_LIT_MS` (owner 12-17).
const BTN_PRESS_MS: u64 = 140;
const BTN_LIT_MS: u64 = 1_000;

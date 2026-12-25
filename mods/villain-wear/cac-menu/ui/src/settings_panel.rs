//! The Settings tab (owner 12-11): the options of `cac_core::menu_settings`, one row each, a toggle or a stepped
//! value with - / + buttons. Changes apply at once (the DLL reads the shared values every scan) and are written to
//! villain-wear-settings.txt beside the DLL by the DLL. Generic: every entry of `menu_settings::DEFS` gets a row.
//!
//! Pointer: click a toggle row (or its switch) to flip it, - / + to step a value; the wheel scrolls. Pad / keyboard
//! (`key`): Up / Down pick a row, Left / Right step (a toggle flips), A flips a toggle.

use cac_core::menu_settings::{self as ms, Kind, Values, DEFS};

use crate::app::Key;
use crate::canvas::Rect;
use crate::gfx::{Align, Gfx};
use crate::page::{Env, Panel, Pointer};
use crate::text::Weight;
use crate::theme::*;

const TOP_H: f32 = 64.0;
const ROW_H: f32 = 92.0;
const BTN_W: f32 = 64.0;
const VAL_W: f32 = 110.0;
const SWITCH_W: f32 = 96.0;

/// What a key or click asks of the shared values (applied by `apply`; tests read it instead).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    /// Option index, steps (a toggle flips whatever the sign).
    Step(usize, i32),
}

pub fn apply(a: Act) {
    match a {
        Act::Step(i, d) => {
            ms::ui_step(i, d);
        }
    }
}

/// The furry options (aggro of people, police and wildlife, with their radii) sit in their own section, closed until
/// clicked (owner 12-12: "Not all users will care about them, and even those that do should need to check what they
/// are").
const FUR_LABEL: &str = "Furry Settings";
const FUR_HELP: &str = "How people, police and wildlife react when they see you in fur";

fn is_fur(i: usize) -> bool {
    (ms::NPC..=ms::WILDLIFE_RADIUS).contains(&i)
}

/// A row of the page: an option, or the Furry Settings header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Row {
    Opt(usize),
    Fur,
}

#[derive(Default)]
pub struct SettingsPanel {
    /// Index into `rows()`.
    focus: usize,
    scroll: f32,
    fur_open: bool,
}

impl SettingsPanel {
    pub fn new() -> SettingsPanel {
        SettingsPanel::default()
    }

    /// The focused row.
    pub fn focus(&self) -> Row {
        self.rows()[self.focus.min(self.rows().len() - 1)]
    }

    /// The rows shown: the general options, then the Furry Settings header and (open) its options.
    pub fn rows(&self) -> Vec<Row> {
        let mut r: Vec<Row> = (0..DEFS.len())
            .filter(|i| !is_fur(*i))
            .map(Row::Opt)
            .collect();
        r.push(Row::Fur);
        if self.fur_open {
            r.extend((0..DEFS.len()).filter(|i| is_fur(*i)).map(Row::Opt));
        }
        r
    }

    fn list_top(view: Rect) -> f32 {
        view.y + TOP_H
    }

    fn content_h(&self) -> f32 {
        self.rows().len() as f32 * ROW_H + 20.0
    }

    fn clamp_scroll(&mut self, view: Rect) {
        let vis = view.bottom() - Self::list_top(view);
        self.scroll = self.scroll.clamp(0.0, (self.content_h() - vis).max(0.0));
    }

    /// The rect of row `k` of `rows()`.
    pub fn row_rect(&self, view: Rect, k: usize) -> Rect {
        Rect::new(view.x + PAD, Self::list_top(view) + k as f32 * ROW_H - self.scroll, view.w - 2.0 * PAD - 16.0, ROW_H - 10.0)
    }

    /// Where option `i` is drawn, if its row is shown.
    pub fn option_rect(&self, view: Rect, i: usize) -> Option<Rect> {
        self.rows().iter().position(|r| *r == Row::Opt(i)).map(|k| self.row_rect(view, k))
    }

    /// The - and + buttons of a range row (also drawn for nothing else).
    pub fn minus_plus(r: Rect) -> (Rect, Rect) {
        let plus = Rect::new(r.right() - 12.0 - BTN_W, r.y + (r.h - 52.0) / 2.0, BTN_W, 52.0);
        let minus = Rect::new(plus.x - VAL_W - BTN_W, plus.y, BTN_W, 52.0);
        (minus, plus)
    }

    pub fn switch_rect(r: Rect) -> Rect {
        Rect::new(r.right() - 12.0 - SWITCH_W, r.y + (r.h - 44.0) / 2.0, SWITCH_W, 44.0)
    }

    fn scroll_to_focus(&mut self, view: Rect) {
        let vis = view.bottom() - Self::list_top(view);
        let top = self.focus as f32 * ROW_H;
        if top < self.scroll {
            self.scroll = top;
        } else if top + ROW_H > self.scroll + vis {
            self.scroll = top + ROW_H - vis;
        }
        self.clamp_scroll(view);
    }

    pub fn key_on(&mut self, view: Rect, k: Key) -> (bool, Option<Act>) {
        let n = self.rows().len();
        let row = self.focus();
        let act = match (k, row) {
            (Key::Up, _) => {
                self.focus = self.focus.saturating_sub(1);
                None
            }
            (Key::Down, _) => {
                self.focus = (self.focus + 1).min(n - 1);
                None
            }
            (Key::Accept, Row::Fur) => {
                self.fur_open = !self.fur_open;
                None
            }
            (Key::Left | Key::Right, Row::Fur) => {
                self.fur_open = k == Key::Right;
                None
            }
            (Key::Left, Row::Opt(i)) => Some(Act::Step(i, -1)),
            (Key::Right, Row::Opt(i)) => Some(Act::Step(i, 1)),
            (Key::Accept, Row::Opt(i)) => match DEFS[i].kind {
                Kind::Toggle => Some(Act::Step(i, 1)),
                Kind::Range { .. } => None,
            },
            _ => return (false, None),
        };
        self.scroll_to_focus(view);
        (true, act)
    }

    /// Pointer (canvas units): (used here, what to apply).
    pub fn pointer_on(&mut self, view: Rect, mouse: Option<(f32, f32)>, click: bool, wheel: f32) -> (bool, Option<Act>) {
        let Some((x, y)) = mouse else { return (false, None) };
        if !view.contains(x, y) {
            return (false, None);
        }
        if wheel != 0.0 {
            self.scroll += wheel * 60.0; // notches, down positive (the grid's convention)
            self.clamp_scroll(view);
            return (true, None);
        }
        if !click || y < Self::list_top(view) {
            return (false, None);
        }
        for (k, row) in self.rows().into_iter().enumerate() {
            let r = self.row_rect(view, k);
            if !r.contains(x, y) {
                continue;
            }
            self.focus = k;
            let i = match row {
                Row::Fur => {
                    self.fur_open = !self.fur_open;
                    self.clamp_scroll(view);
                    return (true, None);
                }
                Row::Opt(i) => i,
            };
            return match DEFS[i].kind {
                Kind::Toggle => (true, Some(Act::Step(i, 1))),
                Kind::Range { .. } => {
                    let (m, p) = Self::minus_plus(r);
                    if m.contains(x, y) {
                        (true, Some(Act::Step(i, -1)))
                    } else if p.contains(x, y) {
                        (true, Some(Act::Step(i, 1)))
                    } else {
                        (true, None)
                    }
                }
            };
        }
        (false, None)
    }

    fn draw_values(&self, g: &mut Gfx, view: Rect, pad: bool, vals: &Values) {
        g.clip(view);
        g.text_in("Changes apply at once and are kept for the next game.", Rect::new(view.x + PAD, view.y + 6.0, view.w - 2.0 * PAD, 48.0), T_BODY - 2.0, Weight::Regular, MIST_DIM, Align::Left);
        let top = Self::list_top(view);
        g.clip(Rect::new(view.x, top, view.w, view.bottom() - top));
        for (k, row) in self.rows().into_iter().enumerate() {
            let r = self.row_rect(view, k);
            if r.bottom() < top || r.y > view.bottom() {
                continue;
            }
            let text_w = r.w - 24.0 - (BTN_W * 2.0 + VAL_W + 24.0);
            let k_opt = match row {
                Row::Fur => {
                    g.rrect(r, RADIUS, STEEL);
                    g.text_in(FUR_LABEL, Rect::new(r.x + 18.0, r.y + 6.0, text_w, 40.0), T_BODY, Weight::Semibold, CHAMPAGNE, Align::Left);
                    g.text_in(FUR_HELP, Rect::new(r.x + 18.0, r.y + 42.0, text_w, 34.0), T_CAPTION, Weight::Regular, MIST_DIM, Align::Left);
                    let tag = if self.fur_open { "Hide  \u{25B4}" } else { "Show  \u{25BE}" };
                    g.text_in(tag, Rect::new(r.right() - 12.0 - 160.0, r.y, 160.0, r.h), T_BODY, Weight::Semibold, CHAMPAGNE, Align::Right);
                    if pad && k == self.focus {
                        g.stroke(r.inset(-3.0), RADIUS + 3.0, 3.0, CHAMPAGNE_HI);
                    }
                    continue;
                }
                Row::Opt(i) => i,
            };
            let d = &DEFS[k_opt];
            let r = if is_fur(k_opt) { Rect::new(r.x + 24.0, r.y, r.w - 24.0, r.h) } else { r };
            g.rrect(r, RADIUS, SLATE_HI);
            g.text_in(d.label, Rect::new(r.x + 18.0, r.y + 6.0, text_w, 40.0), T_BODY, Weight::Semibold, IVORY, Align::Left);
            g.text_in(d.help, Rect::new(r.x + 18.0, r.y + 42.0, text_w, 34.0), T_CAPTION, Weight::Regular, MIST_DIM, Align::Left);
            let v = vals.get(k_opt);
            match d.kind {
                Kind::Toggle => {
                    let s = Self::switch_rect(r);
                    let on = v != 0.0;
                    g.rrect(s, s.h / 2.0, if on { CHAMPAGNE.faded(0.85) } else { STEEL });
                    let knob = Rect::new(if on { s.right() - s.h + 4.0 } else { s.x + 4.0 }, s.y + 4.0, s.h - 8.0, s.h - 8.0);
                    g.rrect(knob, knob.h / 2.0, IVORY);
                    g.text_in(&ms::shown(k_opt, v), Rect::new(s.x - 90.0, s.y, 80.0, s.h), T_BODY - 2.0, Weight::Regular, if on { CHAMPAGNE_HI } else { MIST }, Align::Right);
                }
                Kind::Range { .. } => {
                    let (m, p) = Self::minus_plus(r);
                    for (b, label) in [(m, "-"), (p, "+")] {
                        g.rrect(b, RADIUS, STEEL_HI);
                        g.text_in(label, b, T_SECTION, Weight::Semibold, CHAMPAGNE, Align::Center);
                    }
                    g.text_in(&ms::shown(k_opt, v), Rect::new(m.right(), m.y, VAL_W, m.h), T_BODY, Weight::Semibold, IVORY, Align::Center);
                }
            }
            if pad && k == self.focus {
                g.stroke(r.inset(-3.0), RADIUS + 3.0, 3.0, CHAMPAGNE_HI);
            }
        }
        g.unclip();
        g.unclip();
    }
}

impl Panel for SettingsPanel {
    fn header(&self) -> (&'static str, &'static str) {
        ("Settings", "Options for the title world")
    }

    fn at_top(&self) -> bool {
        self.focus == 0
    }

    fn key(&mut self, view: Rect, _env: &Env, k: Key) -> bool {
        let (used, act) = self.key_on(view, k);
        if let Some(a) = act {
            apply(a);
        }
        used
    }

    fn pointer(&mut self, view: Rect, _env: &Env, p: Pointer) -> (bool, bool) {
        let (used, act) = self.pointer_on(view, p.mouse, p.click, p.wheel);
        if let Some(a) = act {
            apply(a);
        }
        (used, true)
    }

    fn draw(&self, g: &mut Gfx, view: Rect, _env: &Env, pad: bool) {
        self.draw_values(g, view, pad, &ms::snapshot().0);
    }
}

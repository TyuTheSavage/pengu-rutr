//! The Body screen's sliders (owner 2026-12-10: body sliders now). A widget over `cac_body_pure::shared`: the DLL
//! publishes what the title holds (the character's own values, whether a ped stands), this draws the sliders and writes
//! the player's choices back. It depends on no game code. Method credit "KLVS and Z-ROX", control names SixNG
//! (findings/CJ-body-shape.NOTICE-additions.md).
//!
//! Slider position is the change from the character's own value (centre mark = own). Size is whole-body scale:
//! allowed down to 0.80, never above 1.25 (fixed in `cac_body_pure`).
//! Pointer: press on a track and drag, press on the value to put that slider back, wheel scrolls.
//! Pad / keyboard (`key`): Up / Down pick a row (the Reset all button first), Left / Right change a slider by a step (the
//! host repeats a held direction), A puts the slider back or presses Reset all.
//!
//! The Face screen's sliders (owner 12-11: Face tab from Modmee's work). A widget over `cac_body_pure::face`: the DLL
//! (`face_sculpt.rs`) publishes whether the preview character's skeleton is bound; this draws the sliders and writes
//! the choices back. Method, control table and ranges: Modmee sculpt.inc (KLVS, Z-ROX), GPL-3.0-or-later; credit
//! "KLVS and Z-ROX".

use cac_body_pure as bp;
use cac_body_pure::eyes as ey;
use cac_body_pure::face as fp;
use cac_body_pure::fitness as fit;
use cac_body_pure::jiggle as jg;
use cac_body_pure::shared;
use cac_body_pure::skin as sk;

use crate::app::Key;
use crate::canvas::{Color, Rect};
use crate::gfx::{Align, Gfx};
use crate::nav::Spots;
use crate::page::{Env, Panel, Pointer};
use crate::sliders::{self, Slider, ROW_H, STEP, TOP_H};
use crate::spectrum_wheel::{self as sw, hsv_to_rgb, rgb_color, rgb_to_hex, rgb_to_hsv, WheelGeo, WheelPart};
use crate::text::Weight;
use crate::theme::*;

const SWATCH_H: f32 = 140.0;
/// A section heading (Overall, Upper body, Lower body, Bounce): space above, the rule below.
const SECT_H: f32 = 70.0;
/// A group heading inside a section (Chest, Legs, Physique ...).
const GROUP_H: f32 = 44.0;
const HEAD_H: f32 = 56.0;

/// Height of the Eyes page's colour block (heading, own colour row, swatches, three sliders).
const COLOUR_H: f32 = 430.0;
const SWATCH_D: f32 = 40.0;
const SWATCH_GAP: f32 = 12.0;
/// The eye colour wheel (owner 12-13: the same hue ring and strength / brightness square as hair and fur colour).
const WHEEL_R: f32 = 100.0;
const WHEEL_RING: f32 = 22.0;
const EYE_DEFAULT: [u8; 3] = [0x6b, 0x43, 0x22];

/// Which page a panel shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Part {
    #[default]
    Body,
    Skin,
    Face,
    Eyes,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Src {
    Size,
    Body(usize),
    /// Native game physique attributes (Weight = 14, Muscle = 29; Kerosene 0.12.0).
    Fitness(usize),
    /// The Bounce section (`jiggle = on`; Modmee jiggle.inc, KLVS and Z-ROX): its four sliders.
    Bounce(usize),
    /// The Skin page (`skin_tone = on`; Modmee skin.inc, KLVS and Z-ROX): the named swatches, then the sliders.
    Skin(usize),
    Face(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Row {
    /// A section heading: the four blocks of the Body page.
    Section(&'static str),
    /// A group heading inside a section.
    Head(&'static str),
    FitnessHead,
    FaceHead(&'static str),
    Slider(Src),
    Swatches,
    Colour,
}

/// A pad stop: Reset all, the eye colour's rows (swatches, own colour, hue / strength / brightness), a slider.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Foc {
    Reset,
    Slider(Src),
    SkinSwatches,
    Own,
    EyeSwatches,
    Hsv(u8),
}

/// The slider groups under Upper body and Lower body, in the order shown (together: every group of `bp::Group::ORDER`).
const UPPER: [bp::Group; 5] = [bp::Group::Chest, bp::Group::ArmsShoulders, bp::Group::Back, bp::Group::NeckHead, bp::Group::BellyWaist];
const LOWER: [bp::Group; 2] = [bp::Group::HipsButt, bp::Group::Legs];

fn group_label(g: bp::Group) -> &'static str {
    match g {
        bp::Group::BellyWaist => "Belly & Waist",
        bp::Group::HipsButt => "Hips & Butt",
        bp::Group::ArmsShoulders => "Arms & Shoulders",
        other => other.label(),
    }
}

/// Short Title Case slider label (the title's control names are lower case, one has a colon).
fn nice(label: &str) -> String {
    if label == "Breast shape: round" {
        return "Breast Roundness".to_string();
    }
    label
        .split(' ')
        .map(|w| {
            let mut c = w.chars();
            c.next().map_or(String::new(), |f| f.to_uppercase().chain(c).collect())
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Bounce rows are under the Bounce heading: the word "bounce" is not repeated.
fn bounce_label(i: usize) -> &'static str {
    match jg::JG_CTLS[i].key {
        "breast" => "Breasts",
        "butt" => "Butt",
        "soft" => "Softness",
        "settle" => "Settling",
        _ => jg::JG_CTLS[i].label,
    }
}

fn fit_live() -> bool {
    let g = fit::lock();
    g.enabled && g.ready
}

fn face_live() -> bool {
    let s = fp::lock();
    s.enabled && s.ready
}

fn rows(part: Part) -> Vec<Row> {
    let mut v = Vec::new();
    match part {
        Part::Skin => {
            if sk::lock().enabled {
                v.push(Row::Swatches);
                v.extend((0..sk::SK_CTLS.len()).map(|i| Row::Slider(Src::Skin(i))));
            }
        }
        Part::Face | Part::Eyes => {
            if part == Part::Eyes {
                v.push(Row::Colour);
            }
            for s in fp::SECTIONS.iter().filter(|s| (**s == "Eyes") == (part == Part::Eyes)) {
                v.push(Row::FaceHead(s));
                v.extend(fp::FACE_CTLS.iter().enumerate().filter(|(_, c)| c.sect == *s).map(|(i, _)| Row::Slider(Src::Face(i))));
            }
        }
        Part::Body => {
            v.extend([Row::Section("Overall"), Row::Slider(Src::Size)]);
            if fit_live() {
                v.push(Row::FitnessHead);
                v.extend((0..fit::CTLS.len()).map(|i| Row::Slider(Src::Fitness(i))));
            }
            for (sect, groups) in [("Upper Body", &UPPER[..]), ("Lower Body", &LOWER[..])] {
                v.push(Row::Section(sect));
                for &g in groups {
                    v.push(Row::Head(group_label(g)));
                    v.extend(bp::SLIDERS.iter().enumerate().filter(|(_, s)| s.group == g).map(|(i, _)| Row::Slider(Src::Body(i))));
                }
            }
            if jg::lock().enabled {
                v.push(Row::Section("Bounce"));
                v.extend((0..jg::JG_CTLS.len()).map(|i| Row::Slider(Src::Bounce(i))));
            }
        }
    }
    v
}

fn row_h(r: Row) -> f32 {
    match r {
        Row::Section(_) => SECT_H,
        Row::Head(_) | Row::FitnessHead => GROUP_H,
        Row::FaceHead(_) => HEAD_H,
        Row::Swatches => SWATCH_H,
        Row::Colour => COLOUR_H,
        Row::Slider(_) => ROW_H,
    }
}

fn focus_list(part: Part) -> Vec<Foc> {
    let mut v = vec![Foc::Reset];
    for r in rows(part) {
        match r {
            Row::Slider(s) => v.push(Foc::Slider(s)),
            Row::Swatches => v.push(Foc::SkinSwatches),
            Row::Colour => v.extend([Foc::Own, Foc::EyeSwatches, Foc::Hsv(0), Foc::Hsv(1), Foc::Hsv(2)]),
            _ => {}
        }
    }
    v
}

/// What the screen needs of the shared state, copied once per frame.
struct View {
    ready: bool,
    reason: String,
    own: Option<f32>,
    ov: bp::Overrides,
    base: Vec<(u32, f32)>,
    let_go: Vec<u32>,
    face: fp::Values,
}

fn view() -> View {
    let face = fp::lock().values;
    let g = shared::lock();
    View { ready: g.enabled && g.ready, reason: g.reason.clone(), own: g.own_size, ov: g.ov.clone(), base: g.base.clone(), let_go: g.let_go.clone(), face }
}

impl View {
    fn base(&self, id: u32) -> f32 {
        self.base.iter().find(|(i, _)| *i == id).map_or(0.0, |(_, v)| *v)
    }
    /// (position, lo, hi) of a row.
    fn track(&self, s: Src) -> (f32, f32, f32) {
        match s {
            Src::Size => {
                let own = self.own.unwrap_or(1.0);
                (self.ov.size.unwrap_or(own), bp::size_floor(self.own), bp::CC_MAX_SIZE)
            }
            Src::Body(i) => {
                let b = |id: u32| self.base(id);
                let k = bp::SLIDERS[i].kind;
                let (lo, hi) = bp::range(k, &b);
                (bp::position(k, &b, &self.ov), lo, hi)
            }
            Src::Fitness(i) => (fit::lock().values[i] as f32, fit::MIN_RANK as f32, fit::MAX_RANK as f32),
            Src::Bounce(i) => (jg::lock().values.0[i], jg::JG_CTLS[i].lo, jg::JG_CTLS[i].hi),
            Src::Skin(i) => (sk::lock().values.0[i], sk::SK_CTLS[i].lo, sk::SK_CTLS[i].hi),
            Src::Face(i) => (self.face.0[i], fp::FACE_CTLS[i].lo, fp::FACE_CTLS[i].hi),
        }
    }
    /// The row's "own" value: size its own, fitness its loaded rank, bounce its default, sliders 0.
    fn own_at(&self, s: Src) -> f32 {
        match s {
            Src::Size => self.own.unwrap_or(1.0),
            Src::Fitness(_) => fit::DEFAULT_RANK as f32,
            Src::Bounce(i) => jg::JG_CTLS[i].def,
            Src::Skin(i) => sk::SK_CTLS[i].def,
            Src::Body(_) | Src::Face(_) => 0.0,
        }
    }
    fn let_go(&self, s: Src) -> bool {
        matches!(s, Src::Body(i) if bp::SLIDERS[i].kind.ids().iter().any(|id| self.let_go.contains(id)))
    }
}

/// The feature is on and its game routines matched (the DLL may not have a ped yet): the screen shows the sliders
/// (dimmed with the reason) instead of the locked rows.
pub fn enabled() -> bool {
    shared::lock().enabled || fit_live() || jg::lock().enabled
}

/// The Skin tab's controls are on (`skin_tone = on`).
pub fn skin_enabled() -> bool {
    sk::lock().enabled
}

/// The Face screen shows these sliders (feature on and its game routines matched).
pub fn face_enabled() -> bool {
    fp::lock().enabled
}

fn row_live(s: Src) -> bool {
    match s {
        Src::Bounce(_) => jg::lock().enabled,
        Src::Skin(_) => sk::lock().enabled,
        Src::Fitness(_) => fit_live(),
        Src::Size | Src::Body(_) => shared::available(),
        Src::Face(_) => true,
    }
}

/// The position after a Left / Right step of `dir` (+1 / -1) from `pos` on a track `lo..hi` whose own value is `own`.
/// Crossing (or reaching) own lands on own exactly, so the character's own value is always one step away; the result
/// stays inside the track.
fn step_pos(pos: f32, lo: f32, hi: f32, own: f32, dir: f32) -> f32 {
    let new = (pos + dir * STEP * (hi - lo)).clamp(lo, hi);
    if (pos - own) * (new - own) <= 0.0 && (pos - own).abs() > 1e-6 {
        own
    } else {
        new
    }
}

/// How a value reads: scales as a percentage, moves in millimetres.
fn value_text(i: usize, v: f32) -> String {
    use fp::FKind::*;
    match fp::FACE_CTLS[i].kind {
        ScaleSide | ScaleUp | ScaleFwd | ScaleAll => format!("{:+.0}%", v * 100.0),
        _ => format!("{:+.1} mm", v * 1000.0),
    }
}

const HSV_NAMES: [&str; 3] = ["Hue", "Strength", "Brightness"];

fn vivid(own: bool, s: f32, v: f32) -> (f32, f32) {
    if own || s < 0.15 || v < 0.15 { (s.max(0.8), v.max(0.8)) } else { (s, v) }
}

/// The colour block's parts, against its row rect `r`.
struct ColourLay {
    own_tile: Rect,
    own_btn: Rect,
    swatches: Vec<Rect>,
    wheel: WheelGeo,
    /// Hex and hue / strength / brightness read out beside the wheel.
    readout: Rect,
}

fn colour_lay(r: Rect) -> ColourLay {
    let own_tile = Rect::new(r.x, r.y + 70.0, 56.0, 56.0);
    let own_btn = Rect::new(r.right() - 200.0, r.y + 76.0, 200.0, 44.0);
    let per_row = (((r.w + SWATCH_GAP) / (SWATCH_D + SWATCH_GAP)).floor() as usize).max(1);
    let swatches = (0..ey::PRESETS.len())
        .map(|k| {
            let (row, col) = (k / per_row, k % per_row);
            Rect::new(r.x + col as f32 * (SWATCH_D + SWATCH_GAP), r.y + 146.0 + row as f32 * (SWATCH_D + 10.0), SWATCH_D, SWATCH_D)
        })
        .collect::<Vec<_>>();
    let y0 = swatches.last().map_or(r.y + 146.0, |s| s.bottom()) + 26.0;
    let wheel = WheelGeo::new(r.x + WHEEL_R + 4.0, y0 + WHEEL_R + 4.0, WHEEL_R, WHEEL_RING);
    let readout = Rect::new(r.x + 2.0 * WHEEL_R + 40.0, y0 + 20.0, (r.w - 2.0 * WHEEL_R - 40.0).max(80.0), 2.0 * WHEEL_R - 40.0);
    ColourLay { own_tile, own_btn, swatches, wheel, readout }
}

/// The eye colour now (chosen, or `None` = own) and whether it can be changed, with the reason when not.
fn eye_state() -> (Option<[u8; 3]>, Result<&'static str, &'static str>) {
    let g = ey::lock();
    let ok = if !g.enabled {
        Err("Eye colour needs texture_override = on in villain-wear-render.txt.")
    } else {
        g.character.ok_or("Pick a character in the Model tab to change their eye colour.")
    };
    (g.rgb, ok)
}

#[derive(Default)]
pub struct BodyPanel {
    part: Part,
    scroll: f32,
    drag: Option<Src>,
    /// Pad / keyboard focus: index into `focus_list()`.
    focus: usize,
    /// The wheel part being dragged: the hue ring or the strength / brightness square.
    hsv_drag: Option<WheelPart>,
    /// The wheel's hue, kept while the strength is 0 (grey has no hue of its own).
    hue: f32,
    /// The swatch the pad points at.
    swatch: usize,
    /// The pad's focused swatch is being previewed (the mouse hover then leaves the preview alone).
    pad_preview: bool,
    /// The pointer as last seen (a move ends the pad's preview).
    last_mouse: Option<(f32, f32)>,
    /// True once the pointer has actually moved on the Eyes page (prevents auto-previewing a swatch under a stationary cursor on tab entry).
    hover_armed: bool,
}

impl BodyPanel {
    pub fn new(part: Part) -> BodyPanel {
        BodyPanel { part, focus: if part == Part::Eyes { 2 } else { 0 }, ..BodyPanel::default() }
    }

    /// The page is left (another tab): no swatch is previewed and the pad's preview is over.
    pub fn release_preview(&mut self) {
        self.pad_preview = false;
        self.hover_armed = false;
        self.last_mouse = None;
        self.drag = None;
        self.hsv_drag = None;
        if self.part == Part::Eyes {
            ey::ui_hover(None);
        }
    }

    fn face(&self) -> bool {
        matches!(self.part, Part::Face | Part::Eyes)
    }

    fn reset(&self) {
        match self.part {
            Part::Skin => {
                sk::ui_reset();
            }
            Part::Body => {
                shared::ui_reset_all();
                fit::ui_reset_all();
                if jg::lock().enabled {
                    for (i, c) in jg::JG_CTLS.iter().enumerate() {
                        jg::ui_set(i, c.def);
                    }
                }
            }
            Part::Face | Part::Eyes => {
                for r in rows(self.part) {
                    if let Row::Slider(Src::Face(i)) = r {
                        fp::ui_set(i, 0.0);
                    }
                }
                if self.part == Part::Eyes {
                    ey::ui_set(None);
                }
            }
        }
    }

    fn content_h(&self) -> f32 {
        sliders::content_h(rows(self.part).into_iter().map(row_h))
    }

    fn layout(&self, view: Rect) -> Vec<(Row, Rect)> {
        sliders::lay(view, self.scroll, rows(self.part).into_iter().map(|r| (r, row_h(r))))
    }

    fn spots(&self, view: Rect) -> Spots<Foc> {
        let lay = self.layout(view);
        let rect = |r: Row| lay.iter().find(|x| x.0 == r).map_or(Rect::default(), |x| x.1);
        Spots(
            focus_list(self.part)
                .into_iter()
                .map(|f| {
                    let r = match f {
                        Foc::Reset => sliders::reset_button(view),
                        Foc::Slider(s) => rect(Row::Slider(s)),
                        Foc::SkinSwatches => rect(Row::Swatches),
                        Foc::Own | Foc::EyeSwatches | Foc::Hsv(_) => rect(Row::Colour),
                    };
                    (f, r)
                })
                .collect(),
        )
    }

    fn focused(&self) -> Foc {
        let list = focus_list(self.part);
        list[self.focus.min(list.len() - 1)]
    }

    /// The swatch chips of the swatch row, five to a line.
    fn swatch_rects(row: Rect) -> Vec<Rect> {
        let (cols, gap) = (5usize, 14.0);
        let w = ((row.w - gap * (cols as f32 - 1.0)) / cols as f32).min(150.0);
        (0..sk::PRESETS.len())
            .map(|i| Rect::new(row.x + (i % cols) as f32 * (w + gap), row.y + 6.0 + (i / cols) as f32 * 58.0, w, 30.0))
            .collect()
    }

    fn editable_hsv(&self) -> Option<(bool, f32, f32, f32)> {
        let (rgb, st) = eye_state();
        st.ok()?;
        let (h, s, v) = rgb_to_hsv(rgb.unwrap_or(EYE_DEFAULT), self.hue);
        Some((rgb.is_none(), h, s, v))
    }

    fn put_hsv(&mut self, h: f32, s: f32, v: f32) {
        self.hue = h;
        ey::ui_set(Some(hsv_to_rgb(h, s, v)));
    }

    /// Sets the eye colour from the wheel values (`k` the one that moved, to `t` in 0..1).
    fn set_hsv(&mut self, k: u8, t: f32) {
        let Some((_, mut h, mut s, mut v)) = self.editable_hsv() else { return };
        match k {
            0 => h = t.clamp(0.0, 1.0) * 359.0,
            1 => s = t.clamp(0.0, 1.0),
            _ => v = t.clamp(0.0, 1.0),
        }
        self.put_hsv(h, s, v);
    }

    /// The ring: hue `deg`; from the character's own or a near-grey colour, strength and brightness come up so the
    /// hue shows (as the hair wheel does).
    fn set_hue(&mut self, deg: f32) {
        let Some((own, _, s, v)) = self.editable_hsv() else { return };
        let (s, v) = vivid(own, s, v);
        self.put_hsv(deg.rem_euclid(360.0).min(359.0), s, v);
    }

    fn hsv_of(&self, rgb: Option<[u8; 3]>) -> [f32; 3] {
        let (h, s, v) = rgb_to_hsv(rgb.unwrap_or(EYE_DEFAULT), self.hue);
        [h / 359.0, s, v]
    }

    fn on_stick(&mut self, left: (f32, f32), right: (f32, f32), dt_s: f32) -> bool {
        if self.part != Part::Eyes {
            return false;
        }
        let Some((own, mut h, mut s, mut v)) = self.editable_hsv() else { return false };
        let mut changed = false;
        if let Some(nh) = sw::stick_hue(left) {
            (s, v) = vivid(own, s, v);
            let nh = nh.rem_euclid(360.0).min(359.0);
            if (nh - h).abs() >= 0.5 || own {
                h = nh;
                changed = true;
            }
        }
        if right != (0.0, 0.0) {
            let ns = (s + right.0 * sw::STICK_RATE * dt_s).clamp(0.0, 1.0);
            let nv = (v + right.1 * sw::STICK_RATE * dt_s).clamp(0.0, 1.0);
            if (ns - s).abs() >= 1e-4 || (nv - v).abs() >= 1e-4 || own {
                s = ns;
                v = nv;
                changed = true;
            }
        }
        if !changed {
            return false;
        }
        self.put_hsv(h, s, v);
        true
    }

    fn on_key(&mut self, view: Rect, k: Key) -> bool {
        let n = focus_list(self.part).len();
        self.focus = self.focus.min(n - 1);
        let dir = if k == Key::Right { 1.0 } else { -1.0 };
        let eye_ok = eye_state().1.is_ok();
        match (k, self.focused()) {
            (Key::Up, _) => self.focus = self.focus.saturating_sub(1),
            (Key::Down, _) => self.focus = (self.focus + 1).min(n - 1),
            (Key::Left | Key::Right, Foc::SkinSwatches) => {
                let d: i64 = if k == Key::Right { 1 } else { -1 };
                let at = sk::lock().values.preset_index().map_or(if d > 0 { -1 } else { sk::PRESETS.len() as i64 }, |i| i as i64);
                sk::ui_preset((at + d).clamp(0, sk::PRESETS.len() as i64 - 1) as usize);
            }
            (Key::Left | Key::Right, Foc::Slider(s)) => {
                let live = match s {
                    Src::Size | Src::Body(_) => shared::available(),
                    Src::Face(_) => face_live(),
                    _ => true,
                };
                if live {
                    let v = self::view();
                    let (pos, lo, hi) = v.track(s);
                    let own = v.own_at(s);
                    let new = step_pos(pos, lo, hi, own, dir);
                    Self::put(s, if (new - own).abs() <= 1e-6 { None } else { Some(new) });
                }
            }
            (Key::Left | Key::Right, Foc::EyeSwatches) => {
                let n = ey::PRESETS.len();
                self.swatch = if k == Key::Right { (self.swatch + 1) % n } else { (self.swatch + n - 1) % n };
            }
            (Key::Left | Key::Right, Foc::Hsv(c)) => {
                if eye_ok {
                    let t = self.hsv_of(eye_state().0)[c as usize];
                    self.set_hsv(c, t + dir * 0.02);
                }
            }
            (Key::Left | Key::Right, _) => {}
            (Key::Accept, Foc::Reset) => self.reset(),
            (Key::Accept, Foc::SkinSwatches) => {
                sk::ui_reset();
            }
            (Key::Accept, Foc::Slider(s)) => {
                if !matches!(s, Src::Face(_)) || face_live() {
                    Self::put(s, None);
                }
            }
            (Key::Accept, Foc::EyeSwatches) if eye_ok => {
                ey::ui_set(Some(ey::PRESETS[self.swatch].1));
            }
            (Key::Accept, Foc::Own) if eye_ok => {
                ey::ui_set(if eye_state().0.is_some() { None } else { Some(ey::PRESETS[self.swatch].1) });
            }
            (Key::Accept, _) => {}
            _ => return false,
        }
        if self.face() {
            // Preview the focused swatch immediately whenever pad focus is on Swatches (Up/Down or Left/Right).
            self.pad_preview = self.part == Part::Eyes && self.focused() == Foc::EyeSwatches;
            ey::ui_hover(if self.pad_preview { Some(ey::PRESETS[self.swatch].1) } else { None });
        }
        self.scroll_to_focus(view);
        true
    }

    fn scroll_to_focus(&mut self, view: Rect) {
        let f = self.focused();
        if f == Foc::Reset {
            self.scroll = 0.0;
            return;
        }
        let h = self.content_h();
        let rect = self.spots(view).rect(f);
        sliders::follow(&mut self.scroll, view, rect, h);
    }

    fn paint(&self, g: &mut Gfx, view: Rect, pad: bool) {
        let focus = pad.then(|| self.focused());
        let v = self::view();
        g.clip(view);
        if self.part == Part::Skin && !sk::lock().enabled {
            g.text("Skin tone is not available right now.", view.x + PAD, view.y + 24.0, T_BODY - 2.0, Weight::Regular, WARNING);
            g.unclip();
            return;
        }
        let (live, note) = if self.face() {
            let (live, reason) = (face_live(), fp::lock().reason.clone());
            let note = if !live {
                if reason.is_empty() { "Waiting for the preview character. Face sliders work once it stands.".to_string() } else { reason }
            } else {
                "Changes show on the preview character and are kept for this character. Method: Modmee (KLVS and Z-ROX).".to_string()
            };
            (live, note)
        } else if !v.ready {
            (false, if v.reason.is_empty() { "Waiting for the character to stand. Sliders work once it does.".to_string() } else { v.reason.clone() })
        } else {
            (true, "Changes preview live on the character in front of you; press Wear to save.".to_string())
        };
        sliders::head(g, view, &note, live, if self.part == Part::Skin { "Reset" } else { "Reset all" }, focus == Some(Foc::Reset));
        let (top, bottom) = (view.y + TOP_H, view.y + TOP_H + (view.h - TOP_H).max(0.0));
        for (r, rect) in self.layout(view) {
            if rect.bottom() < top || rect.y > bottom {
                continue;
            }
            match r {
                Row::Section(label) => {
                    g.text(label, rect.x, rect.y + 40.0, T_SECTION, Weight::Semibold, CHAMPAGNE);
                    g.line(rect.x, rect.bottom() - 6.0, rect.right(), rect.bottom() - 6.0, 1.0, STEEL);
                }
                Row::FaceHead(label) => {
                    g.text(label, rect.x, rect.y + 20.0, T_SECTION, Weight::Semibold, CHAMPAGNE);
                    g.line(rect.x, rect.bottom() - 6.0, rect.right(), rect.bottom() - 6.0, 1.0, STEEL);
                }
                Row::Head(label) => {
                    g.text(label, rect.x, rect.y + 26.0, T_BODY, Weight::Semibold, IVORY);
                }
                Row::FitnessHead => {
                    g.text("Physique", rect.x, rect.y + 26.0, T_BODY, Weight::Semibold, IVORY);
                    g.text_in("Lucia and Jason only", Rect::new(rect.x, rect.y + 6.0, rect.w, 28.0), T_CAPTION, Weight::Regular, MIST_DIM, Align::Right);
                }
                Row::Swatches => {
                    let cur = sk::lock().values.preset_index();
                    for (i, (chip, p)) in Self::swatch_rects(rect).into_iter().zip(sk::PRESETS.iter()).enumerate() {
                        g.rrect(chip, RADIUS, Color::rgb(u32::from(p.rgb[0]) << 16 | u32::from(p.rgb[1]) << 8 | u32::from(p.rgb[2])));
                        if cur == Some(i) {
                            g.stroke(chip.inset(-3.0), RADIUS + 3.0, 3.0, CHAMPAGNE_HI);
                        }
                        g.text_in(p.name, Rect::new(chip.x - 10.0, chip.bottom() + 2.0, chip.w + 20.0, 22.0), T_CAPTION, Weight::Regular, if cur == Some(i) { IVORY } else { MIST_DIM }, Align::Center);
                    }
                    if focus == Some(Foc::SkinSwatches) {
                        g.stroke(rect.inset(-3.0), RADIUS, 3.0, CHAMPAGNE_HI);
                    }
                }
                Row::Colour => self.draw_colour(g, rect, focus),
                Row::Slider(s) => {
                    self.draw_row(g, &v, s, rect);
                    if focus == Some(Foc::Slider(s)) {
                        g.stroke(rect.inset(-3.0), RADIUS, 3.0, CHAMPAGNE_HI);
                    }
                }
            }
        }
        g.unclip();
        sliders::scrollbar(g, view.right(), view.y, view.h, self.content_h(), self.scroll);
    }

    fn draw_row(&self, g: &mut Gfx, v: &View, s: Src, rect: Rect) {
        let label = match s {
            Src::Size => "Size".to_string(),
            Src::Fitness(i) => nice(fit::CTLS[i].label.trim_end_matches(" (Game)")),
            Src::Body(i) => nice(bp::SLIDERS[i].label),
            Src::Bounce(i) => bounce_label(i).to_string(),
            Src::Skin(i) => nice(sk::SK_CTLS[i].label),
            Src::Face(i) => fp::FACE_CTLS[i].label.to_string(),
        };
        let live = match s {
            Src::Bounce(_) => jg::lock().enabled,
            Src::Skin(_) => sk::lock().enabled,
            Src::Fitness(_) => fit_live(),
            Src::Face(_) => face_live(),
            Src::Size | Src::Body(_) => v.ready,
        };
        let (pos, lo, hi) = v.track(s);
        let changed = match s {
            Src::Size => v.ov.size.is_some(),
            Src::Fitness(i) => fit::lock().values[i] != fit::DEFAULT_RANK,
            Src::Bounce(_) | Src::Skin(_) => (pos - v.own_at(s)).abs() > 1e-6,
            Src::Face(_) => pos != 0.0,
            Src::Body(_) => pos.abs() > bp::EPS,
        };
        let value = match s {
            Src::Size => format!("{:.3}x", pos),
            Src::Fitness(_) => format!("{}", pos.round() as i32),
            Src::Bounce(_) => format!("{:.2}", pos),
            Src::Skin(_) => format!("{:+}", pos.round() as i32),
            Src::Face(i) => value_text(i, pos),
            Src::Body(_) => format!("{:+.2}", pos),
        };
        sliders::slider(g, rect, &Slider { label: &label, pos, lo, hi, own: v.own_at(s), live, changed, held: v.let_go(s), dragged: self.drag == Some(s), value });
    }

    fn draw_colour(&self, g: &mut Gfx, r: Rect, focus: Option<Foc>) {
        let (rgb, state) = eye_state();
        let on = state.is_ok();
        let l = colour_lay(r);
        g.text("Eye colour", r.x, r.y + 20.0, T_SECTION, Weight::Semibold, CHAMPAGNE);
        g.line(r.x, r.y + HEAD_H - 6.0, r.right(), r.y + HEAD_H - 6.0, 1.0, STEEL);
        let (tile_c, line) = match (rgb, state) {
            (_, Err(why)) => (STEEL_HI, why.to_string()),
            (Some(c), Ok(lead)) => (rgb_color(c), format!("{}'s eyes: {}   (previewed live, saved on Wear)", lead, rgb_to_hex(c))),
            (None, Ok(lead)) => (STEEL_HI, format!("{}'s eyes: default   (click Custom, a swatch, or the wheel to recolor)", lead)),
        };
        g.rrect(l.own_tile, 28.0, tile_c);
        g.stroke(l.own_tile, 28.0, 1.5, Color::rgba(0xFFFFFF, 70));
        g.paragraph(&line, Rect::new(l.own_tile.right() + 16.0, l.own_tile.y + 4.0, (l.own_btn.x - l.own_tile.right() - 32.0).max(80.0), 52.0), T_BODY - 2.0, Weight::Regular, if on { MIST } else { WARNING }, 2);
        let custom_active = on && rgb.is_some();
        g.rrect(l.own_btn, RADIUS, if custom_active { CHAMPAGNE.faded(0.22) } else { STEEL_HI });
        if custom_active {
            g.stroke(l.own_btn, RADIUS, 1.5, CHAMPAGNE);
        }
        let own_lbl = if rgb.is_some() { "Reset to Default" } else { "Custom" };
        g.text_in(own_lbl, l.own_btn, T_BODY - 1.0, Weight::Semibold, if on { IVORY } else { MIST_DIM }, Align::Center);
        if focus == Some(Foc::Own) {
            g.stroke(l.own_btn.inset(-3.0), RADIUS + 3.0, 3.0, CHAMPAGNE_HI);
        }
        for (k, s) in l.swatches.iter().enumerate() {
            let c = ey::PRESETS[k].1;
            let (cx, cy, rad) = (s.x + s.w / 2.0, s.y + s.h / 2.0, s.w / 2.0);
            g.circle(cx, cy, rad, if on { rgb_color(c) } else { rgb_color(c).faded(0.35) });
            if rgb == Some(c) {
                g.ring(cx, cy, rad + 2.0, 3.0, IVORY);
            } else {
                g.ring(cx, cy, rad, 1.0, Color::rgba(0xFFFFFF, 65));
            }
            if focus == Some(Foc::EyeSwatches) && self.swatch == k {
                g.ring(cx, cy, rad + 5.0, 3.0, CHAMPAGNE_HI);
            }
        }
        if focus == Some(Foc::EyeSwatches) {
            if let Some(s) = l.swatches.get(self.swatch) {
                g.text(ey::PRESETS[self.swatch].0, s.x, s.bottom() + 18.0, T_BODY - 3.0, Weight::Regular, MIST_DIM);
            }
        }
        let t = self.hsv_of(rgb);
        let hsv_focus = match focus {
            Some(Foc::Hsv(k)) => Some(k as usize),
            _ => None,
        };
        sw::draw_wheel(g, l.wheel, t[0] * 359.0, t[1], t[2], on, rgb.is_some(), hsv_focus.is_some());
        let rd = l.readout;
        let hex = rgb.map_or("Default".to_string(), rgb_to_hex);
        g.text(&hex, rd.x, rd.y + 20.0, T_SECTION, Weight::Semibold, if rgb.is_some() { IVORY } else { MIST_DIM });
        let vals = [format!("{:.0}", t[0] * 359.0), format!("{:.0}%", t[1] * 100.0), format!("{:.0}%", t[2] * 100.0)];
        for (k, name) in HSV_NAMES.iter().enumerate() {
            let y = rd.y + 60.0 + k as f32 * 34.0;
            let sel = hsv_focus == Some(k);
            let c = if sel { CHAMPAGNE_HI } else if on { MIST } else { MIST_DIM };
            g.text(&format!("{name}  {}", vals[k]), rd.x, y, T_BODY - 2.0, if sel { Weight::Semibold } else { Weight::Regular }, c);
        }
        g.text("L-stick / ring: hue.  R-stick / square: strength & brightness.", rd.x, rd.y + 60.0 + 3.0 * 34.0 + 4.0, T_BODY - 4.0, Weight::Regular, MIST_DIM);
    }

    fn colour_pointer(&mut self, view: Rect, (mx, my): (f32, f32), inside: bool, down: bool, click: bool, wheel: f32) -> Option<bool> {
        if click && inside && sliders::reset_button(view).contains(mx, my) {
            self.reset();
            return Some(true);
        }
        let rect = self.layout(view).into_iter().find(|(x, _)| *x == Row::Colour)?.1;
        let l = colour_lay(rect);
        let in_body = inside && my >= view.y + TOP_H;
        let eye_ok = eye_state().1.is_ok();
        // hovering a swatch previews it once the pointer has moved on this page; not while a wheel drag runs
        let hovered = if in_body && eye_ok && self.hover_armed && self.hsv_drag.is_none() {
            l.swatches.iter().position(|s| s.inset(-3.0).contains(mx, my))
        } else {
            None
        };
        if !self.pad_preview {
            ey::ui_hover(hovered.map(|k| ey::PRESETS[k].1));
        }
        if click && in_body && eye_ok {
            if l.own_btn.contains(mx, my) {
                ey::ui_set(if eye_state().0.is_some() { None } else { Some(ey::PRESETS[self.swatch].1) });
                return Some(true);
            }
            if let Some(k) = l.swatches.iter().position(|s| s.inset(-3.0).contains(mx, my)) {
                self.swatch = k;
                ey::ui_set(Some(ey::PRESETS[k].1));
                return Some(true);
            }
            if self.drag.is_none() {
                self.hsv_drag = l.wheel.part_at(mx, my, 4.0).or(self.hsv_drag);
            }
        }
        match (self.hsv_drag, down || click) {
            (Some(WheelPart::Ring), true) => self.set_hue(sw::hue_at(mx - l.wheel.cx, my - l.wheel.cy)),
            (Some(WheelPart::Square), true) => {
                let (sf, vf) = l.wheel.square_sv(mx, my);
                let Some((_, h, _, _)) = self.editable_hsv() else { return Some(true) };
                self.put_hsv(h, sf.clamp(0.0, 1.0), vf.clamp(0.0, 1.0));
            }
            _ => {
                let (_, h, _, _) = self.editable_hsv().filter(|_| wheel != 0.0 && in_body && l.wheel.part_at(mx, my, 4.0).is_some())?;
                self.set_hue(h + if wheel > 0.0 { 3.0 } else { -3.0 });
            }
        }
        Some(true)
    }

    fn on_pointer(&mut self, view: Rect, mouse: Option<(f32, f32)>, down: bool, click: bool, wheel: f32) -> bool {
        if !down {
            self.drag = None;
            self.hsv_drag = None;
        }
        let inside = mouse.is_some_and(|(x, y)| view.contains(x, y));
        let Some((mx, my)) = mouse else {
            // no pointer: a swatch it hovered is not hovered any more (the pad's own preview stays)
            if self.part == Part::Eyes && !self.pad_preview {
                ey::ui_hover(None);
            }
            return sliders::scroll_by(view, inside, wheel, self.content_h(), &mut self.scroll);
        };
        // the mouse moved or clicked: it takes the preview back from the pad and arms swatch hover
        if click || self.last_mouse.is_some_and(|(x, y)| (x - mx).abs() + (y - my).abs() > 1.0) {
            self.pad_preview = false;
            self.hover_armed = true;
        }
        self.last_mouse = Some((mx, my));
        if self.part == Part::Eyes {
            if let Some(used) = self.colour_pointer(view, (mx, my), inside, down, click, wheel) {
                return used;
            }
        }
        let mut used = sliders::scroll_by(view, inside, wheel, self.content_h(), &mut self.scroll);
        let any_live = match self.part {
            Part::Skin => sk::lock().enabled,
            Part::Body => shared::available() || fit_live() || jg::lock().enabled,
            Part::Face | Part::Eyes => face_enabled(),
        };
        if !any_live {
            return used || inside && click;
        }
        if click && inside {
            used = true;
            if sliders::reset_button(view).contains(mx, my) {
                self.reset();
                return true;
            }
            if my >= view.y + TOP_H {
                for (r, rect) in self.layout(view) {
                    if r == Row::Swatches && rect.contains(mx, my) {
                        if let Some(i) = Self::swatch_rects(rect).iter().position(|c| c.contains(mx, my)) {
                            sk::ui_preset(i);
                        }
                        break;
                    }
                    let Row::Slider(s) = r else { continue };
                    if !row_live(s) || !rect.contains(mx, my) {
                        continue;
                    }
                    match sliders::grab(rect, mx) {
                        Some(true) => self.drag = Some(s),
                        // the value: back to the character's own
                        Some(false) => Self::put(s, None),
                        None => {}
                    }
                    break;
                }
            }
        }
        if let (Some(s), true) = (self.drag, down || click) {
            used = true;
            if let Some((_, rect)) = self.layout(view).into_iter().find(|(x, _)| *x == Row::Slider(s)) {
                let v = self::view();
                let (_, lo, hi) = v.track(s);
                Self::put(s, sliders::drag_to(rect, mx, lo, hi, v.own_at(s)).map(|p| if s == Src::Size { p.clamp(lo, hi) } else { p }));
            }
        }
        used
    }

    /// `None` = the character's own.
    fn put(s: Src, pos: Option<f32>) {
        match s {
            Src::Size => {
                shared::ui_set_size(pos);
            }
            Src::Body(i) => {
                shared::ui_set_slider(i, pos.unwrap_or(0.0));
            }
            Src::Fitness(i) => match pos {
                Some(v) => {
                    fit::ui_set(i, v.round() as i32);
                }
                None => {
                    fit::ui_reset_one(i);
                }
            },
            Src::Bounce(i) => {
                jg::ui_set(i, pos.unwrap_or(jg::JG_CTLS[i].def));
            }
            Src::Skin(i) => {
                sk::ui_set(i, pos.unwrap_or(sk::SK_CTLS[i].def));
            }
            Src::Face(i) => {
                fp::ui_set(i, pos.unwrap_or(0.0));
            }
        }
    }
}

impl Panel for BodyPanel {
    fn live(&self) -> bool {
        match self.part {
            Part::Skin => skin_enabled(),
            Part::Body => enabled(),
            Part::Face => face_enabled(),
            Part::Eyes => true,
        }
    }

    fn header(&self) -> (&'static str, &'static str) {
        match self.part {
            Part::Skin => ("Skin", "Skin tone and how it matches across the body"),
            Part::Body => ("Body", "Shape and proportions"),
            Part::Eyes => ("Eyes", "Eye colour and the eyes' shape"),
            Part::Face => ("Face", "Each feature is its own control"),
        }
    }

    fn at_top(&self) -> bool {
        self.focus == 0
    }

    fn wheel_focused(&self) -> bool {
        self.part == Part::Eyes && matches!(self.focused(), Foc::Hsv(_))
    }

    fn key(&mut self, view: Rect, _env: &Env, k: Key) -> bool {
        self.on_key(view, k)
    }

    fn pointer(&mut self, view: Rect, _env: &Env, p: Pointer) -> (bool, bool) {
        (self.on_pointer(view, p.mouse, p.down, p.click, p.wheel), true)
    }

    fn stick(&mut self, _env: &Env, left: (f32, f32), right: (f32, f32), dt_s: f32) -> bool {
        self.on_stick(left, right, dt_s)
    }

    fn draw(&self, g: &mut Gfx, view: Rect, _env: &Env, pad: bool) {
        self.paint(g, view, pad);
    }

    fn leave(&mut self) {
        self.release_preview();
    }
}

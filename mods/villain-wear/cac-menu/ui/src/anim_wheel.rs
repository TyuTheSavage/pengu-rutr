//! The animation wheel's picture (findings/CN-animations-and-wheel.md s C; logic in `cac_core::anim_wheel`). Drawn into
//! the overlay canvas by `Presenter::draw_wheel` while the studio menu is closed: a translucent disk in the middle of
//! the screen, up to eight labelled slices around a centre "Stop", the page's group above, what plays and any refusal
//! below, then the hints for the device that opened it. Only the wheel is drawn; the rest of the screen stays the title.
//! Cheap shapes only (circles, rounded rects, lines, one small marker): the software canvas redraws it on change.

use crate::canvas::{Color, Rect};
use crate::gfx::{Align, Gfx};
use crate::text::Weight;
use crate::theme::*;

/// Outer radius, centre radius and label radius (design units, height 1440).
pub const R_OUT: f32 = 320.0;
pub const R_IN: f32 = 110.0;
pub const R_LABEL: f32 = 215.0;
const PILL_W: f32 = 176.0;
const PILL_H: f32 = 48.0;

/// What the wheel shows; equal views draw the same picture (the driver redraws only on change).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WheelView {
    /// The page's group ("Favourites", "Dances").
    pub title: String,
    /// "1 / 3" when the group has more than one page, else empty; `pages` counts every page of the wheel.
    pub page: String,
    pub pages: usize,
    pub labels: Vec<String>,
    /// The highlighted slice; None = the centre (Stop).
    pub sel: Option<usize>,
    /// The mouse pointer as a fraction of `R_OUT` (x right, y up), once the mouse moved.
    pub pointer: Option<(f32, f32)>,
    pub playing: Option<String>,
    pub refusal: Option<String>,
    /// Shown instead of slices when there is nothing to list.
    pub empty_note: Option<String>,
    pub hints: String,
    /// The Animations page of the title's own wheel (`anim_wheel_mode = game_wheel`): a dark disk covers the title's
    /// wheel behind ours, the tabs show above (Items, Weapons, Animations), the centre reads "Close".
    pub game: bool,
}

/// Radius of the disk that covers the title's wheel behind our page (design units, height 1440). UNVERIFIED against
/// the title's wheel on screen: centred and smaller than this is assumed.
pub const R_COVER: f32 = 470.0;

/// The hint line for the device that opened the wheel.
pub fn hints(pad: bool, playstation: bool) -> String {
    match (pad, playstation) {
        (true, false) => "Release or A: play    B: cancel    Y: stop    D-pad Left / Right, RB: page".into(),
        (true, true) => "Release or Cross: play    Circle: cancel    Triangle: stop    D-pad Left / Right, R1: page".into(),
        (false, _) => "Release, click or Enter: play    Esc or right click: cancel    Space: stop    Q / E, wheel: page".into(),
    }
}

/// The hint line on the title wheel's Animations page.
pub fn game_hints(playstation: bool) -> String {
    if playstation {
        "Release L1: play    Triangle: stop    Hold Triangle: favourite on / off    D-pad Left / Right: page    R1: Items".into()
    } else {
        "Release LB: play    Y: stop    Hold Y: favourite on / off    D-pad Left / Right: page    RB: Items".into()
    }
}

/// Draws the wheel centred in a `w` x `h` design-unit screen (the canvas must be cleared to transparent first).
pub fn draw(g: &mut Gfx, v: &WheelView, w: f32, h: f32) {
    let (cx, cy) = (w / 2.0, h / 2.0);
    let n = v.labels.len();
    if v.game {
        // over the title's own wheel (it stays open behind ours while LB is held)
        g.circle(cx, cy, R_COVER, Color::rgba(0x000000, 246));
        let names = ["Items", "Weapons", "Animations"];
        let (tw, th, gap) = (200.0, 44.0, 12.0);
        let x0 = cx - (3.0 * tw + 2.0 * gap) / 2.0;
        let y0 = cy - R_OUT - 140.0;
        for (i, name) in names.iter().enumerate() {
            let r = Rect::new(x0 + i as f32 * (tw + gap), y0, tw, th);
            let on = i == 2;
            g.rrect(r, th / 2.0, if on { CHAMPAGNE } else { GRAPHITE.with_alpha(215) });
            g.text_in(name, r.inset(10.0), T_BODY, if on { Weight::Semibold } else { Weight::Regular }, if on { GRAPHITE } else { MIST }, Align::Center);
        }
    }
    // the disk and its rim
    g.circle(cx, cy, R_OUT + 10.0, Color::rgba(0x000000, 70));
    g.circle(cx, cy, R_OUT, SLATE.with_alpha(222));
    g.ring(cx, cy, R_OUT, 2.0, STEEL_HI);
    // separators between slices
    if n >= 2 {
        for i in 0..n {
            let a = std::f32::consts::TAU * (i as f32 + 0.5) / n as f32;
            let (dx, dy) = (a.sin(), -a.cos());
            g.line(cx + dx * (R_IN + 10.0), cy + dy * (R_IN + 10.0), cx + dx * (R_OUT - 12.0), cy + dy * (R_OUT - 12.0), 1.5, STEEL);
        }
    }
    // the slices' labels
    for (i, label) in v.labels.iter().enumerate() {
        let (dx, dy) = cac_core::anim_wheel::slice_dir(i, n);
        let (px, py) = (cx + dx * R_LABEL, cy - dy * R_LABEL);
        let r = Rect::new(px - PILL_W / 2.0, py - PILL_H / 2.0, PILL_W, PILL_H);
        let on = v.sel == Some(i);
        if on {
            g.rrect(r, PILL_H / 2.0, CHAMPAGNE);
            // a marker on the rim, pointing out
            let (mx, my) = (cx + dx * (R_OUT - 6.0), cy - dy * (R_OUT - 6.0));
            let (nx, ny) = (dy, dx); // the rim's tangent (screen axes)
            g.poly(&[(mx + dx * 14.0, my - dy * 14.0), (mx + nx * 12.0, my + ny * 12.0), (mx - nx * 12.0, my - ny * 12.0)], CHAMPAGNE_HI);
        } else {
            g.rrect(r, PILL_H / 2.0, SLATE_HI.with_alpha(200));
        }
        g.text_in(label, r.inset(12.0), T_BODY, if on { Weight::Semibold } else { Weight::Regular }, if on { GRAPHITE } else { IVORY }, Align::Center);
    }
    if let Some(note) = &v.empty_note {
        g.text_in(note, Rect::new(cx - R_OUT + 30.0, cy - R_OUT / 2.0 - 30.0, 2.0 * R_OUT - 60.0, 40.0), T_CAPTION, Weight::Regular, MIST, Align::Center);
    }
    // the centre: Stop
    let stop = v.sel.is_none();
    let centre_on = if v.game { STEEL.with_alpha(235) } else { DANGER.with_alpha(230) };
    g.circle(cx, cy, R_IN - 8.0, if stop { centre_on } else { GRAPHITE.with_alpha(235) });
    g.ring(cx, cy, R_IN - 8.0, 2.0, if stop { IVORY } else { STEEL_HI });
    let centre = if v.game { "Close" } else { "Stop" };
    g.text_in(centre, Rect::new(cx - R_IN, cy - 22.0, 2.0 * R_IN, 44.0), T_SECTION, Weight::Semibold, IVORY, Align::Center);
    if let Some((fx, fy)) = v.pointer {
        g.circle(cx + fx * R_OUT, cy - fy * R_OUT, 8.0, IVORY.with_alpha(220));
        g.ring(cx + fx * R_OUT, cy - fy * R_OUT, 8.0, 2.0, GRAPHITE);
    }
    // above: the group and the page
    let title = if v.page.is_empty() { format!("Animations: {}", v.title) } else { format!("Animations: {}  {}", v.title, v.page) };
    let top = Rect::new(cx - 360.0, cy - R_OUT - 78.0, 720.0, 52.0);
    g.rrect(top, 26.0, GRAPHITE.with_alpha(215));
    g.text_in(&title, top.inset(18.0), T_SECTION, Weight::Semibold, CHAMPAGNE_HI, Align::Center);
    // below: what plays, a refusal, the hints
    let mut y = cy + R_OUT + 24.0;
    let mut line = |g: &mut Gfx, s: &str, c: Color, size: f32| {
        let r = Rect::new(cx - 520.0, y, 1040.0, size * 1.9);
        g.rrect(r, size * 0.95, GRAPHITE.with_alpha(200));
        g.text_in(s, r.inset(14.0), size, Weight::Regular, c, Align::Center);
        y += size * 1.9 + 8.0;
    };
    if let Some(p) = &v.playing {
        line(g, &format!("Playing: {p}"), SUCCESS, T_BODY);
    }
    if let Some(r) = &v.refusal {
        line(g, r, WARNING, T_BODY);
    }
    if !v.hints.is_empty() {
        line(g, &v.hints, MIST, T_CAPTION);
    }
}

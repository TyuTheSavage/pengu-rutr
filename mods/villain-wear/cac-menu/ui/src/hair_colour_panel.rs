//! The Hair tab's "Any colour" chip (owner 12-11: custom hair colour from Modmee's work). A widget over
//! `cac_body_pure::haircol`: the DLL (`hair_colour.rs`) says whether the title's colour tables are ready and which lead
//! the preview copy is; this draws the shared RGB/HSV spectrum wheel (120-segment hue ring + 40-strip gradient S/V
//! square), live `#RRGGBB` readout + 8 recent dots, the tips toggle, root-to-tip ramp, streak slider, and the full
//! shade-sorted title swatch deck of the title's hair colours (`ped_tint_hair` only, owner 12-17). Keep makes it the lead's look;
//! Wear (the studio's) puts the kept look on the lead's own ped. Method: Modmee haircol.inc (KLVS, Z-ROX),
//! GPL-3.0-or-later; credit "KLVS and Z-ROX".
//!
//! Keys, as Modmee's wheel: Left / Right hue, Up / Down brightness, the variation keys (`,` / `.`) strength,
//! Home the title's own colour, Enter Keep. Up at full brightness walks up to the buttons above the wheel, Down at
//! none to the streak slider and the buttons below; there Left / Right move along a row (on the slider: change it)
//! and A presses. Mouse: press and drag on the ring, square or slider; click any game hair swatch, family filter
//! chip, or recent dot; mouse wheel rotates hue over the wheel or scrolls the swatch deck.

use cac_body_pure::haircol as hc;
use cac_core::fur_palette::PaletteTable;

use crate::app::Key;
use crate::canvas::{Color, Rect};
use crate::gfx::{Align, Gfx};
use crate::page::{Env, Panel, Pointer};
use crate::spectrum_wheel::{self as sw, ReadoutGeo, Recents, SwatchDeck, WheelGeo, WheelPart};
use crate::text::Weight;
use crate::theme::*;

/// The chip's name in the Hair tab's category row.
pub const CHIP: &str = "Any colour";

const PAD: f32 = 16.0;
const PILL_H: f32 = 38.0;
const RING_W: f32 = 22.0;
const READOUT_H: f32 = 76.0;
const RAMP_H: f32 = 30.0;

/// The panel shows the wheel (feature on and every game site matched).
pub fn enabled() -> bool {
    hc::lock().enabled
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Zone {
    Root,
    Tips,
    Highlight,
    Lowlight,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Btn {
    Target(usize),
    Advanced,
    Zone(Zone),
    ZoneToggle,
    Streak,
    Game,
    Keep,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Drag {
    Wheel(WheelPart),
    Streak,
}

pub struct HairColourPanel {
    /// The target the wheel edits (0 hair, 1 beard and eyebrows).
    target: usize,
    /// Which of the 4 zones the wheel edits: Root, Tips, Highlight, Lowlight.
    zone: Zone,
    /// Basic mode shows Root + Tips; Advanced mode also reveals Highlight & Lowlight strand zones.
    advanced: bool,
    /// Pad / keyboard focus: None = the wheel, else a button.
    focus: Option<Btn>,
    /// The right stick's unspent strength / brightness steps (`stick`).
    stick_acc: (f32, f32),
    drag: Option<Drag>,
    hover: Option<Btn>,
    hover_recent: Option<usize>,
    /// Up to 8 recently picked RGB colours (clickable dots).
    recents: Recents,
    /// Right-pane shade-sorted game hair swatch deck (`ped_tint_hair`).
    deck: SwatchDeck,
}

impl Default for HairColourPanel {
    fn default() -> Self {
        Self::new()
    }
}

struct Lay {
    note: Rect,
    targets: [Rect; 2],
    adv_btn: Rect,
    /// [Root, Tips, Highlight, Lowlight] (in basic mode only [0] and [1] are shown).
    edit: [Rect; 4],
    /// Toggles the active optional zone (Tips / Highlight / Lowlight) on or off.
    tips_on: Rect,
    wheel: WheelGeo,
    readout: Rect,
    ramp: Rect,
    streak_label: Rect,
    streak: Rect,
    game: Rect,
    keep: Rect,
    deck_head: Rect,
    deck_area: Rect,
}

fn lay(view: Rect) -> Lay {
    lay_mode(view, false)
}

fn lay_mode(view: Rect, adv: bool) -> Lay {
    let x = view.x + PAD;
    let total_w = (view.w - 2.0 * PAD).max(260.0);
    let note = Rect::new(x, view.y + 8.0, total_w, 24.0);
    let top_y = note.bottom() + 8.0;
    let bot_y = view.bottom() - 10.0;
    let body_h = (bot_y - top_y).max(360.0);

    let two_col = total_w >= 540.0;
    let col_gap = 16.0;
    let (left_x, left_w, right_x, right_w, right_y, right_h) = if two_col {
        let lw = (total_w * 0.52).clamp(290.0, 410.0);
        let rw = (total_w - lw - col_gap).max(220.0);
        (x, lw, x + lw + col_gap, rw, top_y, body_h)
    } else {
        let lh = (body_h * 0.62).max(360.0);
        (x, total_w, x, total_w, top_y + lh + 12.0, (body_h - lh - 12.0).max(160.0))
    };

    let half = (left_w - 8.0) / 2.0;
    let y0 = top_y;
    let adv_w = 56.0;
    let tw = ((left_w - adv_w - 12.0) / 2.0).max(90.0);
    let targets = [Rect::new(left_x, y0, tw, PILL_H), Rect::new(left_x + tw + 6.0, y0, tw, PILL_H)];
    let adv_btn = Rect::new(left_x + 2.0 * tw + 12.0, y0, (left_w - 2.0 * tw - 12.0).max(46.0), PILL_H);

    let y1 = y0 + PILL_H + 8.0;
    let (edit, tips_on) = if adv {
        let gap = 5.0;
        let tog_w = 54.0;
        let z_w = ((left_w - tog_w - 4.0 * gap) / 4.0).max(46.0);
        let e = [
            Rect::new(left_x, y1, z_w, PILL_H),
            Rect::new(left_x + (z_w + gap), y1, z_w, PILL_H),
            Rect::new(left_x + 2.0 * (z_w + gap), y1, z_w, PILL_H),
            Rect::new(left_x + 3.0 * (z_w + gap), y1, z_w, PILL_H),
        ];
        let tog = Rect::new(left_x + 4.0 * (z_w + gap), y1, (left_w - 4.0 * (z_w + gap)).max(42.0), PILL_H);
        (e, tog)
    } else {
        let third = (left_w - 16.0) / 3.0;
        let zero = Rect::new(left_x, y1, 0.0, 0.0);
        let e = [Rect::new(left_x, y1, third, PILL_H), Rect::new(left_x + third + 8.0, y1, third, PILL_H), zero, zero];
        let tog = Rect::new(left_x + 2.0 * (third + 8.0), y1, left_w - 2.0 * (third + 8.0), PILL_H);
        (e, tog)
    };

    let y2 = y1 + PILL_H + 12.0;
    let left_bottom = if two_col { bot_y } else { right_y - 12.0 };
    // Bottom stack under wheel: readout (76) + gap (10) + ramp (30) + gap (10) + streak (30) + gap (10) + buttons (38)
    let bottom_h = READOUT_H + 10.0 + RAMP_H + 10.0 + 30.0 + 10.0 + PILL_H;
    let avail_w_h = (left_bottom - bottom_h - y2 - 10.0).max(136.0);
    let r = (avail_w_h / 2.0).min(left_w * 0.45).clamp(66.0, 122.0);
    let wheel = WheelGeo::new(left_x + left_w / 2.0, y2 + r, r, RING_W);

    let y3 = wheel.cy + wheel.r + 12.0;
    let readout = Rect::new(left_x, y3, left_w, READOUT_H);
    let y4 = readout.bottom() + 10.0;
    let ramp = Rect::new(left_x, y4, left_w, RAMP_H);

    let y5 = ramp.bottom() + 10.0;
    let streak_label = Rect::new(left_x, y5, 78.0, 28.0);
    let streak = Rect::new(left_x + 84.0, y5 + 11.0, (left_w - 84.0).max(80.0), 6.0);

    let y6 = y5 + 34.0;
    let game = Rect::new(left_x, y6, half, PILL_H);
    let keep = Rect::new(left_x + half + 8.0, y6, half, PILL_H);

    let deck_head = Rect::new(right_x, right_y, right_w, 22.0);
    let deck_area = Rect::new(right_x, deck_head.bottom() + 6.0, right_w, (right_h - 28.0).max(120.0));

    Lay { note, targets, adv_btn, edit, tips_on, wheel, readout, ramp, streak_label, streak, game, keep, deck_head, deck_area }
}

fn hair_rgb_u8(h: i32, s: i32, v: i32) -> [u8; 3] {
    let f = hc::rgb(h, s, v);
    let b = |x: f32| (x.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    [b(f[0]), b(f[1]), b(f[2])]
}

impl HairColourPanel {
    pub fn new() -> Self {
        HairColourPanel {
            target: 0,
            zone: Zone::Root,
            advanced: false,
            focus: None,
            stick_acc: (0.0, 0.0),
            drag: None,
            hover: None,
            hover_recent: None,
            recents: Recents::new(),
            deck: SwatchDeck::new(),
        }
    }

    /// The colour the wheel edits now (the shown trial or kept look of the edited lead).
    fn current(&self) -> Option<hc::HairCol> {
        let g = hc::lock();
        g.shown().map(|s| s[self.target])
    }

    /// The wheel's (hue, strength, brightness) for the active zone.
    fn hsv_of(&self, c: &hc::HairCol) -> (i32, i32, i32) {
        match self.zone {
            Zone::Root => (c.h, c.s, c.v),
            Zone::Tips => (c.th, c.ts, c.tv),
            Zone::Highlight => (c.hlh, c.hls, c.hlv),
            Zone::Lowlight => (c.loh, c.los, c.lov),
        }
    }

    fn set_hsv(&self, mut c: hc::HairCol, h: i32, s: i32, v: i32) -> bool {
        let (h, s, v) = (h.rem_euclid(360), s.clamp(0, 100), v.clamp(0, 100));
        match self.zone {
            Zone::Root => (c.h, c.s, c.v) = (h, s, v),
            Zone::Tips => {
                c.tip = true;
                (c.th, c.ts, c.tv) = (h, s, v);
            }
            Zone::Highlight => {
                c.hl = true;
                (c.hlh, c.hls, c.hlv) = (h, s, v);
            }
            Zone::Lowlight => {
                c.lo = true;
                (c.loh, c.los, c.lov) = (h, s, v);
            }
        }
        hc::ui_try(self.target, c)
    }

    fn apply_rgb(&mut self, rgb: [u8; 3]) -> bool {
        let Some(c) = self.current() else { return false };
        let (h, s, v) = hc::hsv(rgb[0], rgb[1], rgb[2]);
        let ok = self.set_hsv(c, h, s, v);
        if ok {
            self.recents.push(rgb);
        }
        ok
    }

    fn on_stick(&mut self, left: (f32, f32), right: (f32, f32), dt_s: f32) -> bool {
        let Some(c) = self.current() else { return false };
        let (h, s, v) = self.hsv_of(&c);
        let nh = sw::stick_hue(left).map_or(h, |x| x.round() as i32);
        self.stick_acc.0 += right.0 * sw::STICK_RATE * 100.0 * dt_s;
        self.stick_acc.1 += right.1 * sw::STICK_RATE * 100.0 * dt_s;
        let (ds, dv) = (self.stick_acc.0.trunc() as i32, self.stick_acc.1.trunc() as i32);
        self.stick_acc.0 -= ds as f32;
        self.stick_acc.1 -= dv as f32;
        if right == (0.0, 0.0) {
            self.stick_acc = (0.0, 0.0);
        }
        if nh.rem_euclid(360) == h.rem_euclid(360) && ds == 0 && dv == 0 {
            return false;
        }
        self.set_hsv(c, nh, (s + ds).clamp(0, 100), (v + dv).clamp(0, 100))
    }

    fn step(&self, dh: i32, ds: i32, dv: i32) -> bool {
        let Some(c) = self.current() else { return false };
        let (h, s, v) = self.hsv_of(&c);
        self.set_hsv(c, h + dh, (s + ds).clamp(0, 100), (v + dv).clamp(0, 100))
    }

    fn is_adv(&self, c: Option<&hc::HairCol>) -> bool {
        self.advanced || c.is_some_and(|x| x.hl || x.lo)
    }

    fn press(&mut self, b: Btn) -> bool {
        match b {
            Btn::Target(t) => {
                self.target = t;
                true
            }
            Btn::Advanced => {
                self.advanced = !self.advanced;
                if !self.advanced && matches!(self.zone, Zone::Highlight | Zone::Lowlight) {
                    self.zone = Zone::Root;
                }
                true
            }
            Btn::Zone(z) => {
                self.zone = z;
                if let Some(mut c) = self.current() {
                    let turn_on = match z {
                        Zone::Root => false,
                        Zone::Tips if !c.tip => {
                            c.tip = true;
                            true
                        }
                        Zone::Highlight if !c.hl => {
                            c.hl = true;
                            true
                        }
                        Zone::Lowlight if !c.lo => {
                            c.lo = true;
                            true
                        }
                        _ => false,
                    };
                    if turn_on {
                        return hc::ui_try(self.target, c);
                    }
                }
                true
            }
            Btn::ZoneToggle => {
                let Some(mut c) = self.current() else { return false };
                match self.zone {
                    Zone::Root => {
                        c.tip = !c.tip;
                        if c.tip {
                            self.zone = Zone::Tips;
                        }
                    }
                    Zone::Tips => c.tip = !c.tip,
                    Zone::Highlight => c.hl = !c.hl,
                    Zone::Lowlight => c.lo = !c.lo,
                }
                hc::ui_try(self.target, c)
            }
            Btn::Streak => false,
            Btn::Game => hc::ui_game_colour(self.target),
            Btn::Keep => {
                if let Some(c) = self.current().filter(|c| c.on) {
                    let (h, s, v) = self.hsv_of(&c);
                    self.recents.push(hair_rgb_u8(h, s, v));
                }
                hc::ui_keep()
            }
        }
    }

    /// The rows above the wheel and the ones below it, in pad order.
    fn order(adv: bool) -> Vec<Option<Btn>> {
        let mut v = vec![
            Some(Btn::Target(0)),
            Some(Btn::Target(1)),
            Some(Btn::Advanced),
            Some(Btn::Zone(Zone::Root)),
            Some(Btn::Zone(Zone::Tips)),
        ];
        if adv {
            v.push(Some(Btn::Zone(Zone::Highlight)));
            v.push(Some(Btn::Zone(Zone::Lowlight)));
        }
        v.extend([None, Some(Btn::ZoneToggle), Some(Btn::Streak), Some(Btn::Game), Some(Btn::Keep)]);
        // Put ZoneToggle before None (wheel) so Up/Down matches visual order.
        let zt = v.iter().position(|x| *x == Some(Btn::ZoneToggle)).unwrap();
        let wh = v.iter().position(|x| x.is_none()).unwrap();
        v.swap(zt, wh);
        v
    }

    fn on_key(&mut self, k: Key) -> bool {
        if !enabled() {
            return false;
        }
        let adv = self.is_adv(self.current().as_ref());
        let order = Self::order(adv);
        let wheel_idx = order.iter().position(|x| x.is_none()).unwrap_or(0);
        let at = order.iter().position(|x| *x == self.focus).unwrap_or(wheel_idx);
        match (self.focus, k) {
            (_, Key::Reset) => hc::ui_game_colour(self.target),
            (_, Key::VarPrev) => self.step(0, -2, 0),
            (_, Key::VarNext) => self.step(0, 2, 0),
            (None, Key::Left) => self.step(-3, 0, 0),
            (None, Key::Right) => self.step(3, 0, 0),
            (None, Key::Up) => match self.current() {
                Some(c) if self.hsv_of(&c).2 < 100 => self.step(0, 0, 2),
                _ => {
                    self.focus = order[at - 1];
                    true
                }
            },
            (None, Key::Down) => match self.current() {
                Some(c) if self.hsv_of(&c).2 > 0 => self.step(0, 0, -2),
                _ => {
                    self.focus = order[at + 1];
                    true
                }
            },
            (Some(Btn::Streak), Key::Left | Key::Right) => {
                let Some(c) = self.current() else { return false };
                let d = if k == Key::Right { 5 } else { -5 };
                hc::ui_try(self.target, hc::HairCol { streak: (c.streak + d).clamp(0, 100), ..c })
            }
            (Some(_), Key::Left) => {
                self.focus = order[at.saturating_sub(1)];
                true
            }
            (Some(_), Key::Right) => {
                self.focus = order[(at + 1).min(order.len() - 1)];
                true
            }
            (Some(_), Key::Up) => {
                self.focus = match self.focus {
                    Some(Btn::Target(_)) => self.focus,
                    Some(Btn::Zone(_) | Btn::ZoneToggle) => Some(Btn::Target(self.target)),
                    Some(Btn::Streak) => None,
                    _ => Some(Btn::Streak),
                };
                true
            }
            (Some(_), Key::Down) => {
                self.focus = match self.focus {
                    Some(Btn::Target(_)) => Some(Btn::Zone(self.zone)),
                    Some(Btn::Zone(_) | Btn::ZoneToggle) => None,
                    Some(Btn::Streak) => Some(Btn::Keep),
                    _ => self.focus,
                };
                true
            }
            (Some(b), Key::Accept) => self.press(b),
            (None, Key::Accept) => self.press(Btn::Keep),
            _ => false,
        }
    }

    fn hit(l: &Lay, adv: bool, x: f32, y: f32) -> Option<Btn> {
        let mut v = vec![
            (l.targets[0], Btn::Target(0)),
            (l.targets[1], Btn::Target(1)),
            (l.adv_btn, Btn::Advanced),
            (l.edit[0], Btn::Zone(Zone::Root)),
            (l.edit[1], Btn::Zone(Zone::Tips)),
        ];
        if adv {
            v.push((l.edit[2], Btn::Zone(Zone::Highlight)));
            v.push((l.edit[3], Btn::Zone(Zone::Lowlight)));
        }
        v.extend([(l.tips_on, Btn::ZoneToggle), (l.game, Btn::Game), (l.keep, Btn::Keep), (l.streak.inset(-14.0), Btn::Streak)]);
        v.into_iter().find(|(r, _)| r.contains(x, y)).map(|(_, b)| b)
    }

    fn on_pointer(&mut self, view: Rect, palettes: &PaletteTable, mouse: Option<(f32, f32)>, down: bool, click: bool, wheel: f32) -> bool {
        if !enabled() {
            self.drag = None;
            return false;
        }
        let adv = self.is_adv(self.current().as_ref());
        let l = lay_mode(view, adv);
        // Release drag: record final wheel colour in Recents
        if mouse.is_none() || !down {
            if matches!(self.drag, Some(Drag::Wheel(_))) {
                if let Some(c) = self.current().filter(|c| c.on) {
                    let (h, s, v) = self.hsv_of(&c);
                    self.recents.push(hair_rgb_u8(h, s, v));
                }
            }
            self.drag = None;
        }
        let Some((x, y)) = mouse else {
            self.hover = None;
            self.hover_recent = None;
            return false;
        };

        self.hover = Self::hit(&l, adv, x, y);
        let ro_geo = ReadoutGeo::layout(l.readout, self.recents.items().len());
        self.hover_recent = ro_geo.hit_recent(x, y);

        // Right-pane title swatch deck: the title's hair colours only (`ped_tint_hair`, owner 12-17)
        if self.drag.is_none() {
            let groups = palettes.hair_deck();
            if !groups.is_empty() {
                let (deck_used, pick) = self.deck.update(l.deck_area, &groups, Some((x, y)), click, wheel);
                if let Some(pick) = pick {
                    self.apply_rgb(pick.mid);
                    return true;
                }
                if deck_used && (click || wheel != 0.0) {
                    return true;
                }
            }
        }

        // Click on a Recent colour dot
        if click && self.drag.is_none() {
            if let Some(ri) = self.hover_recent {
                if let Some(&rgb) = self.recents.items().get(ri) {
                    self.apply_rgb(rgb);
                    return true;
                }
            }
        }

        // Wheel / slider / buttons (start drag on click only to prevent drag-hijack)
        if click {
            if let Some(part) = l.wheel.part_at(x, y, 4.0) {
                self.drag = Some(Drag::Wheel(part));
            } else if self.hover == Some(Btn::Streak) {
                self.drag = Some(Drag::Streak);
            } else if let Some(b) = self.hover {
                self.focus = Some(b);
                self.press(b);
                return true;
            }
        }

        let Some(c) = self.current() else { return view.contains(x, y) };
        let (h, s, v) = self.hsv_of(&c);
        match self.drag {
            Some(Drag::Wheel(WheelPart::Ring)) => {
                self.focus = None;
                let nh = sw::hue_at(x - l.wheel.cx, y - l.wheel.cy).round() as i32 % 360;
                // If picking a hue from a dark/grey default, bump strength/brightness so the hue is visible
                let ns = if !c.on || s < 15 { 80 } else { s };
                let nv = if !c.on || v < 15 { 80 } else { v };
                self.set_hsv(c, nh, ns, nv);
            }
            Some(Drag::Wheel(WheelPart::Square)) => {
                self.focus = None;
                let (sf, vf) = l.wheel.square_sv(x, y);
                self.set_hsv(c, h, (sf * 100.0).round() as i32, (vf * 100.0).round() as i32);
            }
            Some(Drag::Streak) => {
                let k = ((x - l.streak.x) / l.streak.w).clamp(0.0, 1.0);
                hc::ui_try(self.target, hc::HairCol { streak: (k * 100.0).round() as i32, ..c });
            }
            None => {
                if wheel != 0.0 && l.wheel.part_at(x, y, 4.0).is_some() {
                    self.step(if wheel > 0.0 { 3 } else { -3 }, 0, 0);
                    return true;
                }
            }
        }
        view.contains(x, y)
    }

    fn pill(&self, g: &mut Gfx, r: Rect, label: &str, on: bool, live: bool, b: Btn, pad: bool) {
        let hover = self.hover == Some(b);
        g.rrect(r, 16.0, if on { CHAMPAGNE.faded(0.18) } else if hover && live { STEEL.faded(0.82) } else { STEEL.faded(0.45) });
        if on {
            g.stroke(r, 16.0, 1.5, CHAMPAGNE.faded(0.75));
        }
        g.text_in(label, r, T_CAPTION + 1.0, Weight::Semibold, if !live { MIST_DIM } else if on { IVORY } else { MIST }, Align::Center);
        if pad && self.focus == Some(b) {
            g.stroke(r.inset(-3.0), 19.0, 3.0, CHAMPAGNE_HI);
        }
    }

    fn paint(&self, g: &mut Gfx, view: Rect, palettes: &PaletteTable, pad: bool) {
        let (enabled, ready, reason, lead, shown, trial) = {
            let s = hc::lock();
            (s.enabled, s.ready, s.reason.clone(), s.edit_lead, s.shown(), s.has_trial())
        };
        let c = shown.map(|s| s[self.target]).unwrap_or_default();
        let adv = self.is_adv(Some(&c));
        let l = lay_mode(view, adv);
        let live = enabled && ready && lead.is_some();
        let note = if !enabled || !ready {
            if reason.is_empty() { "Waiting for the title's colour tables.".to_string() } else { reason }
        } else if let Some(ld) = lead {
            format!("{}'s preview. Keep, then Wear, to put it on {} in the world.", hc::lead_name(ld), hc::lead_name(ld))
        } else {
            "Any colour works on Jason's and Lucia's preview.".to_string()
        };
        g.text_in(&note, l.note, T_CAPTION, Weight::Regular, if live { MIST_DIM } else { WARNING }, Align::Left);

        self.pill(g, l.targets[0], "Hair", self.target == 0, live, Btn::Target(0), pad);
        self.pill(g, l.targets[1], "Beard & brows", self.target == 1, live, Btn::Target(1), pad);
        self.pill(g, l.adv_btn, "Adv", adv, live, Btn::Advanced, pad);
        if adv {
            self.pill(g, l.edit[0], "Root", self.zone == Zone::Root, live, Btn::Zone(Zone::Root), pad);
            self.pill(g, l.edit[1], if c.tip { "Tips*" } else { "Tips" }, self.zone == Zone::Tips, live, Btn::Zone(Zone::Tips), pad);
            self.pill(g, l.edit[2], if c.hl { "High*" } else { "High" }, self.zone == Zone::Highlight, live, Btn::Zone(Zone::Highlight), pad);
            self.pill(g, l.edit[3], if c.lo { "Low*" } else { "Low" }, self.zone == Zone::Lowlight, live, Btn::Zone(Zone::Lowlight), pad);
            let opt_on = match self.zone {
                Zone::Root | Zone::Tips => c.tip,
                Zone::Highlight => c.hl,
                Zone::Lowlight => c.lo,
            };
            self.pill(g, l.tips_on, if opt_on { "On" } else { "Off" }, opt_on, live, Btn::ZoneToggle, pad);
        } else {
            self.pill(g, l.edit[0], "Base", self.zone == Zone::Root, live, Btn::Zone(Zone::Root), pad);
            self.pill(g, l.edit[1], "Tips", self.zone == Zone::Tips, live, Btn::Zone(Zone::Tips), pad);
            self.pill(g, l.tips_on, if c.tip { "Tips: own" } else { "Tips: same" }, c.tip, live, Btn::ZoneToggle, pad);
        }

        // Shared smooth spectrum wheel
        let (h, s, v) = self.hsv_of(&c);
        sw::draw_wheel(
            g,
            l.wheel,
            h as f32,
            s as f32 / 100.0,
            v as f32 / 100.0,
            live,
            c.on,
            pad && self.focus.is_none() && live,
        );

        // Live colour readout + Recents bar
        let cur_rgb = hair_rgb_u8(h, s, v);
        let desc = if c.on { hc::words(h, s, v) } else { "Game's own colour".to_string() };
        sw::draw_readout(g, l.readout, cur_rgb, &desc, &self.recents, self.hover_recent, live);

        // 16-stop baked root-to-tip ramp (plus Highlight & Lowlight strand strips when active)
        let dim = |k: Color| if live { k } else { k.faded(0.35) };
        if c.on {
            let st = hc::stops(&c);
            let show_strands = c.hl || c.lo;
            let main_h = if show_strands { l.ramp.h * 0.62 } else { l.ramp.h };
            let bgr = |p: u32| dim(Color::rgb((p & 0xFF) << 16 | (p >> 8 & 0xFF) << 8 | (p >> 16 & 0xFF)));
            let (px, _) = hc::bake_ramp(&st[0]);
            let w = l.ramp.w / 16.0;
            for (i, p) in px.iter().enumerate() {
                g.rrect(Rect::new(l.ramp.x + i as f32 * w, l.ramp.y, w + 0.5, main_h), 0.0, bgr(*p));
            }
            if show_strands {
                let sub_y = l.ramp.y + main_h;
                let sub_h = l.ramp.h - main_h;
                let (px_hl, _) = hc::bake_ramp(&st[1]);
                let (px_lo, _) = hc::bake_ramp(&st[2]);
                let half_w = l.ramp.w / 2.0;
                let sw = half_w / 16.0;
                for i in 0..16 {
                    g.rrect(Rect::new(l.ramp.x + i as f32 * sw, sub_y, sw + 0.5, sub_h), 0.0, bgr(px_hl[i]));
                    g.rrect(Rect::new(l.ramp.x + half_w + i as f32 * sw, sub_y, sw + 0.5, sub_h), 0.0, bgr(px_lo[i]));
                }
            }
            g.stroke(l.ramp, 4.0, 1.0, STEEL_HI);
        } else {
            g.rrect(l.ramp, 4.0, STEEL.faded(0.45));
            g.text_in("The title's own colour", l.ramp, T_CAPTION, Weight::Regular, MIST, Align::Center);
        }

        // Streak slider
        let sr = l.streak;
        g.text_in("Streaks", l.streak_label, T_CAPTION + 1.0, Weight::Regular, if live { MIST } else { MIST_DIM }, Align::Left);
        g.rrect(sr, 3.0, STEEL_HI);
        let k = c.streak.clamp(0, 100) as f32 / 100.0;
        g.rrect(Rect::new(sr.x, sr.y, sr.w * k, sr.h), 3.0, if live { CHAMPAGNE } else { MIST_DIM });
        g.circle(sr.x + sr.w * k, sr.y + sr.h / 2.0, 9.5, if self.drag == Some(Drag::Streak) { CHAMPAGNE_HI } else { IVORY });
        if pad && self.focus == Some(Btn::Streak) {
            g.stroke(sr.inset(-12.0), 10.0, 3.0, CHAMPAGNE_HI);
        }

        self.pill(g, l.game, "Game colour", !c.on, live, Btn::Game, pad);
        self.pill(g, l.keep, if trial { "Keep" } else { "Kept" }, trial, live && trial, Btn::Keep, pad);

        // Right column: title swatches, the title's hair colours (`ped_tint_hair`) by shade
        let groups = palettes.hair_deck();
        if !groups.is_empty() {
            let total: usize = groups.iter().map(|(_, v)| v.len()).sum();
            let head = format!("GAME SWATCHES ({total})");
            g.text_in(&head, l.deck_head, T_CAPTION - 2.0, Weight::Semibold, MIST_DIM, Align::Left);
            // highlight the nearest hair row, resolved to its kept deck swatch when deduped
            let nearest = c
                .on
                .then(|| {
                    palettes
                        .hair_palette()
                        .and_then(|hp| palettes.nearest(hp, cur_rgb))
                        .and_then(|s| palettes.deck_swatch_in(&groups, s.palette, s.row))
                        .map(|s| (s.palette, s.row))
                })
                .flatten();
            self.deck.draw(g, l.deck_area, &groups, nearest, None, live, view);
        } else {
            g.text_in("GAME HAIR SWATCHES", l.deck_head, T_CAPTION - 2.0, Weight::Semibold, MIST_DIM, Align::Left);
            g.rrect(l.deck_area, 8.0, STEEL.faded(0.28));
            g.text_in("Load villain-wear-fur-palette.tsv for game swatches.", l.deck_area, T_CAPTION - 1.0, Weight::Regular, MIST_DIM, Align::Center);
        }
    }

    // ---- Layout query helpers for tests

    pub fn recents(&self) -> &[[u8; 3]] {
        self.recents.items()
    }

    /// Screen rect of `ped_tint_hair` row `row` in the deck.
    pub fn swatch_rect(&self, view: Rect, palettes: &PaletteTable, row: u8) -> Option<Rect> {
        let hp = palettes.hair_palette()?.hash;
        self.deck.swatch_rect(lay(view).deck_area, &palettes.hair_deck(), hp, row)
    }

    /// The deck's section labels in order (garment palette titles, then hair families).
    pub fn deck_sections(&self, palettes: &PaletteTable) -> Vec<String> {
        palettes.hair_deck().into_iter().map(|(l, _)| l).collect()
    }

    pub fn filter_chip_rect(&self, view: Rect, palettes: &PaletteTable, family: Option<&str>) -> Option<Rect> {
        let groups = palettes.hair_deck();
        self.deck.filter_chip_rect(lay(view).deck_area, &groups, family)
    }

    pub fn recent_rect(&self, view: Rect, idx: usize) -> Option<Rect> {
        let l = lay(view);
        ReadoutGeo::layout(l.readout, self.recents.items().len()).recent_dots.get(idx).copied()
    }
}

impl Panel for HairColourPanel {
    fn takes(&self, k: Key) -> bool {
        matches!(k, Key::Up | Key::Down | Key::Left | Key::Right | Key::Accept | Key::Reset | Key::VarPrev | Key::VarNext)
    }

    fn wheel_focused(&self) -> bool {
        self.focus.is_none()
    }

    fn key(&mut self, _view: Rect, _env: &Env, k: Key) -> bool {
        self.on_key(k)
    }

    fn pointer(&mut self, view: Rect, env: &Env, p: Pointer) -> (bool, bool) {
        (self.on_pointer(view, env.palettes, p.mouse, p.down, p.click, p.wheel), false)
    }

    fn stick(&mut self, _env: &Env, left: (f32, f32), right: (f32, f32), dt_s: f32) -> bool {
        self.on_stick(left, right, dt_s)
    }

    fn draw(&self, g: &mut Gfx, view: Rect, env: &Env, pad: bool) {
        self.paint(g, view, env.palettes, pad);
    }

    fn leave(&mut self) {
        self.drag = None;
    }
}

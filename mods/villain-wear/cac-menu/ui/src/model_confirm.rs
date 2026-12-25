//! The small confirm card `App` shows before it hands an EXPERIMENTAL model change to the host (UI-SPEC 9: a model
//! change asks before it is kept). Two buttons: "Keep my current model" (the default focus, and what Back does) and
//! "Apply experimental model". Pure layout and drawing over plain data; it holds no state of its own and never
//! calls anything: `App` owns the choice and queues the host-facing `BrowserAction::Apply` only on the second button.

use crate::canvas::{Color, Rect};
use crate::gfx::{Align, Gfx};
use crate::nav::Spots;
use crate::text::Weight;
use crate::theme::*;

pub const TITLE: &str = "Apply an experimental model?";
pub const KEEP_LABEL: &str = "Keep my current model";
pub const APPLY_LABEL: &str = "Apply experimental model";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfirmButton {
    /// The default: nothing changes.
    Keep,
    Apply,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConfirmLayout {
    pub card: Rect,
    pub title: Rect,
    pub body: Rect,
    pub keep: Rect,
    pub apply: Rect,
}

impl ConfirmLayout {
    pub fn spots(&self) -> Spots<ConfirmButton> {
        Spots(vec![(ConfirmButton::Keep, self.keep), (ConfirmButton::Apply, self.apply)])
    }
}

const PADC: f32 = 20.0;
const BTN_H: f32 = 56.0;

/// The card sits in the upper part of `area` and always lies inside it, whatever its size.
pub fn layout(area: Rect) -> ConfirmLayout {
    let w = (area.w - 48.0).clamp(40.0, 620.0);
    let h = (area.h - 48.0).clamp(40.0, 320.0);
    let x = area.x + (area.w - w) / 2.0;
    let y = area.y + ((area.h - h) * 0.3).max(0.0);
    let card = Rect::new(x, y, w, h);
    let inner = card.inset(PADC);
    let title = Rect::new(inner.x, inner.y, inner.w, 34.0);
    let by = (inner.bottom() - BTN_H).max(inner.y);
    let bw = ((inner.w - 12.0) / 2.0).max(1.0);
    let keep = Rect::new(inner.x, by, bw, BTN_H.min(inner.h));
    let apply = Rect::new(inner.x + bw + 12.0, by, bw, BTN_H.min(inner.h));
    let body_y = title.bottom() + 8.0;
    let body = Rect::new(inner.x, body_y, inner.w, (by - 12.0 - body_y).max(0.0));
    ConfirmLayout { card, title, body, keep, apply }
}

/// The body text: the model, core's own one-sentence reason, and what keeping means.
pub fn body_text(name: &str, reason: &str) -> String {
    format!("{name}: {reason} It is Experimental: it may not work in the title. Keep your current model unless you want to try it.")
}

pub type Button<'a> = (&'a str, Color, Color, Color);

pub fn model_buttons() -> [Button<'static>; 2] {
    [(KEEP_LABEL, CHAMPAGNE, CHAMPAGNE_HI, GRAPHITE), (APPLY_LABEL, DANGER.faded(0.8), DANGER, IVORY)]
}

pub fn draw(g: &mut Gfx, l: &ConfirmLayout, (title, body): (&str, &str), edge: Color, lines: usize, buttons: [Button; 2], focus: ConfirmButton, hover: Option<ConfirmButton>) {
    g.rrect(l.card, RADIUS, GRAPHITE);
    g.stroke(l.card, RADIUS, 2.0, edge);
    g.text_in(title, l.title, T_SECTION, Weight::Semibold, IVORY, Align::Left);
    g.paragraph(body, l.body, T_BODY, Weight::Regular, MIST, lines);
    for ((b, r), (label, fill, fill_hov, fg)) in l.spots().0.into_iter().zip(buttons) {
        g.rrect(r, RADIUS, if hover == Some(b) { fill_hov } else { fill });
        if focus == b {
            g.stroke(r.inset(-3.0), RADIUS + 3.0, 3.0, IVORY);
        }
        g.text_in(label, r, T_BODY, Weight::Semibold, fg, Align::Center);
    }
}

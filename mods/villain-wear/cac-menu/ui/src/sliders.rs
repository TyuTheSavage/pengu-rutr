use crate::canvas::Rect;
use crate::gfx::{Align, Gfx};
use crate::text::Weight;
use crate::theme::*;

pub(crate) const ROW_H: f32 = 64.0;
pub(crate) const TOP_H: f32 = 76.0;
pub(crate) const SNAP: f32 = 0.025;
pub(crate) const STEP: f32 = 0.02;
const LABEL_W: f32 = 270.0;
const VALUE_W: f32 = 130.0;

pub(crate) fn content_h(rows: impl IntoIterator<Item = f32>) -> f32 {
    TOP_H + rows.into_iter().sum::<f32>() + 20.0
}

pub(crate) fn lay<R>(view: Rect, scroll: f32, rows: impl IntoIterator<Item = (R, f32)>) -> Vec<(R, Rect)> {
    let mut y = view.y + TOP_H - scroll;
    rows.into_iter()
        .map(|(r, h)| {
            let rect = Rect::new(view.x + PAD, y, view.w - 2.0 * PAD - 16.0, h);
            y += h;
            (r, rect)
        })
        .collect()
}

pub(crate) fn clamp(view: Rect, content_h: f32, scroll: &mut f32) {
    *scroll = scroll.clamp(0.0, (content_h - view.h).max(0.0));
}

pub(crate) fn scroll_by(view: Rect, inside: bool, wheel: f32, content_h: f32, scroll: &mut f32) -> bool {
    let used = wheel != 0.0 && inside;
    if used {
        *scroll += wheel * 120.0;
    }
    clamp(view, content_h, scroll);
    used
}

pub(crate) fn follow(scroll: &mut f32, view: Rect, rect: Option<Rect>, content_h: f32) {
    match rect {
        Some(r) => reveal(scroll, view, r, content_h),
        None => clamp(view, content_h, scroll),
    }
}

pub(crate) fn grab(rect: Rect, mx: f32) -> Option<bool> {
    let tr = track(rect);
    if mx >= tr.x - 14.0 && mx <= tr.right() + 14.0 {
        Some(true)
    } else {
        (mx > tr.right() + 14.0).then_some(false)
    }
}

pub(crate) fn drag_to(rect: Rect, mx: f32, lo: f32, hi: f32, own: f32) -> Option<f32> {
    let pos = value_at(rect, mx, lo, hi);
    ((pos - own).abs() > SNAP * (hi - lo)).then_some(pos)
}

pub(crate) fn reveal(scroll: &mut f32, view: Rect, rect: Rect, content_h: f32) {
    if rect.y < view.y + TOP_H {
        *scroll -= view.y + TOP_H - rect.y;
    } else if rect.bottom() > view.bottom() - 10.0 {
        *scroll += rect.bottom() - view.bottom() + 10.0;
    }
    clamp(view, content_h, scroll);
}

pub(crate) fn reset_button(view: Rect) -> Rect {
    Rect::new(view.right() - PAD - 16.0 - 190.0, view.y + 14.0, 190.0, 44.0)
}

pub(crate) fn track(r: Rect) -> Rect {
    Rect::new(r.x + LABEL_W, r.y + 29.0, (r.w - LABEL_W - VALUE_W).max(10.0), 6.0)
}

pub(crate) fn value_at(r: Rect, mx: f32, lo: f32, hi: f32) -> f32 {
    let tr = track(r);
    lo + ((mx - tr.x) / tr.w).clamp(0.0, 1.0) * (hi - lo)
}

pub(crate) fn head(g: &mut Gfx, view: Rect, note: &str, live: bool, reset: &str, focused: bool) {
    g.text(note, view.x + PAD, view.y + 24.0, T_BODY - 2.0, Weight::Regular, if live { MIST_DIM } else { WARNING });
    let rb = reset_button(view);
    g.rrect(rb, RADIUS, STEEL_HI);
    g.text_in(reset, rb, T_BODY, Weight::Semibold, if live { IVORY } else { MIST_DIM }, Align::Center);
    if focused {
        g.stroke(rb.inset(-3.0), RADIUS + 3.0, 3.0, CHAMPAGNE_HI);
    }
    g.unclip();
    g.clip(Rect::new(view.x, view.y + TOP_H, view.w, (view.h - TOP_H).max(0.0)));
}

pub(crate) fn scrollbar(g: &mut Gfx, right: f32, top: f32, vis: f32, total: f32, scroll: f32) {
    if total > vis + 0.5 {
        let track = Rect::new(right - 12.0, top + 8.0, 4.0, vis - 16.0);
        g.rrect(track, 2.0, STEEL.faded(0.5));
        let th = (vis / total * track.h).max(36.0);
        let ty = track.y + (scroll / (total - vis)).clamp(0.0, 1.0) * (track.h - th);
        g.rrect(Rect::new(track.x, ty, 4.0, th), 2.0, MIST_DIM);
    }
}

pub(crate) struct Slider<'a> {
    pub label: &'a str,
    pub pos: f32,
    pub lo: f32,
    pub hi: f32,
    pub own: f32,
    pub live: bool,
    pub changed: bool,
    pub held: bool,
    pub dragged: bool,
    pub value: String,
}

pub(crate) fn slider(g: &mut Gfx, rect: Rect, s: &Slider) {
    let tr = track(rect);
    let span = |x: f32| if s.hi > s.lo { ((x - s.lo) / (s.hi - s.lo)).clamp(0.0, 1.0) } else { 0.0 };
    let (t, mark) = (span(s.pos), span(s.own));
    g.text(s.label, rect.x, rect.y + 18.0, T_BODY, Weight::Regular, if s.live { MIST } else { MIST_DIM });
    g.rrect(tr, 3.0, STEEL.faded(0.7));
    g.rrect(Rect::new(tr.x + tr.w * mark - 1.0, tr.y - 7.0, 2.0, 20.0), 1.0, MIST_DIM);
    if s.changed && s.live {
        let (a, b) = (tr.x + tr.w * mark.min(t), tr.x + tr.w * mark.max(t));
        g.rrect(Rect::new(a, tr.y, (b - a).max(2.0), tr.h), 3.0, CHAMPAGNE.faded(0.8));
    }
    let knob = if !s.live { STEEL_HI } else if s.dragged { CHAMPAGNE_HI } else if s.changed { CHAMPAGNE } else { MIST };
    g.circle(tr.x + tr.w * t, tr.y + 3.0, 11.0, knob);
    let vr = Rect::new(rect.right() - VALUE_W + 20.0, rect.y, VALUE_W - 20.0, ROW_H);
    g.text_in(&s.value, vr, T_BODY, Weight::Regular, if s.held { WARNING } else if s.changed { IVORY } else { MIST_DIM }, Align::Right);
    if s.held {
        g.text("held by the title", rect.x + LABEL_W, rect.y + 46.0, T_CAPTION, Weight::Regular, WARNING);
    }
}

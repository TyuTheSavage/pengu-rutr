//! Drawing in design units. `Gfx` owns the scale from design units (height 1440) to canvas pixels, so no
//! screen code ever handles a pixel size, and the same screens render at 1080p, 1440p and 4K.

use crate::canvas::{Canvas, Color, Rect};
use crate::text::{Text, Weight};

/// One text draw as the layout tests see it (design units). Recorded only while `trace_text(true)` is on for the
/// current thread; the drawing itself is unchanged.
#[derive(Clone, Debug)]
pub struct TextDraw {
    /// The string that was asked for.
    pub text: String,
    /// The string that was drawn (ellipsized by `text_in`).
    pub shown: String,
    /// The line box: where the glyphs go.
    pub rect: Rect,
    /// The box the caller gave to `text_in` (the text must stay inside it), if any.
    pub bounds: Option<Rect>,
    /// The canvas clip in force, in design units: only text inside it is visible.
    pub clip: Rect,
}

thread_local! {
    static TRACE: std::cell::RefCell<Option<Vec<TextDraw>>> = const { std::cell::RefCell::new(None) };
}

/// Starts (or stops and clears) recording every text draw on this thread, for tests.
pub fn trace_text(on: bool) {
    TRACE.with(|t| *t.borrow_mut() = on.then(Vec::new));
}

/// The text draws recorded since the last call (the recording stays on).
pub fn take_text_trace() -> Vec<TextDraw> {
    TRACE.with(|t| t.borrow_mut().as_mut().map(std::mem::take).unwrap_or_default())
}

pub struct Gfx<'a> {
    pub cv: &'a mut Canvas,
    pub tx: &'a mut Text,
    pub s: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Align {
    Left,
    Center,
    Right,
}

impl<'a> Gfx<'a> {
    fn sr(&self, r: Rect) -> Rect {
        Rect::new(r.x * self.s, r.y * self.s, r.w * self.s, r.h * self.s)
    }

    pub fn clear(&mut self, c: Color) {
        self.cv.clear(c);
    }
    pub fn clip(&mut self, r: Rect) {
        let r = self.sr(r);
        self.cv.set_clip(r);
    }
    pub fn unclip(&mut self) {
        self.cv.reset_clip();
    }

    pub fn rrect(&mut self, r: Rect, rad: f32, c: Color) {
        let r = self.sr(r);
        self.cv.fill_rrect(r, rad * self.s, c);
    }
    pub fn rrect_grad(&mut self, r: Rect, rad: f32, top: Color, bottom: Color) {
        let r = self.sr(r);
        self.cv.fill_rrect_gradient(r, rad * self.s, top, bottom);
    }
    pub fn stroke(&mut self, r: Rect, rad: f32, w: f32, c: Color) {
        let r = self.sr(r);
        self.cv.stroke_rrect(r, rad * self.s, w * self.s, c);
    }
    pub fn shadow(&mut self, r: Rect, rad: f32, blur: f32, dy: f32, c: Color) {
        let r = self.sr(r);
        self.cv.shadow_rrect(r, rad * self.s, blur * self.s, dy * self.s, c);
    }
    pub fn circle(&mut self, cx: f32, cy: f32, rad: f32, c: Color) {
        self.cv.fill_circle(cx * self.s, cy * self.s, rad * self.s, c);
    }
    pub fn ring(&mut self, cx: f32, cy: f32, rad: f32, w: f32, c: Color) {
        self.cv.stroke_circle(cx * self.s, cy * self.s, rad * self.s, w * self.s, c);
    }
    pub fn line(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, w: f32, c: Color) {
        self.cv.line(x0 * self.s, y0 * self.s, x1 * self.s, y1 * self.s, w * self.s, c);
    }
    /// A filled polygon (even-odd), in design units.
    pub fn poly(&mut self, pts: &[(f32, f32)], c: Color) {
        let scaled: Vec<(f32, f32)> = pts.iter().map(|&(x, y)| (x * self.s, y * self.s)).collect();
        self.cv.fill_poly(&scaled, c);
    }
    /// An RGBA picture (an item thumbnail or swatch from `thumbs::Atlas`) scaled into `r`, multiplied by `tint`
    /// (white = as is; alpha fades it).
    pub fn image(&mut self, img: crate::thumbs::ImageRef, r: Rect, tint: Color) {
        let r = self.sr(r);
        self.cv.blit(img.rgba, img.w, img.h, r, tint);
    }

    /// Rounded-rectangle outline made of dashes, for "this is a trial, not yet yours".
    pub fn dashed(&mut self, r: Rect, rad: f32, w: f32, dash: f32, gap: f32, phase: f32, c: Color) {
        let rad = rad.min(r.w / 2.0).min(r.h / 2.0);
        let straight_x = r.w - 2.0 * rad;
        let straight_y = r.h - 2.0 * rad;
        let arc = std::f32::consts::FRAC_PI_2 * rad;
        let total = 2.0 * (straight_x + straight_y) + 4.0 * arc;
        let pos = |d: f32| -> (f32, f32) {
            let mut d = d.rem_euclid(total);
            let segs = [(straight_x, 0), (arc, 1), (straight_y, 2), (arc, 3), (straight_x, 4), (arc, 5), (straight_y, 6), (arc, 7)];
            for (len, k) in segs {
                if d <= len {
                    let t = if len > 0.0 { d / len } else { 0.0 };
                    return match k {
                        0 => (r.x + rad + t * straight_x, r.y),
                        1 => corner(r.right() - rad, r.y + rad, rad, -90.0 + 90.0 * t),
                        2 => (r.right(), r.y + rad + t * straight_y),
                        3 => corner(r.right() - rad, r.bottom() - rad, rad, 90.0 * t),
                        4 => (r.right() - rad - t * straight_x, r.bottom()),
                        5 => corner(r.x + rad, r.bottom() - rad, rad, 90.0 + 90.0 * t),
                        6 => (r.x, r.bottom() - rad - t * straight_y),
                        _ => corner(r.x + rad, r.y + rad, rad, 180.0 + 90.0 * t),
                    };
                }
                d -= len;
            }
            (r.x, r.y)
        };
        let period = dash + gap;
        let mut d = 0.0;
        while d < total {
            let start = d;
            let end = (d + dash).min(total);
            let (x0, y0) = pos(start + phase);
            let (x1, y1) = pos(end + phase);
            // a dash across a corner is drawn as two halves so it follows the arc
            let (xm, ym) = pos((start + end) / 2.0 + phase);
            self.line(x0, y0, xm, ym, w, c);
            self.line(xm, ym, x1, y1, w, c);
            d += period;
        }
    }

    pub fn text_w(&self, s: &str, size: f32, w: Weight) -> f32 {
        self.tx.measure(s, w, size * self.s) / self.s
    }

    /// Draws text with the top of its line box at `y`.
    pub fn text(&mut self, s: &str, x: f32, y: f32, size: f32, w: Weight, c: Color) {
        let px = size * self.s;
        let base = y * self.s + self.tx.ascent(w, px);
        self.trace(s, s, x, y, None, size, w);
        self.tx.draw(self.cv, s, x * self.s, base, w, px, c);
    }

    fn trace(&self, text: &str, shown: &str, x: f32, y: f32, bounds: Option<Rect>, size: f32, w: Weight) {
        TRACE.with(|t| {
            if let Some(v) = t.borrow_mut().as_mut() {
                let tw = self.tx.measure(shown, w, size * self.s) / self.s;
                let lh = self.tx.line_height(w, size * self.s) / self.s;
                let c = self.cv.clip();
                let clip = Rect::new(c.x / self.s, c.y / self.s, c.w / self.s, c.h / self.s);
                v.push(TextDraw { text: text.to_string(), shown: shown.to_string(), rect: Rect::new(x, y, tw, lh), bounds, clip });
            }
        });
    }

    /// Text aligned inside `r`, vertically centred, ellipsized to the width.
    pub fn text_in(&mut self, s: &str, r: Rect, size: f32, w: Weight, c: Color, align: Align) {
        let shown = self.tx.ellipsize(s, w, size * self.s, r.w * self.s);
        let tw = self.tx.measure(&shown, w, size * self.s) / self.s;
        let x = match align {
            Align::Left => r.x,
            Align::Center => r.x + (r.w - tw) / 2.0,
            Align::Right => r.right() - tw,
        };
        let lh = self.tx.line_height(w, size * self.s) / self.s;
        let px = size * self.s;
        let base = (r.y + (r.h - lh) / 2.0) * self.s + self.tx.ascent(w, px);
        self.trace(s, &shown, x, r.y + (r.h - lh) / 2.0, Some(r), size, w);
        self.tx.draw(self.cv, &shown, x * self.s, base, w, px, c);
    }

    /// Wrapped text, at most `max_lines`, line height 1.3 x size. Returns the height used.
    pub fn paragraph(&mut self, s: &str, r: Rect, size: f32, w: Weight, c: Color, max_lines: usize) -> f32 {
        let lines = self.tx.wrap(s, w, size * self.s, r.w * self.s, max_lines);
        let step = size * 1.3;
        for (i, l) in lines.iter().enumerate() {
            self.text(l, r.x, r.y + i as f32 * step, size, w, c);
        }
        lines.len() as f32 * step
    }

    pub fn wrapped_lines(&self, s: &str, width: f32, size: f32, w: Weight, max_lines: usize) -> usize {
        self.tx.wrap(s, w, size * self.s, width * self.s, max_lines).len()
    }
}

fn corner(cx: f32, cy: f32, rad: f32, deg: f32) -> (f32, f32) {
    let a = deg.to_radians();
    (cx + rad * a.cos(), cy + rad * a.sin())
}

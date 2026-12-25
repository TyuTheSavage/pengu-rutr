//! The centre of the screen. In the title this area is left clear: the character on it is the title's own.
//! The prototype draws a stand-in mannequin that wears whatever the backend's `actual` list says, so the
//! try-on (a piece appearing, the old one staying until the new one is ready) is visible without a game.

use cac_core::{Piece, TryOnStatus};

use crate::app::App;
use crate::canvas::{Color, Rect};
use crate::gfx::{Align, Gfx};
use crate::icons::{category_icon, Icon};
use crate::models::colour_of;
use crate::text::Weight;
use crate::theme::*;

/// A shape of the mannequin, in units of its height; x is measured from the centre line.
#[derive(Clone, Copy)]
enum Part {
    /// x, y, w, h, radius
    Rr(f32, f32, f32, f32, f32),
    /// a thick line with round ends: x0, y0, x1, y1, width
    Cap(f32, f32, f32, f32, f32),
}

use Part::{Cap, Rr};

fn mirrored(parts: &[Part]) -> Vec<Part> {
    let mut out = parts.to_vec();
    for p in parts {
        out.push(match *p {
            Rr(x, y, w, h, r) => Rr(-x - w, y, w, h, r),
            Cap(x0, y0, x1, y1, w) => Cap(-x0, y0, -x1, y1, w),
        });
    }
    out
}

fn body_parts() -> Vec<Part> {
    let mut v = vec![
        Cap(0.0, 0.072, 0.0, 0.072, 0.108),
        Cap(0.0, 0.128, 0.0, 0.152, 0.042),
        Rr(-0.106, 0.152, 0.212, 0.240, 0.062),
        Rr(-0.098, 0.372, 0.196, 0.080, 0.036),
    ];
    v.extend(mirrored(&[
        Cap(-0.136, 0.192, -0.152, 0.340, 0.048),
        Cap(-0.152, 0.340, -0.160, 0.452, 0.042),
        Cap(-0.160, 0.470, -0.162, 0.482, 0.040),
        Cap(-0.052, 0.440, -0.058, 0.640, 0.090),
        Cap(-0.058, 0.640, -0.060, 0.842, 0.068),
        Cap(-0.062, 0.872, -0.036, 0.872, 0.040),
    ]));
    v
}

fn region(i: Icon) -> Vec<Part> {
    match i {
        Icon::Hat => vec![Rr(-0.064, 0.012, 0.128, 0.044, 0.024), Rr(-0.084, 0.050, 0.168, 0.012, 0.006)],
        Icon::Hair => {
            let mut v = vec![Rr(-0.066, 0.010, 0.132, 0.080, 0.040)];
            v.extend(mirrored(&[Cap(-0.060, 0.066, -0.064, 0.150, 0.030)]));
            v
        }
        Icon::Glasses => vec![Rr(-0.054, 0.066, 0.108, 0.018, 0.008)],
        Icon::Mask => vec![Rr(-0.050, 0.088, 0.100, 0.038, 0.016)],
        Icon::Shirt | Icon::Jacket => {
            let mut v = vec![Rr(-0.113, 0.150, 0.226, 0.258, 0.064)];
            v.extend(mirrored(&[Cap(-0.136, 0.192, -0.150, 0.330, 0.056)]));
            if i == Icon::Jacket {
                v.extend(mirrored(&[Cap(-0.150, 0.330, -0.158, 0.440, 0.050)]));
            }
            v
        }
        Icon::Dress => {
            let mut v = vec![Rr(-0.113, 0.150, 0.226, 0.240, 0.064), Rr(-0.128, 0.372, 0.256, 0.280, 0.050)];
            v.extend(mirrored(&[Cap(-0.136, 0.192, -0.150, 0.300, 0.050)]));
            v
        }
        Icon::Pants => {
            let mut v = vec![Rr(-0.104, 0.366, 0.208, 0.098, 0.040)];
            v.extend(mirrored(&[Cap(-0.052, 0.440, -0.058, 0.640, 0.098), Cap(-0.058, 0.640, -0.060, 0.830, 0.076)]));
            v
        }
        Icon::Skirt => vec![Rr(-0.128, 0.372, 0.256, 0.190, 0.050)],
        Icon::Shoe => mirrored(&[Cap(-0.064, 0.870, -0.034, 0.870, 0.046)]),
        Icon::Watch => mirrored(&[Cap(-0.160, 0.440, -0.161, 0.452, 0.046)]),
        Icon::Necklace => vec![Rr(-0.044, 0.150, 0.088, 0.018, 0.009)],
        Icon::Tattoo => vec![Cap(-0.141, 0.250, -0.146, 0.290, 0.026)],
        _ => vec![],
    }
}

fn draw_part(g: &mut Gfx, cx: f32, top: f32, ph: f32, p: Part, grow: f32, c: Color) {
    match p {
        Rr(x, y, w, h, r) => g.rrect(Rect::new(cx + x * ph - grow, top + y * ph - grow, w * ph + 2.0 * grow, h * ph + 2.0 * grow), r * ph + grow, c),
        Cap(x0, y0, x1, y1, w) => {
            let wd = w * ph + 2.0 * grow;
            if (x0 - x1).abs() < 1e-5 && (y0 - y1).abs() < 1e-5 {
                g.circle(cx + x0 * ph, top + y0 * ph, wd / 2.0, c);
            } else {
                g.line(cx + x0 * ph, top + y0 * ph, cx + x1 * ph, top + y1 * ph, wd, c);
            }
        }
    }
}

fn outline_part(g: &mut Gfx, cx: f32, top: f32, ph: f32, p: Part, phase: f32, c: Color) {
    let (x, y, w, h, r) = match p {
        Rr(x, y, w, h, r) => (cx + x * ph, top + y * ph, w * ph, h * ph, r * ph),
        Cap(x0, y0, x1, y1, wd) => {
            let (ax, ay, bx, by) = (cx + x0 * ph, top + y0 * ph, cx + x1 * ph, top + y1 * ph);
            let t = wd * ph / 2.0;
            (ax.min(bx) - t, ay.min(by) - t, (ax - bx).abs() + 2.0 * t, (ay - by).abs() + 2.0 * t, t)
        }
    };
    g.dashed(Rect::new(x - 5.0, y - 5.0, w + 10.0, h + 10.0), r + 5.0, 2.5, 9.0, 6.0, phase, c);
}

impl App {
    /// (icon, colour, piece) of every catalog piece in the title's worn list.
    fn worn_look(&self) -> (Vec<(Icon, Color, Piece)>, Option<Color>) {
        let cat = self.backend.catalog();
        let mut v = Vec::new();
        let mut hair_tint = None;
        for p in &self.view.actual {
            let Some(it) = cat.get(p.item) else { continue };
            let label = it.variant.clone().filter(|s| !s.is_empty()).unwrap_or_else(|| it.name.clone());
            if it.category == "Hair Color" {
                hair_tint = Some(colour_of(&it.name));
                continue;
            }
            v.push((category_icon(&it.category), colour_of(&label), *p));
        }
        (v, hair_tint)
    }

    pub(crate) fn draw_viewport(&self, g: &mut Gfx) {
        if !self.overlay {
            self.draw_stage(g);
        }
        self.draw_stage_labels(g);
    }

    /// The stand-in figure on its backdrop (prototype only: in the title the centre stays clear).
    fn draw_stage(&self, g: &mut Gfx) {
        let c = self.geo.centre;
        // the backdrop behind the character is part of the cached base layer (`draw_base`)
        let cx = c.x + c.w / 2.0;
        let ph = (c.h - 330.0).min(c.w * 1.25);
        let top = c.y + 112.0;
        g.shadow(Rect::new(cx - 0.20 * ph, top + 0.915 * ph, 0.40 * ph, 0.012 * ph), 0.006 * ph, 60.0, 0.0, Color::rgba(0x000000, 190));
        let skin = Color::rgb(0x5A6574);
        for p in body_parts() {
            draw_part(g, cx, top, ph, p, 0.0, skin);
        }
        // what the title says is worn, over the body
        let (worn, hair_tint) = self.worn_look();
        for (icon, col, _) in &worn {
            let col = if *icon == Icon::Hair { hair_tint.unwrap_or(*col) } else { *col };
            for p in region(*icon) {
                draw_part(g, cx, top, ph, p, 0.0, col);
            }
        }
        // the trial: a dashed outline around the region while it is loading or shown
        let pulse = 0.55 + 0.45 * ((self.now as f32 / 380.0).sin() * 0.5 + 0.5);
        if let TryOnStatus::Previewing(p) | TryOnStatus::Loading(p) = &self.view.status {
            if let Some(it) = self.backend.catalog().get(p.item) {
                let icon = if it.category == "Hair Color" { Icon::Hair } else { category_icon(&it.category) };
                for part in region(icon) {
                    outline_part(g, cx, top, ph, part, (self.now as f32 / 40.0) % 15.0, CHAMPAGNE.faded(pulse));
                }
            }
        }
        // above the camera rows (three of them in a narrow stage), whether or not they are shown
        let area = self.camera_area();
        let rows = if (area.w - 20.0) / 7.0 - 10.0 >= 104.0 { 2.0 } else { 3.0 };
        let cam_top = (area.bottom() - (rows * 52.0 + (rows - 1.0) * 10.0 + 8.0 + 28.0) - 12.0).max(area.y);
        let cap_y = (c.bottom() - 190.0).min(cam_top - 34.0);
        g.text_in("Stand-in figure. In the title, your own character appears here.", Rect::new(c.x + 12.0, cap_y, c.w - 24.0, 24.0), T_CAPTION, Weight::Regular, MIST_DIM, Align::Center);
    }

    /// Name, state pill and the camera row: drawn over the title's own character in the overlay.
    fn draw_stage_labels(&self, g: &mut Gfx) {
        let c = self.geo.centre;
        let cx = c.x + c.w / 2.0;
        let name = if self.body == cac_core::Gender::Female { "Lucia" } else { "Jason" };
        if self.overlay {
            let w = g.text_w(name, T_SECTION, Weight::Semibold) + 40.0;
            g.rrect(Rect::new(cx - w / 2.0, c.y + 16.0, w, 40.0), 20.0, SLATE.with_alpha(190));
        }
        g.text_in(name, Rect::new(c.x, c.y + 20.0, c.w, 32.0), T_SECTION, Weight::Semibold, IVORY, Align::Center);
        // BEFORE / TRYING ON: which look the figure shows right now
        let pill = match &self.view.status {
            TryOnStatus::Peeking => Some(("BEFORE", STEEL_HI, IVORY)),
            TryOnStatus::Previewing(p) if self.wearing_item(p.item) => None,
            TryOnStatus::Previewing(_) => Some(("TRYING ON", CHAMPAGNE.faded(0.22), CHAMPAGNE_HI)),
            TryOnStatus::Loading(_) | TryOnStatus::Waiting(_) => Some(("LOADING", CHAMPAGNE.faded(0.12), CHAMPAGNE)),
            TryOnStatus::Restoring | TryOnStatus::Verifying => Some(("CHECKING YOUR LOOK", STEEL, MIST)),
            _ => None,
        };
        let wearing = self.character_wear_label();
        let pill = match (pill, &wearing) {
            (None, Some(t)) => Some((t.as_str(), CHAMPAGNE, GRAPHITE)),
            (p, _) => p,
        };
        if let Some((text, fill, fg)) = pill {
            let w = g.text_w(text, T_CAPTION, Weight::Semibold) + 36.0;
            let r = Rect::new(cx - w / 2.0, c.y + 58.0, w, 34.0);
            g.rrect(r, 17.0, fill);
            g.text_in(text, r, T_CAPTION, Weight::Semibold, fg, Align::Center);
        }
    }
}

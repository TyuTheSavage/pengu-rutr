use cac_core::{Availability, Environment};

use crate::canvas::Rect;
use crate::environment::{draw_refusal_banner, refusal_height, draw_card};
use crate::gfx::{Align, Gfx};
use crate::nav::Spots;
use crate::text::Weight;
use crate::theme::*;
use crate::world_status::*;

/// What the panel asks the caller to do. Nothing happens until the caller acts on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PanelAction {
    SelectEnvironment(Environment),
    Enter,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PanelKey {
    Up,
    Down,
    Accept,
    Back,
}

/// A focusable thing, in keyboard order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Card(Environment),
    Primary,
}

pub const ENTRY_BLOCKED_PREFIX: &str = "Entry blocked: ";
pub const WIDE_MIN: f32 = 1000.0;
pub const CARD_H_PANEL: f32 = 156.0;
const GAP: f32 = 10.0;
const FACET_BASE_H: f32 = 118.0;

#[derive(Clone, Debug, Default)]
pub struct PanelLayout {
    pub area: Rect,
    pub banner: Option<Rect>,
    pub cards: Vec<(Environment, Rect)>,
    pub primary: Rect,
    pub phase: Rect,
    pub facets: Vec<(FacetName, Rect)>,
    pub content_h: f32,
}

impl PanelLayout {
    pub fn spots(&self) -> Spots<Target> {
        let mut s = Spots(self.cards.iter().map(|&(e, r)| (Target::Card(e), r)).collect());
        s.push(Target::Primary, self.primary);
        s
    }
}

#[derive(Clone, Debug)]
pub struct StudioPanel {
    selected: Environment,
    focus: Target,
    pub scroll: f32,
}

impl Default for StudioPanel {
    fn default() -> Self {
        let selected = Environment::ALL.into_iter().find(|e| e.availability() == Availability::Available).unwrap_or(Environment::CurrentLocation);
        Self { selected, focus: Target::Card(selected), scroll: 0.0 }
    }
}

fn lines(g: Option<&Gfx<'_>>, s: &str, w: f32, size: f32, wt: Weight, max: usize) -> usize {
    g.map_or_else(|| ((s.len() as f32 * size * 0.55 / w.max(1.0)).ceil() as usize).clamp(1, max), |g| g.wrapped_lines(s, w.max(1.0), size, wt, max)).max(1)
}

impl StudioPanel {
    pub fn selected(&self) -> Environment {
        self.selected
    }

    pub fn focus(&self) -> Target {
        self.focus
    }

    pub fn at_top(&self) -> bool {
        self.focus == Target::Card(self.selected)
    }

    fn activate(&mut self, v: &WorldStatusView) -> Option<PanelAction> {
        match self.focus {
            Target::Card(e) if e != self.selected && e.availability() == Availability::Available => {
                self.selected = e;
                Some(PanelAction::SelectEnvironment(e))
            }
            Target::Primary if v.entry.is_ok() => Some(PanelAction::Enter),
            _ => None,
        }
    }

    pub fn key(&mut self, v: &WorldStatusView, key: PanelKey) -> Option<PanelAction> {
        match key {
            PanelKey::Up | PanelKey::Down => {
                let choices = Environment::ALL;
                let count = choices.len() + 1;
                let index = choices.iter().position(|&e| self.focus == Target::Card(e)).unwrap_or(choices.len());
                let delta = if key == PanelKey::Up { count - 1 } else { 1 };
                self.focus = choices.get((index + delta) % count).copied().map_or(Target::Primary, Target::Card);
                if self.focus == Target::Primary { return None; }
            }
            PanelKey::Accept => {}
            PanelKey::Back => {
                self.focus = Target::Card(self.selected);
                return None;
            }
        }
        self.activate(v)
    }

    pub fn press(&mut self, v: &WorldStatusView, t: Target) -> Option<PanelAction> {
        self.focus = t;
        self.activate(v)
    }

    pub fn scroll_by(&mut self, dy: f32) {
        self.scroll = (self.scroll + dy).max(0.0);
    }

    pub fn layout(&self, g: Option<&Gfx<'_>>, v: &WorldStatusView, area: Rect) -> PanelLayout {
        let wide = area.w >= WIDE_MIN;
        let inner = (area.w - 2.0 * PAD).max(40.0);
        let (lw, rw, rx) = if wide {
            let c = ((inner - PAD) / 2.0).max(40.0);
            (c, c, area.x + PAD + c + PAD)
        } else {
            (inner, inner, area.x + PAD)
        };
        let lx = area.x + PAD;
        let top = area.y + 96.0;
        let mut l = PanelLayout { area, ..Default::default() };
        let mut y = top;
        let bh = refusal_height(v.entry.as_ref().err(), g, lw + 2.0 * PAD);
        if bh > 0.0 {
            l.banner = Some(Rect::new(lx, y, lw, bh));
            y += bh + GAP;
        }
        for e in Environment::ALL {
            l.cards.push((e, Rect::new(lx, y, lw, CARD_H_PANEL)));
            y += CARD_H_PANEL + GAP;
        }
        l.primary = Rect::new(lx, y + 4.0, lw, 64.0);
        let left_end = y + 4.0 + 64.0 + 28.0;
        let mut y2 = if wide { top - 20.0 } else { left_end + 12.0 };
        y2 += 44.0; // section title
        l.phase = Rect::new(rx, y2, rw, 52.0);
        y2 += 52.0 + GAP;
        for f in &v.facets {
            let n = lines(g, f.availability.reason(), rw - 32.0, T_CAPTION, Weight::Regular, 3);
            let h = FACET_BASE_H + n as f32 * T_CAPTION * 1.3;
            l.facets.push((f.facet, Rect::new(rx, y2, rw, h)));
            y2 += h + GAP;
        }
        l.content_h = (if wide { left_end.max(y2) } else { y2 }) + PAD - area.y;
        let dy = -self.scroll;
        if let Some(b) = l.banner.as_mut() {
            b.y += dy;
        }
        for (_, r) in l.cards.iter_mut() {
            r.y += dy;
        }
        for (_, r) in l.facets.iter_mut() {
            r.y += dy;
        }
        l.primary.y += dy;
        l.phase.y += dy;
        l
    }

    pub fn draw(&mut self, g: &mut Gfx, v: &WorldStatusView, area: Rect, hover: Option<Target>, pad: bool) -> PanelLayout {
        let mut l = self.layout(Some(g), v, area);
        let max = (l.content_h - area.h).max(0.0);
        let scroll = self.scroll.clamp(0.0, max);
        if let Some(r) = l.spots().rect(self.focus) {
            let top = area.y + 8.0;
            let bottom = area.bottom() - 8.0;
            let y = r.y + (self.scroll - scroll);
            let delta = if y < top { y - top } else { (y + r.h - bottom).max(0.0) };
            let target = (scroll + delta).clamp(0.0, max);
            if self.scroll != target {
                self.scroll = target;
                l = self.layout(Some(g), v, area);
            }
        }
        g.clip(area);
        self.draw_all(g, v, &l, hover, pad);
        g.unclip();
        l
    }

    fn draw_all(&self, g: &mut Gfx, v: &WorldStatusView, l: &PanelLayout, hover: Option<Target>, pad: bool) {
        let ring = |t: Target| pad && self.focus == t;
        let area = l.area;
        let colw = l.primary.w;
        let lx = l.primary.x;
        let rx = l.phase.x;
        let ys = -self.scroll;
        g.text_in("Environment", Rect::new(lx, area.y + 20.0 + ys, colw, 40.0), T_TITLE, Weight::Semibold, IVORY, Align::Left);
        g.text_in("Where the studio stages your character.", Rect::new(lx, area.y + 58.0 + ys, colw, 28.0), T_CAPTION + 2.0, Weight::Regular, MIST_DIM, Align::Left);
        if let (Some(b), Err(r)) = (l.banner, &v.entry) {
            draw_refusal_banner(g, b, r);
        }
        for (e, r) in l.cards.iter() {
            draw_card(g, *r, *e, self.selected == *e, &v.entry, hover == Some(Target::Card(*e)), ring(Target::Card(*e)));
        }
        let (fill, fg, title) = match &v.entry {
            Err(why) => (STEEL, MIST_DIM, format!("{ENTRY_BLOCKED_PREFIX}{}", why.button_reason())),
            Ok(()) => (CHAMPAGNE, GRAPHITE, format!("Enter Wardrobe Studio: {}", self.selected.name())),
        };
        g.rrect(l.primary, RADIUS, fill);
        if ring(Target::Primary) {
            g.stroke(l.primary, RADIUS, 3.0, IVORY);
        }
        g.text_in(&title, l.primary, T_BODY, Weight::Semibold, fg, Align::Center);

        // WORLD STATUS
        let sy = l.phase.y - 44.0;
        g.text_in("WORLD STATUS", Rect::new(rx, sy, colw, 40.0), T_SECTION, Weight::Semibold, IVORY, Align::Left);
        draw_phase(g, l.phase);
        for ((_, r), f) in l.facets.iter().zip(&v.facets) {
            draw_facet(g, *r, f);
        }
    }
}

fn draw_phase(g: &mut Gfx, r: Rect) {
    g.rrect(r, RADIUS, SLATE);
    let c = MIST_DIM;
    g.circle(r.x + 26.0, r.y + r.h / 2.0, 7.0, c);
    g.text_in("Studio: Closed", Rect::new(r.x + 44.0, r.y, r.w * 0.5, r.h), T_BODY, Weight::Semibold, c, Align::Left);
    g.text_in("Only read-back values count", Rect::new(r.x + r.w * 0.5, r.y, r.w * 0.5 - 18.0, r.h), T_CAPTION, Weight::Regular, MIST_DIM, Align::Right);
}

fn draw_facet(g: &mut Gfx, r: Rect, f: &FacetStatusView) {
    g.rrect(r, RADIUS, SLATE);
    let pad = 16.0;
    g.text_in(f.facet.label(), Rect::new(r.x + pad, r.y + 8.0, r.w * 0.4, 30.0), T_SECTION - 2.0, Weight::Semibold, IVORY, Align::Left);
    let al = f.availability.label();
    let aw = g.text_w(al, T_CAPTION, Weight::Semibold) + 26.0;
    let pill = Rect::new(r.right() - aw - pad, r.y + 10.0, aw, 28.0);
    let ac = f.availability.colour();
    g.rrect(pill, 14.0, ac.faded(0.2));
    g.text_in(al, pill, T_CAPTION, Weight::Semibold, ac, Align::Center);
    let cw = (r.w - 2.0 * pad) / 3.0;
    let vals = [("ORIGINAL", "not recorded", MIST_DIM), ("STUDIO", "not set", MIST_DIM), ("ACTUAL", "not verified", WARNING)];
    for (i, (cap, val, colour)) in vals.into_iter().enumerate() {
        let x = r.x + pad + i as f32 * cw;
        g.text_in(cap, Rect::new(x, r.y + 42.0, cw - 8.0, 20.0), T_CAPTION - 2.0, Weight::Semibold, MIST_DIM, Align::Left);
        g.text_in(val, Rect::new(x, r.y + 62.0, cw - 8.0, 28.0), T_BODY, Weight::Semibold, colour, Align::Left);
    }
    g.text_in("Not read back: the actual value is not verified", Rect::new(r.x + pad, r.y + 90.0, r.w - 2.0 * pad, 24.0), T_CAPTION, Weight::Semibold, WARNING, Align::Left);
    g.paragraph(f.availability.reason(), Rect::new(r.x + pad, r.y + FACET_BASE_H - 2.0, (r.w - 2.0 * pad).max(1.0), 80.0), T_CAPTION, Weight::Regular, MIST_DIM, 3);
}

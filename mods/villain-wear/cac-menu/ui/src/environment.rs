//! The environment selector of the Wardrobe Studio (UI-SPEC 10b): which staging place the player picks, with an
//! evidence-based availability for each, and the fail-closed message when entry is refused.
//!
//! Availability comes from `cac_core::Environment::availability()` (the single source of truth); this module adds
//! only presentation (role, purpose, layout). A locked entry shows its reason and can be focused but never
//! selected, and no coordinates or places are invented here. The refusal is a plain input struct
//! (`EntryRefusal`): this file does not depend on how the gate decides.

use cac_core::{Availability, Environment, MissingGate, UNVERIFIED_HEADLINE};

use crate::canvas::Rect;
use crate::gfx::{Align, Gfx};
use crate::icons::{icon, Icon};
use crate::text::Weight;
use crate::theme::*;

/// What the environment is FOR, shown as a small pill. Fixed per environment (UI-SPEC 10b table).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    PreferredDefault,
    Scenic,
    NeutralStage,
    Fallback,
    DevelopmentOnly,
}

impl Role {
    pub fn of(e: Environment) -> Role {
        match e {
            Environment::DressingRoom => Role::PreferredDefault,
            Environment::DogIsland => Role::Scenic,
            Environment::CharacterStudio => Role::NeutralStage,
            Environment::FloatingPlatform => Role::Fallback,
            Environment::CurrentLocation => Role::DevelopmentOnly,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Role::PreferredDefault => "Preferred default",
            Role::Scenic => "Scenic",
            Role::NeutralStage => "Neutral stage",
            Role::Fallback => "Fallback",
            Role::DevelopmentOnly => "Temporary, development",
        }
    }
}

/// One line of what the place is for, from the spec table.
pub fn purpose(e: Environment) -> &'static str {
    match e {
        Environment::DressingRoom => "Mirrors, neutral walls, warm light. Clothing and details without distraction.",
        Environment::DogIsland => "Sunny beach at noon. How clothing and skin look outdoors.",
        Environment::CharacterStudio => "Neutral stage with controlled lighting. Proportions, face shape, skin tone.",
        Environment::FloatingPlatform => "Clean floor and neutral background, no traffic. Fallback only.",
        Environment::CurrentLocation => "Stage where you stand. Freezes the clock; time of day unchanged. A development option, not the finished experience.",
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum EntryRefusal {
    Unsafe(&'static str),
    Unverified(Vec<MissingGate>),
}

impl EntryRefusal {
    pub fn button_reason(&self) -> String {
        let Self::Unverified(signals) = self else { return self.headline().into() };
        match signals.split_first() {
            Some((first, [])) => format!("{} not verified", first.name),
            Some((first, rest)) => format!("{} not verified (and {} more)", first.name, rest.len()),
            None => "game state not verified".into(),
        }
    }

    pub fn headline(&self) -> &'static str {
        match self {
            Self::Unsafe(reason) => reason,
            Self::Unverified(_) => UNVERIFIED_HEADLINE,
        }
    }
}

/// The most signals listed before "and N more".
pub const MAX_SIGNALS_SHOWN: usize = 6;

const BANNER_LINE: f32 = 28.0;

pub fn draw_card(g: &mut Gfx, r: Rect, env: Environment, chosen: bool, entry: &Result<(), EntryRefusal>, hover: bool, ring: bool) {
    let avail = env.availability() == Availability::Available;
    let role = Role::of(env);
    g.shadow(r, RADIUS, 12.0, 4.0, GRAPHITE.with_alpha(110));
    g.rrect(r, RADIUS, if chosen { SLATE_HI } else if hover && avail { STEEL } else { SLATE });
    if chosen {
        g.stroke(r, RADIUS, 2.0, CHAMPAGNE);
    } else if ring {
        g.stroke(r, RADIUS, 3.0, CHAMPAGNE.faded(0.7));
    } else if hover {
        g.stroke(r, RADIUS, 1.5, STEEL_HI);
    }
    let (name_c, body_c) = if avail { (IVORY, MIST) } else { (MIST, MIST_DIM) };
    let label = role.label();
    let rw = g.text_w(label, T_CAPTION, Weight::Semibold) + 28.0;
    let pill = Rect::new(r.right() - rw - 20.0, r.y + 16.0, rw, 30.0);
    let (pf, pc) = match role {
        Role::PreferredDefault => (CHAMPAGNE.faded(0.2), CHAMPAGNE_HI),
        Role::DevelopmentOnly => (WARNING.faded(0.18), WARNING),
        _ => (STEEL, MIST),
    };
    g.rrect(pill, 15.0, pf);
    g.text_in(label, pill, T_CAPTION, Weight::Semibold, pc, Align::Center);
    g.text_in(env.name(), Rect::new(r.x + 24.0, r.y + 12.0, r.w - rw - 70.0, 38.0), T_SECTION, Weight::Semibold, name_c, Align::Left);
    g.paragraph(purpose(env), Rect::new(r.x + 24.0, r.y + 52.0, r.w - 48.0, 44.0), T_CAPTION + 1.0, Weight::Regular, body_c, 2);
    let sy = r.y + 100.0;
    match env.availability() {
        Availability::Available => {
            let txt = match (chosen, entry) {
                (false, _) => "Available",
                (true, Ok(())) => "Available. Selected",
                (true, Err(EntryRefusal::Unverified(signals))) if signals.is_empty() => "Selected. Entry not verified: game state has not been checked yet",
                (true, Err(_)) => "Selected. Enter will be refused until game state can be verified",
            };
            let col = if chosen && entry.is_err() { WARNING } else { SUCCESS };
            g.circle(r.x + 34.0, sy + 13.0, 6.0, col);
            g.paragraph(txt, Rect::new(r.x + 50.0, sy + 3.0, r.w - 70.0, 44.0), T_CAPTION, Weight::Semibold, col, 2);
        }
        Availability::Locked(reason) => {
            icon(g, Icon::Lock, r.x + 34.0, sy + 13.0, 18.0, WARNING);
            let lw = g.text_w("Locked", T_CAPTION + 1.0, Weight::Semibold) + 14.0;
            g.text_in("Locked", Rect::new(r.x + 50.0, sy, lw, 26.0), T_CAPTION + 1.0, Weight::Semibold, WARNING, Align::Left);
            g.text_in(reason, Rect::new(r.x + 50.0 + lw, sy, r.w - 70.0 - lw, 26.0), T_CAPTION + 1.0, Weight::Regular, MIST_DIM, Align::Left);
        }
    }
}

/// Height a refusal banner needs (design units), 0 without a refusal. `g` measures wrapping; without it a fixed
/// estimate is used.
pub fn refusal_height(r: Option<&EntryRefusal>, g: Option<&Gfx<'_>>, area_w: f32) -> f32 {
    let Some(r) = r else { return 0.0 };
    let text_w = area_w - 2.0 * PAD - 90.0;
    let lines = |s: &str, size: f32, w: Weight, max: usize| g.map_or(2, |g| g.wrapped_lines(s, text_w, size, w, max));
    let msg = lines(r.headline(), T_CAPTION + 4.0, Weight::Semibold, 3) as f32 * (T_CAPTION + 4.0) * 1.3;
    let EntryRefusal::Unverified(signals) = r else {
        return 14.0 + msg.max(BANNER_LINE) + 14.0;
    };
    let reason = lines(UNVERIFIED_HEADLINE, T_CAPTION + 2.0, Weight::Regular, 3) as f32 * (T_CAPTION + 2.0) * 1.3 + 6.0;
    let shown = signals.len().min(MAX_SIGNALS_SHOWN);
    let more = usize::from(signals.len() > MAX_SIGNALS_SHOWN);
    let list = if signals.is_empty() { 1 } else { shown + more + 1 };
    14.0 + msg.max(BANNER_LINE) + 4.0 + reason + list as f32 * 26.0 + 14.0
}

/// The danger-coloured entry banner. Known-unsafe: just the reason. Unverified: the fixed headline, the gate's
/// reason and the signals it could not verify.
pub fn draw_refusal_banner(g: &mut Gfx, b: Rect, r: &EntryRefusal) {
    g.rrect(b, RADIUS, DANGER.faded(0.16));
    g.stroke(b, RADIUS, 2.0, DANGER);
    icon(g, Icon::Lock, b.x + 34.0, b.y + 34.0, 28.0, DANGER);
    let tx = Rect::new(b.x + 70.0, b.y + 14.0, b.w - 90.0, 80.0);
    let used = g.paragraph(r.headline(), tx, T_CAPTION + 4.0, Weight::Semibold, IVORY, 3);
    let EntryRefusal::Unverified(signals) = r else { return };
    let mut y = b.y + 14.0 + used.max(BANNER_LINE) + 4.0;
    let h = g.paragraph(UNVERIFIED_HEADLINE, Rect::new(b.x + 70.0, y, b.w - 90.0, 78.0), T_CAPTION + 2.0, Weight::Regular, MIST, 3);
    y += h + 6.0;
    if signals.is_empty() {
        g.text_in("No signal list was given.", Rect::new(b.x + 70.0, y, b.w - 90.0, 24.0), T_CAPTION + 1.0, Weight::Regular, MIST_DIM, Align::Left);
        return;
    }
    g.text_in("Could not be verified:", Rect::new(b.x + 70.0, y, b.w - 90.0, 24.0), T_CAPTION + 1.0, Weight::Semibold, WARNING, Align::Left);
    y += 26.0;
    for s in signals.iter().take(MAX_SIGNALS_SHOWN) {
        g.circle(b.x + 82.0, y + 12.0, 3.0, WARNING);
        let line = format!("{}: {}", s.name, s.why);
        g.text_in(&line, Rect::new(b.x + 96.0, y, b.w - 116.0, 24.0), T_CAPTION + 1.0, Weight::Regular, MIST, Align::Left);
        y += 26.0;
    }
    if signals.len() > MAX_SIGNALS_SHOWN {
        let n = signals.len() - MAX_SIGNALS_SHOWN;
        g.text_in(&format!("and {n} more"), Rect::new(b.x + 96.0, y, b.w - 116.0, 24.0), T_CAPTION + 1.0, Weight::Regular, MIST_DIM, Align::Left);
    }
}

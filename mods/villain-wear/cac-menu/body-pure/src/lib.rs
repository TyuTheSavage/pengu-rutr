//! Villain Wear body shape — Copyright (c) 2026 Villain (Villain-GH) <https://github.com/Villain-GH>, GPL-3.0-or-later.
//! Any reuse or derivative work must credit Villain (Villain-GH) and keep NOTICE.md intact.
//! Body shape, the pure part (findings/CJ-body-shape.md notes, spec findings/CC-bone-scales-spec.md sections 1, 4, 5).
//!
//! Method (facts from the spec, reimplemented here; credit "KLVS and Z-ROX" for the method and the title routines, SixNG
//! for the control names, see findings/CJ-body-shape.NOTICE-additions.md): the title's own body-control DOFs
//! (type `DOF_BODY`) are written with the title routine onto a ped's shape store, and whole-body size is two spare float
//! slots in the ped's entity matrices. No bone is touched.
//!
//! ADULTS-ONLY CONSTANTS. Everything in the block below is a fixed code constant, never a setting. Do not widen them,
//! do not add a switch for them: the size floor, the size ceiling, the DOF clamp, the forbidden control ids.

pub mod addon_panel;
pub mod eyes;
pub mod face;
pub mod face_mesh;
pub mod fit;
pub mod fitness;
pub mod garment_rgb;
pub mod grillz_color;
pub mod haircol;
pub mod jiggle;
pub mod shared;
pub mod skin;

use std::collections::{HashMap, VecDeque};

// ------------------------------------------------------------------------------------------ fixed constants

/// The DOF type of the body controls.
pub const DOF_BODY: u32 = 0x2DEE_FADD;
/// DOF value clamp (read from a file, written to the title, shown in the UI).
pub const CTL_MIN: f32 = -0.5;
pub const CTL_MAX: f32 = 1.5;
/// Whole-body size: allowed down to `CC_MIN_SIZE` (0.80x) and up to `CC_MAX_SIZE` (1.25x).
pub const CC_MIN_SIZE: f32 = 0.80;
pub const CC_MAX_SIZE: f32 = 1.25;
/// A character's own size read from a ped matrix is believed only inside this band.
pub const OWN_SIZE_LO: f32 = 0.7;
pub const OWN_SIZE_HI: f32 = 1.3;
/// The age control: never offered, dropped on load, never written.
pub const AGE_CONTROL: u32 = 0x976B_DCAB;
/// The head-scale controls: never offered, dropped on load, never written.
pub const HEAD_SCALE_CONTROLS: [u32; 2] = [0x9C97_8205, 0x5EBE_BBE7];

/// Hold rule: a control the title rewrites more than this many times inside the window is let go for that ped.
pub const LET_GO_REWRITES: usize = 45;
pub const LET_GO_WINDOW_MS: u64 = 3_000;
/// Nothing is written until the title has been out of a loading screen / fade for this long.
pub const SETTLE_MS: u64 = 2_500;
/// Two floats closer than this are the same value.
pub const EPS: f32 = 1e-5;

/// Which ped body editing may write to: the preview copy and nothing else. `copy` = the preview copy's ped (0 = none
/// exists), `player` = the played character's ped. Err = the reason to log (`body_refused why=...`). The played
/// character is never a target, not even while no copy exists (owner run 11, 2026-12-10).
pub fn target(copy: usize, player: usize) -> Result<usize, &'static str> {
    if copy == 0 || copy == player {
        Err("not_copy")
    } else {
        Ok(copy)
    }
}

/// True for ids that are never offered and never written.
pub fn forbidden(id: u32) -> bool {
    id == AGE_CONTROL || HEAD_SCALE_CONTROLS.contains(&id)
}

/// A DOF value inside `CTL_MIN..=CTL_MAX`; `None` for NaN or infinity.
pub fn clamp_ctl(v: f32) -> Option<f32> {
    v.is_finite().then(|| v.clamp(CTL_MIN, CTL_MAX))
}

/// The smallest size allowed for a character (`CC_MIN_SIZE`).
pub fn size_floor(_own: Option<f32>) -> f32 {
    CC_MIN_SIZE
}

/// A size inside `size_floor(own)..=CC_MAX_SIZE`; `None` for NaN or infinity.
pub fn clamp_size(v: f32, own: Option<f32>) -> Option<f32> {
    v.is_finite().then(|| v.clamp(size_floor(own), CC_MAX_SIZE))
}

/// The value of the two w slots for a size.
pub fn size_to_w(size: f32) -> f32 {
    size - 1.0
}

// ------------------------------------------------------------------------------------------ control table

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    Chest,
    BellyWaist,
    HipsButt,
    Legs,
    ArmsShoulders,
    Back,
    NeckHead,
}

impl Group {
    pub const ORDER: [Group; 7] = [Group::Chest, Group::BellyWaist, Group::HipsButt, Group::Legs, Group::ArmsShoulders, Group::Back, Group::NeckHead];
    pub fn label(self) -> &'static str {
        match self {
            Group::Chest => "Chest",
            Group::BellyWaist => "Belly and waist",
            Group::HipsButt => "Hips and butt",
            Group::Legs => "Legs",
            Group::ArmsShoulders => "Arms and shoulders",
            Group::Back => "Back",
            Group::NeckHead => "Neck",
        }
    }
}

/// One slider: a single DOF, or two DOFs of one game control (more / less) shown as one slider.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Single(u32),
    Pair { more: u32, less: u32 },
}

#[derive(Clone, Copy, Debug)]
pub struct Slider {
    pub group: Group,
    pub label: &'static str,
    pub kind: Kind,
}

const fn s(group: Group, label: &'static str, id: u32) -> Slider {
    Slider { group, label, kind: Kind::Single(id) }
}
const fn p(group: Group, label: &'static str, more: u32, less: u32) -> Slider {
    Slider { group, label, kind: Kind::Pair { more, less } }
}

use Group::*;

/// Every slider offered, 36 (19 pairs, 17 singles). Ids are the title's literal DOF ids; labels follow the title's own
/// control names (SixNG).
pub const SLIDERS: [Slider; 36] = [
    p(Chest, "Chest fat", 0xfbc1_8785, 0x4716_4eb7),
    s(Chest, "Chest muscle", 0xf8ca_1901),
    p(Chest, "Breast size", 0x377b_0101, 0x48f9_0678),
    p(Chest, "Breast height", 0xf9bc_636e, 0x12b6_dd5f),
    p(Chest, "Breast spacing", 0xb3e7_142f, 0x36c8_00c8),
    p(Chest, "Chest height", 0xa064_c82b, 0x9b89_a2b0),
    p(Chest, "Breast shape: round", 0x8a7d_0c78, 0xb2ef_cb7f),
    p(Chest, "Cleavage", 0xf9dc_7b4c, 0xc771_7edf),
    p(BellyWaist, "Belly fat", 0xefc8_58c0, 0x74a5_940e),
    s(BellyWaist, "Belly muscle", 0x860a_629a),
    s(BellyWaist, "Belly roundness", 0xa1ae_de2a),
    p(BellyWaist, "Love handles fat", 0xb0c8_1e7f, 0x9ffe_c641),
    s(BellyWaist, "Love handles muscle", 0x3f08_8cd7),
    p(HipsButt, "Butt fat", 0xb65f_7951, 0x1d70_bfc2),
    s(HipsButt, "Butt muscle", 0x2267_feeb),
    s(HipsButt, "Butt size", 0x5a50_2ae2),
    p(HipsButt, "Hips fat", 0x0978_bf99, 0x596b_89f1),
    s(HipsButt, "Hips muscle", 0xfc1a_aed3),
    s(HipsButt, "Hip width", 0x6c83_d62b),
    p(HipsButt, "Hip height", 0xa64a_2b22, 0xee16_a69c),
    p(Legs, "Thighs fat", 0x525a_6395, 0x7636_ca63),
    s(Legs, "Thighs muscle", 0x9e37_dc2e),
    p(Legs, "Calves fat", 0x4c92_b04a, 0xb392_5c52),
    s(Legs, "Calves muscle", 0x798a_a11f),
    p(ArmsShoulders, "Shoulders fat", 0x6d82_64ca, 0xfb03_9566),
    s(ArmsShoulders, "Shoulders muscle", 0xab82_da7b),
    p(ArmsShoulders, "Upper arms fat", 0xc8a4_1369, 0x5a70_29e5),
    s(ArmsShoulders, "Upper arms muscle", 0x3765_7a6b),
    s(ArmsShoulders, "Biceps muscle", 0xc0fd_5915),
    s(ArmsShoulders, "Triceps muscle", 0xa981_e727),
    p(ArmsShoulders, "Forearms fat", 0x7e5f_130b, 0x49c5_ac98),
    s(ArmsShoulders, "Forearms muscle", 0x33c4_e1ea),
    p(Back, "Back fat", 0x722b_3991, 0xe794_22cf),
    s(Back, "Back muscle", 0x083e_8443),
    p(NeckHead, "Neck fat", 0x3346_33c1, 0xefc4_dbff),
    s(NeckHead, "Neck muscle", 0x97d1_11cf),
];

impl Kind {
    /// The DOF ids this slider writes.
    pub fn ids(self) -> Vec<u32> {
        match self {
            Kind::Single(a) => vec![a],
            Kind::Pair { more, less } => vec![more, less],
        }
    }
}

/// True when `id` is one of the offered DOFs (and not forbidden).
pub fn offered(id: u32) -> bool {
    !forbidden(id) && SLIDERS.iter().any(|s| s.kind.ids().contains(&id))
}

// ------------------------------------------------------------------------------------------ overrides and slider maths

/// What the player chose for one character. `ctl` holds absolute DOF values, sorted by id, never forbidden ids, never
/// equal to the character's own base value (equal = erased).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Overrides {
    /// Whole-body size, `None` = the character's own, not written.
    pub size: Option<f32>,
    pub ctl: Vec<(u32, f32)>,
}

impl Overrides {
    pub const fn new() -> Overrides {
        Overrides { size: None, ctl: Vec::new() }
    }
    pub fn get(&self, id: u32) -> Option<f32> {
        self.ctl.iter().find(|(i, _)| *i == id).map(|(_, v)| *v)
    }
    /// Sets or erases one DOF. Forbidden or not-offered ids and NaN are refused (false). The value is clamped.
    pub fn set(&mut self, id: u32, v: Option<f32>) -> bool {
        if !offered(id) {
            return false;
        }
        match v {
            None => self.ctl.retain(|(i, _)| *i != id),
            Some(v) => {
                let Some(v) = clamp_ctl(v) else { return false };
                match self.ctl.binary_search_by_key(&id, |(i, _)| *i) {
                    Ok(k) => self.ctl[k].1 = v,
                    Err(k) => self.ctl.insert(k, (id, v)),
                }
            }
        }
        true
    }
    pub fn is_empty(&self) -> bool {
        self.size.is_none() && self.ctl.is_empty()
    }
}

/// A slider's range in "delta from the character's own value" (spec 1.1: pair lo = min(-(1.5-base_less), 0), hi =
/// max(1.5-base_more, 0); a single control is the same idea with the whole DOF range).
pub fn range(kind: Kind, base: &dyn Fn(u32) -> f32) -> (f32, f32) {
    match kind {
        Kind::Single(a) => ((CTL_MIN - base(a)).min(0.0), (CTL_MAX - base(a)).max(0.0)),
        Kind::Pair { more, less } => ((-(CTL_MAX - base(less))).min(0.0), (CTL_MAX - base(more)).max(0.0)),
    }
}

/// The slider position (delta from base, signed: pair more = positive, less = negative) for the values in `ov`.
pub fn position(kind: Kind, base: &dyn Fn(u32) -> f32, ov: &Overrides) -> f32 {
    let delta = |id: u32| ov.get(id).map_or(0.0, |v| v - base(id));
    match kind {
        Kind::Single(a) => delta(a),
        Kind::Pair { more, less } => {
            let (m, l) = (delta(more), delta(less));
            if m > EPS {
                m
            } else if l > EPS {
                -l
            } else {
                0.0
            }
        }
    }
}

/// Moves a slider to `pos`. A DOF whose new value equals the character's own is erased. Returns false for NaN.
pub fn set_position(kind: Kind, base: &dyn Fn(u32) -> f32, ov: &mut Overrides, pos: f32) -> bool {
    if !pos.is_finite() {
        return false;
    }
    let (lo, hi) = range(kind, base);
    let pos = pos.clamp(lo, hi);
    let mut put = |id: u32, v: f32| {
        let v = v.clamp(CTL_MIN, CTL_MAX);
        let same = (v - base(id)).abs() <= EPS;
        ov.set(id, if same { None } else { Some(v) })
    };
    match kind {
        Kind::Single(a) => put(a, base(a) + pos),
        Kind::Pair { more, less } => {
            let a = put(more, base(more) + pos.max(0.0));
            let b = put(less, base(less) + (-pos).max(0.0));
            a && b
        }
    }
}

/// Sets the size choice (clamped against `own`); `None` or a value equal to own erases it.
pub fn set_size(ov: &mut Overrides, v: Option<f32>, own: Option<f32>) -> bool {
    match v {
        None => ov.size = None,
        Some(v) => {
            let Some(c) = clamp_size(v, own) else { return false };
            ov.size = if own.is_some_and(|o| (c - o).abs() <= EPS) { None } else { Some(c) };
        }
    }
    true
}

// ------------------------------------------------------------------------------------------ file format

pub const FILE_HEADER: &str = "# Villain Wear body shape (one file per character model); edits are clamped on load";

/// The file for the character whose model key is `model` (beside the DLL).
pub fn file_name(model: u64) -> String {
    format!("villain-wear-body-{model:016x}.txt")
}

/// Plain text, deterministic: header, `own`, `size`, then `c <id8> <value>` sorted by id.
pub fn to_text(ov: &Overrides, own: Option<f32>) -> String {
    let mut t = String::from(FILE_HEADER);
    t.push('\n');
    if let Some(o) = own.filter(|o| (OWN_SIZE_LO..=OWN_SIZE_HI).contains(o)) {
        t.push_str(&format!("own {o:.4}\n"));
    }
    if let Some(sz) = ov.size {
        t.push_str(&format!("size {sz:.4}\n"));
    }
    for (id, v) in &ov.ctl {
        if offered(*id) {
            t.push_str(&format!("c {id:08x} {v:.4}\n"));
        }
    }
    t
}

/// What a file held: the choices (clamped, filtered), the character's own size if recorded, and how many lines were
/// refused (unknown id, forbidden id, NaN, malformed).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Loaded {
    pub ov: Overrides,
    pub own: Option<f32>,
    pub refused: usize,
}

/// Parses a file. Tolerant: unknown lines count as refused. Everything is clamped; the age control, the head-scale
/// controls and ids that are not in the table are dropped; size is held against the recorded own size (and the floor).
pub fn from_text(text: &str) -> Loaded {
    let mut out = Loaded::default();
    let mut raw_size: Option<f32> = None;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut w = line.split_whitespace();
        match (w.next(), w.next(), w.next(), w.next()) {
            (Some("own"), Some(v), None, _) => match v.parse::<f32>() {
                Ok(o) if (OWN_SIZE_LO..=OWN_SIZE_HI).contains(&o) => out.own = Some(o),
                _ => out.refused += 1,
            },
            (Some("size"), Some(v), None, _) => match v.parse::<f32>() {
                Ok(s) if s.is_finite() => raw_size = Some(s),
                _ => out.refused += 1,
            },
            (Some("c"), Some(id), Some(v), None) => {
                let id = u32::from_str_radix(id, 16).ok();
                let v = v.parse::<f32>().ok();
                match (id, v) {
                    (Some(id), Some(v)) if out.ov.set(id, Some(v)) => {}
                    _ => out.refused += 1,
                }
            }
            _ => out.refused += 1,
        }
    }
    if let Some(s) = raw_size {
        out.ov.size = clamp_size(s, out.own);
    }
    out
}

// ------------------------------------------------------------------------------------------ hold / let go

/// What to do with one control this tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    /// The title holds the wanted value already.
    InSync,
    /// Write it.
    Write,
    /// Just crossed the limit: let go from now on (log it once).
    LetGo,
    /// Let go earlier: write nothing.
    Skip,
}

#[derive(Default)]
struct Entry {
    last: Option<f32>,
    rewrites: VecDeque<u64>,
    let_go: bool,
}

/// The hold rule for one ped (spec 5): the wanted values are written again whenever the title changes them; a control
/// the title rewrites more than `LET_GO_REWRITES` times within `LET_GO_WINDOW_MS` is let go until `reset` (a slider move).
#[derive(Default)]
pub struct Hold {
    e: HashMap<u32, Entry>,
}

impl Hold {
    pub fn new() -> Hold {
        Hold::default()
    }

    /// `cur`: the value the title holds now. `want`: ours. `now`: ms.
    pub fn decide(&mut self, id: u32, cur: f32, want: f32, now: u64) -> Decision {
        let e = self.e.entry(id).or_default();
        if e.let_go {
            return Decision::Skip;
        }
        if (cur - want).abs() <= EPS {
            e.last = Some(want);
            return Decision::InSync;
        }
        // we wrote exactly this wanted value before and the title changed it back: a rewrite by the title
        if e.last.is_some_and(|l| (l - want).abs() <= EPS) {
            e.rewrites.push_back(now);
            while e.rewrites.front().is_some_and(|t| now.saturating_sub(*t) > LET_GO_WINDOW_MS) {
                e.rewrites.pop_front();
            }
            if e.rewrites.len() > LET_GO_REWRITES {
                e.let_go = true;
                return Decision::LetGo;
            }
        }
        e.last = Some(want);
        Decision::Write
    }

    /// A slider moved: this control is held again.
    pub fn reset(&mut self, id: u32) {
        self.e.remove(&id);
    }

    /// New ped (or retry all): forget everything.
    pub fn reset_all(&mut self) {
        self.e.clear();
    }

    pub fn is_let_go(&self, id: u32) -> bool {
        self.e.get(&id).is_some_and(|e| e.let_go)
    }

    pub fn let_go_ids(&self) -> Vec<u32> {
        let mut v: Vec<u32> = self.e.iter().filter(|(_, e)| e.let_go).map(|(i, _)| *i).collect();
        v.sort_unstable();
        v
    }
}

// ------------------------------------------------------------------------------------------ load gate

/// Nothing is written while the title loads, a screen fades, or for `SETTLE_MS` after that.
#[derive(Default)]
pub struct Gate {
    quiet_since: Option<u64>,
    /// 0 = `SETTLE_MS`.
    settle_ms: u64,
}

impl Gate {
    pub fn new() -> Gate {
        Gate::default()
    }
    /// A gate that opens `ms` after the title goes quiet (hair colour, owner 12-12: "takes a second or two to load in").
    pub fn with_settle(ms: u64) -> Gate {
        Gate { quiet_since: None, settle_ms: ms.max(1) }
    }
    /// `blocked`: loading screen, fade, pause-byte 2, or any gate signal that could not be read (unreadable = blocked).
    /// True when writing is allowed.
    pub fn update(&mut self, blocked: bool, now: u64) -> bool {
        if blocked {
            self.quiet_since = None;
            return false;
        }
        let since = *self.quiet_since.get_or_insert(now);
        now.saturating_sub(since) >= if self.settle_ms == 0 { SETTLE_MS } else { self.settle_ms }
    }
}

// ------------------------------------------------------------------------------------------ size matrices

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixVerdict {
    /// Not this ped's matrix: leave it.
    NotHers,
    /// Already holds the wanted w.
    Equal,
    Write,
}

/// A matrix (16 floats, w slots at 7 and 11, translation at 12..15) is written only when both w slots are small and
/// equal (a size matrix, spec 4) and its translation is within 1 m of the ped's own matrix.
pub fn matrix_verdict(m: &[f32; 16], ped: &[f32; 16], want_w: f32) -> MatrixVerdict {
    let (w1, w2) = (m[7], m[11]);
    if !w1.is_finite() || !w2.is_finite() || w1.abs() >= 0.3 || w2.abs() >= 0.3 || (w1 - w2).abs() > 1e-5 {
        return MatrixVerdict::NotHers;
    }
    let d2: f32 = (12..15).map(|i| (m[i] - ped[i]).powi(2)).sum();
    if !d2.is_finite() || d2 > 1.0 {
        return MatrixVerdict::NotHers;
    }
    if (w1 - want_w).abs() <= 1e-5 && (w2 - want_w).abs() <= 1e-5 {
        MatrixVerdict::Equal
    } else {
        MatrixVerdict::Write
    }
}

/// A character's own size from its untouched ped matrix (1 + w), believed only inside the band.
pub fn own_size_from_w(w: f32) -> Option<f32> {
    let s = 1.0 + w;
    (s.is_finite() && (OWN_SIZE_LO..=OWN_SIZE_HI).contains(&s)).then_some(s)
}

// ------------------------------------------------------------------------------------------ config

/// `body_shape = on|off`, default off (also 1/yes/true).
pub fn parse_config(text: &str) -> bool {
    let mut on = false;
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("");
        if let Some((k, v)) = line.split_once('=') {
            if k.trim().eq_ignore_ascii_case("body_shape") {
                on = matches!(v.trim().to_ascii_lowercase().as_str(), "on" | "1" | "yes" | "true");
            }
        }
    }
    on
}

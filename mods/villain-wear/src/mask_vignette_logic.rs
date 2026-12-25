//! Mask vignette, pure part (host-tested in dll/probe-pure). Owner 12-11: "Those masks aren't easy to see out of in
//! real life, should only apply in my first person mode." Evidence and live checklist: findings/DM-mask-vignette.md.
//!
//! Shown only while ALL of these hold (`decide`):
//! - the Settings page's "Mask vignette" is on (`mask_vignette`, default off) and its strength is above 0;
//! - the Villain Wear menu is closed and the animation wheel is not on screen;
//! - the script thread's facts are fresh (a paused game stops the script tick: stale facts hide it);
//! - the title is in its own first-person view (`_IS_IN_FULL_FIRST_PERSON_MODE`, what the owner's View fourth step
//!   turns on), the rendered camera is the gameplay director's (not a cutscene / scripted camera), no cutscene
//!   plays, the screen is not faded out and no loading screen shows;
//! - the REAL player (the title's player ped, never the menu's preview copy) wears an item of a mask class.
//!
//! Mask classes (`Class`): fur / mascot heads (mask and head lines of villain-wear-furry.tsv), ski masks (eye holes;
//! the one-hole ski mask a slot), full face masks (hockey, character masks; eye holes), gas masks (the full
//! respirator; twin lenses). Per-item override: `villain-wear-mask-vignette.tsv` beside the DLL (`hex class`, class
//! `none` removes an item). Each class has its own look (`render`): a precomputed full-screen alpha image, drawn
//! through the overlay's canvas (one upload when it appears; the GPU blends it every frame, no CPU per frame).

use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Class {
    /// Fur / mascot head: a heavy dark oval with a soft fuzzy edge and a fur fringe; eye mesh strongest.
    Mascot,
    /// Gas mask (full respirator): twin lens circles with a dark rim; no mesh.
    Gas,
    /// Full face mask (hockey, character masks): two eye holes, a crisp edge; no mesh.
    Full,
    /// Ski mask with two (or three) holes: two soft knit eye holes; very faint mesh.
    Ski,
    /// One-hole ski mask: one wide eye slot; very faint mesh.
    SkiSlot,
}

/// Which class wins when several are worn (most covering first).
const PRIORITY: [Class; 5] = [Class::Mascot, Class::Gas, Class::Full, Class::Ski, Class::SkiSlot];

impl Class {
    pub fn as_str(self) -> &'static str {
        match self {
            Class::Mascot => "mascot",
            Class::Gas => "gas",
            Class::Full => "full",
            Class::Ski => "ski",
            Class::SkiSlot => "ski_slot",
        }
    }

    pub fn parse(s: &str) -> Option<Class> {
        Some(match s {
            "mascot" | "fur" | "head" => Class::Mascot,
            "gas" => Class::Gas,
            "full" => Class::Full,
            "ski" => Class::Ski,
            "ski_slot" | "slot" => Class::SkiSlot,
            _ => return None,
        })
    }

    /// How much of the owner's mesh setting this class shows (owner 12-11: strongest for mascot heads, off or very
    /// faint for ski masks, never for gas masks: lenses instead).
    pub fn mesh_weight(self) -> f32 {
        match self {
            Class::Mascot => 0.45,
            Class::Ski | Class::SkiSlot => 0.08,
            Class::Full | Class::Gas => 0.0,
        }
    }
}

/// A regular catalog item by its category and name (catalog-kerosene.tsv names; Menyoo's generic "Mask" names stay
/// unclassified). Glasses, bandanas, gaiters, half masks, surgical masks, diving masks: none.
pub fn classify_name(category: &str, name: &str) -> Option<Class> {
    if category != "Masks" {
        return None;
    }
    let n = name.to_ascii_lowercase();
    const NOT: [&str; 9] = ["bandana", "gaiter", "headscarf", "face wrap", "surgical", "half respirator", "diving", "glasses", "goggles"];
    if NOT.iter().any(|k| n.contains(k)) {
        return None;
    }
    if n.contains("full respirator") || n.contains("gas mask") {
        return Some(Class::Gas);
    }
    if n.contains("ski mask") {
        return Some(if n.contains("1 hole") { Class::SkiSlot } else { Class::Ski });
    }
    const FULL: [&str; 9] = ["hockey mask", "old person mask", "creepy woman mask", "creepy man mask", "bigness mask", "senator mask", "luchador mask", "caricature mask", "full mask"];
    FULL.iter().any(|k| n.contains(k)).then_some(Class::Full)
}

fn hex_item(s: &str) -> Option<u32> {
    let s = s.trim();
    let s = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s);
    (!s.is_empty() && s.len() <= 8).then(|| u32::from_str_radix(s, 16).ok()).flatten()
}

/// The mascot heads of villain-wear-furry.tsv: lines whose comment names a mask or a head (antlers, tails, suits,
/// gloves and shoes are not over the face).
pub fn mascot_from_furry(text: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for line in text.lines() {
        let Some((item, comment)) = line.split_once('#') else { continue };
        let Some(id) = hex_item(item) else { continue };
        let c = comment.to_ascii_lowercase();
        if c.contains("mask") || c.contains("head") {
            out.push(id);
        }
    }
    out
}

/// `villain-wear-mask-vignette.tsv`: `hex_item class` per line (tab or spaces), `#` comments; class one of mascot,
/// gas, full, ski, ski_slot, or none (never vignetted). Returns the overrides and warnings.
pub fn parse_overrides(text: &str) -> (Vec<(u32, Option<Class>)>, Vec<String>) {
    let (mut out, mut w) = (Vec::new(), Vec::new());
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut it = line.split_whitespace();
        let (Some(a), Some(b)) = (it.next(), it.next()) else {
            w.push(format!("line {}: want `hex_item class`", n + 1));
            continue;
        };
        let Some(id) = hex_item(a) else {
            w.push(format!("line {}: {a} is not a hex item", n + 1));
            continue;
        };
        let b = b.to_ascii_lowercase();
        match (b.as_str(), Class::parse(&b)) {
            ("none", _) => out.push((id, None)),
            (_, Some(c)) => out.push((id, Some(c))),
            _ => w.push(format!("line {}: class {b} unknown (mascot, gas, full, ski, ski_slot, none)", n + 1)),
        }
    }
    (out, w)
}

/// Item -> class.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Table {
    map: HashMap<u32, Class>,
}

impl Table {
    /// Catalog names first, then the furry list's heads (mascot), then the override file (wins; `none` removes).
    pub fn build<'a>(catalog: impl IntoIterator<Item = (u32, &'a str, &'a str)>, furry: &str, overrides: &[(u32, Option<Class>)]) -> Table {
        let mut map = HashMap::new();
        for (id, cat, name) in catalog {
            if let Some(c) = classify_name(cat, name) {
                map.insert(id, c);
            }
        }
        for id in mascot_from_furry(furry) {
            map.insert(id, Class::Mascot);
        }
        for &(id, c) in overrides {
            match c {
                Some(c) => map.insert(id, c),
                None => map.remove(&id),
            };
        }
        Table { map }
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn class_of(&self, item: u32) -> Option<Class> {
        self.map.get(&item).copied()
    }

    pub fn count(&self, c: Class) -> usize {
        self.map.values().filter(|&&x| x == c).count()
    }

    /// The class of what the player wears (the most covering one) and the item that gives it.
    pub fn worn(&self, worn: &[u32]) -> Option<(Class, u32)> {
        let found: Vec<(Class, u32)> = worn.iter().filter_map(|&i| self.class_of(i).map(|c| (c, i))).collect();
        PRIORITY.iter().find_map(|p| found.iter().find(|(c, _)| c == p).copied())
    }
}

// ---- when to show

/// What the script thread read this scan (`None` = the read failed or VISE refused).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Facts {
    /// A player ped was readable.
    pub player: bool,
    pub first_person: Option<bool>,
    pub gameplay_cam: Option<bool>,
    pub cutscene: Option<bool>,
    pub faded_out: Option<bool>,
    pub loading: Option<bool>,
    /// The worn mask class and its item.
    pub mask: Option<(Class, u32)>,
}

/// Facts older than this hide the vignette (the script tick stopped: pause, loading, a fault).
pub const STALE_MS: u64 = 600;
/// The script thread scans this often.
pub const SCAN_MS: u64 = 100;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Inputs {
    pub enabled: bool,
    /// 0..=100 (Settings page).
    pub strength: f32,
    pub mesh: f32,
    pub menu_open: bool,
    pub wheel_open: bool,
    pub facts: Option<Facts>,
    pub facts_age_ms: u64,
}

/// What is drawn: class and the two settings, in whole percent (the cache key with the screen size).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Look {
    pub class: Class,
    pub strength: u8,
    pub mesh: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    Off,
    ZeroStrength,
    MenuOpen,
    Wheel,
    NoFacts,
    Stale,
    NoPlayer,
    Loading,
    FadedOut,
    Cutscene,
    NotGameplayCam,
    FirstPersonUnknown,
    ThirdPerson,
    NoMask,
}

impl Why {
    pub fn as_str(self) -> &'static str {
        match self {
            Why::Off => "setting_off",
            Why::ZeroStrength => "strength_0",
            Why::MenuOpen => "menu_open",
            Why::Wheel => "anim_wheel",
            Why::NoFacts => "no_facts",
            Why::Stale => "facts_stale",
            Why::NoPlayer => "no_player",
            Why::Loading => "loading_screen",
            Why::FadedOut => "faded_out",
            Why::Cutscene => "cutscene",
            Why::NotGameplayCam => "not_gameplay_cam",
            Why::FirstPersonUnknown => "fp_unknown",
            Why::ThirdPerson => "third_person",
            Why::NoMask => "no_mask",
        }
    }
}

fn pct(v: f32) -> u8 {
    if v.is_finite() {
        v.round().clamp(0.0, 100.0) as u8
    } else {
        0
    }
}

/// Show (and what) or hide (and why). A failed read of a guard that only HIDES (cutscene, fade, loading, camera)
/// does not hide; an unknown first-person state does (never drawn in third person).
pub fn decide(i: &Inputs) -> Result<Look, Why> {
    if !i.enabled {
        return Err(Why::Off);
    }
    let strength = pct(i.strength);
    if strength == 0 {
        return Err(Why::ZeroStrength);
    }
    if i.menu_open {
        return Err(Why::MenuOpen);
    }
    if i.wheel_open {
        return Err(Why::Wheel);
    }
    let Some(f) = i.facts else { return Err(Why::NoFacts) };
    if i.facts_age_ms > STALE_MS {
        return Err(Why::Stale);
    }
    if !f.player {
        return Err(Why::NoPlayer);
    }
    if f.loading == Some(true) {
        return Err(Why::Loading);
    }
    if f.faded_out == Some(true) {
        return Err(Why::FadedOut);
    }
    if f.cutscene == Some(true) {
        return Err(Why::Cutscene);
    }
    if f.gameplay_cam == Some(false) {
        return Err(Why::NotGameplayCam);
    }
    match f.first_person {
        None => return Err(Why::FirstPersonUnknown),
        Some(false) => return Err(Why::ThirdPerson),
        Some(true) => {}
    }
    let Some((class, _)) = f.mask else { return Err(Why::NoMask) };
    Ok(Look { class, strength, mesh: pct(i.mesh) })
}

/// The on / off log: one event per change of shown / hidden (and of the look while shown, or of the reason while
/// hidden: `mask_vignette_off` again with the new why).
#[derive(Debug, Default)]
pub struct Edges {
    last: Option<Result<Look, Why>>,
}

impl Edges {
    /// `Some((event, fields))` when `d` differs from the last decision. The first decision logs only when shown.
    pub fn step(&mut self, d: Result<Look, Why>, item: Option<u32>) -> Option<(&'static str, Vec<(&'static str, String)>)> {
        let prev = self.last.replace(d);
        if prev == Some(d) {
            return None;
        }
        match d {
            Ok(l) => Some((
                "mask_vignette_on",
                vec![("class", l.class.as_str().into()), ("strength", l.strength.to_string()), ("mesh", l.mesh.to_string()), ("item", item.map_or("?".into(), |i| format!("{i:08x}")))],
            )),
            Err(w) if prev.is_some() => Some(("mask_vignette_off", vec![("why", w.as_str().into())])),
            Err(_) => None,
        }
    }
}

// ---- the image

/// Eye-mesh cell size in pixels: about 8 px at 1440p, scaled with the height, whole pixels (no beat pattern).
pub fn mesh_cell_px(h: u32) -> u32 {
    ((8.0 * h as f32 / 1440.0).round() as u32).max(4)
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A fixed per-pixel hash in 0..1 (the fuzz of fabric edges; the image never moves, so no shimmer).
fn hash01(x: u32, y: u32) -> f32 {
    let mut h = x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    (h & 0xFFFF) as f32 / 65535.0
}

/// Ellipse distance (1 on the edge) of (u, v) around (cx, cy).
fn ell(u: f32, v: f32, cx: f32, cy: f32, a: f32, b: f32) -> f32 {
    (((u - cx) / a).powi(2) + ((v - cy) / b).powi(2)).sqrt()
}

/// Darkness (0..1, before strength), openness (1 = see-through, where the mesh goes) and a solid rim (0..1, darker
/// than the rest: the gas mask's lens rings) at a point. `u`, `v` are in
/// screen-height units around the screen centre (v down), so shapes keep their proportions on any aspect: an
/// ultrawide screen only gets more dark mask at the sides.
fn shade(class: Class, u: f32, v: f32, px: u32, py: u32) -> (f32, f32, f32) {
    match class {
        Class::Mascot => {
            let r = ell(u, v, 0.0, -0.03, 0.60, 0.34);
            // the fur fringe: a few tufts round the edge, only computed near it
            let mut edge = 1.0;
            if (0.75..1.25).contains(&r) {
                let t = (v + 0.03).atan2(u * 0.34 / 0.60);
                let f = (t * 37.0).sin() * 0.5 + (t * 71.0 + 1.3).sin() * 0.3 + (t * 113.0 + 2.1).sin() * 0.2;
                edge += 0.026 * f + 0.02 * (hash01(px, py) - 0.5);
            }
            let open = 1.0 - smoothstep(edge - 0.16, edge + 0.05, r);
            // the head's own shading inside the opening (fabric close to the eyes)
            let inner = 0.10 * smoothstep(0.3, 0.9, r);
            (1.0 - open * (1.0 - inner), open, 0.0)
        }
        Class::Ski | Class::Full => {
            let (cx, cy, a, b, e0, e1, fuzz) = if class == Class::Ski { (0.24, -0.04, 0.19, 0.12, 0.84, 1.10, 0.05) } else { (0.24, -0.03, 0.21, 0.13, 0.93, 1.04, 0.0) };
            let r = ell(u, v, -cx, cy, a, b).min(ell(u, v, cx, cy, a, b));
            let r = if fuzz > 0.0 && (0.7..1.3).contains(&r) { r + fuzz * (hash01(px, py) - 0.5) } else { r };
            let open = 1.0 - smoothstep(e0, e1, r);
            (1.0 - open, open, 0.0)
        }
        Class::SkiSlot => {
            let q = ((u / 0.58).powi(4) + ((v + 0.04) / 0.12).powi(4)).powf(0.25);
            let q = if (0.7..1.3).contains(&q) { q + 0.05 * (hash01(px, py) - 0.5) } else { q };
            let open = 1.0 - smoothstep(0.84, 1.10, q);
            (1.0 - open, open, 0.0)
        }
        Class::Gas => {
            const R: f32 = 0.29;
            const RIM: f32 = 0.03;
            let dl = ((u + 0.31).powi(2) + v * v).sqrt();
            let dr = ((u - 0.31).powi(2) + v * v).sqrt();
            let d = dl.min(dr);
            // inside the lens: darker towards its edge (the lens tube); the rim fully dark; outside the mask
            let lens = 0.06 + 0.30 * (d / R).powi(6).min(1.0);
            let open = 1.0 - smoothstep(R - 0.004, R + 0.004, d);
            let rim = smoothstep(R - 0.004, R + 0.004, d) * (1.0 - smoothstep(R + RIM - 0.004, R + RIM + 0.004, d));
            (open * lens + (1.0 - open), open, rim)
        }
    }
}

/// Alpha of the dark parts at full darkness for the strength (0..1).
fn out_alpha(class: Class, strength: u8) -> f32 {
    let s = strength as f32 / 100.0;
    match class {
        Class::Mascot => (s * 1.25).min(1.0),
        Class::Gas => (s * 1.15).min(1.0),
        _ => s,
    }
}

/// The full-screen image, straight RGBA (near-black, alpha = darkness), `w` x `h`. Built once per (size, look).
pub fn render(w: u32, h: u32, look: Look) -> Vec<u8> {
    let (wu, hu) = (w as usize, h as usize);
    let mut px = vec![0u8; wu * hu * 4];
    if w == 0 || h == 0 {
        return px;
    }
    let hf = h as f32;
    let a_out = out_alpha(look.class, look.strength);
    // the eye mesh: whole-pixel horizontal period; hexagonal honeycomb for mascot fursuit buckram, square knit for ski.
    let mesh_a = look.mesh as f32 / 100.0 * look.class.mesh_weight();
    let hex_mesh = look.class == Class::Mascot;
    let cell = mesh_cell_px(h) as f32;
    let scale = (hf / 1440.0).max(0.5);
    let hw = 0.45 * scale;
    let blur = 0.8 * scale.max(1.0);
    let line = |i: u32| -> f32 {
        let f = (i as f32 + 0.5) % cell;
        let d = f.min(cell - f) - 0.5;
        1.0 - smoothstep(hw - blur, hw + blur, d.max(0.0))
    };
    let colx: Vec<f32> = if mesh_a > 0.0 && !hex_mesh { (0..w).map(line).collect() } else { Vec::new() };
    let rowy: Vec<f32> = if mesh_a > 0.0 && !hex_mesh { (0..h).map(line).collect() } else { Vec::new() };
    // Pointy-top hex lattice: horizontal period = `cell`, vertical period = `cell * sqrt(3)`.
    const SQRT3: f32 = 1.732_050_8;
    const HALF_SQRT3: f32 = 0.866_025_4;
    let hex_sx = cell;
    let hex_sy = cell * SQRT3;
    let hex_hx = hex_sx * 0.5;
    let hex_hy = hex_sy * 0.5;
    let hex_grid = |x: u32, y: u32| -> f32 {
        let px = x as f32 + 0.5;
        let py = y as f32 + 0.5;
        let ax = px.rem_euclid(hex_sx) - hex_hx;
        let ay = py.rem_euclid(hex_sy) - hex_hy;
        let bx = (px - hex_hx).rem_euclid(hex_sx) - hex_hx;
        let by = (py - hex_hy).rem_euclid(hex_sy) - hex_hy;
        let (gx, gy) = if ax * ax + ay * ay < bx * bx + by * by {
            (ax.abs(), ay.abs())
        } else {
            (bx.abs(), by.abs())
        };
        let hex_r = gx.max(gx * 0.5 + gy * HALF_SQRT3);
        let d = (hex_hx - hex_r - 0.5).max(0.0);
        1.0 - smoothstep(hw - blur, hw + blur, d)
    };
    for y in 0..h {
        let v = (y as f32 + 0.5 - hf / 2.0) / hf;
        let row = &mut px[y as usize * wu * 4..(y as usize + 1) * wu * 4];
        for x in 0..w {
            let u = (x as f32 + 0.5 - w as f32 / 2.0) / hf;
            let (dark, open, rim) = shade(look.class, u, v, x, y);
            let mut a = (dark * a_out).max(rim * (a_out * 1.5).min(1.0));
            if mesh_a > 0.0 && open > 0.0 {
                let grid = if hex_mesh {
                    hex_grid(x, y)
                } else {
                    let (cx, cy) = (colx[x as usize], rowy[y as usize]);
                    cx + cy - cx * cy
                };
                a += mesh_a * open * grid * (1.0 - a);
            }
            let o = x as usize * 4;
            row[o] = 8;
            row[o + 1] = 7;
            row[o + 2] = 6;
            row[o + 3] = (a.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    px
}

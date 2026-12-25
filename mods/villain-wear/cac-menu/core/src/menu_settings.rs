//! The menu's Settings page (owner 12-11): a small, generic list of options, each a toggle or a stepped range. The
//! values start from the render config (villain-wear-render.txt, same keys: the defaults), then the settings file
//! (villain-wear-settings.txt beside the DLL, `key = value` lines, written by the menu) overrides them. The menu
//! changes them live through `ui_set` / `ui_step`; the DLL reads `snapshot()` every scan and writes the file when the
//! version moved. Nothing here touches the title or the disk.
//!
//! Options today (owner 12-11): fur hostility for ordinary NPCs and for law enforcement, and the existing wildlife
//! aggro (furry_aggro), each with its own radius. New options join `DEFS`; the page draws whatever is listed.

use std::sync::{LazyLock, Mutex, MutexGuard};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// 0 = off, 1 = on.
    Toggle,
    /// A number kept within min..=max; the menu moves it by `step`.
    Range { min: f32, max: f32, step: f32, unit: &'static str },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Def {
    pub key: &'static str,
    pub label: &'static str,
    pub help: &'static str,
    pub kind: Kind,
    pub default: f32,
}

const RADIUS: Kind = Kind::Range { min: 5.0, max: 50.0, step: 5.0, unit: "m" };

/// Index of each option in `DEFS` (and in `Values`).
pub const NPC: usize = 0;
pub const NPC_RADIUS: usize = 1;
pub const POLICE: usize = 2;
pub const POLICE_RADIUS: usize = 3;
pub const WILDLIFE: usize = 4;
pub const WILDLIFE_RADIUS: usize = 5;
/// Mask vignette (owner 12-11, dll/src/mask_vignette*.rs): only in first person with a mask on; off by default.
pub const MASK_VIGNETTE: usize = 6;
pub const MASK_VIGNETTE_STRENGTH: usize = 7;
pub const MASK_VIGNETTE_MESH: usize = 8;
/// Opt-out for the Fur tab on the left rail; on by default.
pub const SHOW_FUR_TAB: usize = 9;
pub const COUNT: usize = 10;

const PERCENT: Kind = Kind::Range { min: 0.0, max: 100.0, step: 10.0, unit: "%" };

pub const DEFS: [Def; COUNT] = [
    Def { key: "furry_hostility_npc", label: "NPC aggro", help: "People who see you in fur react; some pick a fight", kind: Kind::Toggle, default: 0.0 },
    Def { key: "furry_hostility_npc_radius_m", label: "NPC radius", help: "How far people notice the fur (line of sight)", kind: RADIUS, default: 20.0 },
    Def { key: "furry_hostility_police", label: "Law enforcement aggro", help: "Police who see you in fur harass you; one star", kind: Kind::Toggle, default: 0.0 },
    Def { key: "furry_hostility_police_radius_m", label: "Law enforcement radius", help: "How far police notice the fur (line of sight)", kind: RADIUS, default: 30.0 },
    Def { key: "furry_aggro", label: "Wildlife aggro", help: "Predators that see you in fur attack", kind: Kind::Toggle, default: 0.0 },
    Def { key: "furry_aggro_radius_m", label: "Wildlife radius", help: "How far predators notice the fur (line of sight)", kind: RADIUS, default: 15.0 },
    Def { key: "mask_vignette", label: "Mask vignette", help: "In first person, a mask or mascot head narrows the view", kind: Kind::Toggle, default: 0.0 },
    Def { key: "mask_vignette_strength", label: "Mask vignette strength", help: "How dark the mask's edge is", kind: PERCENT, default: 60.0 },
    Def { key: "mask_vignette_mesh", label: "Mask eye mesh", help: "The fabric screen in a mascot head's eye openings", kind: PERCENT, default: 50.0 },
    Def { key: "show_fur_tab", label: "Show Fur tab", help: "Show the Fur tab on the left rail (turn off to hide furry and mascot items)", kind: Kind::Toggle, default: 1.0 },
];

pub const FILE: &str = "villain-wear-settings.txt";

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Values(pub [f32; COUNT]);

impl Default for Values {
    fn default() -> Self {
        let mut v = [0.0; COUNT];
        for (i, d) in DEFS.iter().enumerate() {
            v[i] = d.default;
        }
        Values(v)
    }
}

/// `v` made valid for `d`: a toggle is 0 or 1, a range is kept within its bounds (not snapped: a config value of 17
/// stays 17; the menu's steps snap).
pub fn clamp(d: &Def, v: f32) -> f32 {
    match d.kind {
        Kind::Toggle => {
            if v != 0.0 && v.is_finite() {
                1.0
            } else {
                0.0
            }
        }
        Kind::Range { min, max, .. } => {
            if v.is_finite() {
                v.clamp(min, max)
            } else {
                d.default
            }
        }
    }
}

impl Values {
    pub fn on(&self, i: usize) -> bool {
        self.0[i] != 0.0
    }

    pub fn get(&self, i: usize) -> f32 {
        self.0[i]
    }

    pub fn set(&mut self, i: usize, v: f32) {
        self.0[i] = clamp(&DEFS[i], v);
    }

    /// The menu's step: a toggle flips (any `d`), a range moves by `d` steps from the nearest step, kept in bounds.
    pub fn step(&mut self, i: usize, d: i32) {
        match DEFS[i].kind {
            Kind::Toggle => self.0[i] = if self.on(i) { 0.0 } else { 1.0 },
            Kind::Range { min, max, step, .. } => {
                let k = (self.0[i] / step).round() + d as f32;
                self.0[i] = (k * step).clamp(min, max);
            }
        }
    }

    /// Reads the keys of `DEFS` from `text` (render config or settings file) over the current values. `#` starts a
    /// comment. Toggles take on|off (also true|false, 1|0); ranges a number (kept within bounds, with a warning).
    /// Returns warnings; a refused value keeps what was there.
    pub fn read(&mut self, text: &str) -> Vec<String> {
        let mut w = Vec::new();
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            let Some((k, v)) = line.split_once('=') else { continue };
            let (k, v) = (k.trim().to_ascii_lowercase(), v.trim().to_ascii_lowercase());
            let Some(i) = DEFS.iter().position(|d| d.key == k) else { continue };
            let d = &DEFS[i];
            match d.kind {
                Kind::Toggle => match v.as_str() {
                    "on" | "true" | "1" => self.0[i] = 1.0,
                    "off" | "false" | "0" => self.0[i] = 0.0,
                    _ => w.push(format!("{k} = {v}: on or off; kept {}", if self.on(i) { "on" } else { "off" })),
                },
                Kind::Range { min, max, .. } => match v.parse::<f32>() {
                    Ok(x) if x.is_finite() => {
                        let c = clamp(d, x);
                        if c != x {
                            w.push(format!("{k} = {v}: kept to {c} ({min}..{max})"));
                        }
                        self.0[i] = c;
                    }
                    _ => w.push(format!("{k} = {v}: not a number; kept {}", self.0[i])),
                },
            }
        }
        w
    }

    /// The settings file's text (every option, one `key = value` line each).
    pub fn to_text(&self) -> String {
        let mut s = String::from("# Villain Wear settings, written by the menu's Settings page. key = value; these override villain-wear-render.txt.\n");
        for (i, d) in DEFS.iter().enumerate() {
            match d.kind {
                Kind::Toggle => s.push_str(&format!("{} = {}\n", d.key, if self.on(i) { "on" } else { "off" })),
                Kind::Range { .. } => s.push_str(&format!("{} = {}\n", d.key, self.0[i])),
            }
        }
        s
    }

    /// Defaults, then the render config, then the settings file. Warnings are prefixed with the source.
    pub fn load(render_cfg: &str, settings_file: Option<&str>) -> (Values, Vec<String>) {
        let mut v = Values::default();
        let mut w: Vec<String> = v.read(render_cfg).into_iter().map(|x| format!("render config: {x}")).collect();
        if let Some(t) = settings_file {
            w.extend(v.read(t).into_iter().map(|x| format!("{FILE}: {x}")));
        }
        (v, w)
    }
}

/// The value as the page shows it: "On" / "Off", or "20 m".
pub fn shown(i: usize, v: f32) -> String {
    match DEFS[i].kind {
        Kind::Toggle => if v != 0.0 { "On" } else { "Off" }.into(),
        Kind::Range { unit, .. } => format!("{} {unit}", v.round() as i64),
    }
}

// ---- shared state (DLL host installs, menu changes, DLL reads)

#[derive(Debug, Default)]
pub struct Shared {
    pub vals: Values,
    /// Bumped on every change from the menu.
    pub version: u64,
    /// The host installed the loaded values (until then the page shows the defaults and changes still count).
    pub installed: bool,
}

static SHARED: LazyLock<Mutex<Shared>> = LazyLock::new(|| Mutex::new(Shared::default()));

pub fn lock() -> MutexGuard<'static, Shared> {
    SHARED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Host, once at load: the values read from the render config and the settings file.
pub fn install(v: Values) {
    let mut s = lock();
    s.vals = v;
    s.installed = true;
}

/// The current values and their version.
pub fn snapshot() -> (Values, u64) {
    let s = lock();
    (s.vals, s.version)
}

/// Menu: step option `i` (toggle flips; range by `d` steps). Returns the new version.
pub fn ui_step(i: usize, d: i32) -> u64 {
    let mut s = lock();
    let before = s.vals.0[i];
    s.vals.step(i, d);
    if s.vals.0[i] != before {
        s.version += 1;
    }
    s.version
}

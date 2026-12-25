//! Skin tone, the pure part: the controls, the named presets, the per-character file and the state the Body tab and the
//! title side share. The title side (our preset records, the sorter hook, the rebuild) is `skin_tone.rs` in the DLL.
//!
//! Ported from Modmee skin.inc (KLVS, Z-ROX), GPL-3.0-or-later (Modmee Character Editor 0.38.1): a tone (-100 lighter
//! to 100 darker, the title's melanin shift), a warmth, and three per-zone amounts on top ("Skin match": head, upper body, lower body) for a head and a body that do not share a skin.

#[derive(Clone, Copy, Debug)]
pub struct SkCtl {
    pub key: &'static str,
    pub label: &'static str,
    pub lo: f32,
    pub hi: f32,
    pub def: f32,
}

/// Index 0 tone, 1 warmth, 2..=4 the head, upper body and lower body amounts.
pub const SK_CTLS: [SkCtl; 5] = [
    SkCtl { key: "tone", label: "Skin tone", lo: -100.0, hi: 100.0, def: 0.0 },
    SkCtl { key: "warmth", label: "Warmth", lo: -100.0, hi: 100.0, def: 0.0 },
    SkCtl { key: "head", label: "Head match", lo: -100.0, hi: 100.0, def: 0.0 },
    SkCtl { key: "upper", label: "Upper body match", lo: -100.0, hi: 100.0, def: 0.0 },
    SkCtl { key: "lower", label: "Lower body match", lo: -100.0, hi: 100.0, def: 0.0 },
];

/// A named swatch: its tone and warmth and the colour the chip is drawn with.
#[derive(Clone, Copy, Debug)]
pub struct Preset {
    pub name: &'static str,
    pub tone: i32,
    pub warmth: i32,
    pub rgb: [u8; 3],
}

pub const PRESETS: [Preset; 10] = [
    Preset { name: "Porcelain", tone: -60, warmth: -10, rgb: [0xf3, 0xdc, 0xd2] },
    Preset { name: "Fair", tone: -42, warmth: 0, rgb: [0xec, 0xc9, 0xb4] },
    Preset { name: "Light", tone: -25, warmth: 5, rgb: [0xe0, 0xb5, 0x96] },
    Preset { name: "Beige", tone: -8, warmth: 10, rgb: [0xd4, 0xa2, 0x7e] },
    Preset { name: "Golden", tone: 10, warmth: 30, rgb: [0xc9, 0x93, 0x62] },
    Preset { name: "Olive", tone: 25, warmth: 10, rgb: [0xb0, 0x85, 0x5c] },
    Preset { name: "Tan", tone: 40, warmth: 30, rgb: [0xa1, 0x70, 0x47] },
    Preset { name: "Bronze", tone: 55, warmth: 35, rgb: [0x84, 0x59, 0x37] },
    // owner 12-17: tone 70 + warmth 15 renders darker than tone 85 + warmth 0, so these two were the wrong way round
    Preset { name: "Brown", tone: 85, warmth: 0, rgb: [0x66, 0x42, 0x2d] },
    Preset { name: "Ebony", tone: 70, warmth: 15, rgb: [0x45, 0x2c, 0x20] },
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Values(pub [f32; 5]);

impl Default for Values {
    fn default() -> Values {
        Values(std::array::from_fn(|i| SK_CTLS[i].def))
    }
}

impl Values {
    pub fn tone(&self) -> i32 {
        self.0[0].round() as i32
    }
    pub fn warmth(&self) -> i32 {
        self.0[1].round() as i32
    }
    /// The three zone amounts, head first.
    pub fn zones(&self) -> [i32; 3] {
        [self.0[2].round() as i32, self.0[3].round() as i32, self.0[4].round() as i32]
    }
    /// Nothing asked for: the title's own skin.
    pub fn is_default(&self) -> bool {
        *self == Values::default()
    }
    pub fn set(&mut self, i: usize, v: f32) -> bool {
        let Some(c) = SK_CTLS.get(i) else { return false };
        if !v.is_finite() {
            return false;
        }
        let v = v.clamp(c.lo, c.hi).round();
        let changed = self.0[i] != v;
        self.0[i] = v;
        changed
    }
    /// A named swatch: tone and warmth, the zone amounts stay.
    pub fn set_preset(&mut self, p: usize) -> bool {
        let Some(p) = PRESETS.get(p) else { return false };
        let a = self.set(0, p.tone as f32);
        let b = self.set(1, p.warmth as f32);
        a || b
    }
    /// The swatch the tone and warmth equal, if one.
    pub fn preset_index(&self) -> Option<usize> {
        PRESETS.iter().position(|p| p.tone == self.tone() && p.warmth == self.warmth())
    }
}

pub fn file_name(model: u64) -> String {
    format!("villain-wear-skin-{model:016x}.txt")
}

/// `skin <key> <value>` lines.
pub fn to_text(v: &Values) -> String {
    let mut s = String::from("# Villain Wear skin tone (method: Modmee, KLVS and Z-ROX)\n");
    for (i, c) in SK_CTLS.iter().enumerate() {
        s.push_str(&format!("skin {} {}\n", c.key, v.0[i] as i32));
    }
    s
}

/// The values of a file and how many lines were refused.
pub fn from_text(text: &str) -> (Values, usize) {
    let mut v = Values::default();
    let mut bad = 0;
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let p: Vec<&str> = line.split_whitespace().collect();
        let ok = match p.as_slice() {
            ["skin", k, x] => match (SK_CTLS.iter().position(|c| c.key == *k), x.parse::<f32>()) {
                (Some(i), Ok(x)) if x.is_finite() => {
                    v.set(i, x);
                    true
                }
                _ => false,
            },
            _ => false,
        };
        bad += usize::from(!ok);
    }
    (v, bad)
}

/// Parses `skin_tone = on|off` (default on).
pub fn parse_config(text: &str) -> bool {
    let mut on = true;
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("");
        if let Some((k, v)) = line.split_once('=') {
            if k.trim().eq_ignore_ascii_case("skin_tone") {
                on = !matches!(v.trim().to_ascii_lowercase().as_str(), "off" | "0" | "no" | "false");
            }
        }
    }
    on
}

pub struct SkinShared {
    pub enabled: bool,
    /// The title side found its routines and a character is in the editor.
    pub ready: bool,
    pub values: Values,
    pub rev: u64,
    pub loaded_rev: u64,
}

static SKIN: std::sync::Mutex<SkinShared> =
    std::sync::Mutex::new(SkinShared { enabled: false, ready: false, values: Values([0.0; 5]), rev: 0, loaded_rev: 0 });

pub fn lock() -> std::sync::MutexGuard<'static, SkinShared> {
    SKIN.lock().unwrap_or_else(|e| e.into_inner())
}

/// UI: a slider moved.
pub fn ui_set(i: usize, v: f32) -> bool {
    let mut g = lock();
    if !g.enabled {
        return false;
    }
    let ok = g.values.set(i, v);
    if ok {
        g.rev += 1;
    }
    ok
}

/// UI: a swatch picked.
pub fn ui_preset(p: usize) -> bool {
    let mut g = lock();
    if !g.enabled {
        return false;
    }
    let ok = g.values.set_preset(p);
    if ok {
        g.rev += 1;
    }
    ok
}

/// UI: back to the title's own skin.
pub fn ui_reset() -> bool {
    let mut g = lock();
    if !g.enabled || g.values.is_default() {
        return false;
    }
    g.values = Values::default();
    g.rev += 1;
    true
}

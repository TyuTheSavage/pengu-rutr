//! The Colour Filter: natural-light colour correction of the scene that takes the title's warm yellow-green tint out.
//!
//! Applied to the bottom plane (the world image) only, as the composer draws it onto the screen, or onto the linear
//! grid before that is encoded for an HDR10 output. The HUD is drawn over it and stays as the title made it. The values
//! are baked into the shaders as constants; whether the corrected pipelines are used is [`enabled`], switched live from
//! the menu.
//!
//! Per pixel, in linear light: a luminance-keeping white balance that fades out toward white, then saturation and
//! vibrance (muted colours lifted more than vivid ones). Then, on the sRGB-encoded value, a contrast S-curve that keeps
//! black, middle grey and white in place.
//!
//! An HDR10 picture is corrected as Rec. 709 light relative to the UI white (`display.hdr_ui_white`), so what lies
//! between black and that white comes out as it does on an SDR output. A colour with a channel brighter than the white
//! is corrected as the colour scaled down to it and then scaled back: it keeps its brightness and the same tint is
//! taken out of it.
//!
//! The values come from `colour.toml` beside `config.toml` (`key = number` lines, `#` comments) and default to
//! [`Asked::DEFAULT`] when it is missing.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// Rec. 709 luminance weights.
const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];
/// Stops a channel moves per unit of `temperature` (red, green, blue).
const WARMTH: [f32; 3] = [-0.396, 0.0, 0.465];
/// Stops green moves per unit of `tint`.
const TINT: f32 = -0.4;
/// Encoded luminance where the white balance starts to fade, and over how much it fades.
const FADE_FROM: f32 = 0.6;
const FADE_OVER: f32 = 0.4;
const FADE_GAMMA: f32 = 1.0 / 2.2;
/// Keeps the saturation measure finite for black.
const TINY: f32 = 1.0e-6;

pub(super) static ENABLED: AtomicBool = AtomicBool::new(false);

/// Whether the scene is drawn corrected.
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Switches the correction; takes effect from the next composed frame.
pub fn set(enabled: bool) {
    ENABLED.store(enabled, Ordering::Relaxed);
}

/// The settings, as `colour.toml` asks for them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Asked {
    pub temperature: f32,
    pub tint: f32,
    pub saturation: f32,
    pub vibrance: f32,
    pub contrast: f32,
    pub highlights: f32,
}

impl Asked {
    /// Chosen from the measured asphalt, road paint and sky of a gameplay recording.
    pub const DEFAULT: Self = Self {
        temperature: 1.0,
        tint: 0.0,
        saturation: 1.0,
        vibrance: 0.35,
        contrast: 1.12,
        highlights: 0.7,
    };

    /// Every key with the range it accepts.
    const KEYS: [(&'static str, f32, f32); 6] = [
        ("temperature", -2.0, 2.0),
        ("tint", -1.0, 1.0),
        ("saturation", 0.0, 2.0),
        ("vibrance", -1.0, 1.0),
        ("contrast", 0.5, 1.5),
        ("highlights", 0.0, 1.0),
    ];

    fn slot(&mut self, key: &str) -> Option<&mut f32> {
        Some(match key {
            "temperature" => &mut self.temperature,
            "tint" => &mut self.tint,
            "saturation" => &mut self.saturation,
            "vibrance" => &mut self.vibrance,
            "contrast" => &mut self.contrast,
            "highlights" => &mut self.highlights,
            _ => return None,
        })
    }

    /// `text` over the defaults; refused with the reason for an unknown key, a bad number or one out of range.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut asked = Self::DEFAULT;
        for (n, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let (key, value) = line
                .split_once('=')
                .ok_or_else(|| format!("line {}: `{line}` is not `key = number`", n + 1))?;
            let key = key.trim();
            let value: f32 = value
                .trim()
                .parse()
                .map_err(|_| format!("line {}: `{}` is not a number", n + 1, value.trim()))?;
            let (_, low, high) = Self::KEYS
                .iter()
                .find(|(name, ..)| *name == key)
                .ok_or_else(|| format!("line {}: unknown key `{key}`", n + 1))?;
            if !(*low..=*high).contains(&value) {
                return Err(format!("line {}: {key} = {value} is outside {low} to {high}", n + 1));
            }
            *asked.slot(key).expect("every key in KEYS has a slot") = value;
        }
        Ok(asked)
    }
}

/// The correction, ready to emit or apply.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grade {
    /// White-balance gains with luminance 1.
    gains: [f32; 3],
    highlights: f32,
    saturation: f32,
    vibrance: f32,
    contrast: f32,
}

impl Grade {
    /// None when the settings change nothing.
    pub fn new(asked: Asked) -> Option<Self> {
        let stops = [0, 1, 2].map(|k| {
            asked.temperature * WARMTH[k] + if k == 1 { asked.tint * TINT } else { 0.0 }
        });
        let raw = stops.map(f32::exp2);
        let luma: f32 = (0..3).map(|k| raw[k] * LUMA[k]).sum();
        let gains = raw.map(|g| g / luma);
        let grade = Self {
            gains,
            highlights: asked.highlights,
            saturation: asked.saturation,
            vibrance: asked.vibrance,
            contrast: asked.contrast,
        };
        let neutral = gains.iter().all(|g| (g - 1.0).abs() < 1.0e-6)
            && asked.saturation == 1.0
            && asked.vibrance == 0.0
            && asked.contrast == 1.0;
        (!neutral).then_some(grade)
    }

    /// The correction `colour.toml` asks for, read once: the defaults when the file is missing or refused.
    pub fn asked() -> Option<Self> {
        static ASKED: OnceLock<Option<Grade>> = OnceLock::new();
        *ASKED.get_or_init(|| {
            // Tests see the defaults, whatever the user's file says.
            if cfg!(test) {
                return Self::new(Asked::DEFAULT);
            }
            let path = pengvin_core::paths::config_home().join("colour.toml");
            let asked = match std::fs::read_to_string(&path) {
                Ok(text) => Asked::parse(&text).unwrap_or_else(|refused| {
                    tracing::warn!("colour correction: {} refused ({refused}); using the defaults", path.display());
                    Asked::DEFAULT
                }),
                Err(_) => Asked::DEFAULT,
            };
            tracing::debug!(?asked, "colour filter parameters");
            Self::new(asked)
        })
    }

    /// The correction on the CPU, sRGB-encoded in and out: the reference the shaders are checked against.
    pub fn apply(&self, encoded: [f32; 3]) -> [f32; 3] {
        let linear = encoded.map(decode);
        let graded = self.linear(linear);
        graded.map(|v| self.curve(encode(v)))
    }

    /// The correction of an HDR10 picture on the CPU, in linear Rec. 709 light relative to the UI white: the reference
    /// the HDR shaders are checked against. Light up to that white comes out as [`apply`](Self::apply) makes it; past
    /// it, the colour is corrected scaled down to its brightest channel and scaled back.
    pub fn apply_light(&self, light: [f32; 3]) -> [f32; 3] {
        let light = light.map(|v| v.max(0.0));
        let scale = light.into_iter().fold(1.0, f32::max);
        self.linear(light.map(|v| v / scale)).map(|v| decode(self.curve(encode(v))) * scale)
    }

    fn linear(&self, c: [f32; 3]) -> [f32; 3] {
        let luma = |c: [f32; 3]| (0..3).map(|k| c[k] * LUMA[k]).sum::<f32>();
        let l = luma(c).max(0.0);
        let fade = ((l.powf(FADE_GAMMA) - FADE_FROM) / FADE_OVER).clamp(0.0, 1.0);
        let kept = 1.0 - self.highlights * fade;
        let c = [0, 1, 2].map(|k| c[k] * (1.0 + (self.gains[k] - 1.0) * kept));
        let l = luma(c);
        let (max, min) = (c[0].max(c[1]).max(c[2]), c[0].min(c[1]).min(c[2]));
        let s = (max - min) / max.max(TINY);
        let factor = self.saturation * (1.0 + self.vibrance * (1.0 - s));
        c.map(|v| (l + (v - l) * factor).clamp(0.0, 1.0))
    }

    fn curve(&self, e: f32) -> f32 {
        let e = e.clamp(0.0, 1.0);
        let a = e.powf(self.contrast);
        let b = (1.0 - e).powf(self.contrast);
        a / (a + b)
    }

    pub(super) fn constants(self) -> [u32; 7] {
        let [r, g, b] = self.gains;
        [r, g, b, self.highlights, self.saturation, self.vibrance, self.contrast].map(f32::to_bits)
    }
}

fn decode(e: f32) -> f32 {
    let e = e.clamp(0.0, 1.0);
    if e > 0.040_45 { ((e + 0.055) / 1.055).powf(2.4) } else { e / 12.92 }
}

fn encode(l: f32) -> f32 {
    if l > 0.003_130_8 { 1.055 * l.powf(1.0 / 2.4) - 0.055 } else { l * 12.92 }
}

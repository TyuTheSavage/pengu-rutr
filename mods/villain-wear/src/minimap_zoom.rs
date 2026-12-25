//! Minimap zoom override: holds the radar zoomed out via `HUD::SET_RADAR_ZOOM_TO_DISTANCE`
//! (`0xF55FE44ED5868091`, `void(float)`, verified in `natives.1.0.2.1.json` RVA `0x044C27D0`).
//!
//! Config in `villain-wear-render.txt`:
//!   `minimap_zoom = on` (default 250 m), `minimap_zoom = off`, or `minimap_zoom = <meters>` (50..=1500).

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use crate::probe_logic::config_value;
use crate::vise_link::invoke;

pub const KEY: &str = "minimap_zoom";
pub const DEFAULT_DIST: f32 = 250.0;
const MIN_DIST: f32 = 50.0;
const MAX_DIST: f32 = 1500.0;
const HOLD_MS: u64 = 500;

/// `HUD::SET_RADAR_ZOOM_TO_DISTANCE(float dist)`
const SET_RADAR_ZOOM_TO_DISTANCE: u64 = 0xF55FE44ED5868091;

/// Target zoom distance bits (`0` = disabled).
static DIST_BITS: AtomicU32 = AtomicU32::new(DEFAULT_DIST.to_bits());
static NEXT_MS: AtomicU64 = AtomicU64::new(0);

/// Parses `minimap_zoom = off | on | <meters>`. Returns `Some(dist)` when enabled, `None` when off.
pub fn parse_config(text: &str) -> (Option<f32>, Option<String>) {
    match config_value(text, KEY).map(|v| v.trim().to_ascii_lowercase()) {
        None => (Some(DEFAULT_DIST), None),
        Some(v) if v.is_empty() || v == "on" || v == "true" || v == "yes" => (Some(DEFAULT_DIST), None),
        Some(v) if v == "off" || v == "false" || v == "0" || v == "no" => (None, None),
        Some(v) => match v.parse::<f32>() {
            Ok(f) if f.is_finite() && (MIN_DIST..=MAX_DIST).contains(&f) => (Some(f), None),
            _ => (
                Some(DEFAULT_DIST),
                Some(format!("{KEY} = {v}: not off|on|{MIN_DIST:.0}..{MAX_DIST:.0}; using {DEFAULT_DIST:.0}")),
            ),
        },
    }
}

pub fn configure(cfg_text: &str) {
    let (dist, warn) = parse_config(cfg_text);
    if let Some(w) = warn {
        crate::log(&format!("minimap_zoom: {w}"));
    }
    DIST_BITS.store(dist.map_or(0, f32::to_bits), Relaxed);
    match dist {
        Some(d) => crate::log(&format!("minimap_zoom: on ({d:.0} m)")),
        None => crate::log("minimap_zoom: off"),
    }
}

pub fn tick() {
    let bits = DIST_BITS.load(Relaxed);
    if bits == 0 {
        return;
    }
    let now = crate::preview_copy::now_ms();
    if now < NEXT_MS.load(Relaxed) {
        return;
    }
    NEXT_MS.store(now + HOLD_MS, Relaxed);
    let _ = crate::guard::guarded(|| invoke(SET_RADAR_ZOOM_TO_DISTANCE, &[u64::from(bits)]));
}

//! Pure logic of the world freeze (findings/CV-world-freeze.md); the title side is `world_freeze.rs`. Std only,
//! host-tested by `card-capture-pure/` (`cargo +1.98.1 test --offline`).
//!
//! * `Config`: `world_freeze = off|capture|menu` (default off, owner 12-11 run 37: the menu freeze stuck after close and stopped animations; "turn off time freeze entirely for now"; Modmee freezes only the preview ped), `world_freeze_time_scale` (default 0.05, kept in
//!   0.05..=1.0: VISE luau-cookbook.md "Critical GTA VI 1.0.2.1 Pitfalls": SET_TIME_SCALE(0.0) triggers
//!   g_TimeScaleLocked, never pass 0.0), `hold_exposure = on|off` (default off, UNVERIFIED).
//! * `wanted`: whether the world is held now.
//! * `restore_scale`: the time scale to put back.
//! * `joaat`: the timecycle variable names' hash (VISE `vise.joaat`, case-insensitive Jenkins one-at-a-time).

use crate::furry_aggro_logic::{config_pairs, on_off};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    /// While the card capture is actively capturing.
    Capture,
    /// The whole time the menu is open (and while capturing).
    Menu,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub mode: Mode,
    pub time_scale: f32,
    pub hold_exposure: bool,
}

pub const MIN_SCALE: f32 = 0.05;
pub const DEFAULT_SCALE: f32 = 0.05;

impl Default for Config {
    fn default() -> Config {
        Config { mode: Mode::Off, time_scale: DEFAULT_SCALE, hold_exposure: false }
    }
}

fn value<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    config_pairs(text).filter(|(k, _)| k == key).last().map(|(_, v)| v)
}

impl Config {
    /// Reads the three keys from villain-wear-render.txt. Returns warnings.
    pub fn parse(text: &str) -> (Config, Vec<String>) {
        let mut c = Config::default();
        let mut w = Vec::new();
        if let Some(v) = value(text, "world_freeze") {
            match v.to_ascii_lowercase().as_str() {
                "off" => c.mode = Mode::Off,
                "capture" => c.mode = Mode::Capture,
                "menu" => c.mode = Mode::Menu,
                _ => w.push(format!("world_freeze = {v:?}: off, capture or menu; off used")),
            }
        }
        if let Some(v) = value(text, "world_freeze_time_scale") {
            match v.parse::<f32>() {
                Ok(s) if s.is_finite() && (MIN_SCALE..=1.0).contains(&s) => c.time_scale = s,
                Ok(s) if s.is_finite() && (0.0..=1.0).contains(&s) => {
                    w.push(format!("world_freeze_time_scale = {v}: below {MIN_SCALE} locks the title's time scale (VISE); {MIN_SCALE} used"));
                    c.time_scale = MIN_SCALE;
                }
                _ => w.push(format!("world_freeze_time_scale = {v:?}: {MIN_SCALE} to 1.0; {DEFAULT_SCALE} used")),
            }
        }
        if let Some(v) = value(text, "hold_exposure") {
            on_off("hold_exposure", v, &mut c.hold_exposure, &mut w);
        }
        (c, w)
    }
}

/// Whether the world is held now. `capturing`: the card capture runs (menu open, owner idle, something to capture).
/// `anim`: an animation preview is selected on the copy. In `menu` mode the hold is let go while one is (the slowed
/// time scale would play it at 5% speed) unless the capture runs.
pub fn wanted(mode: Mode, menu_open: bool, capturing: bool, anim: bool) -> bool {
    match mode {
        Mode::Off => false,
        Mode::Capture => menu_open && capturing,
        Mode::Menu => menu_open && (capturing || !anim),
    }
}

/// The time scale held while the world is held: the configured one, or the capture's slow scale for a view that needs
/// it (`card_capture_logic::needs_slow`), whichever is lower (never below `MIN_SCALE`).
pub fn held_scale(cfg: f32, slow: Option<f32>) -> f32 {
    slow.map_or(cfg, |s| s.min(cfg)).max(MIN_SCALE)
}

/// The time scale to put back: always 1.0 (normal speed). The `_GET_SCRIPT_TIME_SCALE` read is logged only: owner run 37
/// (12-11) read 0.10 at the first menu open before anything had slowed the title, and putting that back left the world at
/// 10 % speed after the menu closed (player could not move). The read does not reliably give the title's own scale.
pub fn restore_scale(_saved: Option<f32>) -> f32 {
    1.0
}

/// Case-insensitive ASCII Jenkins one-at-a-time (VISE natives-abi-1.1.md: `joaat("player") == 0x6F0783F5`).
pub fn joaat(s: &str) -> u32 {
    let mut h: u32 = 0;
    for b in s.bytes() {
        h = h.wrapping_add(u32::from(b.to_ascii_lowercase()));
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

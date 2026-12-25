//! Shared UI <-> game state for live custom Grillz RGB recoloring.
//!
//! Villain Wear — Copyright (c) 2026 Villain (Villain-GH), GPL-3.0-or-later.

use std::sync::{Mutex, MutexGuard};

/// Metallic & gem grillz presets (`(label, [r, g, b])`).
pub const PRESETS: [(&str, [u8; 3]); 10] = [
    ("Gold", [0xFF, 0xD7, 0x00]),
    ("Silver", [0xE2, 0xE6, 0xEC]),
    ("Rose Gold", [0xE8, 0xA2, 0x98]),
    ("Diamond", [0xF4, 0xFA, 0xFF]),
    ("Ice Blue", [0x68, 0xC8, 0xFF]),
    ("Emerald", [0x26, 0xC8, 0x6E]),
    ("Ruby", [0xD8, 0x24, 0x3C]),
    ("Hot Pink", [0xFF, 0x4C, 0xB4]),
    ("Amethyst", [0x9C, 0x4E, 0xFF]),
    ("Obsidian", [0x22, 0x22, 0x28]),
];

#[derive(Clone, Debug)]
pub struct GrillzColorState {
    pub enabled: bool,
    pub rgb: Option<[u8; 3]>,
    pub dirty: bool,
}

impl GrillzColorState {
    const fn new() -> Self {
        Self { enabled: false, rgb: None, dirty: false }
    }
}

static STATE: Mutex<GrillzColorState> = Mutex::new(GrillzColorState::new());

pub fn lock() -> MutexGuard<'static, GrillzColorState> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn set_enabled(on: bool, initial_rgb: Option<[u8; 3]>) {
    let mut s = lock();
    s.enabled = on;
    if s.rgb.is_none() {
        s.rgb = initial_rgb;
    }
}

pub fn ui_set_rgb(rgb: [u8; 3]) {
    let mut s = lock();
    s.rgb = Some(rgb);
    s.dirty = true;
}

pub fn ui_reset() {
    let mut s = lock();
    s.rgb = None;
    s.dirty = true;
}

/// Polled by `grillz::tick()` on the title's thread. Returns `Some(new_rgb)` when UI changed color.
pub fn take_dirty() -> Option<Option<[u8; 3]>> {
    let mut s = lock();
    if !s.dirty {
        return None;
    }
    s.dirty = false;
    Some(s.rgb)
}

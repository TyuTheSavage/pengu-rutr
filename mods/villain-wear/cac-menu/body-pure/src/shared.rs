//! State shared by the UI (overlay thread) and the DLL tick (game script thread). One process, one copy: both crates
//! link this one. The UI writes choices; the DLL reads them, applies them, and publishes what it found (own values,
//! availability, controls let go).

use std::sync::{Mutex, MutexGuard};

use crate::{set_position, set_size, Overrides};

pub struct Shared {
    /// The feature is on (config) and every game Site matched. False: the UI keeps its locked rows.
    pub enabled: bool,
    /// Why not enabled / not ready, for the UI banner and the log.
    pub reason: String,
    /// A target ped stands and its store was found: the sliders work.
    pub ready: bool,
    /// The character the choices belong to (model key), 0 = none yet.
    pub model: u64,
    /// The character's own DOF values (read from the target before any write of ours).
    pub base: Vec<(u32, f32)>,
    pub own_size: Option<f32>,
    pub ov: Overrides,
    /// Bumped by every UI change; the DLL compares to know the file needs saving and the hold needs a retry.
    pub rev: u64,
    /// DOF ids moved by the UI since the DLL looked (the DLL resets their hold, "retry").
    pub moved: Vec<u32>,
    /// Controls the hold let go (published by the DLL).
    pub let_go: Vec<u32>,
    /// The choices changed from outside the UI (a file loaded): the UI redraws.
    pub loaded_rev: u64,
}

static SHARED: Mutex<Shared> = Mutex::new(Shared {
    enabled: false,
    reason: String::new(),
    ready: false,
    model: 0,
    base: Vec::new(),
    own_size: None,
    ov: Overrides::new(),
    rev: 0,
    moved: Vec::new(),
    let_go: Vec::new(),
    loaded_rev: 0,
});

/// Locks the state (a poisoned lock is taken over: the data is plain values).
pub fn lock() -> MutexGuard<'static, Shared> {
    SHARED.lock().unwrap_or_else(|e| e.into_inner())
}

/// For the UI: sliders are live.
pub fn available() -> bool {
    let s = lock();
    s.enabled && s.ready
}

/// UI: moves slider `idx` of `crate::SLIDERS` to `pos` (delta from the character's own value).
pub fn ui_set_slider(idx: usize, pos: f32) -> bool {
    let Some(sl) = crate::SLIDERS.get(idx) else { return false };
    let mut g = lock();
    if !(g.enabled && g.ready) {
        return false;
    }
    let base: Vec<(u32, f32)> = g.base.clone();
    let b = move |id: u32| base.iter().find(|(i, _)| *i == id).map_or(0.0, |(_, v)| *v);
    let ok = set_position(sl.kind, &b, &mut g.ov, pos);
    if ok {
        g.rev += 1;
        let ids = sl.kind.ids();
        g.moved.extend(ids);
    }
    ok
}

/// UI: whole-body size (`None` = the character's own).
pub fn ui_set_size(v: Option<f32>) -> bool {
    let mut g = lock();
    if !(g.enabled && g.ready) {
        return false;
    }
    let own = g.own_size;
    let ok = set_size(&mut g.ov, v, own);
    if ok {
        g.rev += 1;
    }
    ok
}

/// UI: every slider and the size back to the character's own.
pub fn ui_reset_all() {
    let mut g = lock();
    if !(g.enabled && g.ready) {
        return;
    }
    let ids: Vec<u32> = g.ov.ctl.iter().map(|(i, _)| *i).collect();
    g.ov = Overrides::new();
    g.moved.extend(ids);
    g.rev += 1;
}

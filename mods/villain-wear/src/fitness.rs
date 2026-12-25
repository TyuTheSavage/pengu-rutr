//! Native game physique attributes (Weight = 14, Muscle = 29; Kerosene 0.12.0 `training_data.cpp`) and fitness
//! metaped slot (`0x1e047664`, Modmee 0.31.20 `story_body.inc`) preservation.
//!
//! Reads the edited lead's Weight and Muscle ranks via the title's character-attribute natives, previews changes on
//! the preview copy ped (when open), and commits to the lead's character + live player ped on Wear (`wear_save`).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::Mutex;

use cac_body_pure::fitness as fit;

const CHAR_LUCIA: u32 = 0xD058_819F;
const CHAR_JASON: u32 = 0x072B_3FF4;

// Verified 1.0.2.1 natives (Kerosene 0.12.0 `training_data.cpp` + `natives.h`).
const N_CHAR_ID: u64 = 0x0CDE_8ACB_5D22_736D;
const N_ATTR_GET: u64 = 0x5BEA_2E0B_9957_1F5A;
const N_ATTR_SET: u64 = 0xC944_1974_E6FA_0BD7;
const N_PED_ATTR_GET: u64 = 0xD6FB_F21F_5B37_1DC1;
const N_PED_ATTR_SET: u64 = 0xA2B8_2B1A_A25E_D1FD;

const LUCIA_MODEL: u64 = 0x6B13_B6B4_3F95_9856;
const JASON_MODEL: u64 = 0xFBF1_DAE4_1545_B75D;
const ATTR_MAX_SANE: i32 = 1000;

static LAST_MODEL: AtomicU64 = AtomicU64::new(0);
static APPLIED_REV: AtomicU64 = AtomicU64::new(0);
static COMMIT_PENDING: AtomicBool = AtomicBool::new(false);
static COMMIT_VALS: Mutex<Option<(usize, [i32; 2], u8)>> = Mutex::new(None);

fn lead_of_model(model: u64) -> Option<usize> {
    match model {
        LUCIA_MODEL => Some(0),
        JASON_MODEL => Some(1),
        _ => None,
    }
}

fn char_hash(lead: usize) -> u32 {
    if lead == 0 { CHAR_LUCIA } else { CHAR_JASON }
}

use crate::nat;

fn char_id(lead: usize) -> Option<i32> {
    let r = nat::call(N_CHAR_ID, &[u64::from(char_hash(lead))])?;
    let id = r[0] as i32;
    (id >= 0).then_some(id)
}

fn get_char_attr(cid: i32, attr: i32) -> Option<i32> {
    let r = nat::call(N_ATTR_GET, &[cid as u64, attr as u64])?;
    let v = r[0] as i32;
    (0..=ATTR_MAX_SANE).contains(&v).then_some(v)
}

fn set_char_attr(cid: i32, attr: i32, rank: i32) {
    if get_char_attr(cid, attr) != Some(rank) {
        let _ = nat::call(N_ATTR_SET, &[cid as u64, attr as u64, rank as u64]);
    }
}

fn set_ped_attr(h: (u64, u64), attr: i32, rank: i32) {
    if (h.0 | h.1) == 0 {
        return;
    }
    let cur = nat::call(N_PED_ATTR_GET, &[h.0, h.1, attr as u64]).map(|r| r[0] as i32);
    if cur != Some(rank) {
        let _ = nat::call(N_PED_ATTR_SET, &[h.0, h.1, attr as u64, rank as u64]);
    }
}

/// Script-thread entry point for `vise_link::FEATURES`.
pub fn tick_script() {
    tick(crate::preview_copy::target(), crate::preview_copy::player());
}

/// Script thread (VISE tick): syncs edited lead's Weight & Muscle with `cac_body_pure::fitness`,
/// previews edits on the preview copy ped, and commits pending `wear_save()` changes.
pub fn tick(copy_h: Option<(u64, u64)>, player_h: Option<(u64, u64)>) {
    // 1. Apply any confirmed Wear commit first (even if menu just closed), deferring while loading/fading/in a cutscene.
    let base = crate::preview_copy::base();
    let defer_commit = base == 0 || crate::body_shape::blocked(base) || crate::vise_link::cutscene_playing();
    if !defer_commit && COMMIT_PENDING.swap(false, AcqRel) {
        if let Some((lead, vals, tries)) = COMMIT_VALS.lock().ok().and_then(|mut g| g.take()) {
            if let Some(cid) = char_id(lead) {
                for (i, ctl) in fit::CTLS.iter().enumerate() {
                    set_char_attr(cid, ctl.attr, vals[i]);
                }
                // Also write to the live player ped if playing this lead (ped reads character attrs only on build).
                let player_model = crate::coll_dress::PLAYER_MODEL.load(Relaxed);
                if lead_of_model(player_model) == Some(lead) {
                    if let Some(ph) = player_h {
                        for (i, ctl) in fit::CTLS.iter().enumerate() {
                            set_ped_attr(ph, ctl.attr, vals[i]);
                        }
                    }
                }
                crate::log(&format!("fitness: saved lead={lead} weight={} muscle={}", vals[0], vals[1]));
            } else if tries < 10 {
                // Transient VISE refusal: keep pending so next tick retries.
                if let Ok(mut c) = COMMIT_VALS.lock() {
                    *c = Some((lead, vals, tries + 1));
                    COMMIT_PENDING.store(true, Release);
                }
            }
        }
    }

    let model = crate::target::status().model;
    if model == 0 {
        return;
    }
    let lead = lead_of_model(model);
    let prev = LAST_MODEL.load(Relaxed);
    if model != prev {
        // Invoke VISE natives BEFORE locking FITNESS so a slow native never stalls the UI thread.
        let fetched = if let Some(l) = lead {
            if let Some(cid) = char_id(l) {
                let w = get_char_attr(cid, fit::ATTR_WEIGHT).unwrap_or(50).clamp(fit::MIN_RANK, fit::MAX_RANK);
                let m = get_char_attr(cid, fit::ATTR_MUSCLE).unwrap_or(50).clamp(fit::MIN_RANK, fit::MAX_RANK);
                Some(Some([w, m]))
            } else {
                Some(None) // transient VISE refusal: retry next tick
            }
        } else {
            None
        };
        let Some(mut g) = fit::try_lock() else { return };
        g.enabled = true;
        g.lead = lead;
        match fetched {
            Some(Some(vals)) => {
                g.values = vals;
                g.own = vals;
                g.ready = true;
                g.loaded_rev = g.rev;
                LAST_MODEL.store(model, Relaxed);
                // Force next tick to sync the (possibly parked) preview copy back to live values after a Just exit.
                APPLIED_REV.store(g.rev.wrapping_sub(1), Relaxed);
            }
            Some(None) => {
                g.ready = false;
            }
            None => {
                LAST_MODEL.store(model, Relaxed);
                g.ready = false;
            }
        }
        return;
    }

    // Preview live edits on the preview copy ped (try_lock so UI contention never blocks script thread).
    let Some((rev, vals, ready)) = fit::try_lock().map(|g| (g.rev, g.values, g.enabled && g.ready && g.lead.is_some())) else {
        return;
    };
    if ready && rev != APPLIED_REV.load(Relaxed) {
        if let Some(ch) = copy_h {
            for (i, ctl) in fit::CTLS.iter().enumerate() {
                set_ped_attr(ch, ctl.attr, vals[i]);
            }
            APPLIED_REV.store(rev, Relaxed);
        }
    }
}

/// UI thread: menu closed without Wear (Just exit, panic, vehicle close) — drop any unsaved Physique edits
/// and force re-sync on next menu open so the parked copy reverts cleanly.
pub fn menu_closed() {
    LAST_MODEL.store(0, Relaxed);
    let mut g = fit::lock();
    if g.rev != g.loaded_rev {
        g.values = g.own;
        g.rev = g.rev.wrapping_add(1);
        g.loaded_rev = g.rev;
    }
    APPLIED_REV.store(g.rev.wrapping_sub(1), Relaxed);
}

/// UI thread (Wear confirmed): queues Weight & Muscle commit for the next script tick and marks `loaded_rev`.
pub fn wear_save() {
    let mut g = fit::lock();
    if !g.enabled || !g.ready || g.rev == g.loaded_rev {
        return;
    }
    let Some(lead) = g.lead else { return };
    let vals = g.values;
    g.own = vals;
    g.loaded_rev = g.rev;
    drop(g);
    if let Ok(mut c) = COMMIT_VALS.lock() {
        *c = Some((lead, vals, 0));
        COMMIT_PENDING.store(true, Release);
    }
}

/// Menu opened: force re-read from the title's live character attributes so a Just exit leaves nothing behind.
pub fn reload_on_open() {
    LAST_MODEL.store(0, Relaxed);
}

/// Preserves the live fitness-slot item (`0x1e047664`, Modmee 0.31.20 `story_body.inc`) in `look` whenever
/// `live_slots` has a single valid fitness-slot piece that `look` would otherwise drop.
pub fn preserve_fitness_slot(live_slots: &[(u32, u32)], look: &mut Vec<u32>) -> Option<u32> {
    let mut found = None;
    for &(item, cat) in live_slots {
        if cat == fit::FITNESS_SLOT && item != 0 {
            if found.is_some() && found != Some(item) {
                return None; // ambiguous
            }
            found = Some(item);
        }
    }
    let shape = found?;
    if !look.contains(&shape) {
        // Strip any stale fitness-slot item already in `look` before pushing the live shape.
        look.retain(|it| !live_slots.iter().any(|&(li, cat)| li == *it && cat == fit::FITNESS_SLOT));
        look.push(shape);
        Some(shape)
    } else {
        None
    }
}

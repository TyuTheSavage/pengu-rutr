//! Furry aggro, live part (config file villain-wear-render.txt; owner rule 12-10; plan findings/CP-furry-predators.md; pure logic and tests:
//! furry_aggro_logic.rs, run in dll/probe-pure). Config `furry_aggro = on|off` (default on since owner 12-11; switched live
//! from the Settings page "Wildlife aggro" with its radius, cac_core::menu_settings). Owner 12-11: a predator reacts
//! only with line of sight to the player (HAS_ENTITY_CLEAR_LOS_TO_ENTITY); the radius is the most distance.
//!
//! While the PLAYER wears any item listed in `villain-wear-furry.tsv` (beside the DLL), predator animals within
//! `furry_aggro_radius_m` (default 15) attack the player. Nothing else changes. On the title's script thread (VISE
//! tick), every 500 ms:
//! 1. guards: feature on, not disabled by a fault, VISE attached, game found, no model change in flight, no loading
//!    screen, a player ped that is human (a player swapped into an animal turns the feature off until swapped back);
//! 2. worn items: the player's metaped worn list (probe_logic read_worn, read-only memory), checked against the list;
//! 3. nearby peds: GET_PED_NEARBY_PEDS writes a pointer to the title's managed array into the first cell (Kerosene
//!    game.cpp scanManaged: count at +0x10, 16-byte refs from qword 5); the array is read with ReadProcessMemory;
//! 4. per ped: exists, is a ped, distance, not a player, not dead (IS_ENTITY_DEAD, never IS_PED_DEAD_OR_DYING: Kerosene
//!    saw it hang the title on every-tick scans), then IS_PED_HUMAN, model, predator test, IS_PED_IN_COMBAT;
//! 5. the machine (furry_aggro_logic::Machine) says which peds to trigger once and which to clear.
//!
//! Attack start (owner change 12-10: once per predator, the title's AI runs it): `furry_aggro_task = charge` (default)
//! TASK_COMBAT_ANIMAL_CHARGE_PED(ped, player, 0, TRUE) as Kerosene animals.cpp calls it; `combat` TASK_COMBAT_PED(ped,
//! player, 0, 0, 0, 0) as Kerosene engine_vicehook.cpp `fight` calls it. Undo: CLEAR_PED_TASKS(ped, FALSE) only on
//! peds we triggered, only if they still exist and are not dead.
//!
//! Every native call is inside `guard::guarded`; a fault, or VISE refusing a native the feature needs, turns the
//! feature off for the session after clearing what we triggered (logged once). Logs: `furry_aggro_*` lines in
//! villain-wear.log (and the probe log when it runs), at most `LOG_PER_EVENT` per event; one line per animal model.
//!
//! THIRD-PARTY: Kerosene (MIT, Copyright 2026 ACDevkit and the Kerosene contributors): the nearby-ped array layout,
//! the charge / combat / clear call shapes, the dead-check rule. VISE (MIT): native hashes (profile 1.0.2.1). See
//! NOTICE.md.
//!
//! UNVERIFIED in the title (none of this has run): GET_PED_NEARBY_PEDS through VISE invoke (out cell gets the array
//! pointer); IS_PED_HUMAN on animals; GET_IS_PREDATOR semantics (logged per model, default source is the static list);
//! which model key form GET_ENTITY_MODEL returns (both catalog forms are listed); that the charge task makes a
//! predator attack and hurt the player, and how long it runs; that IS_PED_IN_COMBAT(ped, player) is true while the
//! charge runs (if not, an in-range predator is triggered again every 3 s); that a VISE tick still runs after
//! DLL_PROCESS_DETACH;
//! what the two BOOLs of HAS_ENTITY_CLEAR_LOS_TO_ENTITY select (passed 0, 0) and that it is true for a predator in
//! plain view (if it is never true, nothing triggers: furry_aggro_trigger lines stop appearing).

use std::sync::atomic::{AtomicBool, Ordering::*};
use std::sync::{Mutex, OnceLock};

use crate::ambient::{self as nv, Log, R};
use crate::furry_aggro_logic::{self as fl, Act, Cand, Why};
use crate::preview_copy::{base, H};
use crate::probe_logic as pl;

use crate::nat;

/// Config `furry_aggro = on` (default off); set by `configure`.
pub static ENABLED: AtomicBool = AtomicBool::new(false);
static CFG: OnceLock<fl::Config> = OnceLock::new();
/// The furry item set (sorted), from villain-wear-furry.tsv.
static FURRY: OnceLock<Vec<u32>> = OnceLock::new();
static STATE: Mutex<Option<State>> = Mutex::new(None);

pub const LIST_FILE: &str = "villain-wear-furry.tsv";
const LOG_PER_EVENT: u32 = 30;
const MAX_MODELS_LOGGED: usize = 96;

struct State {
    m: fl::Machine,
    next_scan: u64,
    furry_was: Option<bool>,
    log: Log,
    models: Vec<u64>,
    stopped_why: Option<&'static str>,
}

/// Main thread at load: config and the furry list. With `furry_aggro` off this only logs one line.
pub fn configure(cfg_text: &str) {
    let (cfg, warnings) = fl::Config::parse(cfg_text);
    for w in warnings {
        crate::log(&format!("furry_aggro_config: {w}"));
    }
    // owner 12-11: the Settings page switches it live (cac_core::menu_settings "Wildlife aggro"), so the list is read
    // whatever the config says; `furry_aggro = off` only makes off the starting value.
    let text = crate::read_data_or_builtin(LIST_FILE, 1024 * 1024);
    let (set, warn) = text.as_deref().map(fl::parse_furry_list).unwrap_or_default();
    for w in warn.iter().take(10) {
        crate::log(&format!("furry_aggro_list: {LIST_FILE} {w}"));
    }
    crate::log(&format!(
        "furry_aggro: {} at load (Settings page switches it live), radius {} m, line of sight needed, predator source {:?}, attack {:?}, {} furry items from {LIST_FILE}{}",
        if cfg.on { "ON" } else { "off" },
        cfg.radius_m,
        cfg.source,
        cfg.task,
        set.len(),
        if text.is_none() { " (file missing: nothing triggers)" } else { "" }
    ));
    let on = !set.is_empty();
    let _ = FURRY.set(set);
    let _ = CFG.set(cfg);
    ENABLED.store(on, Release);
}

/// The config with the Settings page's "Wildlife aggro" and its radius (cac_core::menu_settings), once installed.
fn live_cfg(cfg: &fl::Config) -> fl::Config {
    use cac_core::menu_settings as ms;
    let s = ms::lock();
    if !s.installed {
        return cfg.clone();
    }
    fl::Config { on: s.vals.on(ms::WILDLIFE), radius_m: s.vals.get(ms::WILDLIFE_RADIUS), ..cfg.clone() }
}

/// Script thread (VISE tick), every tick.
pub fn tick() {
    let Some(cfg) = CFG.get() else { return };
    let Ok(mut slot) = STATE.try_lock() else { return };
    let st = slot.get_or_insert_with(|| State { m: fl::Machine::default(), next_scan: 0, furry_was: None, log: Log::new(LOG_PER_EVENT), models: Vec::new(), stopped_why: None });
    if st.m.disabled {
        return;
    }
    let now = crate::preview_copy::now_ms();
    // the Settings page's live values (owner 12-11) over the render config, once the host installed them
    let cfg = &live_cfg(cfg);
    // feature, menu open, or DLL stopping: clear what we triggered, once
    let stop = if crate::stopping() {
        Some("dll_stopping")
    } else if !ENABLED.load(Acquire) || !cfg.on {
        Some("feature_off")
    } else if crate::preview_copy::WANT.load(Relaxed) {
        Some("menu_open")
    } else {
        None
    };
    if let Some(why) = stop {
        if st.stopped_why.is_none() {
            st.stopped_why = Some(why);
            let acts = st.m.clear_all(Why::Stopped);
            run_clears(st, &acts);
            st.log.detail("furry_aggro_stopped", format!("why={why} cleared={}", acts.len()));
        }
        return;
    }
    // running (again): a later stop clears again
    st.stopped_why = None;
    if now < st.next_scan {
        return;
    }
    st.next_scan = now + fl::SCAN_MS;
    if let Err(b) = scan(st, cfg, now) {
        let acts = st.m.fault();
        run_clears(st, &acts);
        st.log.detail("furry_aggro_fault", format!("{b:?}; feature off for this session, cleared {} peds we triggered", acts.len()));
    }
}

fn scan(st: &mut State, cfg: &fl::Config, now: u64) -> R<()> {
    let Some(me) = nv::player()? else { return Ok(()) };
    // the player as an animal (Menyoo / Kerosene swap): off until human again
    let (player_human, furry) = in_fur(me)?;
    if st.furry_was != Some(furry) {
        st.furry_was = Some(furry);
        st.log.detail("furry_aggro_worn", format!("furry={furry} player_human={player_human}"));
    }
    let cands = if furry { nearby(st, cfg, me)? } else { Vec::new() };
    let acts = st.m.plan(furry, &cands, cfg.radius_m, now);
    // clears first: a trigger that fails below takes the fault path, which clears only peds still tracked
    run_clears(st, &acts);
    for a in &acts {
        let Act::Trigger(h, why) = *a else { continue };
        // still tracked by the machine, so the fault path clears it too
        match cfg.task {
            fl::TaskKind::Charge => nv::call("TASK_COMBAT_ANIMAL_CHARGE_PED", nat::TASK_COMBAT_ANIMAL_CHARGE_PED, &[h.0, h.1, me.0, me.1, 0, 1]).map(drop)?,
            fl::TaskKind::Combat => nv::combat(h, me)?,
        }
        let d = cands.iter().find(|c| c.h == h).map_or(-1.0, |c| c.dist2.sqrt());
        st.log.detail("furry_aggro_trigger", format!("ped={} why={} dist_m={d:.1} task={:?}", nv::hx(h), why.as_str(), cfg.task));
    }
    Ok(())
}

/// CLEAR_PED_TASKS on each cleared ped that still exists and is alive. Errors here are logged, not escalated (this is
/// also the fault path).
fn run_clears(st: &mut State, acts: &[Act]) {
    for a in acts {
        let Act::Clear(h, why) = *a else { continue };
        let res = nv::restore(h);
        st.log.detail("furry_aggro_clear", format!("ped={} why={} cleared={res}", nv::hx(h), why.as_str()));
    }
}

pub(crate) fn in_fur(me: H) -> R<(bool, bool)> {
    let human = nv::human(me)?;
    Ok((human, human && wearing_furry()))
}

/// The REAL player's worn list (read from the player's metaped) holds a fur item.
fn wearing_furry() -> bool {
    let Some(set) = FURRY.get() else { return false };
    let r = pl::read_player(&crate::live::ProcMem, base());
    // unreadable worn list counts as not worn (conservative: clears)
    let worn = r.meta.and_then(|m| pl::read_worn(&crate::live::ProcMem, m).ok()).map(|(w, _)| pl::items_of(&w)).unwrap_or_default();
    fl::wearing_furry(&worn, set)
}

/// The nearby peds as candidates (tracked ones included whatever their distance; others only within radius + 2 m).
fn nearby(st: &mut State, cfg: &fl::Config, me: H) -> R<Vec<Cand>> {
    let keep = cfg.radius_m + fl::HYSTERESIS_M;
    let mut out = Vec::new();
    for (h, dist2) in nv::nearby(me, &mut st.log, "furry_aggro_nearby_unreadable")? {
        if !st.m.is_tracked(h) && dist2 > keep * keep {
            continue;
        }
        if nv::is_player(h)? || nv::dead(h)? {
            continue;
        }
        let human = nv::human(h)?;
        let predator = if human { false } else { predator(st, cfg, h)? };
        let in_combat = nv::fighting(h, me)?;
        // line of sight (owner 12-11) only where it can matter: a predator
        let los = predator && nv::clear_los(h, me)?;
        out.push(Cand { h, human, predator, dist2, in_combat, los });
    }
    Ok(out)
}

/// Predator test for an animal: GET_IS_PREDATOR (refused = unavailable, not a fault) and/or the static list, as
/// `furry_aggro_source` says. One log line per model: model key, list name, native answer, decision.
fn predator(st: &mut State, cfg: &fl::Config, h: H) -> R<bool> {
    let model = nv::model(h)?;
    let native = nv::maybe("GET_IS_PREDATOR", nat::GET_IS_PREDATOR, &[h.0, h.1])?.map(|r| r[0] as u32 != 0);
    let list = fl::in_static_list(model);
    let (yes_, by) = fl::decide(cfg.source, native, list);
    if !st.models.contains(&model) && st.models.len() < MAX_MODELS_LOGGED {
        st.models.push(model);
        let line = format!(
            "model=0x{model:016x} name={} native={} list={list} predator={yes_} decided_by={by}",
            fl::static_name(model).unwrap_or("-"),
            native.map_or("unavailable".into(), |n| n.to_string())
        );
        nv::emit("furry_aggro_model", line);
    }
    Ok(yes_)
}

//! Menu calm, live part (owner run 38, 12-11: "clicking seemed to cause a fight, why aren't npcs frozen?"). Rules,
//! exclusions and tests: menu_calm_logic.rs (dll/probe-pure). Config `menu_calm = on|off` (villain-wear-render.txt,
//! default on).
//!
//! On the title's script thread (VISE tick, after fur_hostility), every 500 ms while the menu is open
//! (preview_copy::WANT): the ambient human peds within 30 m of the player get CLEAR_PED_TASKS, then
//! SET_BLOCKING_OF_NON_TEMPORARY_EVENTS TRUE and FREEZE_ENTITY_POSITION TRUE; every handle is recorded. On close, a
//! fault, config off or DLL stop: FREEZE_ENTITY_POSITION FALSE and SET_BLOCKING_OF_NON_TEMPORARY_EVENTS FALSE on exactly
//! the recorded handles that still exist. Probe events `menu_calm_on` / `menu_calm_off` carry the counts.
//!
//! Exclusions reuse fur_hostility's facts and natives (fur_hostility::natives): the player, IS_PED_A_PLAYER, the
//! secondary player ped (other protagonist), preview_copy::own_peds (copy and parlor ped; a scan is skipped when that
//! list cannot be read), peds fur_hostility has tasked, non-humans (furry_aggro's predators), dead peds, story
//! characters, population types outside 1..=5, peds in a vehicle.
//!
//! Natives (all inside guard::guarded). Shared through fur_hostility::natives (cited there): PLAYER_PED_ID,
//! GET_IS_LOADING_SCREEN_ACTIVE, GET_PED_NEARBY_PEDS, DOES_ENTITY_EXIST, IS_ENTITY_A_PED, IS_PED_A_PLAYER,
//! IS_ENTITY_DEAD, IS_PED_HUMAN, GET_ENTITY_COORDS, GET_ENTITY_POPULATION_TYPE, IS_PED_IN_ANY_VEHICLE,
//! VI_GET_SECONDARY_PLAYER_PED, CLEAR_PED_TASKS. New here (VISE MIT, ~/third-party/upstream-review-20261210/vise/docs):
//! - FREEZE_ENTITY_POSITION 0x294E68AB82610485, h,b: natives-verified-1.0.2.1.md:98 (CORRECTION row; also used by
//!   preview_copy.rs, anim_play.rs, photo_spot.rs);
//! - SET_BLOCKING_OF_NON_TEMPORARY_EVENTS 0x9268240B607556B2, h,b: re-shards/sweep-ped-entity-player-1.0.2.1.md:391
//!   (corroborated; also target.rs / preview_copy.rs calm on the copy).
//! Not used: SET_EVERYONE_IGNORE_PLAYER 0x76DA47ADCB9CF589 / SET_POLICE_IGNORE_PLAYER 0x3CDC5451252F7504
//! (natives-verified:150/154, h,b) have no verified getter, so a mission's own setting could not be given back
//! exactly; SET_PLAYER_INVINCIBLE is mislabeled in the VISE profile (natives-verified:18).
//!
//! UNVERIFIED in the title: that frozen ambient peds hold still without sliding, that blocking events stops a fight from
//! starting, and that the ambient AI takes the peds back after the release.

use std::sync::atomic::Ordering::*;
use std::sync::{Mutex, OnceLock};

use crate::ambient::{self as nv, Log, R, call};
use crate::menu_calm_logic::{self as cl, Act, Cand};
use crate::preview_copy::H;

const FREEZE_ENTITY_POSITION: u64 = 0x294E_68AB_8261_0485;
const SET_ENTITY_INVINCIBLE: u64 = 0x3BD9_0347_5A3C_78C9;
const SET_BLOCKING_OF_NON_TEMPORARY_EVENTS: u64 = 0x9268_240B_6075_56B2;
const CLEAR_PED_TASKS_IMMEDIATELY: u64 = 0x834C_DF67_555C_B075;
const LOG_PER_EVENT: u32 = 40;

static CFG: OnceLock<cl::Config> = OnceLock::new();
static STATE: Mutex<Option<State>> = Mutex::new(None);

struct State {
    m: cl::Machine,
    next_scan: u64,
    stopped: bool,
    log: Log,
    /// Calm acts that failed (refused or faulted) since the menu opened, for the off line.
    failed: u32,
    /// Player ped protected while the menu is open (frozen, invincible, blocking events); restored on close.
    calmed_player: Option<(H, bool)>,
}

fn flag(name: &'static str, hash: u64, h: H, on: bool) -> bool {
    call(name, hash, &[h.0, h.1, on as u64]).is_ok()
}

/// Main thread at load.
pub fn configure(cfg_text: &str) {
    let (cfg, warnings) = cl::Config::parse(cfg_text);
    for w in warnings {
        crate::log(&format!("menu_calm_config: {w}"));
    }
    crate::log(&format!(
        "menu_calm: {} (config menu_calm = on|off, default on): while the menu is open, ambient people within {} m are cleared, made to ignore events and frozen; given back on close",
        if cfg.on { "on" } else { "OFF" },
        cl::RADIUS_M
    ));
    let _ = CFG.set(cfg);
}

/// Script thread (VISE tick), every tick.
pub fn tick() {
    let now = crate::preview_copy::now_ms();
    let Some(cfg) = CFG.get() else { return };
    let Ok(mut slot) = STATE.try_lock() else { return };
    let st = slot.get_or_insert_with(|| State { m: cl::Machine::new(), next_scan: 0, stopped: false, log: Log::new(LOG_PER_EVENT), failed: 0, calmed_player: None });
    if st.m.disabled || st.stopped {
        return;
    }
    if crate::stopping() {
        st.stopped = true;
        release_player(st);
        let acts = st.m.release_all("dll_stopping");
        run(st, &acts);
        return;
    }
    let open = crate::preview_copy::WANT.load(Relaxed);
    // closing is acted on at once (the next tick), not at the next scan; reopening also scans immediately
    if !open || !cfg.on {
        st.next_scan = 0;
        release_player(st);
        let acts = st.m.plan(cfg, open, &[]);
        run(st, &acts);
        return;
    }
    if now < st.next_scan {
        return;
    }
    st.next_scan = now + cl::SCAN_MS;
    match scan(st) {
        Ok(Some((me, cands))) => {
            calm_player(st, me);
            let acts = st.m.plan(cfg, true, &cands);
            run(st, &acts);
        }
        Ok(None) => {} // not now (loading, no player, our own peds unreadable): look again later
        Err(b) => {
            release_player(st);
            let acts = st.m.fault();
            run(st, &acts);
            st.log.kv("menu_calm_fault", vec![("detail", format!("{b:?}; off for this session"))]);
        }
    }
}

/// Protects the hidden player ped while the Wear menu is open so nearby NPCs or accidental bumps never pull the
/// player into combat or deal damage. Skips freezing when `photo_spot` owns the player's freeze (`world_freeze::SESSION`).
fn calm_player(st: &mut State, me: H) {
    if st.calmed_player.is_some_and(|(h, _)| h == me) {
        return;
    }
    release_player(st);
    let freeze = !crate::world_freeze::SESSION.load(Relaxed);
    let _ = nv::clear_tasks(me);
    flag("SET_BLOCKING_OF_NON_TEMPORARY_EVENTS", SET_BLOCKING_OF_NON_TEMPORARY_EVENTS, me, true);
    flag("SET_ENTITY_INVINCIBLE", SET_ENTITY_INVINCIBLE, me, true);
    if freeze {
        flag("FREEZE_ENTITY_POSITION", FREEZE_ENTITY_POSITION, me, true);
    }
    st.calmed_player = Some((me, freeze));
}

fn release_player(st: &mut State) {
    let Some((h, froze)) = st.calmed_player.take() else { return };
    if nv::exists(h).unwrap_or(false) {
        if froze && !crate::world_freeze::SESSION.load(Relaxed) {
            flag("FREEZE_ENTITY_POSITION", FREEZE_ENTITY_POSITION, h, false);
        }
        flag("SET_ENTITY_INVINCIBLE", SET_ENTITY_INVINCIBLE, h, false);
        flag("SET_BLOCKING_OF_NON_TEMPORARY_EVENTS", SET_BLOCKING_OF_NON_TEMPORARY_EVENTS, h, false);
    }
}

fn run(st: &mut State, acts: &[Act]) {
    for a in acts {
        match *a {
            Act::On => {
                st.failed = 0;
                st.log.kv("menu_calm_on", vec![("radius_m", format!("{}", cl::RADIUS_M))]);
            }
            Act::Calm(h) => {
                // a refusal or fault on one ped costs only that ped (it stays recorded: the release is harmless)
                let cleared = call("CLEAR_PED_TASKS_IMMEDIATELY", CLEAR_PED_TASKS_IMMEDIATELY, &[h.0, h.1, 0, 0]).is_ok() || nv::clear_tasks(h).is_ok();
                let ok = cleared & flag("SET_BLOCKING_OF_NON_TEMPORARY_EVENTS", SET_BLOCKING_OF_NON_TEMPORARY_EVENTS, h, true) & flag("FREEZE_ENTITY_POSITION", FREEZE_ENTITY_POSITION, h, true);
                if !ok {
                    st.failed += 1;
                }
                let n = st.m.calmed().len();
                st.log.kv("menu_calm_ped", vec![("ped", nv::hx(h)), ("ok", ok.to_string()), ("calmed", n.to_string())]);
            }
            Act::Release(h) => {
                if nv::exists(h).unwrap_or(false) {
                    flag("FREEZE_ENTITY_POSITION", FREEZE_ENTITY_POSITION, h, false);
                    flag("SET_BLOCKING_OF_NON_TEMPORARY_EVENTS", SET_BLOCKING_OF_NON_TEMPORARY_EVENTS, h, false);
                }
            }
            Act::Off(why, n) => {
                let failed = st.failed;
                st.log.kv("menu_calm_off", vec![("why", why.to_string()), ("released", n.to_string()), ("failed", failed.to_string())]);
            }
        }
    }
}

/// The player handle and nearby peds' facts, or None when this scan should be skipped.
fn scan(st: &mut State) -> R<Option<(H, Vec<Cand>)>> {
    let Some(me) = nv::player()? else { return Ok(None) };
    // our own peds and fur_hostility's: a list that cannot be read now skips the scan (never calm the copy by accident)
    let Some(ours) = crate::preview_copy::own_peds_checked() else { return Ok(None) };
    let Some(fur) = crate::fur_hostility::tasked_peds() else { return Ok(None) };
    let near = nv::nearby(me, &mut st.log, "menu_calm_nearby_unreadable")?;
    if near.is_empty() {
        return Ok(Some((me, Vec::new())));
    }
    let partner = nv::partner()?;
    let mut out: Vec<Cand> = Vec::new();
    for (h, dist2) in near {
        let mut c = Cand::street(h, dist2.sqrt());
        c.ours = ours.contains(&h);
        c.fur_tasked = fur.contains(&h);
        c.player_or_protagonist = nv::player_or_protagonist(h, partner)?;
        if c.dist_m > cl::RADIUS_M || c.ours || c.fur_tasked || c.player_or_protagonist {
            out.push(c);
            continue;
        }
        c.dead = nv::dead(h)?;
        if c.dead {
            out.push(c);
            continue;
        }
        c.human = nv::human(h)?;
        c.in_combat = nv::fighting(h, me).unwrap_or(false);
        if !c.human && !c.in_combat {
            out.push(c);
            continue;
        }
        c.street = nv::street(h)?;
        let candidate = (c.human && c.street) || c.in_combat;
        c.story = candidate && nv::story(h).unwrap_or(true);
        c.in_vehicle = candidate && !c.story && nv::in_any_vehicle(h)?;
        out.push(c);
    }
    Ok(Some((me, out)))
}

//! Fur hostility, live part (owner 12-11; design, natives and the live checklist: findings/DL-fur-hostility.md; pure
//! rules and tests: fur_hostility_logic.rs, run in dll/probe-pure). Config (villain-wear-render.txt):
//! `furry_hostility = on|off` (master, default on), `furry_hostility_armed`, `furry_hostility_star` (default on),
//! `furry_hostility_unverified` (default off). The NPC / police switches and radii are the Settings page's live values
//! (cac_core::menu_settings: `furry_hostility_npc`, `_npc_radius_m`, `_police`, `_police_radius_m`), which this module
//! also installs at load (render config, then villain-wear-settings.txt) and writes back when the menu changes them.
//!
//! On the title's script thread (VISE tick), every 500 ms: guards (VISE attached, no loading screen, no model change in
//! flight), the player ped (a new handle = respawn: restore), paused while the menu is open or the player is dead, the
//! REAL player's worn list against villain-wear-furry.tsv (furry_aggro::in_fur: the player's metaped, never the
//! preview copy or the parlor ped), then per nearby ped the facts of `Cand`, the machine's plan, and its acts.
//!
//! Every native call is inside `guard::guarded`. A fault, or VISE refusing a native this needs, turns the feature off
//! for the session after clearing what we tasked. Optional facts (cop test, armed test, vehicle stopped) refused by
//! VISE count as "no" (the conservative answer: not a cop, not armed, moving).
//!
//! THIRD-PARTY: Kerosene (MIT, Copyright 2026 ACDevkit and the Kerosene contributors): the call shapes of TASK_COMBAT_PED
//! / TASK_FLEE_PED / TASK_COWER (src/npc.cpp), the population-type rule (src/game.cpp, src/world.cpp), the COP
//! relationship group (research/bodyguards/POLICE.md), the nearby-ped array (src/game.cpp scanManaged). VISE (MIT):
//! native hashes (profile natives.1.0.2.1.json) and argument layouts (docs cited per native). See NOTICE.md.
//!
//! UNVERIFIED in the title (nothing here has run): see findings/DL-fur-hostility.md section 3 (LOS BOOLs, _IS_PED_A_COP,
//! IS_PED_ARMED flags, TURN_PED_TO_FACE_ENTITY cells, whether combat / flee / cower tasks on ambient peds hold, the star).

use std::sync::atomic::Ordering::*;
use std::sync::{Mutex, OnceLock};

use cac_core::menu_settings as ms;

use crate::fur_hostility_logic::{self as hl, Act, Cand, Pause, Reaction, Why};
use crate::preview_copy::{base, H};

use crate::ambient::{self as nv, Log, R, call, maybe};

use crate::nat;

/// Kerosene research/bodyguards/POLICE.md: police models are created in the `COP` relationship group.
const COP_GROUP: u32 = 0xA49E_591C;
/// IS_PED_ARMED flags: gun | explosive (GTA V meaning, UNVERIFIED here).
const ARMED_FLAGS: u64 = 6;
const STARE_MS: u64 = 6_000;
const COWER_MS: u64 = 10_000;
const LOG_PER_EVENT: u32 = 40;
/// The settings file is written once the menu's value has been still this long.
const SAVE_AFTER_MS: u64 = 700;

static CFG: OnceLock<hl::Config> = OnceLock::new();
static STATE: Mutex<Option<State>> = Mutex::new(None);
static SAVE: Mutex<Save> = Mutex::new(Save { saved: 0, seen: 0, since: 0 });

struct Save {
    saved: u64,
    seen: u64,
    since: u64,
}

struct State {
    m: hl::Machine,
    next_scan: u64,
    last_me: Option<H>,
    log: Log,
    cop_models: Vec<u64>,
    stopped: bool,
}

/// Main thread at load: the config, and the Settings page's values (render config, then the settings file).
pub fn configure(cfg_text: &str) {
    let (cfg, warnings) = hl::Config::parse(cfg_text);
    for w in warnings {
        crate::log(&format!("furry_hostility_config: {w}"));
    }
    let file = crate::beside(ms::FILE).and_then(|p| std::fs::read_to_string(p).ok());
    let (vals, w) = ms::Values::load(cfg_text, file.as_deref());
    for w in w.iter().take(10) {
        crate::log(&format!("settings: {w}"));
    }
    ms::install(vals);
    let live = cfg.with_live(&vals);
    crate::log(&format!(
        "furry_hostility: master {}, NPC aggro {} ({} m), law enforcement aggro {} ({} m), armed {}, star {}, unverified natives {}; settings from {} (line of sight needed for all)",
        if cfg.master { "on" } else { "OFF" },
        if live.npc { "on" } else { "off" },
        live.npc_radius_m,
        if live.police { "on" } else { "off" },
        live.police_radius_m,
        if cfg.armed { "on" } else { "off" },
        if cfg.star { "on" } else { "off" },
        if cfg.unverified { "ON" } else { "off" },
        if file.is_some() { ms::FILE } else { "the render config (no settings file yet)" }
    ));
    let _ = CFG.set(cfg);
}

/// Writes villain-wear-settings.txt when the menu changed a value and it has been still for SAVE_AFTER_MS.
fn persist(now: u64) {
    let (vals, ver) = ms::snapshot();
    let Ok(mut s) = SAVE.try_lock() else { return };
    if ver == s.saved {
        return;
    }
    if ver != s.seen {
        s.seen = ver;
        s.since = now;
        return;
    }
    if now.saturating_sub(s.since) < SAVE_AFTER_MS {
        return;
    }
    s.saved = ver;
    let ok = crate::beside(ms::FILE).is_some_and(|p| std::fs::write(p, vals.to_text()).is_ok());
    crate::log(&format!("settings_saved: {} {}", ms::FILE, if ok { "written" } else { "NOT written" }));
}

/// Script thread (VISE tick), every tick.
pub fn tick() {
    let now = crate::preview_copy::now_ms();
    persist(now);
    let Some(base_cfg) = CFG.get() else { return };
    let Ok(mut slot) = STATE.try_lock() else { return };
    let st = slot.get_or_insert_with(|| State { m: hl::Machine::new(now ^ (base() as u64).rotate_left(17)), next_scan: 0, last_me: None, log: Log::new(LOG_PER_EVENT), cop_models: Vec::new(), stopped: false });
    if st.m.disabled {
        return;
    }
    if crate::stopping() {
        if !st.stopped {
            st.stopped = true;
            let acts = st.m.clear_all(Why::Stopped);
            let _ = run(st, base_cfg, &acts, None);
            st.log.detail("furry_hostility_off", format!("why=dll_stopping restored={}", acts.len()));
        }
        return;
    }
    if now < st.next_scan {
        return;
    }
    st.next_scan = now + hl::SCAN_MS;
    let cfg = base_cfg.with_live(&ms::snapshot().0);
    if let Err(b) = scan(st, &cfg, now) {
        let acts = st.m.fault();
        let _ = run(st, &cfg, &acts, None);
        st.log.detail("furry_hostility_fault", format!("{b:?}; feature off for this session, restored {} peds", acts.len()));
    }
}

fn scan(st: &mut State, cfg: &hl::Config, now: u64) -> R<()> {
    let Some(me) = nv::player()? else { return Ok(()) };
    let respawn = st.last_me.is_some_and(|l| l != me);
    st.last_me = Some(me);
    let pause = if crate::preview_copy::WANT.load(Relaxed) {
        Some(Pause::MenuOpen)
    } else if respawn {
        Some(Pause::Respawn)
    } else if nv::dead(me)? {
        Some(Pause::PlayerDead)
    } else {
        None
    };
    // a player swapped into an animal: off (as furry_aggro)
    let furry = crate::furry_aggro::in_fur(me)?.1;
    let active = furry && pause.is_none() && (cfg.npc_on() || cfg.police_on());
    let cands = if active {
        // busy lock: no scan this tick rather than risk tasking the copy
        let Some(cands) = nearby(st, cfg, me)? else { return Ok(()) };
        cands
    } else {
        Vec::new()
    };
    let wanted = if active && cfg.police_on() { maybe("GET_PLAYER_WANTED_LEVEL", nat::GET_PLAYER_WANTED_LEVEL, &[me.0, me.1])?.map(|r| r[0] as i32) } else { None };
    let acts = st.m.plan(cfg, &hl::Scan { now, furry, pause, wanted, cands: &cands });
    run(st, cfg, &acts, Some((me, &cands)))
}

/// Runs the machine's acts. `ctx` None = a restore-only path (stop, fault): clears only, errors logged.
fn run(st: &mut State, cfg: &hl::Config, acts: &[Act], ctx: Option<(H, &[Cand])>) -> R<()> {
    for a in acts {
        match *a {
            Act::State(on, why) => st.log.detail(if on { "furry_hostility_on" } else { "furry_hostility_off" }, format!("why={why}")),
            Act::Clear(h, why) => {
                let res = nv::restore(h);
                st.log.detail("restore", format!("ped={} why={} cleared={res}", nv::hx(h), why.as_str()));
            }
            Act::Task(h, reaction) => {
                let Some((me, cands)) = ctx else { continue };
                task(cfg, h, me, reaction)?;
                let d = cands.iter().find(|c| c.h == h).map_or(-1.0, |c| c.dist_m);
                let ev = match reaction {
                    Reaction::Harass => "cop_spotted",
                    r if r.is_fight() => "npc_fight",
                    _ => "npc_react",
                };
                st.log.detail(ev, format!("ped={} kind={} dist_m={d:.1}", nv::hx(h), reaction.as_str()));
            }
            Act::Spotted(h) => {
                let d = ctx.and_then(|(_, c)| c.iter().find(|c| c.h == h)).map_or(-1.0, |c| c.dist_m);
                st.log.detail("cop_spotted", format!("ped={} dist_m={d:.1} star=yes", nv::hx(h)));
            }
            Act::SetWanted(n) => {
                let Some((me, _)) = ctx else { continue };
                call("SET_PLAYER_WANTED_LEVEL", nat::SET_PLAYER_WANTED_LEVEL, &[me.0, me.1, n as u32 as u64])?;
                st.log.detail("wanted_set", format!("level={n} (was 0)"));
            }
        }
    }
    Ok(())
}

fn task(cfg: &hl::Config, h: H, me: H, r: Reaction) -> R<()> {
    match r {
        Reaction::Fight | Reaction::Armed | Reaction::Harass => {
            nv::combat(h, me)?;
        }
        Reaction::Flee => {
            call("TASK_FLEE_PED", nat::TASK_FLEE_PED, &[h.0, h.1, me.0, me.1, 0, 0])?;
        }
        Reaction::Cower => {
            call("TASK_COWER", nat::TASK_COWER, &[h.0, h.1, COWER_MS, me.0, me.1, 0])?;
        }
        Reaction::Stare => {
            call("TASK_TURN_PED_TO_FACE_ENTITY", nat::TASK_TURN_PED_TO_FACE_ENTITY, &[h.0, h.1, me.0, me.1, STARE_MS, 0, 0, 0])?;
            if cfg.unverified {
                // UNVERIFIED native (see nat::REACT_TO_PED): refused is fine, a fault is a fault
                maybe("_REACT_TO_PED", nat::REACT_TO_PED, &[h.0, h.1, me.0, me.1, 0, 0])?;
            }
        }
    }
    Ok(())
}

/// The nearby peds as candidates: full facts for those within the larger radius + hysteresis; tracked ones farther
/// get a bare entry (distance only) so the machine can clear them.
fn nearby(st: &mut State, cfg: &hl::Config, me: H) -> R<Option<Vec<Cand>>> {
    let Some(ours) = crate::preview_copy::own_peds_checked() else { return Ok(None) };
    let far = cfg.npc_radius_m.max(cfg.police_radius_m) + hl::HYSTERESIS_M;
    let tracked = st.m.tasked();
    let near = nv::nearby(me, &mut st.log, "furry_hostility_nearby_unreadable")?;
    let partner = nv::partner()?;
    let mut out: Vec<Cand> = Vec::new();
    for (h, dist2) in near {
        let dist_m = dist2.sqrt();
        let mut c = Cand::street(h, dist_m);
        if dist_m > far {
            if tracked.contains(&h) {
                out.push(c); // the machine clears it (left the radius)
            }
            continue;
        }
        c.player_or_protagonist = nv::player_or_protagonist(h, partner)?;
        c.ours = ours.contains(&h);
        c.dead = nv::dead(h)?;
        c.human = nv::human(h)?;
        if c.player_or_protagonist || c.ours || c.dead || !c.human {
            out.push(c); // not eligible: the machine never tasks it (and clears it if it was ours)
            continue;
        }
        let model = nv::model(h)?;
        // owner rule: a known child signifier (cac_core::people child model list) is never touched
        c.child = cac_core::people::is_child_model(model);
        c.street = nv::street(h)?;
        c.story = nv::story(h)?;
        if nv::in_any_vehicle(h)? {
            let veh = maybe("GET_VEHICLE_PED_IS_IN", nat::GET_VEHICLE_PED_IS_USING, &[h.0, h.1, 0])?.map(|r| (r[0], r[1])).filter(|v| (v.0 | v.1) != 0);
            let stopped = match veh {
                Some(v) => maybe("IS_VEHICLE_STOPPED", nat::IS_VEHICLE_STOPPED, &[v.0, v.1])?.is_some_and(|r| r[0] as u32 != 0),
                None => false,
            };
            c.in_moving_vehicle = !stopped;
        }
        if c.child || c.story || !c.street || c.in_moving_vehicle {
            out.push(c);
            continue;
        }
        c.cop = cop(st, h, model)?;
        c.armed = maybe("IS_PED_ARMED", nat::IS_PED_ARMED, &[h.0, h.1, ARMED_FLAGS])?.is_some_and(|r| r[0] as u32 != 0);
        c.in_combat = nv::fighting(h, me)?;
        let radius = if c.cop { cfg.police_radius_m } else { cfg.npc_radius_m };
        c.los = dist_m <= radius && nv::clear_los(h, me)?;
        out.push(c);
    }
    Ok(Some(out))
}

/// fur_hostility's tasked peds right now (menu_calm leaves them alone); None when the state cannot be read this moment.
pub(crate) fn tasked_peds() -> Option<Vec<H>> {
    let slot = STATE.try_lock().ok()?;
    Some(slot.as_ref().map(|st| st.m.tasked()).unwrap_or_default())
}

/// Police: _IS_PED_A_COP (UNVERIFIED meaning) or the COP relationship group (Kerosene, seen in the title). One log line per
/// model with both answers, for the live check.
fn cop(st: &mut State, h: H, model: u64) -> R<bool> {
    let native = maybe("_IS_PED_A_COP", nat::IS_PED_A_COP, &[h.0, h.1])?.map(|r| r[0] as u32 != 0);
    let group = maybe("GET_PED_RELATIONSHIP_GROUP_HASH", nat::GET_PED_RELATIONSHIP_GROUP_HASH, &[h.0, h.1])?.map(|r| r[0] as u32);
    let is = native == Some(true) || group == Some(COP_GROUP);
    if (is || native.is_none()) && !st.cop_models.contains(&model) && st.cop_models.len() < 64 {
        st.cop_models.push(model);
        let line = format!("model=0x{model:016x} is_ped_a_cop={} group={} cop={is}", native.map_or("unavailable".into(), |n| n.to_string()), group.map_or("unavailable".into(), |g| format!("{g:08x}")));
        nv::emit("furry_hostility_cop_model", line);
    }
    Ok(is)
}

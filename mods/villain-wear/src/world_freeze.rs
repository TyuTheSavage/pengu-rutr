//! World freeze for consistent card captures (owner 12-10 run 14: "the lighting seems like it keeps changing in the
//! background", "the title in the background isn't frozen", "Time and game freeze would be important for consistent
//! captures"). Findings: findings/CV-world-freeze.md. Pure logic: `world_freeze_logic`.
//!
//! `world_freeze = off|capture|menu` (default menu; while an animation preview is selected the menu hold lets go): while the card capture actively captures (`menu`: the whole
//! time the menu is open) the world is held:
//! - time scale: MISC::SET_TIME_SCALE (0xAF7AB7A9697D509F, VISE natives-verified-1.0.2.1.md; Kerosene natives.h and
//!   world.cpp, MIT, which hold it every frame while slowed, as ViceMenu does), held every tick at
//!   `world_freeze_time_scale` (default 0.05, never below: SET_TIME_SCALE(0.0) triggers g_TimeScaleLocked, VISE
//!   luau-cookbook.md). The value it had is read first with MISC::_GET_SCRIPT_TIME_SCALE (0xAC6FA54338A21472, VISE
//!   re-deep discovered-unnamed-natives.json: exact R/W twin of SET_TIME_SCALE on the same global). UNVERIFIED: that
//!   streaming and the preview copy's dressing carry on at 0.05 (streaming runs on loader threads; dress jobs are
//!   polled on the real clock); 0.05 is used instead of 0 for that reason too.
//! - weather: MISC::_SET_WEATHER_TYPE_FROZEN (0x247EEB5028B53208) makes the title skip its weather update (Kerosene
//!   research/weather/NOTES.md: no cycle step, no transitions), so the current weather (previous, next and the blend
//!   between them) stays exactly as it is. The flag it had is read first with MISC::_IS_WEATHER_TYPE_FROZEN
//!   (0x538F38AD956F1774, VISE natives-verified: reads the same byte) and put back as it was. The persistent weather
//!   (SET_WEATHER_TYPE now+persist) is deliberately not used: putting it back exactly is not possible (Kerosene
//!   NOTES.md "Clearing": CLEAR_WEATHER_TYPE_PERSIST may leave a random cycle weather).
//! - clock: `noon.rs` already holds 12:00 while the menu is open (kept as it is).
//! - `hold_exposure = on` (default off, UNVERIFIED): the timecycle variable postfx_exposure_adaption_step_mult held
//!   at 0 through VISE::_SET_TIMECYCLE_VAR_OVERRIDE (VISE after 0.3.2 only, CHANGELOG Unreleased; resolved by name,
//!   so on VISE 0.3.2 it is simply not offered and logged once).
//!
//! Everything is put back on: capture stop, menu close, a fault (then off for the session), and DLL unload (only a
//! flag in DllMain; natives can only run on the script thread, VISE natives-abi-1.1.md: not in DllMain nor in
//! `vise_plugin_shutdown`; at process exit the title's state goes with the process). Every native call runs inside
//! `guard::guarded`. Log lines: `world_freeze_on` / `world_freeze_off` with what was set.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use crate::ambient::{Bad, call, emit as log};
use crate::world_freeze_logic as l;

const SET_TIME_SCALE: u64 = 0xAF7A_B7A9_697D_509F;
const GET_SCRIPT_TIME_SCALE: u64 = 0xAC6F_A543_38A2_1472;
const SET_WEATHER_TYPE_FROZEN: u64 = 0x247E_EB50_28B5_3208;
const IS_WEATHER_TYPE_FROZEN: u64 = 0x538F_38AD_956F_1774;
const GET_PREV_WEATHER: u64 = 0x4358_CD16_B414_BD51;
const GET_NEXT_WEATHER: u64 = 0x09D5_557C_AEFD_E2C9;
const TC_SET: &str = "VISE::_SET_TIMECYCLE_VAR_OVERRIDE";
const TC_CLEAR: &str = "VISE::_CLEAR_TIMECYCLE_VAR_OVERRIDE";
const TC_GET: &str = "VISE::_GET_TIMECYCLE_VAR";
/// The title's own timecycle modifiers set this to 0 where exposure must not adapt (common.rpf timecycle xml).
pub const EXPOSURE_VAR: &str = "postfx_exposure_adaption_step_mult";

static CFG: OnceLock<l::Config> = OnceLock::new();
/// The card capture runs (UI thread, `card_capture::ui_tick`).
pub static CAPTURING: AtomicBool = AtomicBool::new(false);
/// The photo session (photo_spot.rs) holds the world while it stands at the photo spot.
pub static SESSION: AtomicBool = AtomicBool::new(false);
/// The world is held now (read by the photo session).
pub static HELD: AtomicBool = AtomicBool::new(false);
/// The capture's slow time scale for the view it photographs now (f32 bits; 0 = none). Set by `set_slow` (UI thread),
/// read by `tick`; cleared whenever the freeze lets go, so it can never outlive a hold.
static SLOW: AtomicU32 = AtomicU32::new(0);
static UNLOADING: AtomicBool = AtomicBool::new(false);
/// A native faulted: everything was put back and the freeze stays off for this session.
static DISABLED: AtomicBool = AtomicBool::new(false);

struct St {
    on: bool,
    /// The time scale was set; the value read before (None: the read failed, 1.0 goes back).
    scale: Option<Option<f32>>,
    /// The weather was frozen by us (it was not frozen before).
    weather: bool,
    /// The exposure override is ours: (clear hash, variable hash).
    exposure: Option<(u64, u32)>,
    exposure_logged: bool,
    /// The slow scale last put on the title (None: the configured one).
    slow: Option<f32>,
}
static ST: Mutex<St> = Mutex::new(St { on: false, scale: None, weather: false, exposure: None, exposure_logged: false, slow: None });

fn f32_arg(v: f32) -> u64 {
    u64::from(v.to_bits())
}

fn f32_ret(r: [u64; 4]) -> f32 {
    f32::from_bits(r[0] as u32)
}

/// Main thread at load (lib.rs, after `card_capture::configure`).
pub fn configure(cfg_text: &str) {
    let (cfg, warnings) = l::Config::parse(cfg_text);
    for w in warnings {
        crate::log(&format!("world_freeze: {w}"));
    }
    crate::log(&format!(
        "world_freeze: {:?} (config world_freeze = off|capture|menu), time scale {:.2} while held, hold_exposure {} (UNVERIFIED)",
        cfg.mode,
        cfg.time_scale,
        if cfg.hold_exposure { "on" } else { "off" }
    ));
    let _ = CFG.set(cfg);
}

/// UI thread (`card_capture::ui_tick`): the capture asks for slow time on the view it photographs, None = normal again.
/// Only acts while the freeze holds the world (`world_freeze = capture|menu`); the script thread applies it.
pub fn set_slow(x: Option<f32>) {
    SLOW.store(x.map_or(0, f32::to_bits), Relaxed);
}

fn slow_now() -> Option<f32> {
    let b = SLOW.load(Relaxed);
    (b != 0).then(|| f32::from_bits(b)).filter(|s| s.is_finite() && *s > 0.0)
}

/// An animation preview is selected on the copy (Animations tab). Same short lock anim_play::tick takes.
fn anim_selected() -> bool {
    cac_core::anims::lock().want.is_some()
}

/// Script thread (VISE tick). `menu_open`: the studio is showing.
pub fn tick(menu_open: bool) {
    let Some(cfg) = CFG.get().copied() else { return };
    let Ok(mut st) = ST.try_lock() else { return };
    let want = !DISABLED.load(Relaxed) && !UNLOADING.load(Relaxed) && l::wanted(cfg.mode, menu_open, CAPTURING.load(Relaxed) || SESSION.load(Relaxed), anim_selected());
    let why = if UNLOADING.load(Relaxed) {
        "dll_unload"
    } else if !menu_open {
        "menu_closed"
    } else {
        "capture_stopped"
    };
    match (st.on, want) {
        (false, true) => {
            if let Err(f) = on(&mut st, &cfg) {
                fail(&mut st, f);
            }
        }
        (true, true) => {
            // held every tick, as Kerosene and ViceMenu hold their slow motion (another script may set it)
            let slow = if CAPTURING.load(Relaxed) { slow_now() } else { None };
            let s = l::held_scale(cfg.time_scale, slow);
            if let Err(f) = call("SET_TIME_SCALE", SET_TIME_SCALE, &[f32_arg(s)]) {
                fail(&mut st, f);
            } else if st.slow != slow {
                st.slow = slow;
                log("world_freeze_slow", format!("time_scale {s:.2} ({})", if slow.is_some() { "slow time for this view's pictures" } else { "back to the configured scale" }));
            }
        }
        (true, false) => off(&mut st, why),
        (false, false) => {}
    }
    HELD.store(st.on, Relaxed);
}

fn on(st: &mut St, cfg: &l::Config) -> Result<(), Bad> {
    st.on = true;
    let mut said = Vec::new();
    let before = call("_GET_SCRIPT_TIME_SCALE", GET_SCRIPT_TIME_SCALE, &[]).ok().map(f32_ret);
    call("SET_TIME_SCALE", SET_TIME_SCALE, &[f32_arg(cfg.time_scale)])?;
    st.scale = Some(before);
    said.push(format!("time_scale {:.2} (was {})", cfg.time_scale, before.map_or("unread".into(), |v| format!("{v:.2}"))));
    let frozen = call("_IS_WEATHER_TYPE_FROZEN", IS_WEATHER_TYPE_FROZEN, &[]).map(|r| r[0] as u8 != 0)?;
    let prev = call("_GET_PREV_WEATHER_TYPE_HASH_NAME", GET_PREV_WEATHER, &[]).map_or(0, |r| r[0] as u32);
    let next = call("_GET_NEXT_WEATHER_TYPE_HASH_NAME", GET_NEXT_WEATHER, &[]).map_or(0, |r| r[0] as u32);
    if frozen {
        said.push(format!("weather {prev:08x}->{next:08x} already frozen (left as it is)"));
    } else {
        call("_SET_WEATHER_TYPE_FROZEN", SET_WEATHER_TYPE_FROZEN, &[1])?;
        st.weather = true;
        said.push(format!("weather {prev:08x}->{next:08x} frozen"));
    }
    if crate::noon::ENABLED.load(Relaxed) {
        said.push(format!("clock held at {:02}:00 by noon", crate::noon::HOUR.load(Relaxed)));
    } else {
        said.push("clock not held (noon off)".into());
    }
    if cfg.hold_exposure {
        said.push(exposure_on(st));
    }
    log("world_freeze_on", said.join(", "));
    Ok(())
}

/// The exposure hold (UNVERIFIED). A missing native only skips it; a fault is a fault.
fn exposure_on(st: &mut St) -> String {
    let (Some(set), Some(clear)) = (crate::vise_link::resolve(TC_SET), crate::vise_link::resolve(TC_CLEAR)) else {
        if !st.exposure_logged {
            st.exposure_logged = true;
            return format!("exposure not held ({TC_SET} not offered by this VISE; needs a VISE after 0.3.2)");
        }
        return "exposure not held".into();
    };
    let var = l::joaat(EXPOSURE_VAR);
    let game = crate::vise_link::resolve(TC_GET).and_then(|g| call("_GET_TIMECYCLE_VAR", g, &[u64::from(var)]).ok()).map(f32_ret);
    match call("_SET_TIMECYCLE_VAR_OVERRIDE", set, &[u64::from(var), f32_arg(0.0)]) {
        Ok(r) if r[0] as u8 != 0 => {
            st.exposure = Some((clear, var));
            format!("exposure held ({EXPOSURE_VAR} 0, game had {})", game.map_or("unread".into(), |v| format!("{v:.2}")))
        }
        Ok(_) => format!("exposure not held ({EXPOSURE_VAR} refused: unknown name or no free override slot)"),
        Err(f) => format!("exposure not held ({} {})", f.name(), f.detail()),
    }
}

/// Puts back what was set, in reverse order; each step on its own, so one failure does not keep the rest.
fn off(st: &mut St, why: &str) {
    let mut said = vec![why.to_string()];
    if let Some((clear, var)) = st.exposure.take() {
        said.push(match call("_CLEAR_TIMECYCLE_VAR_OVERRIDE", clear, &[u64::from(var)]) {
            Ok(_) => "exposure given back".into(),
            Err(f) => format!("exposure NOT given back ({} {})", f.name(), f.detail()),
        });
    }
    if std::mem::take(&mut st.weather) {
        said.push(match call("_SET_WEATHER_TYPE_FROZEN", SET_WEATHER_TYPE_FROZEN, &[0]) {
            Ok(_) => "weather unfrozen".into(),
            Err(f) => format!("weather NOT unfrozen ({} {})", f.name(), f.detail()),
        });
    }
    if let Some(before) = st.scale.take() {
        let s = l::restore_scale(before);
        said.push(match call("SET_TIME_SCALE", SET_TIME_SCALE, &[f32_arg(s)]) {
            Ok(_) => format!("time_scale back to {s:.2}"),
            Err(f) => format!("time_scale NOT put back ({} {})", f.name(), f.detail()),
        });
    }
    st.on = false;
    st.slow = None;
    SLOW.store(0, Relaxed);
    log("world_freeze_off", said.join(", "));
}

fn fail(st: &mut St, f: Bad) {
    DISABLED.store(true, Relaxed);
    log("world_freeze_fault", format!("{}: {}; putting everything back, freeze off for this session", f.name(), f.detail()));
    off(st, "fault");
}

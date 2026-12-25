//! The card capture's photo session, title side (owner 12-10: captures need "a bright area with good lighting for
//! consistent photos"; spot: Southpoint Airfield). Pure logic and its tests: `photo_spot_logic`.
//!
//! `card_capture_session = on` (default off; card capture itself must be on too): when the card capture would start
//! (menu open, owner idle past `card_capture_idle_s`, preview copy dressed, something left to capture), the player is
//! checked (refused, and logged, in a vehicle, not on foot, wanted, in a cutscene, faded out, in a player switch, with
//! control off, dead, ragdoll, falling, in the air or in water), their place remembered, and they are taken to the spot:
//! frozen, held over it while its collision streams in (Kerosene teleport.cpp, MIT: the probe from 1000 m down, the
//! hold heights 40, 140, 8, 280, ... m; or held at the exact spot when its height is known), the streaming waited for
//! (`photo_stream_ms`, bounded), the preview copy moved there (preview_copy does it from its own script), the world
//! held (world_freeze, noon) and the weather set to `photo_weather`; then the capture runs. On any owner input, the
//! capture finishing or pausing, or a fault: the weather and the world are given back, the player and the copy put back
//! exactly (position, heading), held until the collision there loaded, let go, and watched for 2.5 s.
//! Events: `photo_session_*` in villain-wear.log and the probe log.
//!
//! The spot: `photo_spot = x,y[,z]` and `photo_heading` (degrees) in villain-wear-render.txt, or
//! villain-wear-photo-spot.txt beside the DLL (the Looks tab's "Set photo spot"; also written once by the first live
//! ground find so later sessions go straight to the found height).
//!
//! Natives (hashes: VISE docs/natives-verified-1.0.2.1.md and re-deep, Kerosene sdk natives.h), every call inside
//! `guard::guarded`. UNVERIFIED in this game: the screen fade pair (_INITIATE / _REVOKE_SCREEN_FADE_OUT, args past the
//! first two unknown; `photo_fade` defaults off for that reason), IS_PLAYER_CONTROL_ON's argument (the player index)
//! and its use as the mission check (no mission-flag native is known), the weather restore through
//! GET / SET_CURR_WEATHER_STATE, the copy keeping its place when moved while frozen, the heading's unit (radians per
//! VISE; the player's own value is put back unchanged either way).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::sync::Mutex;

use crate::photo_spot_logic as l;
use crate::preview_copy::{handle_args, now_ms, player, H};
use crate::vise_link::invoke;

use crate::nat;

/// `card_capture_session = on`.
static ON: AtomicBool = AtomicBool::new(false);
/// UI thread: the card capture wants the session, and when it last said so (ms, `preview_copy::now_ms`).
static WANT: AtomicBool = AtomicBool::new(false);
static WANT_AT: AtomicU64 = AtomicU64::new(0);
/// The UI's word is this old at most (the menu closed, the UI loop stopped: not wanted).
const WANT_FRESH_MS: u64 = 500;
/// The player and the copy stand at the spot, the world is held: the capture may run.
static READY: AtomicBool = AtomicBool::new(false);
static SET_REQ: AtomicBool = AtomicBool::new(false);
/// The copy move asked last (preview_copy acknowledges it).
static MOVE_SEQ: AtomicU32 = AtomicU32::new(0);
static NOTES: Mutex<Vec<(String, bool)>> = Mutex::new(Vec::new());
static SESSION: Mutex<Option<St>> = Mutex::new(None);
const FADE_ID_NAME: &str = "villain_wear_photo_session";

struct St {
    s: l::Session,
    weather: Option<(u32, u32, f32)>,
}

struct Fault(&'static str, String);

fn call(name: &'static str, hash: u64, args: &[u64]) -> Result<[u64; 4], Fault> {
    match crate::guard::guarded(|| invoke(hash, args)) {
        Ok(Some(r)) => Ok(r),
        Ok(None) => Err(Fault(name, "refused by VISE".into())),
        Err(f) => Err(Fault(name, format!("fault {:#x} at {:#x}", f.code, f.address))),
    }
}

fn read_bool(name: &'static str, hash: u64, args: &[u64]) -> Result<bool, Fault> {
    call(name, hash, args).map(|r| r[0] & 1 == 1)
}

fn f32_arg(v: f32) -> u64 {
    u64::from(v.to_bits())
}

/// A packed 16-byte Vector3: two cells, x | y << 32 and z | w << 32.
fn v3(p: [f32; 3]) -> [u64; 2] {
    [u64::from(p[0].to_bits()) | (u64::from(p[1].to_bits()) << 32), u64::from(p[2].to_bits())]
}

fn log(ev: &str, detail: String) {
    crate::log(&format!("{ev}: {detail}"));
    crate::probe_live::emit_ext(ev, &[("detail", detail)]);
}

fn tell(s: &str, good: bool) {
    if let Ok(mut n) = NOTES.lock() {
        if n.len() < 8 {
            n.push((s.to_string(), good));
        }
    }
}

/// UI thread: the menu's notices from here (the Set photo spot result).
pub fn take_notes() -> Vec<(String, bool)> {
    NOTES.lock().map(|mut n| std::mem::take(&mut *n)).unwrap_or_default()
}

/// Main thread at load (lib.rs, after `world_freeze::configure`).
pub fn configure(cfg_text: &str) {
    let (cfg, warnings) = l::Config::parse(cfg_text);
    for w in warnings {
        crate::log(&format!("photo_spot: {w}"));
    }
    let file = match crate::read_beside(l::FILE, 4096) {
        None => None,
        Some(Err(e)) => {
            crate::log(&format!("photo_spot: {} not read: {e}", l::FILE));
            None
        }
        Some(Ok(t)) => {
            let f = l::SpotFile::parse(&t);
            if f.is_none() {
                crate::log(&format!("photo_spot: {} not understood; the config's spot is used", l::FILE));
            }
            f
        }
    };
    let (spot, source) = l::effective(cfg.spot, file);
    crate::log(&format!(
        "photo_spot: session {} (card_capture_session = on|off); spot ({:.2}, {:.2}, {}) heading {:.1} deg from {source}; fade {} (UNVERIFIED natives); weather {}; stream wait {} ms",
        if cfg.session { "ON" } else { "off" },
        spot.x,
        spot.y,
        spot.z.map_or("find the ground".into(), |z| format!("{z:.2}")),
        spot.heading_deg,
        if cfg.fade { "on" } else { "off" },
        cfg.weather,
        cfg.stream_ms
    ));
    ON.store(cfg.session, Release);
    if let Ok(mut g) = SESSION.lock() {
        *g = Some(St { s: l::Session::new(cfg, spot, source), weather: None });
    }
}

/// UI thread (card_capture::ui_tick, before the driver's step): the driver's extra gate. While the session is on and
/// not at its spot, the capture waits.
pub fn hold() -> Option<&'static str> {
    (ON.load(Relaxed) && !READY.load(Acquire)).then_some("photo_session")
}

/// UI thread (card_capture::ui_tick, after the driver's step): whether the capture wants the session now (it waits
/// for it or captures in it).
pub fn ui_side(want: bool) {
    if ON.load(Relaxed) {
        WANT.store(want, Relaxed);
        WANT_AT.store(now_ms(), Relaxed);
    }
}

/// UI thread: the Set photo spot button (the script thread reads the player's place and writes the file).
pub fn request_set() {
    SET_REQ.store(true, Relaxed);
}

/// The preview copy's next move (`preview_copy::take_move` gives it to the copy's own script).
pub(crate) static COPY_MOVE: Mutex<Option<(u32, l::Place)>> = Mutex::new(None);
/// The last move the copy took.
pub(crate) static COPY_MOVED: AtomicU32 = AtomicU32::new(0);

fn coords(h: H) -> Result<[f32; 3], Fault> {
    let r = call("GET_ENTITY_COORDS", nat::GET_ENTITY_COORDS, &[h.0, h.1, 1])?;
    let p = [f32::from_bits(r[0] as u32), f32::from_bits((r[0] >> 32) as u32), f32::from_bits(r[1] as u32)];
    if p.iter().all(|v| v.is_finite()) {
        Ok(p)
    } else {
        Err(Fault("GET_ENTITY_COORDS", "not a position".into()))
    }
}

fn place_of(h: H) -> Result<l::Place, Fault> {
    let pos = coords(h)?;
    let heading = f32::from_bits(call("GET_ENTITY_HEADING", nat::GET_ENTITY_HEADING, &handle_args(h))?[0] as u32);
    Ok(l::Place { pos, heading: if heading.is_finite() { heading } else { 0.0 } })
}

/// The ground under (x, y): the highest surface from 1000 m down, only where collision has loaded (Kerosene
/// game.cpp `groundZ`; the out pointers 16-aligned, VISE law-peds-world).
fn ground_z(x: f32, y: f32) -> Result<Option<f32>, Fault> {
    #[repr(C, align(16))]
    struct Out([f32; 4], [f32; 4]);
    let mut o = Out([0.0; 4], [0.0; 4]);
    let [a, b] = v3([x, y, 1000.0]);
    let r = call("GET_GROUND_Z_AND_NORMAL_FOR_3D_COORD", nat::GET_GROUND_Z_AND_NORMAL, &[a, b, std::ptr::addr_of_mut!(o.0) as u64, std::ptr::addr_of_mut!(o.1) as u64])?;
    Ok((r[0] & 1 == 1 && o.0[0].is_finite()).then_some(o.0[0]))
}

fn checks(me: H) -> l::Checks {
    let h = handle_args(me);
    let b = |name, hash, args: &[u64]| read_bool(name, hash, args).ok();
    let player = call("GET_PLAYER_INDEX", nat::GET_PLAYER_INDEX, &[]).map(|r| r[0] as u32 as u64).ok();
    l::Checks {
        in_vehicle: b("IS_PED_IN_ANY_VEHICLE", nat::IS_PED_IN_ANY_VEHICLE, &[h[0], h[1], 0, 0, 0]),
        on_foot: b("IS_PED_ON_FOOT", nat::IS_PED_ON_FOOT, &h),
        wanted: call("GET_PLAYER_WANTED_LEVEL", nat::GET_PLAYER_WANTED_LEVEL, &h).map(|r| r[0] as u32 as i32).ok(),
        cutscene: b("_IS_CUTSCENE_PLAYING", nat::IS_CUTSCENE_PLAYING, &[]),
        faded_out: b("IS_SCREEN_FADED_OUT", nat::IS_SCREEN_FADED_OUT, &[]),
        switching: b("IS_PLAYER_SWITCH_IN_PROGRESS", nat::IS_PLAYER_SWITCH_IN_PROGRESS, &[]),
        control_on: player.and_then(|p| b("IS_PLAYER_CONTROL_ON", nat::IS_PLAYER_CONTROL_ON, &[p])),
        dead: b("IS_ENTITY_DEAD", nat::IS_ENTITY_DEAD, &h),
        ragdoll: b("IS_PED_RAGDOLL", nat::IS_PED_RAGDOLL, &h),
        falling: b("IS_PED_FALLING", nat::IS_PED_FALLING, &h),
        in_air: b("IS_ENTITY_IN_AIR", nat::IS_ENTITY_IN_AIR, &h),
        in_water: b("IS_ENTITY_IN_WATER", nat::IS_ENTITY_IN_WATER, &h),
        model_busy: crate::model_swap::busy(),
    }
}

fn fade_id() -> u64 {
    u64::from(crate::world_freeze_logic::joaat(FADE_ID_NAME))
}

fn weather_state() -> Result<(u32, u32, f32), Fault> {
    #[repr(C, align(16))]
    struct Out([u32; 4], [u32; 4], [f32; 4]);
    let mut o = Out([0; 4], [0; 4], [0.0; 4]);
    call("GET_CURR_WEATHER_STATE", nat::GET_CURR_WEATHER_STATE, &[std::ptr::addr_of_mut!(o.0) as u64, std::ptr::addr_of_mut!(o.1) as u64, std::ptr::addr_of_mut!(o.2) as u64])?;
    Ok((o.0[0], o.1[0], o.2[0]))
}

/// Carries out one action. The player's handle is read once per tick.
fn act(st: &mut St, me: H, a: &l::Act) -> Result<(), Fault> {
    let h = handle_args(me);
    match a {
        l::Act::Hold(on) => {
            call("FREEZE_ENTITY_POSITION", nat::FREEZE_ENTITY_POSITION, &[h[0], h[1], *on as u64])?;
            if !on {
                let [a, b] = v3([0.0; 3]);
                call("SET_ENTITY_VELOCITY", nat::SET_ENTITY_VELOCITY, &[h[0], h[1], a, b])?;
            }
        }
        l::Act::Put(p) => {
            let [a, b] = v3(p.pos);
            // Kerosene game::teleport: (e, p, FALSE, FALSE, FALSE, FALSE, -1.0f)
            call("SET_ENTITY_COORDS", nat::SET_ENTITY_COORDS, &[h[0], h[1], a, b, 0, 0, 0, 0, f32_arg(-1.0)])?;
            call("SET_ENTITY_HEADING", nat::SET_ENTITY_HEADING, &[h[0], h[1], f32_arg(p.heading)])?;
        }
        l::Act::Collision(p) => {
            let [a, b] = v3(*p);
            call("REQUEST_COLLISION_AT_COORD", nat::REQUEST_COLLISION_AT_COORD, &[a, b])?;
        }
        l::Act::MoveCopy(p) => {
            let seq = MOVE_SEQ.fetch_add(1, Relaxed) + 1;
            if let Ok(mut m) = COPY_MOVE.lock() {
                *m = Some((seq, *p));
            }
        }
        l::Act::FadeOut => {
            // UNVERIFIED: cells 3..8 (p2..p7) unknown, passed as 0 (VISE cam-hud-streaming-1.0.2.1.md)
            call("_INITIATE_SCREEN_FADE_OUT", nat::INITIATE_SCREEN_FADE_OUT, &[fade_id(), 500, 0, 0, 0, 0, 0, 0])?;
        }
        l::Act::FadeIn => {
            call("_REVOKE_SCREEN_FADE_OUT", nat::REVOKE_SCREEN_FADE_OUT, &[fade_id(), 500, 0])?;
        }
        l::Act::World(on) => {
            crate::world_freeze::SESSION.store(*on, Relaxed);
            crate::noon::SESSION.store(*on, Relaxed);
        }
        l::Act::WeatherClear => {
            let before = weather_state()?;
            st.weather = Some(before);
            let w = u64::from(crate::world_freeze_logic::joaat(&st.s.cfg.weather));
            // VISE photo_mode_director.luau: (hash, hash, 0.0, true)
            call("SET_CURR_WEATHER_STATE", nat::SET_CURR_WEATHER_STATE, &[w, w, f32_arg(0.0), 1])?;
            log("photo_session_weather", format!("{} set (was {:08x}->{:08x} at {:.2})", st.s.cfg.weather, before.0, before.1, before.2));
        }
        l::Act::WeatherBack => {
            if let Some((p, n, t)) = st.weather.take() {
                call("SET_CURR_WEATHER_STATE", nat::SET_CURR_WEATHER_STATE, &[u64::from(p), u64::from(n), f32_arg(t), 1])?;
                log("photo_session_weather", format!("back to {p:08x}->{n:08x} at {t:.2} (UNVERIFIED: exact)"));
            }
        }
        l::Act::Ready(r) => READY.store(*r, Release),
        l::Act::SaveSpot(spot) => {
            let f = l::SpotFile { source: l::Source::GroundFind, spot: *spot };
            save_file(f, "photo_session_spot_saved");
        }
        l::Act::Log(ev, d) => log(ev, d.clone()),
    }
    Ok(())
}

/// Writes the spot file off the script thread.
fn save_file(f: l::SpotFile, ev: &'static str) {
    let text = f.format();
    let detail = format!("({:.2}, {:.2}, {:.2}) heading {:.1} deg -> {}", f.spot.x, f.spot.y, f.spot.z.unwrap_or(0.0), f.spot.heading_deg, l::FILE);
    let _ = std::thread::Builder::new().name("vw-photo-spot".into()).spawn(move || {
        let ok = crate::write_beside_atomic(l::FILE, &text);
        log(ev, format!("{detail} {}", if ok { "written" } else { "NOT written" }));
    });
}

fn run(st: &mut St, me: H, now: u64, acts: Vec<l::Act>) {
    let mut batch = acts.iter();
    while let Some(a) = batch.next() {
        if let Err(f) = act(st, me, a) {
            let pending = if st.s.away() { &[][..] } else { batch.as_slice() };
            return on_fault(st, me, now, f, pending);
        }
    }
}

fn on_fault(st: &mut St, me: H, now: u64, f: Fault, pending: &[l::Act]) {
    let more = st.s.fault(now, &format!("{}: {}", f.0, f.1));
    READY.store(false, Release);
    crate::world_freeze::SESSION.store(false, Relaxed);
    crate::noon::SESSION.store(false, Relaxed);
    // the way back, best effort: each step on its own
    for m in pending.iter().chain(&more) {
        if let Err(f) = act(st, me, m) {
            log("photo_session_fault", format!("{}: {} (on the way back)", f.0, f.1));
        }
    }
}

/// Set photo spot: the player's place now, saved beside the DLL and used from the next session.
fn set_spot(st: &mut St, me: H) {
    if read_bool("IS_PED_IN_ANY_VEHICLE", nat::IS_PED_IN_ANY_VEHICLE, &[me.0, me.1, 0, 0, 0]).unwrap_or(true) {
        tell("Photo spot not set: get out of the vehicle first.", false);
        log("photo_session_set_refused", "in a vehicle (or unread)".into());
        return;
    }
    if st.s.active() {
        tell("Photo spot not set: a photo session is running.", false);
        return;
    }
    match place_of(me) {
        Ok(p) => {
            let spot = l::Spot { x: p.pos[0], y: p.pos[1], z: Some(p.pos[2]), heading_deg: p.heading.to_degrees().rem_euclid(360.0) };
            st.s.set_spot(spot, "file_set");
            save_file(l::SpotFile { source: l::Source::Set, spot }, "photo_session_spot_set");
            tell(&format!("Photo spot set: {:.1}, {:.1}, {:.1}, facing {:.0} deg", spot.x, spot.y, p.pos[2], spot.heading_deg), true);
        }
        Err(f) => {
            tell("Photo spot not set: the position could not be read.", false);
            log("photo_session_set_refused", format!("{}: {}", f.0, f.1));
        }
    }
}

/// Script thread (VISE tick), before noon and world_freeze.
pub fn tick() {
    let Ok(mut g) = SESSION.try_lock() else { return };
    let Some(st) = g.as_mut() else { return };
    let Some(me) = player() else { return };
    let now = now_ms();
    if SET_REQ.swap(false, Relaxed) {
        set_spot(st, me);
    }
    if !ON.load(Relaxed) {
        return;
    }
    let want = WANT.load(Relaxed) && now.saturating_sub(WANT_AT.load(Relaxed)) <= WANT_FRESH_MS;
    let mut i = l::In { now, want, ..l::In::default() };
    if st.s.needs_start(now, want) {
        i.start = Some(match l::refusal(&checks(me)) {
            Some(why) => Err(why),
            None => place_of(me).map_err(|_| "position_unread"),
        });
    }
    if st.s.active() {
        if let Some((x, y)) = st.s.probe_xy() {
            match ground_z(x, y) {
                Ok(z) => i.probe = z,
                Err(f) => return on_fault(st, me, now, f, &[]),
            }
        }
        i.loaded = read_bool("HAS_COLLISION_LOADED_AROUND_ENTITY", nat::HAS_COLLISION_LOADED_AROUND_ENTITY, &handle_args(me)).unwrap_or(false);
        if st.s.cfg.fade {
            i.faded_out = read_bool("IS_SCREEN_FADED_OUT", nat::IS_SCREEN_FADED_OUT, &[]).unwrap_or(false);
        }
        i.copy_moved = COPY_MOVED.load(Acquire) == MOVE_SEQ.load(Relaxed) && MOVE_SEQ.load(Relaxed) != 0;
        i.freeze_on = crate::world_freeze::HELD.load(Relaxed);
        i.player_z = coords(me).ok().map(|p| p[2]);
    }
    let acts = st.s.step(&i);
    run(st, me, now, acts);
}

//! Animations on the preview copy (findings/CN-animations-and-wheel.md s A, D2). The Animations tab says which entry it
//! wants (`cac_core::anims` shared state); this runs `cac_core::anims::Machine` on the title's script thread, from the
//! preview copy's own script tick (the copy is touched only from its owner script, preview_copy.rs), and never on the
//! player.
//!
//! Natives (VISE docs re-deep/ped-flags-anims-tasks-1.0.2.1.md s5, MIT; all UNVERIFIED in the title by us): dict / clip
//! are JOAAT32 hashes in one cell each; an entity is 2 cells; PLAY_ENTITY_SCRIPTED_ANIM takes a pointer to a raw 0x90
//! byte ScriptedAnimParams. Every call is fault-guarded and logged as `anim_*` probe events; every wait is bounded by
//! the machine (load 5 s, play check 1.5 s).
//!
//! The copy stands frozen (FREEZE_ENTITY_POSITION, preview_copy setup). Config `anim_unfreeze = auto|always|never`
//! (default never since run 38, owner 12-11: the unfrozen copy has collision off, sank and was snapped back by the
//! place hold, and auto played every clip twice): auto plays frozen and, if IS_ENTITY_PLAYING_ANIM does not say yes in
//! 1.5 s, unfreezes the copy with gravity off, holds it where it stood (SET_ENTITY_COORDS_NO_OFFSET when it drifts) and
//! plays again; stopping freezes it again at that place. Each clip is played ONCE (`anim_play play_n=1`), then checked
//! at most every 2 s (`anim_playing still=true phase=..`); it is never replayed.
//!
//! Params: Menyoo's 0x90-byte layout (`cac_core::anims::scripted_anim_params`, evidence there). Up to r18g the VISE
//! s5.2 order was used, which the title read as start phase 8, rate -8, filter 0xFFFFFFFF, duration 0: the run 38
//! "jittery, like constantly restarting" clips.
//!
//! The list file: config `anims_file` (default `villain-wear-anims.tsv` beside the DLL). Favourites:
//! `villain-wear-anims.txt` beside the DLL. Extra categories are enabled only when an external add-on requests them.

use std::sync::Mutex;

use cac_core::anims::{self, AnimHost, Clip, Host, Machine, Unfreeze};

use crate::preview_copy::{ent_bool, H};

use crate::nat;

const LIST_FILE: &str = "villain-wear-anims.tsv";
const FAV_FILE: &str = "villain-wear-anims.txt";
const MINUS_ONE: u64 = 0xBF80_0000; // -1.0f
/// STOP_ENTITY_ANIM blend out (f32).
const STOP_BLEND: f32 = 8.0;
/// Hold place: put the copy back when it moved more than this (m).
const DRIFT_M: f32 = 0.05;

static MACHINE: Mutex<Machine> = Mutex::new(Machine::new(Unfreeze::Never));
/// Ped handle `MACHINE` is currently driving (so switching between the preview copy and the Mandy parlor copy
/// stops/resets cleanly and replays `STILL_FEMALE` on the active visible ped).
static LAST_PED: Mutex<Option<H>> = Mutex::new(None);
/// Where the copy stood (GET_ENTITY_COORDS cells + GET_ENTITY_HEADING bits) when it was unfrozen.
static HELD_AT: Mutex<Option<([u64; 2], u32)>> = Mutex::new(None);

/// ScriptedAnimParams, 0x90 bytes (VISE s5.2). Kept in a static: the title gets a native pointer that stays valid.
#[repr(C, align(16))]
struct Params([u8; anims::PARAMS_LEN]);
static PARAMS: Mutex<Params> = Mutex::new(Params([0; anims::PARAMS_LEN]));

fn note(what: &str, detail: String) {
    crate::probe_live::emit_ext(what, &[("detail", detail)]);
}

/// Reads the list and favourites (worker thread, once, from probe_live::configure).
pub fn configure(cfg_text: &str, copy_on: bool) {
    let off = crate::probe_logic::config_value(cfg_text, "nails_pose").is_some_and(|v| v.eq_ignore_ascii_case("off"));
    NAILS_POSE_ON.store(!off, std::sync::atomic::Ordering::Relaxed);
    let v = |k: &str| crate::probe_logic::config_value(cfg_text, k);
    let extra = crate::addon_host::unlock_extra_anims();
    let unfreeze = v("anim_unfreeze").map(Unfreeze::parse).unwrap_or_default();
    if let Ok(mut m) = MACHINE.lock() {
        m.unfreeze = unfreeze;
    }
    let name = v("anims_file").filter(|s| !s.is_empty()).unwrap_or(LIST_FILE);
    let loaded = if std::path::Path::new(name).is_absolute() {
        std::fs::read_to_string(name).ok().filter(|t| t.len() <= 4 << 20)
    } else {
        crate::read_data_or_builtin(name, 4 << 20)
    };
    let (entries, list_note) = match loaded {
        Some(t) => {
            let (e, w) = anims::parse_tsv(&t);
            let n = if w.is_empty() { String::new() } else { format!("{} rows skipped ({})", w.len(), w[0]) };
            (e, n)
        }
        None => (vec![], format!("No animation list: put the list beside the DLL as {LIST_FILE} (or set anims_file).")),
    };
    crate::log(&format!("anims: {} entries from {name}, extra {}, unfreeze {unfreeze:?}{}", entries.len(), if extra { "on" } else { "off" }, if list_note.is_empty() { String::new() } else { format!("; {list_note}") }));
    anims::install(entries, list_note, crate::beside(FAV_FILE), extra);
    anims::lock().host = if copy_on { Host::Waiting } else { Host::Off };
}

/// The natives on one ped. `wheel`: the PLAYER, for the animation wheel (anim_wheel.rs): never frozen, unfrozen or
/// held in place, and its events are logged as `anim_wheel_*`.
pub(crate) struct Game {
    pub(crate) h: H,
    pub(crate) wheel: bool,
}

impl AnimHost for Game {
    fn request_dict(&mut self, dict: u32) -> bool {
        nat::call(nat::REQUEST_ANIM_DICT, &[u64::from(dict)]).is_some()
    }
    fn dict_loaded(&mut self, dict: u32) -> Option<bool> {
        nat::call(nat::HAS_ANIM_DICT_LOADED, &[u64::from(dict)]).map(|r| r[0] & 1 == 1)
    }
    fn remove_dict(&mut self, dict: u32) {
        let _ = nat::call(nat::REMOVE_ANIM_DICT, &[u64::from(dict)]);
    }
    fn play(&mut self, c: &Clip) -> bool {
        let Ok(mut p) = PARAMS.lock() else { return false };
        // upper body: +0x40 bit 0 (secondary slot; Menyoo and VISE s5.2 agree)
        p.0 = anims::scripted_anim_params(c);
        // a held pose (nails, makeup) starts at its last frame (owner 12-12: "getting into the animation is VERY slow":
        // the clip played through from the start before it held)
        if is_pose(c) {
            p.0[0x10..0x14].copy_from_slice(&POSE_START.to_le_bytes());
        }
        let ptr = p.0.as_ptr() as u64;
        nat::call(nat::PLAY_ENTITY_SCRIPTED_ANIM, &[self.h.0, self.h.1, ptr]).is_some()
    }
    fn stop(&mut self, c: &Clip) {
        let _ = nat::call(nat::STOP_ENTITY_ANIM, &[self.h.0, self.h.1, u64::from(c.dict), u64::from(c.clip), u64::from(STOP_BLEND.to_bits())]);
    }
    fn is_playing(&mut self, c: &Clip) -> Option<bool> {
        // taskFlag bit 0 must be set (VISE s5.1)
        nat::call(nat::IS_ENTITY_PLAYING_ANIM, &[self.h.0, self.h.1, u64::from(c.dict), u64::from(c.clip), 1]).map(|r| r[0] & 1 == 1)
    }
    fn phase(&mut self, c: &Clip) -> Option<f32> {
        nat::call(nat::GET_ENTITY_ANIM_CURRENT_TIME, &[self.h.0, self.h.1, u64::from(c.dict), u64::from(c.clip)]).map(|r| f32::from_bits(r[0] as u32))
    }
    fn set_frozen(&mut self, frozen: bool) -> bool {
        if self.wheel {
            return false;
        }
        let h = self.h;
        let Ok(mut at) = HELD_AT.lock() else { return false };
        if !frozen {
            let Some(pos) = nat::call(nat::GET_ENTITY_COORDS, &[h.0, h.1, 1]) else { return false };
            let hdg = nat::call(nat::GET_ENTITY_HEADING, &[h.0, h.1]).map_or(0, |r| r[0] as u32);
            *at = Some(([pos[0], pos[1]], hdg));
            let _ = nat::call(nat::SET_ENTITY_HAS_GRAVITY, &[h.0, h.1, 0]);
            ent_bool(nat::FREEZE_ENTITY_POSITION, h, false);
            return true;
        }
        if let Some((p, hdg)) = at.take() {
            let _ = nat::call(nat::SET_ENTITY_COORDS_NO_OFFSET, &[h.0, h.1, p[0], p[1], 1, 1, 0, MINUS_ONE]);
            let _ = nat::call(nat::SET_ENTITY_HEADING, &[h.0, h.1, u64::from(hdg)]);
        }
        ent_bool(nat::FREEZE_ENTITY_POSITION, h, true);
        let _ = nat::call(nat::SET_ENTITY_HAS_GRAVITY, &[h.0, h.1, 1]);
        true
    }
    fn hold_place(&mut self) {
        if self.wheel {
            return;
        }
        let h = self.h;
        let Ok(at) = HELD_AT.lock() else { return };
        let Some((p, hdg)) = *at else { return };
        let Some(now) = nat::call(nat::GET_ENTITY_COORDS, &[h.0, h.1, 1]) else { return };
        let f = |c: u64, hi: bool| f32::from_bits(if hi { (c >> 32) as u32 } else { c as u32 });
        let d = [f(now[0], false) - f(p[0], false), f(now[0], true) - f(p[0], true), f(now[1], false) - f(p[1], false)];
        if d.iter().map(|x| x * x).sum::<f32>() > DRIFT_M * DRIFT_M {
            let _ = nat::call(nat::SET_ENTITY_COORDS_NO_OFFSET, &[h.0, h.1, p[0], p[1], 1, 1, 0, MINUS_ONE]);
        }
        if let Some(cur_h) = nat::call(nat::GET_ENTITY_HEADING, &[h.0, h.1]).map(|r| f32::from_bits(r[0] as u32)) {
            let want_h = f32::from_bits(hdg);
            if (cur_h - want_h).abs() > 0.5 {
                let _ = nat::call(nat::SET_ENTITY_HEADING, &[h.0, h.1, u64::from(hdg)]);
            }
        }
    }
    fn log(&mut self, ev: &str, detail: String) {
        if self.wheel {
            note(&format!("anim_wheel_{}", ev.trim_start_matches("anim_")), detail);
            return;
        }
        note(ev, detail);
    }
}

/// From the preview copy's script tick while the copy stands, is shown and its script runs (`h` = the copy).
/// The nail pose (owner 12-11: nail cards showed a clenched fist at her side): while the Nails category is open in
/// the menu (`NAILS_TAB`) or the card capture works through its Nails block (`NAILS_CAPTURE`), the copy holds a
/// hands-forward pose instead of the tab's animation, frozen at its last frame. Women: the title's "Armchair Filenails"
/// scenario base clip (both hands in front of the chest); men: "Stand Cellphone #1" (one hand forward). Clips from
/// villain-wear-anims-v2.tsv; both UNVERIFIED in the title. Config `nails_pose = off` switches it off.
pub static NAILS_TAB: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static NAILS_CAPTURE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static NAILS_POSE_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
const NAILS_FEMALE: Clip = Clip { dict: 0xd359_4413, clip: 0x44e2_1c90, looped: false, upper: false };
const NAILS_MALE: Clip = Clip { dict: 0x3bf8_249c, clip: 0x44e2_1c90, looped: false, upper: false };

/// Start phase of a held pose (0..1 of the clip).
const POSE_START: f32 = 0.97;

/// Still standing pose for card captures (owner 12-12: keep the preview copy completely still in the same position
/// for every capture, preventing idle sway and `base_never_settles`). Uses the full-length standing mirror clips
/// ("Mirror Tall (Female A)" / "Mirror Tall (Male A)", findings/CN-anims/villain-wear-anims-v2.tsv), held at
/// `POSE_START`. Nails capture overrides this with `NAILS_CAPTURE`. Switched off with `nails_pose = off`.
pub static CAPTURE_STILL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
const STILL_FEMALE: Clip = Clip { dict: 0xd5f4_651f, clip: 0x44e2_1c90, looped: false, upper: false };
const STILL_MALE: Clip = Clip { dict: 0x0dbc_d947, clip: 0x44e2_1c90, looped: false, upper: false };

fn is_pose(c: &Clip) -> bool {
    [NAILS_FEMALE, NAILS_MALE, MAKEUP_FEMALE, MAKEUP_MALE, STILL_FEMALE, STILL_MALE]
        .iter()
        .any(|p| p.dict == c.dict && p.clip == c.clip)
}

fn capture_still_pose() -> Option<Clip> {
    use std::sync::atomic::Ordering::Relaxed;
    let on = NAILS_POSE_ON.load(Relaxed) && CAPTURE_STILL.load(Relaxed);
    on.then(|| if crate::probe_logic::edited_body() == Some(cac_core::Gender::Male) { STILL_MALE } else { STILL_FEMALE })
}

fn nails_pose() -> Option<Clip> {
    use std::sync::atomic::Ordering::Relaxed;
    // Standing Mirror Tall keeps the left hand relaxed and fully unobstructed at the ped's side (proven sharp on
    // hand/knuckle cards); seated Armchair Filenails (0xd359_4413) splayed both hands 0.48 m apart across her lap/sides.
    let on = NAILS_POSE_ON.load(Relaxed) && (NAILS_TAB.load(Relaxed) || NAILS_CAPTURE.load(Relaxed));
    on.then(|| if crate::probe_logic::edited_body() == Some(cac_core::Gender::Male) { STILL_MALE } else { STILL_FEMALE })
}

/// The makeup pose (owner 12-11: the copy "randomly jostling around" in the makeup view): while the Makeup category is
/// open (`MAKEUP_TAB`), the copy holds a mirror pose instead of the tab's animation, the same way as the nail pose.
/// Women: "Mirror Oversink Lipstick" scenario base clip; men: "Mirror Tall" (men have no lipstick scenario). Clips from
/// findings/CN-anims/villain-wear-anims-v2.tsv; UNVERIFIED in the title. Switched off with the nail pose (`nails_pose = off`).
pub static MAKEUP_TAB: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
const MAKEUP_FEMALE: Clip = Clip { dict: 0x80ef_62d1, clip: 0x44e2_1c90, looped: false, upper: false };
const MAKEUP_MALE: Clip = Clip { dict: 0x0dbc_d947, clip: 0x44e2_1c90, looped: false, upper: false };

fn makeup_pose() -> Option<Clip> {
    use std::sync::atomic::Ordering::Relaxed;
    let on = NAILS_POSE_ON.load(Relaxed) && MAKEUP_TAB.load(Relaxed);
    on.then(|| if crate::probe_logic::edited_body() == Some(cac_core::Gender::Male) { MAKEUP_MALE } else { MAKEUP_FEMALE })
}

/// Grillz shop mouth-open facial expression (ExtendedShops v1.1.2, GPL-3.0, `kept_styles_face_camera.cpp`):
/// Holds the steady mirror face pose on the body while driving the in-title shop facial clip via
/// `PED::PLAY_FACIAL_ANIM` (intro -> loop -> outro) so the ped opens their mouth and shows their teeth.
pub static GRILLZ_TAB: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn grillz_pose() -> Option<Clip> {
    use std::sync::atomic::Ordering::Relaxed;
    let on = NAILS_POSE_ON.load(Relaxed) && GRILLZ_TAB.load(Relaxed);
    on.then(|| if crate::probe_logic::edited_body() == Some(cac_core::Gender::Male) { MAKEUP_MALE } else { MAKEUP_FEMALE })
}

struct GrillzMouthState {
    open: bool,
    next_ms: u64,
    ped: Option<H>,
    dict: u32,
    outro: u32,
}

static GRILLZ_MOUTH: Mutex<GrillzMouthState> = Mutex::new(GrillzMouthState {
    open: false,
    next_ms: 0,
    ped: None,
    dict: 0,
    outro: 0,
});

fn play_facial(h: H, clip: u32, dict: u32) {
    let _ = nat::call(nat::PLAY_FACIAL_ANIM, &[h.0, h.1, clip as u64, dict as u64]);
}

fn grillz_mouth_tick(h: H, now: u64) {
    let want = GRILLZ_TAB.load(std::sync::atomic::Ordering::Relaxed) && (h.0 | h.1) != 0;
    let Ok(mut st) = GRILLZ_MOUTH.try_lock() else { return };
    if !want {
        if st.open {
            st.open = false;
            if let Some(p) = st.ped.take() {
                if (p.0 | p.1) != 0 && st.dict != 0 && st.outro != 0 {
                    play_facial(p, st.outro, st.dict);
                }
            }
        }
        return;
    }
    if now < st.next_ms {
        return;
    }
    st.next_ms = now.saturating_add(200);
    let male = crate::probe_logic::edited_body() == Some(cac_core::Gender::Male);
    let (dict, intro, loop_clip, outro) = if male {
        (0x151C_F4DBu32, 0x5C84_FC6Cu32, 0x67EA_706Du32, 0x02CC_121Du32)
    } else {
        (0x5AAF_78B4u32, 0xC133_C6BCu32, 0x7431_C6D6u32, 0x5E11_65D5u32)
    };
    let loaded = nat::call(nat::HAS_ANIM_DICT_LOADED, &[dict as u64]).is_some_and(|r| r[0] != 0);
    if !loaded {
        let _ = nat::call(nat::REQUEST_ANIM_DICT, &[dict as u64]);
        return;
    }
    if !st.open || st.ped != Some(h) || st.dict != dict {
        play_facial(h, intro, dict);
        st.open = true;
        st.ped = Some(h);
        st.dict = dict;
        st.outro = outro;
        return;
    }
    let playing = |clip: u32| {
        nat::call(nat::IS_ENTITY_PLAYING_ANIM, &[h.0, h.1, dict as u64, clip as u64, 3]).is_some_and(|r| r[0] != 0)
    };
    if !playing(intro) && !playing(loop_clip) {
        play_facial(h, loop_clip, dict);
    }
}

fn grillz_mouth_release(present: Option<H>) {
    if let Ok(mut st) = GRILLZ_MOUTH.lock() {
        if st.open {
            st.open = false;
            if let Some(p) = present.or(st.ped) {
                if (p.0 | p.1) != 0 && st.dict != 0 && st.outro != 0 {
                    play_facial(p, st.outro, st.dict);
                }
            }
        }
        st.ped = None;
    }
}

/// A held pose (nail, capture still, grillz or makeup) is wanted on the copy now.
pub fn pose_wanted() -> bool {
    nails_pose().or_else(capture_still_pose).or_else(grillz_pose).or_else(makeup_pose).is_some()
}

/// The Face view's hold clears the copy's tasks only when no held pose is wanted: CLEAR_PED_TASKS_IMMEDIATELY also
/// stops the pose clip, which is never played again (12-14 recovery run: `copy_face_hold held`, then
/// `anim_not_playing ... not played again`; the copy swayed at idle and the face base never settled).
pub fn face_hold_clears_tasks(pose_wanted: bool) -> bool {
    !pose_wanted
}

/// True when no held capture/salon pose is wanted, OR the wanted held pose has settled (Playing or Failed) on `h`.
/// Prevents `section_cam::HOLD` from latching onto old bone positions before `STILL_FEMALE` or `NAILS_FEMALE` loads
/// and blends onto the active ped.
pub fn pose_settled(h: H) -> bool {
    let Some(want) = nails_pose().or_else(capture_still_pose).or_else(grillz_pose).or_else(makeup_pose) else {
        return true;
    };
    let Ok(last) = LAST_PED.try_lock() else { return true };
    if *last != Some(h) {
        return false;
    }
    let Ok(m) = MACHINE.try_lock() else { return true };
    match m.phase {
        anims::Phase::Playing { c, .. } | anims::Phase::Failed { c, .. } => c == want,
        _ => false,
    }
}

pub fn tick(h: H, now: u64) {
    let want = {
        let mut s = anims::lock();
        s.host = Host::Ready;
        s.want.and_then(|i| s.entries.get(i).map(|e| e.clip_ref()))
    };
    let want = nails_pose().or_else(capture_still_pose).or_else(grillz_pose).or_else(makeup_pose).or(want);
    let Ok(mut m) = MACHINE.try_lock() else { return };
    if let Ok(mut last) = LAST_PED.try_lock() {
        if *last != Some(h) {
            if let Some(prev) = *last {
                if m.phase != anims::Phase::Idle || !m.held().is_empty() {
                    let present = (prev.0 | prev.1) != 0;
                    m.release(present, &mut Game { h: prev, wheel: false });
                }
            }
            if let Ok(mut at) = HELD_AT.try_lock() {
                *at = None;
            }
            *last = Some(h);
        }
    }
    m.tick(want, now, &mut Game { h, wheel: false });
    grillz_mouth_tick(h, now);
    anims::lock().status = m.status();
}

/// The copy goes away. `h`: it still stands (menu closing, from its script): stop and refreeze; `None`: it is gone,
/// only the dictionaries are released.
pub fn release(h: Option<H>) {
    let prev = LAST_PED.lock().ok().and_then(|mut g| g.take());
    grillz_mouth_release(h);
    let stop_h = h.or(prev);
    if let Ok(mut m) = MACHINE.lock() {
        if m.phase != anims::Phase::Idle || !m.held().is_empty() {
            m.release(h.is_some(), &mut Game { h: stop_h.unwrap_or((0, 0)), wheel: false });
            note("anim_released", format!("copy_present={}", h.is_some()));
        }
    }
    if let Ok(mut at) = HELD_AT.lock() {
        *at = None;
    }
    let mut s = anims::lock();
    if s.host == Host::Ready {
        s.host = Host::Waiting;
    }
    s.status = anims::Status::Idle;
}

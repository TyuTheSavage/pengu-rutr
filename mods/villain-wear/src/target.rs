//! Who the menu edits (owner 12-11): "a swap button to go between Jason/Lucia", "so player can edit both of them at
//! once and save looks for each", "It should apply instantly"; "dress and create an NPC that we just spawn in front of
//! us ... Maybe a nearest NPC option, or a 'create NPC' option", "Require a confirm on the NPC one".
//!
//! The menu (UI thread) asks for a target here; the preview copy's script tick (`preview_copy::tick`) acts on it:
//! - Me: the preview copy of the played lead, as before;
//! - Partner: a preview copy of the OTHER lead's model stands in the player's place, dressed to the other lead's own
//!   outfit; Wear writes the other lead's wardrobe and dresses their real ped (VI_GET_SECONDARY_PLAYER_PED, parked by
//!   the story system at about 4000, 4000, 2500 per findings/CQ A2) without switching the player (player_wear.rs);
//! - Nearest: the closest person within 10 m (not the player, not in a vehicle, not a story character, alive, human,
//!   the street's own population) is dressed directly; never deleted;
//! - Create(model): a person of that model is created 2.5 m in front of the player, facing them, and dressed
//!   directly; deleted when the menu closes unless the owner pressed Keep NPC (then left in the world).
//! Play as NPC hands the person to `model_swap` (CHANGE_PLAYER_PED, fresh = FALSE, the borrowed ped is never deleted;
//! Kerosene 0.10.1 "Play as Nearest NPC", findings/CQ B); Switch back is model_swap's.
//!
//! Every native here is fault-guarded (`call`) and every step is one `target_*` / `npc_*` / `swap_lead_*` probe line.
//! Natives (Kerosene sdk natives.h, MIT; VISE, MIT): GET_PED_NEARBY_PEDS 0x8173B594DC070A03 with Kerosene's managed
//! list layout (count at +0x10, handles from +0x28), IS_ENTITY_A_PED 0xD225B15A307E896E, IS_PED_A_PLAYER
//! 0x73934974EDACB3CB, IS_PED_HUMAN 0x566D8862467FF9E2, IS_PED_DEAD_OR_DYING 0x7736AFC7CCE82124, IS_PED_IN_ANY_VEHICLE
//! 0xE2DA35F466854298, GET_ENTITY_POPULATION_TYPE 0x492847A4521D779D, _GET_PERSCHAR_INDEX_FROM_PED_INDEX
//! 0xC2AFEF69CD5E1C47, VI_GET_PERSISTENT_CHARACTER 0xCFF4391AEED220A9, _GET_PERSCHAR_PED_INDEX 0x9351E011CE38F58E,
//! GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS 0x4F1ED7B7E7660CD7.
//!
//! UNVERIFIED in the title (none of this has run): the managed list layout through VISE; the argument shapes of the
//! perschar natives through VISE; that a frozen person of the world takes the collection apply; that the parked other
//! lead accepts a live apply (player_wear.rs says "saved, shown when they next appear" when it does not).

use std::sync::atomic::{AtomicBool, Ordering::*};
use std::sync::Mutex;

use crate::preview_copy::{exists, handle_args, H};
pub use crate::target_logic::Kind;
use crate::target_logic::{self as tl, Exclude, Partner, PartnerFacts, PedFacts};

use crate::nat;

/// The target the menu asked for (UI thread writes, script thread reads; the script thread falls back to Me when it
/// cannot take the target, and says why).
static WANTED: Mutex<Kind> = Mutex::new(Kind::Me);
static KEEP: AtomicBool = AtomicBool::new(false);
static PLAY: AtomicBool = AtomicBool::new(false);
/// Lines for the menu's status (text, good).
static NOTES: Mutex<Vec<(String, bool)>> = Mutex::new(Vec::new());
static STATUS: arc_swap::ArcSwapOption<Status> = arc_swap::ArcSwapOption::const_empty();

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Base {
    #[default]
    Player,
    Partner(usize),
    Stand,
}
/// The last partner resolve logged (target_partner lines are written once per change).
static LAST_PARTNER: Mutex<String> = Mutex::new(String::new());

/// What the menu shows about the target (script thread writes).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Status {
    pub copy: usize,
    pub parlor: usize,
    pub model: u64,
    pub base: Base,
    pub parked: [usize; 2],
    /// The target being edited now (None: nothing stands yet).
    pub kind: Option<Kind>,
    /// The played lead: Some(true) Jason, Some(false) Lucia, None: neither (an NPC is played) or not known.
    pub played_male: Option<bool>,
    /// A person we created and the owner kept.
    pub kept: bool,
    /// An NPC is played (model_swap).
    pub playing_other: bool,
    /// A target change is under way.
    pub busy: bool,
}

impl Status {
    pub fn key(self) -> u64 {
        self.kind.map_or(0, |kind| tl::look_key(kind, self.model))
    }

    pub fn lead_male(self) -> Option<bool> {
        self.kind.filter(|k| k.uses_copy()).and_then(|_| tl::male_of_model(self.model))
    }

    pub fn npc_model(self) -> u64 {
        if self.kind.is_some_and(|k| k.is_npc()) { self.model } else { 0 }
    }
}

pub(crate) fn emit(ev: &str, kv: &[(&str, String)]) {
    crate::probe_live::emit_ext(ev, kv);
}

pub(crate) fn tell(s: &str, good: bool) {
    if let Ok(mut n) = NOTES.lock() {
        if n.len() < 8 {
            n.push((s.to_string(), good));
        }
    }
}

fn yes(r: Option<[u64; crate::vise_link::MAX_RETURNS]>) -> Option<bool> {
    r.map(|r| r[0] & 0xFF != 0)
}

// ------------------------------------------------------------------------------------------ UI thread

/// UI thread: the selector (Me / Nearest NPC / Create NPC) or the lead swap.
pub fn ask(kind: Kind) {
    if let Ok(mut w) = WANTED.lock() {
        if *w != kind {
            *w = kind;
            // a Keep / Play asked for the person before must never land on the next one made
            KEEP.store(false, Release);
            PLAY.store(false, Release);
            emit("target_asked", &[("kind", kind.tag().into()), ("model", kind.made_model().map_or("-".into(), crate::probe_logic::hex64))]);
        }
    }
}

/// UI thread: the Jason / Lucia swap: Me <-> Partner (from a person: the other lead).
pub fn ask_swap_lead() {
    let cur = wanted();
    let next = if cur == Kind::Partner { Kind::Me } else { Kind::Partner };
    emit("swap_lead_asked", &[("from", cur.tag().into()), ("to", next.tag().into())]);
    ask(next);
}

/// UI thread: Keep NPC (a created person stays in the world after the menu closes).
pub fn ask_keep() {
    KEEP.store(true, Release);
    emit("npc_keep_asked", &[]);
}

/// UI thread: the confirmed Play as NPC.
pub fn ask_play() {
    PLAY.store(true, Release);
    emit("npc_play_asked", &[]);
}

pub fn take_notes() -> Vec<(String, bool)> {
    NOTES.lock().map(|mut n| std::mem::take(&mut *n)).unwrap_or_default()
}

pub fn status() -> Status {
    STATUS.load().as_deref().copied().unwrap_or_default()
}

/// The menu closed: the next opening starts on Me (people we made are gone or kept by then).
pub fn reset_on_close() {
    if let Ok(mut w) = WANTED.lock() {
        if *w != Kind::Me {
            *w = Kind::Me;
            emit("target_reset", &[("why", "menu closed".into())]);
        }
    }
    KEEP.store(false, Relaxed);
    PLAY.store(false, Relaxed);
}

// ------------------------------------------------------------------------------------------ script thread

pub(crate) fn wanted() -> Kind {
    WANTED.lock().map(|w| *w).unwrap_or(Kind::Me)
}

/// The asked target cannot be taken: say why, go back to Me.
pub(crate) fn refuse(kind: Kind, why: &str) {
    emit("target_refused", &[("kind", kind.tag().into()), ("why", crate::probe_logic::clean(why))]);
    let what = match kind {
        Kind::Me => "Your character",
        Kind::Partner => "The other lead",
        Kind::Nearest => "Nearest NPC",
        Kind::Create(_) => "Create NPC",
        Kind::Stand(_) => "This character",
    };
    tell(&format!("{what}: not available ({why}). Editing your own character."), false);
    if let Ok(mut w) = WANTED.lock() {
        if *w == kind {
            *w = Kind::Me;
        }
    }
}

pub(crate) fn take_keep() -> bool {
    KEEP.swap(false, AcqRel)
}

pub(crate) fn take_play() -> bool {
    PLAY.swap(false, AcqRel)
}

pub(crate) fn publish(update: impl Fn(&mut Status)) {
    STATUS.rcu(|current| {
        let mut next = current.as_deref().copied().unwrap_or_default();
        update(&mut next);
        if current.as_deref() == Some(&next) { current.clone() } else { Some(std::sync::Arc::new(next)) }
    });
}

pub(crate) fn model_of(h: H) -> u64 {
    nat::call(nat::GET_ENTITY_MODEL, &handle_args(h)).map_or(0, |r| r[0])
}

pub(crate) fn coords(h: H) -> Option<[u64; 2]> {
    nat::call(nat::GET_ENTITY_COORDS, &[h.0, h.1, 0]).map(|r| [r[0], r[1]])
}

/// A ped's story-character hash the way Kerosene reads it (game.cpp rememberOriginal / npcRefused, findings/CB 9): the
/// perschar index of the ped, then that index's character hash. None: not a story character, or a native refused.
fn char_of(h: H) -> Option<u32> {
    let pc = nat::call(nat::GET_PERSCHAR_INDEX_FROM_PED_INDEX, &handle_args(h)).filter(|r| (r[0] | r[1]) != 0)?;
    nat::call(nat::GET_PERSCHAR_INFO_HASH, &[pc[0], pc[1]]).map(|r| r[0] as u32).filter(|c| *c != 0)
}

/// The other lead's ped, checked (findings/CQ D8 step 0; never the played ped). Logged once per call.
pub(crate) fn resolve_partner(me: H) -> Result<Partner, &'static str> {
    let partner = nat::call(nat::GET_PARTNER_PED, &[]).map(|r| (r[0], r[1])).filter(|h| (h.0 | h.1) != 0);
    let partner_exists = partner.is_some_and(exists);
    let partner_model = partner.filter(|_| partner_exists).map_or(0, model_of);
    let partner_char = partner.filter(|_| partner_exists).and_then(char_of);
    // the story character of that hash, by the title's own table: must be the same ped
    let perschar_ped = partner_char.filter(|c| *c != 0).and_then(|c| nat::call(nat::GET_PERSISTENT_CHARACTER, &[u64::from(c)])).filter(|r| (r[0] | r[1]) != 0).and_then(|pc| nat::call(nat::GET_PERSCHAR_PED_INDEX, &[pc[0], pc[1]])).map(|r| (r[0], r[1]));
    let f = PartnerFacts { player: me, player_model: model_of(me), player_char: char_of(me), partner, partner_exists, partner_model, partner_char, perschar_ped };
    let r = tl::check_partner(&f);
    let pos = partner.filter(|_| partner_exists).and_then(coords).map(tl::pos_of);
    // once per change (the preview copy asks again every tick while it waits for a script or the model)
    let sig = format!("{partner:?}{partner_exists}{partner_model}{partner_char:?}{perschar_ped:?}{:?}", r.as_ref().err());
    match LAST_PARTNER.try_lock() {
        Ok(mut l) if *l != sig => *l = sig,
        _ => return r,
    }
    emit(
        if r.is_ok() { "target_partner" } else { "target_partner_refused" },
        &[
            ("ped", partner.map_or("-".into(), |h| format!("{:#x}:{:#x}", h.0, h.1))),
            ("exists", partner_exists.to_string()),
            ("model", crate::probe_logic::hex64(partner_model)),
            ("char", partner_char.map_or("-".into(), crate::probe_logic::hex32)),
            ("perschar_ped", perschar_ped.map_or("-".into(), |h| format!("{:#x}:{:#x}", h.0, h.1))),
            ("pos", pos.map_or("-".into(), |p| format!("{:.1},{:.1},{:.1}", p[0], p[1], p[2]))),
            ("why", r.err().unwrap_or("-").replace(' ', "_")),
        ],
    );
    r
}

/// What the scan needs to know about one ped (every answer guarded; None = refused).
fn facts(h: H, at: [f32; 3], ours: &[H]) -> PedFacts {
    let a = handle_args(h);
    let pos = coords(h).map(tl::pos_of);
    let story = char_of(h).is_some();
    PedFacts {
        h,
        dist_m: pos.map_or(f32::INFINITY, |p| tl::dist(p, at)),
        is_ped: yes(nat::call(nat::IS_ENTITY_A_PED, &a)),
        is_player: yes(nat::call(nat::IS_PED_A_PLAYER, &a)),
        human: yes(nat::call(nat::IS_PED_HUMAN, &a)),
        dead: yes(nat::call(nat::IS_PED_DEAD_OR_DYING, &[h.0, h.1, 1])),
        in_vehicle: yes(nat::call(nat::IS_PED_IN_ANY_VEHICLE, &[h.0, h.1, 0, 0, 0])),
        story,
        pop: nat::call(nat::GET_ENTITY_POPULATION_TYPE, &a).map(|r| r[0] as u32),
        ours: ours.contains(&h),
        model: model_of(h),
    }
}

/// The title's list of peds near `me` (Kerosene scanManaged: the native fills a 64-byte block whose first cell points
/// at a managed array, count at +0x10, handles from +0x28). Every read is a checked read.
fn nearby(me: H) -> Result<Vec<H>, &'static str> {
    #[repr(C, align(16))]
    struct Buf([u64; 8]);
    let mut b = Buf([0; 8]);
    nat::call(nat::GET_PED_NEARBY_PEDS, &[me.0, me.1, b.0.as_mut_ptr() as u64, u64::MAX >> 32]).ok_or("GET_PED_NEARBY_PEDS refused")?;
    let arr = b.0[0] as usize;
    if arr < 0x10000 {
        return Err("the nearby list is empty or unreadable");
    }
    let count = crate::mem::u64(arr + 0x10).ok_or("the nearby list is unreadable")?;
    if count > tl::NEARBY_MAX {
        return Err("the nearby list is not plausible");
    }
    let mut raw = vec![0u8; count as usize * 16];
    if count > 0 && !crate::mem::bytes(arr + 0x28, &mut raw) {
        return Err("the nearby list is unreadable");
    }
    let words: Vec<u64> = raw.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap_or([0; 8]))).collect();
    tl::list_handles(count, &words).ok_or("the nearby list is not plausible")
}

/// The nearest person who may be dressed. Ok: (ped, model).
pub(crate) fn nearest(me: H, ex: &Exclude, ours: &[H]) -> Result<(H, u64), String> {
    let at = coords(me).map(tl::pos_of).ok_or_else(|| "your position is unknown".to_string())?;
    let list = nearby(me).map_err(str::to_string)?;
    let cands: Vec<PedFacts> = list.iter().take(64).map(|h| facts(*h, at, ours)).collect();
    let r = tl::pick_nearest(&cands, ex, tl::NEAREST_RADIUS_M);
    emit(
        "target_scan",
        &[("listed", list.len().to_string()), ("asked", cands.len().to_string()), ("picked", r.as_ref().map_or("-".into(), |i| format!("{:#x}:{:#x} at {:.1} m", cands[*i].h.0, cands[*i].h.1, cands[*i].dist_m))), ("why", r.as_ref().err().map_or("-".into(), |e| crate::probe_logic::clean(e)))],
    );
    let i = r?;
    let h = cands[i].h;
    Ok((h, model_of(h)))
}

/// Why `h` cannot be played as (None: it can). The same rules as dressing, asked again now.
pub(crate) fn refuse_play(me: H, h: H, ex: &Exclude, ours: bool) -> Option<&'static str> {
    if !exists(h) {
        return Some("that person is gone");
    }
    if yes(nat::call(nat::IS_PED_IN_ANY_VEHICLE, &[me.0, me.1, 0, 0, 0])) != Some(false) {
        return Some("get out of the vehicle first");
    }
    let at = coords(me).map(tl::pos_of).unwrap_or([0.0; 3]);
    let f = facts(h, at, if ours { std::slice::from_ref(&h) } else { &[] });
    // play from any distance the person stands at (the menu may have moved the camera, not the player)
    tl::refuse_ped(&PedFacts { dist_m: 0.0, ..f }, ex, tl::NEAREST_RADIUS_M)
}

/// Where a created person stands and which way it faces: (position cells, heading bits). The direction is the
/// player's own (GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS (0, 1, 0), Kerosene's way).
pub(crate) fn spawn_spot(me: H) -> Option<([u64; 2], u32)> {
    let at = coords(me).map(tl::pos_of)?;
    let ahead = nat::call(nat::GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS, &[me.0, me.1, tl::cells_of([0.0, 1.0, 0.0])[0], 0]).map(|r| tl::pos_of([r[0], r[1]]))?;
    let fwd = tl::forward_from(at, ahead)?;
    let heading = nat::call(nat::GET_ENTITY_HEADING, &handle_args(me)).map(|r| f32::from_bits(r[0] as u32))?;
    let spot = tl::spawn_spot(at, fwd, tl::SPAWN_AHEAD_M);
    Some((tl::cells_of(spot), tl::facing_back(heading).to_bits()))
}

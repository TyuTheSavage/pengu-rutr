//! Wear on the player (owner, 12-10 run 11: "After saving look and exiting, look reverts", "Is there an apply
//! button"). Everything else in the menu dresses the preview copy only; this is the one path that changes the PLAYER,
//! and only after an explicit Wear press confirmed in the menu ("Wear this look? Your character's outfit changes.").
//!
//! On the title's script thread (VISE tick), one job at a time:
//! 1. guards: the title's pause byte (2 = load / menu transition), loading screen, screen faded or fading, a character
//!    switch in progress, the player dead, a model change in flight. Any of them refuses (or stops a job midway);
//! 3. (a) persistent: the played character's inventory wardrobe (Kerosene wardrobe.cpp `load`): unequip the catalog
//!    pieces the look does not have, equip the owned pieces it has, one per tick (Kerosene `applyList`, WAIT(0) between),
//!    with _INVENTORY_EQUIP_ITEM_WITH_GUID and reason 0 (Kerosene's default). The body item is never touched (Kerosene
//!    issue #13). Then the wardrobe is read again and every flag that did not change is logged;
//! 4. (b) the live look: the equip native only flips the worn flag (Kerosene `finishLook`), so the look is also put on
//!    the player ped now by one outfit collection (the preview copy's method, coll_dress.rs; Modmee). Pieces the
//!    inventory refused, or does not own, are worn only this way: logged as NOT persistent.
//!
//! Every step is one `player_wear_*` probe line. Nothing here runs without a request from the menu.
//!
//! Who is dressed follows the menu's target (owner 12-11, `target.rs`): the played lead as above; the OTHER lead
//! (Jason / Lucia edit swap: "It should apply instantly, so if they join you they are wearing their new outfit"):
//! the same steps on the other lead's own ped and inventory (findings/CQ D8: resolved with no fallback to the played
//! ped, its inventory id must be >= 0 and differ from the played character's; the live look is asked from their parked
//! ped, re-checked every tick, and a look that does not load is "saved, shown when they next appear", not a failure);
//! a person (Nearest / Create NPC): the look is on them already (dressed directly); nothing more is written.
//!
//! THIRD-PARTY: Kerosene (MIT, Copyright 2026 ACDevkit and the Kerosene contributors): inventory natives, tree walk,
//! body rule. Modmee (KLVS and Z-ROX, GPL-3.0-or-later): outfit collection apply, routine addresses. VISE (MIT): native
//! hashes. See NOTICE.md.
//!
//! UNVERIFIED in the title (none of this has run): every native's argument shape through VISE (pointer cells as Kerosene's
//! vh::invoke passes them); that the equip reason 0 makes the change stick across a save; that the collection apply
//! on the player keeps the pieces the collection does not list (head, skin) or replaces them; that no cutscene check
//! is needed beyond the fade / loading / cutscene checks (ANIMSCENE::_IS_CUTSCENE_PLAYING 0x5729033625EDA6F2, as
//! mask_vignette.rs and Modmee 0.31.4 dressgate.inc use it; its meaning for this build is INFERRED, findings/DM).

use std::sync::atomic::{AtomicU64, Ordering::*};
use std::sync::{Mutex, OnceLock};

use crate::coll_dress;
use crate::player_wear_logic::{self as wl, Owned, Plan, Rec, Wardrobe};
use crate::preview_copy::{base, player, H};
use crate::probe_logic as pl;
use crate::vise_link::invoke;

use crate::nat;

const RVA_PAUSE_BYTE: usize = 0x0744_6278;
/// Equip calls per script tick (Kerosene waits a frame after each).
const EQUIP_PER_TICK: usize = 1;
/// Kerosene's bounds on the inventory walk.
const MAX_UP: usize = 8;
const MAX_ROOT_KIDS: u32 = 64;
const MAX_CHAR_KIDS: u32 = 256;
const MAX_WARDROBE_KIDS: u32 = 8192;
/// _INVENTORY_EQUIP_ITEM_WITH_GUID reason (Kerosene's default argument). UNVERIFIED which reason the title's own wardrobe uses.
const EQUIP_REASON: u64 = 0;

#[derive(Clone)]
struct Outfit {
    pieces: Vec<u32>,
    variants: Vec<(u32, u32)>,
}

struct Published {
    stand: usize,
    key: u64,
    look: Outfit,
}

struct Request {
    look: Option<Outfit>,
    target: Target,
    whole: bool,
    eyes: bool,
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Target {
    pub session: u32,
    live: u64,
    key: u64,
    kind: Option<crate::target::Kind>,
    lead: Option<bool>,
    player: Option<bool>,
    model: u64,
}

pub(crate) fn target() -> Target {
    let s = crate::target::status();
    Target { session: session(), live: crate::coll_dress::PLAYER_MODEL.load(Acquire), key: s.key(), kind: s.kind, lead: s.lead_male(), player: s.played_male, model: s.npc_model() }
}

static BASE: Mutex<(u32, Option<Published>)> = Mutex::new((0, None));
static REQUEST: Mutex<Option<Request>> = Mutex::new(None);
/// The model the menu-less eye dress was last started for (0: none since the last load); see `live_eye_tick`.
static LIVE_EYE_DONE: AtomicU64 = AtomicU64::new(0);
/// The Villain Wear catalog (the adult wardrobe), sorted: only these pieces are ever equipped or taken off.
static CATALOG: OnceLock<Vec<u32>> = OnceLock::new();
/// Results for the menu's status line: (text, good).
static NOTES: Mutex<Vec<(String, bool)>> = Mutex::new(Vec::new());
static JOB: Mutex<Option<Job>> = Mutex::new(None);

impl Target {
    pub fn apply(self, pieces: Vec<u32>, variants: Vec<(u32, u32)>, whole: bool) {
        use crate::fitting::{Op, ask_in};
        if self != target() {
            return;
        }
        save_changes();
        ask_in(self.session, Op::ApplyLook(pieces.clone(), variants.clone()));
        enqueue(self, Some(Outfit { pieces, variants }), whole, false);
    }
}

fn enqueue(target: Target, look: Option<Outfit>, whole: bool, eyes: bool) {
    let request = Request { look, target, whole, eyes };
    let mut pending = REQUEST.lock().unwrap_or_else(|e| e.into_inner());
    if !eyes || pending.is_none() {
        *pending = Some(request);
    }
}

fn emit(ev: &str, kv: &[(&str, String)]) {
    crate::probe_live::emit_ext(ev, kv);
}

fn tell(s: &str, good: bool) {
    if let Ok(mut n) = NOTES.lock() {
        if n.len() < 8 {
            n.push((s.to_string(), good));
        }
    }
}

/// UI thread: a confirmed Wear with no outfit change (eyes, face, body or bounce only): those are saved and the player
/// is not dressed again — except under `Lead` eye scope when an eye colour changed or `EYE_ON` is active while the
/// player is not yet wearing an eye child (`0xfffb00c0+`), which swaps the private eye child onto the player via a dress.
pub fn request_saves_only() {
    let eye_changed = save_changes();
    let global = crate::eye_colour::is_global_scope();
    let eye_on = crate::add_items::EYE_ON.load(Relaxed);
    let has_child = if !global && !eye_changed && eye_on { player_wears_eye_child() } else { false };
    // a player with no eye item at all (a save dropped the runtime-only eye child): dressed again, so the lead's own
    // eye goes on with the look (coll_dress::covered; owner 12-17: default eyes + Wear left empty sockets)
    let no_eye = player_has_no_eye();
    if no_eye || saves_only_needs_eye_wear(eye_changed, global, eye_on, has_child) {
        let who = target();
        let look = current(who.session);
        let eyes = look.is_none();
        enqueue(who, look, false, eyes);
        emit("player_wear_requested", &[("why", "eye_colour".into())]);
    } else {
        emit("player_wear_saves_only", &[]);
    }
}

fn saves_only_needs_eye_wear(eye_changed: bool, global_scope: bool, eye_on: bool, player_has_eye_child: bool) -> bool {
    !global_scope && (eye_changed || (eye_on && !player_has_eye_child))
}

/// Whether the player's worn look holds no eye item (unreadable: false, nothing is done).
fn player_has_no_eye() -> bool {
    let b = base();
    if b == 0 {
        return false;
    }
    let pr = pl::read_player(&crate::live::ProcMem, b);
    let Some(meta) = pr.meta else {
        return false;
    };
    pl::read_worn(&crate::live::ProcMem, meta).ok().is_some_and(|(w, _)| w.len() >= 15 && !w.iter().any(|p| crate::pswap::wears::item_is_eye(b, p.item)))
}

fn player_wears_eye_child() -> bool {
    let b = base();
    if b == 0 {
        return false;
    }
    let pr = pl::read_player(&crate::live::ProcMem, b);
    let Some(meta) = pr.meta else {
        return false;
    };
    pl::read_worn(&crate::live::ProcMem, meta)
        .ok()
        .is_some_and(|(w, _)| w.iter().any(|p| crate::add_items_logic::is_eye_child(p.item)))
}

fn save_changes() -> bool {
    crate::body_shape::wear_save();
    crate::face_sculpt::wear_save();
    crate::fitness::wear_save();
    let eye_changed = crate::eye_colour::wear_save();
    crate::addon_host::panels_wear_save();
    eye_changed
}

pub fn request() -> bool {
    let who = target();
    let Some(look) = current(who.session) else {
        tell("Wear: the look is not ready yet. Nothing changed.", false);
        return false;
    };
    save_changes();
    crate::fitting::ask_in(who.session, crate::fitting::Op::Worn);
    enqueue(who, Some(look), false, false);
    emit("player_wear_requested", &[]);
    true
}

/// UI thread: what to show in the status line since the last call.
/// A Wear is asked for or in flight (the appearance watcher leaves the player alone meanwhile).
pub(crate) fn busy() -> bool {
    REQUEST.try_lock().map_or(true, |q| q.is_some()) || JOB.try_lock().map_or(true, |j| j.is_some())
}

pub fn take_notes() -> Vec<(String, bool)> {
    NOTES.lock().map(|mut n| std::mem::take(&mut *n)).unwrap_or_default()
}

/// UI thread, once: the catalog ids (adult wardrobe).
pub fn set_catalog(ids: impl Iterator<Item = u32>) {
    let mut v: Vec<u32> = ids.collect();
    v.sort_unstable();
    v.dedup();
    let _ = CATALOG.set(v);
}

pub fn session() -> u32 {
    BASE.lock().unwrap_or_else(|e| e.into_inner()).0
}

fn current(epoch: u32) -> Option<Outfit> {
    let guard = BASE.lock().unwrap_or_else(|e| e.into_inner());
    let b = guard.1.as_ref()?;
    let s = crate::target::status();
    (epoch != 0 && epoch == guard.0 && b.key == s.key()
        && (b.stand == s.copy || b.stand == s.parlor))
        .then(|| b.look.clone())
}

pub fn published_base() -> Option<Vec<u32>> {
    Some(current(session())?.pieces)
}

pub fn apply_card(pieces: Vec<u32>) {
    let who = target();
    let variants = current(who.session).map_or_else(Vec::new, |b| b.variants);
    who.apply(pieces, variants, false);
}

pub fn published_pairs(epoch: u32) -> Option<Vec<cac_core::Piece>> {
    let Outfit { pieces, variants } = current(epoch)?;
    Some(pieces.into_iter().map(|item| {
        let pack = variants.iter().find(|(i, _)| *i == item).map(|(_, v)| *v).filter(|v| *v != 0).unwrap_or(cac_core::DEFAULT_PACK);
        cac_core::Piece { item, pack }
    }).collect())
}

pub fn published_base_for(stand_in: usize) -> Option<(Vec<u32>, Vec<(u32, u32)>)> {
    let guard = BASE.lock().ok()?;
    let b = guard.1.as_ref()?;
    (stand_in != 0 && stand_in == b.stand && b.key == crate::target::status().key()).then(|| (b.look.pieces.clone(), b.look.variants.clone()))
}

pub fn publish(session: u32, stand: usize, key: u64, look: Option<(Vec<u32>, Vec<(u32, u32)>)>) {
    let base = look.filter(|_| session != 0 && stand != 0).map(|(pieces, variants)| Published { stand, key, look: Outfit { pieces, variants } });
    *BASE.lock().unwrap_or_else(|e| e.into_inner()) = (session, base);
}

pub fn forget_base() {
    *BASE.lock().unwrap_or_else(|e| e.into_inner()) = (0, None);
    LIVE_EYE_DONE.store(0, Relaxed);
}

/// The live player's worn items (sorted), read without the menu.
fn live_worn_items() -> Option<Vec<u32>> {
    let b = base();
    if b == 0 {
        return None;
    }
    let pr = pl::read_player(&crate::live::ProcMem, b);
    let w = pl::read_worn(&crate::live::ProcMem, pr.meta?).ok()?.0;
    let items = pl::items_of(&w);
    (!items.is_empty()).then_some(items)
}

/// Script thread, every tick (owner 12-17: the title loaded Lucia with stock brown eyes until the menu opened). Under
/// Lead eye scope the colour shows only on a ped wearing the private eye child, which only a dress puts on. Once the
/// live player is ready, dress them in what they wear now plus the eye child, once per load or model change; nothing
/// when the book has no colour for the model (`EYE_ON` off) or the child is already worn.
fn live_eye_tick() {
    let model = crate::coll_dress::PLAYER_MODEL.load(Relaxed);
    let eye_on = crate::add_items::EYE_ON.load(Relaxed);
    if model == 0 || !eye_on || LIVE_EYE_DONE.load(Relaxed) == model {
        return;
    }
    let Some(me) = player() else { return };
    let mut s = wl::LiveEye {
        global_scope: crate::eye_colour::is_global_scope(),
        tex_enabled: true,
        eye_on,
        menu_open: crate::preview_copy::WANT.load(Relaxed),
        job_busy: busy(),
        model,
        done_for: LIVE_EYE_DONE.load(Relaxed),
        wants_pending: crate::add_items::eye_wants_pending(),
        blocked: false,
        wears_child: false,
    };
    // cheap checks first: the guards and the worn read only run when the rest says it is due
    if !wl::live_eye_dress_due(&wl::LiveEye { blocked: false, wears_child: false, ..s }) {
        return;
    }
    s.blocked = blocked(me).is_some();
    if s.blocked {
        return;
    }
    s.wears_child = player_wears_eye_child();
    if s.wears_child {
        LIVE_EYE_DONE.store(model, Relaxed);
        return;
    }
    if !wl::live_eye_dress_due(&s) {
        return;
    }
    LIVE_EYE_DONE.store(model, Relaxed);
    enqueue(target(), None, false, true);
    emit("player_wear_requested", &[("why", "eye_colour_at_load".into()), ("model", pl::hex64(model))]);
}

pub(crate) fn in_catalog(id: u32) -> bool {
    CATALOG.get().is_some_and(|c| c.binary_search(&id).is_ok())
}

// ------------------------------------------------------------------------------------------ job

/// Who a job dresses.
#[derive(Clone, Copy, PartialEq)]
enum Who {
    Player,
    /// The other lead (its own ped and inventory).
    Partner,
}

enum Step {
    Equip { next: usize },
    Live,
    LiveWait { coll: u32, key: (u64, u64), since: u64 },
}

struct Job {
    /// The player (the guards); `who` is the ped dressed (the player, or the other lead's ped).
    me: H,
    who: H,
    whom: Who,
    /// "Jason" / "Lucia" for the other lead's lines, "" for the player.
    name: &'static str,
    look: Vec<u32>,
    inv: i32,
    male: bool,
    before: Vec<Owned>,
    plan: Option<Plan>,
    /// (index into `before`, on): unequips first, then equips.
    calls: Vec<(usize, bool)>,
    /// Pieces whose equip call returned 0 or was refused by VISE.
    call_failed: Vec<u32>,
    /// Look pieces that are NOT persistent (not owned, refused, or no wardrobe): live look only.
    live_only: Vec<u32>,
    whole: bool,
    base_vars: Vec<(u32, u32)>,
    /// Earliest timestamp when `live_begin` started waiting for `add_items::eye_wants_pending()` (bounded 2 s).
    eye_wait_since: Option<u64>,
    step: Step,
    /// The live look's (item, variant) pairs as inserted (the appearance swap keeps what was worn over its look).
    pairs: Vec<(u32, u32)>,
}

/// Why Wear cannot act now (None: it may). Same checks as body_shape.rs `blocked`, plus a character switch, a dead
/// player and a model change in flight.
pub(crate) fn blocked(me: H) -> Option<&'static str> {
    let b = base();
    if b == 0 {
        return Some("game_not_found");
    }
    match crate::mem::u8(b + RVA_PAUSE_BYTE) {
        Some(0) | Some(1) => {}
        Some(_) => return Some("loading_or_transition"),
        None => return Some("pause_unreadable"),
    }
    for (h, why) in [(nat::GET_IS_LOADING_SCREEN_ACTIVE, "loading_screen"), (nat::IS_SCREEN_FADED_OUT, "screen_faded"), (nat::IS_SCREEN_FADING_OUT, "screen_fading"), (nat::IS_PLAYER_SWITCH_IN_PROGRESS, "character_switch"), (nat::IS_CUTSCENE_PLAYING, "cutscene")] {
        match invoke(h, &[]) {
            Some(r) if r[0] & 1 == 0 => {}
            Some(_) => return Some(why),
            None => return Some("guard_native_refused"),
        }
    }
    match invoke(nat::IS_ENTITY_DEAD, &[me.0, me.1]) {
        Some(r) if r[0] & 1 == 0 => {}
        _ => return Some("player_dead_or_unknown"),
    }
    if save_signals_busy(
        crate::mem::u32(b + pl::SIG_SAVE_STATE),
        crate::mem::u32(b + pl::SIG_BUSY2),
        crate::mem::u8(b + pl::SIG_LOAD),
    ) {
        return Some("save_in_progress");
    }
    for (h, why) in [(nat::IS_SAVE_IN_PROGRESS, "save_in_progress"), (nat::IS_AUTOSAVE_QUEUED, "autosave_queued")] {
        if invoke(h, &[]).is_some_and(|r| r[0] & 1 != 0) {
            return Some(why);
        }
    }
    if crate::model_swap::busy() {
        return Some("model_change");
    }
    None
}

fn guid_buf(g: [u64; 2]) -> G {
    G([g[0], g[1], 0, 0])
}

#[repr(C, align(16))]
struct G([u64; 4]);

#[repr(C, align(16))]
struct RecBuf([u8; wl::REC_SIZE]);

fn get(inv: i32, g: [u64; 2]) -> Option<Rec> {
    let gb = guid_buf(g);
    let mut r = RecBuf([0; wl::REC_SIZE]);
    let ok = invoke(nat::GET_ITEM, &[inv as u32 as u64, gb.0.as_ptr() as u64, r.0.as_mut_ptr() as u64, 0])?;
    (ok[0] as u32 != 0).then(|| Rec::parse(&r.0))
}

fn child(inv: i32, g: [u64; 2], i: u32) -> Option<Rec> {
    let gb = guid_buf(g);
    let mut r = RecBuf([0; wl::REC_SIZE]);
    let ok = invoke(nat::GET_CHILD, &[inv as u32 as u64, gb.0.as_ptr() as u64, u64::from(i), r.0.as_mut_ptr() as u64])?;
    (ok[0] as u32 != 0).then(|| Rec::parse(&r.0))
}

/// The played character's wardrobe (Kerosene `load`): any wardrobe, up to the root, every character under it, the one
/// whose body item matches. Err: why there is none.
fn load_wardrobe(inv: i32, male: bool) -> Result<Vec<Owned>, &'static str> {
    let zero = G([0; 4]);
    let mut g = G([0; 4]);
    let ok = invoke(nat::GUID_FROM_ITEM, &[inv as u32 as u64, zero.0.as_ptr() as u64, u64::from(wl::WARDROBE_ITEM), u64::from(wl::WARDROBE_SLOT), g.0.as_mut_ptr() as u64]).ok_or("GUID_FROM_ITEM refused by VISE")?;
    if ok[0] as u32 == 0 {
        return Err("no wardrobe in this character's inventory");
    }
    let mut at = [g.0[0], g.0[1]];
    for _ in 0..MAX_UP {
        match get(inv, at) {
            Some(r) if r.has_parent() => at = r.parent,
            _ => break,
        }
    }
    let root = get(inv, at).ok_or("inventory root unreadable")?;
    let mut found = Vec::new();
    for i in 0..root.kids.min(MAX_ROOT_KIDS) {
        let Some(c) = child(inv, at, i).filter(|c| c.item == wl::CHARACTER_ITEM) else { continue };
        for j in 0..c.kids.min(MAX_CHAR_KIDS) {
            let Some(w) = child(inv, c.guid, j).filter(|w| w.item == wl::WARDROBE_ITEM) else { continue };
            let mut items = Vec::new();
            for n in 0..w.kids.min(MAX_WARDROBE_KIDS) {
                if let Some(e) = child(inv, w.guid, n) {
                    items.push(Owned { item: e.item, worn: e.worn, guid: e.guid });
                }
            }
            found.push(Wardrobe::from_items(items));
        }
    }
    let i = wl::pick_wardrobe(&found, male).ok_or("no character wardrobe found")?;
    if found[i].male != Some(male) {
        emit("player_wear_wardrobe_guess", &[("wardrobes", found.len().to_string()), ("male", male.to_string())]);
    }
    Ok(std::mem::take(&mut found[i].items))
}

fn base_look(request: Request) -> Option<(Outfit, &'static str)> {
    if request.eyes {
        return Some((Outfit { pieces: live_worn_items()?, variants: Vec::new() }, "live_worn"));
    }
    Some((request.look.filter(|l| !l.pieces.is_empty())?, "takeover_base"))
}

/// The preview copy's worn list with each piece's slot (item, slot), for naming uncatalogued pieces; empty without a copy.
pub fn copy_worn_slots() -> Vec<(u32, u32)> {
    let copy = crate::target::status().copy;
    if copy == 0 {
        return Vec::new();
    }
    let r = pl::read_ped(&crate::live::ProcMem, base(), copy);
    r.meta.and_then(|m| pl::read_worn(&crate::live::ProcMem, m).ok()).map(|(w, _)| w.iter().map(|w| (w.item, w.cat)).collect()).unwrap_or_default()
}

fn start(now: u64, request: Request) -> Option<Job> {
    let Some(me) = player() else {
        emit("player_wear_refused", &[("why", "no_player".into())]);
        tell("Wear: no player character right now. Nothing changed.", false);
        return None;
    };
    if let Some(why) = blocked(me) {
        emit("player_wear_blocked", &[("why", why.into()), ("at", "start".into())]);
        tell(&format!("Wear: not now ({}). Nothing changed.", why.replace('_', " ")), false);
        return None;
    }
    // the menu's target (target.rs): a person is dressed directly already; the other lead is dressed here
    if request.target != target() {
        tell("Wear: the character changed.", false);
        return None;
    }
    let target = request.target.kind;
    let whole = request.whole;
    if target.is_some_and(|k| k.is_npc()) {
        emit("target_wear_npc", &[("pieces", request.look.as_ref().map_or(0, |b| b.pieces.len()).to_string())]);
        tell("This person wears the look now and keeps it when the menu closes (people have no wardrobe to save it in).", true);
        return None;
    }
    let mut partner_lead = None;
    let (who, whom, name) = if target == Some(crate::target::Kind::Partner) {
        match crate::target::resolve_partner(me) {
            Ok(p) => {
                partner_lead = Some(usize::from(p.male));
                (p.ped, Who::Partner, crate::target_logic::lead_name(p.male))
            }
            Err(why) => {
                emit("player_wear_refused", &[("why", "partner".into()), ("detail", pl::clean(why))]);
                tell(&format!("Wear: the other lead cannot be dressed now ({why}). Nothing changed."), false);
                return None;
            }
        }
    } else {
        (me, Who::Player, "")
    };
    let Some((Outfit { pieces: mut look, variants: base_vars }, source)) = base_look(request) else {
        emit("player_wear_refused", &[("why", "no_base_look".into())]);
        tell("Wear: the look is not ready yet. Nothing changed.", false);
        return None;
    };
    // owner 12-13: the previous character's own pieces (stock tattoos, skin) do not carry over to the new character
    if whom == Who::Player && source != "live_worn" {
        let copy_slots = copy_worn_slots();
        let off = crate::appearance::shed_now(&copy_slots);
        if !off.is_empty() {
            look.retain(|i| !off.contains(i));
            emit("player_wear_shed", &[("items", pl::item_list(&off[..off.len().min(16)])), ("n", off.len().to_string())]);
        }
        // Modmee 0.31.20 story_body.inc: preserve live fitness-slot piece (0x1e047664) across outfit rebuilds
        if let Some(shape) = crate::fitness::preserve_fitness_slot(&copy_slots, &mut look) {
            emit("player_wear_fitness_kept", &[("item", format!("{shape:08x}"))]);
        }
    }
    // owner 12-13: a lead in a Protagonist Swap character's look, and the look worn is exactly one of that character's
    // own outfits: Protagonist Swap puts it on whole (its Outfit row; the title's wardrobe goes off, as there)
    // (only the lead whose character the Outfits table holds: never the other lead's Protagonist Swap settings)
    // (the menu-less eye dress puts back what is worn: no pick, no Protagonist Swap change)
    let swap = crate::outfits_logic::swap().filter(|s| source != "live_worn" && partner_lead.is_none_or(|l| l == s.lead));
    let picked = crate::fitting::picked();
    if let Some((s, index)) = crate::outfits_logic::swap_pick(&crate::outfits_logic::snapshot().1, swap, &look, picked) {
        let same = crate::pswap::settings::look(s.lead) == usize::from(index);
        crate::pswap::settings::set_look(s.lead, usize::from(index));
        if same {
            crate::pswap::wears::redress(s.lead); // its number unchanged: Protagonist Swap would not dress it again
        }
        emit("player_wear_swap_look", &[("lead", s.lead.to_string()), ("character", s.name.into()), ("look", index.to_string()), ("source", source.into())]);
        tell(&format!("{} outfit {index} is on (Protagonist Swap). The title's wardrobe is off for this character until you turn it on again.", s.name), true);
        return None;
    }
    // any other look over a Protagonist Swap character is a custom combination: with the title's wardrobe off,
    // Protagonist Swap would put the character's outfit back over it at the next dressing, so the wardrobe goes on
    // (Lucia: AUTO, her own body stays out; Jason: ON; the menu's ON in Protagonist Swap)
    if let Some(s) = swap {
        use crate::pswap::settings::{self as ps, Wardrobe as W};
        if ps::wardrobe(s.lead) == W::Off {
            ps::set_wardrobe(s.lead, if s.lead == 0 { W::Auto } else { W::On });
            emit("player_wear_swap_custom", &[("lead", s.lead.to_string()), ("character", s.name.into())]);
            tell(&format!("Now a custom outfit over {}: the title's wardrobe is on again, so it stays on.", s.name), true);
        }
    }
    let pick = crate::fitting::picked();
    emit(
        "player_wear_base",
        &[("source", source.into()), ("pieces", look.len().to_string()), ("pick_in_look", pick.is_some_and(|i| look.contains(&i)).to_string()), ("catalog", CATALOG.get().map_or(0, |c| c.len()).to_string())],
    );
    if CATALOG.get().is_none_or(|c| c.is_empty()) {
        emit("player_wear_refused", &[("why", "no_catalog".into())]);
        tell("Wear: the catalog is not loaded. Nothing changed.", false);
        return None;
    }
    let ch = invoke(nat::GET_PERSCHAR_INDEX_FROM_PED_INDEX, &[who.0, who.1])
        .filter(|r| (r[0] | r[1]) != 0)
        .and_then(|pc| invoke(nat::GET_PERSCHAR_INFO_HASH, &[pc[0], pc[1]]))
        .map_or(0, |r| r[0] as u32);
    // the other lead: by its model (checked in resolve_partner), never the played character's hash
    // owner 12-13: with Lucia playing Mandy (Protagonist Swap) the title answers hash 0; that read as male, Jason's
    // wardrobe was used and a hairstyle went on live only (dropped at the next dress): unknown hash = the edited body
    let male = if whom == Who::Partner {
        name == "Jason"
    } else if ch == 0 {
        pl::edited_body() == Some(cac_core::Gender::Male)
    } else {
        wl::male_of_character(ch)
    };
    if let Some(o) = invoke(nat::GET_PERSCHAR_OUTFIT, &[u64::from(if male { wl::CHAR_JASON } else { wl::CHAR_LUCIA })]).map(|r| r[0] as u32).filter(|o| *o != 0) {
        // read only: a mission outfit may win over the wardrobe the next time the title dresses the character (Kerosene)
        emit("player_wear_story_outfit", &[("outfit", pl::hex32(o))]);
    }
    let inv = nat::call(nat::GET_INVENTORY_ID, &[who.0, who.1]).map_or(-1, |r| r[0] as u32 as i32);
    if whom == Who::Partner {
        // CQ D7: stop if the other lead's inventory is the played character's (a fallback hit) or missing
        let mine = nat::call(nat::GET_INVENTORY_ID, &[me.0, me.1]).map_or(-1, |r| r[0] as u32 as i32);
        emit("player_wear_partner_inventory", &[("inv", inv.to_string()), ("player_inv", mine.to_string()), ("lead", name.into())]);
        if inv >= 0 && crate::target_logic::partner_inventory_ok(inv, mine).is_err() {
            emit("player_wear_refused", &[("why", "partner_inventory_is_players".into())]);
            tell(&format!("Wear: {name}'s wardrobe could not be told apart from yours. Nothing changed."), false);
            return None;
        }
    }
    let wardrobe = if inv == -1 { Err("this ped has no inventory (model change?)") } else { load_wardrobe(inv, male) };
    // never worn nude (owner 12-16): underwear for an uncovered chest or hips, as on the preview copy. Only on the live
    // look: the wardrobe plan and the worn base keep the look as chosen.
    let shown = crate::coll_dress::covered(&look);
    let mut job = Job { me, who, whom, name, look: shown, inv, male, before: Vec::new(), plan: None, calls: Vec::new(), call_failed: Vec::new(), live_only: Vec::new(), whole, base_vars, eye_wait_since: None, step: Step::Live, pairs: Vec::new() };
    match wardrobe {
        Ok(items) => match wl::plan(&items, &look, &in_catalog) {
            Ok(p) => {
                emit(
                    "player_wear_plan",
                    &[("inv", inv.to_string()), ("char", pl::hex32(ch)), ("owned", items.len().to_string()), ("off", p.off.len().to_string()), ("on", p.on.len().to_string()), ("already", p.already.len().to_string()), ("not_owned", p.not_owned.len().to_string()), ("not_catalog", p.not_catalog.len().to_string()), ("kept_on", p.kept_on.len().to_string())],
                );
                job.calls = p.off.iter().map(|&i| (i, false)).chain(p.on.iter().map(|&i| (i, true))).collect();
                job.live_only = p.not_owned.clone();
                if whom == Who::Player {
                    pl::note_dressed(&look, &p.off.iter().map(|&i| items[i].item).collect::<Vec<_>>());
                }
                job.before = items;
                job.plan = Some(p);
                job.step = Step::Equip { next: 0 };
            }
            Err(wl::Refuse::EmptyLook) => {
                emit("player_wear_refused", &[("why", "empty_look".into())]);
                tell("Wear: this look has no wardrobe pieces. Nothing changed.", false);
                return None;
            }
        },
        Err(why) => {
            // (b) only: the whole look goes on the live ped, not persistent
            emit("player_wear_inventory_unavailable", &[("inv", inv.to_string()), ("why", pl::clean(why)), ("char", pl::hex32(ch))]);
            if look.iter().all(|i| wl::is_body(*i) || !in_catalog(*i)) {
                emit("player_wear_refused", &[("why", "empty_look".into())]);
                tell("Wear: this look has no wardrobe pieces. Nothing changed.", false);
                return None;
            }
            job.live_only = look.iter().copied().filter(|i| in_catalog(*i) && !wl::is_body(*i)).collect();
        }
    }
    emit("player_wear_started", &[("at_ms", now.to_string()), ("calls", job.calls.len().to_string()), ("male", job.male.to_string()), ("who", if whom == Who::Partner { name.to_string() } else { "player".into() })]);
    Some(job)
}

/// Script thread (VISE tick), every tick.
pub fn tick() {
    live_eye_tick();
    let now = crate::preview_copy::now_ms();
    let Ok(mut slot) = JOB.try_lock() else { return };
    let pending = REQUEST.try_lock().ok().and_then(|mut q| q.take());
    if let Some(request) = pending {
        if slot.is_some() {
            emit("player_wear_busy", &[]);
            tell("Wear: still wearing the last look.", false);
        } else {
            *slot = start(now, request);
        }
    }
    let Some(job) = slot.as_mut() else { return };
    // the other lead's ped is asked again every tick (Kerosene metaped.cpp: a ped streamed out under a pending request
    // crashed the title): gone or another ped now, the job stops; what the wardrobe took is kept by the title
    let partner_gone = job.whom == Who::Partner && (!crate::preview_copy::exists(job.who) || nat::call(nat::GET_PARTNER_PED, &[]).map(|r| (r[0], r[1])) != Some(job.who));
    if partner_gone {
        if let Some(c) = live_coll(job) {
            coll_dress::coll_release(c);
        }
        emit("player_wear_aborted", &[("why", "partner_gone".into()), ("calls_done", calls_done(job).to_string())]);
        tell(&format!("Wear stopped: {} left the world. Their wardrobe keeps what was saved so far.", job.name), false);
        *slot = None;
        return;
    }
    if let Some(why) = blocked(job.me) {
        // a guard came up midway: stop, say what is done (the equips so far are kept by the title)
        if let Some(c) = live_coll(job) {
            coll_dress::coll_release(c);
        }
        emit("player_wear_aborted", &[("why", why.into()), ("calls_done", calls_done(job).to_string())]);
        tell("Wear stopped: the title is busy (loading or a cutscene). Try again.", false);
        *slot = None;
        return;
    }
    if let Some(done) = step(job, now) {
        if !done {
            emit("player_wear_failed", &[]);
        }
        *slot = None;
    }
}

fn calls_done(j: &Job) -> usize {
    match j.step {
        Step::Equip { next } => next,
        _ => j.calls.len(),
    }
}

fn live_coll(j: &Job) -> Option<u32> {
    match j.step {
        Step::LiveWait { coll, .. } => Some(coll),
        _ => None,
    }
}

/// One step; Some(ok) when the job is over.
fn step(j: &mut Job, now: u64) -> Option<bool> {
    match j.step {
        Step::Equip { next } => {
            let end = (next + EQUIP_PER_TICK).min(j.calls.len());
            for &(i, on) in &j.calls[next..end] {
                let o = j.before[i];
                let g = guid_buf(o.guid);
                let r = invoke(nat::EQUIP, &[j.inv as u32 as u64, g.0.as_ptr() as u64, on as u64, EQUIP_REASON]);
                let ret = r.map(|r| r[0] as u32 as i32);
                emit("player_wear_equip", &[("item", pl::hex32(o.item)), ("on", on.to_string()), ("ret", ret.map_or("vise_refused".into(), |v| v.to_string()))]);
                if ret.is_none_or(|v| v == 0) {
                    j.call_failed.push(o.item);
                }
            }
            if end < j.calls.len() {
                j.step = Step::Equip { next: end };
                return None;
            }
            // read the wardrobe again: what did the title keep
            match (load_wardrobe(j.inv, j.male), j.plan.as_ref()) {
                (Ok(after), Some(p)) => {
                    let (stayed, not_on) = wl::refused(&j.before, p, &after);
                    emit(
                        "player_wear_verify",
                        &[("stayed_on", stayed.len().to_string()), ("not_on", not_on.len().to_string()), ("stayed_items", list(&stayed)), ("not_on_items", list(&not_on)), ("call_failed", j.call_failed.len().to_string())],
                    );
                    j.live_only.extend(not_on);
                }
                (Err(why), _) => {
                    emit("player_wear_verify", &[("unreadable", pl::clean(why))]);
                    let on: Vec<u32> = j.plan.as_ref().map(|p| p.on.iter().map(|&i| j.before[i].item).collect()).unwrap_or_default();
                    j.live_only.extend(on);
                }
                _ => {}
            }
            j.step = Step::Live;
            None
        }
        Step::Live => live_begin(j, now),
        Step::LiveWait { coll, key, since } => {
            let done = coll_dress::apply_poll(j.who, coll, key, since, now)?;
            match &done {
                Ok(()) => emit("player_wear_live_applied", &[("how", "request".into()), ("load_ms", now.saturating_sub(since).to_string())]),
                Err(why) => emit("player_wear_live_failed", &[("why", pl::clean(why))]),
            }
            Some(finish(j, done.is_ok()))
        }
    }
}

fn list(v: &[u32]) -> String {
    if v.is_empty() { "-".into() } else { pl::item_list(&v[..v.len().min(12)]) }
}

/// The live look on the player: one collection with the look (the player's own variants), requested and applied as
/// coll_dress does for the copy; without the request routine the force apply (Modmee apply_mode 0).
fn live_begin(j: &mut Job, now: u64) -> Option<bool> {
    let look = wl::live_look(&j.look);
    let player_pairs = match coll_dress::capture(j.who) {
        Ok(p) => p,
        Err(e) => {
            emit("player_wear_live_failed", &[("why", pl::clean(&e))]);
            return Some(finish(j, false));
        }
    };
    if player_pairs.is_empty() {
        // without the player's variants every piece would take its default colour: the live look is skipped
        emit("player_wear_live_skipped", &[("why", "player variants unreadable".into())]);
        return Some(finish(j, false));
    }
    let (mut pairs, known) = pl::with_vars_over(&look[..look.len().min(pl::COLL_MAX_ITEMS)], &j.base_vars, &player_pairs);
    pl::fix_fur_default_vars(&mut pairs, &crate::no_default_var);
    let body = Some(if j.male { cac_core::Gender::Male } else { cac_core::Gender::Female });
    crate::add_items::twin_pairs(&mut pairs, body, "wear");
    dedup_pairs(&mut pairs);
    // If an eye colour is active and `twin_pairs` just queued its eye child in `EYE_WANTS`, wait up to 2 s for
    // `add_items::tick()` (500 ms cadence) to create the child before building the live outfit collection.
    if crate::add_items::eye_wants_pending() {
        let since = *j.eye_wait_since.get_or_insert(now);
        if now.saturating_sub(since) < 2_000 {
            return None;
        }
    }
    let c = match coll_dress::coll_new() {
        Err(e) => {
            emit("player_wear_live_failed", &[("why", pl::clean(&e))]);
            return Some(finish(j, false));
        }
        Ok(None) => {
            emit("player_wear_live_failed", &[("why", "no free outfit collection".into())]);
            return Some(finish(j, false));
        }
        Ok(Some(c)) => c,
    };
    let mut refused = Vec::new();
    for (item, var) in &mut pairs {
        match invoke(nat::INSERT_OUTFIT_COLLECTION_ITEM, &[u64::from(c), pl::coll_pair(*item, *var)]) {
            None => {
                coll_dress::coll_release(c);
                emit("player_wear_live_failed", &[("why", "INSERT_OUTFIT_COLLECTION_ITEM refused by VISE".into())]);
                return Some(finish(j, false));
            }
            Some(r) if r[0] as u32 != 0 => {}
            Some(_) => {
                // Mirror coll_dress.rs: retry stale/foreign variant with DEFAULT_PACK once before refusing.
                if *var != pl::DEFAULT_PACK
                    && invoke(nat::INSERT_OUTFIT_COLLECTION_ITEM, &[u64::from(c), pl::coll_pair(*item, pl::DEFAULT_PACK)])
                        .is_some_and(|r| r[0] as u32 != 0)
                {
                    *var = pl::DEFAULT_PACK;
                    continue;
                }
                if let Some(parent) = crate::add_items_logic::parent_of_added_child(*item) {
                    if invoke(nat::INSERT_OUTFIT_COLLECTION_ITEM, &[u64::from(c), pl::coll_pair(parent, pl::DEFAULT_PACK)])
                        .is_some_and(|r| r[0] as u32 != 0)
                    {
                        *item = parent;
                        *var = pl::DEFAULT_PACK;
                        continue;
                    }
                }
                refused.push(*item);
            }
        }
    }
    j.pairs = pairs.iter().copied().filter(|(i, _)| !refused.contains(i)).collect();
    emit("player_wear_live_built", &[("pieces", pairs.len().to_string()), ("player_vars", known.to_string()), ("refused", refused.len().to_string()), ("refused_items", list(&refused))]);
    if j.whole && !refused.is_empty() {
        coll_dress::coll_release(c);
        emit("player_wear_live_failed", &[("why", "a saved outfit with refused pieces: what is worn stays".into())]);
        crate::log(&format!("saved_looks: not worn, the title refused {} of its {} pieces; what is worn stays", refused.len(), pairs.len()));
        return Some(finish(j, false));
    }
    if refused.len() >= pairs.len() {
        coll_dress::coll_release(c);
        emit("player_wear_live_failed", &[("why", "every piece refused".into())]);
        return Some(finish(j, false));
    }
    if pl::own_pieces_lost(crate::model_swap::playing_other(), pairs.len() as u32, refused.len() as u32) {
        coll_dress::coll_release(c);
        emit("player_wear_live_failed", &[("why", "model own pieces refused".into())]);
        return Some(finish(j, false));
    }
    if j.whom == Who::Player {
        // Publish OWNERS_OUTFIT before OUTFIT_REQUEST so pswap's outfit_entered hook lets our Wear look pass through.
        crate::appearance::note_worn(&j.pairs);
    }
    match coll_dress::apply_begin(c, j.who) {
        Ok(coll_dress::Apply::Wait { coll, key, request }) => {
            emit("player_wear_live_requested", &[("request", request.to_string())]);
            j.step = Step::LiveWait { coll, key, since: now };
            None
        }
        Ok(coll_dress::Apply::Done(ok)) => {
            emit(if ok { "player_wear_live_applied" } else { "player_wear_live_failed" }, &[("how", "force".into())]);
            Some(finish(j, ok))
        }
        Err(why) => {
            emit("player_wear_live_failed", &[("why", pl::clean(&why))]);
            Some(finish(j, false))
        }
    }
}

/// The end of a job: one summary line and one status line for the menu. `live` = the live look went on.
fn finish(j: &mut Job, live: bool) -> bool {
    if live && j.whom == Who::Player {
        // worn over an appearance (Lucia as Vicki): kept, so the look comes back with these clothes (appearance.rs)
        crate::appearance::note_worn(&j.pairs);
    }
    j.live_only.sort_unstable();
    j.live_only.dedup();
    let persistent = j.plan.is_some();
    let n_live = j.live_only.len();
    emit(
        "player_wear_done",
        &[("inventory", persistent.to_string()), ("calls", j.calls.len().to_string()), ("call_failed", j.call_failed.len().to_string()), ("not_persistent", n_live.to_string()), ("not_persistent_items", list(&j.live_only)), ("live", live.to_string())],
    );
    if j.whom == Who::Partner {
        // the other lead (parked by the story system): the wardrobe is what the title dresses them from when they appear
        let n = j.name;
        match (persistent, live) {
            (true, true) => tell(&format!("{n} wears this look now; {n}'s wardrobe keeps it."), true),
            (true, false) => tell(&format!("Saved in {n}'s wardrobe; shown when {n} next appears."), true),
            (false, true) => tell(&format!("{n} wears this look for now only: the wardrobe could not keep it."), false),
            (false, false) => tell(&format!("Wear on {n} failed: nothing could go on. See the log."), false),
        }
        return persistent || live;
    }
    match (persistent, n_live, live) {
        (true, 0, _) => tell("Wearing this look. Your wardrobe keeps it.", true),
        (true, n, true) => tell(&format!("Wearing this look. {n} piece{} for now only (not in your wardrobe).", if n == 1 { "" } else { "s" }), true),
        (true, n, false) => tell(&format!("Your wardrobe keeps this look; {n} piece{} could not go on.", if n == 1 { "" } else { "s" }), false),
        (false, _, true) => tell("Wearing this look for now only: your wardrobe could not keep it.", false),
        (false, _, false) => tell("Wear failed: nothing could go on. See the log.", false),
    }
    persistent || live
}

/// True when any active save/load memory signal is non-zero (`SIG_AUTOSAVE` is sticky after the first autosave and is
/// intentionally not checked; `SIG_BUSY2` tracks active save busy state alongside `SIG_SAVE_STATE` and `SIG_LOAD`).
fn save_signals_busy(save_state: Option<u32>, busy2: Option<u32>, load: Option<u8>) -> bool {
    save_state.is_some_and(|v| v != 0) || busy2.is_some_and(|v| v != 0) || load.is_some_and(|v| v != 0)
}

/// Deduplicates `(item, variant)` pairs by item id, keeping the first occurrence (prevents twin/eye-child rewrites
/// such as `0x9342c964 -> 0xfffb00c0` from creating a duplicate refused item in the outfit collection).
fn dedup_pairs(pairs: &mut Vec<(u32, u32)>) {
    let mut seen = Vec::with_capacity(pairs.len());
    pairs.retain(|(item, _)| {
        if seen.contains(item) {
            false
        } else {
            seen.push(*item);
            true
        }
    });
}

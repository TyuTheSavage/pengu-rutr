//! Whole-outfit dressing of the preview copy (findings/CL-collection-dressing.md). The takeover (frame thread,
//! `probe_logic::Takeover`) decides the look: the player's worn items, with a preview in its slot. It posts the look
//! here; the copy's own script (VISE tick, `preview_copy::tick` while the copy stands) turns it into ONE outfit
//! collection and ONE apply, instead of a DirectEquipItem per piece (run 10, 12-10: both copies refused every equip once
//! they wore 56 pieces; the player wears 82 because the title dresses it from outfit collections).
//!
//! Method: Modmee (KLVS and Z-ROX, GPL-3.0-or-later; THIRD-PARTY, see NOTICE.md) `plugin.cpp` coll_new / coll_capture /
//! coll_items / coll_insert / internal_request / coll_request_id / request_loaded / apply_request, its apply_mode=1;
//! native hashes from VISE (letilav0, MIT). Engine routines behind each native: findings/BU-clothing-render-path.md 2.1.
//!
//! Per look, on the copy's script thread:
//! 1. once per copy: REQUEST_OUTFIT_COLLECTION, COPY_PED_OUTFIT_TO_COLLECTION(player), the collection's (item, variant)
//!    pairs read under the title's outfit lock (OUTFIT_LOOKUP, entry +76 count, +80 pairs), RELEASE: the player's variants;
//! 2. REQUEST_OUTFIT_COLLECTION; INSERT_OUTFIT_COLLECTION_ITEM per pair (`var << 32 | item`);
//! 3. OUTFIT_REQUEST 0x27993D0(coll, owner 6, done, failed) (the title's own request, no native); its key from
//!    GET_APPEARANCE_OF_OUTFIT_COLLECTION; HAS_OUTFIT_REQUEST_LOADED(key) polled (bounded, COLL_LOAD_MS);
//! 4. APPLY_INVENTORY_ITEM_TO_PED(copy, key, false) (= DirectEquipItem with the collection's key); RELEASE.
//!    Without the OUTFIT_REQUEST routine (bytes differ): FORCE_APPLY_OUTFIT_AND_OV_FROM_COLL, else
//!    FORCE_APPLY_OUTFIT_FROM_COLL, then RELEASE (Modmee apply_mode 0).
//!
//! UNVERIFIED in the title (none of this has run): that an applied collection replaces the copy's whole outfit (Modmee's
//! Naked relies on it); that the copy, still invisible, accepts the apply; that the player's captured pairs are the 82
//! pieces of its worn list; that INSERT accepts the default variant 0x44E21C90 for picks.
//! A native VISE refuses (or a routine whose bytes differ, or a fault) makes whole-outfit dressing Unavailable for the
//! session: the takeover falls back to piece by piece and says so (`takeover_coll_fallback`).

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::Mutex;

use crate::preview_copy::{base, rd, site_ok, Site, H};
use crate::probe_logic::{self as pl, DressAnswer};
use crate::vise_link::invoke;

/// Config `preview_dress` (default collection).
pub static ENABLED: AtomicBool = AtomicBool::new(true);
/// The player's model key (frame thread, `probe_live`), for the header of the player's pairs file. 0 = not read.
pub static PLAYER_MODEL: AtomicU64 = AtomicU64::new(0);

/// Whole looks the copy was dressed in: each rebuilds every piece's render state, so the dyes on it are gone
/// (`garment_rgb` dyes the pieces again; owner 12-17: Random look dyes flipped back to stock in the menu).
pub static COPY_DRESSED: AtomicU64 = AtomicU64::new(0);
/// The look of the latest whole dress counted in `COPY_DRESSED`: only its pieces get their dyes again (a fursuit over a
/// Random look left the replaced shirt listed in its slot, and its dye went onto the fur, owner 12-17).
pub static DRESSED_LOOK: Mutex<Vec<u32>> = Mutex::new(Vec::new());
/// Stores the player's model; a change to another known model drops the session's lead-specific learning.
pub fn set_player_model(m: u64) {
    let prev = PLAYER_MODEL.swap(m, Relaxed);
    if prev != 0 && m != 0 && prev != m {
        pl::reset_lead_session();
    }
}
/// Ground truth for variants: the player's (item, variant) pairs, rewritten once per copy beside the DLL.
const PAIRS_FILE: &str = "villain-wear-player-pairs.tsv";
/// The current copy's base look went on (the copy may be shown).
static FIRST_APPLIED: AtomicBool = AtomicBool::new(false);
/// Sticky for the session: why whole-outfit dressing cannot work.
static REFUSED: Mutex<Option<String>> = Mutex::new(None);

use crate::nat;

/// Game routines (RVAs in game_scarlett_master.exe 1.0.2.1, first 16 bytes checked; Modmee plugin.cpp).
const S_OUTFIT_REQUEST: Site = Site { rva: 0x0279_93D0, bytes: [0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0x98, 0x00, 0x00, 0x00, 0x89, 0xce, 0x48, 0x8d] };
const S_OUTFIT_LOOKUP: Site = Site { rva: 0x0277_2490, bytes: [0x0f, 0xb7, 0xc1, 0x3b, 0x05, 0x3b, 0x10, 0x13, 0x05, 0x73, 0x21, 0xc1, 0xe0, 0x07, 0x48, 0x8d] };
const S_LOCK_ENTER: Site = Site { rva: 0x0000_4B40, bytes: [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x8b, 0x69, 0x1c, 0x48] };
const S_LOCK_LEAVE: Site = Site { rva: 0x04D9_DAB0, bytes: [0x48, 0x8b, 0x01, 0xff, 0x49, 0x10, 0x75, 0x2a, 0x49, 0xb8, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff] };
const RVA_OUTFIT_LOCK: usize = 0x0789_5AB8;
const OUTFIT_ITEM_COUNT: usize = 76;
const OUTFIT_ITEMS: usize = 80;
/// The request owner the title's script requests use (`mov r8b, 6`, findings/BU 4.5; Modmee OWNER_SCRIPT).
const OWNER_SCRIPT: i32 = 6;
/// A requested look that does not load in this long is given up (Modmee waits 15 s for a person's look).
const COLL_LOAD_MS: u64 = 15_000;

struct Want {
    seq: u32,
    ped: usize,
    look: Vec<u32>,
    /// Variants given by an outfit of the Outfits category (they win over the player's own).
    vars: Vec<(u32, u32)>,
}

#[derive(Clone, Copy)]
enum How {
    /// OUTFIT_REQUEST, then APPLY_INVENTORY_ITEM_TO_PED once the key is resident.
    Request { key: (u64, u64) },
}

struct Job {
    seq: u32,
    coll: u32,
    how: How,
    since: u64,
    asked: u32,
    refused: u32,
    look: Vec<u32>,
}

/// A look built and requested ahead (the card capture's next card), not applied: a later post of the same look and
/// variants adopts it (no build, its load already under way). Modmee thumbs.inc prefetch (KLVS, Z-ROX,
/// GPL-3.0-or-later). At most one; released when another replaces it, the copy goes, or it is not used in time.
struct Pre {
    ped: usize,
    look: Vec<u32>,
    vars: Vec<(u32, u32)>,
    coll: u32,
    key: (u64, u64),
    since: u64,
    asked: u32,
    refused: u32,
}

/// A prefetched look not used in this long is let go.
const PRE_KEEP_MS: u64 = 30_000;

struct State {
    copy: H,
    /// The player's (item, variant) pairs, read once per copy; empty = not readable (default variants are used).
    player: Option<Vec<(u32, u32)>>,
    job: Option<Job>,
    pre: Option<Pre>,
}

static WANT: Mutex<Option<Want>> = Mutex::new(None);
static ANSWER: Mutex<(u32, DressAnswer)> = Mutex::new((0, DressAnswer::Pending));
static STATE: Mutex<State> = Mutex::new(State { copy: (0, 0), player: None, job: None, pre: None });
/// Set when Protagonist Swap changes the live player's character look while the menu is open, forcing `st.player`
/// variants to be re-captured from the newly dressed player ped on the next tick.
static PLAYER_PAIRS_STALE: AtomicBool = AtomicBool::new(false);

pub fn mark_player_pairs_stale() {
    PLAYER_PAIRS_STALE.store(true, Relaxed);
}
static PREFETCH: Mutex<Option<Want>> = Mutex::new(None);
/// The current copy's player variants (`State::player`), for the frame thread's single equips (`dress_pairs`).
static PLAYER_PAIRS: Mutex<Option<Vec<(u32, u32)>>> = Mutex::new(None);

/// Mandy parlor diagnostics (12-13, findings/DG-mandy-parlor.md): the pairs of the last look built for her copy, and
/// how many of her looks were probed so far (bounded: insert probes cost extra collections).
static PARLOR_LAST: Mutex<Option<Vec<(u32, u32)>>> = Mutex::new(None);
static PARLOR_PROBED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// 0 = off: the insert probes and worn snapshots create collections (off for the memory-only trace, 12-13).
const PARLOR_PROBE_LOOKS: u32 = 0;

/// Mandy parlor memory trace (12-13, findings/DG-mandy-parlor.md): after her first applied look, her ped is read at
/// these offsets (ms) with memory reads only (no native, no collection): handle, model, the direct worn list and whether
/// the title's item table still knows each piece of that look.
const PARLOR_TRACE_MS: [u64; 6] = [0, 250, 500, 1000, 2000, 3000];
struct ParlorTrace {
    ped: usize,
    seq: u32,
    items: Vec<u32>,
    since: u64,
    next: usize,
}
static PARLOR_TRACE: Mutex<Option<ParlorTrace>> = Mutex::new(None);
static PARLOR_TRACED: AtomicBool = AtomicBool::new(false);

fn parlor_trace_start(ped: usize, seq: u32, items: Vec<u32>, now: u64) {
    if PARLOR_TRACED.swap(true, Relaxed) {
        return;
    }
    if let Ok(mut g) = PARLOR_TRACE.lock() {
        *g = Some(ParlorTrace { ped, seq, items, since: now, next: 0 });
    }
}

/// Any tick: the samples that are due. Ends after the last offset, or when her ped is no longer the parlor copy.
fn parlor_trace_tick(now: u64) {
    let Ok(mut g) = PARLOR_TRACE.try_lock() else { return };
    let Some(t) = g.as_mut() else { return };
    while t.next < PARLOR_TRACE_MS.len() && now.saturating_sub(t.since) >= PARLOR_TRACE_MS[t.next] {
        let at = now.saturating_sub(t.since);
        let parlor_now = crate::target::status().parlor;
        let b = base();
        let r = pl::read_ped(&crate::live::ProcMem, b, t.ped);
        let worn: Option<Vec<u32>> = r.meta.and_then(|m| pl::read_worn(&crate::live::ProcMem, m).ok()).map(|(w, _)| w.iter().map(|x| x.item).collect());
        let known = |item: u32| -> &'static str {
            let Some(mt) = r.mtype else { return "nomtype" };
            match pl::metaped_lookup(&crate::live::ProcMem, b, mt, item) {
                Ok(pl::Lookup::Found(rec)) if crate::mem::u32(rec + pl::DEF_ITEM) == Some(item) => "known",
                Ok(pl::Lookup::Found(_)) => "badrec",
                Ok(pl::Lookup::Absent) => "absent",
                Ok(pl::Lookup::NotBuilt) => "notbuilt",
                Err(_) => "err",
            }
        };
        let pieces: Vec<String> = t
            .items
            .iter()
            .map(|i| format!("{i:08x}:{}:{}", known(*i), worn.as_ref().map_or("?", |w| if w.contains(i) { "worn" } else { "off" })))
            .collect();
        emit(
            "parlor_trace",
            &[
                ("seq", t.seq.to_string()),
                ("at_ms", PARLOR_TRACE_MS[t.next].to_string()),
                ("real_ms", at.to_string()),
                ("ped", format!("0x{:x}", t.ped)),
                ("still_parlor", (parlor_now == t.ped).to_string()),
                ("ent", r.ent.map_or("-".into(), |e| e.to_string())),
                ("model", r.model_key.map_or("-".into(), pl::hex64)),
                ("mtype", r.mtype.map_or("-".into(), |m| m.to_string())),
                ("worn_n", worn.as_ref().map_or("-".into(), |w| w.len().to_string())),
                ("worn", worn.as_ref().map_or("-".into(), |w| w.iter().map(|i| format!("{i:08x}")).collect::<Vec<_>>().join(","))),
                ("pieces", pieces.join(",")),
            ],
        );
        t.next += 1;
    }
    if t.next >= PARLOR_TRACE_MS.len() {
        *g = None;
    }
}

/// Inserts `pairs` in order into a throwaway collection (never requested or applied) and logs each answer:
/// `item:var:ok`, `item:var:def` (refused, then taken on the default variant, as the real build retries) or
/// `item:var:no`.
fn parlor_insert_probe(label: &str, seq: u32, pairs: &[(u32, u32)]) {
    let c = match coll_new() {
        Ok(Some(c)) => c,
        _ => return emit("parlor_diag_insert", &[("label", label.into()), ("seq", seq.to_string()), ("result", "no_free_collection".into())]),
    };
    let mut out = Vec::with_capacity(pairs.len());
    let mut no = 0;
    for (item, var) in pairs {
        let ok = invoke(nat::INSERT_OUTFIT_COLLECTION_ITEM, &[u64::from(c), pl::coll_pair(*item, *var)]).is_some_and(truthy);
        let tag = if ok {
            "ok"
        } else if *var != pl::DEFAULT_PACK && invoke(nat::INSERT_OUTFIT_COLLECTION_ITEM, &[u64::from(c), pl::coll_pair(*item, pl::DEFAULT_PACK)]).is_some_and(truthy) {
            "def"
        } else {
            no += 1;
            "no"
        };
        out.push(format!("{item:08x}:{var:08x}:{tag}"));
    }
    let held = coll_items(c).map_or("-".into(), |v| v.len().to_string());
    coll_release(c);
    emit("parlor_diag_insert", &[("label", label.into()), ("seq", seq.to_string()), ("pieces", pairs.len().to_string()), ("refused", no.to_string()), ("held", held), ("pairs", out.join(","))]);
}

/// Her worn (item, variant) pairs as the title copies them off the ped now.
fn parlor_worn_snapshot(label: &str, seq: u32, ped: H) {
    let pairs = match capture(ped) {
        Ok(p) => p.iter().map(|(i, v)| format!("{i:08x}:{v:08x}")).collect::<Vec<_>>().join(","),
        Err(e) => format!("err_{}", pl::clean(&e)),
    };
    emit("parlor_diag_worn", &[("label", label.into()), ("seq", seq.to_string()), ("pairs", pairs)]);
}

fn set_player_pairs(p: Option<Vec<(u32, u32)>>) {
    if let Ok(mut g) = PLAYER_PAIRS.lock() {
        *g = p;
    }
}

/// Frame thread: the (item, variant) pairs a whole-outfit dress of `look` would use (as `tick` builds them: the
/// player's variants under `vars`, fur defaults, live twins and colourways), for the takeover's single equips. None
/// before the copy's player variants are read.
pub fn dress_pairs(look: &[u32], vars: &[(u32, u32)]) -> Option<Vec<(u32, u32)>> {
    let player = PLAYER_PAIRS.try_lock().ok()?.clone()?;
    let (mut pairs, _) = pl::with_vars_over(look, vars, &player);
    pl::fix_fur_default_vars(&mut pairs, &crate::no_default_var);
    crate::add_items::twin_pairs(&mut pairs, pl::edited_body(), "single");
    Some(pairs)
}

fn emit(ev: &str, kv: &[(&str, String)]) {
    crate::probe_live::emit_ext(ev, kv);
}

/// Frame thread: whole-outfit dressing can be asked for (the takeover checks the stand-in is the preview copy).
pub fn ready() -> Result<(), String> {
    if !ENABLED.load(Relaxed) {
        return Err("preview_dress = pieces".into());
    }
    if !crate::vise_link::attached() {
        return Err("VISE not attached".into());
    }
    if let Some(why) = REFUSED.try_lock().ok().and_then(|r| r.clone()) {
        return Err(why);
    }
    Ok(())
}

/// The copy may be shown: its first look went on, or whole-outfit dressing will not happen.
pub fn dressed_or_off() -> bool {
    FIRST_APPLIED.load(Relaxed) || ready().is_err()
}

/// Frame thread: the look for `ped`; replaces an older look not taken yet.
pub fn post(seq: u32, ped: usize, look: &[u32]) {
    post_vars(seq, ped, look, &[]);
}

/// As `post`, with the variants an outfit gives some of the look's items.
pub fn post_vars(seq: u32, ped: usize, look: &[u32], vars: &[(u32, u32)]) {
    if let Ok(mut w) = WANT.try_lock() {
        *w = Some(Want { seq, ped, look: covered(look), vars: vars.to_vec() });
    }
}

/// The look with the chest and hips covered (`probe_logic::modest`): no look the copy shows is nude.
pub(crate) fn covered(look: &[u32]) -> Vec<u32> {
    let mut l = look.to_vec();
    // a card capture dresses every piece as it is: its pictures are what teaches the guard what does not draw (owner 12-16)
    if crate::card_capture::is_on() {
        return l;
    }
    // a model that can't wear player clothing (an NPC's own outfits) gets no player underwear: it pushes the outfit's
    // own top out of its slot (owner 12-16). Only once the title left pieces of its outfit off (`under_npc`) does it
    // get the underwear, under everything.
    if crate::model_swap::foreign_catalog() {
        if under_npc(false) && !cac_core::addon::is_loaded() {
            let male = pl::edited_body() == Some(cac_core::Gender::Male);
            let (bra, briefs, boxers) = pl::MODEST_FALLBACK;
            let under: &[u32] = if male { &[boxers] } else { &[bra, briefs] };
            for &u in under.iter().rev() {
                if !l.contains(&u) {
                    l.insert(0, u);
                }
            }
        }
        return l;
    }
    // pieces the title never draws on this body would take a slot and show skin: they stay out
    let body = match crate::target::status().model {
        0 => PLAYER_MODEL.load(Relaxed),
        m => m,
    };
    let mut bad = crate::card_capture::unwearable_on(body);
    bad.extend(pl::undrawn_items());
    let male = pl::edited_body() == Some(cac_core::Gender::Male);
    let info = |i: u32| crate::catalog().and_then(|c| c.get(i)).map(|it| (it.category.clone(), it.name.clone()));
    let had_hair = l.iter().any(|&i| info(i).is_some_and(|(c, _)| c == "Hairstyles"));
    pl::modest(&mut l, male, &|i| bad.contains(&i), &info);
    // a look with no eye item (a save dropped the runtime-only eye child) leaves empty sockets: the lead's own eye
    // goes on (owner 12-17: no eyes on menu open)
    let base = crate::preview_copy::base();
    if base != 0 && l.len() >= 15 && !l.iter().any(|&i| crate::pswap::wears::item_is_eye(base, i)) {
        l.push(if male { 0x9035_5d25 } else { 0x9b09_8d4e });
    }
    // a hairstyle that does not draw here went out with the rest: the lead keeps their own hair, never bald
    let own = pl::LEAD_HAIR.load(Relaxed);
    if had_hair && own != 0 && !bad.contains(&own) && !l.iter().any(|&i| info(i).is_some_and(|(c, _)| c == "Hairstyles")) {
        l.push(own);
    }
    l
}

/// The stand-in (by its ped) whose own outfit lost pieces: it wears underwear under its looks from then on.
static UNDER_NPC_PED: AtomicUsize = AtomicUsize::new(0);

/// Whether the current stand-in wears underwear under its own outfits; `set`: from now on (true when newly set).
pub(crate) fn under_npc(set: bool) -> bool {
    let ped = crate::target::status().copy;
    if ped == 0 {
        return false;
    }
    if set {
        return UNDER_NPC_PED.swap(ped, Relaxed) != ped;
    }
    UNDER_NPC_PED.load(Relaxed) == ped
}

/// The stand-in is gone (released, destroyed, save load): its ped address may be reused, so forget it.
pub(crate) fn forget_under_npc() {
    UNDER_NPC_PED.store(0, Relaxed);
}

/// Frame thread: build and load `look` ahead of its post (the card capture's next card); replaces an older one.
pub fn prefetch(ped: usize, look: &[u32], vars: &[(u32, u32)]) {
    if let Ok(mut w) = PREFETCH.try_lock() {
        *w = Some(Want { seq: 0, ped, look: covered(look), vars: vars.to_vec() });
    }
}

fn drop_pre(st: &mut State, why: &str) {
    if let Some(p) = st.pre.take() {
        coll_release(p.coll);
        emit("coll_prefetch_dropped", &[("pieces", p.asked.to_string()), ("why", why.to_string())]);
    }
}

/// Frame thread: the answer for `seq` (Pending until the copy's script has dealt with it).
pub fn poll(seq: u32) -> DressAnswer {
    match ANSWER.try_lock() {
        Ok(a) if a.0 == seq => a.1.clone(),
        _ => DressAnswer::Pending,
    }
}

fn answer(seq: u32, a: DressAnswer) {
    if let Ok(mut s) = ANSWER.lock() {
        *s = (seq, a);
    }
}

fn refuse(seq: u32, why: &str) {
    emit("coll_unavailable", &[("seq", seq.to_string()), ("why", pl::clean(why))]);
    if let Ok(mut r) = REFUSED.lock() {
        r.get_or_insert_with(|| why.to_string());
    }
    answer(seq, DressAnswer::Unavailable(why.to_string()));
}

fn truthy(r: [u64; 4]) -> bool {
    r[0] as u32 != 0
}

pub(crate) fn coll_new() -> Result<Option<u32>, String> {
    let r = invoke(nat::REQUEST_OUTFIT_COLLECTION, &[]).ok_or("REQUEST_OUTFIT_COLLECTION refused by VISE")?;
    let c = r[0] as u32;
    Ok(pl::coll_valid(c).then_some(c))
}

pub(crate) fn coll_release(c: u32) {
    if pl::coll_valid(c) {
        let _ = invoke(nat::RELEASE_OUTFIT_COLLECTION, &[u64::from(c)]);
    }
}

/// The collection's (item, variant) pairs, read under the title's outfit lock (Modmee coll_items). None: routines not
/// this build's, or the entry unreadable.
pub(crate) fn coll_items(c: u32) -> Option<Vec<(u32, u32)>> {
    let b = base();
    if b == 0 || !site_ok(b, &S_OUTFIT_LOOKUP) || !site_ok(b, &S_LOCK_ENTER) || !site_ok(b, &S_LOCK_LEAVE) {
        return None;
    }
    let enter: extern "win64" fn(usize) = unsafe { std::mem::transmute(b + S_LOCK_ENTER.rva) };
    let leave: extern "win64" fn(usize) = unsafe { std::mem::transmute(b + S_LOCK_LEAVE.rva) };
    let lookup: extern "win64" fn(u32) -> usize = unsafe { std::mem::transmute(b + S_OUTFIT_LOOKUP.rva) };
    let lock = b + RVA_OUTFIT_LOCK;
    // SAFETY: the title's lock routines (bytes checked) on its outfit lock; guarded. The lookup is guarded on its own so a
    // fault there still leaves the lock.
    crate::guard::guarded(|| enter(lock)).ok()?;
    let e = crate::guard::guarded(|| lookup(c)).unwrap_or(0);
    let mut out = None;
    if e >= 0x10000 {
        if let (Some(n), Some(p)) = (crate::mem::u32(e + OUTFIT_ITEM_COUNT), rd(e + OUTFIT_ITEMS)) {
            let n = (n as usize).min(pl::COLL_MAX_ITEMS);
            let mut raw = vec![0u8; n * 8];
            if n == 0 || crate::mem::bytes(p, &mut raw) {
                out = Some(raw.chunks_exact(8).map(|k| (u32::from_le_bytes([k[0], k[1], k[2], k[3]]), u32::from_le_bytes([k[4], k[5], k[6], k[7]]))).collect());
            }
        }
    }
    let _ = crate::guard::guarded(|| leave(lock));
    out
}

/// The player's pairs (COPY_PED_OUTFIT_TO_COLLECTION). Err: a native refused.
pub(crate) fn capture(player: H) -> Result<Vec<(u32, u32)>, String> {
    let Some(c) = coll_new()? else { return Ok(Vec::new()) };
    let ok = invoke(nat::COPY_PED_OUTFIT_TO_COLLECTION, &[player.0, player.1, u64::from(c)]);
    let items = match ok {
        None => {
            coll_release(c);
            return Err("COPY_PED_OUTFIT_TO_COLLECTION refused by VISE".into());
        }
        Some(r) if truthy(r) => coll_items(c).unwrap_or_default(),
        Some(_) => Vec::new(),
    };
    coll_release(c);
    Ok(items)
}

const APPLY_LOAD_MS: u64 = 15_000;

pub(crate) enum Apply {
    Wait { coll: u32, key: (u64, u64), request: u8 },
    Done(bool),
}

pub(crate) fn apply_begin(c: u32, who: H) -> Result<Apply, String> {
    let b = base();
    if b != 0 && site_ok(b, &S_OUTFIT_REQUEST) {
        let (done, failed) = ([0u64; 4], [0u64; 4]);
        // SAFETY: the title's outfit request (bytes checked), a live collection id, two zeroed delegate blocks (Modmee
        // internal_request); guarded.
        let f: extern "win64" fn(u32, i32, *const u64, *const u64) -> u8 = unsafe { std::mem::transmute(b + S_OUTFIT_REQUEST.rva) };
        let Ok(request) = crate::guard::guarded(|| f(c, OWNER_SCRIPT, done.as_ptr(), failed.as_ptr())) else {
            coll_release(c);
            return Err("OUTFIT_REQUEST faulted".into());
        };
        if let Some(key) = invoke(nat::GET_APPEARANCE_OF_OUTFIT_COLLECTION, &[u64::from(c)]).and_then(|r| pl::coll_key(r[0], r[1])) {
            return Ok(Apply::Wait { coll: c, key, request });
        }
    }
    let ok = invoke(nat::FORCE_APPLY_OUTFIT_AND_OV_FROM_COLL, &[u64::from(c), 0, who.0, who.1, 0, 0, 0]).is_some_and(truthy)
        || invoke(nat::FORCE_APPLY_OUTFIT_FROM_COLL, &[u64::from(c), 0, who.0, who.1, 0]).is_some_and(truthy);
    coll_release(c);
    Ok(Apply::Done(ok))
}

pub(crate) fn apply_poll(who: H, coll: u32, key: (u64, u64), since: u64, now: u64) -> Option<Result<(), String>> {
    let out = match invoke(nat::HAS_OUTFIT_REQUEST_LOADED, &[key.0, key.1]) {
        None => Err("HAS_OUTFIT_REQUEST_LOADED refused by VISE".into()),
        Some(r) if truthy(r) => match invoke(nat::APPLY_INVENTORY_ITEM_TO_PED, &[who.0, who.1, key.0, key.1, 0]) {
            Some(r) if truthy(r) => Ok(()),
            r => Err(format!("APPLY_INVENTORY_ITEM_TO_PED refused ({})", r.map_or("by VISE".into(), |r| (r[0] as u32).to_string()))),
        },
        Some(_) if now.saturating_sub(since) > APPLY_LOAD_MS => Err("the outfit did not load in 15 s".into()),
        Some(_) => return None,
    };
    coll_release(coll);
    Some(out)
}

/// The player's pairs as captured (overwrites the file; written through a rename): a `# model` header, then
/// `item<TAB>variant` hex lines.
fn write_pairs(p: &[(u32, u32)]) {
    let mut text = format!("# villain-wear player pairs (COPY_PED_OUTFIT_TO_COLLECTION of the player), model {}\n# item\tvariant\n", pl::hex64(PLAYER_MODEL.load(Relaxed)));
    for (i, v) in p {
        text.push_str(&format!("{i:08x}\t{v:08x}\n"));
    }
    let ok = crate::write_beside_atomic(PAIRS_FILE, &text);
    emit("coll_player_pairs_file", &[("pairs", p.len().to_string()), ("written", ok.to_string())]);
}

/// Lets go of the look in flight (the copy is going, or a new copy came). Any script tick (the natives are ped-free).
pub fn drop_all() {
    let Ok(mut st) = STATE.lock() else { return };
    if let Some(j) = st.job.take() {
        coll_release(j.coll);
        emit("coll_dropped", &[("seq", j.seq.to_string())]);
    }
    drop_pre(&mut st, "copy_gone");
    if let Ok(mut w) = WANT.lock() {
        *w = None;
    }
    if let Ok(mut p) = PREFETCH.lock() {
        *p = None;
    }
    st.copy = (0, 0);
    st.player = None;
    set_player_pairs(None);
    FIRST_APPLIED.store(false, Relaxed);
}

/// Builds `want` into a collection and asks the title's outfit request for it, without applying (prefetch). None: not
/// possible now (no request routine, a native refused, nothing inserted); never marks the session refused.
fn build_ahead(st: &State, want: &Want, now: u64) -> Option<Pre> {
    let b = base();
    if b == 0 || !site_ok(b, &S_OUTFIT_REQUEST) {
        return None;
    }
    let (mut pairs, _) = pl::with_vars_over(&want.look, &want.vars, st.player.as_deref().unwrap_or_default());
    pl::fix_fur_default_vars(&mut pairs, &crate::no_default_var);
    crate::add_items::twin_pairs(&mut pairs, pl::edited_body(), "build_ahead");
    let c = coll_new().ok().flatten()?;
    let mut refused = 0u32;
    let mut ref_all = Vec::new();
    for (item, var) in &pairs {
        match invoke(nat::INSERT_OUTFIT_COLLECTION_ITEM, &[u64::from(c), pl::coll_pair(*item, *var)]) {
            Some(r) if truthy(r) => {}
            Some(_) => {
                refused += 1;
                ref_all.push(*item);
            }
            None => {
                coll_release(c);
                return None;
            }
        }
    }
    let asked = pairs.len() as u32;
    // the parlor copy losing her own head / body pieces: not built ahead (the post itself checks and reports)
    if refused >= asked || (want.ped == crate::target::status().parlor && crate::parlor::protected(want.ped, &ref_all).is_some()) {
        coll_release(c);
        return None;
    }
    let (done, failed) = ([0u64; 4], [0u64; 4]);
    let f: extern "win64" fn(u32, i32, *const u64, *const u64) -> u8 = unsafe { std::mem::transmute(b + S_OUTFIT_REQUEST.rva) };
    // SAFETY: as in `tick`: the title's outfit request (bytes checked) on a live collection; guarded.
    if crate::guard::guarded(|| f(c, OWNER_SCRIPT, done.as_ptr(), failed.as_ptr())).is_err() {
        coll_release(c);
        return None;
    }
    let Some(key) = invoke(nat::GET_APPEARANCE_OF_OUTFIT_COLLECTION, &[u64::from(c)]).and_then(|r| pl::coll_key(r[0], r[1])) else {
        coll_release(c);
        return None;
    };
    Some(Pre { ped: want.ped, look: want.look.clone(), vars: want.vars.clone(), coll: c, key, since: now, asked, refused })
}

/// The copy's script thread (VISE tick, inside the script that owns the copy), every tick while the copy stands.
pub fn tick(copy: H, player: H, copy_ped: usize, now: u64) {
    if !ENABLED.load(Relaxed) || copy_ped == 0 {
        return;
    }
    parlor_trace_tick(now);
    let Ok(mut st) = STATE.try_lock() else { return };
    if st.copy != copy {
        if let Some(j) = st.job.take() {
            coll_release(j.coll);
        }
        drop_pre(&mut st, "new_copy");
        *st = State { copy, player: None, job: None, pre: None };
        if copy_ped == crate::target::status().parlor && PARLOR_LAST.lock().ok().is_some_and(|g| g.is_none()) {
            PARLOR_PROBED.store(0, Relaxed);
        }
        set_player_pairs(None);
        FIRST_APPLIED.store(false, Relaxed);
    }
    // the look in flight: loaded yet?
    if let Some(job) = st.job.as_ref() {
        let How::Request { key } = job.how;
        let (seq, coll, since, asked, refused) = (job.seq, job.coll, job.since, job.asked, job.refused);
        let look = job.look.clone();
        match invoke(nat::HAS_OUTFIT_REQUEST_LOADED, &[key.0, key.1]) {
            None => {
                st.job = None;
                coll_release(coll);
                return refuse(seq, "HAS_OUTFIT_REQUEST_LOADED refused by VISE");
            }
            Some(r) if truthy(r) => {
                st.job = None;
                let applied = invoke(nat::APPLY_INVENTORY_ITEM_TO_PED, &[copy.0, copy.1, key.0, key.1, 0]);
                coll_release(coll);
                let kv = [("seq", seq.to_string()), ("pieces", asked.to_string()), ("refused", refused.to_string()), ("load_ms", now.saturating_sub(since).to_string())];
                match applied {
                    None => return refuse(seq, "APPLY_INVENTORY_ITEM_TO_PED refused by VISE"),
                    Some(r) if truthy(r) => {
                        emit("coll_applied", &kv);
                        if let Ok(mut l) = DRESSED_LOOK.lock() {
                            *l = look;
                        }
                        COPY_DRESSED.fetch_add(1, Relaxed);
                        FIRST_APPLIED.store(true, Relaxed);
                        answer(seq, DressAnswer::Applied { asked, refused });
                        if copy_ped == crate::target::status().parlor {
                            let items = PARLOR_LAST.lock().ok().and_then(|g| g.clone()).unwrap_or_default().iter().map(|p| p.0).collect();
                            parlor_trace_start(copy_ped, seq, items, now);
                            parlor_trace_tick(now);
                        }
                        if copy_ped == crate::target::status().parlor && PARLOR_PROBED.load(Relaxed) < PARLOR_PROBE_LOOKS {
                            parlor_worn_snapshot("after_apply", seq, copy);
                        }
                    }
                    Some(_) => {
                        emit("coll_apply_false", &kv);
                        answer(seq, DressAnswer::Failed("APPLY_INVENTORY_ITEM_TO_PED returned false".into()));
                    }
                }
            }
            Some(_) if now.saturating_sub(since) > COLL_LOAD_MS => {
                st.job = None;
                coll_release(coll);
                emit("coll_timeout", &[("seq", seq.to_string()), ("pieces", asked.to_string())]);
                answer(seq, DressAnswer::Failed("the look did not load in 15 s".into()));
            }
            Some(_) => {}
        }
        return;
    }
    if st.pre.as_ref().is_some_and(|p| now.saturating_sub(p.since) > PRE_KEEP_MS) {
        drop_pre(&mut st, "unused");
    }
    // a new look
    let Some(want) = WANT.try_lock().ok().and_then(|mut w| w.take()) else {
        // nothing to dress now: the next card's look is built and requested ahead (no underwear collection is held
        // loaded: a held one leaked its bra onto the copy and the look's top went, owner 12-16)
        if let Some(pw) = PREFETCH.try_lock().ok().and_then(|mut w| w.take()) {
            let same = st.pre.as_ref().is_some_and(|p| p.ped == pw.ped && p.look == pw.look && p.vars == pw.vars);
            if !same && pw.ped == copy_ped && st.player.is_some() && REFUSED.lock().ok().is_some_and(|r| r.is_none()) {
                drop_pre(&mut st, "replaced");
                if let Some(pre) = build_ahead(&st, &pw, now) {
                    emit("coll_prefetch", &[("pieces", pre.asked.to_string()), ("refused", pre.refused.to_string()), ("key", format!("{}:{}", pl::hex64(pre.key.0), pl::hex64(pre.key.1)))]);
                    st.pre = Some(pre);
                }
            }
        }
        return;
    };
    let seq = want.seq;
    // the look was built ahead: adopt it (its load is under way or done)
    if st.pre.as_ref().is_some_and(|p| p.ped == want.ped && p.look == want.look && p.vars == want.vars) {
        let p = st.pre.take().expect("checked");
        emit("coll_prefetch_used", &[("seq", seq.to_string()), ("pieces", p.asked.to_string()), ("ahead_ms", now.saturating_sub(p.since).to_string())]);
        st.job = Some(Job { seq, coll: p.coll, how: How::Request { key: p.key }, since: now, asked: p.asked, refused: p.refused, look: p.look.clone() });
        return;
    }
    if let Some(why) = REFUSED.lock().ok().and_then(|r| r.clone()) {
        drop_pre(&mut st, "other_look");
        return answer(seq, DressAnswer::Unavailable(why));
    }
    if want.ped != copy_ped {
        // a look for the other stand-in of this script (the Mandy parlor copy and the lead copy switch over between
        // the frame thread's post and this tick): kept for that stand-in's tick, never failed (a failed base look counts
        // towards giving whole-outfit dressing up); the takeover's 20 s answer bound still holds
        let preview = crate::target::status();
        let other = preview.parlor;
        let lead = preview.copy;
        if want.ped != 0 && (want.ped == other || want.ped == lead) {
            if let Ok(mut w) = WANT.lock() {
                if w.is_none() {
                    *w = Some(want);
                }
            }
            return;
        }
        drop_pre(&mut st, "other_look");
        return answer(seq, DressAnswer::Failed("not the preview copy".into()));
    }
    drop_pre(&mut st, "other_look");
    // the player's variants, once per copy (or immediately after a live model/character swap)
    if st.player.is_none() || PLAYER_PAIRS_STALE.swap(false, Relaxed) {
        match capture(player) {
            Ok(p) => {
                emit("coll_player", &[("pairs", p.len().to_string()), ("source_is_player", (crate::preview_copy::player() == Some(player)).to_string())]);
                // the ground-truth file is the player's: not rewritten from the other lead or a person (target.rs)
                if crate::preview_copy::player() == Some(player) {
                    write_pairs(&p);
                }
                set_player_pairs(Some(p.clone()));
                st.player = Some(p);
            }
            Err(e) => return refuse(seq, &e),
        }
    }
    let (mut pairs, known) = pl::with_vars_over(&want.look, &want.vars, st.player.as_deref().unwrap_or_default());
    let fixed = pl::fix_fur_default_vars(&mut pairs, &crate::no_default_var);
    crate::add_items::twin_pairs(&mut pairs, pl::edited_body(), "preview");
    // Deduplicate by item id after twin/eye/skin rewrites (e.g. if both `9b098d4e` and `fffb00c0` were present).
    {
        let mut seen = Vec::with_capacity(pairs.len());
        pairs.retain(|(i, _)| {
            if seen.contains(i) {
                false
            } else {
                seen.push(*i);
                true
            }
        });
    }
    if !fixed.is_empty() {
        emit("coll_var_no_default", &[("seq", seq.to_string()), ("items", pl::item_list(&fixed))]);
    }
    let parlor = want.ped == crate::target::status().parlor;
    if parlor && PARLOR_PROBED.load(Relaxed) < PARLOR_PROBE_LOOKS {
        PARLOR_PROBED.fetch_add(1, Relaxed);
        parlor_worn_snapshot("before", seq, copy);
        let prev = PARLOR_LAST.lock().ok().and_then(|g| g.clone());
        if let Some(prev) = prev {
            // (1) her previous look again: refused too => any re-dress fails, not the tattoo
            parlor_insert_probe("previous_look_again", seq, &prev);
            let (minus_new, new_last) = pl::parlor_diag_orders(&prev, &pairs);
            // (2) this look without its new pieces, (3) with them inserted last: composition or insert order
            parlor_insert_probe("this_look_minus_new", seq, &minus_new);
            parlor_insert_probe("this_look_new_last", seq, &new_last);
        }
        parlor_insert_probe("this_look_as_built", seq, &pairs);
    }
    if parlor {
        if let Ok(mut g) = PARLOR_LAST.lock() {
            *g = Some(pairs.clone());
        }
    }
    let c = match coll_new() {
        Err(e) => return refuse(seq, &e),
        Ok(None) => return answer(seq, DressAnswer::Failed("no free outfit collection".into())),
        Ok(Some(c)) => c,
    };
    let mut refused = 0u32;
    let mut ref_list = Vec::new();
    let mut ref_all = Vec::new();
    for (item, var) in &pairs {
        match invoke(nat::INSERT_OUTFIT_COLLECTION_ITEM, &[u64::from(c), pl::coll_pair(*item, *var)]) {
            None => {
                coll_release(c);
                return refuse(seq, "INSERT_OUTFIT_COLLECTION_ITEM refused by VISE");
            }
            Some(r) if truthy(r) => {}
            Some(_) => {
                // a refused pair gets one more try on the default variant (a stale or foreign variant is the likely
                // cause when a model's own pieces are refused on re-entry; run 38, Raul: 22 of 40 refused)
                if *var != pl::DEFAULT_PACK && invoke(nat::INSERT_OUTFIT_COLLECTION_ITEM, &[u64::from(c), pl::coll_pair(*item, pl::DEFAULT_PACK)]).is_some_and(truthy) {
                    emit("coll_var_default_retry", &[("seq", seq.to_string()), ("item", pl::hex32(*item)), ("var", pl::hex32(*var))]);
                    continue;
                }
                // If a synthetic eye/skin/colourway child is ever refused, fall back to its original parent so eyes/body never vanish.
                if let Some(parent) = crate::add_items_logic::parent_of_added_child(*item) {
                    if invoke(nat::INSERT_OUTFIT_COLLECTION_ITEM, &[u64::from(c), pl::coll_pair(parent, pl::DEFAULT_PACK)]).is_some_and(truthy) {
                        emit("coll_child_fallback", &[("seq", seq.to_string()), ("child", pl::hex32(*item)), ("parent", pl::hex32(parent))]);
                        continue;
                    }
                }
                refused += 1;
                ref_all.push(*item);
                if ref_list.len() < 8 {
                    ref_list.push(*item);
                }
            }
        }
    }
    let asked = pairs.len() as u32;
    let held = coll_items(c).map_or("-".into(), |v| v.len().to_string());
    emit(
        "coll_built",
        &[("seq", seq.to_string()), ("coll", pl::hex32(c)), ("pieces", asked.to_string()), ("player_vars", known.to_string()), ("refused", refused.to_string()), ("refused_items", if ref_list.is_empty() { "-".into() } else { pl::item_list(&ref_list) }), ("held", held)],
    );
    if refused >= asked {
        coll_release(c);
        return answer(seq, DressAnswer::Failed("every piece refused".into()));
    }
    // a played model (model swap) whose own pieces were refused: such a look is never applied, the skin would go with
    // them (owner 12-11, Raul invisible on re-entry; the same pattern as the Mandy parlor below)
    if pl::own_pieces_lost(crate::model_swap::playing_other(), asked, refused) {
        coll_release(c);
        emit("coll_own_refused", &[("seq", seq.to_string()), ("asked", asked.to_string()), ("refused", refused.to_string()), ("items", pl::item_list(&ref_all[..ref_all.len().min(8)]))]);
        return answer(seq, DressAnswer::Failed("the model's own pieces were refused".into()));
    }
    // the Mandy parlor copy: a look that lost her own head / body pieces is never applied (run 37, 12-11: her head,
    // eyes and one more piece refused from the second tattoo preview on, she was dressed headless); the parlor copy is
    // given up for the session (tattoo cards on the clean Lucia copy, reported)
    if want.ped == crate::target::status().parlor {
        if let Some(lost) = crate::parlor::protected(want.ped, &ref_all) {
            coll_release(c);
            emit("coll_parlor_own_refused", &[("seq", seq.to_string()), ("items", pl::item_list(&lost))]);
            crate::parlor::fail(&format!("the title refused Mandy's own head or body pieces in a parlor look ({}); she would show without them", pl::item_list(&lost)));
            return answer(seq, DressAnswer::Failed("the parlor copy's own pieces refused".into()));
        }
    }
    let b = base();
    if b != 0 && site_ok(b, &S_OUTFIT_REQUEST) {
        let (done, failed) = ([0u64; 4], [0u64; 4]);
        let f: extern "win64" fn(u32, i32, *const u64, *const u64) -> u8 = unsafe { std::mem::transmute(b + S_OUTFIT_REQUEST.rva) };
        // SAFETY: the title's outfit request (bytes checked), a live collection id, two zeroed 32-byte delegate blocks
        // (Modmee internal_request); guarded.
        let Ok(rq) = crate::guard::guarded(|| f(c, OWNER_SCRIPT, done.as_ptr(), failed.as_ptr())) else {
            coll_release(c);
            return refuse(seq, "OUTFIT_REQUEST faulted");
        };
        let Some(r) = invoke(nat::GET_APPEARANCE_OF_OUTFIT_COLLECTION, &[u64::from(c)]) else {
            coll_release(c);
            return refuse(seq, "GET_APPEARANCE_OF_OUTFIT_COLLECTION refused by VISE");
        };
        let Some(key) = pl::coll_key(r[0], r[1]) else {
            coll_release(c);
            emit("coll_no_key", &[("seq", seq.to_string()), ("request", rq.to_string())]);
            return answer(seq, DressAnswer::Failed("the collection has no request key".into()));
        };
        emit("coll_requested", &[("seq", seq.to_string()), ("request", rq.to_string()), ("key", format!("{}:{}", pl::hex64(key.0), pl::hex64(key.1)))]);
        st.job = Some(Job { seq, coll: c, how: How::Request { key }, since: now, asked, refused, look: want.look.clone() });
        return;
    }
    // without the title's request routine: the force apply natives (Modmee apply_mode 0), at once
    let ov = invoke(nat::FORCE_APPLY_OUTFIT_AND_OV_FROM_COLL, &[u64::from(c), 0, copy.0, copy.1, 0, 0, 0]);
    let ok = match ov {
        Some(r) if truthy(r) => Some(true),
        _ => invoke(nat::FORCE_APPLY_OUTFIT_FROM_COLL, &[u64::from(c), 0, copy.0, copy.1, 0]).map(truthy),
    };
    coll_release(c);
    let kv = [("seq", seq.to_string()), ("pieces", asked.to_string()), ("refused", refused.to_string()), ("how", "force".into())];
    match ok {
        None => refuse(seq, "FORCE_APPLY_OUTFIT_FROM_COLL refused by VISE"),
        Some(true) => {
            emit("coll_applied", &kv);
            if let Ok(mut l) = DRESSED_LOOK.lock() {
                *l = want.look.clone();
            }
            COPY_DRESSED.fetch_add(1, Relaxed);
            FIRST_APPLIED.store(true, Relaxed);
            answer(seq, DressAnswer::Applied { asked, refused });
        }
        Some(false) => {
            emit("coll_apply_false", &kv);
            answer(seq, DressAnswer::Failed("FORCE_APPLY_OUTFIT_FROM_COLL returned false".into()));
        }
    }
}

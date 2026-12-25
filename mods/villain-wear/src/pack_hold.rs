//! Pack hold, the title side (findings/DW-pack-hold-build.md; findings/DQ-unloaded-packs.md s7-8 route A;
//! findings/DS-pack-fix-upstream.md). `pack_hold = on|off` (default on).
//!
//! A pack-only item is known to the title only while its owner model's wardrobe pack is loaded. While such an item is
//! used (its card pointed at in the menu, in the menu's look, or worn on the player) the owner's look is asked for:
//!
//! - look route (Kerosene looks.cpp, MIT): DEFAULT_LOOK 0x5B56080(out16, model number, 0) -> RequestMetaPedAsset
//!   0x7A0E80, IsMetaPedAssetResident 0x19E4DD0 polled; renewed while used, nothing to release;
//! - model route (Modmee 0.31.0 creator.inc hold_outfit, KLVS and Z-ROX, GPL-3.0-or-later), after
//!   `pack_hold_logic::LOOK_FALLBACK_MS`: ArchetypeFromHash 0xBF810 -> PED_OUTFIT_LIST 0xFB4C70 -> PED_OUTFIT_ID 0x75E940
//!   -> MODEL_REQUEST 0x7A0F90 (flags 6), polled with 0x32AC60, released with 0x52D56F0.
//!
//! "Known" is the memory-only item table lookup (`probe_logic::metaped_lookup`, = 0x65FB0) on either body. The UI
//! thread only notes wants (`note_hover`, `note_look`); every title call runs on the script tick (`tick`). The first 16 bytes
//! of every routine are checked against the loaded game_scarlett_master.exe (PE stamp 0x6AF783D4)
//! before the first call; any mismatch turns the feature off for the session (logged). Unload: DllMain sets a flag
//! only; the next script tick releases every held request.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Mutex, OnceLock};

use crate::live::ProcMem;
use crate::pack_hold_logic::{self as phl, Act, Owners, Route, Seen, Table};
use crate::preview_copy::{base, now_ms, site_ok, Site};
use crate::probe_logic as pl;

const S_ARCHETYPE: Site = Site { rva: 0x000B_F810, bytes: [0x56, 0x57, 0x55, 0x53, 0x48, 0x85, 0xc9, 0x74, 0x4b, 0x44, 0x8b, 0x15, 0xb4, 0x64, 0x61, 0x07] };
const S_DEFAULT_LOOK: Site = Site { rva: 0x05B5_6080, bytes: [0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xce, 0xc7, 0x41, 0x08, 0x00, 0x00] };
const S_REQUEST: Site = Site { rva: 0x007A_0E80, bytes: [0x56, 0x57, 0x48, 0x83, 0xec, 0x78, 0x4c, 0x89, 0xc8, 0x4c, 0x8b, 0x8c, 0x24, 0xb8, 0x00, 0x00] };
const S_RESIDENT: Site = Site { rva: 0x019E_4DD0, bytes: [0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xce, 0x48, 0x8d, 0x7c, 0x24, 0x20, 0x48, 0x89] };
const S_MODEL_REQUEST: Site = Site { rva: 0x007A_0F90, bytes: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x38] };
const S_MODEL_RELEASE: Site = Site { rva: 0x052D_56F0, bytes: [0x56, 0x48, 0x83, 0xec, 0x20, 0x0f, 0xb7, 0x01, 0xa9, 0xff, 0x3f, 0x00, 0x00, 0x75, 0x06, 0x48] };
const S_OUTFIT_LIST: Site = Site { rva: 0x00FB_4C70, bytes: [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x8b, 0x3d, 0xc2, 0x49, 0x8f, 0x06, 0x48, 0x85] };
const S_OUTFIT_ID: Site = Site { rva: 0x0075_E940, bytes: [0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0xb8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0xff, 0x44] };
const S_OUTFIT_LOADED: Site = Site { rva: 0x0032_AC60, bytes: [0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x38, 0x89, 0xc8, 0xf7, 0xd0, 0xa9, 0xff, 0xff] };
const SITES: [(&str, &Site); 9] = [
    ("ArchetypeFromHash", &S_ARCHETYPE),
    ("DEFAULT_LOOK", &S_DEFAULT_LOOK),
    ("RequestMetaPedAsset", &S_REQUEST),
    ("IsMetaPedAssetResident", &S_RESIDENT),
    ("MODEL_REQUEST", &S_MODEL_REQUEST),
    ("MODEL_REQUEST_RELEASE", &S_MODEL_RELEASE),
    ("PED_OUTFIT_LIST", &S_OUTFIT_LIST),
    ("PED_OUTFIT_ID", &S_OUTFIT_ID),
    ("PED_OUTFIT_LOADED", &S_OUTFIT_LOADED),
];
/// Direct outfit-by-model preload (iMex6K/ExtendedShops v1.1.2 `npc_outfits.cpp`, GPL-3.0):
/// `PED_OUTFIT_LIST` (+0x00FB4C70) -> `OUTFIT_ID_BY_MODEL` (+0x027946F0) -> `RequestMetaPedAsset` (+0x007A0E80, owner 6),
/// released via `MISC::_RELEASE_OUTFIT_REQUEST` (0x73D9CF64D8561193). Streams NPC-only kits without spawning peds.
const RVA_OUTFIT_BY_MODEL: usize = 0x0279_46F0;
const OUTFIT_BY_MODEL_HEAD: [u8; 10] = [0x56, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xCE, 0x48, 0xB8];
const DIRECT_OUTFIT_OWNER: u8 = 6;
const NAT_RELEASE_OUTFIT_REQUEST: u64 = 0x73D9_CF64_D856_1193;

/// Model record -> the hash its looks are filed under (DQ s8.1).
const RECORD_FILED: usize = 0x21c;
const NO_MODEL: u32 = 0x3f_ffff;
const MODEL_REQUEST_FLAGS: u8 = 6;
const REQUEST_INDEX_MASK: u16 = 0x3fff;

/// `pack_hold = on|off` (default on until `configure` reads the file).
pub static ON: AtomicBool = AtomicBool::new(true);
/// DllMain DETACH: the next tick releases everything.
static SHUTDOWN: AtomicBool = AtomicBool::new(false);
/// The title script (program) the parlor copy's pack is held for (cs_mandy's hold, `preview_copy::mandy_holder`); 0:
/// none. Taken when that hold is made, let go once from the same program when it ends (one ask, one release).
static PARLOR_BY: AtomicUsize = AtomicUsize::new(0);
/// When `PARLOR_BY` last ran (ms): a holder that stopped running is let go of after `PARLOR_OWNER_LOST_MS` (logged).
static PARLOR_SEEN: AtomicU64 = AtomicU64::new(0);
const PARLOR_OWNER_LOST_MS: u64 = 60_000;
/// Bumped when the menu's lists (loading / failed) change.
pub static UI_VERSION: AtomicU64 = AtomicU64::new(0);
/// The machine runs at most this often (memory reads of the player's worn list and the item tables).
const TICK_MS: u64 = 200;
static NEXT_MS: AtomicU64 = AtomicU64::new(0);

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct Id16([u32; 4]);
#[repr(C, align(16))]
struct Key([u8; 16]);
#[repr(C, align(32))]
struct Block32([u8; 32]);

/// 12-byte outfit request returned by `+0x027946F0` / `+0x007A0E80` (ExtendedShops v1.1.2, GPL-3.0).
/// Padded to 16 and aligned as `Key`, the input `ask_look` gives the same request routine.
#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct DirectOutfitReq {
    lo: u64,
    hi: u32,
    _pad: u32,
}

/// The model route's request for one owner.
struct ModelHold {
    word: u16,
    mid: u32,
    oid: Id16,
}

#[derive(Default)]
struct State {
    table: Table,
    /// Owner -> its look key (built once).
    looks: std::collections::HashMap<u64, [u8; 16]>,
    models: std::collections::HashMap<u64, ModelHold>,
    /// Owner -> direct outfit-by-model request (released via `MISC::_RELEASE_OUTFIT_REQUEST`).
    direct_outfits: std::collections::HashMap<u64, DirectOutfitReq>,
    /// Burst throttle: at most 3 outfit requests per 250 ms window (prevents tab-switch hitches).
    throttle: crate::perf_throttle_logic::BurstThrottle,
    /// 0 unchecked, 1 ok, 2 a prologue differs (off).
    sites: u8,
    /// The lists last handed to the UI (compared on the tick thread only).
    lists: (Vec<u32>, Vec<u32>),
}

/// What the UI thread writes and reads. Kept apart from `State` so the UI never waits on a tick's title calls: both
/// sides hold this lock only to copy a few words in or out (EH r18h P2 1).
#[derive(Default)]
struct Ui {
    /// Owned pieces the menu points at / previews, tab pre-warm items, and the owned pieces of the menu's look.
    menu_hover: Vec<u32>,
    menu_warm: Vec<u32>,
    menu_look: Vec<u32>,
    lists: (Vec<u32>, Vec<u32>),
}

static STATE: OnceLock<Mutex<State>> = OnceLock::new();
static UI: OnceLock<Mutex<Ui>> = OnceLock::new();
static OWNERS: OnceLock<Mutex<std::sync::Arc<Owners>>> = OnceLock::new();
/// Owners learned in play (beside the DLL): a piece of a character's outfit that is not in the base wardrobe.
const LEARNED_FILE: &str = "villain-wear-pack-owners-learned.tsv";

fn state() -> &'static Mutex<State> {
    STATE.get_or_init(|| Mutex::new(State::default()))
}

fn ui() -> &'static Mutex<Ui> {
    UI.get_or_init(|| Mutex::new(Ui::default()))
}

/// The item -> owner table beside the DLL (read once; missing file = empty table, logged), plus the owners learned in
/// play (`learn`).
pub fn owners() -> std::sync::Arc<Owners> {
    let m = OWNERS.get_or_init(|| {
        let mut t = match crate::read_data_or_builtin(phl::FILE, 4 * 1024 * 1024) {
            Some(text) => {
                let (t, bad) = phl::parse_owners(&text);
                crate::log(&format!("pack_hold: {} owned items, {} owners from {}{}", t.len(), t.values().map(|o| o.key).collect::<HashSet<_>>().len(), phl::FILE, if bad.is_empty() { String::new() } else { format!("; unreadable lines {bad:?}") }));
                t
            }
            None => {
                crate::log(&format!("pack_hold: {} not available", phl::FILE));
                Owners::new()
            }
        };
        if let Some(text) = crate::beside(LEARNED_FILE).and_then(|p| std::fs::read_to_string(p).ok()).filter(|t| t.len() < 4 * 1024 * 1024) {
            let (l, _) = phl::parse_owners(&text);
            let before = t.len();
            for (i, o) in l {
                t.entry(i).or_insert(o);
            }
            crate::log(&format!("pack_hold: {} more owned items learned in play ({LEARNED_FILE})", t.len() - before));
        }
        Mutex::new(std::sync::Arc::new(t))
    });
    m.lock().map(|g| g.clone()).unwrap_or_else(|e| e.into_inner().clone())
}

/// A character's outfits were read (Outfits tab): each of their pieces the base wardrobe does not hold gets that
/// character as its owner, so a look saved with it holds the right pack at the next load (owner 12-17: Sam's
/// pieces were refused at startup). Kept in `LEARNED_FILE`.
pub fn learn(model: u64, name: &str, pieces: impl IntoIterator<Item = u32>, in_wardrobe: impl Fn(u32) -> bool) {
    if model == 0 {
        return;
    }
    let cur = owners();
    let new: Vec<u32> = pieces.into_iter().filter(|i| *i != 0 && !cur.contains_key(i) && !in_wardrobe(*i)).collect::<HashSet<_>>().into_iter().collect();
    if new.is_empty() {
        return;
    }
    let Some(m) = OWNERS.get() else { return };
    let Ok(mut g) = m.lock() else { return };
    let mut t = (**g).clone();
    let name = name.replace(['\t', '\n'], " ");
    let mut lines = String::new();
    for i in &new {
        t.insert(*i, phl::Owner { key: model, name: name.clone() });
        lines.push_str(&format!("{i:08x}\t{model:016x}\t{name}\tlearned in play\n"));
    }
    *g = std::sync::Arc::new(t);
    drop(g);
    if let Some(p) = crate::beside(LEARNED_FILE) {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
            let _ = f.write_all(lines.as_bytes());
        }
    }
    crate::log(&format!("pack_hold: learned {} pieces owned by {name} ({model:016x})", new.len()));
}

/// villain-wear.txt: `pack_hold = on|off`.
pub fn configure(cfg_text: &str) {
    let (on, warn) = phl::parse_mode(cfg_text);
    ON.store(on, Relaxed);
    if let Some(w) = warn {
        crate::log(&format!("pack_hold: {w}"));
    }
    crate::log(&format!("pack_hold: {}", if on { "on" } else { "off" }));
}

/// Save-load teardown: release every held model request and clear cached pack/look state immediately.
pub fn on_save_load(base: usize) {
    if PARLOR_BY.swap(0, Relaxed) != 0 {
        crate::log("pack_hold parlor: cs_mandy pack let go on save_load");
    }
    PARLOR_SEEN.store(0, Relaxed);
    let Ok(mut s) = state().try_lock() else { return };
    let s = &mut *s;
    let now = now_ms();
    if !s.table.holds.is_empty() {
        let acts = s.table.release_all("save_load");
        run(s, base, acts, now);
        s.table.holds.clear();
    }
    for (owner, m) in s.models.drain() {
        release_model(base, m);
        crate::log(&format!("pack_hold drop owner={owner:016x} why=save_load"));
    }
    for (owner, req) in s.direct_outfits.drain() {
        release_direct_outfit(req);
        crate::log(&format!("pack_hold drop direct_outfit owner={owner:016x} why=save_load"));
    }
    s.looks.clear();
    publish(s);
}

/// The UI thread (menu backend): the card piece the menu points at / previews now. Only owned items are kept.
pub fn note_hover(item: u32) {
    note_hover_many([item]);
}

/// The UI thread (menu backend): all pieces of a hovered whole-look/preset. Only owned items are kept.
pub fn note_hover_many(items: impl IntoIterator<Item = u32>) {
    if !ON.load(Relaxed) {
        return;
    }
    let o = owners();
    if let Ok(mut s) = ui().lock() {
        s.menu_hover = items.into_iter().filter(|i| o.contains_key(i)).collect();
    }
}

/// The UI thread (menu backend): pre-warm packs for an active tab (e.g. Fur suit presets).
pub fn note_warm(items: impl IntoIterator<Item = u32>) {
    if !ON.load(Relaxed) {
        return;
    }
    let o = owners();
    if let Ok(mut s) = ui().lock() {
        s.menu_warm = items.into_iter().filter(|i| o.contains_key(i)).collect();
    }
}

/// The UI thread (menu backend): the menu's committed look (its kept pieces).
pub fn note_look(items: impl IntoIterator<Item = u32>) {
    if !ON.load(Relaxed) {
        return;
    }
    let o = owners();
    if let Ok(mut s) = ui().lock() {
        s.menu_look = items.into_iter().filter(|i| o.contains_key(i)).collect();
    }
}

/// The menu's lists: (items whose owner is loading, items whose owner was refused), sorted.
pub fn ui_lists() -> (Vec<u32>, Vec<u32>) {
    ui().lock().map(|u| u.lists.clone()).unwrap_or_default()
}

/// True while any item in `items` belongs to an NPC pack owner that has not finished loading
/// (and has not backed off). Used to wait briefly before applying a saved/startup outfit so
/// pack-only pieces (such as pants from another character's pack) are never silently dropped.
pub fn any_loading(items: &[u32]) -> bool {
    if !ON.load(Relaxed) {
        return false;
    }
    let o = owners();
    let Ok(s) = state().try_lock() else { return false };
    items.iter().any(|item| {
        let Some(owner) = o.get(item) else { return false };
        !matches!(
            s.table.holds.get(&owner.key).map(|h| h.phase),
            Some(phl::Phase::In { .. } | phl::Phase::Backoff { .. })
        )
    })
}

fn sites_ok(s: &mut State, b: usize) -> bool {
    if s.sites == 0 && b != 0 {
        let bad: Vec<&str> = SITES.iter().filter(|(_, site)| !site_ok(b, site)).map(|(n, _)| *n).collect();
        s.sites = if bad.is_empty() { 1 } else { 2 };
        crate::log(&format!("pack_hold: routines {}", if bad.is_empty() { "checked".to_string() } else { format!("differ ({}): feature off for this session", bad.join(", ")) }));
    }
    s.sites == 1
}

/// The script tick (VISE): wants, game reads, the hold machine, its requests and releases.
pub fn tick() {
    let b = base();
    if crate::vise_link::save_loading(b) {
        return;
    }
    let now = now_ms();
    if now < NEXT_MS.load(Relaxed) && !SHUTDOWN.load(Relaxed) {
        return;
    }
    NEXT_MS.store(now + TICK_MS, Relaxed);
    let Ok(mut s) = state().lock() else { return };
    let s = &mut *s;
    if SHUTDOWN.load(Relaxed) || !ON.load(Relaxed) {
        if PARLOR_BY.swap(0, Relaxed) != 0 {
            crate::log("pack_hold parlor: cs_mandy pack let go with every hold (unload / off)");
        }
        if !s.table.holds.is_empty() {
            let acts = s.table.release_all(if SHUTDOWN.load(Relaxed) { "unload" } else { "off" });
            run(s, b, acts, now);
            s.table.holds.clear();
            publish(s);
        }
        return;
    }
    if b == 0 || !sites_ok(s, b) {
        return;
    }
    let mut acts = parlor_wants(s, now);
    let in_cutscene = crate::vise_link::cutscene_playing();
    let o = owners();
    if o.is_empty() {
        run(s, b, acts, now);
        if in_cutscene {
            for h in s.table.holds.values_mut() {
                if matches!(h.phase, phl::Phase::Asked { .. } | phl::Phase::In { .. }) {
                    h.last_want = now;
                }
            }
        }
        let looks = &s.looks;
        let models = &s.models;
        let direct = &s.direct_outfits;
        let acts = s.table.tick(now, |owner, items| seen(b, owner, items, looks.get(&owner), models.get(&owner), direct.contains_key(&owner)));
        return run(s, b, acts, now);
    }
    // wants: the menu's while it is open (closed: preview-only holds let go DROP_MS later) and the player's worn items
    if crate::preview_copy::WANT.load(Relaxed) {
        // copied out under the short UI lock; hovered/previewed items prioritized ahead of look & warm items
        let menu: Vec<u32> = ui()
            .lock()
            .map(|u| crate::perf_throttle_logic::prioritize_wants(&u.menu_hover, &u.menu_look, &u.menu_warm))
            .unwrap_or_default();
        for i in menu {
            if let Some(ow) = o.get(&i) {
                acts.extend(s.table.want(ow.key, i, now));
            }
        }
    }
    // the Tattoos tab dresses her in Mandy's bikini (parlor mode, owner 12-13): cs_mandy's pack-only pieces are known
    // to the title only while her pack is held, so it is held while the tab is open
    static COVER_KNOWN: AtomicBool = AtomicBool::new(false);
    if crate::probe_logic::PARLOR_TAB.load(Relaxed) {
        for i in PARLOR_COVER {
            acts.extend(s.table.want(crate::parlor_logic::MANDY_MODEL, i, now));
        }
        // the bikini just came in: the waiting parlor look is dressed now (a preview re-dress)
        let known = PARLOR_COVER.iter().all(|&i| known(b, i));
        if known && !COVER_KNOWN.swap(true, Relaxed) {
            crate::log("pack_hold parlor: Mandy's bikini known, the Tattoos tab dresses her in it");
            crate::probe_logic::MAT_OVERRIDE_DIRTY.store(true, Relaxed);
        } else if !known {
            COVER_KNOWN.store(false, Relaxed);
        }
    }
    for i in player_worn(b) {
        if let Some(ow) = o.get(&i) {
            acts.extend(s.table.want(ow.key, i, now));
        }
    }
    run(s, b, acts, now);
    // Pause DROP_MS expiry during cutscenes so long (>30 s) cutscenes never release resident fur packs worn by clones.
    if in_cutscene {
        for h in s.table.holds.values_mut() {
            if matches!(h.phase, phl::Phase::Asked { .. } | phl::Phase::In { .. }) {
                h.last_want = now;
            }
        }
    }
    let models = &s.models;
    let looks = &s.looks;
    let direct = &s.direct_outfits;
    let acts = s.table.tick(now, |owner, items| seen(b, owner, items, looks.get(&owner), models.get(&owner), direct.contains_key(&owner)));
    run(s, b, acts, now);
    publish(s);
}

/// The parlor copy's pack (cs_mandy's own, `MANDY_PACK_ITEMS`): wanted while cs_mandy's hold for the parlor copy
/// stands, so her pack-only pieces stay in the item table from before the copy is made until it is done; then let go
/// once, from the program that held it (a holder that stopped running: after `PARLOR_OWNER_LOST_MS`, logged).
fn parlor_wants(s: &mut State, now: u64) -> Vec<Act> {
    let owner = crate::parlor_logic::MANDY_MODEL;
    let holder = crate::preview_copy::mandy_holder();
    let cur = crate::vise_link::script().map_or(0, |s| s.program);
    let by = PARLOR_BY.load(Relaxed);
    if by == 0 {
        if holder == 0 {
            return Vec::new();
        }
        PARLOR_BY.store(holder, Relaxed);
        PARLOR_SEEN.store(now, Relaxed);
        crate::log(&format!("pack_hold parlor hold owner={owner:016x} program={holder:#x} current={cur:#x} items={}", phl::MANDY_PACK_ITEMS.len()));
    }
    let by = PARLOR_BY.load(Relaxed);
    if cur == by {
        PARLOR_SEEN.store(now, Relaxed);
    }
    let done = holder != by;
    let lost = now.saturating_sub(PARLOR_SEEN.load(Relaxed)) > PARLOR_OWNER_LOST_MS;
    if done && (cur == by || lost) {
        PARLOR_BY.store(0, Relaxed);
        let why = if cur == by { "parlor_done" } else { "parlor_owner_lost" };
        crate::log(&format!("pack_hold parlor release owner={owner:016x} program={cur:#x} held_by={by:#x} same_script={} why={why}", cur == by));
        return s.table.finish(owner, why);
    }
    // still in use (or waiting for its program to run again): kept wanted, so DROP_MS never lets it go meanwhile
    let mut acts = Vec::new();
    for i in phl::MANDY_PACK_ITEMS {
        acts.extend(s.table.want(owner, i, now));
    }
    acts
}

/// The parlor copy's pack for its lifecycle (preview_copy, before the copy is made).
pub fn parlor_pack(now: u64) -> phl::ParlorPack {
    if !ON.load(Relaxed) {
        return phl::ParlorPack::Unprotected("pack_hold = off");
    }
    let Ok(s) = state().try_lock() else { return phl::ParlorPack::Loading };
    if s.sites == 2 {
        return phl::ParlorPack::Unprotected("pack_hold routines differ");
    }
    phl::parlor_pack(s.table.holds.get(&crate::parlor_logic::MANDY_MODEL), now)
}

fn publish(s: &mut State) {
    let lists = s.table.ui_lists(&owners());
    if lists != s.lists {
        s.lists = lists.clone();
        if let Ok(mut u) = ui().lock() {
            u.lists = lists;
        }
        UI_VERSION.fetch_add(1, Release);
    }
}

fn player_worn(b: usize) -> Vec<u32> {
    let p = pl::read_player(&ProcMem, b);
    let Some(meta) = p.meta else { return Vec::new() };
    pl::read_worn(&ProcMem, meta).map(|(w, _)| w.iter().map(|x| x.item).filter(|i| *i != 0).collect()).unwrap_or_default()
}

fn known(b: usize, item: u32) -> bool {
    (0..2u8).any(|t| pl::metaped_lookup(&ProcMem, b, t, item).is_ok_and(|l| l.fits()))
}

/// `direct`: an outfit-by-model request is held for the owner (no look key); it counts as resident once its kits are known.
fn seen(b: usize, _owner: u64, items: &[u32], look: Option<&[u8; 16]>, model: Option<&ModelHold>, direct: bool) -> Seen {
    let known = !items.is_empty() && items.iter().all(|i| known(b, *i));
    let look_in = look.is_some_and(|k| look_resident(b, k) == Some(true));
    let model_in = model.is_some_and(|m| model_loaded(b, m) == Some(true));
    Seen { resident: look_in || model_in || (direct && known), known }
}

fn run(s: &mut State, b: usize, acts: Vec<Act>, now: u64) {
    let mut more = Vec::new();
    for a in acts {
        match a {
            Act::Ask { owner, item, route: Route::Look, again } => {
                if !again && !s.throttle.try_take(now) {
                    continue;
                }
                if !s.looks.contains_key(&owner) {
                    match look_key(b, owner) {
                        Ok(k) => {
                            s.looks.insert(owner, k);
                        }
                        Err(e) => {
                            if !s.direct_outfits.contains_key(&owner) {
                                if let Some(req) = ask_direct_outfit(b, owner) {
                                    s.direct_outfits.insert(owner, req);
                                    crate::log(&format!(
                                        "pack_hold ask owner={owner:016x} item={item:08x} route=direct_outfit lo={:016x} hi={:08x}",
                                        req.lo, req.hi
                                    ));
                                    continue;
                                }
                            } else {
                                continue;
                            }
                            if !again {
                                crate::log(&format!("pack_hold ask owner={owner:016x} item={item:08x} route=look: {e} (the model route follows)"));
                            }
                            continue;
                        }
                    }
                }
                let k = s.looks[&owner];
                let ok = ask_look(b, &k);
                if !again || !ok {
                    crate::log(&format!("pack_hold ask owner={owner:016x} item={item:08x} route=look key={} ok={ok}", hex(&k)));
                }
            }
            Act::Ask { owner, item, route: Route::Model, again } => {
                if !s.throttle.try_take(now) {
                    continue;
                }
                if let Some(m) = s.models.remove(&owner) {
                    release_model(b, m);
                }
                match ask_model(b, owner) {
                    Ok(m) => {
                        crate::log(&format!("pack_hold ask owner={owner:016x} item={item:08x} route=model again={again} mid={:x} outfit={:08x} word={:04x}", m.mid, m.oid.0[0], m.word));
                        s.models.insert(owner, m);
                        s.table.model_asked(owner);
                    }
                    Err(e) => {
                        crate::log(&format!("pack_hold ask owner={owner:016x} item={item:08x} route=model: {e}"));
                        if !s.looks.contains_key(&owner) {
                            // neither route can be asked: refused (back-off)
                            more.extend(s.table.refuse(owner, &e, now));
                        }
                    }
                }
            }
            Act::Resident { owner, ms } => {
                let name = s.table.holds.get(&owner).map(|h| h.wanted.iter().map(|i| format!("{i:08x}")).collect::<Vec<_>>().join(",")).unwrap_or_default();
                crate::log(&format!("pack_hold in owner={owner:016x} ms={ms} contains={name}"));
                crate::add_items::patch_direct_diffuse_masks(b);
            }
            Act::Release { owner, why } => {
                if let Some(m) = s.models.remove(&owner) {
                    release_model(b, m);
                }
                if let Some(req) = s.direct_outfits.remove(&owner) {
                    release_direct_outfit(req);
                }
                crate::log(&format!("pack_hold drop owner={owner:016x} why={why}"));
            }
            Act::Refused { owner, why, backoff_ms } => {
                crate::log(&format!("pack_hold refused owner={owner:016x} why={why} backoff_s={}", backoff_ms / 1000));
            }
        }
    }
    if !more.is_empty() {
        run(s, b, more, now);
    }
}

fn hex(k: &[u8]) -> String {
    k.iter().map(|x| format!("{x:02x}")).collect()
}

/// The owner's model id for MODEL_REQUEST (ArchetypeFromHash, as Modmee model_id_of).
fn model_number(b: usize, owner: u64) -> Result<u32, String> {
    let f: extern "win64" fn(u64, *mut u32, u8) -> usize = unsafe { std::mem::transmute(b + S_ARCHETYPE.rva) };
    let mut id = NO_MODEL;
    let p: *mut u32 = &mut id;
    // SAFETY: ArchetypeFromHash (bytes checked) writing one u32 of ours (Modmee model_id_of); guarded.
    let arch = crate::guard::guarded(|| f(owner, p, 0)).map_err(|_| "ArchetypeFromHash faulted".to_string())?;
    if arch == 0 || id & NO_MODEL == NO_MODEL {
        return Err("the owner model is not in the title's model list".into());
    }
    Ok(id)
}

/// DEFAULT_LOOK(out, number, 0), accepted when it is filed under the model's own hash (+0x21C) and has an id.
fn look_key(b: usize, owner: u64) -> Result<[u8; 16], String> {
    // the model's number and record through the title's key map (memory reads; as appearance.rs look_key)
    let (number, record) = crate::outfits::model_of(b, owner).ok_or("the owner model is not in the title's model list (not loaded yet)")?;
    let filed = crate::mem::u32(record + RECORD_FILED).unwrap_or(0);
    if filed == 0 {
        return Err("the owner model has no wardrobe hash (+0x21C)".into());
    }
    let f: extern "win64" fn(*mut u8, u32, u32) = unsafe { std::mem::transmute(b + S_DEFAULT_LOOK.rva) };
    let mut k = Key([0; 16]);
    let p = k.0.as_mut_ptr();
    // SAFETY: DEFAULT_LOOK (bytes checked) filling 16 aligned bytes of ours (Kerosene looks.cpp); guarded.
    crate::guard::guarded(|| f(p, number, 0)).map_err(|_| "DEFAULT_LOOK faulted".to_string())?;
    let id = u32::from_le_bytes([k.0[0], k.0[1], k.0[2], k.0[3]]);
    let got = u32::from_le_bytes([k.0[4], k.0[5], k.0[6], k.0[7]]);
    if id == 0 || got != filed {
        return Err(format!("no look 0 (id {id:08x}, filed {got:08x} not {filed:08x})"));
    }
    Ok(k.0)
}

fn ask_look(b: usize, k: &[u8; 16]) -> bool {
    let f: extern "win64" fn(*mut u8, *const u8, u32, *const u8, *const u8, *const u8) = unsafe { std::mem::transmute(b + S_REQUEST.rva) };
    let key = Key(*k);
    let mut out = Block32([0; 32]);
    let pos = Key([0; 16]);
    let (a, c) = (Block32([0; 32]), Block32([0; 32]));
    let (o, kp, pp, ap, cp) = (out.0.as_mut_ptr(), key.0.as_ptr(), pos.0.as_ptr(), a.0.as_ptr(), c.0.as_ptr());
    // SAFETY: RequestMetaPedAsset (bytes checked) with our key, zeroed aligned position and delegate blocks (as
    // appearance.rs ask_files and Kerosene's requestPiece); guarded.
    crate::guard::guarded(|| f(o, kp, 0, pp, ap, cp)).is_ok()
}

fn look_resident(b: usize, k: &[u8; 16]) -> Option<bool> {
    let f: extern "win64" fn(*const u8) -> u8 = unsafe { std::mem::transmute(b + S_RESIDENT.rva) };
    let key = Key(*k);
    let p = key.0.as_ptr();
    // SAFETY: IsMetaPedAssetResident (bytes checked) reading our key; guarded.
    crate::guard::guarded(|| f(p)).ok().map(|r| r != 0)
}

/// Modmee hold_outfit: the model wearing its first outfit, asked with MODEL_REQUEST (a request word to release).
fn ask_model(b: usize, owner: u64) -> Result<ModelHold, String> {
    let mid = model_number(b, owner)?;
    let list: extern "win64" fn(u64) -> usize = unsafe { std::mem::transmute(b + S_OUTFIT_LIST.rva) };
    // SAFETY: PED_OUTFIT_LIST (bytes checked), a lookup by hash; guarded.
    let l = crate::guard::guarded(|| list(owner)).map_err(|_| "PED_OUTFIT_LIST faulted".to_string())?;
    let n = if l >= 0x10000 { crate::mem::u32(l + 4).unwrap_or(0) } else { 0 };
    let data = if l >= 0x10000 { crate::mem::u64(l + 8).unwrap_or(0) as usize } else { 0 };
    let first = if n > 0 && n <= 1024 && data >= 0x10000 { (0..n as usize).find_map(|i| crate::mem::u32(data + 0x20 * i).filter(|h| *h != 0)) } else { None };
    let outfit = first.ok_or("the owner model lists no outfit")?;
    let id_of: extern "win64" fn(*mut Id16, u32, u32) -> usize = unsafe { std::mem::transmute(b + S_OUTFIT_ID.rva) };
    let mut oid = Id16::default();
    let op: *mut Id16 = &mut oid;
    // SAFETY: PED_OUTFIT_ID (bytes checked) filling 16 aligned bytes of ours; guarded.
    crate::guard::guarded(|| id_of(op, mid, outfit)).map_err(|_| "PED_OUTFIT_ID faulted".to_string())?;
    if oid.0[0] == 0 {
        return Err(format!("no outfit id for {outfit:08x}"));
    }
    let req: extern "win64" fn(*mut u16, *const u32, *const Id16, *const u32, u8, u8, u8, *const Key) = unsafe { std::mem::transmute(b + S_MODEL_REQUEST.rva) };
    let mut word = 0u16;
    let mut o = oid;
    o.0[3] = 0;
    let (zero, extra) = (0u32, Key([0; 16]));
    let (wp, mp, opp, zp, ep): (*mut u16, *const u32, *const Id16, *const u32, *const Key) = (&mut word, &mid, &o, &zero, &extra);
    // SAFETY: MODEL_REQUEST (bytes checked) with Modmee's arguments (request_model_wearing, flags 6, 1, 1, zeroed
    // aligned extra); every pointer is ours and lives across the call; guarded.
    crate::guard::guarded(|| req(wp, mp, opp, zp, MODEL_REQUEST_FLAGS, 1, 1, ep)).map_err(|_| "MODEL_REQUEST faulted".to_string())?;
    if word & REQUEST_INDEX_MASK == 0 {
        return Err("MODEL_REQUEST gave no request".into());
    }
    Ok(ModelHold { word, mid, oid })
}

fn model_loaded(b: usize, m: &ModelHold) -> Option<bool> {
    let f: extern "win64" fn(u32, *const Id16, u32) -> u8 = unsafe { std::mem::transmute(b + S_OUTFIT_LOADED.rva) };
    let mut o = m.oid;
    o.0[3] = 0;
    let p: *const Id16 = &o;
    // SAFETY: PED_OUTFIT_LOADED (bytes checked) reading our id; guarded.
    crate::guard::guarded(|| f(m.mid, p, 0)).ok().map(|r| r != 0)
}

fn release_model(b: usize, mut m: ModelHold) {
    if m.word == 0 || b == 0 {
        return;
    }
    let f: extern "win64" fn(*mut u16) = unsafe { std::mem::transmute(b + S_MODEL_RELEASE.rva) };
    let p: *mut u16 = &mut m.word;
    // SAFETY: the release routine (bytes checked) on the word MODEL_REQUEST gave us (Modmee ol_word_drop); guarded.
    let _ = crate::guard::guarded(|| f(p));
}

fn direct_outfit_site_ok(b: usize) -> bool {
    let mut head = [0u8; 10];
    b != 0 && crate::mem::bytes(b + RVA_OUTFIT_BY_MODEL, &mut head) && head == OUTFIT_BY_MODEL_HEAD
}

/// Direct engine outfit-by-model preload (ExtendedShops v1.1.2 `npc_outfits.cpp`, GPL-3.0):
/// `PED_OUTFIT_LIST` (+0x00FB4C70) -> `OUTFIT_ID_BY_MODEL` (+0x027946F0) -> `RequestMetaPedAsset` (+0x007A0E80, owner 6).
/// Loads all of the model's character kits without spawning peds or requiring the model archetype to be resident.
fn ask_direct_outfit(b: usize, owner: u64) -> Option<DirectOutfitReq> {
    if !direct_outfit_site_ok(b) {
        return None;
    }
    let list: extern "win64" fn(u64) -> usize = unsafe { std::mem::transmute(b + S_OUTFIT_LIST.rva) };
    let l = crate::guard::guarded(|| list(owner)).ok()?;
    if l < 0x1_0000 {
        return None;
    }
    let count = crate::mem::u32(l + 4).unwrap_or(0);
    let data = crate::mem::u64(l + 8).unwrap_or(0) as usize;
    if count == 0 || count > 1024 || data < 0x1_0000 {
        return None;
    }
    let outfit = crate::mem::u32(data).filter(|&h| h != 0)?;

    let outfit_id: extern "win64" fn(*mut DirectOutfitReq, u64, u32) -> *mut DirectOutfitReq =
        unsafe { std::mem::transmute(b + RVA_OUTFIT_BY_MODEL) };
    let mut id = DirectOutfitReq::default();
    let id_ptr: *mut DirectOutfitReq = &mut id;
    crate::guard::guarded(|| outfit_id(id_ptr, owner, outfit)).ok()?;
    if id.lo == 0 && id.hi == 0 {
        return None;
    }

    let req_load: extern "win64" fn(
        *mut u8,
        *const DirectOutfitReq,
        u32,
        *const u8,
        *const u8,
        *const u8,
    ) -> *mut u8 = unsafe { std::mem::transmute(b + S_REQUEST.rva) };
    // the routine writes a 32-byte result, as `ask_look` gives it
    let mut out = Block32([0; 32]);
    let zero = Key([0; 16]);
    let (on_loaded, on_failed) = (Block32([0; 32]), Block32([0; 32]));
    let (lp, ip, zp, ap, fp) = (
        out.0.as_mut_ptr(),
        &id as *const DirectOutfitReq,
        zero.0.as_ptr(),
        on_loaded.0.as_ptr(),
        on_failed.0.as_ptr(),
    );
    crate::guard::guarded(|| req_load(lp, ip, u32::from(DIRECT_OUTFIT_OWNER), zp, ap, fp)).ok()?;
    let loading = DirectOutfitReq {
        lo: u64::from_le_bytes(out.0[0..8].try_into().unwrap_or_default()),
        hi: u32::from_le_bytes(out.0[8..12].try_into().unwrap_or_default()),
        _pad: 0,
    };
    if loading.lo == id.lo && loading.hi == id.hi {
        Some(loading)
    } else {
        None
    }
}

fn release_direct_outfit(req: DirectOutfitReq) {
    if req.lo == 0 && req.hi == 0 {
        return;
    }
    let _ = crate::vise_link::invoke(NAT_RELEASE_OUTFIT_REQUEST, &[req.lo, u64::from(req.hi)]);
}

/// Mandy's bikini, the parlor's cover (`probe_logic::PARLOR_BRA`, `PARLOR_BRIEF_F`).
const PARLOR_COVER: [u32; 2] = [crate::probe_logic::PARLOR_BRA, crate::probe_logic::PARLOR_BRIEF_F];

/// Whether the title knows Mandy's bikini now (her pack in): parlor mode strips a woman only then, so a refused bikini
/// never leaves her unclothed in the Tattoos tab.
pub fn parlor_cover_known() -> bool {
    let b = base();
    b != 0 && PARLOR_COVER.iter().all(|&i| known(b, i))
}

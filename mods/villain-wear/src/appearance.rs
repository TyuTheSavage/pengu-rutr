//! Appearance swap, live side (owner 12-11: "Become this character" = wear the character's whole look, head, body,
//! skin, hair and clothes, and stay Jason or Lucia; "Make sure my Lucia's skin is actually Vicki's"). First use, the
//! default config: `appearance = lucia:vicki#0` (Lucia permanently wears Vicki's look 0). No model change at all, so the
//! phone, messages, missions and saves stay Lucia's. findings/DV-appearance-swap.md has the addresses, how each was
//! checked against game_scarlett_master.exe 1.0.2.1, and the live checklist.
//!
//! On the title's script thread (VISE tick), every tick, one job at a time:
//! 1. putting the look on (Kerosene looks.cpp order): the look's 16-byte key from DEFAULT_LOOK 0x5B56080(out, model
//!    number, look) (the number from the title's model map, outfits.rs `model_of`); its files asked for with
//!    RequestMetaPedAsset 0x7A0E80; IsResident 0x19E4DD0 polled; OutfitRecord 0x2778940(key) gives the record whose
//!    +0x3D8 stamp DirectEquipItem 0x19E4E60(ped, key, 2 = whole look, stamp, done, failed) checks. Retried while the
//!    game says not yet, bounded (appearance_logic `Dressing`). What the owner wore over the look through the menu
//!    (player_wear `note_worn`) goes back instead, as one outfit collection (the coll_dress / player_wear method);
//! 2. the watcher (Kerosene "Keep It On"): twice a second the player's worn list is read (item, category); when the
//!    look's head / body / hair pieces are not more than half on (a vehicle, a cutscene, the safe house, a respawn, a
//!    load, the wardrobe dressed Lucia again) the look goes back, at most 5 times a minute, then it pauses and says so;
//! 3. Restore Original (the Character screen): what Lucia wore before her first look, captured exactly (item, variant)
//!    at that moment and kept in `villain-wear-appearance.txt`, goes back as one outfit collection, and every piece the
//!    look brought is checked off; never a default look. A guard then watches her (Kerosene's way back): a piece of the
//!    look back on her (a save made in it) and her own outfit goes back again, bounded;
//! 4. the preview copy: the menu dresses the copy from the player's own outfit, so a copy of Lucia wearing the look
//!    shows Vicki; a copy kept from before (parked) that does not show the look is given it once.
//!
//! Log lines (probe log and villain-wear.log): appearance_on, appearance_reapplied, appearance_paused, appearance_off,
//! appearance_failed, appearance_guard, appearance_copy, each with its reason.
//!
//! Never at the same time as the old look hooks (`character_hooks = on` does this through code patches) or Protagonist
//! Swap (removed, owner 12-11; `protag_swap = on` would load it): then this stays off and says why.
//!
//! THIRD-PARTY: Kerosene 0.11.0 (MIT, Copyright 2026 ACDevkit and the Kerosene contributors): the whole-look routine
//! order, signatures and timing (looks.cpp), the watcher and restore design (wearlook.cpp), body and hair category names
//! (metaped.cpp). Protagonist Swap (Sweet-Victory, GPL-3.0-or-later): the idea only, no code. Modmee (KLVS and Z-ROX,
//! GPL-3.0-or-later): the outfit collection request routine. VISE (letilav0, MIT): native hashes. See NOTICE.md.
//!
//! UNVERIFIED in the title (none of this has run): that DirectEquipItem mode 2 with another model's look puts Vicki's body
//! and head on Lucia's skeleton from a script tick (Kerosene 0.11.0 does exactly this from its script fiber; protag-swap
//! does it from its hooks); that an outfit collection holding Lucia's own body parts gives her body back (Restore); the
//! category hashes of worn-list entries (def +0x54) being the ones Kerosene names.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::Mutex;

use crate::coll_dress::{apply_begin, apply_poll, coll_new, coll_release, Apply};
use crate::appearance_logic::{self as al, Config, Decision, DressStep, Dressing, GuardDecision, Lead, Seen, Settle, StateFile};
use crate::preview_copy::{base, now_ms, player, rd, site_ok, Site, H};
use crate::probe_logic as pl;
use crate::vise_link::invoke;

use crate::nat;

/// Game routines (game_scarlett_master.exe 1.0.2.1, PE stamp 0x6AF783D4, SizeOfImage 0x0B06D000); the first 16 bytes
/// of each are checked against the loaded game binary before any call.
const S_DEFAULT_LOOK: Site = Site { rva: 0x05B5_6080, bytes: [0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xce, 0xc7, 0x41, 0x08, 0x00, 0x00] };
const S_REQUEST: Site = Site { rva: pl::FN_REQUEST, bytes: [0x56, 0x57, 0x48, 0x83, 0xec, 0x78, 0x4c, 0x89, 0xc8, 0x4c, 0x8b, 0x8c, 0x24, 0xb8, 0x00, 0x00] };
const S_RESIDENT: Site = Site { rva: pl::FN_RESIDENT, bytes: [0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xce, 0x48, 0x8d, 0x7c, 0x24, 0x20, 0x48, 0x89] };
const S_RECORD_OF: Site = Site { rva: 0x0277_8940, bytes: [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0x48, 0x8d, 0x74, 0x24, 0x28, 0x48, 0x89, 0xca, 0x48] };
const S_EQUIP: Site = Site { rva: pl::FN_EQUIP, bytes: [0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0x90, 0x00, 0x00, 0x00, 0x48, 0x8b, 0xb4, 0x24, 0xd8, 0x00] };
/// Model record -> the hash its looks are filed under (look key bytes 4..8 carry it).
const RECORD_FILED: usize = 0x21c;
/// Outfit record -> the stamp DirectEquipItem checks against its 4th argument (Kerosene looks.cpp, protag-swap token).
const RECORD_STAMP: usize = 0x3d8;
/// DirectEquipItem mode: the whole look (mode 1 is one piece).
const WHOLE_LOOK: u8 = 2;
/// Restore: the collection goes on at most this many times when a piece of the look stays.
const RESTORE_TRIES: u32 = 2;
/// The preview copy is given the look at most once per copy, and only after it has stood this long.
const COPY_AFTER_MS: u64 = 3_000;

/// The config (`configure`); None: not configured (the DLL never read it).
static CFG: Mutex<Option<Config>> = Mutex::new(None);
/// Nothing else swaps looks this session (no character_hooks, no Protagonist Swap): `wear_story` may turn the feature on.
static ALLOWED: AtomicBool = AtomicBool::new(false);
/// Protagonist Swap built in (pswap) puts the look on while the title dresses the lead; this module then only puts
/// the owner's saved outfit (`over`) back over it (owner 12-12 r19a: the swap swapped a body-less saved outfit for
/// the look's default clothes).
static OVER_ONLY: AtomicBool = AtomicBool::new(false);
/// The menu's story-character pick (owner 12-12: story characters are worn this way, Protagonist Swap dropped):
/// `lucia:<model>#0[, jason:...]`, read at start over the render config's `appearance` line, written by `wear_story`.
pub const PICK_FILE: &str = "villain-wear-appearance-pick.txt";
/// The feature runs (a lead has a look, and nothing else does the same).
static ON: AtomicBool = AtomicBool::new(false);
static ASK_RESTORE: AtomicBool = AtomicBool::new(false);
static ASK_WEAR: AtomicBool = AtomicBool::new(false);
/// The played model as last read (the menu's line).
static PLAYED: AtomicU64 = AtomicU64::new(0);
/// Status lines for the menu: (text, good).
static NOTES: Mutex<Vec<(String, bool)>> = Mutex::new(Vec::new());
/// What player_wear reported worn on the player (frame / script thread), taken by the tick.
static WORN_OVER: Mutex<Option<Vec<(u32, u32)>>> = Mutex::new(None);
static LIVE: Mutex<Option<Live>> = Mutex::new(None);
/// The menu's view (wearing, name) of the played lead, refreshed by the tick (read by the overlay thread).
static MENU: Mutex<Option<(bool, String)>> = Mutex::new(None);

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Key([u8; 16]);
#[repr(C, align(32))]
struct Block32([u8; 32]);
#[repr(C, align(16))]
struct Pos16([u8; 16]);

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    /// The look (or what was worn over it) on the lead: `first` this session.
    Wear { first: bool },
    /// Restore Original (the menu) or the guard's put-back (`guard`).
    Restore { guard: bool },
    /// The look on the preview copy (a parked copy from before).
    Copy,
}

enum Phase {
    /// The whole look: its files asked for, then DirectEquipItem.
    Dress { key: Key, d: Dressing },
    /// One outfit collection: built, requested, applied.
    Coll { coll: u32, key: (u64, u64), since: u64 },
    /// Worn lists sampled until they hold still.
    Settle(Settle),
}

struct Job {
    lead: Lead,
    kind: Kind,
    /// The CPed* dressed (the player, or the preview copy) and the player's handle (collections).
    ped: usize,
    handle: H,
    /// The lead's items just before (what the look brought is told apart from these).
    before: Vec<u32>,
    phase: Phase,
    /// Restore: tries so far.
    tries: u32,
    /// How the look went on: "look" (whole look) or "over" (what the owner wore over it).
    how: &'static str,
    why: String,
}

struct Live {
    file: StateFile,
    watch: [al::Watch; 2],
    guard: [al::Guard; 2],
    next: u64,
    ped: usize,
    control_since: u64,
    job: Option<Job>,
    /// The preview copy given the look (CPed*), so it is given it once.
    copy_done: usize,
    copy_since: u64,
    copy_seen: usize,
    /// After a failed put-on: not tried again before this (bounded backoff), and failures in a row.
    hold_until: [u64; 2],
    fails: [u32; 2],
    /// Owner 12-12 ("loaded with default clothing"): the lead's own clothes (item, variant; no person pieces) taken
    /// just before the whole look went on, put back over the look's body once it has landed.
    keep: [Vec<(u32, u32)>; 2],
}

fn emit(ev: &str, kv: &[(&str, String)]) {
    crate::probe_live::emit_ext(ev, kv);
    let line: Vec<String> = kv.iter().map(|(k, v)| format!("{k}={v}")).collect();
    crate::log(&format!("{ev} {}", line.join(" ")));
}

fn tell(s: &str, good: bool) {
    if let Ok(mut n) = NOTES.lock() {
        if n.len() < 8 {
            n.push((s.to_string(), good));
        }
    }
}

/// Start-up (lib.rs), with the render config's text. `hooks`: the old look hooks are on (`character_hooks`);
/// `protag_swap`: Protagonist Swap's DLL was loaded beside us.
pub fn configure(cfg_text: &str, protag_swap: bool, over_only: bool) {
    let (mut cfg, warnings) = al::parse_config(cfg_text);
    if let Some(Ok(t)) = crate::read_beside(PICK_FILE, 4096) {
        let (pick, w) = al::parse_spec_list(t.trim());
        for (i, s) in pick.leads.into_iter().enumerate() {
            if s.is_some() {
                cfg.leads[i] = s;
            }
        }
        crate::log(&format!("appearance: menu pick from {PICK_FILE}: {} ({} not understood)", t.trim(), w.len()));
    }
    for w in &warnings {
        crate::log(&format!("appearance: {w} (left out)"));
    }
    let what: Vec<String> = Lead::ALL.iter().filter_map(|l| cfg.get(*l).map(|s| format!("{} wears {} (model {}, look {})", l.name(), al::display_name(&s.name), pl::hex64(s.model), s.look))).collect();
    let on = (cfg.any() && (!protag_swap || over_only)) || over_only;
    OVER_ONLY.store(over_only, Release);
    if protag_swap && over_only {
        if cfg.any() {
            crate::log(&format!("appearance: over-only mode (Protagonist Swap swaps looks; tracking owner outfit for {})", what.join(", ")));
        } else {
            crate::log("appearance: over-only mode (appearance = off; tracking OVER_APPEARANCE + owner outfit for Protagonist Swap)");
        }
    } else if protag_swap {
        crate::log("appearance: OFF this session: Protagonist Swap is loaded (protag_swap = on); it swaps looks itself");
    } else if !cfg.any() {
        crate::log("appearance: off (appearance = off)");
    } else {
        crate::log(&format!("appearance: {} (config appearance = lucia:<model>#<look>[, jason:...] | off; default {})", what.join(", "), al::DEFAULT_SPEC));
    }
    let file = match crate::read_beside(al::STATE_FILE, al::STATE_MAX_BYTES) {
        None => StateFile::default(),
        Some(Ok(t)) => StateFile::parse(&t),
        Some(Err(e)) => {
            crate::log(&format!("appearance: {} not read ({e}); starting afresh", al::STATE_FILE));
            StateFile::default()
        }
    };
    if over_only {
        for lead in Lead::ALL {
            set_owners_outfit(lead, file.leads[lead.index()].over.iter().map(|p| p.0).collect());
        }
    }
    if let Ok(mut l) = LIVE.lock() {
        *l = Some(Live { file, watch: Default::default(), guard: Default::default(), next: 0, ped: 0, control_since: 0, job: None, copy_done: 0, copy_since: 0, copy_seen: 0, hold_until: [0; 2], keep: Default::default(), fails: [0; 2] });
    }
    if let Ok(mut c) = CFG.lock() {
        *c = Some(cfg);
    }
    ALLOWED.store(!protag_swap, Release);
    ON.store(on, Release);
}

/// The menu: `lead` (true = Lucia) wears story character `model`'s look 0 (`name` for the log and the menu), on the
/// played character and, through the watcher and the copy step, on the preview copy; kept in `PICK_FILE` for the next
/// start. Err = why not.
pub fn wear_story(lucia: bool, model: u64, name: &str) -> Result<&'static str, String> {
    if !ALLOWED.load(Acquire) {
        return Err("another look swapper is loaded (Protagonist Swap)".into());
    }
    let lead = lead_of(lucia);
    if model == lead.key() {
        return Err(format!("{} already is {name}", lead.name()));
    }
    let text = {
        let mut g = CFG.lock().map_err(|_| "busy".to_string())?;
        let c = g.get_or_insert_with(Config::default);
        c.leads[lead.index()] = Some(al::Spec { model, look: 0, name: name.to_string() });
        pick_text(c)
    };
    if !crate::write_beside_atomic(PICK_FILE, &text) {
        crate::log(&format!("appearance: {PICK_FILE} not written (the pick holds this session only)"));
    }
    ON.store(true, Release);
    ASK_WEAR.store(true, Release);
    emit("appearance_pick", &[("lead", lead.name().into()), ("model", pl::hex64(model)), ("name", name.into())]);
    Ok(lead.name())
}

/// The built-in Protagonist Swap now dresses `lucia`'s / Jason's lead as the story character `model` (Model tab): the
/// look state follows it, so the outfit saved over the previous character (with that character's body) is dropped and
/// not put back over the new one (owner 12-12: Mandy picked, menu close put the Vicki outfit back).
pub fn story_picked(lucia: bool, model: u64, name: &str) {
    let lead = lead_of(lucia);
    let spec = al::Spec { model, look: 0, name: name.to_string() };
    let text = spec.text();
    let list = {
        let Ok(mut g) = CFG.lock() else { return };
        let c = g.get_or_insert_with(Config::default);
        c.leads[lead.index()] = Some(spec);
        pick_text(c)
    };
    let _ = crate::write_beside_atomic(PICK_FILE, &list);
    if let Ok(mut g) = LIVE.lock() {
        if let Some(l) = g.as_mut() {
            l.file.for_spec(lead, &text);
            l.watch[lead.index()] = al::Watch::default();
            save(&l.file);
        }
    }
    set_owners_outfit(lead, Vec::new());
    // 12-13 (owner): with `wardrobe = always` the title re-dressed the lead in its own outfits seconds after Apply; the
    // title's wardrobe is held off for this lead (this session) until the owner switches it on in the menu again
    crate::pswap::settings::hold_pick(lead.index());
    emit("appearance_pick", &[("lead", lead.name().into()), ("model", pl::hex64(model)), ("name", name.into()), ("via", "protagonist_swap".into())]);
    // owner 12-13: the menu's stand-in shows the new character at once (it kept the old look until the menu closed)
    crate::coll_dress::mark_player_pairs_stale();
    crate::fitting::rebase();
}

/// The pick list as `PICK_FILE` text (`off` when no lead has one).
fn pick_text(c: &Config) -> String {
    let list: String = Lead::ALL.iter().filter_map(|l| c.get(*l).map(|s| format!("{}:{:016x}#{}", l.tag(), s.model, s.look))).collect::<Vec<_>>().join(", ");
    if list.is_empty() { "off\n".to_string() } else { format!("{list}\n") }
}

fn lead_of(lucia: bool) -> Lead {
    if lucia { Lead::Lucia } else { Lead::Jason }
}

fn set_owners_outfit(lead: Lead, items: Vec<u32>) {
    if let Ok(mut o) = crate::pswap::wears::OWNERS_OUTFIT.lock() {
        o[lead.index()] = items;
    }
}

fn drop_pick(lead: Lead) {
    let text = {
        let Ok(mut g) = CFG.lock() else { return };
        let c = g.get_or_insert_with(Config::default);
        c.leads[lead.index()] = None;
        pick_text(c)
    };
    let _ = crate::write_beside_atomic(PICK_FILE, &text);
    set_owners_outfit(lead, Vec::new());
}

/// The previous look's pieces to leave off the lead played now (`al::shed_pieces` over `worn`, the
/// copy's (item, slot) list); empty when none are listed.
pub fn shed_now(worn: &[(u32, u32)]) -> Vec<u32> {
    let Some(lead) = Lead::of_model(PLAYED.load(Relaxed)) else { return Vec::new() };
    let shed = LIVE.lock().ok().and_then(|g| g.as_ref().map(|l| l.file.leads[lead.index()].shed.clone())).unwrap_or_default();
    if shed.is_empty() { Vec::new() } else { al::shed_pieces(worn, &shed) }
}

/// Restore Original on a lead through Protagonist Swap: the story pick goes from the live config too, so the lead's
/// own clothes are no longer swapped for the character's (owner 12-16: Lucia restored, still in Sam's tank top).
pub fn story_dropped(lucia: bool) {
    let lead = lead_of(lucia);
    drop_pick(lead);
    emit("appearance_dropped", &[("lead", lead.name().into())]);
}

/// The menu's Restore Original.
pub fn request_restore() {
    ASK_RESTORE.store(true, Release);
}

/// The menu's "Wear <name>'s look" (after a Restore, or to take a pause back).
pub fn request_wear() {
    ASK_WEAR.store(true, Release);
}

pub fn take_notes() -> Vec<(String, bool)> {
    NOTES.lock().map(|mut n| std::mem::take(&mut *n)).unwrap_or_default()
}

/// The played lead's look for the menu: (wearing now, name); None when they have none (or the feature is off).
pub fn menu_state() -> Option<(bool, String)> {
    if !ON.load(Acquire) {
        return None;
    }
    MENU.lock().ok().and_then(|m| m.clone())
}

/// player_wear: a look was put on the player through the menu (its live pairs). Kept when it went on over the
/// appearance, so the watcher puts these clothes back instead of the bare look.
pub fn note_worn(pairs: &[(u32, u32)]) {
    if (!ON.load(Acquire) && !OVER_ONLY.load(Acquire)) || pairs.is_empty() {
        return;
    }
    if let Ok(mut w) = WORN_OVER.lock() {
        *w = Some(pairs.to_vec());
    }
}

/// Save-load teardown: drops any in-flight dress/restore job, releases an open outfit collection, and clears
/// per-session ped/copy state before the title tears down its scene.
pub fn on_save_load() {
    ASK_RESTORE.store(false, Release);
    ASK_WEAR.store(false, Release);
    if let Ok(mut w) = WORN_OVER.lock() {
        *w = None;
    }
    if let Ok(mut g) = LIVE.lock() {
        if let Some(l) = g.as_mut() {
            if let Some(job) = l.job.take() {
                if let Phase::Coll { coll, .. } = job.phase {
                    coll_release(coll);
                }
            }
            l.ped = 0;
            l.control_since = 0;
            l.copy_done = 0;
            l.copy_seen = 0;
            l.copy_since = 0;
            l.next = 0;
        }
    }
}

/// Nudges the appearance watcher to re-check on the next script tick (e.g. right after `model_swap` SwitchBack).
pub fn nudge() {
    if let Ok(mut g) = LIVE.try_lock() {
        if let Some(l) = g.as_mut() {
            l.next = 0;
            l.control_since = 0;
        }
    }
}

fn save(file: &StateFile) {
    if !crate::write_beside_atomic(al::STATE_FILE, &file.text()) {
        crate::log(&format!("appearance: {} could not be written", al::STATE_FILE));
    }
}

/// The player's CPed*, model key and worn list (item, category).
struct Me {
    ped: usize,
    model: u64,
    worn: Option<Vec<(u32, u32)>>,
}

fn read_ped(ped: usize) -> Me {
    let b = base();
    let r = pl::read_ped(&crate::live::ProcMem, b, ped);
    let worn = r.meta.and_then(|m| pl::read_worn(&crate::live::ProcMem, m).ok()).map(|(w, _)| w.iter().map(|s| (s.item, s.cat)).collect::<Vec<_>>()).filter(|w| !w.is_empty());
    Me { ped, model: r.model_key.unwrap_or(0), worn }
}

fn read_me() -> Option<Me> {
    let b = base();
    if b == 0 {
        return None;
    }
    let ped = rd(b + pl::PLAYER_PED_PTR).filter(|p| *p >= 0x10000)?;
    Some(read_ped(ped))
}

fn items(worn: &[(u32, u32)]) -> Vec<u32> {
    let mut v: Vec<u32> = worn.iter().map(|p| p.0).filter(|i| *i != 0).collect();
    v.sort_unstable();
    v.dedup();
    v
}

fn routines_ok(b: usize) -> Result<(), String> {
    for (name, s) in [("DEFAULT_LOOK", &S_DEFAULT_LOOK), ("RequestMetaPedAsset", &S_REQUEST), ("IsResident", &S_RESIDENT), ("OutfitRecord", &S_RECORD_OF), ("DirectEquipItem", &S_EQUIP)] {
        if !site_ok(b, s) {
            return Err(format!("the {name} routine differs from 1.0.2.1"));
        }
    }
    Ok(())
}

fn fault_text(f: crate::guard::Fault) -> String {
    format!("code {} at {}", pl::hex32(f.code), pl::hex64(f.address as u64))
}

/// The look's key: DEFAULT_LOOK(out, number, look), accepted when it is filed under the model's own hash and has an id.
fn look_key(model: u64, look: u32) -> Result<Key, String> {
    let b = base();
    routines_ok(b)?;
    let (number, record) = crate::outfits::model_of(b, model).ok_or("the look's model is not in the title's model list (not loaded yet)")?;
    let filed = crate::mem::u32(record + RECORD_FILED).unwrap_or(0);
    if filed == 0 {
        return Err("the look's model has no looks of its own".into());
    }
    let f: extern "win64" fn(*mut u8, u32, u32) = unsafe { std::mem::transmute(b + S_DEFAULT_LOOK.rva) };
    let mut k = Key([0; 16]);
    let p = k.0.as_mut_ptr();
    // SAFETY: the title's look routine (bytes checked) filling 16 aligned bytes of ours (Kerosene looks.cpp); guarded.
    crate::guard::guarded(|| f(p, number, look)).map_err(|e| format!("DEFAULT_LOOK faulted ({})", fault_text(e)))?;
    let id = u32::from_le_bytes([k.0[0], k.0[1], k.0[2], k.0[3]]);
    let got = u32::from_le_bytes([k.0[4], k.0[5], k.0[6], k.0[7]]);
    if id == 0 || got != filed {
        return Err(format!("the model has no look {look} (id {}, filed {} not {})", pl::hex32(id), pl::hex32(got), pl::hex32(filed)));
    }
    Ok(k)
}

fn resident(k: &Key) -> Option<bool> {
    let b = base();
    let f: extern "win64" fn(*const u8) -> u8 = unsafe { std::mem::transmute(b + S_RESIDENT.rva) };
    let p = k.0.as_ptr();
    // SAFETY: IsResident (bytes checked) reading our key; guarded.
    crate::guard::guarded(|| f(p)).ok().map(|r| r != 0)
}

fn ask_files(k: &Key) -> bool {
    let b = base();
    let f: extern "win64" fn(*mut u8, *const u8, u32, *const u8, *const u8, *const u8) = unsafe { std::mem::transmute(b + S_REQUEST.rva) };
    let mut out = Block32([0; 32]);
    let pos = Pos16([0; 16]);
    let (a, c) = (Block32([0; 32]), Block32([0; 32]));
    let (o, kp, pp, ap, cp) = (out.0.as_mut_ptr(), k.0.as_ptr(), pos.0.as_ptr(), a.0.as_ptr(), c.0.as_ptr());
    // SAFETY: RequestMetaPedAsset (bytes checked) with our key, zeroed aligned position and delegate blocks (as the
    // probe's request and Kerosene's requestPiece); guarded.
    crate::guard::guarded(|| f(o, kp, 0, pp, ap, cp)).is_ok()
}

/// 1 taken, 0 not yet, 2 no outfit record yet, -1 a fault.
fn dress(ped: usize, k: &Key) -> i32 {
    let b = base();
    let record_of: extern "win64" fn(*const u8) -> usize = unsafe { std::mem::transmute(b + S_RECORD_OF.rva) };
    let equip: extern "win64" fn(usize, *const u8, u8, u64, *const u8, *const u8) -> u8 = unsafe { std::mem::transmute(b + S_EQUIP.rva) };
    let kp = k.0.as_ptr();
    // SAFETY: OutfitRecord (bytes checked) reading our key; guarded.
    let Ok(record) = crate::guard::guarded(|| record_of(kp)) else { return -1 };
    let Some(stamp) = (record >= 0x10000).then(|| crate::mem::u64(record + RECORD_STAMP)).flatten() else { return 2 };
    let (a, c) = (Block32([0; 32]), Block32([0; 32]));
    let (ap, cp) = (a.0.as_ptr(), c.0.as_ptr());
    // SAFETY: DirectEquipItem (bytes checked): the CPed the caller just re-read, our key, mode 2, the record's stamp,
    // two zeroed delegate blocks (Kerosene looks.cpp guardedDress); guarded.
    match crate::guard::guarded(|| equip(ped, kp, WHOLE_LOOK, stamp, ap, cp)) {
        Ok(r) if r != 0 => 1,
        Ok(_) => 0,
        Err(_) => -1,
    }
}

// ------------------------------------------------------------------------------------------ outfit collections

/// The ped's outfit as (item, variant) pairs (COPY_PED_OUTFIT_TO_COLLECTION, read under the title's lock, released).
fn capture(h: H) -> Option<Vec<(u32, u32)>> {
    crate::coll_dress::capture(h).ok().filter(|p| !p.is_empty())
}

/// Lucia's or Jason's stored story outfit (read only, never released: it belongs to the character's record).
fn story_pairs(lead: Lead) -> Option<Vec<(u32, u32)>> {
    let ch = cac_core::outfits::character_of(lead.key())?;
    let outfit = invoke(nat::GET_PERSCHAR_OUTFIT, &[u64::from(ch)]).map(|r| r[0] as u32).filter(|o| *o != 0)?;
    let h = invoke(nat::GET_HANDLE_OF_PERSCHAR_OUTFIT, &[u64::from(ch), u64::from(outfit)]).map(|r| r[0] as u32).filter(|h| *h != 0 && pl::coll_valid(*h))?;
    crate::coll_dress::coll_items(h).filter(|p| !p.is_empty())
}

/// Clear the title's held story outfit override (e.g. composed look override 51181400) before Restore so it does not
/// flash the old look back (Kerosene wardrobe::clearHeldOutfit).
fn clear_held_outfit(lead: Lead) {
    let Some(ch) = cac_core::outfits::character_of(lead.key()) else { return };
    let cur = invoke(nat::GET_PERSCHAR_OUTFIT, &[u64::from(ch)]).map(|r| r[0] as u32).unwrap_or(0);
    if cur == 0 {
        return;
    }
    let ok = invoke(nat::SET_PERSCHAR_OUTFIT, &[u64::from(ch), 0]).is_some();
    emit("appearance_clear_held", &[("lead", lead.name().into()), ("outfit", pl::hex32(cur)), ("ok", ok.to_string())]);
}

/// One collection of `pairs` for the player `h`: requested (the title's own request) or force-applied.
fn coll_begin(h: H, pairs: &[(u32, u32)], now: u64) -> Result<Option<Phase>, String> {
    let c = coll_new()?.ok_or("no free outfit collection")?;
    let mut refused = 0usize;
    for (item, var) in pairs.iter().take(pl::COLL_MAX_ITEMS) {
        match invoke(nat::INSERT_OUTFIT_COLLECTION_ITEM, &[u64::from(c), pl::coll_pair(*item, *var)]) {
            None => {
                coll_release(c);
                return Err("INSERT_OUTFIT_COLLECTION_ITEM refused by VISE".into());
            }
            Some(r) if r[0] as u32 != 0 => {}
            Some(_) => refused += 1,
        }
    }
    if refused >= pairs.len() {
        coll_release(c);
        return Err("every piece refused".into());
    }
    Ok(match apply_begin(c, h)? {
        Apply::Wait { coll, key, .. } => Some(Phase::Coll { coll, key, since: now }),
        Apply::Done(true) => Some(Phase::Settle(Settle::new(now))),
        Apply::Done(false) => None,
    })
}

// ------------------------------------------------------------------------------------------ the tick

/// Active perschar outfit hashes for shower / sleep activities: pause appearance watcher while active.
const SHOWER_OUTFIT: u32 = 0xa714_bf1a;
const BED_OUTFITS: [u32; 2] = [0x89db_5aec, 0x1116_fccb];

/// Why the player must be left alone now (None: they may be dressed).
fn blocked(h: H, lead: Lead) -> Option<&'static str> {
    if let Some(why) = crate::player_wear::blocked(h) {
        return Some(why);
    }
    if crate::player_wear::busy() {
        return Some("menu_wear_in_flight");
    }
    if crate::preview_copy::WANT.load(Relaxed) {
        return Some("menu_open");
    }
    if let Some(who) = cac_core::outfits::character_of(lead.key()) {
        if let Some(r) = invoke(nat::GET_ACTIVE_PERSCHAR_OUTFIT_HASH, &[u64::from(who), 0]) {
            let slot = r[0] as u32;
            if slot == SHOWER_OUTFIT {
                return Some("shower");
            }
            if BED_OUTFITS.contains(&slot) {
                return Some("bed");
            }
        }
    }
    None
}

fn set_menu(cfg: &Config, l: &Live, played: u64) {
    let v = Lead::of_model(played).and_then(|lead| al::menu_state(cfg, &l.file, lead).map(|(on, name)| (on && !l.watch[lead.index()].paused, name)));
    if let Ok(mut m) = MENU.lock() {
        *m = v;
    }
}

/// The lead's look is on and kept (not restored) for the config's look.
fn wearing(cfg: &Config, l: &Live, lead: Lead) -> bool {
    cfg.get(lead).is_some_and(|s| {
        let st = &l.file.leads[lead.index()];
        !(st.spec == s.text() && st.restored)
    })
}

/// Script thread (VISE tick), every tick.
pub fn tick() {
    if (!ON.load(Acquire) && !OVER_ONLY.load(Acquire)) || !crate::vise_link::attached() {
        return;
    }
    let Some(cfg_own) = CFG.try_lock().ok().and_then(|c| c.clone()) else { return };
    let cfg = &cfg_own;
    let now = now_ms();
    let Ok(mut g) = LIVE.try_lock() else { return };
    let Some(l) = g.as_mut() else { return };
    // what the owner wore over the look through the menu (player_wear)
    if let Some(pairs) = WORN_OVER.lock().ok().and_then(|mut w| w.take()) {
        took_over(cfg, l, &pairs);
    }
    if let Some(job) = l.job.take() {
        l.job = step(cfg, l, job, now);
        return;
    }
    if ASK_WEAR.swap(false, AcqRel) {
        wear_again(cfg, l);
    }
    if now < l.next && !ASK_RESTORE.load(Acquire) {
        return;
    }
    l.next = now + al::EVERY_MS;
    let Some(me) = read_me() else { return };
    PLAYED.store(me.model, Relaxed);
    if me.ped != l.ped {
        // a new ped (a load, a respawn, a switch): give the title a moment without resetting watching/limiter state
        l.ped = me.ped;
        l.control_since = now;
    }
    set_menu(cfg, l, me.model);
    let lead = Lead::of_model(me.model);
    // the menu's outfit cards compose over the look while the edited body is the lead wearing it
    let target = crate::target::status().model;
    let edited = if target != 0 { target } else { me.model };
    // also while Protagonist Swap dresses the lead as a story character (owner 12-12 "Mandy's outfits don't work"): an
    // outfit holding Lucia's own body is refused by its wardrobe guard and the character's plain look goes back on,
    // so the outfit's Lucia body parts are left out and the character's body stays
    let over = Lead::of_model(edited)
        .is_some_and(|el| (wearing(cfg, l, el) && !l.file.leads[el.index()].expect.is_empty()) || crate::pswap::wears::lead_wears_other(el.index()));
    pl::OVER_APPEARANCE.store(over, Relaxed);
    let Some(lead) = lead else {
        if ASK_RESTORE.swap(false, AcqRel) {
            tell("Restore Original works as Jason or Lucia: switch back to your character first.", false);
        }
        return;
    };
    let Some(h) = player() else { return };
    let block = blocked(h, lead);
    if ASK_RESTORE.swap(false, AcqRel) {
        if let Some(why) = block.filter(|w| *w != "menu_open") {
            tell(&format!("Restore Original: not now ({}). Nothing changed.", why.replace('_', " ")), false);
            return;
        }
        l.job = restore_begin(cfg, l, lead, &me, h, false, "restore_original", now);
        return;
    }
    if block.is_none_or(|w| w == "menu_open") {
        copy_check(cfg, l, lead, now);
    }
    if l.job.is_some() {
        return;
    }
    let i = lead.index();
    let worn_items = me.worn.as_deref().map(items);
    if wearing(cfg, l, lead) && now >= l.hold_until[i] {
        let expect = l.file.leads[i].expect.clone();
        let showing = worn_items.as_ref().map(|w| {
            // the look's pieces not known yet: Lucia in her own body is "not showing"
            if expect.is_empty() { !al::wears_own_body(lead, w) } else { al::showing(&expect, w) }
        });
        let seen = Seen { now, control_since: l.control_since, blocked: block.is_some(), showing };
        match al::decide(&mut l.watch[i], seen) {
            Decision::Hold => {}
            Decision::Pause => {
                let spec = cfg.get(lead).map(|s| al::display_name(&s.name)).unwrap_or_default();
                emit("appearance_paused", &[("lead", lead.name().into()), ("look", cfg.get(lead).map(|s| s.text()).unwrap_or_default()), ("why", format!("the title dressed {} again more than {} times in {} minutes (a mission outfit?)", lead.name(), al::MOST_PER_WINDOW, al::WINDOW_MS / 60_000))]);
                tell(&format!("{spec}'s look paused: the title keeps dressing {} itself. Character tab: Wear {spec}'s look to try again.", lead.name()), false);
                set_menu(cfg, l, me.model);
            }
            Decision::Apply { first } => {
                let why = if first { if l.watch[i].expect.is_empty() && expect.is_empty() { "first_time" } else { "session_start" } } else { "game_dressed_again" };
                l.job = wear_begin(cfg, l, lead, &me, h, first, why, now);
            }
        }
    } else if !wearing(cfg, l, lead) && l.file.leads[i].restored && l.guard[i].active && !l.file.leads[i].brought.is_empty() {
        // post-restore guard (bounded 6 s window): a piece of the look flashed back right after Restore
        let brought = l.file.leads[i].brought.clone();
        let before: Vec<u32> = l.file.leads[i].before.iter().map(|p| p.0).collect();
        let on = worn_items.as_ref().map(|w| !al::leftover(&brought, &before, w).is_empty());
        let late = now.saturating_sub(l.control_since) < al::AFTER_CONTROL_MS;
        match al::guard(&mut l.guard[i], now, block.is_some() || late || now < l.hold_until[i], on) {
            GuardDecision::Hold => {}
            GuardDecision::Pause => {
                emit("appearance_paused", &[("lead", lead.name().into()), ("look", "restored".into()), ("why", "the title put the look's pieces back more than 4 times in a minute".into())]);
                tell(&format!("The title keeps dressing {} in the look: press Restore Original again outside a mission or cutscene.", lead.name()), false);
            }
            GuardDecision::Restore => {
                let left = worn_items.as_ref().map(|w| al::leftover(&brought, &before, w)).unwrap_or_default();
                emit("appearance_guard", &[("lead", lead.name().into()), ("left", pl::item_list(&left[..left.len().min(12)])), ("why", "pieces of the look are back on the lead".into())]);
                l.job = restore_begin(cfg, l, lead, &me, h, true, "guard", now);
            }
        }
    }
}

/// player_wear reported a look worn on the player: kept as "over" when it went on over the appearance.
fn took_over(cfg: &Config, l: &mut Live, pairs: &[(u32, u32)]) {
    let Some(me) = read_me() else { return };
    let Some(lead) = Lead::of_model(me.model) else { return };
    if OVER_ONLY.load(Acquire) && crate::pswap::wears::lead_wears_other(lead.index()) {
        set_owners_outfit(lead, pairs.iter().map(|p| p.0).filter(|i| *i != 0).collect());
    }
    if !wearing(cfg, l, lead) {
        // owner explicitly dressed the lead from the menu after Restore: disarm any post-restore guard permanently
        // so menu pieces that happen to share an item hash with the old look never clobber back to `before`
        l.guard[lead.index()].disarm();
        return;
    }
    let Some(spec) = cfg.get(lead).map(|s| s.text()) else { return };
    let expect = l.file.leads[lead.index()].expect.clone();
    // the over look must still be the look (its body): a Wear that brought her own body back is not kept
    let items_over: Vec<u32> = pairs.iter().map(|p| p.0).collect();
    if !expect.is_empty() && !al::showing(&expect, &items_over) {
        emit("appearance_over", &[("lead", lead.name().into()), ("kept", "false".into()), ("why", "the worn look does not hold the appearance's body".into())]);
        return;
    }
    let hair = |i: u32| crate::CATALOG.get().is_some_and(|c| c.get(i).is_some_and(|it| it.category == pl::APPEARANCE_KEEPS_CATEGORY));
    let (kept, own_hair) = al::owner_over(pairs, &expect, &hair);
    let st = l.file.for_spec(lead, &spec);
    st.over = kept;
    st.own_hair = own_hair;
    let n = st.over.len();
    save(&l.file);
    emit("appearance_over", &[("lead", lead.name().into()), ("kept", "true".into()), ("pieces", n.to_string()), ("own_hair", own_hair.to_string())]);
}

fn wear_again(cfg: &Config, l: &mut Live) {
    let Some(lead) = Lead::of_model(PLAYED.load(Relaxed)) else {
        tell("Wear look: play as Jason or Lucia first.", false);
        return;
    };
    let Some(spec) = cfg.get(lead) else {
        tell(&format!("{} has no look in the config (appearance = ...).", lead.name()), false);
        return;
    };
    let text = spec.text();
    l.file.for_spec(lead, &text).restored = false;
    save(&l.file);
    let i = lead.index();
    l.watch[i] = al::Watch::default();
    l.guard[i] = al::Guard::default();
    clear_back_off(l, i);
    l.next = 0;
    // asked now: no "in control for 4 s" wait
    l.control_since = 0;
    tell(&format!("{} wears {}'s look again.", lead.name(), al::display_name(&spec.name)), true);
}

fn wear_begin(cfg: &Config, l: &mut Live, lead: Lead, me: &Me, h: H, first: bool, why: &str, now: u64) -> Option<Job> {
    let spec = cfg.get(lead)?.clone();
    let text = spec.text();
    let worn = me.worn.clone().unwrap_or_default();
    let worn_items = items(&worn);
    // the lead's own outfit, exactly, before their first look: what Restore puts back
    {
        let st = l.file.for_spec(lead, &text);
        let look_pieces = st.brought.clone();
        if st.before.is_empty() && al::before_ok(lead, &worn_items, &look_pieces) {
            if let Some(p) = capture(h) {
                st.before = p;
                let n = st.before.len();
                save(&l.file);
                emit("appearance_before", &[("lead", lead.name().into()), ("pieces", n.to_string())]);
            }
        }
    }
    let i = lead.index();
    l.watch[i].last_apply = now;
    // owner 12-12: the look already on (the save holds it, with what the owner wore over it): left as it is, watched
    let expect = l.file.leads[i].expect.clone();
    if l.file.leads[i].over.is_empty() && !expect.is_empty() && al::showing(&expect, &worn_items) {
        let w = &mut l.watch[i];
        w.watching = true;
        w.expect = expect;
        w.last_apply = now;
        emit("appearance_on", &[("lead", lead.name().into()), ("look", text.clone()), ("how", "already".into()), ("why", why.into())]);
        return None;
    }
    // owner 12-12 r18p: the saved outfit alone leaves the look's head and hair undrawn (their files are only asked
    // for by the whole look): the whole look goes on first, the saved outfit after it (finish)
    if OVER_ONLY.load(Acquire) {
        // owner 12-12 r19i: the built-in swap already dressed the lead in the owner's own outfit over the look's body
        // (OWNERS_OUTFIT); putting the saved outfit on again drew the old hair over a hairstyle chosen since. What is
        // on now becomes the saved outfit, and is watched.
        // owner 12-12 r19k: the saved outfit went on again at session start (the look's body not yet counted as on) and
        // its old hair replaced the chosen one: with the built-in swap nothing is put on here, ever; what is on is saved
        // once the look's body shows
        let showing = !expect.is_empty() && al::showing(&expect, &worn_items);
        if let Some(now_on) = capture(h).filter(|p| showing && !p.is_empty()) {
            let st = &mut l.file.leads[i];
            if st.over != now_on {
                st.over = now_on;
                save(&l.file);
            }
        }
        set_owners_outfit(lead, l.file.leads[i].over.iter().map(|p| p.0).collect());
        // only the look's body is watched: a hairstyle or piece changed later is the owner's, not a loss
        l.watch[i].watching = true;
        l.watch[i].expect = expect.clone();
        emit("appearance_on", &[("lead", lead.name().into()), ("look", text.clone()), ("how", "kept".into()), ("why", why.into())]);
        return None;
    }
    // what the lead wears now except their face (body, hair, nails, tattoos, clothes; not a piece the look brought):
    // kept to go back with the look's face

    // owner 12-12: the owner's own outfit may hold the look's pieces on purpose (Vicki's tattoos, hair, clothes): kept too
    let clothes: Vec<u32> = worn.iter().filter(|(_, cat)| !al::is_person(*cat)).map(|w| w.0).collect();
    l.keep[i] = if clothes.is_empty() { Vec::new() } else { capture(h).unwrap_or_default().into_iter().filter(|p| clothes.contains(&p.0)).collect() };
    match look_key(spec.model, spec.look) {
        Ok(key) => Some(Job { lead, kind: Kind::Wear { first }, ped: me.ped, handle: h, before: worn_items, phase: Phase::Dress { key, d: Dressing::new(now) }, tries: 0, how: "look", why: why.into() }),
        Err(e) => {
            fail(cfg, l, lead, Kind::Wear { first }, &e);
            None
        }
    }
}

fn restore_begin(cfg: &Config, l: &mut Live, lead: Lead, me: &Me, h: H, guard: bool, why: &str, now: u64) -> Option<Job> {
    let i = lead.index();
    let st = &l.file.leads[i];
    let worn_items = me.worn.as_deref().map(items).unwrap_or_default();
    let (pairs, source) = if !st.before.is_empty() {
        (st.before.clone(), "before_the_look")
    } else if let Some(p) = story_pairs(lead).filter(|p| al::wears_own_body(lead, &p.iter().map(|x| x.0).collect::<Vec<_>>())) {
        (p, "story_outfit")
    } else {
        fail(cfg, l, lead, Kind::Restore { guard }, &format!("{}'s own outfit before the look is not known (no snapshot, no story outfit with their own body)", lead.name()));
        return None;
    };
    emit("appearance_restore", &[("lead", lead.name().into()), ("source", source.into()), ("pieces", pairs.len().to_string()), ("why", why.into())]);
    // the watcher stops first: the look is not put back while it comes off
    if let Some(spec) = cfg.get(lead).map(|s| s.text()) {
        l.file.for_spec(lead, &spec).restored = true;
    }
    l.watch[i] = al::Watch::default();
    if !guard {
        l.guard[i].disarm();
    }
    clear_held_outfit(lead);
    match coll_begin(h, &pairs, now) {
        Ok(Some(phase)) => Some(Job { lead, kind: Kind::Restore { guard }, ped: me.ped, handle: h, before: worn_items, phase, tries: 1, how: source, why: why.into() }),
        Ok(None) => {
            fail(cfg, l, lead, Kind::Restore { guard }, "the title did not take their own outfit");
            None
        }
        Err(e) => {
            fail(cfg, l, lead, Kind::Restore { guard }, &e);
            None
        }
    }
}

fn fail(cfg: &Config, l: &mut Live, lead: Lead, kind: Kind, why: &str) {
    let what = match kind {
        Kind::Wear { .. } => "wear",
        Kind::Restore { guard: false } => "restore",
        Kind::Restore { guard: true } => "guard",
        Kind::Copy => "copy",
    };
    emit("appearance_failed", &[("lead", lead.name().into()), ("what", what.into()), ("look", cfg.get(lead).map(|s| s.text()).unwrap_or_default()), ("why", pl::clean(why))]);
    if matches!(kind, Kind::Wear { .. } | Kind::Restore { guard: true }) {
        back_off(l, lead, now_ms(), kind == Kind::Restore { guard: true });
    }
    match kind {
        Kind::Wear { first: true } if l.fails[lead.index()] == 1 => tell(&format!("{}'s look did not go on: {why}. It is tried again.", lead.name()), false),
        Kind::Restore { guard: false } => {
            tell(&format!("Restore Original did not finish: {why}. Try again outside a mission or cutscene."), false);
        }
        _ => {}
    }
    if let Kind::Restore { guard: false } = kind {
        // the look stays off (the owner asked); nothing of it is put back by the watcher
        save(&l.file);
    }
}

/// The preview copy of the lead (a parked one from before the look) shows the look: given it once.
fn copy_check(cfg: &Config, l: &mut Live, lead: Lead, now: u64) {
    if !crate::preview_copy::WANT.load(Relaxed) {
        l.copy_seen = 0;
        return;
    }
    let preview = crate::target::status();
    let copy = preview.copy;
    if copy == 0 || preview.model != lead.key() || !wearing(cfg, l, lead) || l.watch[lead.index()].paused {
        return;
    }
    if copy != l.copy_seen {
        l.copy_seen = copy;
        l.copy_since = now;
    }
    if copy == l.copy_done || now.saturating_sub(l.copy_since) < COPY_AFTER_MS {
        return;
    }
    let expect = l.file.leads[lead.index()].expect.clone();
    if expect.is_empty() {
        return;
    }
    let c = read_ped(copy);
    if c.model != lead.key() {
        return;
    }
    let Some(w) = c.worn.as_deref().map(items) else { return };
    l.copy_done = copy;
    if al::showing(&expect, &w) {
        return;
    }
    let Some(spec) = cfg.get(lead).cloned() else { return };
    match look_key(spec.model, spec.look) {
        Ok(key) => {
            emit("appearance_copy", &[("lead", lead.name().into()), ("why", "the preview copy does not show the look (kept from before)".into())]);
            l.job = Some(Job { lead, kind: Kind::Copy, ped: copy, handle: (0, 0), before: w, phase: Phase::Dress { key, d: Dressing::new(now) }, tries: 0, how: "look", why: "copy".into() });
        }
        Err(e) => fail(cfg, l, lead, Kind::Copy, &e),
    }
}

fn back_off(l: &mut Live, lead: Lead, now: u64, guard: bool) {
    let i = lead.index();
    l.fails[i] = l.fails[i].saturating_add(1);
    l.hold_until[i] = now + al::retry_after_ms(l.fails[i]);
    if guard {
        l.guard[i].note_failure(now);
    }
}

fn clear_back_off(l: &mut Live, i: usize) {
    l.fails[i] = 0;
    l.hold_until[i] = 0;
}

fn abort(l: &mut Live, j: &Job, why: String, told: &str, now: u64) {
    if let Phase::Coll { coll, .. } = &j.phase {
        coll_release(*coll);
    }
    emit("appearance_failed", &[("lead", j.lead.name().into()), ("what", "job".into()), ("why", why)]);
    match j.kind {
        Kind::Restore { guard: true } => back_off(l, j.lead, now, true),
        Kind::Restore { guard: false } => {
            tell(told, false);
            save(&l.file);
        }
        _ => {}
    }
}

/// One step of the job; Some(job) while it goes on.
fn step(cfg: &Config, l: &mut Live, mut j: Job, now: u64) -> Option<Job> {
    // the ped must still be the one being dressed (the copy: still the copy; the player: still the lead)
    let gone = match j.kind {
        Kind::Copy => crate::target::status().copy != j.ped,
        _ => read_me().is_none_or(|m| m.ped != j.ped || Lead::of_model(m.model) != Some(j.lead)),
    };
    if gone {
        abort(l, &j, "the ped changed midway (a load, a switch, the menu closed)".into(), "Restore Original stopped: the character changed midway. Press it again.", now);
        return None;
    }
    if j.kind != Kind::Copy {
        if let Some(why) = blocked(j.handle, j.lead).filter(|w| *w != "menu_open") {
            abort(l, &j, format!("stopped: {why}"), "Restore Original stopped: the title is busy (loading or a cutscene). Press it again.", now);
            return None;
        }
    }
    match &mut j.phase {
        Phase::Dress { key, d } => {
            let key = *key;
            let res = resident(&key);
            match d.step(now, res == Some(true)) {
                DressStep::Wait => Some(j),
                DressStep::Ask => {
                    if !ask_files(&key) {
                        fail(cfg, l, j.lead, j.kind, "RequestMetaPedAsset faulted");
                        return None;
                    }
                    Some(j)
                }
                DressStep::Try => match dress(j.ped, &key) {
                    1 => {
                        j.phase = Phase::Settle(Settle::new(now));
                        Some(j)
                    }
                    -1 => {
                        fail(cfg, l, j.lead, j.kind, "the whole-look dressing faulted");
                        None
                    }
                    _ => Some(j),
                },
                DressStep::GiveUp => {
                    fail(cfg, l, j.lead, j.kind, "the look's files did not load, or the title did not take it, in 10 s");
                    None
                }
            }
        }
        Phase::Coll { coll, key, since } => match apply_poll(j.handle, *coll, *key, *since, now) {
            None => Some(j),
            Some(Ok(())) => {
                j.phase = Phase::Settle(Settle::new(now));
                Some(j)
            }
            Some(Err(e)) => {
                fail(cfg, l, j.lead, j.kind, &e);
                None
            }
        },
        Phase::Settle(s) => {
            let sample = if s.due(now) { read_ped(j.ped).worn } else { None };
            if !s.feed(now, sample) {
                return Some(j);
            }
            let samples = std::mem::take(&mut s.samples);
            finish(cfg, l, j, samples, now)
        }
    }
}

/// The dressing landed and held still: learn, keep, log. Some(job) when Restore goes again.
fn finish(cfg: &Config, l: &mut Live, j: Job, samples: Vec<Vec<(u32, u32)>>, now: u64) -> Option<Job> {
    let lead = j.lead;
    let i = lead.index();
    let last = samples.last().cloned().unwrap_or_default();
    let worn_items = items(&last);
    let spec = cfg.get(lead).cloned();
    let spec_text = spec.as_ref().map(|s| s.text()).unwrap_or_default();
    match j.kind {
        Kind::Wear { first } => {
            let own_hair = l.file.leads[i].own_hair;
            let learned = al::learn(&j.before, &samples, own_hair);
            let st = l.file.for_spec(lead, &spec_text);
            if !learned.expect.is_empty() {
                st.expect = learned.expect.clone();
            }
            let mut brought = st.brought.clone();
            brought.extend(learned.brought.iter().copied());
            brought.sort_unstable();
            brought.dedup();
            brought.truncate(al::MAX_LIST);
            st.brought = brought;
            st.restored = false;
            if j.why == "own_clothes" {
                // the lead keeps their own body: the watcher looks for the look's face only
                let face: Vec<u32> = last.iter().filter(|w| al::is_face(w.1)).map(|w| w.0).collect();
                let only: Vec<u32> = st.expect.iter().copied().filter(|e| face.contains(e)).collect();
                st.expect = if only.is_empty() { face } else { only };
            }
            let expect = st.expect.clone();
            save(&l.file);
            clear_back_off(l, i);
            let w = &mut l.watch[i];
            w.watching = true;
            w.expect = expect.clone();
            w.last_apply = now;
            let shows = al::showing(&expect, &worn_items);
            let name = spec.as_ref().map(|s| al::display_name(&s.name)).unwrap_or_default();
            emit(
                if first { "appearance_on" } else { "appearance_reapplied" },
                &[("lead", lead.name().into()), ("look", spec_text.clone()), ("how", j.how.into()), ("why", j.why.clone()), ("watched", expect.len().to_string()), ("brought", learned.brought.len().to_string()), ("shows", shows.to_string())],
            );
            if first && j.why == "first_time" {
                tell(&format!("{} wears {name}'s look (still {} to the title: phone, missions and saves stay theirs).", lead.name(), lead.name()), true);
            }
            let keep = std::mem::take(&mut l.keep[i]);
            let saved = l.file.leads[i].over.clone();
            if j.how == "look" && !saved.is_empty() {
                emit("appearance_over", &[("lead", lead.name().into()), ("pieces", saved.len().to_string()), ("why", "after the whole look".into())]);
                match coll_begin(j.handle, &saved, now) {
                    Ok(Some(phase)) => {
                        return Some(Job { lead, kind: Kind::Wear { first: false }, ped: j.ped, handle: j.handle, before: worn_items, phase, tries: 0, how: "over", why: "saved_outfit".into() });
                    }
                    _ => emit("appearance_over", &[("lead", lead.name().into()), ("used", "false".into())]),
                }
            }
            if j.how == "look" && saved.is_empty() && !keep.is_empty() {
                // the look's person as it is on now (body and head mesh, skin, face; owner 12-12 r18n: a capture holds no
                // body mesh, so the look's body must come from the look) except its hair, and the lead's own pieces
                // (hair, tattoos, tights, clothes) over it
                let person: Vec<u32> = last.iter().filter(|w| al::is_person(w.1)).map(|w| w.0).collect();
                let mut over: Vec<(u32, u32)> = capture(j.handle).unwrap_or_default().into_iter().filter(|p| person.contains(&p.0)).collect();
                if !over.is_empty() {
                    let add: Vec<(u32, u32)> = keep.iter().copied().filter(|k| !over.iter().any(|o| o.0 == k.0)).collect();
                    over.extend(add);
                    emit("appearance_keep", &[("lead", lead.name().into()), ("person", person.len().to_string()), ("clothes", keep.len().to_string())]);
                    l.file.leads[i].over = over.clone();
                    save(&l.file);
                    match coll_begin(j.handle, &over, now) {
                        Ok(Some(phase)) => {
                            return Some(Job { lead, kind: Kind::Wear { first: false }, ped: j.ped, handle: j.handle, before: worn_items, phase, tries: 0, how: "over", why: "own_clothes".into() });
                        }
                        _ => emit("appearance_keep", &[("lead", lead.name().into()), ("used", "false".into())]),
                    }
                }
            }
            None
        }
        Kind::Copy => {
            let expect = l.file.leads[i].expect.clone();
            emit("appearance_copy", &[("lead", lead.name().into()), ("done", "true".into()), ("shows", al::showing(&expect, &worn_items).to_string())]);
            None
        }
        Kind::Restore { guard } => {
            let st = &l.file.leads[i];
            let before: Vec<u32> = st.before.iter().map(|p| p.0).collect();
            let left = al::leftover(&st.brought, &before, &worn_items);
            if !left.is_empty() && j.tries < RESTORE_TRIES {
                // a piece of the look stayed: clear held outfit and apply her outfit once more
                emit("appearance_restore", &[("lead", lead.name().into()), ("again", "true".into()), ("left", pl::item_list(&left[..left.len().min(12)]))]);
                let pairs = if st.before.is_empty() { story_pairs(lead).unwrap_or_default() } else { st.before.clone() };
                clear_held_outfit(lead);
                if let Ok(phase) = coll_begin(j.handle, &pairs, now) {
                    let phase = phase.unwrap_or_else(|| Phase::Settle(Settle::new(now)));
                    return Some(Job { tries: j.tries + 1, before: worn_items, phase, ..j });
                }
            }
            let st = l.file.for_spec(lead, &spec_text);
            st.restored = true;
            if !guard {
                st.over.clear();
                st.own_hair = false;
            }
            save(&l.file);
            l.watch[i] = al::Watch::default();
            let ok = left.is_empty();
            if !guard {
                if ok {
                    // manual Restore finished clean: arm bounded 6 s watch window for any delayed flash
                    l.guard[i].arm(now);
                    clear_back_off(l, i);
                } else {
                    // manual Restore already retried RESTORE_TRIES times: do not loop endlessly via the guard
                    l.guard[i].disarm();
                }
            } else if ok {
                // guard fix succeeded cleanly: disarm permanently until a new look is worn and restored
                l.guard[i].disarm();
                clear_back_off(l, i);
            } else {
                // partial/failed guard restore: never reset Guard::default(); apply backoff inside the existing window
                back_off(l, lead, now, true);
            }
            emit("appearance_off", &[("lead", lead.name().into()), ("why", j.why.clone()), ("source", j.how.into()), ("clean", ok.to_string()), ("left", pl::item_list(&left[..left.len().min(12)]))]);
            if !guard {
                if ok {
                    tell(&format!("{} is back as themselves: the look is off, their own outfit is on again.", lead.name()), true);
                } else {
                    tell(&format!("{} is mostly back: {} piece(s) of the look stayed on. Press Restore Original again outside a mission or cutscene.", lead.name(), left.len()), false);
                }
            }
            None
        }
    }
}

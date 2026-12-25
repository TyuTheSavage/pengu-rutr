//! The Outfits category, live side (owner 12-10: "an 'outfits' category, that has entire outfits in it";
//! findings/CR-outfits.md). On the title's script thread (VISE tick), while the menu is open:
//!
//! 1. the edited body's model (the player's, as the takeover read it, else read here from memory) is found in the
//!    title's model map (the map walk of dll/src/wears.rs: number, record, the hash its looks are filed under at
//!    record +0x21C);
//! 2. its looks are read in the title's order, `LOOKS_PER_TICK` per tick (`outfits_logic::Reader`): DEFAULT_LOOK
//!    0x5B56080(out16, number, index) gives each look's key; the title's composer, under the title's outfit lock, lists
//!    its (item, variant) pairs: alloc 0x1AD8D40, clear 0x27750B0, add_look 0x2775560, OUTFIT_LOOKUP 0x2772490 (count
//!    at entry +0x4C, pairs at +0x50), clear, release 0x1AD8A70 (CR route L1). Read only: nothing is dressed, equipped or
//!    requested; the player is never touched here;
//! 3. Jason's or Lucia's stored story outfit (`_GET_PERSCHAR_OUTFIT`, `_GET_HANDLE_OF_PERSCHAR_OUTFIT`; VISE, MIT),
//!    read again each time the menu opens; its collection is read under the same lock and never released (VISE
//!    cookbook: the handle belongs to the character's record).
//!
//! The table goes to `outfits_logic::OUTFITS` for the menu's cards and the takeover's previews.
//!
//! Credits (facts and call order only, no code copied): the look walk and the composer read were first shipped by the
//! protagonist-swap mod (Sweet-Victory, GPL-3.0-or-later; wears.rs `take`, `look_pieces`); routine prologues for the
//! composer from Modmee (KLVS and Z-ROX, GPL-3.0-or-later; dressgate.inc), DEFAULT_LOOK's read from our own copy of
//! the 1.0.2.1 executable; native hashes from VISE (letilav0, MIT); Kerosene (ACDevkit, MIT) "Look N" and story-outfit
//! use. See NOTICE.md.
//!
//! Safety: every routine's first 16 bytes are checked before any call; each call is fault-guarded on its own, and the
//! lock is always left once entered. A fault makes outfits unavailable for the session (`outfit_fault`): nothing is
//! called again. UNVERIFIED in the title (none of this has run): that the composer lists a look's pieces without its files
//! being loaded; that the pairs' second half is the variant INSERT_OUTFIT_COLLECTION_ITEM takes; the story natives'
//! argument shapes through VISE (character hash, outfit hash as cells) and that the handle's collection reads like ours.

use std::sync::atomic::{AtomicBool, Ordering::*};
use std::sync::Mutex;

use cac_core::outfits::{character_of, story_id, Entry, Source, Status, Table};

use crate::outfits_logic::{self as ol, ReadEnv, Reader, LOOKS_PER_TICK};
use crate::preview_copy::{base, site_ok, Site};
use crate::probe_logic as pl;
use crate::vise_link::invoke;

/// Kill switch for the reader (default on; no config key reads it yet). A fault switches outfits off through `OFF`.
pub static ENABLED: AtomicBool = AtomicBool::new(true);

use crate::nat;

/// Game routines (game_scarlett_master.exe 1.0.2.1), first 16 bytes checked before any call.
const S_DEFAULT_LOOK: Site = Site { rva: 0x05B5_6080, bytes: [0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xce, 0xc7, 0x41, 0x08, 0x00, 0x00] };
const S_ALLOC: Site = Site { rva: 0x01AD_8D40, bytes: [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89, 0xce, 0x48, 0x8d, 0x0d, 0x67, 0xcd, 0xdb] };
const S_RELEASE: Site = Site { rva: 0x01AD_8A70, bytes: [0x56, 0x48, 0x83, 0xec, 0x20, 0x89, 0xce, 0x48, 0x8d, 0x0d, 0x3a, 0xd0, 0xdb, 0x05, 0xe8, 0xbd] };
const S_CLEAR: Site = Site { rva: 0x0277_50B0, bytes: [0x56, 0x48, 0x83, 0xec, 0x20, 0x89, 0xce, 0x48, 0x8d, 0x0d, 0xfa, 0x09, 0x12, 0x05, 0xe8, 0x7d] };
const S_ADD_LOOK: Site = Site { rva: 0x0277_5560, bytes: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xec, 0xb8] };
const S_OUTFIT_LOOKUP: Site = Site { rva: 0x0277_2490, bytes: [0x0f, 0xb7, 0xc1, 0x3b, 0x05, 0x3b, 0x10, 0x13, 0x05, 0x73, 0x21, 0xc1, 0xe0, 0x07, 0x48, 0x8d] };
const S_LOCK_ENTER: Site = Site { rva: 0x0000_4B40, bytes: [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x8b, 0x69, 0x1c, 0x48] };
const S_LOCK_LEAVE: Site = Site { rva: 0x04D9_DAB0, bytes: [0x48, 0x8b, 0x01, 0xff, 0x49, 0x10, 0x75, 0x2a, 0x49, 0xb8, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff] };

/// The title's model map (dll/src/wears.rs, protag-swap wears.rs).
const MAP_COUNT: usize = 0x076d_5cd4;
const MAP_BUCKETS: usize = 0x076d_5cd8;
const IN_USE: usize = 0x076d_5cc0;
const RECORDS: usize = 0x076d_5c98;
const STRIDE: usize = 0x076d_5ca0;
const BUCKET: usize = 0x58;
const NO_MODEL: u32 = 0x3f_ffff;
/// Where a model record keeps the hash its looks are filed under.
const RECORD_FILED: usize = 0x21c;

struct Live {
    /// The menu was open last tick.
    open: bool,
    /// The model the reader or the table is for.
    model: u64,
    reader: Option<Reader>,
    /// The story outfit is read once per menu opening, after the looks.
    story_due: bool,
    /// Reading was tried for `model` this opening (a failure other than a fault is tried again at the next opening).
    tried: bool,
}

static LIVE: Mutex<Live> = Mutex::new(Live { open: false, model: 0, reader: None, story_due: false, tried: false });
/// Why outfits are off for the session (a fault), sticky.
static OFF: Mutex<Option<String>> = Mutex::new(None);

fn emit(ev: &str, kv: &[(&str, String)]) {
    crate::probe_live::emit_ext(ev, kv);
}

fn off_reason() -> Option<String> {
    if !ENABLED.load(Relaxed) {
        return Some("Outfits are switched off.".into());
    }
    OFF.lock().ok().and_then(|o| o.clone())
}

fn record_of(b: usize, number: u32) -> Option<usize> {
    if number == NO_MODEL {
        return None;
    }
    let in_use = crate::mem::u64(b + IN_USE)? as usize;
    if crate::mem::u8(in_use + (number >> 3) as usize)? >> (number & 7) & 1 == 0 {
        return None;
    }
    let records = crate::mem::u64(b + RECORDS)? as usize;
    let stride = crate::mem::u32(b + STRIDE)? as usize;
    if records == 0 {
        return None;
    }
    let record = crate::mem::u64(records + number as usize * stride)? as usize;
    (record >= 0x10000).then_some(record)
}

/// The model's number and record through the title's key map (memory reads only).
pub(crate) fn model_of(b: usize, key: u64) -> Option<(u32, usize)> {
    let buckets = u64::from(crate::mem::u32(b + MAP_COUNT)?);
    if key == 0 || buckets == 0 {
        return None;
    }
    let bucket = b + MAP_BUCKETS + (key % buckets) as usize * BUCKET;
    let entries = (crate::mem::u32(bucket + 4)? as usize).min(1 << 20);
    let (keys, numbers) = (crate::mem::u64(bucket + 8)? as usize, crate::mem::u64(bucket + 0x18)? as usize);
    let i = (0..entries).find(|&i| crate::mem::u64(keys + i * 8) == Some(key))?;
    let number = crate::mem::u32(numbers + i * 4)? & NO_MODEL;
    Some((number, record_of(b, number)?))
}

/// The reader for `model`, after every routine's bytes were checked.
fn begin(model: u64) -> Result<Reader, String> {
    let b = base();
    if b == 0 {
        return Err("the title is not located yet".into());
    }
    for (name, s) in [("DEFAULT_LOOK", &S_DEFAULT_LOOK), ("alloc", &S_ALLOC), ("release", &S_RELEASE), ("clear", &S_CLEAR), ("add_look", &S_ADD_LOOK), ("OUTFIT_LOOKUP", &S_OUTFIT_LOOKUP), ("lock_enter", &S_LOCK_ENTER), ("lock_leave", &S_LOCK_LEAVE)] {
        if !site_ok(b, s) {
            return Err(format!("this title version is not supported (the {name} routine differs from 1.0.2.1)"));
        }
    }
    crate::pswap::wears::locate(b);
    if !crate::pswap::wears::ready() {
        return Err("the title is not located yet".into());
    }
    let (number, record) = model_of(b, model).ok_or("the character's model is not in the title's model list")?;
    let filed = crate::mem::u32(record + RECORD_FILED).unwrap_or(0);
    if filed == 0 {
        return Err("this character has no outfits of its own".into());
    }
    emit("outfit_read_start", &[("model", pl::hex64(model)), ("number", number.to_string()), ("filed", pl::hex32(filed))]);
    Ok(Reader::new(model, number, filed))
}

/// The guarded calls into the title for the reader. `faulted`: a call faulted (the session's outfits go off).
struct GameRead {
    faulted: bool,
}

impl ReadEnv for GameRead {
    // Protagonist Swap's own look calls (pswap::wears; owner 12-13: one copy, theirs), fault-guarded there
    fn look_key(&mut self, number: u32, index: usize) -> Result<[u8; 16], String> {
        crate::pswap::wears::look_key(number, index).inspect_err(|_| self.faulted = true)
    }

    fn look_pieces(&mut self, key: &[u8; 16]) -> Result<Option<Vec<(u32, u32)>>, String> {
        // (compose reads at most 128 pieces, `cac_core::outfits::MAX_PIECES`)
        crate::pswap::wears::compose(key.as_ptr()).inspect_err(|_| self.faulted = true)
    }

    fn log(&mut self, ev: &str, kv: &[(&str, String)]) {
        emit(ev, kv);
    }
}

/// The edited character's stored story outfit, when it has one (Jason or Lucia only).
fn read_story(model: u64) -> Option<Entry> {
    let ch = character_of(model)?;
    let Some(r) = crate::guard::guarded(|| invoke(nat::GET_PERSCHAR_OUTFIT, &[u64::from(ch)])).ok().flatten() else {
        emit("outfit_story", &[("char", pl::hex32(ch)), ("why", "GET_PERSCHAR_OUTFIT refused by VISE".into())]);
        return None;
    };
    let outfit = r[0] as u32;
    if outfit == 0 {
        emit("outfit_story", &[("char", pl::hex32(ch)), ("outfit", "0".into())]);
        return None;
    }
    let Some(h) = crate::guard::guarded(|| invoke(nat::GET_HANDLE_OF_PERSCHAR_OUTFIT, &[u64::from(ch), u64::from(outfit)])).ok().flatten().map(|r| r[0] as u32) else {
        emit("outfit_story", &[("char", pl::hex32(ch)), ("outfit", pl::hex32(outfit)), ("why", "GET_HANDLE_OF_PERSCHAR_OUTFIT refused by VISE".into())]);
        return None;
    };
    if h == 0 || !pl::coll_valid(h) {
        emit("outfit_story", &[("char", pl::hex32(ch)), ("outfit", pl::hex32(outfit)), ("handle", pl::hex32(h)), ("why", "no collection".into())]);
        return None;
    }
    // the character's own collection: read, never released
    let pieces = crate::coll_dress::coll_items(h);
    emit("outfit_story", &[("char", pl::hex32(ch)), ("outfit", pl::hex32(outfit)), ("handle", pl::hex32(h)), ("n", pieces.as_ref().map_or("unreadable".into(), |p| p.len().to_string())), ("pieces", pieces.as_deref().map_or("-".into(), ol::pairs_text))]);
    let pieces = pieces.filter(|p| !p.is_empty())?;
    Some(Entry { id: story_id(0)?, source: Source::Story { character: ch, outfit }, pieces, name: None })
}

/// The edited character's model key: the preview copy's target model (e.g. partner Jason), else the takeover's read of
/// the player, else read here.
fn edited_model() -> u64 {
    let target = crate::target::status().model;
    if target != 0 {
        return target;
    }
    let m = crate::coll_dress::PLAYER_MODEL.load(Relaxed);
    if m != 0 {
        return m;
    }
    let b = base();
    if b == 0 {
        return 0;
    }
    pl::read_player(&crate::live::ProcMem, b).model_key.unwrap_or(0)
}

/// The Protagonist Swap character the edited lead wears now, if any (never the lead's own model).
fn swap_of(edited: u64) -> Option<ol::SwapOf> {
    let lead = usize::from(crate::target_logic::male_of_model(edited)?);
    if !crate::pswap::wears::lead_wears_other(lead) {
        return None;
    }
    let c = crate::pswap::settings::character(lead);
    (c.key != 0 && c.key != edited).then_some(ol::SwapOf { lead, key: c.key, name: c.name })
}

fn table() -> Table {
    ol::OUTFITS.lock().map(|t| t.clone()).unwrap_or_default()
}

/// Mandy's looks for the parlor copy (owner 12-11: "the Mandy model with her bikini outfit"): read like the edited
/// model's (same routines, same checks, read only), once per session, while `parlor::wants_looks`.
static MANDY_READ: Mutex<Option<Reader>> = Mutex::new(None);

fn mandy_tick() {
    if !crate::parlor::wants_looks() {
        return;
    }
    if let Some(why) = off_reason() {
        return crate::parlor::set_looks(Err(why));
    }
    let Ok(mut g) = MANDY_READ.try_lock() else { return };
    if g.is_none() {
        match begin(crate::parlor_logic::MANDY_MODEL) {
            Ok(r) => *g = Some(r),
            Err(why) => return crate::parlor::set_looks(Err(why)),
        }
    }
    let Some(r) = g.as_mut() else { return };
    let mut env = GameRead { faulted: false };
    let Some(done) = r.step(LOOKS_PER_TICK, &mut env) else { return };
    *g = None;
    if env.faulted {
        let why = done.as_ref().err().cloned().unwrap_or_else(|| "a title call faulted".into());
        emit("outfit_fault", &[("model", pl::hex64(crate::parlor_logic::MANDY_MODEL)), ("why", pl::clean(&why))]);
        if let Ok(mut o) = OFF.lock() {
            o.get_or_insert_with(|| "Outfits are off for this session (a title call failed).".into());
        }
    }
    let looks = done.map(|es| es.into_iter().filter_map(|e| if let Source::Look { index, .. } = e.source { Some((index, e.pieces)) } else { None }).collect());
    crate::parlor::set_looks(looks);
}

/// The script thread (VISE tick), every tick.
pub fn tick() {
    mandy_tick();
    let open = crate::preview_copy::WANT.load(Relaxed);
    let Ok(mut l) = LIVE.try_lock() else { return };
    if !open {
        l.open = false;
        return;
    }
    if !l.open {
        l.open = true;
        l.story_due = true;
        l.tried = false;
    }
    let edited = edited_model();
    if edited == 0 {
        return;
    }
    // a lead wearing a Protagonist Swap character: that character's own looks, as whole outfits (owner 12-13)
    let swap = swap_of(edited);
    if ol::swap() != swap {
        ol::set_swap(swap);
    }
    let model = swap.map_or(edited, |s| s.key);
    if let Some(why) = off_reason() {
        let t = table();
        if t.model != model || t.status != Status::Unavailable(why.clone()) {
            ol::publish(Table { model, status: Status::Unavailable(why), entries: Vec::new() });
        }
        l.reader = None;
        return;
    }
    if l.model != model {
        l.model = model;
        l.reader = None;
        l.tried = false;
        l.story_due = true;
    }
    let t = table();
    let have = t.model == model && t.status == Status::Ready;
    if !have && l.reader.is_none() && !l.tried {
        l.tried = true;
        match begin(model) {
            Ok(r) => {
                ol::publish(Table { model, status: Status::Reading, entries: Vec::new() });
                l.reader = Some(r);
            }
            Err(why) => {
                emit("outfit_unavailable", &[("model", pl::hex64(model)), ("why", pl::clean(&why))]);
                ol::publish(Table { model, status: Status::Unavailable(why), entries: Vec::new() });
                return;
            }
        }
    }
    if let Some(r) = l.reader.as_mut() {
        let mut env = GameRead { faulted: false };
        let Some(done) = r.step(LOOKS_PER_TICK, &mut env) else { return };
        l.reader = None;
        if env.faulted {
            let why = done.as_ref().err().cloned().unwrap_or_else(|| "a title call faulted".into());
            emit("outfit_fault", &[("model", pl::hex64(model)), ("why", pl::clean(&why))]);
            if let Ok(mut o) = OFF.lock() {
                o.get_or_insert_with(|| "Outfits are off for this session (a title call failed).".into());
            }
        }
        let mut new = ol::table_after(model, done, &table());
        if !crate::addon_host::is_loaded() {
            if model == crate::appearance_logic::VICKI_KEY {
                new.entries.retain(|e| !matches!(e.source, Source::Look { index: 13 | 14, .. }));
            } else if model == crate::parlor_logic::MANDY_MODEL {
                new.entries.retain(|e| !matches!(e.source, Source::Look { index: 1, .. }));
            }
        }
        if let Some(s) = swap {
            ol::swap_titles(&mut new.entries, s.name);
        }
        match &new.status {
            Status::Ready => {
                emit("outfit_ready", &[("model", pl::hex64(model)), ("outfits", new.entries.len().to_string())]);
                // the leads' own outfits are their own wardrobe, never held as a pack
                if cac_body_pure::haircol::lead_of_model(model).is_none() {
                    crate::pack_hold::learn(model, "outfit owner", new.entries.iter().flat_map(|e| e.pieces.iter().map(|p| p.0)), crate::player_wear::in_catalog);
                }
            }
            Status::Unavailable(why) => emit("outfit_unavailable", &[("model", pl::hex64(model)), ("why", pl::clean(why))]),
            _ => {}
        }
        ol::publish(new);
        return; // the story outfit next tick
    }
    // the story outfit is the lead's own record: not among another character's looks
    if l.story_due && have && swap.is_none() {
        l.story_due = false;
        let story = read_story(model);
        ol::publish(ol::with_story(&table(), story));
    }
}

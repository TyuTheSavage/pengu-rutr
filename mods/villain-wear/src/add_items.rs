//! Add items, title side (owner 12-11: "Can we not just add in a new hairstyle", then: ONE card per hairstyle for
//! either body). Pure logic and tests: add_items_logic.rs (dll/probe-pure). Evidence and live checklist:
//! findings/DN-adding-items.md, findings/DP-add-items-build.md.
//!
//! Config `add_items = off|dump|on` in villain-wear-render.txt (default off: nothing runs, nothing changes).
//! - `dump` (read-only): once per session, the first time the menu is open after loading, on the title's script thread
//!   (VISE tick): the type-0 table header, then the live records 935c3e48, 7ad2ae8e, 840d4b5a, 8f8bf2f1 (hex + decoded)
//!   and each element (0xb8, hex + decoded), compared field by field with the file values. Every read is
//!   ReadProcessMemory (`mem`): an unreadable address is a failed read, never a fault.
//! - `on`: the same dump; then, only if every check passed, each twin (`add_items_logic::parse_twins`: Beachy's mr1
//!   twin from 840d4b5a first, more rows from villain-wear-twins.tsv):
//!   - Element method (the item owns no elements, as Beachy): the rig var must be absent from the item's chain
//!     (0x3E47940); the title allocates one element (0x4D9C140) and copy-constructs it from our source (0x14544A0E0,
//!     deep copy of every list); then, under the title's item lock 0x1498D4618, record +0x10 pointer, +0x08 cap = 1,
//!     +0x0c count = 1 (count last: readers see 0 or the whole element). Readback + 0x3E47940(item, rig var).
//!   - Child-item fallback: the id free (our walk and 0x65FB0), free capacity and no index rehash (never a resize),
//!     Reserve 0x26A9E0(0, 1) then Add 0x3E4A090(0, &src) (both take the item lock themselves; we never hold it around
//!     a call: re-entrancy UNKNOWN). Readback.
//!   `add_items_added item=... method=...` or `add_items_refused why=...`; a fault turns the feature off for the
//!   session. Live twins go to `LIVE_TWINS`; the dress paths (coll_dress preview / build-ahead, player_wear Wear) call
//!   `twin_pairs`, so the item's single card dresses the twin on that body.
//! Nothing persists: the element / record lives in the title memory until the title exits. At DLL unload an element twin is
//! detached again (count back to 0, the element leaked). Worn on the real player: allowed, logged once as
//! `add_items_warn` (whether a save keeps it is UNKNOWN).

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering::*};
use std::sync::Mutex;

use crate::add_items_logic::{self as al, Elem, IdState, LiveTwin, Method, Mode, Rec, Seen, Step, TableHdr, TwinSpec, ELEM, REC, TABLE};
use crate::live::ProcMem;
use crate::mem;
use crate::preview_copy::{now_ms, site_ok, Site};
use crate::probe_logic::{hex32, hex64, metaped_lookup, plausible, read_player, read_worn, Lookup, Mem, METAPED_TABLES};

static MODE: AtomicU8 = AtomicU8::new(0);
static DONE: AtomicBool = AtomicBool::new(false);
static FAULTED: AtomicBool = AtomicBool::new(false);
static WARNED: AtomicBool = AtomicBool::new(false);
static NEXT_MS: AtomicU64 = AtomicU64::new(0);
static LAST_WAIT: Mutex<&'static str> = Mutex::new("");
static TWINS: Mutex<Vec<TwinSpec>> = Mutex::new(Vec::new());
/// The first element twin written (record address, element pointer) for the unload detach.
static DETACH_REC: AtomicUsize = AtomicUsize::new(0);
static DETACH_PTR: AtomicU64 = AtomicU64::new(0);
/// Per-character colourways (findings/DX-colour-zones-live.md): the leads' book from the Fur tab, the children the
/// dress paths asked for and not added yet (parent, colourway), every id handed out this session, and whether the
/// session's dump verified the record layout (no colourway write otherwise).
static CW_BOOK: Mutex<Option<cac_core::colourway::ColourwayBook>> = Mutex::new(None);
static CW_WANTS: Mutex<Vec<(u32, cac_core::colourway::Colourway)>> = Mutex::new(Vec::new());
static CW_TAKEN: Mutex<Vec<u32>> = Mutex::new(Vec::new());
static LAYOUT_OK: AtomicBool = AtomicBool::new(false);
/// Player-only eye colour: on while the player's character has an eye colour (`eye_colour`), the eye items its dress
/// paths asked a child for, and every eye child id handed out this session.
pub static EYE_ON: AtomicBool = AtomicBool::new(false);
static EYE_WANTS: Mutex<Vec<u32>> = Mutex::new(Vec::new());
static EYE_TAKEN: Mutex<Vec<u32>> = Mutex::new(Vec::new());
/// The body (1 male, 2 female, 0 unknown) each wanted eye parent was asked for on, for the swap below.
static EYE_BODY: Mutex<Vec<(u32, u8)>> = Mutex::new(Vec::new());
/// Cutscene eyes (owner 12-13: "eye color did not apply in cutscene"): the eye children standing, for the title's
/// add-a-piece hook (`pswap::wears::piece_added`): a piece that is the player's eye item goes into any state as its
/// child, so the title's own cutscene ped (and every re-dress the title makes) wears the colour. Lock-free.
static EYE_SWAP: [std::sync::atomic::AtomicU64; al::EYE_SWAP_SLOTS] = [const { std::sync::atomic::AtomicU64::new(0) }; al::EYE_SWAP_SLOTS];

/// The eye child to put in place of `item` in a piece a title state is given, while the player's eye colour is on.
pub fn eye_swap(item: u32) -> Option<u32> {
    if !EYE_ON.load(Relaxed) {
        return None;
    }
    let slots: [u64; al::EYE_SWAP_SLOTS] = std::array::from_fn(|i| EYE_SWAP[i].load(Relaxed));
    al::eye_swap_of(&slots, item, crate::probe_logic::PLAYER_BODY.load(Relaxed))
}
/// Skin-matched extension layer children waiting for `skin_tick`.
static SKIN_WANTS: Mutex<Vec<al::SkinKey>> = Mutex::new(Vec::new());
static SKIN_TAKEN: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// Most colourway children added per tick (each is one Reserve + Add under the menu's pause).
const CW_PER_TICK: usize = 2;

const TICK_MS: u64 = 500;
const WARN_EVERY_MS: u64 = 2_000;

const S_RESERVE: Site = Site { rva: al::RVA_RESERVE, bytes: al::BYTES_RESERVE };
const S_ADD: Site = Site { rva: al::RVA_ADD, bytes: al::BYTES_ADD };
const S_LOOKUP: Site = Site { rva: al::RVA_LOOKUP, bytes: al::BYTES_LOOKUP };
const S_HAS_VAR: Site = Site { rva: al::RVA_HAS_VAR, bytes: al::BYTES_HAS_VAR };
const S_ALLOC: Site = Site { rva: al::RVA_ALLOC, bytes: al::BYTES_ALLOC };
const S_ELEM_COPY: Site = Site { rva: al::RVA_ELEM_COPY, bytes: al::BYTES_ELEM_COPY };
// the title's lock routines (as coll_dress)
const S_LOCK_ENTER: Site = Site { rva: 0x0000_4B40, bytes: [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x8b, 0x69, 0x1c, 0x48] };
const S_LOCK_LEAVE: Site = Site { rva: 0x04D9_DAB0, bytes: [0x48, 0x8b, 0x01, 0xff, 0x49, 0x10, 0x75, 0x2a, 0x49, 0xb8, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff] };

fn ev(name: &str, kv: &[(&str, String)]) {
    if crate::probe_live::log_running() {
        crate::probe_live::emit_ext(name, kv);
    } else {
        let t: Vec<String> = kv.iter().map(|(k, v)| format!("{k}={v}")).collect();
        crate::log(&format!("{name} {}", t.join(" ")));
    }
}

fn mode() -> Mode {
    match MODE.load(Relaxed) {
        1 => Mode::Dump,
        2 => Mode::On,
        _ => Mode::Off,
    }
}

/// From `probe_live::configure` with the render config text.
pub fn configure(cfg_text: &str) {
    let (m, warn) = al::parse_mode(cfg_text);
    if let Some(w) = warn {
        crate::log(&format!("add_items: {w}"));
    }
    MODE.store(
        match m {
            Mode::Off => 0,
            Mode::Dump => 1,
            Mode::On => 2,
        },
        Relaxed,
    );
    if m == Mode::Off {
        return;
    }
    let text = match crate::read_beside(al::TWINS_FILE, 1 << 16) {
        Some(Ok(t)) => t,
        Some(Err(e)) => {
            crate::log(&format!("add_items: {} not read ({e}); the built-in twin only", al::TWINS_FILE));
            String::new()
        }
        None => String::new(),
    };
    let (twins, warns) = al::parse_twins(&text);
    for w in warns.iter().take(10) {
        crate::log(&format!("add_items: {} {w}", al::TWINS_FILE));
    }
    crate::log(&format!("add_items: {} (findings/DP-add-items-build.md); {} twin(s), first {:08x} {} from {:08x}", m.as_str(), twins.len(), twins[0].item, twins[0].rig.as_str(), twins[0].donor));
    if let Ok(mut t) = TWINS.lock() {
        *t = twins;
    }
}

/// The real player's body (Wear dresses the player).
pub fn player_body() -> Option<cac_core::Gender> {
    match crate::probe_logic::PLAYER_BODY.load(Relaxed) {
        1 => Some(cac_core::Gender::Male),
        2 => Some(cac_core::Gender::Female),
        _ => None,
    }
}

/// The dress paths: pairs on the default variation of an item with a live twin for `body` take the twin. Logs
/// `add_items_twin_used` when something changed.
pub fn twin_pairs(pairs: &mut [(u32, u32)], body: Option<cac_core::Gender>, path: &str) {
    if mode() != Mode::On {
        return;
    }
    let base = crate::preview_copy::base();
    let parent_of = |i: u32| match metaped_lookup(&ProcMem, base, al::ITEM_TYPE, i) {
        Ok(Lookup::Found(r)) => mem::u32(r + 4),
        _ => None,
    };
    let cards: Vec<u32> = pairs.iter().map(|p| p.0).collect();
    let changed = al::apply_live_twins(pairs, body, &parent_of);
    if !changed.is_empty() {
        let list: Vec<String> = changed.iter().map(|i| hex32(*i)).collect();
        ev("add_items_twin_used", &[("path", path.into()), ("body", format!("{body:?}")), ("items", list.join(","))]);
    }
    colourway_pairs(pairs, &cards, body, path);
    eye_pairs(pairs, body, path);
    skin_pairs(pairs, path);
}

/// Walks the `+0x04` parent chain of `item` in type-0 metaped to collect the first non-zero
/// `(drawable, colour, normal, h4c)` from its `DEFAULT_VAR` element (zero pack holds).
fn resolve_chain_skin(base: usize, start: u32) -> (u64, u64, u64, u64) {
    let (mut drawable, mut colour, mut normal, mut h4c) = (0u64, 0u64, 0u64, 0u64);
    let mut key = start;
    for _ in 0..8 {
        if key == 0 {
            break;
        }
        let Ok(Some((_, r, els))) = read_record(base, key) else { break };
        for e in &els {
            if let Some(el) = Elem::parse(e) {
                if el.var == al::DEFAULT_VAR {
                    if drawable == 0 && el.drawable != 0 {
                        drawable = el.drawable;
                    }
                    if colour == 0 && el.colour != 0 {
                        colour = el.colour;
                    }
                    if normal == 0 && el.normal != 0 {
                        normal = el.normal;
                    }
                    if h4c == 0 && el.h4c != 0 {
                        h4c = el.h4c;
                    }
                }
            }
        }
        if drawable != 0 && colour != 0 && normal != 0 && h4c != 0 {
            break;
        }
        key = Rec::parse(&r).map_or(0, |rec| rec.parent);
    }
    (drawable, colour, normal, h4c)
}

/// Dynamically matches registered extension layer items to the target ped's live
/// `bodylowers`/`bodyuppers` textures on any player or swapped model, and resolves virtual/override
/// extension cards onto working cloned child records.
fn skin_pairs(pairs: &mut [(u32, u32)], path: &str) {
    if !crate::addon_host::is_loaded() {
        return;
    }
    if !pairs.iter().any(|(i, _)| cac_core::addon::is_protected_item(*i)) {
        return;
    }
    let base = crate::preview_copy::base();
    if base == 0 {
        return;
    }
    let mut lower_item = 0u32;
    let mut upper_item = 0u32;
    for &(i, _) in pairs.iter() {
        if lower_item != 0 && upper_item != 0 {
            break;
        }
        if let Ok(Lookup::Found(r)) = metaped_lookup(&ProcMem, base, al::ITEM_TYPE, i) {
            match mem::u32(r + 0x18) {
                Some(al::BODY_LOWERS_CAT) if lower_item == 0 => lower_item = i,
                Some(al::BODY_UPPERS_CAT) if upper_item == 0 => upper_item = i,
                _ => {}
            }
        }
    }
    let lower_skin = (lower_item != 0).then(|| resolve_chain_skin(base, lower_item)).and_then(|(d, c, n, h)| {
        (d != al::FO1_LOWER_DRAWABLE && c != 0).then_some((c, n, h))
    });
    let upper_skin = (upper_item != 0).then(|| resolve_chain_skin(base, upper_item)).and_then(|(_, c, n, h)| {
        (c != 0).then_some((c, n, h))
    });
    let live = al::LIVE_SKINS.read().map(|l| l.clone()).unwrap_or_default();
    let (changed, wants) = al::apply_skin_children(pairs, lower_skin, upper_skin, &live);
    if !changed.is_empty() {
        let list: Vec<String> = changed.iter().map(|i| hex32(*i)).collect();
        ev("add_items_skin_used", &[("path", path.into()), ("items", list.join(","))]);
    }
    if !wants.is_empty() {
        if let Ok(mut w) = SKIN_WANTS.try_lock() {
            for x in wants {
                if !w.contains(&x) {
                    ev(
                        "add_items_skin_wanted",
                        &[
                            ("path", path.into()),
                            ("base", hex32(x.base)),
                            ("var", hex32(x.var)),
                            ("colour", hex64(x.colour)),
                        ],
                    );
                    w.push(x);
                }
            }
        }
    }
}

/// While a player eye colour is on: eye items take their eye child (queued for the tick when not added yet).
fn eye_pairs(pairs: &mut [(u32, u32)], body: Option<cac_core::Gender>, path: &str) {
    if !EYE_ON.load(Relaxed) {
        return;
    }
    let base = crate::preview_copy::base();
    let is_eye = |i: u32| match metaped_lookup(&ProcMem, base, al::ITEM_TYPE, i) {
        Ok(Lookup::Found(r)) => mem::u32(r + 0x18) == Some(al::EYE_CATEGORY),
        _ => false,
    };
    let live = al::LIVE_EYES.read().map(|l| l.clone()).unwrap_or_default();
    let (changed, wants) = al::apply_eye_children(pairs, &is_eye, &live);
    if !changed.is_empty() {
        let list: Vec<String> = changed.iter().map(|i| hex32(*i)).collect();
        ev("add_items_eye_used", &[("path", path.into()), ("items", list.join(","))]);
    }
    let code = match body {
        Some(cac_core::Gender::Male) => 1,
        Some(cac_core::Gender::Female) => 2,
        _ => 0,
    };
    if !wants.is_empty() {
        if let Ok(mut w) = EYE_WANTS.try_lock() {
            for x in wants {
                if !w.contains(&x) {
                    if let Ok(mut b) = EYE_BODY.try_lock() {
                        b.retain(|e| e.0 != x);
                        b.push((x, code));
                    }
                    ev("add_items_eye_wanted", &[("path", path.into()), ("parent", hex32(x))]);
                    w.push(x);
                }
            }
        }
    }
}

/// True while `EYE_ON` is enabled and at least one eye child item is still queued for `add_items::tick()` to create.
pub fn eye_wants_pending() -> bool {
    EYE_ON.load(Relaxed) && EYE_WANTS.try_lock().map_or(true, |w| !w.is_empty())
}

pub fn current_colourways() -> cac_core::colourway::ColourwayBook {
    CW_BOOK.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_default()
}

/// From the host when the Fur tab's colourway book changes (both leads; the dress paths pick the lead by body).
pub fn set_colourways(book: cac_core::colourway::ColourwayBook) {
    if let Ok(mut g) = CW_BOOK.lock() {
        if g.as_ref() != Some(&book) {
            ev("add_items_colourway_book", &[("entries", book.len().to_string()), ("lines", book.entries().map(|(l, i, c)| format!("{}:{}:{}", l.token(), hex32(i), c.decoded())).collect::<Vec<_>>().join(","))]);
            *g = Some(book);
        }
    }
}

/// One lead's colourway of one card, from the book the host last gave (`set_colourways`); for the fur strand zones.
pub fn colourway_of(lead: cac_core::colourway::Lead, item: u32) -> Option<cac_core::colourway::Colourway> {
    CW_BOOK.try_lock().ok()?.as_ref()?.get(lead, item)
}

/// Our colourway children standing in the table: (id, parent, colourway).
pub fn live_colourway_children() -> Vec<(u32, u32, cac_core::colourway::Colourway)> {
    al::LIVE_COLOURWAYS.read().map(|l| l.iter().filter_map(|c| Some((c.id?, c.parent, c.cw))).collect()).unwrap_or_default()
}

/// The saved colourways beside the DLL (`cac_core::colourway::FILE`); missing or unreadable: an empty book.
pub fn load_colourways() -> cac_core::colourway::ColourwayBook {
    use cac_core::colourway::{ColourwayBook, FILE};
    match crate::read_beside(FILE, 1 << 16) {
        Some(Ok(text)) => {
            let (b, bad) = ColourwayBook::from_lines(&text);
            crate::log(&format!("colourways: {} read ({} entries, {bad} bad lines skipped)", FILE, b.len()));
            b
        }
        Some(Err(e)) => {
            crate::log(&format!("colourways: {FILE} not read ({e})"));
            ColourwayBook::new()
        }
        None => ColourwayBook::new(),
    }
}

/// Writes the book beside the DLL (through a temporary file).
pub fn save_colourways(book: &cac_core::colourway::ColourwayBook) {
    let Some(path) = crate::beside(cac_core::colourway::FILE) else { return };
    let tmp = path.with_extension("txt.tmp");
    if let Err(e) = std::fs::write(&tmp, book.to_lines()).and_then(|_| std::fs::rename(&tmp, &path)) {
        crate::log(&format!("colourways: {} not written ({e})", cac_core::colourway::FILE));
    }
}

/// The lead's colourway children for the pairs (after the twins); children not added yet are queued for the tick and
/// the pair stays the plain item until then.
fn colourway_pairs(pairs: &mut [(u32, u32)], cards: &[u32], body: Option<cac_core::Gender>, path: &str) {
    let lead = body.and_then(cac_core::colourway::Lead::of_body);
    let Ok(book_guard) = CW_BOOK.try_lock() else { return };
    // Default Fox & German Shepherd preset paws (`a839d1ac`) to black/white (`1a5e6fbf:000006`, matching Fox gloves)
    // and Cat preset gloves (`d33c31b3`) to tan/black (`1a5e6fbf:e90000`, matching Cat paws `a839d1ac`)
    // whenever no user colourway is set for the piece.
    const PAW_SHOES: u32 = 0xa839_d1ac;
    const CAT_GLOVES: u32 = 0xd33c_31b3;
    const FOX_OR_GS: [u32; 3] = [0x4084_05aa, 0xc698_79c5, 0x73a6_2cb1];
    const CAT_SET: [u32; 2] = [0x1a63_cd8e, 0xf253_ef95];
    let need_dark_paws = lead.is_some()
        && cards.contains(&PAW_SHOES)
        && cards.iter().any(|c| FOX_OR_GS.contains(c))
        && book_guard.as_ref().is_none_or(|b| b.get(lead.unwrap(), PAW_SHOES).is_none());
    let need_cat_gloves = lead.is_some()
        && cards.contains(&CAT_GLOVES)
        && cards.iter().any(|c| CAT_SET.contains(c))
        && book_guard.as_ref().is_none_or(|b| b.get(lead.unwrap(), CAT_GLOVES).is_none());
    let (changed, wants) = if need_dark_paws || need_cat_gloves {
        let mut overlay = book_guard.clone().unwrap_or_default();
        drop(book_guard);
        if need_dark_paws {
            overlay.set(
                lead.unwrap(),
                PAW_SHOES,
                Some(cac_core::colourway::Colourway { palette: 0x1a5e_6fbf, rows: [0x00, 0x00, 0x06] }),
            );
        }
        if need_cat_gloves {
            overlay.set(
                lead.unwrap(),
                CAT_GLOVES,
                Some(cac_core::colourway::Colourway { palette: 0x1a5e_6fbf, rows: [0xe9, 0x00, 0x00] }),
            );
        }
        let live = al::LIVE_COLOURWAYS.read().map(|l| l.clone()).unwrap_or_default();
        al::apply_colourways(pairs, cards, lead, &overlay, &live)
    } else {
        let Some(b) = book_guard.as_ref().filter(|b| !b.is_empty()) else { return };
        let live = al::LIVE_COLOURWAYS.read().map(|l| l.clone()).unwrap_or_default();
        let res = al::apply_colourways(pairs, cards, lead, b, &live);
        drop(book_guard);
        res
    };
    if !changed.is_empty() {
        let list: Vec<String> = changed.iter().map(|i| hex32(*i)).collect();
        ev("add_items_colourway_used", &[("path", path.into()), ("lead", lead.map_or("-", |l| l.token()).into()), ("items", list.join(","))]);
    }
    if !wants.is_empty() {
        if let Ok(mut w) = CW_WANTS.try_lock() {
            for x in wants {
                if !w.contains(&x) {
                    ev("add_items_colourway_wanted", &[("path", path.into()), ("parent", hex32(x.0)), ("colourway", x.1.decoded())]);
                    w.push(x);
                }
            }
        }
    }
}

/// On the title's script thread (VISE tick).
pub fn tick() {
    let m = mode();
    if m == Mode::Off {
        return;
    }
    let base = crate::preview_copy::base();
    if base == 0 || crate::vise_link::save_loading(base) {
        return;
    }
    let now = now_ms();
    if now < NEXT_MS.load(Relaxed) {
        return;
    }
    NEXT_MS.store(now + TICK_MS, Relaxed);
    if al::LIVE_TWINS.read().is_ok_and(|l| !l.is_empty()) {
        warn_if_on_player(base, now);
    }
    let eye_active = EYE_ON.load(Relaxed);
    let f = al::Facts {
        loaded: crate::probe_logic::PLAYER_BODY.load(Relaxed) != 0,
        menu_open: crate::preview_copy::WANT.load(Relaxed),
        swap_busy: crate::model_swap::busy(),
        done: DONE.load(Relaxed),
        faulted: FAULTED.load(Relaxed),
        eye_active,
    };
    match al::step(m, f) {
        Step::Nothing => {}
        Step::Wait(why) => {
            if let Ok(mut w) = LAST_WAIT.lock() {
                if *w != why {
                    *w = why;
                    ev("add_items_wait", &[("why", why.into())]);
                }
            }
        }
        Step::Run => {
            DONE.store(true, Relaxed);
            run(base, m);
        }
    }
    let skin_active = SKIN_WANTS.try_lock().is_ok_and(|w| !w.is_empty());
    if m == Mode::On && f.loaded && (f.menu_open || eye_active || skin_active) && !f.swap_busy && DONE.load(Relaxed) && !FAULTED.load(Relaxed) && LAYOUT_OK.load(Relaxed) {
        patch_fox_feet(base);
        if eye_active {
            seed_player_eye_want(base);
        }
        eye_tick(base);
        if f.menu_open {
            colourway_tick(base);
        }
        if f.menu_open || skin_active {
            skin_tick(base);
        }
    }
}

/// When Lead-scope eye colour is active before F5 has ever opened, enqueue the live player's worn eye item
/// so `eye_tick` creates its private eye child (`EYE_SWAP`) ahead of cutscenes and game re-dresses.
fn seed_player_eye_want(base: usize) {
    let body = crate::probe_logic::PLAYER_BODY.load(Relaxed);
    if body == 0 {
        return;
    }
    let pr = read_player(&ProcMem, base);
    let Some(meta) = pr.meta else { return };
    let Ok((worn, _)) = read_worn(&ProcMem, meta) else { return };
    let live = al::LIVE_EYES.read().map(|l| l.clone()).unwrap_or_default();
    for piece in worn {
        let item = piece.item;
        if item == 0 || al::is_eye_child(item) || live.iter().any(|l| l.parent == item) {
            continue;
        }
        if matches!(metaped_lookup(&ProcMem, base, al::ITEM_TYPE, item), Ok(Lookup::Found(r)) if mem::u32(r + 0x18) == Some(al::EYE_CATEGORY)) {
            if let Ok(mut w) = EYE_WANTS.try_lock() {
                if !w.contains(&item) {
                    if let Ok(mut b) = EYE_BODY.try_lock() {
                        b.retain(|e| e.0 != item);
                        b.push((item, body));
                    }
                    ev("add_items_eye_wanted", &[("path", "player_seed".into()), ("parent", hex32(item))]);
                    w.push(item);
                }
            }
        }
    }
}

/// Replaces `shoesnovelty_mr1_000_low_fh_full` (`0x4c2acd42a3a6cb6b`, missing MH_Toe bones -> explodes on fr1)
/// with geometrically identical `shoesnovelty_mr1_003_low_fh_full` (`0x53f8e125bf6cb0b1`, pure SKEL_* bones)
/// on base item `0x7c92_e429`, fixing `7c92e429`, `37d14207`, `07e75ff4`, and `8c896b7a` with stock tints intact.
fn patch_fox_feet(base: usize) {
    static DONE_FOX_FEET: AtomicBool = AtomicBool::new(false);
    if DONE_FOX_FEET.load(Relaxed) {
        return;
    }
    const FOX_FEET_BASE: u32 = 0x7c92_e429;
    const BROKEN_MESH: u64 = 0x4c2a_cd42_a3a6_cb6b;
    const CLEAN_MESH: u64 = 0x53f8_e125_bf6c_b0b1;
    let Ok(Some((_, raw, els))) = read_record(base, FOX_FEET_BASE) else {
        return;
    };
    let Some(rec) = Rec::parse(&raw) else { return };
    let Some(elems_addr) = plausible(rec.elems) else { return };
    let mut patched = 0usize;
    for (i, e) in els.iter().enumerate() {
        if let Some(d) = Elem::parse(e) {
            if d.drawable == BROKEN_MESH {
                let addr = elems_addr + i * ELEM + 8;
                if crate::mem::write_bytes(addr, &CLEAN_MESH.to_le_bytes()) {
                    patched += 1;
                }
            }
        }
    }
    DONE_FOX_FEET.store(true, Relaxed);
    ev("add_items_fox_feet_patched", &[("base", hex32(FOX_FEET_BASE)), ("patched", patched.to_string())]);
}

/// Adds wanted skin-matched bare-layer children (one per tick) via the proven `add_child` path.
fn skin_tick(base: usize) {
    let want = match SKIN_WANTS.lock() {
        Ok(mut w) if !w.is_empty() => w.remove(0),
        _ => return,
    };
    let live = al::LIVE_SKINS.read().map(|l| l.clone()).unwrap_or_default();
    if live.iter().any(|l| l.key == want) {
        return;
    }
    let taken = SKIN_TAKEN.lock().map(|t| t.clone()).unwrap_or_default();
    let refuse = |id: Option<u32>, why: &str| {
        ev("add_items_skin_refused", &[("base", hex32(want.base)), ("id", id.map_or("-".into(), hex32)), ("why", why.into())]);
        if let Ok(mut g) = al::LIVE_SKINS.write() {
            g.push(al::LiveSkin { key: want, id: None });
        }
    };
    let Some(id) = al::skin_id(&live, &taken, want) else { return refuse(None, "skin_ids_used_up") };
    if let Ok(mut t) = SKIN_TAKEN.lock() {
        t.push(id);
    }
    let mut raw = match read_record(base, want.base) {
        Ok(Some((_, raw, _))) => raw,
        Ok(None) => return refuse(Some(id), "base_not_in_table"),
        Err(why) => return refuse(Some(id), why),
    };
    al::ensure_white_tint(&mut raw);
    let mut chain = Vec::new();
    let mut key = want.base;
    for _ in 0..8 {
        match read_record(base, key) {
            Ok(Some((_, r, els))) => {
                chain.push(els);
                key = Rec::parse(&r).map_or(0, |r| r.parent);
                if key == 0 {
                    break;
                }
            }
            Ok(None) => break,
            Err(why) => return refuse(Some(id), why),
        }
    }
    let elem = match al::skin_element(&chain, want.var, want.drawable, want.colour, want.normal, want.h4c) {
        Ok(e) => SrcElem(e),
        Err(why) => return refuse(Some(id), why),
    };
    let drawable = Elem::parse(&elem.0).unwrap().drawable;
    let c = match calls(base) {
        Ok(c) => c,
        Err(why) => return refuse(Some(id), &why),
    };
    let t = TwinSpec { item: want.base, donor: want.base, donor_var: al::DEFAULT_VAR, rig: al::Rig::Fr1 };
    match add_child(base, &c, u32::from(al::ITEM_TYPE), &t, id, &raw, &elem, drawable) {
        Out::Done(_) => {
            if let Ok(mut g) = al::LIVE_SKINS.write() {
                g.push(al::LiveSkin { key: want, id: Some(id) });
            }
            ev(
                "add_items_skin_added",
                &[("base", hex32(want.base)), ("var", hex32(want.var)), ("id", hex32(id)), ("colour", hex64(want.colour)), ("drawable", hex64(drawable))],
            );
            crate::fitting::refresh();
        }
        Out::Refused(why) => refuse(Some(id), &why),
        Out::Fault => {}
    }
}

/// Adds the wanted eye children (one per tick): the eye item's live record with our key and one element, the chain's
/// default element with the private eye texture; the same Reserve + Add + readback as the twin fallback.
fn eye_tick(base: usize) {
    let parent = match EYE_WANTS.lock() {
        Ok(mut w) if !w.is_empty() => w.remove(0),
        _ => return,
    };
    let live = al::LIVE_EYES.read().map(|l| l.clone()).unwrap_or_default();
    if live.iter().any(|l| l.parent == parent) {
        return;
    }
    let taken = EYE_TAKEN.lock().map(|t| t.clone()).unwrap_or_default();
    let refuse = |id: Option<u32>, why: &str| {
        ev("add_items_eye_refused", &[("parent", hex32(parent)), ("id", id.map_or("-".into(), hex32)), ("why", why.into())]);
        if let Ok(mut g) = al::LIVE_EYES.write() {
            g.push(al::LiveEye { parent, id: None });
        }
    };
    let Some(id) = al::eye_id(&live, &taken, parent) else { return refuse(None, "eye_ids_used_up") };
    if let Ok(mut t) = EYE_TAKEN.lock() {
        t.push(id);
    }
    // the item's record, then its chain's elements up to the first default element
    let mut raw = match read_record(base, parent) {
        Ok(Some((_, raw, _))) => raw,
        Ok(None) => return refuse(Some(id), "parent_not_in_table"),
        Err(why) => return refuse(Some(id), why),
    };
    // Leaf eye records (`9b098d4e` Lucia, `90355d25` Jason) have tint=0 and inherit white (`0xffffff00`) from their
    // parent only while count==0; once our child carries its own element, tint=0 multiplies the eyeball pure black!
    al::ensure_white_tint(&mut raw);
    let mut chain = Vec::new();
    let mut key = parent;
    for _ in 0..8 {
        match read_record(base, key) {
            Ok(Some((_, r, els))) => {
                let found = els.iter().any(|e| u32::from_le_bytes(e[0..4].try_into().unwrap()) == al::DEFAULT_VAR);
                chain.push(els);
                key = Rec::parse(&r).map_or(0, |r| r.parent);
                if found || key == 0 {
                    break;
                }
            }
            Ok(None) => break,
            Err(why) => return refuse(Some(id), why),
        }
    }
    let private_eye_tex = crate::host().map_or(0, |h| h.gpu_ext().tex_private_eye_texture());
    let elem = match al::eye_element(&chain, private_eye_tex) {
        Ok(e) => SrcElem(e),
        Err(why) => return refuse(Some(id), why),
    };
    let drawable = Elem::parse(&elem.0).unwrap().drawable;
    let c = match calls(base) {
        Ok(c) => c,
        Err(why) => return refuse(Some(id), &why),
    };
    let t = TwinSpec { item: parent, donor: parent, donor_var: al::DEFAULT_VAR, rig: al::Rig::Fr1 };
    match add_child(base, &c, u32::from(al::ITEM_TYPE), &t, id, &raw, &elem, drawable) {
        Out::Done(_) => {
            if let Ok(mut g) = al::LIVE_EYES.write() {
                g.push(al::LiveEye { parent, id: Some(id) });
            }
            let code = EYE_BODY.lock().ok().and_then(|b| b.iter().find(|e| e.0 == parent).map(|e| e.1)).unwrap_or(0);
            if let Some(slot) = EYE_SWAP.iter().find(|s| s.load(Relaxed) == 0) {
                slot.store(al::eye_swap_pack(parent, code, id), Relaxed);
                crate::pswap::wears::clear_eye_look_misses();
            }
            ev("add_items_eye_added", &[("parent", hex32(parent)), ("id", hex32(id)), ("drawable", hex64(drawable)), ("body", code.to_string())]);
            crate::fitting::refresh();
        }
        Out::Refused(why) => refuse(Some(id), &why),
        Out::Fault => {}
    }
}

/// Adds up to `CW_PER_TICK` wanted colourway children (menu open, layout verified, no model change).
fn colourway_tick(base: usize) {
    let batch: Vec<(u32, cac_core::colourway::Colourway)> = match CW_WANTS.lock() {
        Ok(mut w) if !w.is_empty() => {
            let n = w.len().min(CW_PER_TICK);
            w.drain(..n).collect()
        }
        _ => return,
    };
    let c = match calls(base) {
        Ok(c) => c,
        Err(why) => {
            for (p, cw) in batch {
                cw_refuse(p, cw, None, &why);
            }
            return;
        }
    };
    let mut added_any = false;
    for (parent, cw) in batch {
        let live = al::LIVE_COLOURWAYS.read().map(|l| l.clone()).unwrap_or_default();
        if live.iter().any(|l| l.parent == parent && l.cw == cw) {
            continue;
        }
        let taken = CW_TAKEN.lock().map(|t| t.clone()).unwrap_or_default();
        let Some(id) = al::colourway_id(&live, &taken, parent, cw) else {
            cw_refuse(parent, cw, None, "colourway_ids_used_up");
            continue;
        };
        if let Ok(mut t) = CW_TAKEN.lock() {
            t.push(id);
        }
        match add_colourway(base, &c, parent, cw, id) {
            Out::Done(_) => {
                if let Ok(mut g) = al::LIVE_COLOURWAYS.write() {
                    g.push(al::LiveColourway { parent, cw, id: Some(id) });
                }
                added_any = true;
            }
            Out::Refused(why) => cw_refuse(parent, cw, Some(id), &why),
            Out::Fault => return,
        }
    }
    if added_any {
        crate::fitting::refresh();
    }
}

/// A refused colourway is remembered (id None): the pair stays the plain item, never retried this session.
fn cw_refuse(parent: u32, cw: cac_core::colourway::Colourway, id: Option<u32>, why: &str) {
    ev("add_items_colourway_refused", &[("parent", hex32(parent)), ("colourway", cw.decoded()), ("id", id.map_or("-".into(), hex32)), ("why", why.into())]);
    if let Ok(mut g) = al::LIVE_COLOURWAYS.write() {
        g.push(al::LiveColourway { parent, cw, id: None });
    }
}

/// One colourway child: the parent's live record copied with our key, parent, no elements and the colourway's
/// palette + rows; Reserve + Add as the twin fallback (only with free room, never a resize); readback.
fn add_colourway(base: usize, c: &Calls, parent: u32, cw: cac_core::colourway::Colourway, id: u32) -> Out {
    let ty = u32::from(al::ITEM_TYPE);
    let parent_raw = match read_record(base, parent) {
        Ok(Some((_, raw, _))) => raw,
        Ok(None) => return Out::Refused("parent_not_in_table".into()),
        Err(why) => return Out::Refused(why.into()),
    };
    let src = match al::build_colourway_record(&parent_raw, id, parent, cw) {
        Ok(r) => SrcRec(r),
        Err(why) => return Out::Refused(why.into()),
    };
    if let Err(f) = crate::guard::guarded(|| (c.enter)(c.lock)) {
        fault("cw_lock_enter", f);
        return Out::Fault;
    }
    let pre = (|| -> Result<(TableHdr, IdState), &'static str> {
        let (_, h) = read_table(base)?;
        let st = match read_record(base, id)? {
            None => IdState::Free,
            Some((_, raw, _)) => al::colourway_id_state(Rec::parse(&raw).as_ref(), &src.0),
        };
        Ok((h, st))
    })();
    if let Err(f) = crate::guard::guarded(|| (c.leave)(c.lock)) {
        fault("cw_lock_leave", f);
        return Out::Fault;
    }
    let (hdr, st) = match pre {
        Ok(x) => x,
        Err(why) => return Out::Refused(why.into()),
    };
    let done = LiveTwin { item: parent, rig: al::Rig::Mr1, method: Method::ChildItem(id) };
    match st {
        IdState::Ours => {
            ev("add_items_colourway_added", &[("parent", hex32(parent)), ("id", hex32(id)), ("colourway", cw.decoded()), ("how", "already_in_table_this_session".into())]);
            return Out::Done(done);
        }
        IdState::Foreign => return Out::Refused(format!("id_{id:08x}_taken")),
        IdState::Free => {}
    }
    if let Err(why) = hdr.room_for_one() {
        return Out::Refused(why.into());
    }
    match crate::guard::guarded(|| (c.lookup)(ty, id)) {
        Ok(0) => {}
        Ok(p) => return Out::Refused(format!("game_lookup_found_{id:08x}_at_{p:#x}")),
        Err(f) => {
            fault("cw_lookup", f);
            return Out::Fault;
        }
    }
    ev("add_items_colourway_plan", &[("parent", hex32(parent)), ("id", hex32(id)), ("colourway", cw.decoded()), ("parent_hex", al::hex(&parent_raw)), ("source", al::hex(&src.0)), ("hdr", hdr.decoded())]);
    if let Err(f) = crate::guard::guarded(|| (c.reserve)(ty, 1)) {
        fault("cw_reserve", f);
        return Out::Fault;
    }
    match read_table(base) {
        Ok((_, h)) if h.cap == hdr.cap && h.records == hdr.records => {}
        Ok((_, h)) => {
            ev("add_items_warn", &[("what", "table_changed_at_reserve".into()), ("before", hdr.decoded()), ("after", h.decoded())]);
            return Out::Refused("table_changed_at_reserve".into());
        }
        Err(why) => return Out::Refused(why.into()),
    }
    if let Err(f) = crate::guard::guarded(|| (c.add)(ty, src.0.as_ptr())) {
        fault("cw_add", f);
        return Out::Fault;
    }
    let raw = match read_record(base, id) {
        Ok(Some((_, raw, _))) => raw,
        Ok(None) => return Out::Refused("not_found_after_add".into()),
        Err(why) => return Out::Refused(why.into()),
    };
    let r = Rec::parse(&raw).unwrap();
    let var_ok = match has_var(c, ty, id, al::DEFAULT_VAR) {
        Ok(v) => v,
        Err(f) => {
            fault("cw_has_var", f);
            return Out::Fault;
        }
    };
    ev("add_items_colourway_readback", &[("parent", hex32(parent)), ("id", hex32(id)), ("hex", al::hex(&raw)), ("decoded", r.decoded()), ("default_via_parent", var_ok.to_string())]);
    if let Err(why) = al::verify_colourway(&r, &src.0) {
        return Out::Refused(format!("readback:{why}"));
    }
    if !var_ok {
        return Out::Refused("variation_check_says_no".into());
    }
    if let Some(ft) = crate::probe_logic::FIT_TABLE.get() {
        ft.set_answer(id, true);
    }
    ev("add_items_colourway_added", &[("parent", hex32(parent)), ("id", hex32(id)), ("colourway", cw.decoded())]);
    Out::Done(done)
}

/// One record through the memory replica of the title's lookup: its address, bytes and elements (bounded).
fn read_record(base: usize, id: u32) -> Result<Option<(usize, [u8; REC], Vec<[u8; ELEM]>)>, &'static str> {
    let at = match metaped_lookup(&ProcMem, base, al::ITEM_TYPE, id)? {
        Lookup::Found(a) => a,
        Lookup::Absent => return Ok(None),
        Lookup::NotBuilt => return Err("table_not_built"),
    };
    let mut raw = [0u8; REC];
    if !mem::bytes(at, &mut raw) {
        return Err("record_unreadable");
    }
    let r = Rec::parse(&raw).ok_or("record_short")?;
    let mut els = Vec::new();
    if r.count > 0 {
        if r.count > al::MAX_ELEMS || r.count > r.cap {
            return Err("element_count_implausible");
        }
        let p = plausible(r.elems).ok_or("element_pointer_implausible")?;
        let mut all = vec![0u8; r.count as usize * ELEM];
        if !mem::bytes(p, &mut all) {
            return Err("elements_unreadable");
        }
        els = all.chunks_exact(ELEM).map(|c| c.try_into().unwrap()).collect();
    }
    Ok(Some((at, raw, els)))
}

fn read_table(base: usize) -> Result<(usize, TableHdr), &'static str> {
    let tables = plausible(ProcMem.u64(base + METAPED_TABLES).ok_or("tables_unreadable")?).ok_or("tables_implausible")?;
    let tbl = tables + usize::from(al::ITEM_TYPE) * TABLE;
    let mut b = [0u8; TABLE];
    if !mem::bytes(tbl, &mut b) {
        return Err("table_unreadable");
    }
    Ok((tbl, TableHdr::parse(&b).ok_or("table_short")?))
}

/// Step 1, read-only. Returns what each record showed.
fn dump(base: usize) -> Vec<(u32, Seen)> {
    match read_table(base) {
        Ok((at, h)) => ev("add_items_table", &[("type", al::ITEM_TYPE.to_string()), ("at", hex64(at as u64)), ("hdr", h.decoded()), ("room_for_one", h.room_for_one().err().unwrap_or("yes").into())]),
        Err(why) => ev("add_items_table", &[("type", al::ITEM_TYPE.to_string()), ("error", why.into())]),
    }
    let mut out = Vec::new();
    for (id, label, file_rec, file_els) in al::DUMPED {
        let mut s = Seen::default();
        match read_record(base, id) {
            Ok(Some((at, raw, els))) => {
                let r = Rec::parse(&raw).unwrap();
                ev("add_items_record", &[("id", hex32(id)), ("what", label.into()), ("at", hex64(at as u64)), ("hex", al::hex(&raw)), ("file", al::hex(file_rec)), ("decoded", r.decoded())]);
                s.checks = al::check_record(&r, file_rec);
                for (i, e) in els.iter().enumerate() {
                    let d = Elem::parse(e).unwrap();
                    ev("add_items_element", &[("id", hex32(id)), ("i", i.to_string()), ("at", hex64(r.elems + (i * ELEM) as u64)), ("hex", al::hex(e)), ("decoded", d.decoded())]);
                    s.elems.push(d);
                }
                s.checks.extend(al::check_elements(&s.elems, file_els));
                for c in s.checks.iter().filter(|c| !c.ok()) {
                    ev("add_items_check", &[("id", hex32(id)), ("field", c.what.clone()), ("live", hex64(c.live)), ("file", hex64(c.file)), ("match", "no".into())]);
                }
                ev("add_items_checked", &[("id", hex32(id)), ("fields", s.checks.len().to_string()), ("all_match", if s.all_ok() { "yes" } else { "no" }.into())]);
                s.rec = Some(r);
                s.raw = Some(raw);
                s.raw_elems = els;
            }
            Ok(None) => ev("add_items_record", &[("id", hex32(id)), ("what", label.into()), ("found", "no".into())]),
            Err(why) => ev("add_items_record", &[("id", hex32(id)), ("what", label.into()), ("error", why.into())]),
        }
        out.push((id, s));
    }
    out
}

fn refuse(t: &TwinSpec, why: &str) {
    ev("add_items_refused", &[("item", hex32(t.item)), ("rig", t.rig.as_str().into()), ("donor", hex32(t.donor)), ("why", why.into())]);
}

fn fault(step: &str, f: crate::guard::Fault) {
    FAULTED.store(true, Relaxed);
    ev("add_items_fault", &[("step", step.into()), ("code", hex32(f.code)), ("at", hex64(f.address as u64)), ("data", hex64(f.data as u64)), ("feature", "off_for_the_session".into())]);
}

#[repr(C, align(16))]
struct SrcRec([u8; REC]);
#[repr(C, align(16))]
struct SrcElem([u8; ELEM]);

/// The title routines, after their bytes were checked.
struct Calls {
    lock: usize,
    enter: extern "win64" fn(usize),
    leave: extern "win64" fn(usize),
    lookup: extern "win64" fn(u32, u32) -> u64,
    reserve: extern "win64" fn(u32, u64),
    add: extern "win64" fn(u32, *const u8),
    has_var: extern "win64" fn(u32, u32, u32) -> u8,
    alloc: extern "win64" fn(u32, u64) -> u64,
    elem_copy: extern "win64" fn(u64, *const u8) -> u64,
}

fn calls(base: usize) -> Result<Calls, String> {
    for s in [&S_RESERVE, &S_ADD, &S_LOOKUP, &S_HAS_VAR, &S_ALLOC, &S_ELEM_COPY, &S_LOCK_ENTER, &S_LOCK_LEAVE] {
        if !site_ok(base, s) {
            return Err(format!("routine_bytes_differ_at_{:#x}", s.rva));
        }
    }
    // SAFETY: each routine's first 16 bytes were checked against game_scarlett_master.exe 1.0.2.1; every call is
    // guarded and passes our own buffers or game records read just before.
    unsafe {
        Ok(Calls {
            lock: base + al::RVA_ITEM_LOCK,
            enter: std::mem::transmute(base + S_LOCK_ENTER.rva),
            leave: std::mem::transmute(base + S_LOCK_LEAVE.rva),
            lookup: std::mem::transmute(base + S_LOOKUP.rva),
            reserve: std::mem::transmute(base + S_RESERVE.rva),
            add: std::mem::transmute(base + S_ADD.rva),
            has_var: std::mem::transmute(base + S_HAS_VAR.rva),
            alloc: std::mem::transmute(base + S_ALLOC.rva),
            elem_copy: std::mem::transmute(base + S_ELEM_COPY.rva),
        })
    }
}

/// A fault stops everything (feature off for the session).
enum Out {
    Done(LiveTwin),
    Refused(String),
    Fault,
}

/// Switches M7 (`86d1eaad`, Fox Custom Eyes) and M9 (`e97fe5f6`, Cat Custom Eyes) from 3-zone palette
/// tinting (`0xa7c8d8e0`, tint `0x00000000`) to direct-RGB diffuse (`0xfcef23e3`, tint `0x00ffffff`),
/// matching German Shepherd (`73a62cb1`) and Mask 4 (`b6f2da7a`) so `texture_override` renders full live
/// RGB fur zones and 256px swappable eyes cleanly without grayscale/palette scrambling.
pub(crate) fn patch_direct_diffuse_masks(base: usize) {
    const DIRECT_PALETTE: u32 = 0xfcef_23e3;
    const DIRECT_TINT: u32 = 0x00ff_ffff;
    for item in [0x86d1_eaad_u32, 0xe97f_e5f6_u32] {
        let Ok(Some((at, raw, _))) = read_record(base, item) else { continue };
        let Some(rec) = Rec::parse(&raw) else { continue };
        if rec.palette == DIRECT_PALETTE && rec.tint == DIRECT_TINT {
            continue;
        }
        let ok_p = mem::write_bytes(at + 0x1c, &DIRECT_PALETTE.to_le_bytes());
        let ok_t = mem::write_bytes(at + 0x20, &DIRECT_TINT.to_le_bytes());
        crate::log(&format!(
            "add_items: patched custom-eye mask {} to direct-RGB diffuse (0xfcef23e3) old_palette={} old_tint={} ok_p={ok_p} ok_t={ok_t}",
            hex32(item),
            hex32(rec.palette),
            hex32(rec.tint),
        ));
    }
    // Also set Cat gloves (`d33c31b3`) default tint to tan fur + black pads/claws (`[0xe9, 0x00, 0x00, 0x00]`,
    // matching Cat paws `a839d1ac`) instead of stock blue (`0x90`).
    const CAT_GLOVES: u32 = 0xd33c_31b3;
    const CAT_GLOVE_TINT: u32 = u32::from_le_bytes([0xe9, 0x00, 0x00, 0x00]);
    if let Ok(Some((at, raw, _))) = read_record(base, CAT_GLOVES) {
        if let Some(rec) = Rec::parse(&raw) {
            if rec.tint != CAT_GLOVE_TINT {
                let ok_t = mem::write_bytes(at + 0x20, &CAT_GLOVE_TINT.to_le_bytes());
                crate::log(&format!(
                    "add_items: patched Cat gloves {} default tint to tan/black old_tint={} ok_t={ok_t}",
                    hex32(CAT_GLOVES),
                    hex32(rec.tint),
                ));
            }
        }
    }
}

fn run(base: usize, m: Mode) {
    let seen = dump(base);
    let by: Vec<(u32, &Seen)> = seen.iter().map(|(i, s)| (*i, s)).collect();
    let layout = al::layout_verified(&by);
    ev("add_items_layout", &[("verified", if layout.is_ok() { "yes" } else { "no" }.into()), ("why", layout.clone().err().unwrap_or_default()), ("var_at", "+0x00".into()), ("drawable_at", "+0x08".into())]);
    if m != Mode::On {
        ev("add_items_done", &[("mode", "dump".into()), ("writes", "0".into())]);
        return;
    }
    LAYOUT_OK.store(layout.is_ok(), Relaxed);
    if layout.is_ok() {
        patch_direct_diffuse_masks(base);
    }
    let twins = TWINS.lock().map(|t| t.clone()).unwrap_or_default();
    if let Err(why) = layout {
        for t in &twins {
            refuse(t, &format!("layout_not_verified:{why}"));
        }
        return;
    }
    let c = match calls(base) {
        Ok(c) => c,
        Err(why) => {
            for t in &twins {
                refuse(t, &why);
            }
            return;
        }
    };
    let mut live = Vec::new();
    for (i, t) in twins.iter().enumerate() {
        match add_twin(base, &c, t, i) {
            Out::Done(l) => {
                live.push(l);
                if let Ok(mut g) = al::LIVE_TWINS.write() {
                    g.push(l);
                }
            }
            Out::Refused(why) => refuse(t, &why),
            Out::Fault => break,
        }
    }
    ev("add_items_done", &[("mode", "on".into()), ("twins", twins.len().to_string()), ("live", live.len().to_string())]);
}

fn add_twin(base: usize, c: &Calls, t: &TwinSpec, index: usize) -> Out {
    let ty = u32::from(al::ITEM_TYPE);
    let var = t.rig.var();
    let (at, raw) = match read_record(base, t.item) {
        Ok(Some((at, raw, _))) => (at, raw),
        Ok(None) => return Out::Refused("item_not_in_table".into()),
        Err(why) => return Out::Refused(why.into()),
    };
    let target = Rec::parse(&raw).unwrap();
    let donor_els = match read_record(base, t.donor) {
        Ok(Some((_, _, els))) => els,
        Ok(None) => return Out::Refused("donor_not_in_table".into()),
        Err(why) => return Out::Refused(why.into()),
    };
    let method = al::method_for(&target, index);
    let (src_var, want) = (if method == Method::Element { var } else { al::DEFAULT_VAR }, al::file_drawable(t.donor, t.donor_var));
    let elem = match al::build_element(&donor_els, t.donor_var, src_var, want) {
        Ok(e) => SrcElem(e),
        Err(why) => return Out::Refused(why.into()),
    };
    let drawable = Elem::parse(&elem.0).unwrap().drawable;
    match method {
        Method::Element => add_element(c, ty, t, at, &target, &elem, drawable),
        Method::ChildItem(id) => add_child(base, c, ty, t, id, &raw, &elem, drawable),
    }
}

fn has_var(c: &Calls, ty: u32, item: u32, var: u32) -> Result<bool, crate::guard::Fault> {
    crate::guard::guarded(|| (c.has_var)(ty, item, var)).map(|v| v != 0)
}

/// Method::Element: one game-allocated element, then three fields of the item's record under the item lock.
fn add_element(c: &Calls, ty: u32, t: &TwinSpec, at: usize, target: &Rec, elem: &SrcElem, drawable: u64) -> Out {
    let var = t.rig.var();
    let in_chain = match has_var(c, ty, t.item, var) {
        Ok(v) => v,
        Err(f) => {
            fault("has_var_before", f);
            return Out::Fault;
        }
    };
    if let Err(why) = al::element_write_ok(target, in_chain) {
        return Out::Refused(why.into());
    }
    let ptr = match crate::guard::guarded(|| (c.alloc)(8, ELEM as u64)) {
        Ok(p) if plausible(p).is_some() && p % 8 == 0 => p,
        Ok(p) => return Out::Refused(format!("alloc_returned_{p:#x}")),
        Err(f) => {
            fault("alloc", f);
            return Out::Fault;
        }
    };
    if let Err(f) = crate::guard::guarded(|| (c.elem_copy)(ptr, elem.0.as_ptr())) {
        fault("element_copy", f);
        return Out::Fault;
    }
    let mut copied = [0u8; ELEM];
    let e = mem::bytes(ptr as usize, &mut copied).then(|| Elem::parse(&copied)).flatten();
    if e.is_none_or(|e| e.var != var || e.drawable != drawable) {
        return Out::Refused("element_copy_readback_differs".into()); // the allocation is leaked, nothing attached
    }
    ev("add_items_plan", &[("item", hex32(t.item)), ("method", "element".into()), ("rig", t.rig.as_str().into()), ("var", hex32(var)), ("element", format!("{ptr:#x}")), ("from", format!("{:08x}:{:08x}", t.donor, t.donor_var)), ("record", hex64(at as u64)), ("before", target.decoded())]);
    // the write, under the item lock: pointer, cap, then count (aligned stores; the record vector is the title's heap)
    if let Err(f) = crate::guard::guarded(|| (c.enter)(c.lock)) {
        fault("lock_enter", f);
        return Out::Fault;
    }
    let mut now_raw = [0u8; REC];
    let still = mem::bytes(at, &mut now_raw) && Rec::parse(&now_raw) == Some(*target);
    let w = if still {
        // SAFETY: `at` is the live record read just before (8-aligned vector slot, read-write heap); guarded.
        crate::guard::guarded(|| unsafe {
            std::ptr::write_volatile((at + 0x10) as *mut u64, ptr);
            std::ptr::write_volatile((at + 0x08) as *mut u32, 1);
            std::ptr::write_volatile((at + 0x0c) as *mut u32, 1);
        })
    } else {
        Ok(())
    };
    let left = crate::guard::guarded(|| (c.leave)(c.lock));
    if let Err(f) = w {
        fault("record_write", f);
        return Out::Fault;
    }
    if let Err(f) = left {
        fault("lock_leave", f);
        return Out::Fault;
    }
    if !still {
        return Out::Refused("record_changed_before_write".into());
    }
    DETACH_PTR.store(ptr, Release);
    let _ = DETACH_REC.compare_exchange(0, at, AcqRel, Acquire);
    // readback
    let mut back = [0u8; REC];
    if !mem::bytes(at, &mut back) {
        return Out::Refused("record_unreadable_after_write".into());
    }
    let r = Rec::parse(&back).unwrap();
    let var_ok = match has_var(c, ty, t.item, var) {
        Ok(v) => v,
        Err(f) => {
            fault("has_var_after", f);
            return Out::Fault;
        }
    };
    let default_ok = has_var(c, ty, t.item, al::DEFAULT_VAR).unwrap_or(false);
    let hat_ok = has_var(c, ty, t.item, al::HAT_VAR).unwrap_or(false);
    ev("add_items_readback", &[("item", hex32(t.item)), ("hex", al::hex(&back)), ("decoded", r.decoded()), ("element", e.map_or("-".into(), |e| e.decoded())), ("has_rig_var", var_ok.to_string()), ("default_via_parent", default_ok.to_string()), ("hat_via_parent", hat_ok.to_string())]);
    if let Err(why) = al::verify_element_write(&r, e.as_ref(), var, drawable, ptr) {
        return Out::Refused(format!("readback:{why}"));
    }
    if !var_ok || !default_ok {
        return Out::Refused("variation_check_says_no".into());
    }
    ev("add_items_added", &[("item", hex32(t.item)), ("method", "element".into()), ("rig", t.rig.as_str().into()), ("var", hex32(var)), ("drawable", hex64(drawable))]);
    Out::Done(LiveTwin { item: t.item, rig: t.rig, method: Method::Element })
}

/// Method::ChildItem: Reserve + Add of a hidden child record (only with free room, never a resize).
#[allow(clippy::too_many_arguments)]
fn add_child(base: usize, c: &Calls, ty: u32, t: &TwinSpec, id: u32, target_raw: &[u8; REC], elem: &SrcElem, drawable: u64) -> Out {
    let src = match al::build_child_record(target_raw, id, elem.0.as_ptr() as u64) {
        Ok(r) => SrcRec(r),
        Err(why) => return Out::Refused(why.into()),
    };
    if let Err(f) = crate::guard::guarded(|| (c.enter)(c.lock)) {
        fault("lock_enter", f);
        return Out::Fault;
    }
    let pre = (|| -> Result<(TableHdr, IdState), &'static str> {
        let (_, h) = read_table(base)?;
        let st = match read_record(base, id)? {
            None => IdState::Free,
            Some((_, raw, els)) => {
                let r = Rec::parse(&raw).unwrap();
                let e = els.first().and_then(|e| Elem::parse(e));
                al::id_state(Some((&r, e.as_ref())), id, t.item, drawable)
            }
        };
        Ok((h, st))
    })();
    if let Err(f) = crate::guard::guarded(|| (c.leave)(c.lock)) {
        fault("lock_leave", f);
        return Out::Fault;
    }
    let (hdr, st) = match pre {
        Ok(x) => x,
        Err(why) => return Out::Refused(why.into()),
    };
    let done = LiveTwin { item: t.item, rig: t.rig, method: Method::ChildItem(id) };
    match st {
        IdState::Ours => {
            ev("add_items_added", &[("item", hex32(t.item)), ("method", "child".into()), ("id", hex32(id)), ("how", "already_in_table_this_session".into())]);
            return Out::Done(done);
        }
        IdState::Foreign => return Out::Refused(format!("id_{id:08x}_taken")),
        IdState::Free => {}
    }
    if let Err(why) = hdr.room_for_one() {
        return Out::Refused(why.into());
    }
    match crate::guard::guarded(|| (c.lookup)(ty, id)) {
        Ok(0) => {}
        Ok(p) => return Out::Refused(format!("game_lookup_found_{id:08x}_at_{p:#x}")),
        Err(f) => {
            fault("lookup", f);
            return Out::Fault;
        }
    }
    ev("add_items_plan", &[("item", hex32(t.item)), ("method", "child".into()), ("id", hex32(id)), ("source", al::hex(&src.0)), ("hdr", hdr.decoded())]);
    if let Err(f) = crate::guard::guarded(|| (c.reserve)(ty, 1)) {
        fault("reserve", f);
        return Out::Fault;
    }
    match read_table(base) {
        Ok((_, h)) if h.cap == hdr.cap && h.records == hdr.records => {}
        Ok((_, h)) => {
            ev("add_items_warn", &[("what", "table_changed_at_reserve".into()), ("before", hdr.decoded()), ("after", h.decoded())]);
            return Out::Refused("table_changed_at_reserve".into());
        }
        Err(why) => return Out::Refused(why.into()),
    }
    if let Err(f) = crate::guard::guarded(|| (c.add)(ty, src.0.as_ptr())) {
        fault("add", f);
        return Out::Fault;
    }
    let (raw, els) = match read_record(base, id) {
        Ok(Some((_, raw, els))) => (raw, els),
        Ok(None) => return Out::Refused("not_found_after_add".into()),
        Err(why) => return Out::Refused(why.into()),
    };
    let r = Rec::parse(&raw).unwrap();
    let e = els.first().and_then(|e| Elem::parse(e));
    let var_ok = match has_var(c, ty, id, al::DEFAULT_VAR) {
        Ok(v) => v,
        Err(f) => {
            fault("has_var", f);
            return Out::Fault;
        }
    };
    ev("add_items_readback", &[("item", hex32(t.item)), ("id", hex32(id)), ("hex", al::hex(&raw)), ("decoded", r.decoded()), ("element", e.map_or("-".into(), |e| e.decoded())), ("has_default_var", var_ok.to_string()), ("table", read_table(base).map(|(_, h)| h.decoded()).unwrap_or_default())]);
    if let Err(why) = al::verify_child(&r, e.as_ref(), &src.0, drawable) {
        return Out::Refused(format!("readback:{why}"));
    }
    if !var_ok {
        return Out::Refused("variation_check_says_no".into());
    }
    if let Some(ft) = crate::probe_logic::FIT_TABLE.get() {
        ft.set_answer(id, true);
    }
    ev("add_items_added", &[("item", hex32(t.item)), ("method", "child".into()), ("id", hex32(id)), ("rig", t.rig.as_str().into()), ("drawable", hex64(drawable))]);
    Out::Done(done)
}

/// Wear on the real player is allowed; logged once (a save may not keep an added variation or id: UNKNOWN).
fn warn_if_on_player(base: usize, now: u64) {
    if WARNED.load(Relaxed) || now % WARN_EVERY_MS >= TICK_MS {
        return;
    }
    let pr = read_player(&ProcMem, base);
    let Some(meta) = pr.meta else { return };
    let Ok((w, _)) = read_worn(&ProcMem, meta) else { return };
    let live = al::LIVE_TWINS.read().map(|l| l.clone()).unwrap_or_default();
    let body = player_body().and_then(al::Rig::of_body);
    let hit = w.iter().find(|s| al::is_added(s.item) || al::is_colourway(s.item) || al::is_skin_child(s.item) || live.iter().any(|t| t.item == s.item && Some(t.rig) == body));
    if let Some(s) = hit {
        WARNED.store(true, Relaxed);
        ev("add_items_warn", &[("what", "worn_by_the_player".into()), ("item", hex32(s.item)), ("note", "live_only_saves_may_not_keep_it".into())]);
    }
}

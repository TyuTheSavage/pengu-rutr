//! Items the title drops from the preview copy: an applied look's preview item missing from the copy's worn list after
//! two separate previews (`probe_logic::Takeover::take_dropped`). Kept in `villain-wear-dropped.tsv` beside the DLL
//! (`item<TAB>dropped` lines, appended), read once at start. The menu hides them through `dropped_items`.

use std::sync::Mutex;

const FILE: &str = "villain-wear-dropped.tsv";
const MAX_BYTES: u64 = 1024 * 1024;

/// (item, body): body 0 = every body (older file lines), 1 male, 2 female (`probe_logic::body_byte`).
/// `auto_hide = on` (default off): without it nothing is recorded, written or hidden.
pub static AUTO_HIDE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

static DROPPED: Mutex<Vec<(u32, u8)>> = Mutex::new(Vec::new());
/// Fur items the title did not show on a body (this run only): the menu marks their cards, never hides them.
static UNSHOWN: Mutex<Vec<(u32, u8)>> = Mutex::new(Vec::new());

/// The entries of a dropped file's text (`item<TAB>dropped[<TAB>body]`, hex ids; `#` lines and others skipped).
fn parse(text: &str) -> Vec<(u32, u8)> {
    let mut out = Vec::new();
    for line in text.lines() {
        let mut f = line.split('\t');
        let (Some(id), Some(what)) = (f.next(), f.next()) else { continue };
        if what.trim() != "dropped" {
            continue;
        }
        let body = f.next().and_then(|b| b.trim().parse::<u8>().ok()).filter(|b| *b <= 2).unwrap_or(0);
        if let Ok(id) = u32::from_str_radix(id.trim().trim_start_matches("0x"), 16) {
            if id != 0 && !cac_core::addon::is_protected_item(id) && !out.contains(&(id, body)) {
                out.push((id, body));
            }
        }
    }
    out
}

/// The items of `list` that count on `body` (the entry's own body, or 0 = all).
fn for_body(list: &[(u32, u8)], body: u8) -> Vec<u32> {
    let mut v: Vec<u32> = list.iter().filter(|(_, b)| *b == 0 || *b == body).map(|(i, _)| *i).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// Start-up: the file beside the DLL (missing = none dropped yet).
pub(crate) fn load() {
    let ids = match crate::read_beside(FILE, MAX_BYTES) {
        None => Vec::new(),
        Some(Ok(t)) => parse(&t),
        Some(Err(e)) => {
            crate::log(&format!("{FILE}: not read ({e}); no items hidden as dropped"));
            Vec::new()
        }
    };
    if !ids.is_empty() {
        crate::log(&format!("{FILE}: {} items dropped by the title earlier", ids.len()));
    }
    if let Ok(mut d) = DROPPED.lock() {
        *d = ids;
    }
}

/// A newly dropped item on a body: remembered and appended to the file (once per body).
pub(crate) fn record(item: u32, body: u8) {
    if !AUTO_HIDE.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let Ok(mut d) = DROPPED.lock() else { return };
    if item == 0 || cac_core::addon::is_protected_item(item) || d.contains(&(item, body)) || d.contains(&(item, 0)) {
        return;
    }
    d.push((item, body));
    crate::append_beside(FILE, &[format!("{item:08x}\tdropped\t{body}")]);
}

/// A fur item the title did not show on a body (not persisted, never hides the card).
pub(crate) fn note_unshown(item: u32, body: u8) {
    if let Ok(mut u) = UNSHOWN.lock() {
        if item != 0 && !u.contains(&(item, body)) && u.len() < 512 {
            u.push((item, body));
        }
    }
}

/// Every item known dropped on the edited body (read-only copy, for the menu to hide).
#[allow(dead_code)] // the menu calls it (UI side)
pub fn dropped_items() -> Vec<u32> {
    if !AUTO_HIDE.load(std::sync::atomic::Ordering::Relaxed) {
        return Vec::new();
    }
    let body = crate::probe_logic::body_byte();
    DROPPED.lock().map(|d| for_body(&d, body)).unwrap_or_default()
}

/// Fur items not shown on the edited body: their cards get a "won't show on this body" note.
pub fn unshown_items() -> Vec<u32> {
    let body = crate::probe_logic::body_byte();
    UNSHOWN.lock().map(|u| for_body(&u, body)).unwrap_or_default()
}

//! ABI v1.6 `pause_menu`: whose row of the title's pause menu a UI node is. PengVIn's menu
//! code reports its own rows (the PengVIn and Exit Game rows it adds, and the Store row it
//! hides) while the pause page is up; mods claim other rows until the page closes.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};

use pengvin_mod::pause::{PAUSE_ROW_HOST, PAUSE_ROW_OTHER, PAUSE_ROW_THIS, PAUSE_ROW_TITLE, PauseMenuApi};

/// The PengVIn row, the Exit Game row and the Store row; 0 for none.
static HOST_ROWS: [AtomicUsize; 3] = [AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0)];
static PAGE_OPEN: AtomicBool = AtomicBool::new(false);
/// Claimed row -> the claiming mod.
static CLAIMS: LazyLock<Mutex<HashMap<usize, usize>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

fn claims() -> std::sync::MutexGuard<'static, HashMap<usize, usize>> {
    CLAIMS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The pause page attached: a new page, so no claims carry over.
pub fn page_attached() {
    let mut claims = claims();
    claims.clear();
    PAGE_OPEN.store(true, Ordering::Release);
}

/// PengVIn's rows on the page now; 0 for a row it does not have (yet).
pub fn set_host_rows(pengvin: usize, exit: usize, store: usize) {
    for (slot, node) in HOST_ROWS.iter().zip([pengvin, exit, store]) {
        slot.store(node, Ordering::Release);
    }
}

/// The pause page closed: its rows and every claim on them are gone.
pub fn page_detached() {
    let mut claims = claims();
    PAGE_OPEN.store(false, Ordering::Release);
    set_host_rows(0, 0, 0);
    claims.clear();
}

/// The rows reported now: PengVIn, Exit Game, Store; and whether the page is up.
pub fn reported() -> ([usize; 3], bool) {
    (HOST_ROWS.each_ref().map(|slot| slot.load(Ordering::Acquire)), PAGE_OPEN.load(Ordering::Acquire))
}

/// Drops every claim of `owner` (a mod that closed).
pub(super) fn release_owner(owner: usize) {
    claims().retain(|_, claimant| *claimant != owner);
}

fn is_host_row(row: usize) -> bool {
    HOST_ROWS.iter().any(|slot| slot.load(Ordering::Acquire) == row)
}

/// `PAUSE_ROW_*` of `row` as `owner` sees it.
pub(super) fn row_owner(owner: usize, row: usize) -> u32 {
    if row == 0 || !PAGE_OPEN.load(Ordering::Acquire) {
        return PAUSE_ROW_TITLE;
    }
    if is_host_row(row) {
        return PAUSE_ROW_HOST;
    }
    match claims().get(&row) {
        Some(&claimant) if claimant == owner => PAUSE_ROW_THIS,
        Some(_) => PAUSE_ROW_OTHER,
        None => PAUSE_ROW_TITLE,
    }
}

/// Claims `row` for `owner` until the page closes; false for no row, no open page, PengVIn's
/// rows or another mod's claim.
pub(super) fn claim_row(owner: usize, row: usize) -> bool {
    if row == 0 || owner == 0 {
        return false;
    }
    let mut claims = claims();
    if !PAGE_OPEN.load(Ordering::Acquire) || is_host_row(row) {
        return false;
    }
    *claims.entry(row).or_insert(owner) == owner
}

/// # Safety
/// `ctx` must be the mod's pinned context address, live for every copy of the table.
pub(super) unsafe fn api(ctx: usize) -> PauseMenuApi {
    PauseMenuApi { ctx, row_owner: row_owner_ffi, claim_row: claim_row_ffi }
}

unsafe extern "C" fn row_owner_ffi(ctx: usize, row: usize) -> u32 {
    row_owner(ctx, row)
}

unsafe extern "C" fn claim_row_ffi(ctx: usize, row: usize) -> bool {
    // SAFETY: the host passes the mod's pinned `ModContext` as `ctx`; a closed mod's is retired.
    (unsafe { super::mod_ctx(ctx) }).is_some() && claim_row(ctx, row)
}

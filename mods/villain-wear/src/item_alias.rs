//! NPC style kits answered as their template item in the title's item natives (part of `npc_items`, item_tables.rs).
//! The title's scripts ask ITEMDATABASE, INVENTORY and UNLOCK natives about an item by its key in the first argument;
//! for an NPC kit they would get "no such item" and refuse it (shop, wardrobe, inventory checks, unlocks). Each of
//! those handlers runs inside a stub that, when the low half of argument 0 is an NPC kit with a template, puts the
//! template's key there for the call and the kit's back after it (method after ExtendedShops b8a3078
//! `shop/native_aliases.cpp` `call_as`, GPL-3.0; own implementation). An inventory id or pointer in argument 0
//! matching a kit key by chance is as unlikely as in ExtendedShops (one in about four million per call).
//!
//! Before a handler is hooked: its embedded hash must match (VISE's `cmp [rcx+10h],0; js` stub, as native_trace.rs)
//! and its first bytes must decode as whole, position-independent instructions. All hooks go in at once, or none.
//! Nothing is swapped until the templates are known (`set_pairs`, once per session).

use std::sync::atomic::{AtomicU64, Ordering::*};
use std::sync::OnceLock;

use crate::item_alias_sites::SITES;
use crate::item_tables_logic::Pair;
use crate::native_trace_logic as nt;

/// NPC kit -> template, sorted by kit key.
static MAP: OnceLock<Vec<Pair>> = OnceLock::new();
static SWAPS: AtomicU64 = AtomicU64::new(0);
/// The first calls answered for a template are logged (site tag, kit).
static LOGGED: [AtomicU64; 20] = [const { AtomicU64::new(0) }; 20];
const NO_SWAP: u64 = u64::MAX;

/// The templates (sorted by key), once per session.
pub fn set_pairs(pairs: &[Pair]) {
    let mut v = pairs.to_vec();
    v.sort_by_key(|p| p.key);
    v.dedup_by_key(|p| p.key);
    let _ = MAP.set(v);
}

pub fn swaps() -> u64 {
    SWAPS.load(Relaxed)
}

/// The template for `arg0`'s low half, if it is an NPC kit.
fn template_of(map: &[Pair], arg0: u64) -> Option<u32> {
    let key = arg0 as u32;
    map.binary_search_by_key(&key, |p| p.key).ok().map(|i| map[i].tmpl)
}

/// Argument 0 with its low half set to `key`.
fn with_low(arg0: u64, key: u32) -> u64 {
    (arg0 & !0xFFFF_FFFF) | u64::from(key)
}

/// Before the handler (title thread). The context is VISE's native call context: args at +0, arg count at +0x10;
/// the handler reads both right after, so they are valid here. Never panics.
unsafe extern "win64" fn swap(ctx: usize, tag: u64) -> u64 {
    let Some(map) = MAP.get() else { return NO_SWAP };
    if ctx == 0 {
        return NO_SWAP;
    }
    let args = unsafe { *(ctx as *const *mut u64) };
    let count = unsafe { *((ctx + 0x10) as *const i32) };
    if args.is_null() || count < 1 {
        return NO_SWAP;
    }
    let a0 = unsafe { *args };
    let Some(tmpl) = template_of(map, a0) else { return NO_SWAP };
    unsafe { *args = with_low(a0, tmpl) };
    let n = SWAPS.fetch_add(1, Relaxed) as usize;
    if let Some(slot) = LOGGED.get(n) {
        slot.store((tag << 32) | (a0 & 0xFFFF_FFFF), Relaxed);
    }
    a0
}

/// After the handler: the kit's key back in argument 0.
unsafe extern "win64" fn restore(ctx: usize, saved: u64) {
    if saved == NO_SWAP || ctx == 0 {
        return;
    }
    let args = unsafe { *(ctx as *const *mut u64) };
    if !args.is_null() {
        unsafe { *args = saved };
    }
}

/// The first answered calls, for the log (off the title thread).
pub fn take_log() -> Vec<String> {
    LOGGED
        .iter()
        .filter_map(|s| {
            let v = s.swap(0, Relaxed);
            (v != 0).then(|| format!("{} asked about NPC kit {:08x}", SITES.get((v >> 32) as usize).map_or("?", |s| s.0), v as u32))
        })
        .collect()
}

fn image_size(base: usize) -> usize {
    let pe = crate::mem::u32(base + 0x3c).unwrap_or(0) as usize;
    crate::mem::u32(base + pe + 0x50).unwrap_or(0) as usize
}

/// Checks every handler and hooks those that pass, all at once. Returns (hooked, skipped).
pub fn install(base: usize) -> Result<(usize, usize), String> {
    let size = image_size(base);
    if size == 0 {
        return Err("title image size unreadable".into());
    }
    let mut patches = Vec::new();
    let mut skipped = 0;
    for (i, (name, hash, rva)) in SITES.iter().enumerate() {
        let at = base + *rva as usize;
        let mut code = [0u8; 80];
        let ok = (*rva as usize) < size
            && crate::mem::bytes(at, &mut code)
            && nt::js_target(&code, at as u64).is_some_and(|t| {
                let mut block = [0u8; 24];
                (t as usize) >= base && (t as usize) < base + size && crate::mem::bytes(t as usize, &mut block) && nt::block_has_hash(&block, *hash)
            })
            && !crate::hook::is_our_code(at);
        let Some(n) = ok.then(|| nt::prologue_len(&code)).flatten() else {
            skipped += 1;
            crate::log(&format!("npc items: {name} left alone (handler does not match this build)"));
            continue;
        };
        match crate::hook::hook_entry_around(at, &code[..n], swap, restore, i as u64, "npc items: item native") {
            Ok(p) => patches.push(p),
            Err(e) => {
                skipped += 1;
                crate::log(&format!("npc items: {name} left alone: {e}"));
            }
        }
    }
    if patches.is_empty() {
        return Err("no item native passed the checks".into());
    }
    let n = patches.len();
    crate::hook::write_live(&patches).map_err(|e| e.reason)?;
    Ok((n, skipped))
}

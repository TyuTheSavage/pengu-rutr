//! NPC kits as items, title side (pure part and method: item_tables_logic.rs). `npc_items = on` in
//! villain-wear-render.txt turns it on; off by default until checked in the title.
//!
//! When: on the title's own thread, inside its item definitions lookup (an entry hook on 0xB1ED80), once per
//! session. Either the definitions count has held for `STEADY_MS`, or the title asks for an NPC kit before that (a
//! saved game being read: ExtendedShops lost bought styles to that race, so the lookup itself extends the tables
//! before it runs). No waiting thread: nothing can give up before the tables are there (ExtendedShops PR 297).
//!
//! Which: every catalog kit from the ExtendedShops NPC list without an item definition, with a template picked
//! against the live table. A table that has the key already (this mod reloaded, or another mod added it) keeps its
//! entry: only missing keys are added (ExtendedShops PR 306 told "already extended" apart by a sample key).
//!
//! Memory: the new arrays are never freed, the title keeps reading them; the title's old arrays are left alone too.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Mutex, OnceLock};

use crate::hook::{self, Regs};
use crate::item_tables_logic::{self as l, Pair, Table};

static BASE: AtomicUsize = AtomicUsize::new(0);
/// The definitions were extended (or cannot be): the hook returns at once.
static DONE: AtomicBool = AtomicBool::new(false);
static NPC_KEYS: OnceLock<std::collections::HashSet<u32>> = OnceLock::new();
static CLOCK: OnceLock<std::time::Instant> = OnceLock::new();
/// Last steadiness check (ms): the lookup runs very often, the table is read at most every `CHECK_MS`.
static LAST_CHECK: AtomicU64 = AtomicU64::new(0);
const CHECK_MS: u64 = 50;

#[derive(Default)]
struct State {
    last: (u16, u64),
    pairs: Option<Vec<Pair>>,
    done: [bool; 4],
}
static STATE: Mutex<Option<State>> = Mutex::new(None);

fn now_ms() -> u64 {
    CLOCK.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

fn read<const N: usize>(at: usize) -> Option<[u8; N]> {
    let mut b = [0u8; N];
    crate::mem::bytes(at, &mut b).then_some(b)
}

fn read_usize(at: usize) -> Option<usize> {
    read::<8>(at).map(|b| u64::from_le_bytes(b) as usize)
}

/// The table's object, array and count, if readable.
fn place(base: usize, t: &Table) -> Option<(usize, usize, u16)> {
    let db = read_usize(base + t.global_rva).filter(|p| *p != 0)?;
    let arr = read_usize(db + t.ptr_off).filter(|p| *p != 0)?;
    let n = read::<2>(db + t.count_off).map(u16::from_le_bytes)?;
    Some((db, arr, n))
}

fn snapshot(arr: usize, n: u16, stride: usize) -> Option<Vec<u8>> {
    let mut v = vec![0u8; n as usize * stride];
    crate::mem::bytes(arr, &mut v).then_some(v)
}

/// Places the lookup hook when the build matches. Errors are logged, never fatal.
pub fn install(base: usize) {
    for t in [&l::TABLES[0], &l::TABLES[DEFS_T]] {
        if read::<7>(base + t.check_rva) != Some(t.check) {
            crate::log(&format!("npc items: {} is not where this build has it, left off", t.name));
            return;
        }
    }
    BASE.store(base, Relaxed);
    let patch = match hook::hook_entry(base + l::RVA_DEF_LOOKUP, &l::DEF_LOOKUP_PROLOGUE, lookup_entered, "npc items: item lookup") {
        Ok(p) => p,
        Err(e) => return crate::log(&format!("npc items: hook not placed: {e}")),
    };
    match hook::write_live(&[patch]) {
        Ok(_) => crate::log("npc items: item lookup hook placed, the tables are extended once the title has them"),
        Err(e) => return crate::log(&format!("npc items: hook not placed: {}", e.reason)),
    }
    match crate::item_alias::install(base) {
        Ok((n, skipped)) => crate::log(&format!("npc items: {n} item natives answer an NPC kit as its template ({skipped} left alone)")),
        Err(e) => crate::log(&format!("npc items: item natives not hooked: {e}")),
    }
}

/// Script thread: writes the first item native calls answered for a template.
pub fn tick() {
    if BASE.load(Relaxed) == 0 {
        return;
    }
    for line in crate::item_alias::take_log() {
        crate::log(&format!("npc items: {line} (answered as its template; {} so far)", crate::item_alias::swaps()));
    }
}

const DEFS_T: usize = l::DEFS;

unsafe extern "win64" fn lookup_entered(regs: *mut Regs) {
    if DONE.load(Acquire) {
        return;
    }
    let key = unsafe { (*regs).rdx } as u32;
    let now = now_ms();
    let npc_asked = NPC_KEYS.get().is_some_and(|k| k.contains(&key));
    if !npc_asked && now.saturating_sub(LAST_CHECK.load(Relaxed)) < CHECK_MS {
        return;
    }
    LAST_CHECK.store(now, Relaxed);
    // never wait on a title thread: another lookup is extending
    let Ok(mut g) = STATE.try_lock() else { return };
    let st = g.get_or_insert_with(State::default);
    let base = BASE.load(Relaxed);
    let Some((_, _, n)) = place(base, &l::TABLES[DEFS_T]) else { return };
    let Some(cat) = crate::catalog() else { return };
    let npc = NPC_KEYS.get_or_init(|| {
        cat.iter_ids().filter(|id| cat.get(*id).is_some_and(|i| i.sources.has(cac_core::Sources::EXTENDEDSHOPS))).collect()
    });
    let asked = npc.contains(&key) && n > l::DEFS_FILLED;
    let steady = l::steady(&mut st.last, n, now);
    if !steady && !asked {
        return;
    }
    if !steady {
        crate::log(&format!("npc items: the title asked for NPC kit {key:08x} before the tables were steady (a saved game being read?): extending now"));
    }
    if crate::guard::guarded(|| extend_all(base, st, cat, npc)).is_err() {
        crate::log("npc items: a fault while extending, left off for this session");
        DONE.store(true, Release);
        return;
    }
    if st.done[DEFS_T] {
        DONE.store(true, Release);
    }
}

fn extend_all(base: usize, st: &mut State, cat: &cac_core::Catalog, npc: &std::collections::HashSet<u32>) {
    if st.pairs.is_none() {
        let Some((_, arr, n)) = place(base, &l::TABLES[DEFS_T]) else { return };
        let stride = l::TABLES[DEFS_T].stride;
        let Some(defs) = snapshot(arr, n, stride) else { return };
        if !l::sorted(&defs, stride) {
            crate::log("npc items: the item definitions are not sorted by key (layout differs), left off");
            st.done = [true; 4];
            return;
        }
        let row = |id: u32| cat.get(id).map(|i| (id, i.category.clone(), i.gender));
        // styles only, as ExtendedShops (hair, facial hair, makeup, nails, tattoos, piercings): an NPC garment as a
        // copy of one template's entry drew with that template's print (owner 12-16: one pattern on dozens of items).
        // NPC clothes are dressed through collections, which need no item entry.
        let wanted: Vec<_> = npc.iter().filter_map(|id| row(*id)).filter(|(_, c, _)| l::style_category(c)).collect();
        let cands: Vec<_> = cat.iter_ids().filter(|id| !npc.contains(id)).filter_map(row).collect();
        let pairs = l::pick_templates(&wanted, &cands, &|k| l::find(&defs, stride, k).is_some());
        let missing = wanted.iter().filter(|(k, _, _)| l::find(&defs, stride, *k).is_none()).count();
        crate::log(&format!("npc items: {} NPC kits, {missing} without an item entry, {} with a template", wanted.len(), pairs.len()));
        crate::item_alias::set_pairs(&pairs);
        st.pairs = Some(pairs);
    }
    let pairs = st.pairs.clone().unwrap_or_default();
    for (k, t) in l::TABLES.iter().enumerate() {
        if st.done[k] {
            continue;
        }
        st.done[k] = true;
        let Some((db, arr, n)) = place(base, t) else {
            crate::log(&format!("npc items: {}: not readable", t.name));
            continue;
        };
        let Some(old) = snapshot(arr, n, t.stride) else { continue };
        if !l::sorted(&old, t.stride) {
            crate::log(&format!("npc items: {}: not sorted by key, left alone", t.name));
            continue;
        }
        let (new, added, no_template) = l::extended(&old, t.stride, &pairs);
        let Some(new) = new else {
            crate::log(&format!("npc items: {}: {n} entries, nothing missing ({no_template} templates not here)", t.name));
            continue;
        };
        let total = new.len() / t.stride;
        if total > u16::MAX as usize {
            crate::log(&format!("npc items: {}: would be {total} entries, more than it can count", t.name));
            continue;
        }
        let Ok(layout) = std::alloc::Layout::from_size_align(new.len(), 64) else { continue };
        // never freed: the title keeps reading it
        let mem = unsafe { std::alloc::alloc(layout) };
        if mem.is_null() {
            continue;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(new.as_ptr(), mem, new.len());
            // pointer first, then the larger count: a reader in between sees the old count on the new array
            std::ptr::write_volatile((db + t.ptr_off) as *mut usize, mem as usize);
            std::sync::atomic::fence(SeqCst);
            std::ptr::write_volatile((db + t.count_off) as *mut u16, total as u16);
        }
        crate::log(&format!("npc items: {}: {n} -> {total} entries ({added} NPC kits, {no_template} templates not here)", t.name));
    }
}

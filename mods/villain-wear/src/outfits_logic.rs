//! The Outfits category's shared table and the look reader's rules, game-free (host-tested in dll/probe-pure).
//! findings/CR-outfits.md; the live side is dll/src/outfits.rs.
//!
//! `OUTFITS` holds the edited body's outfits (`cac_core::outfits::Table`): written by the script thread
//! (`outfits::tick`), read by the menu (cards) and by the takeover (`outfit_pairs`, when an outfit is previewed or
//! kept). `Reader` walks the model's looks the way the protagonist-swap mod counts them (Sweet-Victory,
//! GPL-3.0-or-later; wears.rs `take` and `look_pieces`, re-derived, no code copied): look 0, 1, ... while the look key
//! is filed under the model's own hash and is not look 0 again, each look's pieces read through the title's composer.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::*};
use std::sync::Mutex;

use cac_core::outfits::{look_belongs, look_id, Entry, Source, Status, Table, MAX_LOOKS, MAX_PIECES};

/// The edited body's outfits.
pub static OUTFITS: Mutex<Table> = Mutex::new(Table::new());
/// Bumped on every change of `OUTFITS` (the menu rebuilds its cards only then).
pub static OUTFITS_VERSION: AtomicU32 = AtomicU32::new(0);
/// Number of `Source::Look` entries in the latest ready `OUTFITS` table (0 while reading/unavailable).
static LOOK_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Replaces the table (script thread).
pub fn publish(t: Table) {
    if let Ok(mut o) = OUTFITS.lock() {
        if *o != t {
            let n = if t.status == Status::Ready {
                t.entries.iter().filter(|e| matches!(e.source, Source::Look { .. })).count()
            } else {
                0
            };
            LOOK_COUNT.store(n, Release);
            *o = t;
            OUTFITS_VERSION.fetch_add(1, AcqRel);
        }
    }
}

/// Zero-alloc count of `Source::Look` outfits in the current ready table (0 while reading).
pub fn look_count() -> usize {
    LOOK_COUNT.load(Acquire)
}

/// The last answer of `worn_cached`: (table version, base, worn outfit ids, worn look index).
type WornMemo = Option<(u32, Vec<u32>, Vec<u32>, Option<usize>)>;
static WORN_MEMO: Mutex<WornMemo> = Mutex::new(None);

/// The outfits worn over `base` (`worn_outfits`) and the worn `Source::Look` index (ready table only), worked out
/// again only when the table version or the base changes (12-13 perf: was a full table scan, and a table clone, on
/// every UI tick and every drawn frame).
pub fn worn_cached(base: &[u32]) -> (Vec<u32>, Option<usize>) {
    let v = OUTFITS_VERSION.load(Acquire);
    if let Ok(m) = WORN_MEMO.lock() {
        if let Some((mv, mb, w, i)) = m.as_ref() {
            if *mv == v && mb.as_slice() == base {
                return (w.clone(), *i);
            }
        }
    }
    let Ok(g) = OUTFITS.lock() else { return (Vec::new(), None) };
    // the version under the lock: a publish between the load above and here is not remembered under the old one
    let v = OUTFITS_VERSION.load(Acquire);
    let worn = worn_outfits(&g, base);
    let idx = (g.status == Status::Ready)
        .then(|| {
            g.entries.iter().find_map(|e| match e.source {
                Source::Look { index, .. } if worn.contains(&e.id) => Some(usize::from(index)),
                _ => None,
            })
        })
        .flatten();
    drop(g);
    if let Ok(mut m) = WORN_MEMO.lock() {
        *m = Some((v, base.to_vec(), worn.clone(), idx));
    }
    (worn, idx)
}

/// The currently worn `Source::Look` index for `base` when the table is ready (memoized, `worn_cached`).
pub fn worn_look_index(base: &[u32]) -> Option<usize> {
    worn_cached(base).1
}

/// Whether `id` exists in the current ready `OUTFITS` table (zero-clone).
pub fn has_ready_outfit(id: u32) -> bool {
    OUTFITS.lock().ok().is_some_and(|g| g.status == Status::Ready && g.get(id).is_some())
}

/// A lead who wears another character through Protagonist Swap (owner 12-13: "treat Protagonist Swap's original outfits
/// as first-class complete outfits"): the Outfits category then holds that character's own looks, and a Wear of one
/// of them exactly picks the look in Protagonist Swap (`pswap::settings::set_look`) instead of putting its pieces on.
/// `lead` 0 Lucia, 1 Jason; `key` the character's model (the table's model); `name` for the cards.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SwapOf {
    pub lead: usize,
    pub key: u64,
    pub name: &'static str,
}

/// The character whose looks the table holds now (script thread writes, Wear reads); None: the edited body's own.
pub static SWAP: Mutex<Option<SwapOf>> = Mutex::new(None);

pub fn swap() -> Option<SwapOf> {
    SWAP.lock().ok().and_then(|s| *s)
}

pub fn set_swap(s: Option<SwapOf>) {
    if let Ok(mut g) = SWAP.lock() {
        *g = s;
    }
}

/// The cards' names for a character's looks: "Mandy outfit 3" (Protagonist Swap's look number, as its F5 Outfit row
/// and `protagonist-swap.ini` count them).
pub fn swap_titles(entries: &mut [Entry], name: &str) {
    for e in entries {
        if let Source::Look { index, .. } = e.source {
            e.name = Some(format!("{name} outfit {index}"));
        }
    }
}

/// The Protagonist Swap look a Wear of `base` is: the card last picked (`pick`, an Outfits card id) is one of the swap
/// table's looks and every piece of it is still in the base. Pieces the takeover keeps beside it (hair, tattoos) do
/// not matter: Protagonist Swap dresses the look whole. A piece of the look taken off, or another card picked since
/// (an added piece), makes it a custom combination: None. Only for a ready table of `swap`'s character.
pub fn swap_pick(t: &Table, swap: Option<SwapOf>, base: &[u32], pick: Option<u32>) -> Option<(SwapOf, u16)> {
    let s = swap.filter(|s| s.key == t.model && t.status == Status::Ready)?;
    let e = t.entries.iter().find(|e| Some(e.id) == pick)?;
    let Source::Look { index, .. } = e.source else { return None };
    let items = e.items();
    (!items.is_empty() && items.iter().all(|i| base.contains(i))).then_some((s, index))
}

/// The outfits whose every piece is in `base` (the kept look), only those with the most pieces: the cards to show as
/// worn. Empty base or no match: none. A look that is a subset of a bigger worn one is not marked.
pub fn worn_outfits(t: &Table, base: &[u32]) -> Vec<u32> {
    let hits: Vec<(&Entry, usize)> = t.entries.iter().map(|e| (e, e.items())).filter(|(_, i)| !i.is_empty() && i.iter().all(|x| base.contains(x))).map(|(e, i)| (e, i.len())).collect();
    let most = hits.iter().map(|h| h.1).max().unwrap_or(0);
    hits.into_iter().filter(|h| h.1 == most).map(|h| h.0.id).collect()
}

/// The table as it stands, with its version.
pub fn snapshot() -> (u32, Table) {
    let v = OUTFITS_VERSION.load(Acquire);
    (v, OUTFITS.lock().map(|t| t.clone()).unwrap_or_default())
}

/// The (item, variant) pairs of outfit `id` (variant 0 given as the default); None: no such outfit in the table.
/// Also resolves the built-in Fox and Cat whole-suit presets (`cac_core::mat_override::preset_pairs`).
pub fn outfit_pairs(id: u32) -> Option<Vec<(u32, u32)>> {
    if let Some(pairs) = cac_core::mat_override::preset_pairs(id) {
        return Some(pairs);
    }
    OUTFITS.lock().ok()?.get(id).map(|e| e.pairs())
}

/// The reader's way to the title (the DLL's guarded calls; a script in the tests).
pub trait ReadEnv {
    /// DEFAULT_LOOK 0x5B56080(out16, model number, index): the 16-byte look key (id at 0, filed hash at 4). Err: the
    /// call faulted.
    fn look_key(&mut self, number: u32, index: usize) -> Result<[u8; 16], String>;
    /// The look's (item, variant) pairs through the title's composer. Ok(None): not readable (no state free, no entry,
    /// count past the bound). Err: a call faulted.
    fn look_pieces(&mut self, key: &[u8; 16]) -> Result<Option<Vec<(u32, u32)>>, String>;
    fn log(&mut self, ev: &str, kv: &[(&str, String)]);
}

/// Looks read per script tick (each is one DEFAULT_LOOK and one composer pass under the outfit lock).
pub const LOOKS_PER_TICK: usize = 4;

/// Walks one model's looks, a few per tick.
#[derive(Clone, Debug)]
pub struct Reader {
    pub model: u64,
    number: u32,
    filed: u32,
    next: usize,
    first: u32,
    entries: Vec<Entry>,
    unreadable: usize,
}

/// The pairs as log text: `item:variant` for the first 12.
pub fn pairs_text(p: &[(u32, u32)]) -> String {
    if p.is_empty() {
        return "-".into();
    }
    p.iter().take(12).map(|(i, v)| format!("{i:08x}:{v:08x}")).collect::<Vec<_>>().join(",")
}

impl Reader {
    /// `number` = the model's number in the title's model map, `filed` = the hash its looks are filed under (model
    /// record +0x21C).
    pub fn new(model: u64, number: u32, filed: u32) -> Reader {
        Reader { model, number, filed, next: 0, first: 0, entries: Vec::new(), unreadable: 0 }
    }

    /// Reads up to `budget` looks. Some(Ok(entries)) when the list ended; Some(Err(why)) when a call faulted (the
    /// caller makes outfits unavailable for the session) or no look could be read; None: more next tick.
    pub fn step(&mut self, budget: usize, env: &mut dyn ReadEnv) -> Option<Result<Vec<Entry>, String>> {
        for _ in 0..budget.max(1) {
            if self.next >= MAX_LOOKS {
                return Some(self.finish(env));
            }
            let index = self.next;
            let key = match env.look_key(self.number, index) {
                Ok(k) => k,
                Err(e) => return Some(Err(format!("DEFAULT_LOOK faulted: {e}"))),
            };
            let id = u32::from_le_bytes([key[0], key[1], key[2], key[3]]);
            let filed = u32::from_le_bytes([key[4], key[5], key[6], key[7]]);
            if !look_belongs(index, id, filed, self.filed, self.first) {
                return Some(self.finish(env));
            }
            if index == 0 {
                self.first = id;
            }
            self.next += 1;
            let pieces = match env.look_pieces(&key) {
                Ok(p) => p,
                Err(e) => return Some(Err(format!("composer faulted: {e}"))),
            };
            let Some(oid) = look_id(index) else { return Some(self.finish(env)) };
            match pieces {
                Some(mut p) => {
                    p.truncate(MAX_PIECES);
                    env.log("outfit_look", &[("index", index.to_string()), ("id", format!("{id:08x}")), ("filed", format!("{filed:08x}")), ("n", p.len().to_string()), ("pieces", pairs_text(&p))]);
                    self.entries.push(Entry { id: oid, source: Source::Look { index: index as u16, look_id: id, filed }, pieces: p, name: None });
                }
                None => {
                    self.unreadable += 1;
                    env.log("outfit_look_unreadable", &[("index", index.to_string()), ("id", format!("{id:08x}")), ("filed", format!("{filed:08x}"))]);
                }
            }
        }
        None
    }

    fn finish(&mut self, env: &mut dyn ReadEnv) -> Result<Vec<Entry>, String> {
        env.log("outfit_read_done", &[("model", format!("{:016x}", self.model)), ("looks", self.next.to_string()), ("readable", self.entries.len().to_string()), ("unreadable", self.unreadable.to_string())]);
        if self.entries.is_empty() && self.unreadable > 0 {
            return Err(format!("none of the {} looks could be read", self.unreadable));
        }
        Ok(std::mem::take(&mut self.entries))
    }
}

/// The table after a finished read (story outfits kept from `old` when it is the same model).
pub fn table_after(model: u64, read: Result<Vec<Entry>, String>, old: &Table) -> Table {
    let story: Vec<Entry> = if old.model == model { old.entries.iter().filter(|e| matches!(e.source, Source::Story { .. })).cloned().collect() } else { Vec::new() };
    match read {
        Ok(mut e) => {
            e.extend(story);
            Table { model, status: Status::Ready, entries: e }
        }
        Err(why) => Table { model, status: Status::Unavailable(why), entries: Vec::new() },
    }
}

/// The story outfit `entry` (or none) in place of the table's story outfits; a table still reading stays so.
pub fn with_story(t: &Table, story: Option<Entry>) -> Table {
    let mut n = t.clone();
    n.entries.retain(|e| !matches!(e.source, Source::Story { .. }));
    n.entries.extend(story);
    n
}

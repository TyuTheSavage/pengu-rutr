//! The words of the texts the title's scripts make as objects. The title finds them past the lookup
//! that knows PengVIn's own labels, so what asks for them is answered here too. The title 1.0.2.1
//! only; without it such a text of PengVIn's stays empty.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use super::title::{TEXT_WORDS, Title, read};
use super::{label, lock};

/// Finds the entry of a made text's label. Only what puts the words into such a text calls it.
const ENTRY: usize = 0xC3_F5D0;
const ENTRY_BYTES: [u8; 9] = [0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28];
/// The title's "Unknown", in a table that is always there.
const KNOWN: u32 = 0xC71_08C0;
/// The class of an entry that is plain text.
const PLAIN: usize = 0x650_1A20;

/// An entry as the title's tables have it: its class and its words.
type Entry = [u64; 2];

static CLASS: AtomicU64 = AtomicU64::new(0);
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
/// The entries of PengVIn's labels. The title keeps pointers to them: none is ever freed.
static ENTRIES: Mutex<BTreeMap<u32, &'static Entry>> = Mutex::new(BTreeMap::new());

/// Has made texts find PengVIn's labels. Before the title starts.
pub(super) fn install(base: usize) -> Result<(), String> {
    let class = (base + PLAIN) as u64;
    if read::<u64>(class + 8) != Some((base + TEXT_WORDS) as u64) {
        return Err("the title's plain texts are not as known".into());
    }
    (Title { base }).known(&[("made text", ENTRY, &ENTRY_BYTES)])?;
    CLASS.store(class, Ordering::Release);
    let found = found as *const () as usize;
    crate::mods::chain_builtin_detour(base + ENTRY, &ENTRY_BYTES, found, &ORIGINAL)
}

/// The entry of PengVIn's label `hash`, of the class at `class`.
fn entry(class: u64, hash: u32) -> Option<&'static Entry> {
    let words = label(hash)?;
    let mut entries = lock(&ENTRIES);
    let entry = entries
        .entry(hash)
        .or_insert_with(|| Box::leak(Box::new([class, words.as_ptr() as u64])));
    Some(entry)
}

/// The title looks for the entry of `hash`; `table` hears which table has it. The title shows the
/// words only while that table is there: PengVIn's go with one of the title's.
unsafe extern "win64" fn found(any: u64, hash: u32, table: u64) -> u64 {
    // SAFETY: the title's own function, as the chain left it.
    let original: extern "win64" fn(u64, u32, u64) -> u64 =
        unsafe { std::mem::transmute(ORIGINAL.load(Ordering::Acquire)) };
    match entry(CLASS.load(Ordering::Acquire), hash) {
        Some(entry) if original(any, KNOWN, table) != 0 => entry.as_ptr() as u64,
        _ => original(any, hash, table),
    }
}

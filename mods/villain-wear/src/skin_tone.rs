//! Skin tone through the title's own skin shading (Body tab, "Skin tone"). Config `skin_tone = on|off` (default on) in
//! villain-wear-render.txt. Pure part and tests: `cac_body_pure::skin` and `skin_tone_logic`.
//!
//! Ported from Modmee skin.inc (KLVS, Z-ROX), GPL-3.0-or-later (Modmee Character Editor 0.38.1); reimplemented from the
//! facts it documents. The skin shader shifts melanin and hemoglobin per body zone through "preset" records the title
//! sorts into five stacks per appearance. We keep two blocks of records of our own (a darker and a lighter preset per
//! zone: pigment; a warm and a cool one: flush), copied from one of the title's own mode-4 presets and entered in the
//! title's preset table, so its own look-up finds them. A hook on the sorter adds them to the lists of the people who
//! have a tone; a person already built is built again from what its stacks hold, with ours added, and the new stacks
//! put in. At most one build per appearance every 0.12 s and the same tone 3 times in 10 s.
//!
//! No environment variable carries a block across a reload of this library (Modmee's way): a block is found again by
//! its magic number at the start of an anonymous mapping of its exact size, fenced by two guard pages.
//!
//! RVAs (game_scarlett_master.exe, the build the other modules here check): the sorter 0x027BF6C0 (19 prologue bytes),
//! the preset look-up 0x00ECA500, the 16-aligned allocator 0x04F97130, the preset table: buckets 0x0A9D6368, bucket
//! count 0x0A9D6370, entry count 0x0A9D6378, record array 0x0A9D7548, the template preset 0xA4EEE66A. All from Modmee
//! 0.38.1 skin.inc (S_SK_SORT, S_SK_FIND, S_SK_ALLOC16, RVA_SK_*, SK_TEMPLATE); each is byte-checked before use.
//! Left out of the port: Modmee's tint-layer reordering of a zone the title's own tints fill (the title then drops its
//! last tint layer, not the weakest) and its finish/detail layers.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::Mutex;

use crate::hook::Regs;
use crate::skin_tone_logic as sl;
use cac_body_pure::skin as sk;

pub static ENABLED: AtomicBool = AtomicBool::new(true);

const RVA_SORT: usize = 0x027B_F6C0;
const SORT_PROLOGUE: [u8; 19] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC, 0x78, 0x07, 0x00, 0x00];
const RVA_FIND: usize = 0x00EC_A500;
const FIND_BYTES: [u8; 16] = [0x44, 0x8B, 0x05, 0x69, 0xBE, 0xB0, 0x09, 0x45, 0x85, 0xC0, 0x74, 0x29, 0x89, 0xC8, 0x31, 0xD2];
const RVA_ALLOC16: usize = 0x04F9_7130;
const ALLOC16_BYTES: [u8; 10] = [0xBA, 0x10, 0x00, 0x00, 0x00, 0xE9, 0x36, 0x50, 0xE0, 0xFF];
const RVA_BUCKETS: usize = 0x0A9D_6368;
const RVA_NBUCKETS: usize = 0x0A9D_6370;
const RVA_COUNT: usize = 0x0A9D_6378;
const RVA_RECORDS: usize = 0x0A9D_7548;
const TEMPLATE: u32 = 0xA4EE_E66A;
const RVA_PLAYER_PED: usize = 0x0AB5_6E38;
const PED_RECORD: usize = 0x20;
const REC_MODEL_KEY: usize = 0x60;

const BLOCK_BYTES: usize = 0x10000;
const GUARD: usize = 0x1000;
const MAGIC_TONE: u64 = 0x3130_4E4B_5357_5756; // "VWSKN01" tone block
const MAGIC_WARM: u64 = 0x3130_4D52_5753_5756; // warm block
const OFF_MAT: usize = 0x200;
const OFF_LAY: usize = 0x900;
const OFF_REF: usize = 0xD00;
const OFF_AREA: usize = 0x1200;
const GAME_MAX: usize = 150;
const WHO: usize = 64;

#[repr(C)]
struct List {
    cap: u32,
    count: u32,
    data: *mut u32,
}

struct Who {
    model: AtomicU64,
    pct: AtomicI32,
    zones: AtomicI32,
}

#[allow(clippy::declare_interior_mutable_const)]
const WHO_INIT: Who = Who { model: AtomicU64::new(0), pct: AtomicI32::new(0), zones: AtomicI32::new(0) };
static WHO_TABLE: [Who; WHO] = [WHO_INIT; WHO];

/// The block's place and the names of its presets.
#[derive(Clone, Copy)]
struct Block {
    at: usize,
    warm: bool,
    pre: [usize; sl::N],
    hash: [u32; sl::N],
}

static BLOCKS: Mutex<[Option<Block>; 2]> = Mutex::new([None, None]);
static HOOKED: AtomicBool = AtomicBool::new(false);
static FAULTS: AtomicU32 = AtomicU32::new(0);
static BASE: AtomicUsize = AtomicUsize::new(0);
/// The appearances the sorter saw built with the texture list each was built with: (appearance, list).
static SEEN: [(AtomicU64, AtomicU64); 512] = [const { (AtomicU64::new(0), AtomicU64::new(0)) }; 512];
static SEEN_W: AtomicU32 = AtomicU32::new(0);

thread_local! {
    static REBUILD: std::cell::Cell<Option<(i32, i32, i32)>> = const { std::cell::Cell::new(None) };
}

fn note(what: &str, detail: &str) {
    crate::log(&format!("skin tone: {what} {detail}"));
}

fn rd(a: usize) -> Option<usize> {
    crate::preview_copy::rd(a)
}

fn rd32(a: usize) -> Option<u32> {
    crate::mem::u32(a)
}

fn site_is(base: usize, rva: usize, want: &[u8]) -> bool {
    let mut b = vec![0u8; want.len()];
    crate::mem::bytes(base + rva, &mut b) && b == want
}

// ---------------------------------------------------------------------------------------------- the title's table

fn find(base: usize, h: u32) -> usize {
    let f: extern "win64" fn(u32) -> usize = unsafe { std::mem::transmute(base + RVA_FIND) };
    crate::guard::guarded(|| f(h)).unwrap_or(0)
}

fn alloc16(base: usize, n: usize) -> usize {
    let f: extern "win64" fn(usize) -> usize = unsafe { std::mem::transmute(base + RVA_ALLOC16) };
    crate::guard::guarded(|| f(n)).unwrap_or(0)
}

fn name(what: &str, i: usize) -> u32 {
    cac_body_pure::face::joaat(&format!("vw_skin_{what}_{i}"))
}

fn names(warm: bool) -> [u32; sl::N] {
    std::array::from_fn(|i| {
        let (z, kind) = (i / sl::KINDS, i % sl::KINDS);
        name(if warm { if kind == 1 { "cool" } else { "warm" } } else if kind == 1 { "light" } else { "dark" }, z)
    })
}

// ---------------------------------------------------------------------------------------------- our block

fn put(at: usize, bytes: &[u8]) {
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len()) }
}

fn put32(at: usize, v: u32) {
    put(at, &v.to_le_bytes());
}

fn put64(at: usize, v: u64) {
    put(at, &v.to_le_bytes());
}

/// A block of ours from an earlier copy of this library: an anonymous mapping of exactly the block's size, its magic
/// number first.
fn find_block(base: usize, magic: u64) -> Option<usize> {
    crate::mem::vmas(true).into_iter().find(|(lo, hi)| *lo > base && hi - lo == BLOCK_BYTES && crate::mem::u64(*lo) == Some(magic)).map(|(lo, _)| lo)
}

/// A new zeroed block above the title's record array (a record's index is its distance in records), fenced by guard pages.
fn alloc_block(records: usize) -> Option<usize> {
    let total = BLOCK_BYTES + 2 * GUARD;
    let limit = records.saturating_add(sl::PRE * 0xFFFF_0000);
    let start = (records + 0x10_0000 + 0xFFFF) & !0xFFFF;
    // Reserved ranges (no access) count as taken: the title's allocator reserves large spans before it commits them.
    for at in crate::skin_tone_logic::free_slots(&crate::mem::mapped_ranges(), start, total, limit).take(64) {
        let p = unsafe {
            libc::mmap(at as *mut libc::c_void, total, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE, -1, 0)
        };
        if p == libc::MAP_FAILED {
            continue;
        }
        if p as usize != at {
            unsafe { libc::munmap(p, total) };
            continue;
        }
        unsafe {
            libc::mprotect(at as *mut libc::c_void, GUARD, libc::PROT_NONE);
            libc::mprotect((at + GUARD + BLOCK_BYTES) as *mut libc::c_void, GUARD, libc::PROT_NONE);
        }
        return Some(at + GUARD);
    }
    None
}

/// Writes our records from the template (a game preset: zone 0, one mode-4 layer in slot 12) and enters them in the title's
/// preset table. The block header: magic, record array it was placed for, placed flag, then the records' addresses.
fn register_block(base: usize, warm: bool) -> Result<Block, String> {
    if !site_is(base, RVA_FIND, &FIND_BYTES) || !site_is(base, RVA_ALLOC16, &ALLOC16_BYTES) {
        return Err("the preset look-up is not what this build expects".into());
    }
    let (Some(records), Some(buckets), Some(nb)) = (rd(base + RVA_RECORDS), rd(base + RVA_BUCKETS), rd32(base + RVA_NBUCKETS)) else {
        return Err("the preset table is not filled yet".into());
    };
    if records < 0x10000 || buckets < 0x10000 || nb == 0 || nb > 0x10_0000 {
        return Err("the preset table is not filled yet".into());
    }
    let tp = find(base, TEMPLATE);
    if tp == 0 {
        return Err("the template preset is not in the table".into());
    }
    let mut slots = [0u8; 29];
    let mut p0 = [0u8; sl::PRE];
    if !crate::mem::bytes(tp + 0x18, &mut slots) || !crate::mem::bytes(tp, &mut p0) || slots[12] >= 0x80 {
        return Err("the template preset has no layer in slot 12".into());
    }
    let Some(refs) = rd(tp + 0x40) else { return Err("the template preset has no layer in slot 12".into()) };
    let tref = refs + usize::from(slots[12]) * sl::REF;
    let (mut f0, mut l0, mut m0) = ([0u8; sl::REF], [0u8; sl::LAY], [0u8; sl::MAT]);
    let tlay = rd(tref + 0x60).unwrap_or(0);
    let tmat = if tlay != 0 { rd(tlay + 0x40).unwrap_or(0) } else { 0 };
    if tmat == 0 || !crate::mem::bytes(tref, &mut f0) || !crate::mem::bytes(tlay, &mut l0) || !crate::mem::bytes(tmat, &mut m0) {
        return Err("the template's layer or material is not readable".into());
    }
    let magic = if warm { MAGIC_WARM } else { MAGIC_TONE };
    let at = match find_block(base, magic) {
        Some(a) => a,
        None => {
            let a = alloc_block(records).ok_or("no free memory above the title's preset array")?;
            put64(a, magic);
            a
        }
    };
    let hash = names(warm);
    let placed = crate::mem::u64(at + 16).unwrap_or(0) != 0;
    let rec_base = crate::mem::u64(at + 8).unwrap_or(0) as usize;
    let mut pre = [0usize; sl::N];
    let write = !placed || rec_base != records;
    if write {
        // records already written stay as they are (built stacks may point at them): a new place after them
        let from = if placed { crate::mem::u64(at + 24 + (sl::N - 1) * 8).unwrap_or(0) as usize + sl::PRE } else { at + OFF_AREA };
        let (first, _) = sl::place_records(records, from, at + BLOCK_BYTES).ok_or("no index-aligned room for our presets")?;
        for (i, p) in pre.iter_mut().enumerate() {
            *p = first + i * sl::PRE;
        }
        put64(at + 8, records as u64);
        for (i, p) in pre.iter().enumerate() {
            put64(at + 24 + i * 8, *p as u64);
        }
    } else {
        for (i, p) in pre.iter_mut().enumerate() {
            *p = crate::mem::u64(at + 24 + i * 8).unwrap_or(0) as usize;
        }
    }
    if write {
        let (lay_hash, mat_hash) = (
            names_of(warm, "layer"),
            names_of(warm, "mat"),
        );
        for z in 0..sl::ZONES {
            for kind in 0..sl::KINDS {
                let i = z * sl::KINDS + kind;
                let (mat_at, lay_at, ref_at) = (at + OFF_MAT + i * sl::MAT, at + OFF_LAY + i * sl::LAY, at + OFF_REF + i * sl::REF);
                let (mut m, mut l, mut f, mut p) = (m0, l0, f0, p0);
                // material: no textures, our shift, full strength, mode 4
                for t in 0..3 {
                    m[t * 0x10..t * 0x10 + 8].fill(0);
                    m[t * 0x10 + 8] = 0;
                }
                let flush = if warm { if kind == 1 { -sl::D_FLUSH } else { sl::D_FLUSH } } else { 0.0 };
                let dmel = if warm { 0.0 } else { sl::mel_shift(kind) };
                m[0x74..0x78].copy_from_slice(&mat_hash[i].to_le_bytes());
                m[0x78..0x7C].copy_from_slice(&1.0f32.to_le_bytes());
                m[0x7C..0x80].copy_from_slice(&0.0f32.to_le_bytes());
                m[0x80..0x84].copy_from_slice(&dmel.to_le_bytes());
                m[0x84..0x88].copy_from_slice(&0.0f32.to_le_bytes());
                m[0x88..0x8C].copy_from_slice(&flush.to_le_bytes());
                m[0xA0..0xA4].copy_from_slice(&1.0f32.to_le_bytes());
                m[0xA8] = 4;
                // layer: mask off, our material
                l[0..8].fill(0);
                l[0x08] = 0;
                l[0x40..0x48].copy_from_slice(&(mat_at as u64).to_le_bytes());
                l[0x48..0x4C].copy_from_slice(&lay_hash[i].to_le_bytes());
                l[0x4C..0x50].copy_from_slice(&mat_hash[i].to_le_bytes());
                l[0x50..0x54].copy_from_slice(&1.0f32.to_le_bytes());
                l[0x5C] = 4;
                l[0x5D] = z as u8;
                // the preset's layer entry: no mask override, our layer, full strength, our slot, on
                f[0x18..0x20].fill(0);
                f[0x20] = 0;
                f[0x60..0x68].copy_from_slice(&(lay_at as u64).to_le_bytes());
                f[0x68..0x6C].copy_from_slice(&lay_hash[i].to_le_bytes());
                f[0x6C..0x70].copy_from_slice(&1.0f32.to_le_bytes());
                let slot = if warm { sl::SLOT_FLUSH } else { sl::SLOT_PIGMENT };
                f[0x74] = slot;
                f[0x75] = 1;
                // the preset: one entry, in our slot, our name and zone
                p[0x18..0x18 + 29].fill(0xFF);
                p[0x18 + usize::from(slot)] = 0;
                p[0x38..0x3C].copy_from_slice(&1u32.to_le_bytes());
                p[0x3C..0x40].copy_from_slice(&1u32.to_le_bytes());
                p[0x40..0x48].copy_from_slice(&(ref_at as u64).to_le_bytes());
                p[0x48..0x4C].copy_from_slice(&hash[i].to_le_bytes());
                p[0x50] = z as u8;
                put(mat_at, &m);
                put(lay_at, &l);
                put(ref_at, &f);
                put(pre[i], &p);
            }
        }
    }
    put64(at + 16, 1);
    // enter the ones the look-up does not find yet: a new node at the head of its bucket (readers see the old list or
    // the new one, never a half node), from the title's own allocator so its clear frees them as its own
    let mut added = 0;
    for i in 0..sl::N {
        let got = find(base, hash[i]);
        if got == pre[i] {
            continue;
        }
        if got != 0 {
            return Err("one of our names is taken by another preset".into());
        }
        let k = ((pre[i] - records) / sl::PRE) as u32;
        let node = alloc16(base, 0x10);
        if node == 0 {
            return Err("the title's allocator gave no node".into());
        }
        let b = hash[i] % nb;
        let head = rd(buckets + b as usize * 8).ok_or("the bucket array is not readable")?;
        put32(node, hash[i]);
        put32(node + 4, k);
        put64(node + 8, head as u64);
        std::sync::atomic::fence(Release);
        let slot = unsafe { &*((buckets + b as usize * 8) as *const AtomicU64) };
        let node_ok = crate::guard::guarded(|| slot.store(node as u64, Release)).is_ok();
        if !node_ok {
            return Err("the bucket array faulted".into());
        }
        let cnt = unsafe { &*((base + RVA_COUNT) as *const AtomicU32) };
        let _ = crate::guard::guarded(|| cnt.fetch_add(1, AcqRel));
        added += 1;
        if find(base, hash[i]) != pre[i] {
            return Err("entered, but the look-up does not return our record".into());
        }
    }
    note("presets", &format!("{added} entered (warm={warm}, block {at:#x}, records {records:#x})"));
    Ok(Block { at, warm, pre, hash })
}

fn names_of(warm: bool, what: &str) -> [u32; sl::N] {
    std::array::from_fn(|i| {
        let (z, kind) = (i / sl::KINDS, i % sl::KINDS);
        let base = if warm { if kind == 1 { "cool" } else { "warm" } } else if kind == 1 { "light" } else { "dark" };
        name(&format!("{base}_{what}"), z)
    })
}

// ---------------------------------------------------------------------------------------------- the sorter hook

fn who_of(model: u64) -> (i32, i32) {
    for w in &WHO_TABLE {
        if w.model.load(Acquire) == model {
            return (w.pct.load(Relaxed), w.zones.load(Relaxed));
        }
    }
    (0, 0)
}

fn who_set(model: u64, pct: i32, zones: i32) -> bool {
    if model == 0 {
        return false;
    }
    let slot = WHO_TABLE.iter().find(|w| w.model.load(Acquire) == model).or_else(|| WHO_TABLE.iter().find(|w| w.model.load(Acquire) == 0));
    let Some(w) = slot else { return false };
    // a slot is filled amounts first, then the model; a reader never pairs one model with another's amounts
    w.pct.store(pct, Relaxed);
    w.zones.store(zones, Relaxed);
    w.model.store(model, Release);
    true
}

fn blocks() -> Option<(Block, Block)> {
    let g = BLOCKS.try_lock().ok()?;
    Some((g[0]?, g[1]?))
}

/// The sorter's lists get our entries ahead of the title's own. `pct`, `shift`, `zones` the tone asked.
fn add_to_lists(pres: *mut List, ops: *mut List, pct: i32, zones: i32) {
    let Some((tone_block, warm_block)) = blocks() else { return };
    let (pres, ops) = unsafe { (&mut *pres, &mut *ops) };
    if pres.data.is_null() || ops.data.is_null() {
        return;
    }
    let adds: Vec<(u32, u32)> = sl::plan(pct, 0, zones, sl::ZONE_MASK)
        .into_iter()
        .map(|a| {
            let b = if a.channel == sl::Channel::Tone { &tone_block } else { &warm_block };
            (b.hash[sl::preset_index(a.zone, a.amount)], a.amount.unsigned_abs())
        })
        .collect();
    let cap = pres.cap.min(ops.cap) as usize;
    let n0 = pres.count as usize;
    if adds.is_empty() || n0 > cap || cap > 4096 {
        return;
    }
    let (ps, os) = unsafe { (std::slice::from_raw_parts_mut(pres.data, cap), std::slice::from_raw_parts_mut(ops.data, cap)) };
    if let Some(n) = sl::insert_front(ps, os, n0, ops.count as usize, &adds) {
        pres.count = n as u32;
        ops.count = n as u32;
    }
}

unsafe extern "win64" fn sorter_entered(regs: *mut Regs) {
    let r = regs as *const u64;
    let res = std::panic::catch_unwind(|| unsafe {
        // Regs, then the caller's return address, its 4 home slots, then the stack arguments 5 (the texture list), 6 (the
        // model) and 7 (the stacks of the appearance, which sit 0x220 into it)
        let regs = &*regs;
        let (tex, model, out) = (*r.add(13), *r.add(14), *r.add(15));
        let (pres, ops) = (regs.r8 as *mut List, regs.r9 as *mut List);
        let again = REBUILD.with(|c| c.get());
        if again.is_none() {
            let i = SEEN_W.fetch_add(1, Relaxed) as usize % SEEN.len();
            SEEN[i].0.store(0, Relaxed);
            SEEN[i].1.store(tex, Relaxed);
            SEEN[i].0.store(out.wrapping_sub(0x220), Release);
        }
        let (pct, zones) = match again {
            Some((p, _, z)) => (p, z),
            None => who_of(model),
        };
        if pct != 0 || zones != 0 {
            add_to_lists(pres, ops, pct, zones);
        }
    });
    if res.is_err() {
        FAULTS.fetch_add(1, Relaxed);
    }
}

// ---------------------------------------------------------------------------------------------- building again

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Res {
    Ok,
    Done,
    NoApp,
    Busy,
    Unread,
    NoTex,
    Wait,
    GaveUp,
    Fault,
    Moved,
}

struct AppRead {
    stacks: [usize; sl::ZONES],
    pre: Vec<u32>,
    op: Vec<u32>,
    dirty: u32,
}

fn is_ours(blocks: &(Block, Block), h: u32) -> Option<(usize, sl::Channel)> {
    for (b, ch) in [(&blocks.0, sl::Channel::Tone), (&blocks.1, sl::Channel::Warmth)] {
        if let Some(i) = b.hash.iter().position(|x| *x == h) {
            return Some((i, ch));
        }
    }
    None
}

/// What an appearance holds now, read from its built stacks: the title's own presets with their strengths, in the order
/// the title sorted them, and whether ours stand right. A stack holds {preset record, strength} per entry, 16 bytes each,
/// the count at +0x1D0, at most 29.
fn read_app(app: usize, bl: &(Block, Block), pct: i32, zones: i32) -> Option<AppRead> {
    let mut st = [0u8; 8 * sl::ZONES];
    if !crate::mem::bytes(app + 0x220, &mut st) {
        return None;
    }
    let mut a = AppRead { stacks: [0; sl::ZONES], pre: Vec::new(), op: Vec::new(), dirty: 0 };
    let (tone, warmth) = (sl::tone_of(pct), sl::warm_of(pct));
    for z in 0..sl::ZONES {
        let s = u64::from_le_bytes(st[z * 8..z * 8 + 8].try_into().ok()?) as usize;
        a.stacks[z] = s;
        let on = sl::ZONE_MASK & (1 << z) != 0;
        let (want_t, want_w) = if on { (sl::zone_tone(tone, 0, z, zones), warmth) } else { (0, 0) };
        let mut seen = sl::ZoneSeen::default();
        if s != 0 {
            let cnt = rd32(s + 0x1D0)? as i32;
            if s < 0x10000 || !(0..=29).contains(&cnt) {
                return None;
            }
            for i in 0..cnt as usize {
                let p = rd(s + i * 16)?;
                let o = f32::from_bits(rd32(s + i * 16 + 8)?);
                let h = rd32(p.checked_add(0x48)?)?;
                if p < 0x10000 || !o.is_finite() {
                    return None;
                }
                let pc = (o.clamp(0.0, 1.0) * 100.0).round() as i32;
                if let Some((idx, ch)) = is_ours(bl, h) {
                    sl::note_ours(&mut seen, z, ch, idx, pc);
                    continue;
                }
                if a.pre.len() >= GAME_MAX {
                    return None;
                }
                a.pre.push(h);
                a.op.push(pc as u32);
            }
        }
        if sl::zone_dirty(&seen, want_t, want_w) {
            a.dirty |= 1 << z;
        }
    }
    Some(a)
}

/// The texture list the appearance was built with (the masks of the title's own layers are looked up in it): the build's
/// note of (appearance, entity, item) in the appearance or in the handler, else what the sorter hook saw. The list must
/// still hold as many entries as the appearance took from it.
fn tex_of(ent: usize, h: usize, app: usize) -> u64 {
    let Some(want_n) = rd32(app + 0x2BC).filter(|n| *n <= 4096) else { return 0 };
    let ok = |tex: u64| -> bool {
        let tex = tex as usize;
        tex > 0x10000
            && rd32(tex + 4) == Some(want_n)
            && rd(tex + 8).is_some_and(|d| want_n == 0 || (d > 0x10000 && crate::mem::is_readable(d, want_n as usize * 4)))
    };
    for at in [(app + 0x317) & !0xF, (h + 0x9E7) & !0xF] {
        let (Some(c0), Some(c1), Some(c2)) = (rd(at), rd(at + 8), rd(at + 16)) else { continue };
        let want = if at == (app + 0x317) & !0xF { app } else { h };
        if c0 == want && c1 == ent && c2 > 0x10000 && ok(c2 as u64 + 0x240) {
            return c2 as u64 + 0x240;
        }
    }
    let w = SEEN_W.load(Acquire) as usize;
    for k in 1..=SEEN.len().min(w) {
        let e = &SEEN[(w - k) % SEEN.len()];
        if e.0.load(Acquire) == app as u64 {
            let tex = e.1.load(Relaxed);
            return if ok(tex) { tex } else { 0 };
        }
    }
    0
}

static EMPTY_TEX: List = List { cap: 0, count: 0, data: std::ptr::null_mut() };
unsafe impl Sync for List {}

type SortFn = extern "win64" fn(*mut List, *mut List, *mut List, *mut List, u64, u64, *mut usize);

/// The person's appearance as they show it now gets the tone asked (0: the title's own): built again from what it holds,
/// with ours added, and the new stacks put in, each only if the title did not put another there meanwhile.
fn apply(base: usize, bl: &(Block, Block), limits: &mut sl::Limits, ent: usize, model: u64, pct: i32, zones: i32, now: f64) -> Res {
    let (Some(h), ) = (rd(ent + 0x28), ) else { return Res::NoApp };
    let Some(app) = rd(h + 0x150) else { return Res::NoApp };
    if h < 0x10000 || app < 0x10000 {
        return Res::NoApp;
    }
    if crate::mem::u8(app + 0x3A2).is_none_or(|s| s & 2 == 0) {
        return Res::Busy; // its overlay stage has not run yet: the hook adds ours when it does
    }
    let Some(a) = read_app(app, bl, pct, zones) else { return Res::Unread };
    if a.dirty == 0 {
        return Res::Ok;
    }
    let tex = if a.pre.is_empty() {
        &EMPTY_TEX as *const List as u64
    } else {
        match tex_of(ent, h, app) {
            0 => return Res::NoTex,
            t => t,
        }
    };
    match limits.check(app, (pct, zones), now) {
        sl::Go::Wait => return Res::Wait,
        sl::Go::GaveUp => {
            if limits.first_giving_up(app) {
                note("appearance", &format!("{app:#x} does not keep the tone {} % (built 3 times), left alone for now", sl::tone_of(pct)));
            }
            return Res::GaveUp;
        }
        sl::Go::Now => {}
    }
    let cap = GAME_MAX + 16;
    let (mut pre, mut op) = (vec![0u32; cap], vec![0u32; cap]);
    pre[..a.pre.len()].copy_from_slice(&a.pre);
    op[..a.op.len()].copy_from_slice(&a.op);
    let (mut grp, mut gp) = ([0u32; 4], [0u32; 4]);
    let mut p = List { cap: cap as u32, count: a.pre.len() as u32, data: pre.as_mut_ptr() };
    let mut o = List { cap: cap as u32, count: a.op.len() as u32, data: op.as_mut_ptr() };
    let mut g = List { cap: 4, count: 0, data: grp.as_mut_ptr() };
    let mut gl = List { cap: 4, count: 0, data: gp.as_mut_ptr() };
    let mut out = [0usize; sl::ZONES];
    let sort: SortFn = unsafe { std::mem::transmute(base + RVA_SORT) };
    REBUILD.with(|c| c.set(Some((pct, 0, zones))));
    // through our hook: ours is added
    let ran = crate::guard::guarded(|| sort(&mut g, &mut gl, &mut p, &mut o, tex, model, out.as_mut_ptr()));
    REBUILD.with(|c| c.set(None));
    if ran.is_err() {
        FAULTS.fetch_add(1, Relaxed);
        return Res::Fault;
    }
    if rd(h + 0x150) != Some(app) {
        return Res::Moved; // a new appearance came meanwhile (built through the hook: it has ours)
    }
    let mut put_n = 0;
    for z in 0..sl::ZONES {
        if a.dirty & (1 << z) == 0 {
            put_n += 1;
            continue;
        }
        let slot = unsafe { &*((app + 0x220 + z * 8) as *const AtomicU64) };
        let swapped = crate::guard::guarded(|| slot.compare_exchange(a.stacks[z] as u64, out[z] as u64, AcqRel, Acquire).is_ok());
        if swapped == Ok(true) {
            put_n += 1;
        }
    }
    if put_n == sl::ZONES {
        Res::Done
    } else {
        Res::Moved
    }
}

// ---------------------------------------------------------------------------------------------- the script tick

struct St {
    checked: bool,
    off: bool,
    model: u64,
    last_rev: u64,
    wanted: HashMap<u64, (i32, i32)>,
    limits: sl::Limits,
    next_at: u64,
    busy_until: u64,
    dirty_at: Option<u64>,
    /// Failed installs so far: a failure can be passing (the title still loading its presets), so it is tried again.
    tries: u32,
}

static ST: Mutex<Option<St>> = Mutex::new(None);
const INSTALL_TRIES: u32 = 5;
const INSTALL_RETRY_MS: u64 = 3_000;
static RELOAD: AtomicBool = AtomicBool::new(false);

fn model_of(ped: usize) -> Option<u64> {
    crate::mem::u64(rd(ped + PED_RECORD)? + REC_MODEL_KEY).filter(|k| *k != 0)
}

fn load(model: u64) {
    let (v, bad) = crate::beside(&sk::file_name(model))
        .and_then(|p| std::fs::read_to_string(p).ok())
        .filter(|t| t.len() < 64 * 1024)
        .map_or((sk::Values::default(), 0), |t| sk::from_text(&t));
    let mut g = sk::lock();
    g.values = v;
    g.rev += 1;
    g.loaded_rev = g.rev;
    drop(g);
    note("character", &format!("model={model:#x} refused_lines={bad}"));
}

/// Menu opened: the choices are read again from the file, so a Just exit leaves nothing behind.
pub fn reload_on_open() {
    RELOAD.store(true, Relaxed);
}

/// Wear confirmed: the choices of the character in the menu are saved.
pub fn wear_save() {
    let model = ST.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |s| s.model);
    if model == 0 {
        return;
    }
    let mut g = sk::lock();
    if g.rev == g.loaded_rev {
        return;
    }
    let text = sk::to_text(&g.values);
    g.loaded_rev = g.rev;
    drop(g);
    if let Some(p) = crate::beside(&sk::file_name(model)) {
        let tmp = p.with_extension("tmp");
        if std::fs::write(&tmp, text).is_ok() && std::fs::rename(&tmp, &p).is_ok() {
            note("saved", &format!("model={model:#x}"));
        }
    }
}

fn disable(why: &str) {
    let mut g = sk::lock();
    g.enabled = false;
    g.ready = false;
    drop(g);
    note("disabled", why);
}

/// Our records and the hook, once something wants a tone.
fn install(base: usize) -> Result<(), String> {
    if HOOKED.load(Acquire) {
        return Ok(());
    }
    if !site_is(base, RVA_SORT, &SORT_PROLOGUE) {
        return Err("the skin sorter is not what this build expects (byte check failed; Modmee loaded too?)".into());
    }
    let tone = register_block(base, false)?;
    let warm = register_block(base, true)?;
    *BLOCKS.lock().unwrap_or_else(|e| e.into_inner()) = [Some(tone), Some(warm)];
    let patch = crate::hook::hook_entry(base + RVA_SORT, &SORT_PROLOGUE, sorter_entered, "skin_sorter_hook")?;
    match crate::hook::write_live(&[patch]) {
        Ok(_) => {
            HOOKED.store(true, Release);
            note("hook", &format!("in place at {:#x}", base + RVA_SORT));
            Ok(())
        }
        Err(f) => Err(format!("{} (modified={})", f.reason, f.modified)),
    }
}

/// On the title's script thread, through VISE, every script tick.
pub fn tick() {
    if !ENABLED.load(Relaxed) {
        return;
    }
    let base = crate::preview_copy::base();
    if base == 0 {
        return;
    }
    let Ok(mut guard) = ST.try_lock() else { return };
    let st = guard.get_or_insert_with(|| St {
        checked: false,
        tries: 0,
        off: false,
        model: 0,
        last_rev: u64::MAX,
        wanted: HashMap::new(),
        limits: sl::Limits::default(),
        next_at: 0,
        busy_until: 0,
        dirty_at: None,
    });
    if st.off {
        return;
    }
    if !st.checked {
        st.checked = true;
        BASE.store(base, Relaxed);
        if !(site_is(base, RVA_SORT, &SORT_PROLOGUE) && site_is(base, RVA_FIND, &FIND_BYTES) && site_is(base, RVA_ALLOC16, &ALLOC16_BYTES)) {
            st.off = true;
            disable("game routines are not what this build expects (byte check failed; Modmee loaded too?)");
            return;
        }
        sk::lock().enabled = true;
    }
    if FAULTS.load(Relaxed) > 3 {
        st.off = true;
        disable("faults inside the skin sorter");
        return;
    }
    let now = crate::preview_copy::now_ms();
    if now < st.next_at {
        return;
    }
    st.next_at = now + 100;
    if RELOAD.swap(false, Relaxed) {
        st.model = 0;
    }
    // the character in the menu (the preview copy), else the played one
    let copy = crate::target::status().copy;
    let player = rd(base + RVA_PLAYER_PED).unwrap_or(0);
    let target = if copy != 0 && copy != player { copy } else { player };
    let Some(model) = (target != 0).then(|| model_of(target)).flatten() else {
        sk::lock().ready = false;
        return;
    };
    if model != st.model {
        st.model = model;
        load(model);
    }
    let (rev, values) = {
        let g = sk::lock();
        (g.rev, g.values)
    };
    if rev != st.last_rev {
        st.last_rev = rev;
        st.dirty_at = Some(now);
        let want = (sl::pair(values.tone(), values.warmth()), sl::zpack(values.zones()));
        st.wanted.insert(model, want);
    }
    let any = st.wanted.values().any(|w| *w != (0, 0));
    if any && !HOOKED.load(Acquire) {
        if let Err(why) = install(base) {
            st.tries += 1;
            if st.tries >= INSTALL_TRIES {
                st.off = true;
                disable(&why);
            } else {
                note("retry", &format!("{why} (try {} of {INSTALL_TRIES})", st.tries));
                st.next_at = now + INSTALL_RETRY_MS;
            }
            return;
        }
    }
    if !HOOKED.load(Acquire) {
        sk::lock().ready = true;
        return;
    }
    sk::lock().ready = true;
    for (m, (pct, zones)) in &st.wanted {
        who_set(*m, *pct, *zones);
    }
    // builds: quickly while the tone is being changed, now and then otherwise (a person built since, a new one)
    let fast = st.dirty_at.is_some_and(|t| now.saturating_sub(t) < 1500);
    if !fast && now < st.busy_until {
        return;
    }
    st.busy_until = now + 1000;
    let Some(bl) = blocks() else { return };
    let secs = now as f64 / 1000.0;
    let models: Vec<(u64, (i32, i32))> = st.wanted.iter().map(|(m, w)| (*m, *w)).collect();
    for (m, (pct, zones)) in models {
        for ent in crate::preview_copy::peds_of_model(base, m) {
            let r = apply(base, &bl, &mut st.limits, ent, m, pct, zones, secs);
            if matches!(r, Res::Done | Res::Moved | Res::Wait | Res::Busy | Res::NoTex) {
                st.busy_until = 0;
            }
            if r == Res::Done {
                note("built", &format!("ped {ent:#x} model {m:#x} tone {} warmth {}", sl::tone_of(pct), sl::warm_of(pct)));
            }
        }
    }
}

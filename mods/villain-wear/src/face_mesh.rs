//! LOD0 protagonist head mesh vertex sculpting runtime (jaw, chin, cheeks, nose, lips).
//!
//! Adapted from Modmee Character Editor v0.37.1 (`facemesh.inc`, `sculpt.inc`,
//! GPL-3.0-or-later, <https://github.com/Modmee/modmee-character-editor>).
//! Villain Wear — Copyright (c) 2026 Villain (Villain-GH), GPL-3.0-or-later.
//!
//! Walks the active ped's appearance draw list (`ped+0x28 -> handler+0x150 -> appearance+0x30`)
//! two pointer steps into resource memory to locate the LOD0 protagonist head vertex blob
//! (`FM_SIG_L0 = 0x03d6c42600004042`), snapshots its original quantized 8-byte vertex words at
//! `+0x80`, writes deformed vertices in place, and restores the original words on reset/unload.

use std::collections::{HashMap, HashSet};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use cac_body_pure::face as fp;
use cac_body_pure::face_mesh::{self as fm, HeadHeader, Landmarks, FM_SIG_L0};

use crate::mem;

const RVA_PLAYER_PED: usize = 0x0ab5_6e38;

#[inline]
fn plain_ptr(v: usize) -> bool {
    (0x1_0000..0x7fff_ffff_f000).contains(&v) && (v & 7) == 0
}

fn read_node_ptrs(addr: usize, out: &mut [usize; 128]) -> usize {
    let mut raw = [0u8; 0x400];
    let len = if mem::bytes(addr, &mut raw) {
        0x400
    } else {
        let rem = (0x1000 - (addr & 0xfff)).min(0x400) & !7;
        if rem >= 8 && mem::bytes(addr, &mut raw[..rem]) { rem } else { 0 }
    };
    let n = len / 8;
    for i in 0..n {
        out[i] = usize::from_le_bytes(raw[i * 8..i * 8 + 8].try_into().unwrap());
    }
    n
}

fn is_l0_head_blob(addr: usize) -> Option<HeadHeader> {
    if (addr & 0xf) != 0 || !plain_ptr(addr) {
        return None;
    }
    if mem::u64(addr)? != FM_SIG_L0 {
        return None;
    }
    let mut hdr = [0u8; 0x80];
    if !mem::bytes(addr, &mut hdr) {
        return None;
    }
    fm::parse_header(&hdr)
}

/// Pointer levels and pointers looked at below a ped's piece models when its LOD0 head blob is searched for.
const HEAD_WALK_LEVELS: usize = 3;
const HEAD_WALK_MAX_SEEN: usize = 20_000;

/// Walks `ped`'s appearance piece models (up to 3 levels, any readable mapping) to find its LOD0 head vertex blob.
fn find_ped_head_blob(ped: usize) -> Option<(usize, HeadHeader)> {
    if !plain_ptr(ped) {
        return None;
    }
    let handler = mem::u64(ped + 0x28)? as usize;
    if !plain_ptr(handler) {
        return None;
    }
    let app = mem::u64(handler + 0x150)? as usize;
    if !plain_ptr(app) {
        return None;
    }
    let cnt = mem::u32(app + 0x28)? as usize;
    let arr = mem::u64(app + 0x30)? as usize;
    if cnt == 0 || cnt > 64 || !plain_ptr(arr) {
        return None;
    }
    let mut raw_el = vec![0u8; cnt * 80];
    if !mem::bytes(arr, &mut raw_el) {
        return None;
    }
    let vmas = mem::vmas_snapshot()?;
    // three node levels, any readable mapping, as `mesh_patch::blocks_under`: under Wine the head blob sat two levels
    // down in the model's own allocation; PengVIn keeps the title's GPU memory in 2 MiB buffer mappings and the blob lies
    // a level deeper, in another mapping (owner 12-17: the jaw, chin, cheek, nose and lip sliders did nothing there)
    let readable = |v: usize| plain_ptr(v) && vmas.of(v).is_some_and(|m| m.2);
    let mut seen: HashSet<usize> = HashSet::with_capacity(1024);
    let mut level: Vec<usize> = Vec::new();
    for e in 0..cnt {
        for l in 0..3usize {
            let off = e * 80 + l * 24;
            let model = usize::from_le_bytes(raw_el[off..off + 8].try_into().unwrap());
            if readable(model) && seen.insert(model) {
                level.push(model);
            }
        }
    }
    let mut a = [0usize; 128];
    for _ in 0..HEAD_WALK_LEVELS {
        let mut next = Vec::new();
        for &at in &level {
            let n = read_node_ptrs(at, &mut a);
            for &p in &a[..n] {
                if seen.len() >= HEAD_WALK_MAX_SEEN || !readable(p) || !seen.insert(p) {
                    continue;
                }
                if p & 0xf == 0 {
                    if let Some(hdr) = is_l0_head_blob(p) {
                        return Some((p, hdr));
                    }
                }
                next.push(p);
            }
        }
        level = next;
    }
    None
}

fn write_words(blob_at: usize, words: &[u64]) -> bool {
    let bytes: &[u8] = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) };
    mem::write_bytes(blob_at + 0x80, bytes)
}

fn read_words(blob_at: usize, count: usize) -> Option<Vec<u64>> {
    let mut raw = vec![0u8; count * 8];
    if !mem::bytes(blob_at + 0x80, &mut raw) {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for ch in raw.chunks_exact(8) {
        out.push(u64::from_le_bytes(ch.try_into().unwrap()));
    }
    Some(out)
}

fn words_hash(words: &[u64]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    words.hash(&mut h);
    h.finish()
}

/// What the blob must hold for the cache to still describe it: our last write while we own it, else the original.
/// Anything else means the title reused the address for another head (same header possible): the cache is stale.
fn blob_is_cached(h: &CachedHead) -> bool {
    read_words(h.at, h.hdr.count).is_some_and(|w| words_hash(&w) == if h.mine { h.written } else { h.orig_hash })
}

struct CachedHead {
    at: usize,
    hdr: HeadHeader,
    orig: Vec<u64>,
    /// Hash of `orig`, and of the words we last wrote (checked before any write or restore).
    orig_hash: u64,
    written: u64,
    pos: Vec<[f64; 3]>,
    lm: Landmarks,
    applied_sig: Vec<u32>,
    mine: bool,
    /// A few (vertex, word) pairs of the written shape: the title can reload the head in place (same address and header),
    /// which puts the stock words back without telling us.
    probe: Vec<(usize, u64)>,
}

/// Up to 8 vertices the sculpt moved, spread over the head.
fn probe_of(orig: &[u64], deformed: &[u64]) -> Vec<(usize, u64)> {
    let moved: Vec<usize> = (0..deformed.len()).filter(|&i| orig.get(i) != deformed.get(i)).collect();
    let step = (moved.len() / 8).max(1);
    moved.iter().step_by(step).take(8).map(|&i| (i, deformed[i])).collect()
}

/// Whether the head still holds the written shape (a fault reads as not held, so the shape is written again).
fn probe_holds(at: usize, probe: &[(usize, u64)]) -> bool {
    probe.iter().all(|&(i, w)| mem::u64(at + 0x80 + i * 8) == Some(w))
}

#[derive(Default)]
struct State {
    heads: HashMap<usize, CachedHead>,
    last_scan: Option<Instant>,
    last_write: Option<Instant>,
    /// The last head found: (ped, its appearance array, head at, header). Reused while the ped and its array stay
    /// and the head still reads as that head, so the search does not run every tick.
    found: Option<(usize, usize, usize, HeadHeader)>,
    /// The last search that found no head: (ped, its appearance array, when). The same ped and array are not searched
    /// again for `MISS_RETRY`, since a search holds the script thread 20-60 ms (scotty 12-17: a stutter every 0.5 s).
    missed: Option<(usize, usize, Instant)>,
}

const MISS_RETRY: Duration = Duration::from_secs(10);

/// `ped`'s appearance piece array (3 reads), the key the found head is kept under.
fn appearance_array(ped: usize) -> Option<usize> {
    if !plain_ptr(ped) {
        return None;
    }
    let handler = mem::u64(ped + 0x28)? as usize;
    if !plain_ptr(handler) {
        return None;
    }
    let app = mem::u64(handler + 0x150)? as usize;
    if !plain_ptr(app) {
        return None;
    }
    Some(mem::u64(app + 0x30)? as usize)
}

/// The head of `ped`: the one found last time while still valid, else a search.
fn head_of(st: &mut State, ped: usize) -> Option<(usize, HeadHeader)> {
    let arr = appearance_array(ped)?;
    if let Some((p, a, at, hdr)) = st.found {
        if p == ped && a == arr && is_l0_head_blob(at) == Some(hdr) {
            return Some((at, hdr));
        }
    }
    if st.missed.is_some_and(|(p, a, t)| p == ped && a == arr && t.elapsed() < MISS_RETRY) {
        return None;
    }
    let Some((at, hdr)) = find_ped_head_blob(ped) else {
        st.missed = Some((ped, arr, Instant::now()));
        return None;
    };
    st.missed = None;
    st.found = Some((ped, arr, at, hdr));
    Some((at, hdr))
}

static STATE: LazyLock<Mutex<State>> = LazyLock::new(|| Mutex::new(State::default()));

/// The LOD0 head is the model's resource, shared by every ped of that model: the sculpt is the lead's face, so the player
/// and the menu's preview copy show it together (as Keep would), and a world clone of the lead shows it too. Moving every
/// slider back to 0 writes the stock words back.
fn apply_to_ped(st: &mut State, ped: usize, vals: &fp::Values) {
    let active = fm::any_mesh_active(vals);
    // no slider set and no head of ours to put back: nothing to do, so no search (a search costs 20-60 ms on the
    // script thread and finds nothing on some heads, so it ran every 500 ms)
    if !active && !st.heads.values().any(|h| h.mine) {
        return;
    }
    let sig = fm::mesh_signature(vals);
    let Some((blob_at, hdr)) = head_of(st, ped) else { return };

    // Ensure original vertex snapshot is cached
    if !st.heads.contains_key(&blob_at) {
        if !active {
            return;
        }
        let Some(orig) = read_words(blob_at, hdr.count) else { return };
        let pos: Vec<[f64; 3]> = orig.iter().map(|&q| fm::decode_pos(&hdr, q)).collect();
        let Some(lm) = fm::detect_landmarks(&pos) else { return };
        crate::log(&format!("face_mesh: bound LOD0 head at {blob_at:#x} ({} verts)", hdr.count));
        st.heads.insert(
            blob_at,
            CachedHead { at: blob_at, hdr, orig_hash: words_hash(&orig), written: 0, orig, pos, lm, applied_sig: Vec::new(), mine: false, probe: Vec::new() },
        );
    }

    let Some(h) = st.heads.get_mut(&blob_at) else { return };
    if h.hdr != hdr || !blob_is_cached(h) {
        // Blob was reallocated/reloaded by the title: never write the old head's vertices into it
        crate::log(&format!("face_mesh: head at {blob_at:#x} changed under us; cache dropped"));
        st.heads.remove(&blob_at);
        return;
    }
    if !active {
        if h.mine {
            let _ = write_words(h.at, &h.orig);
            h.mine = false;
            h.applied_sig.clear();
        }
        return;
    }
    if h.mine && h.applied_sig == sig {
        if probe_holds(h.at, &h.probe) {
            return;
        }
        crate::log(&format!("face_mesh: head at {:#x} was reloaded in place, sculpt written again", h.at));
    }
    let deformed = fm::deform_vertices(&h.hdr, &h.orig, &h.pos, &h.lm, vals);
    if write_words(h.at, &deformed) {
        h.written = words_hash(&deformed);
        h.mine = true;
        h.applied_sig = sig;
        h.probe = probe_of(&h.orig, &deformed);
    }
}

pub fn tick() {
    let base = crate::preview_copy::base();
    if base == 0 {
        return;
    }
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let menu_open = crate::preview_copy::WANT.load(std::sync::atomic::Ordering::Relaxed);
    let debounce = if menu_open { Duration::from_millis(80) } else { Duration::from_millis(500) };
    if st.last_write.is_some_and(|t| t.elapsed() < debounce) {
        return;
    }
    st.last_write = Some(Instant::now());

    let vals = fp::lock().values;
    let target_ped = if menu_open {
        crate::target::status().copy
    } else {
        mem::u64(base + RVA_PLAYER_PED).unwrap_or(0) as usize
    };
    if target_ped != 0 {
        apply_to_ped(&mut st, target_ped, &vals);
    }
}

/// Restores every head we deformed. Blocks until `tick` is done, so no head is left deformed.
pub fn unload() {
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    for h in st.heads.values_mut() {
        if h.mine && is_l0_head_blob(h.at) == Some(h.hdr) && blob_is_cached(h) {
            let _ = write_words(h.at, &h.orig);
            h.mine = false;
        }
    }
    st.heads.clear();
}

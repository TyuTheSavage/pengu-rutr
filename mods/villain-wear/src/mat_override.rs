//! Live per-part RGB material overrides (`data.rpf` map 19, `PARAM_PART_COLOUR` / `PARAM_PART_SHADE`) for the 8-part
//! ID-map fur masks (`c69879c5` Fox `060`, `f253ef95` Cat `059`).
//!
//! Keeps sub-material 7 (`0x12776349`, painted eyes) untouched while writing full-RGB values into sub-materials `0..6`
//! (`0x8ef4face`) in the live map-19 colour table. Runs off the frame thread; every read uses `ReadProcessMemory` and
//! every write uses `WriteProcessMemory` (never `VirtualProtect`, never faults). Original bytes are restored on clear
//! or DLL unload.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::*};
use std::sync::{Condvar, Mutex};

use cac_core::mat_override::{
    shade_for, MatOverrideBook, MatSpec, PARAM_PART_COLOUR, PARAM_PART_SHADE, SPECS,
};


use crate::mem;
use crate::probe_logic::plausible;

const PARAM_ZONE_COLOUR: u32 = 0x1c85_bdf6;

/// Optional external map-19 material neutralization targets (`(mat_key, shaders)`), empty by default.
static NEUTRALIZE_TARGETS: Mutex<Vec<(u32, [u32; 8])>> = Mutex::new(Vec::new());

/// Registers a map-19 material (`mat_key`, 8 sub-material shader IDs) whose 3 `PARAM_ZONE_COLOUR`
/// tint entries will be neutralized to `#ffffff` in live memory.
pub fn register_neutralize_material(mat_key: u32, shaders: [u32; 8]) {
    if let Ok(mut g) = NEUTRALIZE_TARGETS.lock() {
        if !g.iter().any(|&(k, s)| k == mat_key && s == shaders) {
            g.push((mat_key, shaders));
        }
    }
    if STARTED.load(Acquire) {
        WAKE.notify_one();
    }
}

fn neutralize_targets_snapshot() -> Vec<(u32, [u32; 8])> {
    NEUTRALIZE_TARGETS
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default()
}

const CHUNK: usize = 4 << 20;
const MAX_SCAN_BYTES: u64 = 64 << 30;
const SLOT_BYTES: usize = 0xB0;
const ENTRY_BYTES: usize = 12;

/// Lock-free restore table for `DllMain DETACH` (max 64 patched 4-byte colour slots).
const MAX_RESTORE: usize = 64;
static R_LEN: AtomicUsize = AtomicUsize::new(0);
static R_ADDR: [AtomicUsize; MAX_RESTORE] = [const { AtomicUsize::new(0) }; MAX_RESTORE];
static R_ORIG: [AtomicU32; MAX_RESTORE] = [const { AtomicU32::new(0) }; MAX_RESTORE];

static STARTED: AtomicBool = AtomicBool::new(false);
static RESET_PENDING: AtomicBool = AtomicBool::new(false);
static WANT: Mutex<Option<MatOverrideBook>> = Mutex::new(None);
/// Persistent copy of the active book for `mask_fur_rgb` (never consumed by `worker`).
static LIVE_BOOK: Mutex<Option<MatOverrideBook>> = Mutex::new(None);
static WAKE: Condvar = Condvar::new();
/// Packed `0x01RRGGBB` (0 = default) for zone-tinted Wolf/Animal head mask (`5e569f2f`) Zone 0 fur dye.
static WOLF_FUR_RGB: AtomicU32 = AtomicU32::new(0);

pub fn set_wolf_fur_rgb(rgb: Option<[u8; 3]>) {
    let v = match rgb {
        Some([r, g, b]) => 0x0100_0000 | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32),
        None => 0,
    };
    WOLF_FUR_RGB.store(v, Relaxed);
}

#[derive(Clone, Copy)]
struct LiveSlot {
    item: u32,
    part: u8,
    is_shade: bool,
    addr: usize,
    orig: [u8; 4],
    last: [u8; 4],
}

fn record_restore(addr: usize, orig: [u8; 4]) {
    let n = R_LEN.load(Acquire);
    for i in 0..n.min(MAX_RESTORE) {
        if R_ADDR[i].load(Relaxed) == addr {
            return;
        }
    }
    let idx = R_LEN.fetch_add(1, AcqRel);
    if idx < MAX_RESTORE {
        R_ORIG[idx].store(u32::from_le_bytes(orig), Relaxed);
        R_ADDR[idx].store(addr, Release);
    }
}

fn write4(addr: usize, val: [u8; 4]) -> bool {
    mem::write_bytes(addr, &val)
}

/// Current custom Part 0 ("Main Fur") RGB override for a mask item (`c69879c5` Fox, `f253ef95` Cat, `5e569f2f` Wolf),
/// used by `hair_colour` to dye the mask's fur strands alongside the map-19 / zone-tinted shell.
pub fn mask_fur_rgb(item: u32) -> Option<[u8; 3]> {
    if item == 0x5e56_9f2f {
        let v = WOLF_FUR_RGB.load(Relaxed);
        return ((v >> 24) != 0).then(|| [(v >> 16) as u8, (v >> 8) as u8, v as u8]);
    }
    LIVE_BOOK.lock().ok()?.as_ref()?.get(item, 0)
}

/// A mask part's custom RGB (`None`: the part keeps its default) and its RGB with the default filled in, for the fur
/// strand zones (`strand_zones_logic::zone_rgbs`).
pub fn mask_part_rgb(item: u32, part: u8) -> Option<[u8; 3]> {
    LIVE_BOOK.lock().ok()?.as_ref()?.get(item, part)
}
pub fn mask_part_default(item: u32, part: u8) -> Option<[u8; 3]> {
    cac_core::mat_override::spec_of(item)?.parts.iter().find(|p| p.part == part).map(|p| p.default_rgb)
}

pub fn current_book() -> MatOverrideBook {
    LIVE_BOOK.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_default()
}

/// Called from `overlay.rs` when the mat-override book loads or changes.
pub fn set_book(book: MatOverrideBook) {
    if !STARTED.swap(true, AcqRel) {
        let _ = std::thread::Builder::new()
            .name("vw-mat-override".into())
            .spawn(|| {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(worker));
            });
    }
    // texture zones and eye colours (parts 16..=18, 20): PengVIn's texture override, not map 19
    crate::mask_texture::apply(|item, part| book.get(item, part));
    if let Ok(mut lb) = LIVE_BOOK.lock() {
        *lb = Some(book.clone());
    }
    if let Ok(mut g) = WANT.lock() {
        *g = Some(book);
        WAKE.notify_one();
    }
}

/// Serialises `commit` so two writers (overlay, saved looks) cannot interleave live-state updates and the file write.
static COMMIT_LOCK: Mutex<()> = Mutex::new(());

pub fn commit(book: &MatOverrideBook) -> bool {
    let _g = COMMIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    set_book(book.clone());
    let ok = crate::write_beside_atomic(cac_core::mat_override::MAT_FILE, &book.to_file_text());
    if !ok {
        crate::log(&format!("mat_override: {} not written", cac_core::mat_override::MAT_FILE));
    }
    ok
}

/// Save-load teardown: clears cached map-19 slot addresses and neutralization state so relocated resources re-scan cleanly.
pub fn on_save_load() {
    if let Ok(_g) = WANT.lock() {
        RESET_PENDING.store(true, Release);
        WAKE.notify_one();
    } else {
        RESET_PENDING.store(true, Release);
        WAKE.notify_one();
    }
}

/// Mod shutdown: wakes the worker thread so it exits cleanly and restores every written 4-byte colour slot.
pub fn shutdown() {
    WAKE.notify_all();
    unload();
}

/// DllMain DETACH (loader lock: no locks, no logging). Restores every written 4-byte colour slot.
pub fn unload() {
    let n = R_LEN.load(Acquire).min(MAX_RESTORE);
    for i in 0..n {
        let addr = R_ADDR[i].load(Acquire);
        if addr != 0 {
            let orig = R_ORIG[i].load(Relaxed).to_le_bytes();
            let _ = write4(addr, orig);
        }
    }
}

fn worker() {
    let mut cached: Vec<LiveSlot> = Vec::new();
    let mut neutralized: Vec<u32> = Vec::new();
    let mut neutralize_tries: u8 = 0;
    let mut last_scan: Option<std::time::Instant> = None;
    let mut mask_backoff_s: u64 = 2;
    let mut last_neutralize_scan: Option<std::time::Instant> = None;
    let mut last_book = MatOverrideBook::default();
    while !crate::stopping() {
        let book = {
            let Ok(mut g) = WANT.lock() else { return };
            while g.is_none() && !RESET_PENDING.load(Acquire) && !crate::stopping() {
                let want_mask = SPECS.iter().any(|s| {
                    !cached.iter().any(|c| c.item == s.item) && s.parts.iter().any(|p| last_book.get(s.item, p.part).is_some())
                });
                let has_pending_neutralize = neutralize_targets_snapshot()
                    .iter()
                    .any(|(k, _)| !neutralized.contains(k));
                let want_neutralize = has_pending_neutralize && neutralize_tries < 3;
                if want_mask || want_neutralize {
                    let wait = if want_mask { std::time::Duration::from_secs(mask_backoff_s) } else { std::time::Duration::from_secs(10) };
                    let (ng, _) = match WAKE.wait_timeout(g, wait) {
                        Ok(v) => v,
                        Err(_) => return,
                    };
                    g = ng;
                    if g.is_none() && !RESET_PENDING.load(Acquire) {
                        break;
                    }
                } else {
                    g = match WAKE.wait(g) {
                        Ok(v) => v,
                        Err(_) => return,
                    };
                }
            }
            if crate::stopping() {
                return;
            }
            if let Some(b) = g.take() {
                last_book = b;
                mask_backoff_s = 2;
            }
            last_book.clone()
        };
        if RESET_PENDING.swap(false, AcqRel) {
            cached.clear();
            neutralized.clear();
            neutralize_tries = 0;
            last_scan = None;
            last_neutralize_scan = None;
            mask_backoff_s = 2;
            R_LEN.store(0, Release);
            crate::log("mat_override: save_load cleared cached map-19 slots for re-scan");
        }
        if crate::vise_link::save_loading(crate::preview_copy::base()) {
            continue;
        }
        let apply_cached = |slots: &mut [LiveSlot]| {
            let mut any_changed = false;
            for slot in slots.iter_mut() {
                let want = match book.get(slot.item, slot.part) {
                    Some(rgb) => {
                        let c = if slot.is_shade { shade_for(rgb) } else { rgb };
                        [c[0], c[1], c[2], 0xff]
                    }
                    None => slot.orig,
                };
                if want == slot.last {
                    continue;
                }
                record_restore(slot.addr, slot.orig);
                if write4(slot.addr, want) {
                    slot.last = want;
                    any_changed = true;
                }
            }
            if any_changed {
                crate::probe_logic::MAT_OVERRIDE_DIRTY.store(true, Release);
            }
        };
        // Apply already-cached specs immediately so live edits never stall behind a full-RAM scan.
        if !cached.is_empty() {
            apply_cached(&mut cached);
        }
        let targets = neutralize_targets_snapshot();
        let pending_targets: Vec<(u32, [u32; 8])> = targets
            .iter()
            .copied()
            .filter(|(k, _)| !neutralized.contains(k))
            .collect();
        let need_mask_scan = SPECS.iter().any(|s| {
            !cached.iter().any(|c| c.item == s.item) && s.parts.iter().any(|p| book.get(s.item, p.part).is_some())
        });
        let need_neutralize_scan = !pending_targets.is_empty()
            && neutralize_tries < 3
            && last_neutralize_scan.is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(30));
        let mask_ok = need_mask_scan && last_scan.is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(mask_backoff_s));
        if mask_ok || need_neutralize_scan {
            last_scan = Some(std::time::Instant::now());
            if mask_ok {
                mask_backoff_s = (mask_backoff_s * 2).min(60);
            }
            if need_neutralize_scan {
                last_neutralize_scan = Some(std::time::Instant::now());
                neutralize_tries = neutralize_tries.saturating_add(1);
            }
            let scan_targets = if need_neutralize_scan { pending_targets.as_slice() } else { &[] };
            let (found, neutral_matches) = scan_all_specs(&cached, scan_targets);
            let added = !found.is_empty();
            for s in found {
                if !cached.iter().any(|c| c.addr == s.addr) {
                    cached.push(s);
                }
            }
            for (mat_key, slots) in neutral_matches {
                let mut ok_n = 0usize;
                for (addr, orig) in slots {
                    record_restore(addr, orig);
                    if write4(addr, [0xff, 0xff, 0xff, orig[3]]) {
                        ok_n += 1;
                    }
                }
                if ok_n > 0 {
                    if !neutralized.contains(&mat_key) {
                        neutralized.push(mat_key);
                    }
                    crate::log(&format!(
                        "mat_override: neutralized material 0x{mat_key:08x} ({ok_n} entries -> #ffffff)"
                    ));
                }
            }
            crate::log(&format!(
                "mat_override: scanned map-19 slots, cached {} writable part entries ({}/{} specs, neutralized={}/{})",
                cached.len(),
                SPECS.iter().filter(|s| cached.iter().any(|c| c.item == s.item)).count(),
                SPECS.len(),
                neutralized.len(),
                targets.len(),
            ));
            if added {
                apply_cached(&mut cached);
            }
        }
    }
}

fn scan_all_specs(
    already: &[LiveSlot],
    neutralize_targets: &[(u32, [u32; 8])],
) -> (Vec<LiveSlot>, Vec<(u32, Vec<(usize, [u8; 4])>)>) {
    let mut found: Vec<LiveSlot> = Vec::new();
    let mut neutral_out: Vec<(u32, Vec<(usize, [u8; 4])>)> = Vec::new();
    let mut done = [false; 4];
    for (si, spec) in SPECS.iter().enumerate() {
        if si < done.len() && already.iter().any(|c| c.item == spec.item) {
            done[si] = true;
        }
    }
    let mut n_done = vec![false; neutralize_targets.len()];
    let mut scanned_bytes: u64 = 0;
    let mut buf: Vec<u8> = Vec::with_capacity(CHUNK);
    // Prioritize VMAs containing already-matched map-19 specs (related map-19 resources share the same arena).
    let hint_addrs: Vec<usize> = already.iter().map(|s| s.addr).collect();
    let mut vmas: Vec<(usize, usize)> = mem::vmas(true)
        .into_iter()
        .filter(|&(base, end)| base < 0x1000_0000_0000 && end - base >= SLOT_BYTES)
        .collect();
    vmas.sort_by_key(|&(base, end)| {
        let near = hint_addrs.iter().any(|&a| a >= base && a < end);
        (!near, base)
    });
    for (region_base, region_end) in vmas {
        if scanned_bytes >= MAX_SCAN_BYTES {
            break;
        }
        if n_done.iter().all(|&d| d) && SPECS.iter().enumerate().all(|(i, _)| i >= done.len() || done[i]) {
            break;
        }
        let region_size = region_end - region_base;
        let mut off = 0usize;
        while off < region_size && scanned_bytes < MAX_SCAN_BYTES {
            let take = (region_size - off).min(CHUNK);
            buf.resize(take, 0);
            if !mem::bytes(region_base + off, &mut buf) {
                off += take;
                continue;
            }
            scanned_bytes += take as u64;
            let limit = take.saturating_sub(SLOT_BYTES);
            let mut pos = 0usize;
            while pos <= limit {
                let k = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap());
                for (ni, &(mat_key, shaders)) in neutralize_targets.iter().enumerate() {
                    if !n_done[ni] && k == mat_key {
                        if let Some(slots) = verify_neutralize(&shaders, &buf[pos..pos + SLOT_BYTES]) {
                            neutral_out.push((mat_key, slots));
                            n_done[ni] = true;
                        }
                    }
                }
                for (si, spec) in SPECS.iter().enumerate() {
                    if si < done.len() && !done[si] && k == spec.mat_key {
                        if let Some(slots) = verify_and_extract(spec, &buf[pos..pos + SLOT_BYTES]) {
                            crate::log(&format!(
                                "mat_override: matched {:08x} (mat {:08x}) at 0x{:x}, {} entries",
                                spec.item,
                                spec.mat_key,
                                region_base + off + pos,
                                slots.len()
                            ));
                            found.extend(slots);
                            done[si] = true;
                        }
                    }
                }
                pos += 8;
            }
            off += take.saturating_sub(SLOT_BYTES);
            if take <= SLOT_BYTES {
                break;
            }
        }
    }
    (found, neutral_out)
}

fn verify_neutralize(shaders: &[u32; 8], slot: &[u8]) -> Option<Vec<(usize, [u8; 4])>> {
    for (i, &want_sh) in shaders.iter().enumerate() {
        let got_sh = u32::from_le_bytes(slot[0x10 + i * 4..0x14 + i * 4].try_into().ok()?);
        if got_sh != want_sh {
            return None;
        }
    }
    let cnt = u32::from_le_bytes(slot[0x80..0x84].try_into().ok()?);
    if cnt != 3 {
        return None;
    }
    let ptr = plausible(u64::from_le_bytes(slot[0x88..0x90].try_into().ok()?))?;
    let mut arr = vec![0u8; 3 * ENTRY_BYTES];
    if !mem::bytes(ptr, &mut arr) {
        return None;
    }
    let mut out = Vec::with_capacity(3);
    for j in 0..3usize {
        let e = &arr[j * ENTRY_BYTES..(j + 1) * ENTRY_BYTES];
        let param = u32::from_le_bytes(e[0..4].try_into().ok()?);
        let rgba: [u8; 4] = e[4..8].try_into().ok()?;
        if param != PARAM_ZONE_COLOUR || rgba[3] != 0xff {
            return None;
        }
        out.push((ptr + j * ENTRY_BYTES + 4, rgba));
    }
    Some(out)
}

fn verify_and_extract(spec: &MatSpec, slot: &[u8]) -> Option<Vec<LiveSlot>> {
    // Verify all 8 sub-material shader IDs at +0x10..+0x30
    for (i, &want_sh) in spec.shaders.iter().enumerate() {
        let got_sh = u32::from_le_bytes(slot[0x10 + i * 4..0x14 + i * 4].try_into().ok()?);
        if got_sh != want_sh {
            return None;
        }
    }
    let cnt = u32::from_le_bytes(slot[0x80..0x84].try_into().ok()?);
    if cnt != spec.colour_count {
        return None;
    }
    let ptr = plausible(u64::from_le_bytes(slot[0x88..0x90].try_into().ok()?))?;
    let mut arr = vec![0u8; cnt as usize * ENTRY_BYTES];
    if !mem::bytes(ptr, &mut arr) {
        return None;
    }
    let mut out = Vec::new();
    let mut fox_dump = if spec.item == 0xc698_79c5 { Some(String::new()) } else { None };
    for j in 0..cnt as usize {
        let e = &arr[j * ENTRY_BYTES..(j + 1) * ENTRY_BYTES];
        let param = u32::from_le_bytes(e[0..4].try_into().ok()?);
        let rgba: [u8; 4] = e[4..8].try_into().ok()?;
        let a = e[8];
        let b = e[9];
        if let Some(d) = fox_dump.as_mut() {
            use std::fmt::Write;
            let _ = write!(d, " [{j}:a{a}b{b}:{param:08x}=#{:02x}{:02x}{:02x}{:02x}]", rgba[0], rgba[1], rgba[2], rgba[3]);
        }
        // Fox (`c69879c5`) sub-material 2 (Muzzle & Ruff, shader 0xe61acf75) uses param 0xec2767ca
        // with a=255, b=4 (diffuse #dcdcdc) and b=5 (shade #a8a7a7) instead of PARAM_PART_COLOUR/SHADE.
        const PARAM_FOX_MUZZLE: u32 = 0xec27_67ca;
        if spec.item == 0xc698_79c5 && param == PARAM_FOX_MUZZLE && a == 255 && (b == 4 || b == 5) {
            if rgba[3] != 0xff {
                return None;
            }
            out.push(LiveSlot {
                item: spec.item,
                part: 2,
                is_shade: b == 5,
                addr: ptr + j * ENTRY_BYTES + 4,
                orig: rgba,
                last: rgba,
            });
            continue;
        }
        // Fox (`c69879c5`) splits Main Fur (b=0) and Cheeks & Brows (b=1) across a=0..=3 colour/shade layers.
        // Overwrite all layers so no stock orange brow/cheek tint leaks through.
        let fox_extra = spec.item == 0xc698_79c5 && (b == 0 || b == 1) && a <= 3;
        if a != 0 && !fox_extra {
            continue;
        }
        let is_shade = match param {
            PARAM_PART_COLOUR => false,
            PARAM_PART_SHADE => true,
            _ => continue,
        };
        if !spec.parts.iter().any(|p| p.part == b) {
            continue;
        }
        // Sanity check: live map-19 colour entries always have alpha 0xff (8 shader hashes + mat_key + count already verified).
        if rgba[3] != 0xff {
            return None;
        }
        out.push(LiveSlot {
            item: spec.item,
            part: b,
            is_shade,
            addr: ptr + j * ENTRY_BYTES + 4,
            orig: rgba,
            last: rgba,
        });
    }
    if let Some(d) = fox_dump {
        if !out.is_empty() {
            crate::log(&format!("mat_override: fox 44 entries:{d}"));
        }
    }
    // 8 shader hashes + mat_key + colour_count + alpha=0xff already verified; accept any non-empty part match.
    (!out.is_empty()).then_some(out)
}

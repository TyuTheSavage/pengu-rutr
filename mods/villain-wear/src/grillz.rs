//! Custom colored grillz + unwearable template grillz fix, title side.
//!
//! Clean-room Rust implementation wired into `vise_link::FEATURES`.
//! - Repairs template grillz (`0x3B367C8F`, `0x9CB0EAB2`) in kit store 0 (`+0xAB566C0`) by
//!   clearing `part + 0x60` (16 B choice list), copying `part + 0x10..+0x28` (24 B materials)
//!   and `part + 0x40` (4 B palette) from real donor grillz (`0x5E8B3D38` / `0x11E6C54D`),
//!   zeroing `record + 0x54`, and setting `record + 0x1C = 0x2071BB12` + `record + 0x20` tint.
//! - Applies optional live custom RGB tint (`set_custom_tint`) across palette-tinted grillz.
//! - Saves original bytes before every write and restores them cleanly on `unload()`.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Mutex, OnceLock};

use crate::grillz_logic::{
    self as gl, GRILL_SPECS, PART_CHOICE_LIST_OFF, PART_MAT_SET_OFF, PART_MODEL_OFF, PART_PALETTE_OFF,
    PART_STRIDE, REC_ELEM_COUNT_OFF, REC_ELEM_PTR_OFF, REC_EXTRA_ZERO_OFF, REC_STRIDE, REC_TINT_FIELD_OFF,
    REC_TINT_OFF, RVA_KIT_STORES, SWISS_GROUP_STRIDE,
};
use crate::preview_copy::{base, now_ms, rd};

const TICK_MS: u64 = 500;
/// Encoded custom tint: bit 31 = enabled, low 24 bits = packed RGB.
static CUSTOM_TINT: AtomicU32 = AtomicU32::new(0);
static FIX_TEMPLATES: AtomicBool = AtomicBool::new(true);
static DIRTY: AtomicBool = AtomicBool::new(true);
static NEXT_MS: AtomicU64 = AtomicU64::new(0);

struct SavedPatch {
    addr: usize,
    orig: Vec<u8>,
}

struct CachedRecs {
    base: usize,
    /// `(tmpl_rec, donor_rec)` for each entry in `GRILL_SPECS`.
    recs: [(Option<usize>, Option<usize>); 2],
    /// The store's records pointer, control pointer and group count when `recs` were found: the title grows or moves
    /// the store (a save load, streamed kits), so any change means the addresses are stale.
    store: (usize, usize, u32),
}

static PATCHES: OnceLock<Mutex<Vec<SavedPatch>>> = OnceLock::new();
static CACHED_RECS: OnceLock<Mutex<Option<CachedRecs>>> = OnceLock::new();
static LAST_UI_TINT_CHANGE: AtomicBool = AtomicBool::new(false);

fn patches() -> &'static Mutex<Vec<SavedPatch>> {
    PATCHES.get_or_init(|| Mutex::new(Vec::new()))
}

fn cached_recs() -> &'static Mutex<Option<CachedRecs>> {
    CACHED_RECS.get_or_init(|| Mutex::new(None))
}

fn restore_saved(addr: usize) -> bool {
    let orig = patches()
        .lock()
        .ok()
        .and_then(|list| list.iter().find(|p| p.addr == addr).map(|p| p.orig.clone()));
    if let Some(orig) = orig {
        crate::mem::write_bytes(addr, &orig)
    } else {
        false
    }
}

pub fn configure(cfg_text: &str) {
    let (cfg, warns) = gl::parse_config(cfg_text);
    for w in warns {
        crate::log(&format!("grillz: {w}"));
    }
    FIX_TEMPLATES.store(cfg.fix_templates, Relaxed);
    set_custom_tint(cfg.custom_tint);
    cac_body_pure::grillz_color::set_enabled(true, cfg.custom_tint);
    crate::log(&format!(
        "grillz: fix_templates={} custom_tint={}",
        if cfg.fix_templates { "on" } else { "off" },
        cfg.custom_tint
            .map(|c| format!("#{:02X}{:02X}{:02X}", c[0], c[1], c[2]))
            .unwrap_or_else(|| "off".to_string())
    ));
}

/// Sets or clears a live custom RGB tint override for grillz (`record + 0x20`).
pub fn set_custom_tint(rgb: Option<[u8; 3]>) {
    let encoded = match rgb {
        Some(c) => 0x8000_0000 | gl::pack_tint_rgb(c),
        None => 0,
    };
    if CUSTOM_TINT.swap(encoded, Relaxed) != encoded {
        DIRTY.store(true, Release);
    }
}

pub fn custom_tint() -> Option<[u8; 3]> {
    let v = CUSTOM_TINT.load(Relaxed);
    if v & 0x8000_0000 != 0 {
        Some(gl::unpack_tint_rgb(v))
    } else {
        None
    }
}

fn write_and_save(addr: usize, data: &[u8]) -> bool {
    if addr < 0x1_0000 || data.is_empty() {
        return false;
    }
    let mut orig = vec![0u8; data.len()];
    if !crate::mem::bytes(addr, &mut orig) {
        return false;
    }
    if orig == data {
        return true;
    }
    if !crate::mem::write_bytes(addr, data) {
        return false;
    }
    if let Ok(mut list) = patches().lock() {
        if !list.iter().any(|p| p.addr == addr) {
            list.push(SavedPatch { addr, orig });
        }
    }
    true
}

/// Restores all grillz memory patches on DLL unload.
pub fn unload() {
    if let Ok(mut c) = cached_recs().try_lock() {
        *c = None;
    }
    if let Ok(mut list) = patches().try_lock() {
        for p in list.drain(..) {
            let _ = crate::mem::write_bytes(p.addr, &p.orig);
        }
    }
}

fn read_store0(b: usize) -> Option<(usize, Vec<u8>)> {
    let stores = rd(b + RVA_KIT_STORES)?;
    let records = rd(stores + 0x10)?;
    let groups = crate::mem::u32(stores + 0x18)?;
    let ctrl = rd(stores + 0x20)?;
    if groups == 0 || groups > (1 << 20) {
        return None;
    }
    let mut buf = vec![0u8; (groups as usize) * SWISS_GROUP_STRIDE];
    if !crate::mem::bytes(ctrl, &mut buf) {
        return None;
    }
    Some((records, buf))
}

fn first_part_addr(rec_addr: usize) -> Option<(usize, u32)> {
    let count = crate::mem::u32(rec_addr + REC_ELEM_COUNT_OFF)?;
    let ptr = rd(rec_addr + REC_ELEM_PTR_OFF)?;
    if count == 0 || count > 16 {
        return None;
    }
    Some((ptr, count))
}

fn store_shape(b: usize) -> Option<(usize, usize, u32)> {
    let stores = rd(b + RVA_KIT_STORES)?;
    Some((rd(stores + 0x10)?, rd(stores + 0x20)?, crate::mem::u32(stores + 0x18)?))
}

fn resolve_recs(b: usize) -> Option<[(Option<usize>, Option<usize>); 2]> {
    let store = store_shape(b)?;
    if let Ok(guard) = cached_recs().lock() {
        if let Some(c) = guard.as_ref() {
            if c.base == b && c.store == store {
                return Some(c.recs);
            }
            // moved: the bytes patched there are no longer the records', never write them back
            if let Ok(mut list) = patches().lock() {
                list.clear();
            }
        }
    }
    let (records, swiss) = read_store0(b)?;
    let mut recs = [(None, None); 2];
    for (idx, spec) in GRILL_SPECS.iter().enumerate() {
        let tmpl = gl::find_in_swiss_groups(&swiss, spec.template_kit)
            .map(|i| records + (i as usize) * REC_STRIDE);
        let donor = gl::find_in_swiss_groups(&swiss, spec.donor_kit)
            .map(|i| records + (i as usize) * REC_STRIDE);
        recs[idx] = (tmpl, donor);
    }
    if recs.iter().any(|(t, d)| t.is_some() || d.is_some()) {
        if let Ok(mut guard) = cached_recs().lock() {
            *guard = Some(CachedRecs { base: b, recs, store });
        }
    }
    Some(recs)
}

pub fn tick() {
    if let Some(ui_rgb) = cac_body_pure::grillz_color::take_dirty() {
        set_custom_tint(ui_rgb);
        DIRTY.store(true, Release);
        LAST_UI_TINT_CHANGE.store(true, Release);
    }
    let fix = FIX_TEMPLATES.load(Relaxed);
    let tint = custom_tint();
    let ui_changed = LAST_UI_TINT_CHANGE.load(Acquire);
    if !fix && tint.is_none() && !ui_changed {
        return;
    }
    let now = now_ms();
    if !DIRTY.load(Acquire) && now < NEXT_MS.load(Relaxed) {
        return;
    }
    NEXT_MS.store(now + TICK_MS, Relaxed);

    let b = base();
    if b == 0 || crate::vise_link::save_loading(b) {
        return;
    }
    let Some(recs) = resolve_recs(b) else { return };

    let mut fixed_count = 0usize;
    for (idx, spec) in GRILL_SPECS.iter().enumerate() {
        let (tmpl_opt, donor_opt) = recs[idx];
        let Some(tmpl_rec) = tmpl_opt else {
            continue;
        };

        // Donor material + palette (from real grill kit if present, else verified spec constants).
        let (mat_bytes, pal_val) = if let Some(donor_rec) = donor_opt {
            if let Some((donor_parts, _)) = first_part_addr(donor_rec) {
                let mut m = [0u8; 24];
                if crate::mem::bytes(donor_parts + PART_MAT_SET_OFF, &mut m) {
                    let pal = crate::mem::u32(donor_parts + PART_PALETTE_OFF).unwrap_or(spec.palette);
                    (m, pal)
                } else {
                    let mut m = [0u8; 24];
                    for (i, w) in spec.real_set.iter().enumerate() {
                        m[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
                    }
                    (m, spec.palette)
                }
            } else {
                let mut m = [0u8; 24];
                for (i, w) in spec.real_set.iter().enumerate() {
                    m[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
                }
                (m, spec.palette)
            }
        } else {
            let mut m = [0u8; 24];
            for (i, w) in spec.real_set.iter().enumerate() {
                m[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
            }
            (m, spec.palette)
        };

        if fix {
            if let Some((parts_ptr, count)) = first_part_addr(tmpl_rec) {
                for p in 0..count as usize {
                    let part = parts_ptr + p * PART_STRIDE;
                    // Clear 16-byte choice list at part + 0x60.
                    let _ = write_and_save(part + PART_CHOICE_LIST_OFF, &[0u8; 16]);
                    // Validate or copy 24-byte material set at part + 0x10 and 4-byte palette at part + 0x40.
                    let model = crate::mem::u64(part + PART_MODEL_OFF).unwrap_or(spec.model);
                    let cur_mat0 = crate::mem::u64(part + PART_MAT_SET_OFF).unwrap_or(0);
                    if !gl::material_set_valid(model, cur_mat0) || cur_mat0 == 0 {
                        let _ = write_and_save(part + PART_MAT_SET_OFF, &mat_bytes);
                    }
                    let _ = write_and_save(part + PART_PALETTE_OFF, &pal_val.to_le_bytes());
                }
            }
            // Zero record + 0x54.
            let _ = write_and_save(tmpl_rec + REC_EXTRA_ZERO_OFF, &0u32.to_le_bytes());
        }

        // Apply valid tint field (+0x1C) and 3-byte tint (+0x20) when unset or custom-tinted,
        // or restore defaults when the user clicks Reset.
        if let Some(rgb) = tint {
            let _ = write_and_save(tmpl_rec + REC_TINT_FIELD_OFF, &gl::GRILL_TINT_FIELD.to_le_bytes());
            let _ = write_and_save(tmpl_rec + REC_TINT_OFF, &gl::pack_tint_rgb(rgb).to_le_bytes());
            fixed_count += 1;
            if let Some(donor_rec) = donor_opt {
                let _ = write_and_save(donor_rec + REC_TINT_FIELD_OFF, &gl::GRILL_TINT_FIELD.to_le_bytes());
                let _ = write_and_save(donor_rec + REC_TINT_OFF, &gl::pack_tint_rgb(rgb).to_le_bytes());
            }
        } else if ui_changed {
            let _ = write_and_save(tmpl_rec + REC_TINT_FIELD_OFF, &gl::GRILL_TINT_FIELD.to_le_bytes());
            let _ = write_and_save(tmpl_rec + REC_TINT_OFF, &spec.default_tint.to_le_bytes());
            if let Some(donor_rec) = donor_opt {
                let _ = restore_saved(donor_rec + REC_TINT_FIELD_OFF);
                let _ = restore_saved(donor_rec + REC_TINT_OFF);
            }
            fixed_count += 1;
        } else {
            let cur_tint = crate::mem::u32(tmpl_rec + REC_TINT_OFF).unwrap_or(0x00FF_FFFF);
            if let Some((tf, tw)) = gl::resolve_record_tint(cur_tint, spec.default_tint, None) {
                let _ = write_and_save(tmpl_rec + REC_TINT_FIELD_OFF, &tf.to_le_bytes());
                let _ = write_and_save(tmpl_rec + REC_TINT_OFF, &tw.to_le_bytes());
                fixed_count += 1;
            }
        }
    }

    let was_ui = LAST_UI_TINT_CHANGE.swap(false, AcqRel);
    if was_ui {
        gl::bump_tint_revision();
    }
    if DIRTY.swap(false, AcqRel) && fixed_count > 0 && !was_ui {
        crate::log(&format!("grillz: patched {fixed_count} template/tinted grillz records"));
    }
}

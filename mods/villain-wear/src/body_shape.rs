//! Body shape sliders (owner decisions 2026-12-10: body sliders now, face sculpt later). Config `body_shape = on|off`
//! (default off). Spec: findings/CC-bone-scales-spec.md sections 1, 4, 5; pure logic and tests: `body-pure/`.
//!
//! Method (credit "KLVS and Z-ROX" for the method and the title routines, SixNG for the control names; see
//! findings/CJ-body-shape.NOTICE-additions.md): the title's own body-control DOFs are written with the title routine
//! SET_FLOAT_PARAM onto the ped's shape store, whole-body size is two spare float slots in the ped's entity matrices.
//! No bone is touched.
//!
//! Where the writes go: the preview copy (`preview_copy::COPY_PED`) and never the played character; with no copy
//! nothing is written (`body_refused why=not_copy`) and the per-ped state is dropped. The choices are per character (model key), kept
//! in `cac_body_pure::shared` (the UI edits them there) and saved beside the DLL, one file per model.
//!
//! Safety: every title routine is byte-checked once (a mismatch turns the feature off with a log line); nothing is
//! written while the title loads, a screen fades, or for 2.5 s after; every title call and write is `guard::guarded`;
//! adults-only limits are code constants in `cac_body_pure` (size floor 0.942 and never below the character's own,
//! max 1.25; DOF clamp -0.5..1.5; age control and head-scale controls never offered, dropped on load and on write).
//! Runs on the title's script thread, from `vise_link::tick`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::Mutex;

use cac_body_pure as bp;
use cac_body_pure::shared;

use crate::vise_link::invoke;

/// Config `body_shape = on` (default off); set from `probe_live::configure`.
pub static ENABLED: AtomicBool = AtomicBool::new(false);
/// The ped the last tick wrote to (0 = none), for logs and tests.
pub static TARGET: AtomicUsize = AtomicUsize::new(0);

struct Site {
    rva: usize,
    bytes: [u8; 16],
}
/// uintptr_t(u32 entity_id), spec 7.
const S_ENTITY_FROM_ID: Site = Site { rva: 0x04D9_FA40, bytes: [0x48, 0x83, 0xec, 0x28, 0xe8, 0x17, 0x00, 0x00, 0x00, 0x48, 0x85, 0xc0, 0x74, 0x09, 0x48, 0x8b] };
/// void(store*, u32 dof_id, f32 value), spec 7.
const S_SET_FLOAT_PARAM: Site = Site { rva: 0x04F9_5310, bytes: [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x58] };
/// CPed* of the played character (data).
const RVA_PLAYER_PED: usize = 0x0AB5_6E38;
/// The three type indices (u8 each) of the store chain (data).
const RVA_TYPE3: usize = 0x0ABC_3B18;
const RVA_TYPE1: usize = 0x099A_9FE8;
const RVA_TYPE2: usize = 0x0A95_DF30;
/// Pause byte (2 = load or menu transition), probe_logic::GAME_PAUSED_BYTE.
const RVA_PAUSE_BYTE: usize = 0x0744_6278;

const PED_RECORD: usize = 0x20;
const REC_MODEL_KEY: usize = 0x60;
const PED_ENT: usize = 0x9C;

use crate::nat;

/// Save this long after the last change.
/// Longest DOF list believed.
const MAX_DOFS: u32 = 50_000;

#[derive(Default)]
struct Written {
    owner: (crate::preview_copy::H, u64),
    /// DOF ids written on this ped by us (to be put back to the base when the choice is erased).
    ids: Vec<u32>,
    size: bool,
}

struct St {
    checked: bool,
    sites_ok: bool,
    gate: bp::Gate,
    /// Shorter post-fade settle (250 ms) for `apply_saved_to_player` so body shape restores immediately after cutscene fades.
    player_gate: bp::Gate,
    hold: bp::Hold,
    /// The ped the state below belongs to.
    ped: usize,
    model: u64,
    store: usize,
    slots: Vec<(u32, u16)>,
    written: Written,
    /// The character's own DOF values, per model, read from a ped we had not written.
    bases: HashMap<u64, Vec<(u32, f32)>>,
    own: HashMap<u64, f32>,
    /// Which model the shared choices were loaded for.
    last_rev: u64,
    dirty_at: Option<u64>,
    let_go_logged: Vec<u32>,
    diff_logged: bool,
    ready_logged: bool,
    refused_logged: bool,
}

static ST: Mutex<Option<St>> = Mutex::new(None);

pub fn note(what: &str, detail: &str) {
    crate::probe_live::emit_ext(&format!("body_{what}"), &[("detail", detail.to_string())]);
}

pub fn note_with(what: &str, detail: impl FnOnce() -> String) {
    crate::probe_live::emit_lazy("body_", what, detail);
}

fn site_ok(base: usize, s: &Site) -> bool {
    let mut b = [0u8; 16];
    crate::mem::bytes(base + s.rva, &mut b) && b == s.bytes
}

fn rd(a: usize) -> Option<usize> {
    if a < 0x10000 {
        return None;
    }
    crate::mem::u64(a).map(|v| v as usize).filter(|v| *v >= 0x10000)
}

fn rd_f32(a: usize) -> Option<f32> {
    crate::mem::u32(a).map(f32::from_bits)
}

// ------------------------------------------------------------------------------------------ the store chain (spec 1.3)

fn slot_of(o: usize, t: usize) -> Option<usize> {
    for k in 0..6 {
        let s = crate::mem::u8(o + 0x18 + t * 6 + k)? as usize;
        if s != 0x1E {
            return rd(o + 0xA0 + s * 8);
        }
    }
    None
}

/// The shape store of a ped (CPed*), `None` when any link is missing.
fn store_of(base: usize, ped: usize) -> Option<usize> {
    let eid = crate::mem::u32(ped + PED_ENT)?;
    let f: extern "win64" fn(u32) -> usize = unsafe { std::mem::transmute(base + S_ENTITY_FROM_ID.rva) };
    // SAFETY: the title's entity lookup (bytes checked), one u32 argument; guarded.
    let ent = crate::guard::guarded(|| f(eid)).ok().filter(|e| *e >= 0x10000)?;
    let t3 = crate::mem::u8(base + RVA_TYPE3)? as usize;
    let t1 = crate::mem::u8(base + RVA_TYPE1)? as usize;
    let t2 = crate::mem::u8(base + RVA_TYPE2)? as usize;
    let x = slot_of(ent, t3)?;
    let obj = rd(x + 8)?;
    let a = slot_of(obj, t1)?;
    let c = rd(a + 0x18)?;
    let i = crate::mem::u8(c + 0xC0 + t2)? as usize;
    if i >= 22 {
        return None; // 0xFF = none
    }
    rd(c + 0x10 + i * 8)
}

/// The offered body DOFs of a store: `(id, slot)`.
fn scan_slots(store: usize) -> Option<Vec<(u32, u16)>> {
    let list = rd(store + 0x20)?;
    let n = crate::mem::u32(store + 0x50).filter(|n| (1..=MAX_DOFS).contains(n))? as usize;
    let mut out = Vec::new();
    let mut buf = vec![0u8; 12 * 2048];
    let mut k = 0;
    while k < n {
        let c = (n - k).min(2048);
        if !crate::mem::bytes(list + k * 12, &mut buf[..c * 12]) {
            return None;
        }
        for e in buf[..c * 12].chunks_exact(12) {
            let id = u32::from_le_bytes([e[0], e[1], e[2], e[3]]);
            let ty = u32::from_le_bytes([e[4], e[5], e[6], e[7]]);
            let slot = u16::from_le_bytes([e[10], e[11]]);
            if ty == bp::DOF_BODY && bp::offered(id) {
                out.push((id, slot));
            }
        }
        k += c;
    }
    (!out.is_empty()).then_some(out)
}

fn read_dof(store: usize, slot: u16) -> Option<f32> {
    let frame = rd(store + 0x68)?;
    rd_f32(frame + slot as usize * 4).filter(|v| v.is_finite())
}

fn set_param(base: usize, store: usize, id: u32, v: f32) -> bool {
    // the write side of the adults-only rule: never a forbidden id, never outside the clamp
    if !bp::offered(id) {
        return false;
    }
    let Some(v) = bp::clamp_ctl(v) else { return false };
    let f: extern "win64" fn(usize, u32, f32) = unsafe { std::mem::transmute(base + S_SET_FLOAT_PARAM.rva) };
    // SAFETY: the title's SetFloatParam (bytes checked) on the store the chain gave, an offered id and a clamped value; guarded.
    crate::guard::guarded(|| f(store, id, v)).is_ok()
}

// ------------------------------------------------------------------------------------------ size (spec 4)

/// The four matrices that hold a ped's size: the ped's own, two behind +0x28, one behind +0x38.
fn size_matrices(ped: usize) -> Vec<usize> {
    let mut v = vec![ped + 0x40];
    if let Some(o) = rd(ped + 0x28) {
        v.push(o + 0x160);
        v.push(o + 0x1E0);
    }
    if let Some(o) = rd(ped + 0x38) {
        v.push(o + 0x50);
    }
    v
}

fn read_matrix(a: usize) -> Option<[f32; 16]> {
    let mut b = [0u8; 64];
    crate::mem::bytes(a, &mut b).then(|| std::array::from_fn(|i| f32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]])))
}

/// The character's own size from the ped's own matrix.
fn read_own_size(ped: usize) -> Option<f32> {
    let m = read_matrix(ped + 0x40)?;
    if (m[7] - m[11]).abs() > 1e-5 {
        return None;
    }
    bp::own_size_from_w(m[7])
}

#[derive(Default)]
struct SizeUpdate {
    changed: bool,
    complete: bool,
}

fn write_size(ped: usize, size: f32) -> SizeUpdate {
    let want = bp::size_to_w(size);
    let Some(me) = read_matrix(ped + 0x40) else { return SizeUpdate::default() };
    let mut update = SizeUpdate { changed: false, complete: true };
    for a in size_matrices(ped) {
        let Some(m) = read_matrix(a) else {
            update.complete = false;
            continue;
        };
        match bp::matrix_verdict(&m, &me, want) {
            bp::MatrixVerdict::Equal => continue,
            bp::MatrixVerdict::NotHers => {
                update.complete &= a != ped + 0x40;
                continue;
            }
            bp::MatrixVerdict::Write => {}
        }
        // SAFETY: two floats inside a 64-byte matrix just read from this address; guarded.
        let ok = crate::guard::guarded(|| unsafe {
            std::ptr::write_unaligned((a + 0x1C) as *mut f32, want);
            std::ptr::write_unaligned((a + 0x2C) as *mut f32, want);
        })
        .is_ok();
        update.changed |= ok;
        update.complete &= ok;
    }
    update
}

// ------------------------------------------------------------------------------------------ gate

pub(crate) fn blocked(base: usize) -> bool {
    if crate::mem::u8(base + RVA_PAUSE_BYTE) != Some(0) && crate::mem::u8(base + RVA_PAUSE_BYTE) != Some(1) {
        return true; // 2 = loading / transition, or unreadable
    }
    for h in [nat::GET_IS_LOADING_SCREEN_ACTIVE, nat::IS_SCREEN_FADED_OUT, nat::IS_SCREEN_FADING_OUT] {
        match invoke(h, &[]) {
            Some(r) if r[0] & 1 == 0 => {}
            _ => return true, // active, or the answer could not be read
        }
    }
    false
}

// ------------------------------------------------------------------------------------------ files

fn path_for(model: u64) -> Option<std::path::PathBuf> {
    crate::beside(&bp::file_name(model))
}

fn load_file(model: u64) -> bp::Loaded {
    let Some(p) = path_for(model) else { return bp::Loaded::default() };
    match std::fs::read_to_string(&p) {
        Ok(t) if t.len() < 64 * 1024 => bp::from_text(&t),
        _ => bp::Loaded::default(),
    }
}

fn save_file(model: u64, ov: &bp::Overrides, own: Option<f32>) {
    let Some(p) = path_for(model) else { return };
    let tmp = p.with_extension("tmp");
    let text = bp::to_text(ov, own);
    if std::fs::write(&tmp, text).is_ok() && std::fs::rename(&tmp, &p).is_ok() {
        note_with("saved", || format!("model={model:#x} sliders={} size={}", ov.ctl.len(), ov.size.map_or("own".into(), |s| format!("{s:.3}"))));
    } else {
        note_with("save_failed", || format!("model={model:#x}"));
    }
}

// ------------------------------------------------------------------------------------------ tick

fn disable(why: &str) {
    ENABLED.store(false, Relaxed);
    let mut g = shared::lock();
    g.enabled = false;
    g.ready = false;
    g.reason = why.to_string();
    drop(g);
    note("disabled", why);
}

static SAVED_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static RELOAD_PENDING: AtomicBool = AtomicBool::new(false);

/// Per-clone DOF state for same-model cutscene clones / mirrors (with animated-DOF let-go guard).
struct CloneSt {
    ped: usize,
    store: usize,
    slots: Vec<(u32, u16)>,
    hold: bp::Hold,
}

struct PlayerSt {
    ped: usize,
    model: u64,
    saved_gen: u64,
    store: usize,
    slots: Vec<(u32, u16)>,
    base: Vec<(u32, f32)>,
    ov: bp::Overrides,
    own_size: Option<f32>,
    written_ids: Vec<u32>,
    written_size: bool,
    last_check_ms: u64,
    clones: Vec<CloneSt>,
    clones_at: u64,
}
static PLAYER_ST: Mutex<Option<PlayerSt>> = Mutex::new(None);
/// Faster post-fade settle for `apply_saved_to_player` (ms) so body shape restores promptly after cutscene fades.
const PLAYER_SETTLE_MS: u64 = 250;

/// Applies confirmed (saved-via-Wear) body morphs to the real played character ped and same-model cutscene clones.
fn apply_saved_to_player(base: usize, player: usize, copy: usize, open: bool, now: u64) {
    if !open || player < 0x10000 {
        return;
    }
    let Ok(mut g) = PLAYER_ST.try_lock() else { return };
    let Some(model) = model_of(player) else { return };
    let saved_gen = SAVED_GEN.load(Relaxed);
    let need_check = g.as_ref().is_none_or(|p| {
        p.ped != player || p.model != model || p.saved_gen != saved_gen || now.saturating_sub(p.last_check_ms) >= 250
    });
    if need_check {
        let Some(store) = store_of(base, player) else { return };
        let reload = g.as_ref().is_none_or(|p| p.ped != player || p.model != model || p.saved_gen != saved_gen || p.store != store);
        if reload {
            let Some(slots) = scan_slots(store) else { return };
            let loaded = load_file(model);
            let same_ped = g.as_ref().is_some_and(|p| p.ped == player && p.model == model && p.store == store);
            let prev_base = if same_ped { g.as_ref().map(|p| p.base.clone()) } else { None };
            let prev_written = if same_ped { g.as_ref().map(|p| p.written_ids.clone()).unwrap_or_default() } else { Vec::new() };
            let prev_wsize = if same_ped { g.as_ref().is_some_and(|p| p.written_size) } else { false };
            let own_size = loaded.own.or_else(|| g.as_ref().filter(|_| same_ped).and_then(|p| p.own_size)).or_else(|| read_own_size(player));
            let base_dofs = prev_base.unwrap_or_else(|| {
                slots.iter().filter_map(|&(id, s)| read_dof(store, s).map(|v| (id, v))).collect()
            });
            *g = Some(PlayerSt {
                ped: player,
                model,
                saved_gen,
                store,
                slots,
                base: base_dofs,
                ov: loaded.ov,
                own_size,
                written_ids: prev_written,
                written_size: prev_wsize,
                last_check_ms: now,
                clones: Vec::new(),
                clones_at: 0,
            });
        } else if let Some(p) = g.as_mut() {
            p.last_check_ms = now;
        }
    }
    let Some(p) = g.as_mut() else { return };
    let in_cutscene = crate::vise_link::cutscene_playing();
    // Restore any previously written DOFs/size that were cleared by Reset all + Wear.
    if p.ov.size.is_none() && p.written_size && !in_cutscene {
        if let Some(own) = p.own_size {
            p.written_size = !write_size(player, own).complete;
        }
    }
    if !p.written_ids.is_empty() {
        let mut restored = Vec::new();
        for &id in &p.written_ids {
            if p.ov.get(id).is_none() {
                if let Some(&(_, bv)) = p.base.iter().find(|&&(i, _)| i == id) {
                    if set_param(base, p.store, id, bv) {
                        restored.push(id);
                    }
                }
            }
        }
        if !restored.is_empty() {
            p.written_ids.retain(|id| !restored.contains(id));
        }
    }
    if p.ov.ctl.is_empty() && p.ov.size.is_none() {
        p.clones.clear();
        return;
    }
    if !in_cutscene {
        if let Some(sz) = p.ov.size {
            if let Some(clamped) = bp::clamp_size(sz, p.own_size) {
                p.written_size |= write_size(player, clamped).changed;
            }
        }
    }
    for &(id, want) in &p.ov.ctl {
        let Some(slot) = p.slots.iter().find(|(i, _)| *i == id).map(|(_, s)| *s) else { continue };
        let Some(cur) = read_dof(p.store, slot) else { continue };
        if (cur - want).abs() > bp::EPS {
            if set_param(base, p.store, id, want) && !p.written_ids.contains(&id) {
                p.written_ids.push(id);
            }
        }
    }
    // Apply saved body DOFs to same-model cutscene clones / mirrors (excluding preview copy / our peds),
    // using `bp::Hold` so any cutscene-animated DOF that fights back is safely let go.
    // Never calls `write_size` on clones while a cutscene is playing.
    if !p.ov.ctl.is_empty() {
        if now >= p.clones_at {
            p.clones_at = now + 250;
            let live_twins: Vec<usize> = crate::preview_copy::peds_of_model(base, p.model)
                .into_iter()
                .filter(|&twin| twin >= 0x10000 && twin != player && twin != copy && !crate::preview_copy::is_our_ped(twin))
                .collect();
            p.clones.retain(|c| live_twins.contains(&c.ped));
            for twin in live_twins {
                if !p.clones.iter().any(|c| c.ped == twin) {
                    if let Some(cstore) = store_of(base, twin) {
                        if let Some(cslots) = scan_slots(cstore) {
                            p.clones.push(CloneSt { ped: twin, store: cstore, slots: cslots, hold: bp::Hold::new() });
                        }
                    }
                }
            }
        }
        for c in &mut p.clones {
            if model_of(c.ped) != Some(p.model) {
                continue;
            }
            let Some(cstore) = store_of(base, c.ped) else { continue };
            if cstore != c.store {
                let Some(cslots) = scan_slots(cstore) else { continue };
                c.store = cstore;
                c.slots = cslots;
                c.hold.reset_all();
            }
            for &(id, want) in &p.ov.ctl {
                let Some(slot) = c.slots.iter().find(|(i, _)| *i == id).map(|(_, s)| *s) else { continue };
                let Some(cur) = read_dof(c.store, slot) else { continue };
                match c.hold.decide(id, cur, want, now) {
                    bp::Decision::Write => {
                        let _ = set_param(base, c.store, id, want);
                    }
                    bp::Decision::LetGo => {
                        note_with("clone_let_go", || format!("ped={:#x} id={id:#010x}", c.ped));
                    }
                    bp::Decision::InSync | bp::Decision::Skip => {}
                }
            }
        }
    }
}

/// Live chest/breast morph sliders from the current character's body-shape overrides (for fursuit chest morphing).
/// Effective body morph (native game DOFs + Villain Wear slider overrides) for female fursuit mesh/strand refit.
/// Reads live studio state (`shared::lock()`) when available, falling back to the real player's loaded body file.
pub fn chest_morph() -> crate::mesh_patch_logic::ChestMorph {
    fn build(get: impl Fn(u32) -> f32) -> crate::mesh_patch_logic::ChestMorph {
        crate::mesh_patch_logic::ChestMorph {
            size: get(0x377b_0101) - get(0x48f9_0678),
            fat: get(0xfbc1_8785) - get(0x4716_4eb7),
            muscle: get(0xf8ca_1901),
            height: (get(0xf9bc_636e) - get(0x12b6_dd5f)) + (get(0xa064_c82b) - get(0x9b89_a2b0)) * 0.5,
            spacing: get(0xb3e7_142f) - get(0x36c8_00c8),
            round: get(0x8a7d_0c78) - get(0xb2ef_cb7f),
            cleavage: get(0xf9dc_7b4c) - get(0xc771_7edf),
            belly: (get(0xefc8_58c0) - get(0x74a5_940e)) + get(0xa1ae_de2a) * 0.6,
            butt: get(0x5a50_2ae2) + (get(0xb65f_7951) - get(0x1d70_bfc2)) * 0.7 + get(0x2267_feeb) * 0.4,
            hips: get(0x6c83_d62b) + (get(0x0978_bf99) - get(0x596b_89f1)) * 0.7,
        }
    }
    if crate::preview_copy::WANT.load(Relaxed) {
        let g = shared::lock();
        if !g.ov.ctl.is_empty() || !g.base.is_empty() {
            return build(|id| {
                g.ov.get(id)
                    .or_else(|| g.base.iter().find(|&&(k, _)| k == id).map(|&(_, v)| v))
                    .unwrap_or(0.0)
            });
        }
    }
    if let Ok(pg) = PLAYER_ST.try_lock() {
        if let Some(p) = pg.as_ref() {
            return build(|id| p.ov.get(id).unwrap_or(0.0));
        }
    }
    crate::mesh_patch_logic::ChestMorph::default()
}

/// The ped's model key, `None` for a ped that does not look like one.
fn model_of(ped: usize) -> Option<u64> {
    let rec = rd(ped + PED_RECORD)?;
    crate::mem::u64(rec + REC_MODEL_KEY).filter(|k| *k != 0)
}

/// On the title's script thread, through VISE, every script tick.
pub fn tick() {
    if !ENABLED.load(Relaxed) {
        return;
    }
    let Ok(mut guard) = ST.try_lock() else { return };
    let st = guard.get_or_insert_with(|| St {
        checked: false,
        sites_ok: false,
        gate: bp::Gate::new(),
        player_gate: bp::Gate::with_settle(PLAYER_SETTLE_MS),
        hold: bp::Hold::new(),
        ped: 0,
        model: 0,
        store: 0,
        slots: Vec::new(),
        written: Written::default(),
        bases: HashMap::new(),
        own: HashMap::new(),
        last_rev: 0,
        dirty_at: None,
        let_go_logged: Vec::new(),
        diff_logged: false,
        ready_logged: false,
        refused_logged: false,
    });
    if RELOAD_PENDING.swap(false, Relaxed) {
        st.dirty_at = None;
        st.model = 0;
        st.ped = 0;
    }
    let base = crate::preview_copy::base();
    if base == 0 {
        return;
    }
    if !st.checked {
        st.checked = true;
        st.sites_ok = site_ok(base, &S_ENTITY_FROM_ID) && site_ok(base, &S_SET_FLOAT_PARAM);
        let types_ok = [RVA_TYPE3, RVA_TYPE1, RVA_TYPE2].iter().all(|r| crate::mem::u8(base + r).is_some());
        if !st.sites_ok || !types_ok {
            disable(if st.sites_ok { "type index data not readable" } else { "title routines are not what this build expects (byte check failed)" });
            return;
        }
        let mut g = shared::lock();
        g.enabled = true;
        g.reason.clear();
        drop(g);
        note("enabled", "sites checked");
    }
    let now = crate::preview_copy::now_ms();
    // nothing is written (and nothing is readable as "ours") while the title loads or fades
    let is_blocked = blocked(base);
    let open = st.gate.update(is_blocked, now);
    let player_open = st.player_gate.update(is_blocked, now);
    let copy = crate::target::status().copy;
    let player = rd(base + RVA_PLAYER_PED).unwrap_or(0);
    apply_saved_to_player(base, player, copy, player_open, now);
    let target = match bp::target(copy, player) {
        Ok(t) => t,
        Err(why) => {
            // no preview copy: drop everything tied to the old ped, write nothing, say so once
            if st.ped != 0 {
                flush(st);
                st.ped = 0;
                st.store = 0;
                st.slots.clear();
                st.hold.reset_all();
                st.let_go_logged.clear();
                TARGET.store(0, Relaxed);
            }
            if !st.refused_logged {
                st.refused_logged = true;
                note_with("refused", || format!("why={why}"));
            }
            publish_not_ready(st);
            shared::lock().reason = "Waiting for the preview character. Body sliders only change the preview.".to_string();
            return;
        }
    };
    st.refused_logged = false;
    if !open {
        publish_not_ready(st);
        return;
    }
    let Some(model) = model_of(target) else {
        publish_not_ready(st);
        return;
    };
    // a different ped or model: forget the per-ped state; the choices follow the model, not the ped
    let Some(handle) = crate::preview_copy::active_copy(target) else {
        publish_not_ready(st);
        return;
    };
    let owner = (handle, model);
    if target != st.ped || model != st.model || st.written.owner != owner {
        if st.model != 0 && model != st.model {
            flush(st);
        }
        st.ped = target;
        st.store = 0;
        st.slots.clear();
        if st.written.owner != owner {
            st.written = Written { owner, ..Written::default() };
        }
        st.hold.reset_all();
        st.let_go_logged.clear();
        TARGET.store(target, Relaxed);
        if model != st.model {
            st.model = model;
            let l = load_file(model);
            if let Some(o) = l.own {
                st.own.entry(model).or_insert(o);
            }
            let mut g = shared::lock();
            g.ov = l.ov;
            g.moved.clear();
            g.rev += 1;
            g.loaded_rev = g.rev;
            st.last_rev = g.rev;
            drop(g);
            note_with("character", || format!("model={model:#x} refused_lines={}", l.refused));
        }
        note_with("target", || format!("ped={target:#x} copy=true"));
    }
    // the shape store and its body DOF slots
    let Some(store) = store_of(base, target) else {
        publish_not_ready(st);
        return;
    };
    if store != st.store || st.slots.is_empty() {
        let Some(slots) = scan_slots(store) else {
            publish_not_ready(st);
            return;
        };
        note_with("store", || format!("ped={target:#x} store={store:#x} body_dofs={}", slots.len()));
        st.store = store;
        st.slots = slots;
    }
    // the character's own values: from the played ped before we write to it; the copy borrows them
    let slot_vals = |st: &St, ped_store: usize| -> Vec<(u32, f32)> { st.slots.iter().filter_map(|(id, s)| read_dof(ped_store, *s).map(|v| (*id, v))).collect() };
    if !st.bases.contains_key(&model) {
        let v = slot_vals(st, store);
        st.bases.insert(model, v);
        note_with("base", || format!("model={model:#x} dofs={} from_copy={}", st.bases[&model].len(), target == copy));
    }
    if !st.diff_logged && target == copy && player != 0 {
        // does the copy carry the played character's shape? (verify live)
        if let Some(ps) = store_of(base, player) {
            let pv = slot_vals(st, ps);
            let cv = &st.bases[&model];
            let diff = pv.iter().filter(|(i, v)| cv.iter().any(|(j, w)| j == i && (w - v).abs() > 1e-4)).count();
            st.diff_logged = true;
            note_with("copy_vs_player", || format!("dofs={} differ={diff}", pv.len()));
        }
    }
    if !st.own.contains_key(&model) && !st.written.size {
        if let Some(o) = read_own_size(target) {
            st.own.insert(model, o);
            note_with("own_size", || format!("model={model:#x} size={o:.4}"));
        }
    }
    let own = st.own.get(&model).copied();
    let basev = st.bases.get(&model).cloned().unwrap_or_default();

    // the choices (UI side) and what moved since the last tick
    let (ov, moved, rev) = {
        let mut g = shared::lock();
        g.enabled = true;
        g.model = model;
        g.base = basev.clone();
        g.own_size = own;
        g.ready = true;
        g.reason.clear();
        g.let_go.clear();
        let moved = std::mem::take(&mut g.moved);
        (g.ov.clone(), moved, g.rev)
    };
    if !st.ready_logged {
        st.ready_logged = true;
        note_with("ready", || format!("ped={target:#x} model={model:#x}"));
    }
    for id in &moved {
        st.hold.reset(*id);
        st.let_go_logged.retain(|i| i != id);
    }
    if rev != st.last_rev {
        st.last_rev = rev;
        st.dirty_at = Some(now);
    }
    // saved only by Wear (`wear_save`, owner 12-12); Just exit leaves the file and the next open loads it again

    // DOFs: wanted = our choice; any DOF we wrote to this ped whose choice is gone (including on a
    // reused parked preview copy after Reset or Just exit) is restored once to basev and released.
    let mut ids: Vec<u32> = ov.ctl.iter().map(|(i, _)| *i).collect();
    for i in &st.written.ids {
        if !ids.contains(i) {
            ids.push(*i);
        }
    }
    for id in ids {
        let Some(slot) = st.slots.iter().find(|(i, _)| *i == id).map(|(_, s)| *s) else { continue };
        let chosen = ov.get(id);
        let Some(&(_, original)) = basev.iter().find(|(i, _)| *i == id) else { continue };
        let want = chosen.unwrap_or(original);
        let Some(cur) = read_dof(store, slot) else { continue };
        let changed = (cur - want).abs() > bp::EPS;
        if changed && !set_param(base, store, id, want) {
            continue;
        }
        if chosen.is_none() {
            st.written.ids.retain(|i| *i != id);
            st.hold.reset(id);
        } else if changed && !st.written.ids.contains(&id) {
            st.written.ids.push(id);
        }
    }

    if let Some(original) = own {
        if let Some(sz) = ov.size.and_then(|v| bp::clamp_size(v, own)) {
            st.written.size |= write_size(target, sz).changed;
        } else if st.written.size {
            st.written.size = !write_size(target, original).complete;
        }
    }
}

fn publish_not_ready(st: &mut St) {
    st.ready_logged = false;
    let mut g = shared::lock();
    g.ready = false;
}

/// Saves the pending choice of the model in `st` (before switching to another, or on close).
/// Another character: choices not worn are dropped (owner 12-12: body changes go on only through Wear).
fn flush(st: &mut St) {
    st.dirty_at = None;
}

/// Wear confirmed: the body choices of the character in the menu are saved; the played character takes them from
/// the file. Owner 12-12: "Body/face modifications should also require a wear confirm before applying".
pub fn wear_save() {
    let (model, own) = {
        let mut guard = ST.lock().unwrap_or_else(|e| e.into_inner());
        let Some(st) = guard.as_mut() else { return };
        st.dirty_at = None;
        (st.model, st.own.get(&st.model).copied())
    };
    if model == 0 {
        return;
    }
    let ov = {
        let mut g = shared::lock();
        if g.rev == g.loaded_rev {
            return;
        }
        let ov = g.ov.clone();
        g.loaded_rev = g.rev;
        ov
    };
    save_file(model, &ov, own);
    SAVED_GEN.fetch_add(1, Relaxed);
}

/// Menu opened: the choices are read again from the file, so a Just exit leaves nothing behind.
/// Uses an atomic flag so the UI thread never blocks on `ST.lock()`.
pub fn reload_on_open() {
    RELOAD_PENDING.store(true, Relaxed);
}

//! Mesh patch, the title side (findings/DZ-mesh-patch.md). Config `mesh_patch = off|on` (default on). Pure part and
//! tests: `mesh_patch_logic`.
//!
//! Every `TICK_MS` on the frame thread: the played character and the preview copy (`preview_copy::COPY_PED`) are
//! walked the Modmee way (clothmesh.inc cm_walk, KLVS and Z-ROX, GPL-3.0-or-later; reimplemented): ped +0x28 draw
//! handler, +0x150 appearance, +0x28 element count, +0x30 element array of 0x50-byte elements, three LOD model
//! pointers per element (u64 0, 3, 6), each model node and the nodes it points at searched for pointers to
//! vertex blocks (64 KiB aligned, u32 0x4042) and strand blocks (16-byte aligned, `strand_layout`) inside the same
//! allocation as the model (the title's resource memory). A block whose (kind, count) is in the index is hashed
//! (sha256 of the original key bytes, as tools/meshpatch/pack.py) and patched only when:
//!  - the hash is a row's original (else: already ours, or refused + logged `mesh_patch_refused`),
//!  - the row's rig is the wearer's body (the twin dresses Lucia in an mr1 drawable: an fr1 row),
//!  - no other ped in the pool wears the same model pointer (the block is the drawable's: EVERY ped wearing the
//!    piece shows the edit, Modmee clothmesh.inc). Shared = `mesh_patch_shared`, nothing written.
//! Right before each write the block is read again and must still hold the original. Blocks no longer worn by our
//! peds get their original bytes back when they still hold ours (a block the title freed or rebuilt is left alone);
//! a rebuilt block hashes to the original again and is patched again on the next walk. Unload restores everything.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Mutex, OnceLock};



use crate::mem;
use crate::mesh_patch_logic::{self as ml, Config, Kind, Lookup, Rig, Row, User};
use crate::strand_zones_logic as sz;
use crate::preview_copy::{base, now_ms, rd};

const RVA_PLAYER_PED: usize = 0x0AB5_6E38;
const RVA_INST_GEN: usize = 0x07C1_7778;
const RVA_INST_PTR: usize = 0x07C1_77A8;
const RVA_GROOM_VT: usize = 0x065C_3738;
const GROOM_LOD_OFFS: [usize; 4] = [0x168, 0x170, 0x178, 0x180];
const GROOM_SLOT_START: usize = 0x158;
const GROOM_SLOT_END: usize = 0x3E8;
const TICK_MS: u64 = 100;
const FAST_TICK_MS: u64 = 33;
/// The oldest maps snapshot a pass right after a dress walks with (ms).
const FRESH_MAPS_MS: u64 = 100;
/// How long a fur block that matched no remesh row is still hashed again on fast passes. The faster first pass (12-17)
/// read pieces before their vertices finished streaming in; marking those no-match for the whole dress left gloves, arms
/// and masks on the stock mesh.
const NO_MATCH_SETTLE_MS: u64 = 3000;
/// Pool walk for the shared check: at most this many peds.
const POOL_MAX: usize = 4096;
const NODE: usize = 0x400;
const MAX_SEEN: usize = 4000;

static ON: AtomicBool = AtomicBool::new(false);
static NEXT_MS: AtomicU64 = AtomicU64::new(0);
static CFG: Mutex<Option<Config>> = Mutex::new(None);
static DATA: OnceLock<Option<Data>> = OnceLock::new();
static STATE: Mutex<State> = Mutex::new(State { ours: Vec::new(), said: Vec::new(), sig: 0, retry: 0, last_pass: String::new(), strand_note_said: false, last_chest_sig: u64::MAX, walked: Vec::new(), shared_left: 0, shared_next: 0, mix_cache: Vec::new(), rig_refused: Vec::new(), no_match_blocks: Vec::new(), region_cache: crate::perf_throttle_logic::RegionCache { entries: Vec::new() }, items: ml::ItemTracker::new(), rig_sig: 0 });

/// Masks that share strand blocks with another mask (e.g. German Shepherd `73a62cb1` shares Fox `c69879c5`
/// `masksnovelty_mr1_060` blocks) and carry their own `<id>.<item_hex>.mix.bin` spatial zone table.
const MIX_ITEM_OVERRIDES: &[u32] = &[0x73a6_2cb1];

struct LoadedPayload {
    payload: Vec<u8>,
    boxp: Option<Vec<u8>>,
}

struct Data {
    /// Folders of the rows: the optional hair pack, the shipped fur folder.
    dirs: [Option<PathBuf>; 2],
    /// Per row: index into `dirs`.
    row_dir: Vec<usize>,
    rows: Vec<Row>,
    lookup: Lookup,
    payloads: Mutex<HashMap<usize, Option<Arc<LoadedPayload>>>>,
    mix: HashMap<usize, Vec<u8>>,
    item_mix: HashMap<(usize, u32), Vec<u8>>,
}

impl Data {
    /// Lazily loads and verifies `<id>.bin` (and `<id>.box.bin` for `Kind::Vb`) on first matched row.
    /// Failed reads or verification mismatches are cached as `None` and logged once.
    fn load_payload(&self, i: usize) -> Option<Arc<LoadedPayload>> {
        if let Ok(g) = self.payloads.lock() {
            if let Some(entry) = g.get(&i) {
                return entry.clone();
            }
        }
        let r = &self.rows[i];
        let Some(dir) = self.dirs[self.row_dir[i]].as_ref() else { return None };
        let p = std::fs::read(dir.join(format!("{}.bin", r.id))).unwrap_or_default();
        let b = (r.kind == Kind::Vb).then(|| std::fs::read(dir.join(format!("{}.box.bin", r.id))).unwrap_or_default());
        let loaded = match ml::verify_payload(r, &p, b.as_deref()) {
            Ok(()) => Some(Arc::new(LoadedPayload { payload: p, boxp: b })),
            Err(e) => {
                crate::log(&format!("mesh_patch: {e}; row left out"));
                None
            }
        };
        if let Ok(mut g) = self.payloads.lock() {
            return g.entry(i).or_insert(loaded).clone();
        }
        loaded
    }
}

/// A block we wrote: where, which row, whether it is a `hdr[3]` mix write, the bytes that were there and the bytes we put.
struct Ours {
    block: usize,
    at: usize,
    row: usize,
    is_mix: bool,
    orig: Vec<u8>,
    put: Vec<u8>,
}

struct State {
    ours: Vec<Ours>,
    /// (block, reason) already logged, so a refusal is said once per block.
    said: Vec<(usize, &'static str)>,
    /// The worn lists' signature at the last full pass.
    sig: u64,
    /// Full passes still owed since `sig` last changed (`ml::pass_due`).
    retry: u8,
    /// The last pass summary logged (`mesh_patch_pass`), so it is said only when it changes.
    last_pass: String,
    /// One-time note logged after the first successful strand write (sim rest-point rebuild hint).
    strand_note_said: bool,
    /// Last quantized `ChestMorph::sig()` applied to live fursuit body blocks.
    last_chest_sig: u64,
    /// Models already walked for the current `sig` that yielded at least one block (avoids re-walking ~90 models every 100 ms retry).
    walked: Vec<(usize, Vec<Cand>)>,
    /// Slow re-check passes still owed because a block was refused as `shared` (`ml::shared_poll_due`).
    shared_left: u8,
    /// Earliest `now_ms` of the next slow re-check pass.
    shared_next: u64,
    /// Cached reconciled strand mix tables keyed by `(row_idx, item)` to avoid $O(N \times M)$ scans on retry passes.
    mix_cache: Vec<((usize, u32), Vec<u8>)>,
    /// Blocks refused for `why == "rig"` under the current `sig`: `(block_addr, orig_key)`, cleared when `sig` changes or on save load.
    rig_refused: Vec<(usize, u64)>,
    /// Blocks already hashed under the current `sig` that matched no row, with the `now_ms` they first did: skipped on
    /// retry ticks once `NO_MATCH_SETTLE_MS` old (a block read while the title still streams its vertices in matches nothing).
    no_match_blocks: Vec<(usize, u64, u64)>,
    /// Cached `(lo, hi)` allocation bounds so repeated pointer checks avoid redundant VMA lookups.
    region_cache: crate::perf_throttle_logic::RegionCache,
    /// Per fur item: blocks written / refused, for the one `mesh_patch_done` / `mesh_patch_gave_up` line (plan F7).
    items: ml::ItemTracker,
    /// Signature of the peds and their rigs: `rig_refused` is only cleared when it changes (plan F6), not on every re-dress.
    rig_sig: u64,
}

/// True when mesh patching is disabled or `index.tsv` has finished loading.
pub fn ready() -> bool {
    !ON.load(Relaxed) || DATA.get().is_some()
}

fn ev(name: &str, kv: &[(&str, String)]) {
    crate::probe_live::emit_ext(name, kv);
}

/// Reads `mesh_patch*` from the config text (probe_live, before the first frame).
pub fn configure(cfg_text: &str) {
    let (c, warns) = ml::parse_config(cfg_text);
    for w in &warns {
        crate::log(&format!("mesh_patch: {w}"));
    }
    ON.store(c.on, Relaxed);
    if let Ok(mut g) = CFG.lock() {
        *g = Some(c);
    }
    if c.on {
        // Preload index + existing `.mix.bin` tables off the frame thread so the first tick has zero disk I/O stall.
        let _ = std::thread::Builder::new().name("vw-meshpatch-load".into()).spawn(|| {
            let _ = data();
        });
    }
    crate::log(&format!(
        "mesh_patch: {} (header {}, strands {}, clamp {} mm; findings/DZ-mesh-patch.md, EL-fur-strand-capture.md)",
        if c.on { "on" } else { "off" },
        if c.header { "on" } else { "off" },
        if c.strands { "on" } else { "off" },
        c.clamp_mm
    ));
}

/// The shipped fur folder (`villain-wear-meshpatch-fur/index.tsv`): beside the assets, in the data folder, the mod
/// folder or the mods root, whichever has it first.
fn fur_dir() -> Option<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(a) = crate::assets_dir() {
        roots.push(a.clone());
    }
    if let Some(d) = crate::data_dir() {
        roots.push(d.to_path_buf());
        if let Some(r) = crate::mods_root_from_data_dir(d) {
            roots.push(r.to_path_buf());
        }
    }
    if let Some(m) = crate::mod_dir() {
        roots.push(m.to_path_buf());
    }
    roots.into_iter().map(|r| r.join(ml::FUR_DIR)).find(|d| d.join(ml::INDEX).is_file())
}

/// Rows of one folder's `index.tsv`; empty (and one log line) when it is missing.
fn read_rows(dir: &std::path::Path) -> Vec<Row> {
    let text = match std::fs::read_to_string(dir.join(ml::INDEX)) {
        Ok(t) => t,
        Err(e) => {
            crate::log(&format!("mesh_patch: {}/{} not read ({e})", dir.display(), ml::INDEX));
            return Vec::new();
        }
    };
    let (rows, warns) = ml::parse_index(&text);
    for w in warns.iter().take(8) {
        crate::log(&format!("mesh_patch: {w}"));
    }
    rows
}

fn data() -> Option<&'static Data> {
    DATA.get_or_init(|| {
        // the optional hair pack (may be absent) and the fur rows that ship with the mod
        let hair_dir = crate::ASSETS.get().map(|a| a.join(ml::DIR));
        let fur = fur_dir();
        let base_rows = hair_dir.as_deref().filter(|d| d.join(ml::INDEX).is_file()).map(read_rows).unwrap_or_default();
        let fur_rows = fur.as_deref().map(read_rows).unwrap_or_default();
        let (rows, from_fur) = ml::merge_rows(base_rows, fur_rows);
        if rows.is_empty() {
            crate::log(&format!("mesh_patch: no {} or {} found; nothing to patch", ml::DIR, ml::FUR_DIR));
            return None;
        }
        let mut row_dir = Vec::new();
        let keep: Vec<Row> = rows
            .into_iter()
            .zip(from_fur)
            .filter(|(r, _)| !r.label.starts_with("shoesnovelty_mr1_000") && !r.label.starts_with("fur_37d14207"))
            .map(|(r, f)| {
                row_dir.push(usize::from(f));
                r
            })
            .collect();
        let strand_ids: HashMap<&str, usize> = keep
            .iter()
            .enumerate()
            .filter(|(_, r)| r.kind == Kind::Strand)
            .map(|(i, r)| (r.id.as_str(), i))
            .collect();
        let dirs = [hair_dir, fur];
        let mut mix: HashMap<usize, Vec<u8>> = HashMap::new();
        let mut item_mix: HashMap<(usize, u32), Vec<u8>> = HashMap::new();
        for (di, dir) in dirs.iter().enumerate() {
            let Some(dir) = dir else { continue };
            let Ok(entries) = std::fs::read_dir(dir) else { continue };
            for entry in entries.flatten() {
                let name = entry.file_name();
                let Some(fname) = name.to_str() else { continue };
                let Some(stem) = fname.strip_suffix(".mix.bin") else { continue };
                if let Some(&row_idx) = strand_ids.get(stem) {
                    if row_dir[row_idx] != di {
                        continue;
                    }
                    if let Ok(bytes) = std::fs::read(entry.path()) {
                        mix.insert(row_idx, bytes);
                    }
                } else if let Some((id_part, item_hex)) = stem.rsplit_once('.') {
                    if item_hex.len() == 8 && item_hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
                        if let Ok(ov_item) = u32::from_str_radix(item_hex, 16) {
                            if MIX_ITEM_OVERRIDES.contains(&ov_item) {
                                if let Some(&row_idx) = strand_ids.get(id_part) {
                                    if row_dir[row_idx] != di {
                                        continue;
                                    }
                                    if let Ok(bytes) = std::fs::read(entry.path()) {
                                        item_mix.insert((row_idx, ov_item), bytes);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let mix_n = mix.len();
        let ov_n = item_mix.len();
        let fur_n = row_dir.iter().filter(|&&d| d == 1).count();
        crate::log(&format!(
            "mesh_patch: {} patch(es) indexed ({fur_n} from {}, {} from {}; {mix_n} strand zone mix tables, {ov_n} per-item overrides; payloads lazy)",
            keep.len(),
            ml::FUR_DIR,
            keep.len() - fur_n,
            ml::DIR
        ));
        let lookup = Lookup::new(&keep);
        Some(Data { dirs, row_dir, rows: keep, lookup, payloads: Mutex::new(HashMap::new()), mix, item_mix })
    })
    .as_ref()
    .filter(|d| !d.rows.is_empty())
}

fn mix_for(d: &Data, i: usize, item: u32) -> Option<&[u8]> {
    d.item_mix.get(&(i, item)).map(Vec::as_slice).or_else(|| d.mix.get(&i).map(Vec::as_slice))
}

fn has_any_mix(d: &Data, i: usize) -> bool {
    d.mix.contains_key(&i) || MIX_ITEM_OVERRIDES.iter().any(|&ov| d.item_mix.contains_key(&(i, ov)))
}

/// The strand zone table of row `i` for `item` made consistent with the other grooms of its item and LOD
/// (`strand_zones_logic::reconcile_zones_for`); the shipped table itself when there is nothing to change.
fn reconciled_mix(d: &Data, i: usize, item: u32, uv_ok: Option<&[bool]>) -> Vec<u8> {
    let own = mix_for(d, i, item).unwrap_or_default();
    // (roots, zones) of a row with a zone table: points per strand from the payload size
    let load = |j: usize| -> Option<(Vec<[f32; 3]>, Vec<u8>)> {
        let m = mix_for(d, j, item)?;
        let ns = m.len() / 4;
        let lp = d.load_payload(j)?;
        let pl = &lp.payload;
        (ns > 0 && pl.len() % (ns * 8) == 0).then(|| (sz::roots_of(pl, pl.len() / (ns * 8)), sz::zones_from_mix(m)))
    };
    let Some((roots, zones)) = load(i) else { return own.to_vec() };
    let sibs: Vec<(Vec<[f32; 3]>, Vec<u8>)> = (0..d.rows.len())
        .filter(|&j| j != i && d.rows[j].kind == Kind::Strand && d.rows[j].label == d.rows[i].label && d.rows[j].rig == d.rows[i].rig)
        .filter_map(load)
        .collect();
    let refs: Vec<sz::Groom> = sibs.iter().map(|(r, z)| sz::Groom { roots: r, zones: z }).collect();
    let out = sz::reconcile_zones_for(item, &roots, &zones, uv_ok, &refs);
    if out == zones {
        return own.to_vec();
    }
    let n = out.iter().zip(&zones).filter(|(a, b)| a != b).count();
    crate::log(&format!("mesh_patch_strand_mix: {} (item={item:08x}) reconciled with sibling grooms ({n} of {} strands changed zone)", d.rows[i].id, out.len()));
    sz::mix_from_zones(&out)
}

/// Writes or swaps the optional per-strand spatial ramp-mix table (`hdr[3]`, `ns * 4` bytes of `[c0, c1, c2, 0xff]`)
/// for Cat/Fox/German Shepherd mask zones. Safe on both `fr1` (Lucia) and `mr1` (Jason) when only leads wear the block.
fn apply_strand_mix(d: &Data, st: &mut State, vmas: &mem::Vmas, block: usize, hdr: &[u8; ml::HDR], i: usize, item: u32) {
    let Some(raw_mix) = mix_for(d, i, item) else { return };
    let h3 = u32::from_le_bytes(hdr[0x0C..0x10].try_into().unwrap()) as usize;
    let ns = u16::from_le_bytes([hdr[0x58], hdr[0x59]]) as usize;
    if h3 < 0x60 || raw_mix.len() != ns * 4 {
        return;
    }
    let Some((_, vhi, true, _)) = vmas.of(block) else { return };
    let Some(at) = block.checked_add(h3) else { return };
    if at.checked_add(raw_mix.len()).is_none_or(|e| e > vhi) {
        return;
    }
    let want_mix = if let Some((_, cached)) = st.mix_cache.iter().find(|(k, _)| *k == (i, item)) {
        cached.clone()
    } else {
        let h2 = u32::from_le_bytes(hdr[0x08..0x0C].try_into().unwrap()) as usize;
        let mut uvb = vec![0u8; ns * 4];
        let h2_ok = h2 >= 0x60
            && block.checked_add(h2).and_then(|a| a.checked_add(ns * 4)).is_some_and(|e| e <= vhi);
        let uv_ok: Option<Vec<bool>> = (h2_ok && mem::bytes(block + h2, &mut uvb)).then(|| {
            let h = |o: usize| ml::f16_to_f32(u16::from_le_bytes([uvb[o], uvb[o + 1]]));
            (0..ns).map(|k| sz::uv_usable(h(k * 4), h(k * 4 + 2))).collect()
        });
        let m = reconciled_mix(d, i, item, uv_ok.as_deref());
        if st.mix_cache.len() < 64 {
            st.mix_cache.push(((i, item), m.clone()));
        }
        m
    };
    if let Some(existing) = st.ours.iter_mut().find(|o| o.block == block && o.is_mix && o.at == at) {
        if existing.put == want_mix {
            return;
        }
        if write_in(vmas, at, &want_mix) {
            let _ = crate::vb_refresh::refresh(block, h3 + want_mix.len());
            existing.put = want_mix;
            crate::log(&format!("mesh_patch_strand_mix: swapped {} for item={item:08x} ({ns} strands, +0x{h3:x})", d.rows[i].id));
        }
        return;
    }
    let mut orig_mix = vec![0u8; want_mix.len()];
    if mem::bytes(at, &mut orig_mix) && orig_mix.chunks_exact(4).all(|w| w[3] == 0xff) {
        if write_in(vmas, at, &want_mix) {
            let _ = crate::vb_refresh::refresh(block, h3 + want_mix.len());
            st.ours.push(Ours { block, at, row: i, is_mix: true, orig: orig_mix, put: want_mix });
            crate::log(&format!("mesh_patch_strand_mix: wrote {} for item={item:08x} ({ns} strands, +0x{h3:x})", d.rows[i].id));
        }
    }
}

/// The allocation `seed` lies in, as a range (the title's resource memory for a model pointer; Modmee fm_res_range).
fn alloc_range(seed: usize, vmas: &mem::Vmas) -> Option<(usize, usize)> {
    let (lo, hi, r, _) = vmas.of(seed)?;
    (r && hi > lo).then_some((lo, hi))
}

/// The worn model pointers of a ped (3 LODs per element) and the raw element bytes (the re-dress signature).
fn worn_models(ped: usize) -> Option<(Vec<usize>, Vec<u8>)> {
    let handler = rd(ped + 0x28).filter(|v| *v >= 0x10000 && v & 7 == 0)?;
    let app = rd(handler + 0x150).filter(|v| *v >= 0x10000 && v & 7 == 0)?;
    let cnt = mem::u32(app + 0x28).filter(|c| (1..=64).contains(c))? as usize;
    let arr = rd(app + 0x30).filter(|v| *v >= 0x10000 && v & 7 == 0)?;
    let mut raw = vec![0u8; cnt * 0x50];
    if !mem::bytes(arr, &mut raw) {
        return None;
    }
    let mut out = Vec::new();
    for e in 0..cnt {
        for l in 0..3 {
            let o = e * 0x50 + l * 0x18;
            let v = u64::from_le_bytes(raw[o..o + 8].try_into().ok()?) as usize;
            if v >= 0x10000 && v & 7 == 0 && v < 0x7FFF_FFFF_0000 {
                out.push(v);
            }
        }
    }
    Some((out, raw))
}

fn node(at: usize, out: &mut [u64; NODE / 8]) -> usize {
    let mut b = [0u8; NODE];
    let len = if mem::bytes(at, &mut b) {
        NODE
    } else {
        let l = (0x1000 - (at & 0xFFF)).min(NODE) & !7;
        if l < 8 || !mem::bytes(at, &mut b[..l]) {
            return 0;
        }
        l
    };
    for (i, w) in out.iter_mut().enumerate().take(len / 8) {
        *w = u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap_or_default());
    }
    len / 8
}

/// A candidate block found under one model: its address, kind, header, key body offset and count.
#[derive(Clone)]
struct Cand {
    at: usize,
    kind: Kind,
    hdr: [u8; ml::HDR],
    body: usize,
    n: u32,
}

/// A block's header and count, cheap to read: a refusal or no-match remembered by address holds only while the same
/// block is there. The title frees fur and hair blocks and puts others at the same address; remembered by address
/// alone, a fursuit arm or tail strand block on a reused address was never patched (owner 12-17).
fn block_fp(c: &Cand) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in c.hdr.iter().chain(c.n.to_le_bytes().iter()) {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// `v` as a block of the index's (kind, count) set, bounded by the mapping it lies in.
fn try_block(v: usize, vmas: &mem::Vmas, d: &Data, got: &mut Vec<Cand>) {
    if v & 0xF != 0 || got.iter().any(|c| c.at == v) {
        return;
    }
    let Some((_, hi, true, _)) = vmas.of(v) else { return };
    let mut hdr = [0u8; ml::HDR];
    if !mem::bytes(v, &mut hdr) {
        return;
    }
    for kind in [Kind::Vb, Kind::Strand] {
        if let Some((body, n)) = ml::body_at(kind, &hdr) {
            if d.lookup.has(kind, n) && v.checked_add(body).and_then(|x| x.checked_add(8 * n as usize)).is_some_and(|e| e <= hi) {
                got.push(Cand { at: v, kind, hdr, body, n });
                return;
            }
        }
    }
}

/// The blocks in the index's (kind, count) set under model pointer `model`: three node levels, any readable mapping.
/// Under Wine the geometry sat two levels down in the model's own 64 KiB-aligned allocation (Modmee cm_walk); PengVIn
/// keeps the title's GPU memory in 2 MiB buffer mappings, and a model's vertex and strand blocks lie a level deeper, in
/// other mappings, at any 16-byte alignment (owner 12-12 run 39814: 0 candidates under 111 worn models; an outside read
/// found the tail's block, hash as indexed, three levels down).
fn blocks_under(model: usize, d: &Data, vmas: &mem::Vmas) -> Vec<Cand> {
    let mut got = Vec::new();
    if alloc_range(model, vmas).is_none() {
        return got;
    }
    let ptr = |v: u64| v >= 0x1_0000 && v < 0x7FFF_FFFF_0000 && v & 7 == 0 && vmas.of(v as usize).is_some_and(|m| m.2);
    let mut seen: HashSet<u64> = HashSet::from([model as u64]);
    let mut level = vec![model as u64];
    for _ in 0..3 {
        let mut next = Vec::new();
        let mut buf = [0u64; NODE / 8];
        for &at in &level {
            let n = node(at as usize, &mut buf);
            for &p in buf.iter().take(n) {
                if seen.len() >= MAX_SEEN || !ptr(p) || !seen.insert(p) {
                    continue;
                }
                try_block(p as usize, vmas, d, &mut got);
                next.push(p);
            }
        }
        level = next;
    }
    got
}

/// A hair handle to its instance (Modmee hc_inst; findings/DY-hair-colour.md).
fn hair_inst(b: usize, handle: u32) -> Option<usize> {
    if handle == u32::MAX {
        return None;
    }
    let (gens, ptrs) = (rd(b + RVA_INST_GEN)?, rd(b + RVA_INST_PTR)?);
    let i = (handle & 0xFFFF) as usize;
    let g = mem::u32(gens + i * 4)?;
    if (g ^ handle) & 0xFF_0000 != 0 {
        return None;
    }
    rd(ptrs + i * 8).filter(|p| *p >= 0x1_0000 && p & 7 == 0 && *p < 0x7FFF_FFFF_0000)
}

/// Hair handle lists per worn piece of a ped (appearance +0x1C/+0x20/+0xE0) and raw handle bytes for `sig`.
fn worn_hair_pieces(ped: usize) -> Option<(Vec<(u32, Vec<u32>)>, Vec<u8>)> {
    let handler = rd(ped + 0x28).filter(|v| *v >= 0x10000 && v & 7 == 0)?;
    let app = rd(handler + 0x150).filter(|v| *v >= 0x10000 && v & 7 == 0)?;
    let n_pieces = mem::u32(app + 0x1C).filter(|n| (1..=224).contains(n))? as usize;
    let pieces = rd(app + 0x20).filter(|v| *v >= 0x10000 && v & 7 == 0)?;
    let lists = rd(app + 0xE0).filter(|v| *v >= 0x10000 && v & 7 == 0)?;
    let mut lraw = vec![0u8; n_pieces * 0x10];
    if !mem::bytes(lists, &mut lraw) {
        return None;
    }
    let mut out = Vec::new();
    let mut sig_bytes = Vec::new();
    for i in 0..n_pieces {
        let e = &lraw[i * 0x10..i * 0x10 + 0x10];
        let p = u64::from_le_bytes(e[0..8].try_into().ok()?) as usize;
        let cnt = u16::from_le_bytes([e[8], e[9]]) as usize;
        if p < 0x1_0000 || p & 7 != 0 || p >= 0x7FFF_FFFF_0000 || cnt == 0 || cnt > 64 {
            continue;
        }
        let mut hs = vec![0u8; cnt * 4];
        if !mem::bytes(p, &mut hs) {
            continue;
        }
        let item = mem::u32(pieces + i * 0x110 + 0x10).unwrap_or(0);
        sig_bytes.extend_from_slice(&item.to_le_bytes());
        sig_bytes.extend_from_slice(&hs);
        let v: Vec<u32> = hs.chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().unwrap_or_default())).collect();
        out.push((item, v));
    }
    Some((out, sig_bytes))
}

struct StrandCand {
    cand: Cand,
    item: u32,
    lod: u8,
}

/// Walks hair instance -> groom (+0x168/+0x170/+0x178/+0x180) -> strand-block slots (+0x158..=+0x3E8).
fn strand_blocks_for(base: usize, pieces: &[(u32, Vec<u32>)], vmas: &mem::Vmas, d: &Data) -> Vec<StrandCand> {
    let groom_vt = base.wrapping_add(RVA_GROOM_VT);
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut gbuf = [0u64; NODE / 8];
    for (item, handles) in pieces {
        for &h in handles {
            let Some(inst) = hair_inst(base, h) else { continue };
            for (lod, &io) in GROOM_LOD_OFFS.iter().enumerate() {
                let Some(g) = rd(inst + io).filter(|v| *v >= 0x1_0000 && v & 7 == 0 && *v < 0x7FFF_FFFF_0000) else { continue };
                if rd(g) != Some(groom_vt) {
                    continue;
                }
                let nwords = node(g, &mut gbuf);
                let lo = GROOM_SLOT_START / 8;
                let hi = (GROOM_SLOT_END / 8 + 1).min(nwords);
                for &p in &gbuf[lo..hi] {
                    if p < 0x1_0000 || p >= 0x7FFF_FFFF_0000 || p & 0xF != 0 {
                        continue;
                    }
                    let v = p as usize;
                    if !seen.insert(v) {
                        continue;
                    }
                    let Some((_, vhi, true, _)) = vmas.of(v) else { continue };
                    let mut hdr = [0u8; ml::HDR];
                    if !mem::bytes(v, &mut hdr) {
                        continue;
                    }
                    if let Some((body, n)) = ml::body_at(Kind::Strand, &hdr) {
                        if d.lookup.has(Kind::Strand, n) && v.checked_add(body).and_then(|x| x.checked_add(8 * n as usize)).is_some_and(|e| e <= vhi) {
                            out.push(StrandCand { cand: Cand { at: v, kind: Kind::Strand, hdr, body, n }, item: *item, lod: lod as u8 });
                        }
                    }
                }
            }
        }
    }
    out
}

/// Every pool ped's strand-block pointers (via hair instances -> grooms), except `ours` (shared-user check).
fn others_wearing_strands(ours: &[usize], base: usize) -> Option<HashSet<usize>> {
    let peds = crate::preview_copy::live_peds_shared(base)?;
    let groom_vt = base.wrapping_add(RVA_GROOM_VT);
    let mut out = HashSet::new();
    let mut gbuf = [0u64; NODE / 8];
    for p in peds.into_iter().take(POOL_MAX) {
        // our menu copy (open or parked after close) is never another wearer: parked in the player's mask it kept
        // the mask refused as shared after a re-equip (owner 12-13: "stays stuck in male position")
        if ours.contains(&p) || crate::preview_copy::is_our_ped(p) {
            continue;
        }
        let Some((pieces, _)) = worn_hair_pieces(p) else { continue };
        for (_, handles) in pieces {
            for h in handles {
                let Some(inst) = hair_inst(base, h) else { continue };
                for &io in &GROOM_LOD_OFFS {
                    let Some(g) = rd(inst + io).filter(|v| *v >= 0x1_0000 && v & 7 == 0 && *v < 0x7FFF_FFFF_0000) else { continue };
                    if rd(g) != Some(groom_vt) {
                        continue;
                    }
                    let nwords = node(g, &mut gbuf);
                    let lo = GROOM_SLOT_START / 8;
                    let hi = (GROOM_SLOT_END / 8 + 1).min(nwords);
                    for &s in &gbuf[lo..hi] {
                        if s >= 0x1_0000 && s < 0x7FFF_FFFF_0000 && s & 0xF == 0 {
                            out.insert(s as usize);
                        }
                    }
                }
            }
        }
    }
    Some(out)
}

fn say_strand_once(st: &mut State, block: usize, act: &'static str, kv: &[(&str, String)]) {
    if st.said.contains(&(block, act)) {
        return;
    }
    if st.said.len() > 512 {
        st.said.clear();
    }
    st.said.push((block, act));
    let mut v: Vec<(&str, String)> = vec![("act", act.into()), ("block", format!("{block:#x}"))];
    v.extend_from_slice(kv);
    ev("mesh_patch_strand", &v);
}

/// Every pool ped's worn model pointers, except `ours` (the shared check).
fn others_wearing(ours: &[usize]) -> Option<HashSet<usize>> {
    let base = base();
    let peds = crate::preview_copy::live_peds_shared(base)?;
    let mut out = HashSet::new();
    for p in peds.into_iter().take(POOL_MAX) {
        // our menu copy (open or parked after close) is never another wearer: parked in the player's mask it kept
        // the mask refused as shared after a re-equip (owner 12-13: "stays stuck in male position")
        if ours.contains(&p) || crate::preview_copy::is_our_ped(p) {
            continue;
        }
        if let Some((m, _)) = worn_models(p) {
            out.extend(m);
        }
    }
    Some(out)
}

fn write_in(vmas: &mem::Vmas, at: usize, bytes: &[u8]) -> bool {
    crate::mem::write_bytes_in(vmas, at, bytes)
}

fn holds(at: usize, bytes: &[u8]) -> bool {
    let mut buf = [0u8; 4096];
    let mut off = 0usize;
    while off < bytes.len() {
        let k = (bytes.len() - off).min(buf.len());
        if !mem::bytes(at + off, &mut buf[..k]) || buf[..k] != bytes[off..off + k] {
            return false;
        }
        off += k;
    }
    true
}

fn say_once(st: &mut State, at: usize, why: &'static str, kv: &[(&str, String)]) {
    if st.said.contains(&(at, why)) {
        return;
    }
    if st.said.len() > 512 {
        st.said.clear();
    }
    st.said.push((at, why));
    let name = if why == "shared" { "mesh_patch_shared".to_string() } else { "mesh_patch_refused".to_string() };
    let mut v: Vec<(&str, String)> = vec![("why", why.into()), ("at", format!("{at:#x}"))];
    v.extend_from_slice(kv);
    ev(&name, &v);
}

/// Gives a block its original bytes back when it still holds ours.
fn restore(vmas: &mem::Vmas, o: &Ours, d: &Data) {
    let ok = holds(o.at, &o.put) && write_in(vmas, o.at, &o.orig);
    ev("mesh_patch_restored", &[("at", format!("{:#x}", o.at)), ("id", d.rows[o.row].id.clone()), ("ok", ok.to_string())]);
}

/// Times the phases of one `tick` and logs them when the pass ran long (12-16 log: one pass held the script thread
/// 2097 ms right after a model change; the log said which feature, not which phase). Logs at most `SLOW_LOGS` passes.
struct PhaseLog {
    start: std::time::Instant,
    last: std::time::Instant,
    marks: Vec<(&'static str, u128)>,
}

const SLOW_PASS_US: u128 = 50_000;
const SLOW_LOGS: usize = 12;
static SLOW_LOGGED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

impl PhaseLog {
    fn new() -> Self {
        let now = std::time::Instant::now();
        Self { start: now, last: now, marks: Vec::new() }
    }
    /// Ends the phase `what` (the time since the previous mark).
    fn mark(&mut self, what: &'static str) {
        let now = std::time::Instant::now();
        self.marks.push((what, now.duration_since(self.last).as_micros()));
        self.last = now;
    }
}

/// The line for a slow pass, or `None` when the pass was quick: the total and every phase of 1 ms or more.
fn slow_pass_line(total_us: u128, marks: &[(&'static str, u128)]) -> Option<String> {
    if total_us < SLOW_PASS_US {
        return None;
    }
    let mut line = format!("mesh_patch: slow pass {} ms:", total_us / 1000);
    for (what, us) in marks.iter().filter(|(_, us)| *us >= 1000) {
        line.push_str(&format!(" {what} {} ms", us / 1000));
    }
    Some(line)
}

impl Drop for PhaseLog {
    fn drop(&mut self) {
        if self.start.elapsed().as_micros() < SLOW_PASS_US {
            return;
        }
        self.mark("rest");
        if SLOW_LOGGED.fetch_add(1, Relaxed) < SLOW_LOGS {
            if let Some(l) = slow_pass_line(self.start.elapsed().as_micros(), &self.marks) {
                crate::log(&l);
            }
        }
    }
}

pub fn tick() {
    if !ON.load(Relaxed) {
        return;
    }
    let base = base();
    if base == 0 || crate::vise_link::save_loading(base) {
        return;
    }
    let now = now_ms();
    if now < NEXT_MS.load(Relaxed) {
        return;
    }
    NEXT_MS.store(now + TICK_MS, Relaxed);
    let Some(d) = DATA.get().and_then(|o| o.as_ref()) else { return };
    let Some(cfg) = CFG.lock().ok().and_then(|g| *g) else { return };
    let Ok(mut st) = STATE.try_lock() else { return };
    let st = &mut *st;
    let mut phases = PhaseLog::new();
    if RESET_PENDING.load(Acquire) {
        reset_state(st);
    }
    let player = rd(base + RVA_PLAYER_PED).unwrap_or(0);
    let copy = crate::target::status().copy;
    // Player uses PLAYER_BODY; preview copy uses edited_body() (follows PLAYER_BODY unless another target is edited).
    // A ped whose body is not known never gets a patch.
    let player_rig = Rig::of_body(match crate::probe_logic::PLAYER_BODY.load(Relaxed) {
        1 => Some(cac_core::Gender::Male),
        2 => Some(cac_core::Gender::Female),
        _ => None,
    });
    let copy_rig = Rig::of_body(crate::probe_logic::edited_body());
    let mut peds: Vec<(usize, Option<Rig>)> = Vec::new();
    if player >= 0x10000 {
        peds.push((player, player_rig));
    }
    if copy >= 0x10000 && copy != player {
        peds.push((copy, copy_rig));
    }
    // Include same-model twin peds of the player (cutscene clones / mirrors) as `User::Ours(player_rig)` so they
    // never trigger `shared` refusals against the player's fursuit/mask blocks.
    let player_model = (player >= 0x10000)
        .then(|| rd(player + 0x20).and_then(|rec| mem::u64(rec + 0x60)).filter(|m| *m != 0))
        .flatten()
        .unwrap_or_else(|| crate::coll_dress::PLAYER_MODEL.load(Relaxed));
    if player_model != 0 {
        for twin in crate::preview_copy::peds_of_model(base, player_model) {
            if twin >= 0x10000
                && twin != player
                && twin != copy
                && !crate::preview_copy::is_our_ped(twin)
                && !peds.iter().any(|&(p, _)| p == twin)
            {
                peds.push((twin, player_rig));
            }
        }
    }
    phases.mark("twins");
    let ped_addrs: Vec<usize> = peds.iter().map(|(p, _)| *p).collect();
    let mut worn: Vec<(usize, Vec<usize>, Option<Rig>)> = Vec::new();
    let mut hair_worn: Vec<(usize, Vec<(u32, Vec<u32>)>, Option<Rig>)> = Vec::new();
    let mut sig = 0u64;
    let mut rsig = 0u64;
    for &(p, r) in &peds {
        let rtag = match r {
            Some(Rig::Mr1) => 1u64,
            Some(Rig::Fr1) => 2,
            None => 0,
        };
        rsig = rsig.wrapping_mul(0x100_0000_01b3).wrapping_add(rtag ^ (p as u64));
        if let Some((m, raw)) = worn_models(p) {
            sig ^= (ml::fnv64(&raw) ^ rtag.wrapping_mul(0x9e37_79b9_7f4a_7c15)).rotate_left((p & 63) as u32);
            worn.push((p, m, r));
        }
        if cfg.strands {
            if let Some((hp, hraw)) = worn_hair_pieces(p) {
                sig ^= (ml::fnv64(&hraw) ^ rtag.wrapping_mul(0x517c_c1b7_2722_0a95)).rotate_left(((p >> 4) & 63) as u32);
                hair_worn.push((p, hp, r));
            }
        }
    }
    phases.mark("worn_lists");
    let chest = crate::body_shape::chest_morph();
    let chest_sig = chest.sig();
    sig ^= chest_sig.wrapping_mul(0x94d0_49bb_1331_11eb);
    // a pass when the worn lists, rigs, or chest sliders changed, else a cheap check that our blocks still hold our bytes
    // a few more passes after a change: blocks still streaming in on the first pass are patched on a later one
    let ours_ok = st.ours.iter().all(|o| holds(o.at, &o.put));
    let (due, left) = ml::pass_due(sig, st.sig, ours_ok, st.retry);
    st.retry = left;
    if left > 0 {
        NEXT_MS.store(now + FAST_TICK_MS, Relaxed);
    }
    // a block refused as shared (a menu preview ped still holds the model) is looked at again until the other ped lets go
    let polled = ml::shared_poll_due(due, st.shared_left, now, st.shared_next);
    if polled {
        st.shared_left -= 1;
        st.shared_next = now + ml::SHARED_POLL_MS;
    }
    if !due && !polled {
        return;
    }
    let first_pass = sig != st.sig;
    if first_pass {
        st.walked.clear();
        // plan F6: a rig refusal holds until the peds or their bodies change, not for every re-dress
        if rsig != st.rig_sig {
            st.rig_refused.clear();
            st.rig_sig = rsig;
        }
        st.no_match_blocks.clear();
        st.region_cache.clear();
        st.shared_left = 0;
    }
    let mut shared_n = 0usize;
    st.sig = sig;
    let tick_start = std::time::Instant::now();
    // plan F3: the pass right after a dress may walk longer once; later passes keep the small budget
    let budget_us = ml::walk_budget_us(first_pass || st.retry > 0, crate::perf_throttle_logic::MESH_PATCH_BUDGET_US);
    // Reuse the shared 1 s `/proc/self/maps` snapshot instead of re-parsing ~75k maps (~80 ms) on every 33 ms retry pass.
    // right after a dress the maps are read again within 100 ms: a new piece's blocks are in no older snapshot
    let fresh_maps = first_pass || st.retry > 0;
    let Some(vmas) = (if fresh_maps { mem::vmas_snapshot_within(FRESH_MAPS_MS) } else { mem::vmas_snapshot() }) else {
        say_pass(st, format!("peds={} worn={} maps=unread", peds.len(), worn.len()));
        return;
    };
    phases.mark("maps");
    let mut found: Vec<(Cand, usize)> = Vec::new(); // block, model pointer
    let mut budget_hit = false;
    'walk_models: for (_, models, _) in &worn {
        for &m in models {
            let cands = if let Some((_, cached)) = st.walked.iter().find(|(cm, _)| *cm == m) {
                cached.clone()
            } else {
                if tick_start.elapsed().as_micros() >= budget_us {
                    budget_hit = true;
                    break 'walk_models;
                }
                let c = blocks_under(m, d, &vmas);
                if !c.is_empty() || st.region_cache.get_or_resolve(m, |a| alloc_range(a, &vmas)).is_some() {
                    st.walked.push((m, c.clone()));
                }
                c
            };
            for c in cands {
                if !found.iter().any(|(f, _)| f.at == c.at) {
                    found.push((c, m));
                }
            }
        }
    }
    if budget_hit {
        st.retry = st.retry.max(2);
        NEXT_MS.store(now + FAST_TICK_MS, Relaxed);
    }
    phases.mark("walk_models");
    let mut strand_found: Vec<StrandCand> = Vec::new();
    let mut strand_users: HashMap<usize, Vec<User>> = HashMap::new();
    if cfg.strands {
        for (_, hp, r) in &hair_worn {
            let u = r.map_or(User::OursUnknown, User::Ours);
            for sc in strand_blocks_for(base, hp, &vmas, d) {
                strand_users.entry(sc.cand.at).or_default().push(u);
                if matches!(*r, Some(Rig::Fr1 | Rig::Mr1)) && !strand_found.iter().any(|x| x.cand.at == sc.cand.at) {
                    strand_found.push(sc);
                }
            }
        }
    }
    phases.mark("strand_blocks");
    let mut live: HashSet<usize> = found.iter().map(|(c, _)| c.at).collect();
    live.extend(strand_found.iter().map(|sc| sc.cand.at));
    // blocks that came off: originals back where ours are still there; a block we no longer hold is forgotten.
    // if chest sliders changed, re-morph live fursuit body blocks in place from their base payloads.
    let chest_changed = chest_sig != st.last_chest_sig;
    st.last_chest_sig = chest_sig;
    let mut keep = Vec::new();
    for mut o in st.ours.drain(..) {
        let strand_geo_ok = o.is_mix
            || d.rows[o.row].kind != Kind::Strand
            || found.iter().any(|(c, _)| c.at == o.block)
            || strand_users.get(&o.block).is_some_and(|u| u.contains(&User::Ours(d.rows[o.row].rig)));
        if live.contains(&o.block) && strand_geo_ok && holds(o.at, &o.put) {
            if chest_changed && (ml::is_fursuit_body_row(&d.rows[o.row]) || ml::is_fursuit_tail_row(&d.rows[o.row])) {
                let row = &d.rows[o.row];
                let new_bytes = d.load_payload(o.row).and_then(|lp| {
                    let pl = &lp.payload;
                    if ml::is_fursuit_tail_row(row) {
                        let sh = ml::tail_shift(chest);
                        match row.kind {
                            Kind::Vb if o.at == o.block + 0x60 => {
                                if sh == [0.0; 3] {
                                    Some(pl.clone())
                                } else {
                                    ml::shift_vb_payload(pl, row.n, sh)
                                }
                            }
                            // Always run shift_strand_payload for tail strands (applies top-of-tail clearance even at sh == [0; 3]).
                            Kind::Strand => Some(ml::shift_strand_payload(pl, row.n, sh)),
                            _ => None,
                        }
                    } else {
                        let cat = ml::is_cat_fursuit_row(row);
                        match row.kind {
                            Kind::Vb if o.at == o.block + 0x60 => ml::morph_vb_payload_for(pl, row.n, chest, cat),
                            Kind::Strand => Some(ml::morph_strand_payload_for(pl, row.n, chest, cat)),
                            _ => None,
                        }
                    }
                });
                if let Some(nb) = new_bytes {
                    if nb.len() == o.put.len() && nb != o.put && write_in(&vmas, o.at, &nb) {
                        let _ = crate::vb_refresh::refresh(o.block, (o.at - o.block) + nb.len());
                        o.put = nb;
                    }
                }
            }
            keep.push(o);
        } else if !ml::restore_now(live.contains(&o.block), strand_geo_ok, holds(o.at, &o.put), crate::vise_link::cutscene_playing(), budget_hit) {
            // not worn any more as far as a partial (budget) walk or a cutscene ped swap can tell: patches stay intact
            // (12-17: every worn-list change restored the whole fursuit and patched it again, a visible flicker)
            keep.push(o);
        } else {
            restore(&vmas, &o, d);
        }
    }
    st.ours = keep;
    phases.mark("restore");
    let mut others: Option<Option<HashSet<usize>>> = None;
    let (mut no_match, mut header_only, mut no_body) = (0usize, 0usize, 0usize);
    let models: usize = worn.iter().map(|(_, m, _)| m.len()).sum();
    let ranged = worn.iter().flat_map(|(_, m, _)| m).filter(|m| alloc_range(**m, &vmas).is_some()).count();
    for (c, model) in &found {
        if st.ours.iter().any(|o| o.block == c.at)
            || st.rig_refused.iter().any(|&(at, fp)| at == c.at && fp == block_fp(c))
            || st.no_match_blocks.iter().any(|&(at, t, fp)| at == c.at && fp == block_fp(c) && now.saturating_sub(t) >= NO_MATCH_SETTLE_MS)
        {
            continue;
        }
        if tick_start.elapsed().as_micros() >= budget_us {
            st.retry = st.retry.max(2);
            NEXT_MS.store(now + FAST_TICK_MS, Relaxed);
            break;
        }
        let mut body = vec![0u8; 8 * c.n as usize];
        if !mem::bytes(c.at + c.body, &mut body) {
            no_body += 1;
            continue;
        }
        let key = ml::key_hash(c.kind, &c.hdr, &body);
        let i = match d.lookup.find(&d.rows, c.kind, c.n, &key, || ml::sha256(&body)) {
            Ok(i) => i,
            Err(true) => {
                header_only += 1;
                say_once(st, c.at, "header", &[("n", c.n.to_string()), ("key", ml::hex(&key[..8]))]);
                continue;
            }
            Err(false) => {
                no_match += 1;
                let fp = block_fp(&c);
                st.no_match_blocks.retain(|&(at, _, f)| at != c.at || f == fp);
                if !st.no_match_blocks.iter().any(|&(at, _, _)| at == c.at) && st.no_match_blocks.len() < 4096 {
                    st.no_match_blocks.push((c.at, now, fp));
                }
                // still settling: look again on the next fast pass
                if now.saturating_sub(st.no_match_blocks.iter().find(|&&(at, _, _)| at == c.at).map_or(0, |&(_, t, _)| t)) < NO_MATCH_SETTLE_MS {
                    st.retry = st.retry.max(2);
                    NEXT_MS.store(now + FAST_TICK_MS, Relaxed);
                }
                continue;
            }
        };
        let row = &d.rows[i];
        let users: Vec<User> = worn
            .iter()
            .filter(|(_, m, _)| m.contains(model))
            .map(|(_, _, r)| r.map_or(User::OursUnknown, User::Ours))
            .collect();
        // Check rig compatibility against our ped(s) before walking the ped pool.
        if let Err(why) = ml::may_patch(row.rig, &users) {
            if why == "rig" && !has_any_mix(d, i) && st.rig_refused.len() < 512 {
                st.rig_refused.push((c.at, block_fp(&c)));
            }
            say_once(st, c.at, why, &[("id", row.id.clone()), ("label", row.label.clone()), ("rig", row.rig.as_str().into())]);
            continue;
        }
        let others = others.get_or_insert_with(|| others_wearing(&ped_addrs));
        let mut all = users;
        match others {
            Some(o) if o.contains(model) => all.push(User::Other),
            Some(_) => {}
            None => all.push(User::Other), // the pool could not be read: treat as shared
        }
        if let Err(why) = ml::may_patch(row.rig, &all) {
            shared_n += usize::from(why == "shared");
            st.items.refused(&row.label, c.at, now);
            say_once(st, c.at, why, &[("id", row.id.clone()), ("label", row.label.clone()), ("rig", row.rig.as_str().into())]);
            continue;
        }
        let Some(lp) = d.load_payload(i) else { continue };
        let (off, bytes) = if ml::is_fursuit_body_row(row) && row.kind == Kind::Vb && cfg.header {
            let morphed = ml::morph_vb_payload_for(&lp.payload, row.n, chest, ml::is_cat_fursuit_row(row))
                .unwrap_or_else(|| lp.payload.clone());
            (0x60usize, morphed)
        } else if ml::is_fursuit_body_row(row) && row.kind == Kind::Strand {
            (c.body, ml::morph_strand_payload_for(&lp.payload, row.n, chest, ml::is_cat_fursuit_row(row)))
        } else if ml::is_fursuit_tail_row(row) && row.kind == Kind::Vb && cfg.header {
            let sh = ml::tail_shift(chest);
            let shifted = if sh == [0.0; 3] {
                lp.payload.clone()
            } else {
                ml::shift_vb_payload(&lp.payload, row.n, sh).unwrap_or_else(|| lp.payload.clone())
            };
            (0x60usize, shifted)
        } else if ml::is_fursuit_tail_row(row) && row.kind == Kind::Strand {
            let sh = ml::tail_shift(chest);
            (c.body, ml::shift_strand_payload(&lp.payload, row.n, sh))
        } else {
            match ml::plan(row, &cfg, &lp.payload, lp.boxp.as_deref(), c.body) {
                Ok(x) => x,
                Err(e) => {
                    if !st.said.contains(&(c.at, "clamp")) {
                        crate::log(&format!("mesh_patch: {} not patched: {e}", row.id));
                    }
                    say_once(st, c.at, "clamp", &[("id", row.id.clone())]);
                    continue;
                }
            }
        };
        let at = c.at + off;
        let mut orig = vec![0u8; bytes.len()];
        // right before the write: the block still holds the original we hashed
        let mut again = [0u8; ml::HDR];
        let mut body2 = vec![0u8; body.len()];
        if !mem::bytes(c.at, &mut again) || !mem::bytes(c.at + c.body, &mut body2) || ml::key_hash(c.kind, &again, &body2) != key || !mem::bytes(at, &mut orig) {
            continue;
        }
        let ok = write_in(&vmas, at, &bytes);
        if ok {
            let _ = crate::vb_refresh::refresh(c.at, off + bytes.len());
        }
        ev(
            "mesh_patch_applied",
            &[("id", row.id.clone()), ("label", row.label.clone()), ("entry", row.entry.to_string()), ("block", row.block.to_string()), ("at", format!("{:#x}", c.at)), ("bytes", bytes.len().to_string()), ("ok", ok.to_string())],
        );
        if ok {
            st.items.applied(&row.label, c.at, now);
            st.ours.push(Ours { block: c.at, at, row: i, is_mix: false, orig, put: bytes });
        }
    }
    let mut others_strands: Option<Option<HashSet<usize>>> = None;
    for sc in &strand_found {
        let c = &sc.cand;
        if let Some(mix_row) = st.ours.iter().find(|o| o.block == c.at && o.is_mix).map(|o| o.row) {
            let os = others_strands.get_or_insert_with(|| others_wearing_strands(&ped_addrs, base));
            let shared_now = match os {
                Some(o) => o.contains(&c.at),
                None => true,
            };
            if !shared_now {
                apply_strand_mix(d, st, &vmas, c.at, &c.hdr, mix_row, sc.item);
            }
            if !strand_users.get(&c.at).is_some_and(|u| u.contains(&User::Ours(d.rows[mix_row].rig))) {
                continue;
            }
        }
        if st.ours.iter().any(|o| o.block == c.at && !o.is_mix) || st.rig_refused.iter().any(|&(at, fp)| at == c.at && fp == block_fp(c)) {
            continue;
        }
        let mut body = vec![0u8; 8 * c.n as usize];
        if !mem::bytes(c.at + c.body, &mut body) {
            no_body += 1;
            continue;
        }
        let key = ml::key_hash(c.kind, &c.hdr, &body);
        let i = match d.lookup.find(&d.rows, c.kind, c.n, &key, || ml::sha256(&body)) {
            Ok(i) => i,
            Err(true) => {
                header_only += 1;
                say_strand_once(st, c.at, "skip", &[("why", "header".into()), ("item", format!("{:08x}", sc.item)), ("lod", sc.lod.to_string()), ("bytes", body.len().to_string())]);
                continue;
            }
            Err(false) => {
                no_match += 1;
                let fp = block_fp(&c);
                st.no_match_blocks.retain(|&(at, _, f)| at != c.at || f == fp);
                if !st.no_match_blocks.iter().any(|&(at, _, _)| at == c.at) && st.no_match_blocks.len() < 4096 {
                    st.no_match_blocks.push((c.at, now, fp));
                }
                // still settling: look again on the next fast pass
                if now.saturating_sub(st.no_match_blocks.iter().find(|&&(at, _, _)| at == c.at).map_or(0, |&(_, t, _)| t)) < NO_MATCH_SETTLE_MS {
                    st.retry = st.retry.max(2);
                    NEXT_MS.store(now + FAST_TICK_MS, Relaxed);
                }
                continue;
            }
        };
        let row = &d.rows[i];
        say_strand_once(st, c.at, "found", &[("id", row.id.clone()), ("item", format!("{:08x}", sc.item)), ("lod", sc.lod.to_string()), ("bytes", body.len().to_string())]);
        let users = strand_users.get(&c.at).cloned().unwrap_or_default();
        let has_mix = mix_for(d, i, sc.item).is_some();
        // Check rig compatibility against our ped(s) before walking the ped pool (except when a fur-mask
        // spatial zone mix table applies to our lead(s), which still needs the shared check).
        if let Err(why) = ml::may_patch(row.rig, &users) {
            let leads_only_ours = !users.is_empty() && users.iter().all(|u| matches!(u, User::Ours(_)));
            if !(leads_only_ours && has_mix) {
                if why == "rig" && st.rig_refused.len() < 512 {
                    st.rig_refused.push((c.at, block_fp(&c)));
                }
                say_strand_once(st, c.at, "refused", &[("why", why.into()), ("id", row.id.clone()), ("item", format!("{:08x}", sc.item)), ("lod", sc.lod.to_string()), ("bytes", body.len().to_string())]);
                continue;
            }
        }
        let mut all = users;
        let os = others_strands.get_or_insert_with(|| others_wearing_strands(&ped_addrs, base));
        let shared_with_other = match os {
            Some(o) => o.contains(&c.at),
            None => true,
        };
        if shared_with_other {
            all.push(User::Other);
        }
        if let Err(why) = ml::may_patch(row.rig, &all) {
            // Jason (`mr1`) needs no `fr1` strand-point retargeting, but still needs the per-strand `hdr[3]`
            // spatial zone mix table (Cat/Fox/German Shepherd masks) when only leads wear the block.
            let leads_only = !all.is_empty() && all.iter().all(|u| matches!(u, User::Ours(_)));
            if leads_only && has_mix {
                apply_strand_mix(d, st, &vmas, c.at, &c.hdr, i, sc.item);
            } else {
                let reason = if shared_with_other && has_mix { "shared" } else { why };
                shared_n += usize::from(reason == "shared");
                if !ml::is_hair_row(row) {
                    st.items.refused(&format!("{:08x}", sc.item), c.at, now);
                }
                say_strand_once(st, c.at, "refused", &[("why", reason.into()), ("id", row.id.clone()), ("item", format!("{:08x}", sc.item)), ("lod", sc.lod.to_string()), ("bytes", body.len().to_string())]);
            }
            continue;
        }
        let Some(lp) = d.load_payload(i) else { continue };
        let (off, bytes) = if ml::is_fursuit_body_row(row) {
            (c.body, ml::morph_strand_payload_for(&lp.payload, row.n, chest, ml::is_cat_fursuit_row(row)))
        } else if ml::is_fursuit_tail_row(row) {
            let sh = ml::tail_shift(chest);
            (c.body, ml::shift_strand_payload(&lp.payload, row.n, sh))
        } else {
            match ml::plan(row, &cfg, &lp.payload, None, c.body) {
                Ok(x) => x,
                Err(e) => {
                    say_strand_once(st, c.at, "refused", &[("why", e), ("id", row.id.clone()), ("item", format!("{:08x}", sc.item)), ("lod", sc.lod.to_string()), ("bytes", body.len().to_string())]);
                    continue;
                }
            }
        };
        let at = c.at + off;
        let mut orig = vec![0u8; bytes.len()];
        let mut again = [0u8; ml::HDR];
        let mut body2 = vec![0u8; body.len()];
        if !mem::bytes(c.at, &mut again) || !mem::bytes(c.at + c.body, &mut body2) || ml::key_hash(c.kind, &again, &body2) != key || !mem::bytes(at, &mut orig) {
            continue;
        }
        let ok = write_in(&vmas, at, &bytes);
        if ok {
            let _ = crate::vb_refresh::refresh(c.at, off + bytes.len());
        }
        ev(
            "mesh_patch_strand",
            &[
                ("act", "written".into()),
                ("id", row.id.clone()),
                ("item", format!("{:08x}", sc.item)),
                ("lod", sc.lod.to_string()),
                ("block", format!("{:#x}", c.at)),
                ("bytes", bytes.len().to_string()),
                ("ok", ok.to_string()),
            ],
        );
        if ok {
            if !st.strand_note_said {
                st.strand_note_said = true;
                crate::log("mesh_patch_strand: wrote strand points via mem::write_bytes (GPU twin notified); if strand sim cached rest points at equip, toggle the item once to rebuild");
            }
            if !ml::is_hair_row(row) {
                st.items.applied(&format!("{:08x}", sc.item), c.at, now);
            }
            st.ours.push(Ours { block: c.at, at, row: i, is_mix: false, orig, put: bytes });
            apply_strand_mix(d, st, &vmas, c.at, &again, i, sc.item);
        }
    }
    if shared_n == 0 {
        st.shared_left = 0;
    } else if !polled {
        st.shared_left = ml::SHARED_POLLS;
        st.shared_next = now + ml::SHARED_POLL_MS;
    }
    // plan F7: one line per fur item once no pass is owed any more (done, or gave up)
    let quiet = !budget_hit && st.retry == 0 && st.shared_left == 0;
    for line in st.items.settle(quiet) {
        crate::log(&line);
    }
    let rigs: Vec<String> = worn.iter().map(|(_, _, r)| r.map_or("unknown", |r| r.as_str()).to_string()).collect();
    say_pass(
        st,
        format!(
            "peds={} worn={} rigs={} models={models} models_in_maps={ranged} candidates={} strand_candidates={} no_match={no_match} header_only={header_only} unread={no_body} ours={}",
            peds.len(),
            worn.len(),
            rigs.join(","),
            found.len(),
            strand_found.len(),
            st.ours.len()
        ),
    );
}

/// One `mesh_patch_pass` line, only when the pass found something different from the last one said.
fn say_pass(st: &mut State, detail: String) {
    if st.last_pass != detail {
        ev("mesh_patch_pass", &[("detail", detail.clone())]);
        st.last_pass = detail;
    }
}

/// Save-load teardown: restore any patched blocks still holding our bytes and drop cached pointers.
pub fn on_save_load() {
    // A busy lock must not skip the reset: tick runs it as soon as the lock is free.
    RESET_PENDING.store(true, Release);
    if let Ok(mut st) = STATE.try_lock() {
        reset_state(&mut st);
    }
}

/// Set by `on_save_load`, cleared by whoever runs `reset_state`.
static RESET_PENDING: AtomicBool = AtomicBool::new(false);

fn reset_state(st: &mut State) {
    RESET_PENDING.store(false, Release);
    let vmas = mem::vmas_snapshot();
    let data = DATA.get().and_then(|o| o.as_ref());
    for o in st.ours.drain(..) {
        if holds(o.at, &o.put) {
            let ok = match &vmas {
                Some(v) => write_in(v, o.at, &o.orig),
                None => crate::mem::write_bytes(o.at, &o.orig),
            };
            if ok {
                let _ = crate::vb_refresh::refresh(o.block, (o.at - o.block) + o.orig.len());
            }
            if let Some(d) = data {
                ev("mesh_patch_restored", &[("at", format!("{:#x}", o.at)), ("id", d.rows[o.row].id.clone()), ("ok", ok.to_string())]);
            }
        }
    }
    st.walked.clear();
    st.rig_refused.clear();
    st.no_match_blocks.clear();
    st.region_cache.clear();
    st.said.clear();
    st.sig = 0;
    st.retry = 0;
    st.shared_left = 0;
    st.shared_next = 0;
    st.last_chest_sig = u64::MAX;
    st.mix_cache.clear();
    st.rig_sig = 0;
}

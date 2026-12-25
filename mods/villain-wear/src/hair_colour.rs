//! Any colour for hair, beard and eyebrows, the title side (Hair tab, "Any colour" chip). Config `hair_colour = on|off`
//! (default on). Pure part and tests: `cac_body_pure::haircol`. Findings: findings/DY-hair-colour.md.
//!
//! Ported from Modmee haircol_game.inc (KLVS, Z-ROX), GPL-3.0-or-later (Modmee Character Editor 0.31.0); credit
//! "KLVS and Z-ROX". Reimplemented from the facts it documents, each re-checked in game_scarlett_master.exe.
//!
//! How the title colours strand hair: a hair object names a colour set at +0x1F0 (written only by 0x53DCFB when the
//! appearance is built); every frame the draw set-up (0x2BD4FE3) reads that name and looks the set up in the set table
//! (0x7BDFEF0), whose record names four ramps in the ramp table (0x7BDFDC0); a ramp holds 16 baked colours, root to
//! tip. We enter four ramps and a set of our own per (slot, target) once (game allocator, chained at a bucket head,
//! never resizing the table and never touching the title's own nodes), recolour them in place, and write our set's name
//! on the hair of the preview copy and of the played lead. The title's own name goes back on the hair when the colour
//! is turned off; a new hairstyle, a re-dress or a load make the title write its name again, and the next tick writes
//! ours again (per-hair flicker guard: a fight rests the colours, the third fight turns them off for the run).
//!
//! Safety: every routine byte-checked first (abort on mismatch), every read through ReadProcessMemory, every write
//! through WriteProcessMemory (fails instead of faulting), the title's layout checked by baking its own black ramp our
//! way. Probe events: hair_colour_set, hair_colour_restored, hair_colour_refused.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::sync::Mutex;

use cac_body_pure::haircol as hc;
use crate::strand_zones_logic as sz;


/// Config `hair_colour = on` (default on); set from `probe_live::configure`.
pub static ENABLED: AtomicBool = AtomicBool::new(true);

pub(crate) fn configure(cfg_text: &str) {
    ENABLED.store(hc::parse_config(cfg_text), Relaxed);
    ZONES_ON.store(sz::parse_config(cfg_text), Relaxed);
}

/// Config `strand_zones = on` (default on): the Fur tab's zone colours also go on fur strands, one ramp per zone
/// (cac-menu findings/EM-fur-strand-zones.md). Needs `hair_colour = on` (same tables, same guards).
pub static ZONES_ON: AtomicBool = AtomicBool::new(true);

/// The Fur tab's tint palettes (a colourway's rows as colours), from the host when it loads them.
static PALETTES: Mutex<Option<cac_core::fur_palette::PaletteTable>> = Mutex::new(None);

pub(crate) fn set_palettes(p: cac_core::fur_palette::PaletteTable) {
    if let Ok(mut g) = PALETTES.lock() {
        *g = Some(p);
    }
}

struct Site {
    what: &'static str,
    rva: usize,
    bytes: &'static [u8],
}

// Each one PROVEN: bytes equal in game_scarlett_master.exe (findings/DY-hair-colour.md has the check).
const SITES: &[Site] = &[
    Site { what: "ramp_find", rva: 0x0076_A8F0, bytes: &[0x85, 0xc9, 0x74, 0x38, 0x44, 0x8b, 0x05, 0xcd, 0x54, 0x47, 0x07, 0x45, 0x85, 0xc0, 0x74, 0x2c] },
    Site { what: "ramp_walk", rva: 0x0076_A911, bytes: &[0xd1, 0x31, 0xc0, 0x48, 0x85, 0xd2, 0x74, 0x12, 0x31, 0xc0, 0x39, 0x0a, 0x74, 0x10, 0x48, 0x8b, 0x92, 0x00, 0x01, 0x00, 0x00, 0x48, 0x85] },
    Site { what: "set_find", rva: 0x0087_4610, bytes: &[0x85, 0xc9, 0x74, 0x35, 0x44, 0x8b, 0x05, 0xdd, 0xb8, 0x36, 0x07, 0x45, 0x85, 0xc0, 0x74, 0x29] },
    Site { what: "set_walk", rva: 0x0087_4631, bytes: &[0xd1, 0x31, 0xc0, 0x48, 0x85, 0xd2, 0x74, 0x0f, 0x31, 0xc0, 0x39, 0x0a, 0x74, 0x0d, 0x48, 0x8b, 0x52, 0x20, 0x48, 0x85] },
    Site { what: "draw_read", rva: 0x02BD_4FE3, bytes: &[0x41, 0x8b, 0x8e, 0xf0, 0x01, 0x00, 0x00, 0xe8, 0x71, 0x01, 0x00, 0x00] },
    Site { what: "writer", rva: 0x0053_DCFB, bytes: &[0x8b, 0x03, 0x89, 0x86, 0xf0, 0x01, 0x00, 0x00, 0x8b, 0x43, 0x04, 0x89, 0x86, 0xf4, 0x01, 0x00, 0x00] },
    Site { what: "ramp_node", rva: 0x01E4_6C53, bytes: &[0xb9, 0x10, 0x01, 0x00, 0x00, 0xc5, 0xf8, 0x77, 0xe8, 0xd0, 0x04, 0x15, 0x03] },
    Site { what: "set_node", rva: 0x01E2_8B2E, bytes: &[0xb9, 0x28, 0x00, 0x00, 0x00, 0xe8, 0xf8, 0xe5, 0x16, 0x03] },
    Site {
        what: "pool_get",
        rva: 0x04E4_F7C0,
        bytes: &[0x83, 0xf9, 0xff, 0x74, 0x23, 0x48, 0x8b, 0x15, 0xac, 0x7f, 0xdc, 0x02, 0x0f, 0xb7, 0xc1, 0x8b, 0x14, 0x82, 0x31, 0xca, 0xf7, 0xc2, 0x00, 0x00, 0xff, 0x00, 0x75, 0x0c, 0x48, 0x8b, 0x0d, 0xc5],
    },
    Site { what: "look_get", rva: 0x0517_7610, bytes: &[0x48, 0x8b, 0x81, 0x50, 0x01, 0x00, 0x00, 0xc3] },
    Site { what: "walk_a", rva: 0x035E_1EC6, bytes: &[0xff, 0x90, 0x18, 0x01, 0x00, 0x00] },
    Site {
        what: "walk_b",
        rva: 0x035E_1EE5,
        bytes: &[0x48, 0x89, 0xd9, 0x48, 0xc1, 0xe9, 0x05, 0x8b, 0x8c, 0x8f, 0x84, 0x03, 0x00, 0x00, 0x0f, 0xa3, 0xd9, 0x73, 0x5e, 0x48, 0x8b, 0x4f, 0x20, 0x48, 0x69, 0xd3, 0x10, 0x01, 0x00, 0x00, 0x81, 0x7c],
    },
    Site {
        what: "walk_c",
        rva: 0x035E_1F0D,
        bytes: &[0x48, 0x8b, 0x8f, 0xe0, 0x00, 0x00, 0x00, 0x48, 0x89, 0xda, 0x48, 0xc1, 0xe2, 0x04, 0x44, 0x0f, 0xb7, 0x74, 0x11, 0x08, 0x4d, 0x85, 0xf6, 0x74, 0x30, 0x4c, 0x8b, 0x3c, 0x11, 0x41, 0xc1, 0xe6],
    },
    // mov edx,16; jmp alloc(size, align): the allocator the tables' own code uses for their nodes
    Site { what: "alloc16", rva: 0x04F9_7130, bytes: &[0xba, 0x10, 0x00, 0x00, 0x00, 0xe9, 0x36, 0x50, 0xe0, 0xff] },
];
const RVA_ALLOC16: usize = 0x04F9_7130;
/// Ramp table: bucket array, u32 bucket count at +8, u32 entry count at +0x10 (PROVEN: 0x1E46B1E / 0x1E46B9A).
const RVA_RAMPS: usize = 0x07BD_FDC0;
/// Set table, the same lay-out (PROVEN: 0x874624, 0x1E28AFC, 0x1E28A7E).
const RVA_SETS: usize = 0x07BD_FEF0;
/// Hair pool: u32 generations, then the hair pointers (PROVEN: 0x4E4F7C5 and the load after it).
const RVA_INST_GEN: usize = 0x07C1_7778;
const RVA_INST_PTR: usize = 0x07C1_77A8;
const RVA_PLAYER_PED: usize = 0x0AB5_6E38;
const PED_RECORD: usize = 0x20;
const REC_MODEL_KEY: usize = 0x60;

#[derive(Clone, Copy)]
struct Map {
    rva: usize,
    node: usize,
    next: usize,
    rec: usize,
}
const RAMPS: Map = Map { rva: RVA_RAMPS, node: hc::RAMP_NODE, next: hc::RAMP_NEXT, rec: hc::RAMP_REC };
const SETS: Map = Map { rva: RVA_SETS, node: hc::SET_NODE, next: hc::SET_NEXT, rec: hc::SET_REC };

fn rd(a: usize) -> Option<usize> {
    crate::preview_copy::rd(a)
}
fn rd32(a: usize) -> Option<u32> {
    let mut b = [0u8; 4];
    (a >= 0x10000 && crate::mem::bytes(a, &mut b)).then(|| u32::from_le_bytes(b))
}
fn poke(at: usize, b: &[u8]) -> bool {
    crate::mem::write_bytes(at, b)
}
fn model_of(ped: usize) -> Option<u64> {
    crate::mem::u64(rd(ped + PED_RECORD)? + REC_MODEL_KEY).filter(|k| *k != 0)
}

/// Bucket array and bucket count of a table, when sane.
fn table(base: usize, m: Map) -> Option<(usize, u32)> {
    let b = rd(base + m.rva)?;
    let n = rd32(base + m.rva + 8)?;
    hc::table_ok(b, n).then_some((b, n))
}

/// The node of `key` (walked as the title's look-up does: bucket key % n, chain through `next`).
fn find(base: usize, m: Map, key: u32) -> Result<Option<usize>, &'static str> {
    let (b, n) = table(base, m).ok_or("the title's colour table cannot be read")?;
    let mut node = rd(b + hc::bucket(key, n) * 8).unwrap_or(0);
    let mut steps = 0;
    while node != 0 {
        if node < 0x10000 || node & 7 != 0 || steps > 4096 {
            return Err("a chain of the title's colour table is not as expected");
        }
        if rd32(node) == Some(key) {
            return Ok(Some(node));
        }
        node = rd(node + m.next).ok_or("a chain of the title's colour table cannot be read")?;
        steps += 1;
    }
    Ok(None)
}

/// A node of ours into its table unless its key is there already (an earlier copy of this DLL made it): the node is
/// filled first, linked to the bucket's head, then swapped in at the head with a compare-and-swap; nothing of the
/// title's moves. Never resizes (only the title's loader lays a table out); refused past 4 entries per bucket.
fn enter(base: usize, m: Map, img: &[u8]) -> Result<usize, &'static str> {
    let key = u32::from_le_bytes([img[0], img[1], img[2], img[3]]);
    if let Some(n) = find(base, m, key)? {
        return Ok(n);
    }
    let (b, n) = table(base, m).ok_or("the title's colour table cannot be read")?;
    let count = rd32(base + m.rva + 0x10).unwrap_or(u32::MAX);
    if !hc::capacity_ok(count, n, 1) {
        return Err("the title's colour table is full (left alone)");
    }
    let alloc: extern "win64" fn(usize) -> usize = unsafe { std::mem::transmute(base + RVA_ALLOC16) };
    let Ok(node) = crate::guard::guarded(|| alloc(m.node)) else {
        return Err("the title's allocator faulted");
    };
    if node < 0x10000 || node & 15 != 0 {
        return Err("the title's allocator gave no memory");
    }
    if !poke(node, img) {
        return Err("our node cannot be written");
    }
    let slot = b + hc::bucket(key, n) * 8;
    for _ in 0..8 {
        let head = rd(slot).unwrap_or(0);
        if !poke(node + m.next, &(head as u64).to_le_bytes()) {
            return Err("our node cannot be linked");
        }
        let cas = crate::guard::guarded(|| {
            let atom = unsafe { &*(slot as *const std::sync::atomic::AtomicUsize) };
            atom.compare_exchange(head, node, AcqRel, Acquire).is_ok()
        });
        match cas {
            Ok(true) => return Ok(node),
            Ok(false) => {}
            Err(_) => return Err("the title's colour table bucket faulted"),
        }
    }
    Err("the title's colour table kept changing")
}

struct Hair {
    handle: u32,
    inst: usize,
    target: usize,
}

fn inst(base: usize, handle: u32) -> Option<usize> {
    if handle == u32::MAX {
        return None;
    }
    let (gens, ptrs) = (rd(base + RVA_INST_GEN)?, rd(base + RVA_INST_PTR)?);
    let i = (handle & 0xFFFF) as usize;
    let g = rd32(gens + i * 4)?;
    if (g ^ handle) & 0xFF_0000 != 0 {
        return None;
    }
    rd(ptrs + i * 8).filter(|p| p & 7 == 0)
}

/// The strand hair of a ped, as the title walks the played one's (0x35E1E90): ped+0x28 handler, its +0x150 appearance,
/// the pieces in use (+0x384 bits, +0x20 array of 0x110, place at +0x1C), their hair handles ([+0xE0] + piece * 16).
fn walk(base: usize, ped: usize, out: &mut Vec<Hair>) -> bool {
    out.clear();
    let Some(app) = rd(ped + 0x28).and_then(|h| rd(h + 0x150)) else { return false };
    let Some(n) = rd32(app + 0x1C).filter(|n| *n <= 224) else { return false };
    if n == 0 {
        return true;
    }
    let (Some(pieces), Some(lists)) = (rd(app + 0x20), crate::mem::u64(app + 0xE0).map(|v| v as usize)) else { return false };
    let mut bits = [0u8; 28];
    if !crate::mem::bytes(app + 0x384, &mut bits) {
        return false;
    }
    for i in 0..n as usize {
        if bits[i >> 3] >> (i & 7) & 1 == 0 {
            continue;
        }
        let Some(place) = rd32(pieces + i * 0x110 + 0x1C) else { return false };
        let Some(target) = hc::target_of_place(place) else { continue };
        if lists < 0x10000 {
            continue;
        }
        let (Some(p), Some(cnt)) = (rd(lists + i * 0x10), rd32(lists + i * 0x10 + 8).map(|c| c & 0xFFFF)) else { continue };
        if cnt == 0 || cnt > 64 {
            continue;
        }
        for k in 0..cnt as usize {
            if let Some(handle) = rd32(p + k * 4) {
                if let Some(inst) = inst(base, handle) {
                    out.push(Hair { handle, inst, target });
                }
            }
        }
    }
    true
}

struct Orig {
    name: u32,
    back: hc::Back,
}

struct St {
    checked: bool,
    off: bool,
    ready: bool,
    next_try: u64,
    curve: [u8; hc::CURVE_LEN],
    /// Our nodes: ramps[4] and set per (slot, target), once entered.
    made: [[Option<([usize; 4], usize)>; hc::TARGETS]; hc::SLOTS],
    /// The colour each (slot, target) is baked in now.
    baked: [[Option<hc::HairCol>; hc::TARGETS]; hc::SLOTS],
    fails: [[u32; hc::TARGETS]; hc::SLOTS],
    orig: HashMap<u32, Orig>,
    gate: cac_body_pure::Gate,
    loaded: bool,
    saved_rev: u64,
    dirty_at: Option<u64>,
    rest_until: u64,
    fights: u32,
    writes: u32,
    writes_since: u64,
    last_lead: [Option<usize>; 2],
    active_key: [u64; hc::LEADS],
    last_player: usize,
    last_copy: usize,
    /// The player's model when the twin lists were built: a model swap makes them stale.
    last_player_model: u64,
    /// Other peds of the player's model (the mirror's / cutscene clones), partner lead peds, and when they were last looked up.
    twins: Vec<usize>,
    partner_twins: Vec<usize>,
    twins_at: u64,
    hairs: Vec<Hair>,
    /// Both tables' (buckets, bucket count, entry count) and since when they stood still (Modmee: 5 s before any
    /// entry of ours, so the title is done filling them).
    sig: u64,
    still_since: u64,
    /// Dedicated colour sets for mask fur strands (`MASK_ITEMS`).
    mask_made: [Option<([usize; 4], usize)>; MASK_ITEMS.len()],
    mask_baked: [Option<[u8; 3]>; MASK_ITEMS.len()],
    mask_orig: HashMap<u32, u32>,
    /// Stock mask colour sets already logged by `probe_stock_set` (per-zone strand dye research, 12-12).
    stock_probed: Vec<u32>,
    /// Fur strand zone sets of ours (`strand_zones_logic::zone_names`): set name -> (ramp nodes, set node), and the
    /// four ramp colours each was last baked with.
    zone_made: HashMap<u32, ([usize; 4], usize)>,
    zone_baked: HashMap<u32, ([[u8; 3]; 4], Option<[u8; 3]>)>,
    /// (parent, error) already logged: a refused zone set is retried each tick but logged once.
    zone_err_noted: Vec<(u32, &'static str)>,
    /// Read-only map check tries left (Modmee 0.31.16 hc_check_snapshot) and when the next may run.
    map_checks: u8,
    map_check_at: u64,
}

fn table_sig(base: usize) -> u64 {
    let mut h = 0x9E37_79B9_7F4A_7C15u64;
    for m in [RAMPS, SETS] {
        for x in [rd(base + m.rva).unwrap_or(0) as u64, u64::from(rd32(base + m.rva + 8).unwrap_or(0)), u64::from(rd32(base + m.rva + 0x10).unwrap_or(0))] {
            h = (h ^ x).wrapping_mul(0x1_0000_0001_B3);
        }
    }
    h
}

static ST: Mutex<Option<St>> = Mutex::new(None);

fn note(what: &str, detail: &str) {
    crate::probe_live::emit_ext(&format!("hair_colour_{what}"), &[("detail", detail.to_string())]);
}

fn note_with(what: &str, detail: impl FnOnce() -> String) {
    crate::probe_live::emit_lazy("hair_colour_", what, detail);
}

fn refuse(st: &mut St, why: &str) {
    st.off = true;
    let mut g = hc::lock();
    g.enabled = false;
    g.ready = false;
    g.reason = why.to_string();
    drop(g);
    note("refused", why);
}

/// The title's own black ramp baked our way gives the title's own colours: the lay-out is the one this was read from.
fn layout_check(base: usize, st: &mut St) -> Result<(), &'static str> {
    let node = find(base, RAMPS, hc::STOCK_RAMP)?.ok_or("the title's colours are not loaded yet")?;
    let rec = node + RAMPS.rec;
    let mut raw = [0u8; 0x40];
    let mut px = [0u8; 64];
    if !crate::mem::bytes(rec + hc::R_STOPS, &mut raw) || !crate::mem::bytes(rec + hc::R_PX, &mut px) || !crate::mem::bytes(rec + hc::R_CURVE, &mut st.curve) {
        return Err("the title's own black cannot be read");
    }
    let f = |i: usize| f32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
    let stops: [[f32; 4]; 4] = std::array::from_fn(|s| std::array::from_fn(|c| f(s * 4 + c)));
    let pxs: [u32; 16] = std::array::from_fn(|i| u32::from_le_bytes([px[i * 4], px[i * 4 + 1], px[i * 4 + 2], px[i * 4 + 3]]));
    if !hc::stock_matches(&stops, &pxs) {
        return Err("LAYOUT");
    }
    Ok(())
}

/// Our set of (slot, target) in the title's tables, baked in colour `c`. Ramps first: the title reads a set's ramps.
fn make(base: usize, st: &mut St, slot: usize, t: usize, c: &hc::HairCol) -> Result<(), &'static str> {
    if st.baked[slot][t] == Some(*c) && st.made[slot][t].is_some() {
        return Ok(());
    }
    let names = hc::names(slot, t);
    let (ramps, set) = hc::colour_images(&names, c, &st.curve);
    match st.made[slot][t] {
        None => {
            let mut nodes = [0usize; 4];
            for r in 0..4 {
                nodes[r] = enter(base, RAMPS, &ramps[r])?;
            }
            let s = enter(base, SETS, &set)?;
            // found from an earlier copy of the DLL: recoloured below like any other change
            st.made[slot][t] = Some((nodes, s));
        }
        Some(_) => {}
    }
    let (nodes, s) = st.made[slot][t].unwrap();
    // recoloured in place (Modmee hc_bake): stops, the 16 colours, the average; then the set's average
    for r in 0..4 {
        let at = nodes[r] + RAMPS.rec;
        let img = &ramps[r][RAMPS.rec..];
        if rd32(nodes[r]) != Some(names.ramps[r])
            || !poke(at + hc::R_STOPS, &img[hc::R_STOPS..hc::R_STOPS + 0x40])
            || !poke(at + hc::R_PX, &img[hc::R_PX..hc::R_PX + 64])
            || !poke(at + hc::R_AVG, &img[hc::R_AVG..hc::R_AVG + 4])
        {
            st.made[slot][t] = None;
            return Err("our ramp cannot be recoloured");
        }
    }
    let avg = &set[SETS.rec + hc::S_AVG..SETS.rec + hc::S_AVG + 4];
    if rd32(s) != Some(names.set) || !poke(s + SETS.rec + hc::S_AVG, avg) {
        st.made[slot][t] = None;
        return Err("our set cannot be recoloured");
    }
    st.baked[slot][t] = Some(*c);
    Ok(())
}

/// One ped: every strand hair of a coloured target names our set; hair of a target turned off gets the title's name
/// back. Returns the writes made.
fn apply(base: usize, st: &mut St, ped: usize, slot: usize, spec: &hc::Spec, now: u64, who: &str) -> u32 {
    let ours = ours_sets();
    let mut hairs = std::mem::take(&mut st.hairs);
    let mut writes = 0;
    if walk(base, ped, &mut hairs) {
        for t in 0..hc::TARGETS {
            if spec[t].on && st.fails[slot][t] < 4 {
                if let Err(e) = make(base, st, slot, t, &spec[t]) {
                    st.fails[slot][t] += 1;
                    note_with("refused", || format!("{who} target {t}: {e}"));
                }
            }
        }
        for h in &hairs {
            let at = h.inst + hc::HAIR_SET_NAME;
            let Some(cur) = rd32(at) else { continue };
            let want_ours = spec[h.target].on && st.made[slot][h.target].is_some();
            let mine = set_of(slot, h.target);
            if want_ours {
                if cur == mine {
                    continue;
                }
                if !ours.contains(&cur) {
                    let o = st.orig.entry(h.handle).or_insert(Orig { name: cur, back: hc::Back::default() });
                    if o.name != cur {
                        o.name = cur; // the title gave a new look its own name: that is the one to restore
                    } else if o.back.again(now) {
                        st.fights += 1;
                        st.rest_until = now + hc::REST_MS;
                        note_with("refused", || format!("{who}: the title kept putting its own colour back (fight {})", st.fights));
                        return writes;
                    }
                }
                if poke(at, &mine.to_le_bytes()) {
                    writes += 1;
                    note_with("set", || format!("{who} target {} hair {:08x} set {mine:08x}", h.target, h.handle));
                }
            } else if ours.contains(&cur) {
                if let Some(o) = st.orig.get(&h.handle) {
                    if poke(at, &o.name.to_le_bytes()) {
                        writes += 1;
                        note_with("restored", || format!("{who} target {} hair {:08x} set {:08x}", h.target, h.handle, o.name));
                    }
                }
            }
        }
    }
    st.hairs = hairs;
    writes
}

fn char_file_name(lead: usize, key: u64) -> String {
    if key == 0 || key == hc::LUCIA_MODEL || key == hc::JASON_MODEL {
        hc::file_name(lead)
    } else {
        format!("villain-wear-haircol-{key:016x}.txt")
    }
}

fn load_char_look(lead: usize, key: u64) -> hc::LeadLook {
    let fname = char_file_name(lead, key);
    let text = crate::beside(&fname)
        .and_then(|p| std::fs::read_to_string(p).ok())
        .filter(|t| t.len() < 64 * 1024);
    if let Some(t) = text {
        let (l, bad) = hc::lead_from_text(&t);
        if bad > 0 {
            note_with("refused", || format!("{}: {bad} unreadable lines in {fname}", hc::lead_name(lead)));
        }
        l
    } else {
        hc::LeadLook::default()
    }
}

fn save_char_look(lead: usize, key: u64, l: &hc::LeadLook) {
    let fname = char_file_name(lead, key);
    if let Some(p) = crate::beside(&fname) {
        let tmp = p.with_extension("tmp");
        if std::fs::write(&tmp, hc::lead_to_text(l)).is_ok() {
            let _ = std::fs::rename(&tmp, &p);
        }
    }
}

fn load_files(st: &mut St) {
    let mut g = hc::lock();
    for lead in 0..hc::LEADS {
        let key = if lead == hc::LUCIA { hc::LUCIA_MODEL } else { hc::JASON_MODEL };
        st.active_key[lead] = key;
        g.leads[lead] = load_char_look(lead, key);
    }
    g.loaded = true;
    st.saved_rev = g.rev;
    st.loaded = true;
}

fn save_files(st: &mut St, now: u64) {
    let (rev, leads) = {
        let g = hc::lock();
        (g.rev, g.leads)
    };
    if rev == st.saved_rev {
        st.dirty_at = None;
        return;
    }
    let at = *st.dirty_at.get_or_insert(now);
    if now.saturating_sub(at) < 500 {
        return;
    }
    for (lead, l) in leads.iter().enumerate() {
        save_char_look(lead, st.active_key[lead], l);
    }
    st.saved_rev = rev;
    st.dirty_at = None;
}

/// Owner 12-12 ("the custom hair color still takes a second or two to load in"): the colour goes on this long after a
/// load or fade ends (was the shared 2.5 s), once the title's colour tables held still this long (was 5 s, polled 1 s).
const HAIR_SETTLE_MS: u64 = 150;
const TABLES_STILL_MS: u64 = 300;

/// Masks on the Fox model (`masksnovelty_mr1_060`: b6f2da7a, 86d1eaad, ef7eb545) and the Wolf
/// masks (ed18ae9d): their strands are not dyed yet, only their stock colour sets are logged (per-zone dye research).
const PROBE_ONLY_MASKS: [u32; 3] = [0xb6f2_da7a, 0xef7e_b545, 0xed18_ae9d];
const MASK_ITEMS: [u32; 6] = [0xc698_79c5, 0x73a6_2cb1, 0xf253_ef95, 0x5e56_9f2f, 0x86d1_eaad, 0xe97f_e5f6];

fn mask_names(idx: usize) -> hc::Names {
    let j = cac_body_pure::face::joaat;
    hc::Names {
        ramps: [0, 1, 2, 3].map(|r| j(&format!("villainwear_maskfur_{idx}_r{r}"))),
        set: j(&format!("villainwear_maskfur_{idx}")),
    }
}

/// Every name of ours, computed once: the names are fixed and `hc::all_set_names` formats and hashes 6 strings and
/// allocates a Vec per call (it ran 3-5 times a tick).
fn ours_sets() -> &'static [u32] {
    static ALL: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    ALL.get_or_init(hc::all_set_names)
}

/// `hc::names(slot, target).set`, computed once per (slot, target).
fn set_of(slot: usize, target: usize) -> u32 {
    static SETS: std::sync::OnceLock<[[u32; hc::TARGETS]; hc::SLOTS]> = std::sync::OnceLock::new();
    SETS.get_or_init(|| std::array::from_fn(|s| std::array::from_fn(|t| hc::names(s, t).set)))[slot][target]
}

/// `mask_names(idx).set` of every mask item, computed once.
fn mask_sets() -> &'static [u32; MASK_ITEMS.len()] {
    static SETS: std::sync::OnceLock<[u32; MASK_ITEMS.len()]> = std::sync::OnceLock::new();
    SETS.get_or_init(|| std::array::from_fn(|m| mask_names(m).set))
}

/// `sz::zone_names(parent, slot)` remembered (it formats and hashes 10 strings): one entry per worn strand item and
/// ped kind, bounded.
fn zone_names_of(parent: u32, slot: u8) -> hc::Names {
    static CACHE: Mutex<Vec<((u32, u8), hc::Names)>> = Mutex::new(Vec::new());
    if let Ok(mut g) = CACHE.lock() {
        if let Some((_, n)) = g.iter().find(|(k, _)| *k == (parent, slot)) {
            return *n;
        }
        let n = sz::zone_names(parent, slot);
        if g.len() < 512 {
            g.push(((parent, slot), n));
        }
        return n;
    }
    sz::zone_names(parent, slot)
}

/// Compensates for multiplicative blending with each mask's vanilla fur albedo so the final hue matches the bodysuit:
/// Fox / Custom Fox = orange `[0.82, 0.42, 0.18]`, Cat / Custom Cat = warm tan `[0.76, 0.62, 0.36]`,
/// Wolf = pink `[0.85, 0.28, 0.40]`, German Shepherd / neutral = `[1.0, 1.0, 1.0]`.
fn mask_compensate_rgb(idx: usize, [r, g, b]: [u8; 3]) -> [f32; 3] {
    let base = match MASK_ITEMS.get(idx).copied() {
        Some(0xc698_79c5 | 0x86d1_eaad) => [0.82f32, 0.42, 0.18], // Fox / Fox Custom Eyes
        Some(0xf253_ef95 | 0xe97f_e5f6) => [0.76, 0.62, 0.36],    // Cat / Cat Custom Eyes
        Some(0x5e56_9f2f) => [0.85, 0.28, 0.40],                  // Wolf
        _ => [1.0, 1.0, 1.0],                                     // German Shepherd 73a62cb1 / neutral
    };
    let c = [
        (r as f32 / 255.0) / base[0],
        (g as f32 / 255.0) / base[1],
        (b as f32 / 255.0) / base[2],
    ];
    let mx = c[0].max(c[1]).max(c[2]);
    if mx > 1.0 {
        [c[0] / mx, c[1] / mx, c[2] / mx]
    } else {
        c
    }
}

fn rgb_to_haircol(idx: usize, rgb: [u8; 3]) -> hc::HairCol {
    let [rf, gf, bf] = mask_compensate_rgb(idx, rgb);
    let mx = rf.max(gf).max(bf);
    let mn = rf.min(gf).min(bf);
    let d = mx - mn;
    let h = if d < 1e-6 {
        0.0
    } else if (mx - rf).abs() < 1e-6 {
        60.0 * (((gf - bf) / d).rem_euclid(6.0))
    } else if (mx - gf).abs() < 1e-6 {
        60.0 * ((bf - rf) / d + 2.0)
    } else {
        60.0 * ((rf - gf) / d + 4.0)
    };
    let s = if mx < 1e-6 { 0.0 } else { d / mx };
    hc::HairCol {
        on: true,
        h: (h.round() as i32).rem_euclid(360),
        s: (s * 100.0).round() as i32,
        v: (mx.powf(0.5) * 100.0).round().clamp(30.0, 100.0) as i32,
        streak: 0,
        ..hc::HairCol::default()
    }
}

fn make_mask_set(base: usize, st: &mut St, idx: usize, rgb: [u8; 3]) -> Option<u32> {
    let names = mask_names(idx);
    if st.mask_baked[idx] == Some(rgb) && st.mask_made[idx].is_some() {
        return Some(names.set);
    }
    let col = rgb_to_haircol(idx, rgb);
    let (ramps, set) = hc::colour_images(&names, &col, &st.curve);
    match st.mask_made[idx] {
        Some(n) => {
            // in place, like `make` (was the whole record from +0x10: that wrote 0 over the node's `next` link at
            // +0x100 / +0x20 and cut the title's own nodes behind ours out of the bucket chain)
            if !recolour(n, &names, &ramps, &set) {
                st.mask_made[idx] = None;
                return None;
            }
        }
        None => {
            let mut rn = [0usize; 4];
            for r in 0..4 {
                rn[r] = enter(base, RAMPS, &ramps[r]).ok()?;
            }
            let sn = enter(base, SETS, &set).ok()?;
            st.mask_made[idx] = Some((rn, sn));
        }
    }
    st.mask_baked[idx] = Some(rgb);
    Some(names.set)
}

/// The 16 rendered colours of each ramp of a colour set (Modmee 0.31.16 hc_read_palette); reads only.
fn read_palette(base: usize, set: u32) -> Option<crate::hair_map_logic::MapColours> {
    let sn = find(base, SETS, set).ok()??;
    let mut out = crate::hair_map_logic::MapColours::default();
    for r in 0..4 {
        let name = rd32(sn + SETS.rec + hc::S_RAMPS + r * 4)?;
        let rn = find(base, RAMPS, name).ok()??;
        for j in 0..16 {
            out.px[r][j] = rd32(rn + RAMPS.rec + hc::R_PX + j * 4)?;
        }
    }
    Some(out)
}

/// Modmee 0.31.16 hc_check_snapshot: once the tables are checked, the played one's head hair palette is read and
/// every group/segment edit is tried on a local copy (no writes). Logs `hair_colour_map_check`.
fn map_check(base: usize, st: &mut St, ped: usize, now: u64) {
    if st.map_checks == 0 || now < st.map_check_at || ped < 0x1_0000 {
        return;
    }
    st.map_checks -= 1;
    st.map_check_at = now + 5_000;
    let mut hair = Vec::new();
    if !walk(base, ped, &mut hair) {
        return;
    }
    let ours = ours_sets();
    let Some(set) = hair.iter().filter(|h| h.target == 0).filter_map(|h| rd32(h.inst + hc::HAIR_SET_NAME)).find(|n| *n != 0 && !ours.contains(n)) else {
        note("map_check", "no readable strand palette on the played body this pass");
        return;
    };
    let Some(m) = read_palette(base, set) else {
        note_with("map_check", || format!("set={set:08x} not readable"));
        return;
    };
    st.map_checks = 0;
    let (distinct, passed) = crate::hair_map_logic::isolation_check(&m);
    let rows: Vec<String> = m.px.iter().map(|r| format!("{:06x}/{:06x}/{:06x}/{:06x}", r[0] & 0xFF_FFFF, r[5] & 0xFF_FFFF, r[10] & 0xFF_FFFF, r[15] & 0xFF_FFFF)).collect();
    note_with("map_check", || format!("set={set:08x} distinct_ramps={distinct} isolated_edits={passed}/16 rows={} (local copy, no writes)", rows.join(",")));
}

/// Recolours a set of ours in place (Modmee hc_bake): each ramp's stops, 16 colours and average, then the set's
/// average. Names checked first; the nodes' keys, curves and `next` links are never written.
fn recolour(nodes: ([usize; 4], usize), names: &hc::Names, ramps: &[[u8; hc::RAMP_NODE]; 4], set: &[u8; hc::SET_NODE]) -> bool {
    for r in 0..4 {
        let at = nodes.0[r] + RAMPS.rec;
        let img = &ramps[r][RAMPS.rec..];
        if rd32(nodes.0[r]) != Some(names.ramps[r])
            || !poke(at + hc::R_STOPS, &img[hc::R_STOPS..hc::R_STOPS + 0x40])
            || !poke(at + hc::R_PX, &img[hc::R_PX..hc::R_PX + 64])
            || !poke(at + hc::R_AVG, &img[hc::R_AVG..hc::R_AVG + 4])
        {
            return false;
        }
    }
    let avg = &set[SETS.rec + hc::S_AVG..SETS.rec + hc::S_AVG + 4];
    rd32(nodes.1) == Some(names.set) && poke(nodes.1 + SETS.rec + hc::S_AVG, avg)
}

/// The zone set of ours for one item's strands on one ped kind, entered or recoloured to these four ramp colours.
/// `Ok((set, baked))`: `baked` when its colours changed this call.
fn make_zone_set(base: usize, st: &mut St, parent: u32, slot: u8, rgbs: [[u8; 3]; 4], tip: Option<[u8; 3]>) -> Result<(u32, bool), &'static str> {
    let names = zone_names_of(parent, slot);
    let key = (rgbs, tip);
    if st.zone_baked.get(&names.set) == Some(&key) && st.zone_made.contains_key(&names.set) {
        return Ok((names.set, false));
    }
    if !st.zone_made.contains_key(&names.set) && st.zone_made.len() >= sz::ZONE_SETS_MAX {
        return Err("zone_sets_max");
    }
    let alb = sz::albedo_of(parent);
    let cols = rgbs.map(|c| sz::rgb_to_haircol_tipped_for(parent, alb, c, tip));
    let (ramps, set) = sz::zone_images(&names, &cols, &st.curve);
    match st.zone_made.get(&names.set).copied() {
        Some(n) => {
            if !recolour(n, &names, &ramps, &set) {
                st.zone_made.remove(&names.set);
                st.zone_baked.remove(&names.set);
                return Err("our zone set cannot be recoloured");
            }
        }
        None => {
            let mut rn = [0usize; 4];
            for r in 0..4 {
                rn[r] = enter(base, RAMPS, &ramps[r])?;
            }
            let sn = enter(base, SETS, &set)?;
            // found from an earlier copy of the DLL: recoloured in place so it holds these colours
            if !recolour((rn, sn), &names, &ramps, &set) {
                return Err("our zone set cannot be recoloured");
            }
            st.zone_made.insert(names.set, (rn, sn));
        }
    }
    st.zone_baked.insert(names.set, key);
    Ok((names.set, true))
}

/// The Fur tab zone colours of a worn piece's strands (`strand_zones_logic::source_of`), when it has any.
fn zone_colours(item: u32, lead: Option<cac_core::colourway::Lead>, live: &[(u32, u32, cac_core::colourway::Colourway)], pal: Option<&cac_core::fur_palette::PaletteTable>) -> (u32, sz::Source, sz::ZoneRgb) {
    let (parent, child_cw) = sz::parent_of(item, live);
    let src = sz::source_of(parent);
    let zones = sz::zone_rgbs(src, crate::mat_override::mask_part_rgb, crate::mat_override::mask_part_default, |of| {
        // the worn colourway child's own rows first (what the mesh shows), else the lead's book entry
        let cw = child_cw.filter(|_| of == parent).or_else(|| lead.and_then(|l| crate::add_items::colourway_of(l, of)))?;
        Some(sz::colourway_rgbs(pal?, &cw))
    });
    (parent, src, zones)
}

type LiveChildren = Vec<(u32, u32, cac_core::colourway::Colourway)>;

/// Dyes (or restores) the fur strand instances (`inst + 0x1F0`) of worn items. With `strand_zones = on` an item whose
/// Fur tab zones have colours (mask parts or a colourway) gets a set of ours with one ramp per zone; otherwise the
/// Fox (`c69879c5`), Cat (`f253ef95`) and Wolf (`5e569f2f`) masks keep the one-colour Part 0 ("Main Fur") set.
/// Returns how many hair objects it wrote (counted by the fight guard).
fn apply_mask_fur(base: usize, st: &mut St, ped: usize, slot: u8, lead: Option<cac_core::colourway::Lead>, who: &str, live_opt: &mut Option<LiveChildren>) -> usize {
    let mut wrote = 0;
    let zones_on = ZONES_ON.load(Relaxed);
    if ped < 0x1_0000 {
        return 0;
    }
    let Some(app) = rd(ped + 0x28).and_then(|h| rd(h + 0x150)) else { return 0 };
    let Some(n) = rd32(app + 0x1C).filter(|n| *n <= 224) else { return 0 };
    if n == 0 {
        return 0;
    }
    let (Some(pieces), Some(lists)) = (rd(app + 0x20), crate::mem::u64(app + 0xE0).map(|v| v as usize)) else { return 0 };
    if lists < 0x1_0000 {
        return 0;
    }
    // Check active-piece bitmask (app + 0x384) just like walk(), so stale/inactive slots are never poked.
    let mut active_bits = [0u8; 28];
    let has_bits = crate::mem::bytes(app + 0x384, &mut active_bits);
    // Defer mutex lock + Vec clone until a worn piece actually has strands.
    let mut pal_guard: Option<std::sync::MutexGuard<'_, Option<cac_core::fur_palette::PaletteTable>>> = None;
    for i in 0..n as usize {
        if has_bits && (active_bits[i >> 3] >> (i & 7)) & 1 == 0 {
            continue;
        }
        let Some(item) = rd32(pieces + i * 0x110 + 0x10) else { continue };
        // only pieces with strands: the hair list first (cheap), the zone colours after
        let (Some(p), Some(cnt)) = (rd(lists + i * 0x10), rd32(lists + i * 0x10 + 8).map(|c| c & 0xFFFF)) else { continue };
        if cnt == 0 || cnt > 64 {
            continue;
        }
        let idx = MASK_ITEMS.iter().position(|&m| m == item);
        let (parent, src, zones) = if zones_on {
            let live = live_opt.get_or_insert_with(crate::add_items::live_colourway_children);
            if pal_guard.is_none() {
                pal_guard = PALETTES.try_lock().ok();
            }
            let pal = pal_guard.as_ref().and_then(|g| g.as_ref());
            zone_colours(item, lead, live, pal)
        } else {
            (item, sz::Source::Colourway { item }, [None; sz::ZONES])
        };
        let zone_set = sz::fill_zones_for(parent, zones).map(|z| {
            let map = sz::ramp_zone_map_for(parent, sz::mix_of(parent));
            let rgbs = sz::ramp_rgbs(map, z);
            let tip = sz::even_tip_rgb(map, z);
            (map, rgbs, make_zone_set(base, st, parent, slot, rgbs, tip))
        });
        let zone_names = [zone_names_of(parent, 0).set, zone_names_of(parent, 1).set];
        if let Some((map, rgbs, Err(e))) = &zone_set {
            if !st.zone_err_noted.contains(&(parent, *e)) && st.zone_err_noted.len() < 256 {
                st.zone_err_noted.push((parent, *e));
                let line = sz::zone_note(who, item, parent, &src, 0, *map, &zones, rgbs, cnt as usize, 0, false);
                note_with("strand_zones", || format!("{line} err={e}"));
            }
        }
        let zone_target = zone_set.as_ref().and_then(|(_, _, r)| r.as_ref().ok().copied());
        if zone_target.is_none() && idx.is_none() && zone_names.iter().all(|z| !st.zone_made.contains_key(z)) {
            if !PROBE_ONLY_MASKS.contains(&item) {
                continue;
            }
        }
        if let Some((target_set, baked)) = zone_target {
            let mut w = 0;
            for k in 0..cnt as usize {
                let Some(handle) = rd32(p + k * 4) else { continue };
                let Some(hi) = inst(base, handle) else { continue };
                let Some(cur) = rd32(hi + hc::HAIR_SET_NAME) else { continue };
                if cur == target_set {
                    continue;
                }
                let ours = zone_names.contains(&cur) || mask_sets().contains(&cur);
                if !ours {
                    st.mask_orig.entry(handle).or_insert(cur);
                    if !st.stock_probed.contains(&cur) {
                        st.stock_probed.push(cur);
                        probe_stock_set(base, item, cur);
                    }
                }
                if poke(hi + hc::HAIR_SET_NAME, &target_set.to_le_bytes()) {
                    w += 1;
                }
            }
            if w > 0 || baked {
                // once per new colouring or newly named strands (a fight shows as repeated lines with wrote > 0)
                let (map, rgbs, _) = zone_set.unwrap();
                note("strand_zones", &sz::zone_note(who, item, parent, &src, target_set, map, &zones, &rgbs, cnt as usize, w, true));
            }
            wrote += w;
            continue;
        }
        // no zone colours (any more): strands still naming a zone set of ours go back to the title's set
        for k in 0..cnt as usize {
            let Some(handle) = rd32(p + k * 4) else { continue };
            let Some(hi) = inst(base, handle) else { continue };
            let Some(cur) = rd32(hi + hc::HAIR_SET_NAME) else { continue };
            if zone_names.contains(&cur) {
                if let Some(&orig) = st.mask_orig.get(&handle) {
                    let ok = poke(hi + hc::HAIR_SET_NAME, &orig.to_le_bytes());
                    wrote += ok as usize;
                    note_with("strand_zones", || format!("ped={who} item={item:08x} parent={parent:08x} h={handle:08x} restored={orig:08x} ok={ok}"));
                }
            }
        }
        let Some(idx) = idx else {
            // Not dyed yet: only log each strand instance's stock colour set once.
            for k in 0..cnt as usize {
                let Some(cur) = rd32(p + k * 4).and_then(|h| inst(base, h)).and_then(|hi| rd32(hi + 0x1F0)) else { continue };
                if !st.stock_probed.contains(&cur) {
                    st.stock_probed.push(cur);
                    probe_stock_set(base, item, cur);
                }
            }
            continue;
        };
        let want_set = crate::mat_override::mask_fur_rgb(item).and_then(|rgb| make_mask_set(base, st, idx, rgb));
        for k in 0..cnt as usize {
            let Some(handle) = rd32(p + k * 4) else { continue };
            let Some(hi) = inst(base, handle) else { continue };
            let Some(cur) = rd32(hi + 0x1F0) else { continue };
            let our_set = mask_sets()[idx];
            if cur != our_set {
                st.mask_orig.entry(handle).or_insert(cur);
            }
            if cur != our_set && !st.stock_probed.contains(&cur) {
                st.stock_probed.push(cur);
                probe_stock_set(base, item, cur);
            }
            match want_set {
                Some(target_set) if cur != target_set => {
                    let ok = poke(hi + 0x1F0, &target_set.to_le_bytes());
                    wrote += ok as usize;
                    note_with("mask_fur", || format!("item={item:08x} h={handle:08x} {cur:08x}->{target_set:08x} ok={ok}"));
                }
                None if cur == our_set => {
                    if let Some(&orig) = st.mask_orig.get(&handle) {
                        wrote += poke(hi + 0x1F0, &orig.to_le_bytes()) as usize;
                    }
                }
                _ => {}
            }
        }
    }
    wrote
}

/// Read-only: logs a mask's stock colour set (four ramp names) and each ramp's four root-to-tip stops and average, to
/// learn whether the painted fur zones (Fox orange / white) are separate strand kinds that per-zone ramps can dye.
fn probe_stock_set(base: usize, item: u32, set: u32) {
    let Ok(Some(sn)) = find(base, SETS, set) else {
        note_with("mask_stock", || format!("item={item:08x} set={set:08x} not_found"));
        return;
    };
    let rec = sn + SETS.rec;
    let ramps: Vec<u32> = (0..4).filter_map(|r| rd32(rec + hc::S_RAMPS + r * 4)).collect();
    note_with("mask_stock", || format!("item={item:08x} set={set:08x} ramps={ramps:08x?}"));
    for (r, &name) in ramps.iter().enumerate() {
        let Ok(Some(rn)) = find(base, RAMPS, name) else {
            note_with("mask_stock", || format!("item={item:08x} r{r}={name:08x} not_found"));
            continue;
        };
        let rr = rn + RAMPS.rec;
        let f = |o: usize| rd32(rr + o).map(f32::from_bits).unwrap_or(f32::NAN);
        let stops: Vec<String> = (0..4)
            .map(|k| format!("{:.3},{:.3},{:.3}", f(hc::R_STOPS + k * 16), f(hc::R_STOPS + k * 16 + 4), f(hc::R_STOPS + k * 16 + 8)))
            .collect();
        let px: Vec<String> = [0usize, 5, 10, 15].iter().filter_map(|&k| rd32(rr + hc::R_PX + k * 4)).map(|v| format!("{:06x}", v & 0xFF_FFFF)).collect();
        note_with("mask_stock", || format!("item={item:08x} r{r}={name:08x} stops=[{}] px0/5/10/15={px:?}", stops.join(" ")));
    }
}

/// Save-load teardown: drops cached twin ped pointers and per-session hair handle maps before the title frees them.
pub fn on_save_load() {
    let mut guard = ST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(st) = guard.as_mut() {
        st.twins.clear();
        st.partner_twins.clear();
        st.twins_at = 0;
        st.orig.clear();
        st.mask_orig.clear();
        st.last_player = 0;
        st.last_copy = 0;
        st.last_player_model = 0;
        st.last_lead = [None, None];
        // Our nodes live in the title's tables, which a load rebuilds: forget them so the ramps are entered
        // again and never written through an old-world address.
        st.made = [[None; hc::TARGETS]; hc::SLOTS];
        st.baked = [[None; hc::TARGETS]; hc::SLOTS];
        st.mask_made = [None; MASK_ITEMS.len()];
        st.mask_baked = [None; MASK_ITEMS.len()];
        st.zone_made.clear();
        st.zone_baked.clear();
        st.zone_err_noted.clear();
        st.active_key = [hc::JASON_MODEL, hc::LUCIA_MODEL];
        st.fights = 0;
        st.rest_until = 0;
        st.sig = 0;
        st.still_since = 0;
    }
}

pub fn tick() {
    let base = crate::preview_copy::base();
    if base == 0 {
        return;
    }
    let Ok(mut guard) = ST.try_lock() else { return };
    let st = guard.get_or_insert_with(|| St {
        checked: false,
        off: false,
        ready: false,
        next_try: 0,
        curve: [0; hc::CURVE_LEN],
        made: [[None; hc::TARGETS]; hc::SLOTS],
        baked: [[None; hc::TARGETS]; hc::SLOTS],
        fails: [[0; hc::TARGETS]; hc::SLOTS],
        orig: HashMap::new(),
        gate: cac_body_pure::Gate::with_settle(HAIR_SETTLE_MS),
        loaded: false,
        saved_rev: 0,
        dirty_at: None,
        rest_until: 0,
        fights: 0,
        writes: 0,
        writes_since: 0,
        last_lead: [None, None],
        active_key: [hc::JASON_MODEL, hc::LUCIA_MODEL],
        last_player: 0,
        last_copy: 0,
        last_player_model: 0,
        twins: Vec::new(),
        partner_twins: Vec::new(),
        twins_at: 0,
        hairs: Vec::new(),
        sig: 0,
        still_since: 0,
        mask_made: [None; MASK_ITEMS.len()],
        mask_baked: [None; MASK_ITEMS.len()],
        mask_orig: HashMap::new(),
        stock_probed: Vec::new(),
        zone_made: HashMap::new(),
        zone_baked: HashMap::new(),
        zone_err_noted: Vec::new(),
        map_checks: 3,
        map_check_at: 0,
    });
    if st.off {
        return;
    }
    if !ENABLED.load(Relaxed) {
        st.off = true;
        let mut g = hc::lock();
        g.enabled = false;
        g.reason = "Any colour is off (hair_colour = off in villain-wear.ini).".into();
        return;
    }
    if !st.checked {
        st.checked = true;
        if let Some(s) = SITES.iter().find(|s| {
            let mut b = vec![0u8; s.bytes.len()];
            !(crate::mem::bytes(base + s.rva, &mut b) && b == s.bytes)
        }) {
            refuse(st, &format!("Any colour needs the title version this was read from ({} at {:#x} differs). The Hair Color cards still work.", s.what, s.rva));
            return;
        }
        hc::lock().enabled = true;
        note("enabled", "sites checked");
    }
    let now = crate::preview_copy::now_ms();
    if !st.loaded {
        load_files(st);
    }
    save_files(st, now);
    // the colour tables are watched for stillness during the load too (reads only), so the colour can go on as soon
    // as the screen opens
    if !st.ready && now >= st.next_try {
        st.next_try = now + 250;
        let sig = table_sig(base);
        if sig != st.sig {
            st.sig = sig;
            st.still_since = now;
        }
    }
    if crate::vise_link::save_loading(base) || crate::model_swap::busy() {
        st.twins.clear();
        st.partner_twins.clear();
        st.twins_at = 0;
        return;
    }
    if !st.gate.update(crate::body_shape::blocked(base), now) {
        return;
    }
    if !st.ready {
        if now.saturating_sub(st.still_since) < TABLES_STILL_MS {
            hc::lock().reason = "Waiting: the title may still be filling its colour tables.".into();
            return;
        }
        match layout_check(base, st) {
            Ok(()) => {
                st.ready = true;
                let mut g = hc::lock();
                g.ready = true;
                g.reason.clear();
                drop(g);
                note("enabled", "the title's colour tables checked");
            }
            Err("LAYOUT") => {
                refuse(st, "The title's colours are not laid out as this version expects. The Hair Color cards still work.");
                return;
            }
            Err(e) => {
                hc::lock().reason = format!("Waiting: {e}.");
                return;
            }
        }
    }
    let preview = crate::target::status();
    let copy = preview.copy;
    let parlor = preview.parlor;
    let player = rd(base + RVA_PLAYER_PED).unwrap_or(0);
    if player != st.last_player || copy != st.last_copy {
        st.last_player = player;
        st.last_copy = copy;
        // the lists drop the new player and copy; the next 500 ms refresh finds the rest. A rescan right away walked
        // the whole ped pool on the script thread at every menu open and close (12-16: 48 ms each)
        st.twins.retain(|p| *p != player && *p != copy);
        st.partner_twins.retain(|p| *p != player && *p != copy);
    }
    // a model swap: the twins were peds of the old model and would take the new lead's colour for up to 500 ms
    let now_model = (player != 0).then(|| model_of(player)).flatten().unwrap_or(0);
    if now_model != 0 && st.last_player_model != 0 && now_model != st.last_player_model {
        st.twins.clear();
        st.partner_twins.clear();
        st.twins_at = 0;
    }
    if now_model != 0 {
        st.last_player_model = now_model;
    }
    // a ped of another model (a model swap) keeps the colour slot of the lead with its body (owner 12-12: any colour
    // did nothing on other models, only Lucia's and Jason's own model keys were known)
    let lead_of = |ped: usize, body: Option<cac_core::Gender>| {
        model_of(ped).and_then(hc::lead_of_model).or(match body {
            Some(cac_core::Gender::Female) => Some(hc::LUCIA),
            Some(cac_core::Gender::Male) => Some(hc::JASON),
            _ => None,
        })
    };
    let player_model = (player != 0).then(|| model_of(player)).flatten().unwrap_or(0);
    let copy_lead = (copy != 0 && copy != player).then(|| lead_of(copy, crate::probe_logic::edited_body())).flatten();
    let player_lead = (player != 0).then(|| lead_of(player, crate::add_items::player_body())).flatten();
    // Each character (story-cast swap or NPC model swap) keeps its own hair-colour file instead of inheriting the
    // lead's custom colour values.
    let resolve_key = |ped: usize, lead: usize| -> u64 {
        let mut ck = model_of(ped).unwrap_or(0);
        if ck == 0 || ck == hc::LUCIA_MODEL || ck == hc::JASON_MODEL {
            let pswap_lead = if lead == hc::LUCIA { 0 } else { 1 };
            let pk = crate::pswap::settings::character(pswap_lead).key;
            if pk != 0 && !crate::pswap::settings::restore() {
                ck = pk;
            }
        }
        if ck == 0 {
            if lead == hc::LUCIA { hc::LUCIA_MODEL } else { hc::JASON_MODEL }
        } else {
            ck
        }
    };
    let mut target_keys = st.active_key;
    if let Some(l) = player_lead {
        target_keys[l] = resolve_key(player, l);
    }
    if let Some(l) = copy_lead {
        target_keys[l] = resolve_key(copy, l);
    }
    if target_keys != st.active_key {
        let mut g = hc::lock();
        if g.rev != st.saved_rev {
            for (i, l) in g.leads.iter().enumerate() {
                save_char_look(i, st.active_key[i], l);
            }
            st.saved_rev = g.rev;
            st.dirty_at = None;
        }
        for l in 0..hc::LEADS {
            if target_keys[l] != st.active_key[l] {
                st.active_key[l] = target_keys[l];
                g.leads[l] = load_char_look(l, target_keys[l]);
                if g.edit_lead == Some(l) {
                    g.trial = None;
                }
            }
        }
    }
    let partner = match player_model {
        hc::LUCIA_MODEL => Some((hc::JASON, hc::JASON_MODEL)),
        hc::JASON_MODEL => Some((hc::LUCIA, hc::LUCIA_MODEL)),
        _ => match player_lead {
            Some(hc::LUCIA) => Some((hc::JASON, hc::JASON_MODEL)),
            Some(hc::JASON) => Some((hc::LUCIA, hc::LUCIA_MODEL)),
            _ => None,
        },
    };
    let (copy_spec, player_spec, partner_spec) = {
        let mut g = hc::lock();
        if g.edit_lead != copy_lead {
            g.edit_lead = copy_lead;
            g.trial = None;
        }
        (
            copy_lead.map(|l| g.wanted(true, l)),
            player_lead.map(|l| g.wanted(false, l)),
            partner.map(|(ol, _)| g.wanted(false, ol)),
        )
    };
    if st.last_lead != [copy_lead, player_lead] {
        st.last_lead = [copy_lead, player_lead];
        note_with("peds", || format!("copy lead {copy_lead:?} player lead {player_lead:?}"));
    }
    let parlor_tgt = parlor_target(parlor, copy, player, copy_lead, player_lead);
    if now < st.rest_until || st.fights >= hc::FIGHTS_MAX {
        // resting after a fight (Modmee: all hair gets the title's own colour meanwhile)
        let off: hc::Spec = [hc::HairCol::default(); hc::TARGETS];
        if let Some(l) = copy_lead {
            apply(base, st, copy, hc::slot_of(true, l), &off, now, "copy");
        }
        if let Some((is_copy, l)) = parlor_tgt {
            apply(base, st, parlor, hc::slot_of(is_copy, l), &off, now, "parlor");
        }
        if let Some(l) = player_lead {
            apply(base, st, player, hc::slot_of(false, l), &off, now, "player");
        }
        if st.fights >= hc::FIGHTS_MAX {
            // resting until the next load (which clears the fights), never switched off for the session
            hc::lock().reason = "The title kept putting its own colour back: any colour rests until the next load.".into();
        }
        return;
    }
    if now.saturating_sub(st.writes_since) > hc::FIGHT_MS {
        st.writes = 0;
        st.writes_since = now;
    }
    let mut w = 0;
    if let (Some(l), Some(spec)) = (copy_lead, copy_spec) {
        w += apply(base, st, copy, hc::slot_of(true, l), &spec, now, "copy");
    }
    if let Some((is_copy, l)) = parlor_tgt {
        if let Some(spec) = if is_copy { copy_spec } else { player_spec } {
            w += apply(base, st, parlor, hc::slot_of(is_copy, l), &spec, now, "parlor");
        }
    }
    // Refresh same-model player twins (mirrors / cutscene clones) and partner lead peds every 500 ms.
    if now >= st.twins_at {
        st.twins_at = now + 500;
        st.twins = (player_model != 0).then(|| crate::preview_copy::peds_of_model(base, player_model)).unwrap_or_default();
        st.twins.retain(|p| *p != player && *p != copy && *p != parlor && !crate::preview_copy::is_our_ped(*p));
        st.partner_twins = partner
            .map(|(_, om)| crate::preview_copy::peds_of_model(base, om))
            .unwrap_or_default();
        st.partner_twins.retain(|p| *p != player && *p != copy && *p != parlor && !crate::preview_copy::is_our_ped(*p));
    }
    if let (Some(l), Some(spec)) = (player_lead, player_spec) {
        w += apply(base, st, player, hc::slot_of(false, l), &spec, now, "player");
        if !st.twins.is_empty() {
            let twins = std::mem::take(&mut st.twins);
            for &p in &twins {
                if p != parlor {
                    w += apply(base, st, p, hc::slot_of(false, l), &spec, now, "mirror");
                }
            }
            st.twins = twins;
        }
    }
    if let (Some((other_lead, _)), Some(other_spec)) = (partner, partner_spec) {
        if hc::spec_any(&other_spec) && !st.partner_twins.is_empty() {
            let ptwins = std::mem::take(&mut st.partner_twins);
            for &p in &ptwins {
                if p != parlor {
                    w += apply(base, st, p, hc::slot_of(false, other_lead), &other_spec, now, "partner");
                }
            }
            st.partner_twins = ptwins;
        }
    }
    map_check(base, st, player, now);
    if st.mask_orig.len() > 256 {
        st.mask_orig.retain(|h, _| inst(base, *h).is_some());
    }
    use cac_core::colourway::Lead;
    // our colourway children, read once for the three apply_mask_fur passes of this tick
    let mut live: Option<LiveChildren> = None;
    if copy != 0 {
        w += apply_mask_fur(base, st, copy, 0, crate::probe_logic::edited_body().and_then(Lead::of_body), "copy", &mut live) as u32;
    }
    let player_cw_lead = crate::add_items::player_body().and_then(Lead::of_body);
    if player != 0 && player != copy {
        w += apply_mask_fur(base, st, player, 1, player_cw_lead, "player", &mut live) as u32;
    }
    if !st.twins.is_empty() {
        let twins = std::mem::take(&mut st.twins);
        for &p in &twins {
            if p != 0 && p != copy && p != player {
                w += apply_mask_fur(base, st, p, 1, player_cw_lead, "mirror", &mut live) as u32;
            }
        }
        st.twins = twins;
    }
    if crate::vise_link::cutscene_playing() {
        st.writes = 0;
        st.writes_since = now;
    } else {
        st.writes += w;
        if st.writes > hc::FIGHT_WRITES {
            st.fights += 1;
            st.rest_until = now + hc::REST_MS;
            st.writes = 0;
            note_with("refused", || format!("too many writes of ours in {} ms (fight {})", hc::FIGHT_MS, st.fights));
        }
    }
    if st.orig.len() > 4096 {
        // Drop only hairs whose handle no longer resolves (freed or reused with a new generation). Clearing all of
        // them lost the names of hairs still wearing our set, so those were never restored (findings/EH P1 1).
        st.orig.retain(|h, _| inst(base, *h).is_some());
    }
}

/// Which `(is_copy_slot, lead)` `PARLOR_PED` uses when it is a distinct live ped (`!= 0`, `!= copy`, `!= player`):
/// prefers the preview copy's lead/slot (carrying live menu edits), falling back to the player's lead/slot.
fn parlor_target(parlor: usize, copy: usize, player: usize, copy_lead: Option<usize>, player_lead: Option<usize>) -> Option<(bool, usize)> {
    if parlor == 0 || parlor == copy || parlor == player {
        return None;
    }
    copy_lead.map(|l| (true, l)).or_else(|| player_lead.map(|l| (false, l)))
}

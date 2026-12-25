//! Switches (villain-wear-render.txt beside the DLL, all default OFF; `frame_hook = on` is required for either):
//! - `probe_e0 = on`: read-only rounds on the frame hook thread (player ped, entity id, metaped type, worn list, inventory
//!   pointer, body-fit lookup 0x65FB0 for a fixed item list). No game memory written, no equip.
//! - `probe_hat = on`: E1, one hat on the player through BuildItemKey, RequestAsset, IsResident, DirectEquipItem mode 1,
//!   verified in the worn list, held, then restored (RemoveMetaPedItem) and verified; `probe_hat_hold = forever` keeps it
//!   on (E-SAVE).
//!
//! Evidence for every address: findings/A-wardrobe.md s1-s3, findings/BL-game-render.md s1/s7, D-models-vehicles.md
//! line 21 (metaped type), and the disassembly re-read for this build (BR s4).

use cac_core::Piece;

use crate::fitting::{self, Ask, Seen};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GameError {
    /// The title is not in a state to answer (no player ped yet, a loading screen).
    NotReady,
    /// This build cannot do it (routine not proven, or not implemented yet).
    Unsupported,
    /// The title refused the request.
    Refused(&'static str),
    /// A fault was caught while calling the title; the feature should be switched off.
    Fault(&'static str),
}

pub trait Game {
    /// Asks the title to load a piece's files. Safe to repeat.
    fn request(&mut self, piece: Piece) -> Result<(), GameError>;
    /// Whether the piece's files are loaded.
    fn resident(&mut self, piece: Piece) -> Result<bool, GameError>;
    /// Puts a loaded piece on, next to what is worn (the title queues the change as a job).
    fn equip(&mut self, piece: Piece) -> Result<(), GameError>;
    /// Takes the piece with this item id off.
    fn unequip(&mut self, item: u32) -> Result<(), GameError>;
}

// ------------------------------------------------------------------------------------------------ addresses (RVAs)

/// Local player CPed pointer (global). A-wardrobe s2, probe.rs, gate_feed.rs (Experiment 1 PROVEN readable).
pub const PLAYER_PED_PTR: usize = pengvin_mod::title::PLAYER_PED;
/// Player vehicle pointer (nonzero = in a vehicle). Experiment 1 (gate_signals.rs).
pub const VEHICLE_PTR: usize = 0x0ab7_60c8;
/// Pause byte: 0 running, 1 pause menu or phone, 2 load or menu transition. Experiment 1.
pub const GAME_PAUSED_BYTE: usize = 0x0744_6278;
/// Per-metaped-type item tables: `[this] + type*0x30` (metaped_lookup_item 0x65FB0, disassembly).
pub const METAPED_TABLES: usize = 0x0ab5_66c0;
/// Component columns: MetaPed (0xFE83B0 adds 7, slab +0x70/+0x78), inventory (0x4DD490 adds 0x26, slab +0x260/+0x268).
pub const COL_METAPED: u32 = 7;
pub const COL_INVENTORY: u32 = 0x26;
/// 0x4DD470 returns `[component + 0x18]` = CPedInventory*.
pub const INV_FROM_COMPONENT: usize = 0x18;

pub const PED_RECORD: usize = 0x20; // model record pointer (AA1, wears.rs)
pub const PED_DRAW: usize = 0x28; // draw proxy; APPLY refuses a ped with 0 here (BL s1)
pub const PED_ENT: usize = 0x9c; // entity id (A-wardrobe s2)
pub const REC_MODEL_KEY: usize = 0x60; // 64-bit model key (live_world.rs, logged in Experiment 4)
pub const REC_MARKER: usize = 0x264; // gender marker; 0x2799490 returns marker != MALE_MARKER
pub const MALE_MARKER: u32 = 0xF6A7_0676;
pub const LUCIA_KEY: u64 = 0x6B13_B6B4_3F95_9856;
/// Jason (`player_story000_01`, findings/AH-runtime-hashes.md; seen as the player in E0 run 01, 2026-12-10).
pub const JASON_KEY: u64 = 0xFBF1_DAE4_1545_B75D;

/// MetaPed component list (A-wardrobe s2, Menyoo hook.rs 24320): count u32 +0x160, inline chunk pointers +0x168, three
/// 0x28-byte slots per chunk, slot+0 = item definition, def+0x50 item, def+0x54 category.
pub const META_COUNT: usize = 0x160;
pub const META_CHUNKS: usize = 0x168;
pub const SLOT_SIZE: usize = 0x28;
pub const DEF_ITEM: usize = 0x50;
pub const DEF_CAT: usize = 0x54;
/// Worn list entries refused beyond this (Menyoo caps at 128/256).
pub const MAX_WORN: u32 = 256;

/// Default variation ("pack"): BuildItemKey writes it when the pack argument is 0 (disassembly 0x1A6797E).
pub const DEFAULT_PACK: u32 = 0x44E2_1C90;

/// Game functions called by the probes, with the first bytes this build has at each (checked before any call).
pub const FN_LOOKUP: usize = 0x0006_5fb0;
pub const FN_BUILD_KEY: usize = 0x01a6_7930;
pub const FN_REQUEST: usize = 0x007a_0e80;
pub const FN_RESIDENT: usize = 0x019e_4dd0;
pub const FN_EQUIP: usize = 0x019e_4e60;
pub const FN_REMOVE: usize = 0x019e_50c0;

/// Forced autosave (findings/BP s3, s6): the autosave native 0x4461180 does lock-enter 0x4B40(0xAAD44E0), 0x44817F0(),
/// lock-leave 0x4D9DAB0(0xAAD44E0). 0x44817F0 itself refuses when 0x78B27F1 != 0, the profile flag is not 1 or 0x9DF77C0 != 0.
pub const FN_LOCK_ENTER: usize = 0x0000_4b40;
pub const FN_AUTOSAVE: usize = 0x0448_17f0;
pub const FN_LOCK_LEAVE: usize = 0x04d9_dab0;
pub const SAVE_LOCK: usize = 0x0aad_44e0;
/// The lock word when nobody holds it: 0x4B40 takes it by `lock cmpxchg` from exactly this value to (thread id << 32) | 1,
/// and 0x4D9DAB0 puts the high half back to 0xFFFFFFFF (disassembly).
pub const LOCK_FREE: u64 = 0xFFFF_FFFF_0000_0000;
/// 0x4B40 reads the caller's title thread id at [[gs:0x58][0] + 0x1454] (0xFFFFFFFF = not yet assigned; 0x4B40 would
/// then assign one, the probe does not). 0x4B40 can block (0xA7C330) when the word is not free, so the probe never
/// calls it: it takes the lock with the same single `lock cmpxchg` (LOCK_FREE to `lock_taken(tid)`), sets the
/// recursion count at +0x10 to 1 like 0x4BDF, and on any other word gives up for that frame (no wait, no spin).
pub const GAME_TID_OFFSET: usize = 0x1454;
pub const LOCK_COUNT_OFFSET: usize = 0x10;
pub const NO_GAME_TID: u32 = 0xFFFF_FFFF;

/// The lock word 0x4B40 writes when it takes a free lock for thread `tid`.
pub fn lock_taken(tid: u32) -> u64 {
    ((tid as u64) << 32) | 1
}

/// Save-signal heartbeat while a save is in progress (state != 0) or a forced save is being watched.
pub const SIG_HEARTBEAT_MS: u64 = 1000;

pub struct Prologue {
    pub name: &'static str,
    pub rva: usize,
    pub bytes: &'static [u8],
    /// Needed only by `probe_force_save`.
    pub force_only: bool,
}

pub const PROLOGUES: [Prologue; 12] = [
    Prologue { name: "metaped_lookup_item", rva: FN_LOOKUP, bytes: &[0x0f, 0xb6, 0xc1, 0x48, 0x8d, 0x0c, 0x40, 0xc1, 0xe1, 0x04], force_only: false },
    Prologue { name: "BuildItemKey", rva: FN_BUILD_KEY, bytes: &[0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x44, 0x89, 0xc0], force_only: false },
    Prologue { name: "RequestAsset", rva: FN_REQUEST, bytes: &[0x56, 0x57, 0x48, 0x83, 0xec, 0x78, 0x4c, 0x89, 0xc8], force_only: false },
    Prologue { name: "IsResident", rva: FN_RESIDENT, bytes: &[0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xce], force_only: false },
    Prologue { name: "DirectEquipItem", rva: FN_EQUIP, bytes: &[0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0x90, 0x00, 0x00, 0x00], force_only: false },
    Prologue { name: "RemoveMetaPedItem", rva: FN_REMOVE, bytes: &[0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x44, 0x89, 0xc3], force_only: false },
    Prologue { name: "lock_enter", rva: FN_LOCK_ENTER, bytes: &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28], force_only: true },
    Prologue { name: "autosave_request", rva: FN_AUTOSAVE, bytes: &[0x48, 0x83, 0xec, 0x28, 0xe8, 0x37, 0x00, 0x00, 0x00, 0x84, 0xc0], force_only: true },
    Prologue { name: "lock_leave", rva: FN_LOCK_LEAVE, bytes: &[0x48, 0x8b, 0x01, 0xff, 0x49, 0x10, 0x75, 0x2a], force_only: true },
    // the parts of 0x4B40 the probe's own try-enter repeats: the thread id read, the free-word cmpxchg, the count store
    Prologue { name: "lock_enter_tid_read", rva: 0x4b52, bytes: &[0x65, 0x48, 0x8b, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00, 0x48, 0x89, 0xce, 0x48, 0x8b, 0x00, 0x8b, 0xb8, 0x54, 0x14, 0x00, 0x00], force_only: true },
    Prologue { name: "lock_enter_cmpxchg", rva: 0x4bab, bytes: &[0x49, 0xbe, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0x4c, 0x39, 0xf3, 0x75, 0x0f, 0x4c, 0x89, 0xf0, 0xf0, 0x4c, 0x0f, 0xb1, 0x3e], force_only: true },
    Prologue { name: "lock_enter_count", rva: 0x4bdf, bytes: &[0xc7, 0x46, 0x10, 0x01, 0x00, 0x00, 0x00], force_only: true },
];

/// RVA of the title thread-id read inside 0x4B40 (`mov rax, gs:[0x58]; mov rsi, rcx; mov rax, [rax]; mov edi, [rax+0x1454]`).
pub const TID_READ_RVA: usize = 0x4b52;
/// The original `mov rax, gs:[0x58]` at `TID_READ_RVA`.
pub const TLS_LOAD_RAX: [u8; 9] = [0x65, 0x48, 0x8b, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00];
/// The larp host maps the exe as a DLL, so the OS gives its static TLS an index other than 0; the host rewrites every
/// `mov r64, gs:[0x58]` as `call thunk; nop4` (glimzzy-new/tree/crates/larp-loader/src/tls.rs `patch`), and the thunk
/// yields `&array[index]`. Observed at runtime 2026-12-10 (E0 run 01: `ev=prologues ok=no mismatch=lock_enter_tid_read`).
pub const NOP4: [u8; 4] = [0x0f, 0x1f, 0x40, 0x00];

/// `b` is `orig` (which starts with a 9-byte `mov r64, gs:[0x58]`) with that load rewritten by the host as `call; nop4`.
pub fn host_patched_load(b: &[u8], orig: &[u8]) -> bool {
    b.len() == orig.len() && b.len() >= 9 && b[0] == 0xe8 && b[5..9] == NOP4 && b[9..] == orig[9..]
}

/// The displacement (index * 8) of a host TLS thunk for rax: `mov rax, gs:[0x58]; lea rax, [rax + disp32]; ret`
/// (`65 48 8B 04 25 58 00 00 00 48 8D 80 d32 C3`). None if `t` is not exactly that form or disp is not a multiple of 8.
pub fn host_tls_thunk_disp(t: &[u8; 17]) -> Option<u32> {
    if t[..9] != TLS_LOAD_RAX || t[9..12] != [0x48, 0x8d, 0x80] || t[16] != 0xc3 {
        return None;
    }
    let d = u32::from_le_bytes([t[12], t[13], t[14], t[15]]);
    (d % 8 == 0 && d < 0x8000).then_some(d)
}

/// The prologues that do not match (`read` reads image bytes at an RVA), each read once. Empty = all match.
pub fn prologue_mismatches(read: &mut dyn FnMut(usize, &mut [u8]) -> bool) -> Vec<&'static Prologue> {
    PROLOGUES
        .iter()
        .filter(|p| {
            let mut b = vec![0u8; p.bytes.len()];
            !read(p.rva, &mut b) || (b != p.bytes && !(p.rva == TID_READ_RVA && host_patched_load(&b, p.bytes)))
        })
        .collect()
}

// ------------------------------------------------------------------------------------------------ memory reader

/// A reader that fails instead of faulting (the DLL's is ReadProcessMemory on its own process).
pub use pengvin_mod::title::{Mem, plausible};

pub fn component(m: &dyn Mem, base: usize, ent: u32, col: u32) -> Result<Option<usize>, &'static str> {
    pengvin_mod::title::component(m, base, ent, col, pengvin_mod::title::Access::Probe)
}

/// The result of the per-type item table lookup (0x65FB0 = 0x3E24460 on `[0xAB566C0] + type*0x30`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lookup {
    /// `tbl+0x28 != 1`: the title returns null without probing.
    NotBuilt,
    Absent,
    /// The item's 0x58-byte record.
    Found(usize),
}

impl Lookup {
    pub fn fits(&self) -> bool {
        matches!(self, Lookup::Found(_))
    }
}

/// Memory-only replica of 0x3E24460 (swiss table, 16 control bytes + 16 slots of 12 bytes per 0xD0 group, linear probing,
/// stop at a group holding an EMPTY 0x80 control byte). Bounded to the group count and 4096 probes.
pub fn metaped_lookup(m: &dyn Mem, base: usize, mtype: u8, item: u32) -> Result<Lookup, &'static str> {
    let tables = plausible(m.u64(base + METAPED_TABLES).ok_or("tables_unreadable")?).ok_or("tables_implausible")?;
    let tbl = tables + usize::from(mtype) * 0x30;
    if m.u8(tbl + 0x28).ok_or("table_unreadable")? != 1 {
        return Ok(Lookup::NotBuilt);
    }
    let count = m.u32(tbl + 0x18).ok_or("table_unreadable")?;
    if count == 0 {
        return Ok(Lookup::Absent);
    }
    if !count.is_power_of_two() || count > (1 << 20) {
        return Err("group_count_implausible");
    }
    let groups = plausible(m.u64(tbl + 0x20).ok_or("table_unreadable")?).ok_or("groups_implausible")?;
    let records = m.u64(tbl + 0x10).ok_or("table_unreadable")?;
    let h2 = (item & 0x7f) as u8;
    let mut g = (item >> 7) & (count - 1);
    for _ in 0..count.min(4096) {
        let at = groups + g as usize * 0xd0;
        let mut ctrl = [0u8; 16];
        if !m.bytes(at, &mut ctrl) {
            return Err("group_unreadable");
        }
        for (s, c) in ctrl.iter().enumerate() {
            if *c == h2 {
                let slot = at + 0x10 + s * 12;
                if m.u32(slot).ok_or("slot_unreadable")? == item {
                    let idx = m.u32(slot + 4).ok_or("slot_unreadable")?;
                    let rec = u64::from(idx).wrapping_mul(0x58).wrapping_add(records);
                    return plausible(rec).map(Lookup::Found).ok_or("record_implausible");
                }
            }
        }
        if ctrl.contains(&0x80) {
            return Ok(Lookup::Absent);
        }
        g = (g + 1) & (count - 1);
    }
    Err("probe_limit")
}

/// One entry of the worn list (the MetaPed component list).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WornSlot {
    pub index: u32,
    pub item: u32,
    pub cat: u32,
    /// The slot's u32 words at +0x08..+0x24. Which one holds the variation ("pack") is not located; Menyoo probes these
    /// eight for a validated variation. A pack read-back here is "the expected pack is one of these words".
    pub words: [u32; 8],
}

/// Reads the component list of `meta`. Slots with an unreadable or implausible pointer are skipped (counted).
pub fn read_worn(m: &dyn Mem, meta: usize) -> Result<(Vec<WornSlot>, u32), &'static str> {
    let count = m.u32(meta + META_COUNT).ok_or("worn_count_unreadable")?;
    if count > MAX_WORN {
        return Err("worn_count_implausible");
    }
    let mut out = Vec::with_capacity(count as usize);
    let mut skipped = 0;
    for i in 0..count {
        let Some(chunk) = m.u64(meta + META_CHUNKS + (i as usize / 3) * 8).and_then(plausible) else {
            skipped += 1;
            continue;
        };
        let slot = chunk + (i as usize % 3) * SLOT_SIZE;
        let Some(def) = m.u64(slot).and_then(plausible) else {
            skipped += 1;
            continue;
        };
        let (Some(item), Some(cat)) = (m.u32(def + DEF_ITEM), m.u32(def + DEF_CAT)) else {
            skipped += 1;
            continue;
        };
        let mut raw = [0u8; 32];
        let words = if m.bytes(slot + 8, &mut raw) {
            let mut w = [0u32; 8];
            for (k, c) in raw.chunks_exact(4).enumerate() {
                w[k] = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
            w
        } else {
            [0; 8]
        };
        out.push(WornSlot { index: i, item, cat, words });
    }
    Ok((out, skipped))
}

/// The items of a worn list, sorted (a multiset).
pub fn items_of(worn: &[WornSlot]) -> Vec<u32> {
    let mut v: Vec<u32> = worn.iter().map(|w| w.item).collect();
    v.sort_unstable();
    v
}

/// `(added, removed)` between two item multisets (both sorted).
pub fn diff_items(before: &[u32], after: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let (mut added, mut removed) = (Vec::new(), Vec::new());
    let (mut i, mut j) = (0, 0);
    while i < before.len() || j < after.len() {
        match (before.get(i), after.get(j)) {
            (Some(a), Some(b)) if a == b => {
                i += 1;
                j += 1;
            }
            (Some(a), Some(b)) if a < b => {
                removed.push(*a);
                i += 1;
            }
            (Some(_), Some(b)) => {
                added.push(*b);
                j += 1;
            }
            (Some(a), None) => {
                removed.push(*a);
                i += 1;
            }
            (None, Some(b)) => {
                added.push(*b);
                j += 1;
            }
            (None, None) => break,
        }
    }
    (added, removed)
}

/// What the player reads give. Every field is read-only memory; `None` = unreadable or implausible.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlayerRead {
    pub ped: usize,
    pub ent: Option<u32>,
    pub draw: Option<u64>,
    pub record: Option<usize>,
    pub model_key: Option<u64>,
    pub marker: Option<u32>,
    /// What 0x2799490 returns for this model: 0 when the marker is the male marker, else 1.
    pub mtype: Option<u8>,
    pub meta: Option<usize>,
    pub inv: Option<usize>,
    /// The first read that failed, for the log.
    pub error: Option<&'static str>,
}

pub fn metaped_type(marker: u32) -> u8 {
    u8::from(marker != MALE_MARKER)
}

/// Reads the player. `ped == 0` = no player ped (or unreadable global, then `error` says so).
pub fn read_player(m: &dyn Mem, base: usize) -> PlayerRead {
    let mut p = PlayerRead::default();
    let Some(raw) = m.u64(base + PLAYER_PED_PTR) else {
        p.error = Some("player_ptr_unreadable");
        return p;
    };
    let Some(ped) = plausible(raw) else {
        return p;
    };
    read_ped(m, base, ped)
}

/// The same reads for any ped pointer (the player's, or a pool entry's for the scene watcher). Read-only.
pub fn read_ped(m: &dyn Mem, base: usize, ped: usize) -> PlayerRead {
    let mut p = PlayerRead::default();
    p.ped = ped;
    p.ent = m.u32(ped + PED_ENT);
    p.draw = m.u64(ped + PED_DRAW);
    p.record = m.u64(ped + PED_RECORD).and_then(plausible);
    if let Some(r) = p.record {
        p.model_key = m.u64(r + REC_MODEL_KEY);
        p.marker = m.u32(r + REC_MARKER);
        p.mtype = p.marker.map(metaped_type);
    } else {
        p.error.get_or_insert("record_unreadable");
    }
    if let Some(ent) = p.ent {
        match component(m, base, ent, COL_METAPED) {
            Ok(meta) => p.meta = meta,
            Err(e) => {
                p.error.get_or_insert(e);
            }
        }
        match component(m, base, ent, COL_INVENTORY) {
            Ok(Some(c)) => p.inv = m.u64(c + INV_FROM_COMPONENT).and_then(plausible),
            Ok(None) => {}
            Err(e) => {
                p.error.get_or_insert(e);
            }
        }
    } else {
        p.error.get_or_insert("ent_unreadable");
    }
    p
}

// ------------------------------------------------------------------------------------------------ E1 gate

/// The gate inputs. `None` = unknown, which BLOCKS (fail closed, GATE-POLICY.md).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GateRead {
    pub present: Option<bool>,
    pub loading: Option<bool>,
    pub paused: Option<bool>,
    pub vehicle: Option<bool>,
    pub model_ok: Option<bool>,
    pub draw_ok: Option<bool>,
    pub meta_ok: Option<bool>,
}

/// `None` = clear; otherwise the first reason, in a fixed order.
pub fn gate_block(g: &GateRead) -> Option<&'static str> {
    let need = |v: Option<bool>, want: bool, bad: &'static str, unknown: &'static str| match v {
        Some(x) if x == want => None,
        Some(_) => Some(bad),
        None => Some(unknown),
    };
    need(g.present, true, "no_player", "player_unknown")
        .or_else(|| need(g.loading, false, "loading", "loading_unknown"))
        .or_else(|| need(g.paused, false, "paused", "pause_unknown"))
        .or_else(|| need(g.vehicle, false, "in_vehicle", "vehicle_unknown"))
        .or_else(|| need(g.model_ok, true, "model_not_expected", "model_unknown"))
        .or_else(|| need(g.draw_ok, true, "no_draw_proxy", "draw_unknown"))
        .or_else(|| need(g.meta_ok, true, "no_metaped", "metaped_unknown"))
}

// ------------------------------------------------------------------------------------------------ config

/// Parsed probe switches and parameters. Defaults are what an absent line means.
#[derive(Clone, Debug, PartialEq)]
pub struct ProbeConfig {
    pub e0: bool,
    /// Frames between E0 rounds.
    pub e0_every: u32,
    /// Rounds to run (0 = no limit; the log line budget still applies).
    pub e0_rounds: u32,
    /// Item list file beside the DLL; the built-in list is used when it is missing.
    pub items_file: String,
    pub hat: bool,
    pub hat_item: Option<u32>,
    /// 0 = the item's default variation (BuildItemKey writes 0x44E21C90).
    pub hat_pack: u32,
    /// The gate requires this player model key.
    pub hat_model: u64,
    /// The protagonist the title loads varies between launches (owner 2026-12-10): when the player is `hat_alt_model`
    /// the machine uses `hat_alt_item` instead, decided before any game call (`probe_hat_alt_item`/`_model`).
    pub hat_alt_item: Option<u32>,
    pub hat_alt_model: Option<u64>,
    /// `probe_capture = on`: ask the host capture folder (`probe_capture_dir`) for frame pictures around the hat:
    /// before the equip, during the hold, after the restore (capture milestone, 2026-12-10).
    pub capture: bool,
    /// `probe_capture_dir = <path>`: folder where `now` trigger files are written when `probe_capture = on`.
    pub capture_dir: Option<String>,
    /// `probe_scene = on`: the read-only scene watcher (shop stand-in, camera block, studio-shot records; experiments
    /// BW and BV-E0, owner approval 2026-12-10). Reads only: no game call, no write.
    pub scene: bool,
    /// `probe_takeover = on` (needs probe_scene): the wardrobe takeover. While a same-model stand-in stands within
    /// `TAKEOVER_RADIUS_M` of the player (the home wardrobe's preview copy), it is dressed with `takeover_items`, one at a
    /// time, `takeover_cycle_s` each. Only the stand-in is ever called on; the player is never a target.
    pub takeover: bool,
    /// `preview_copy = on` (needs probe_takeover and VISE with plugins/villain-wear.asi): while the menu is open a copy of
    /// the player stands in their place (Modmee method, findings/CA) and is the takeover's stand-in; the player is hidden.
    pub preview_copy: bool,
    /// `preview_dress = collection` (default) or `pieces`: the preview copy is dressed by one outfit collection per look
    /// through VISE (findings/CL-collection-dressing.md), or piece by piece with DirectEquipItem as before.
    pub dress_collection: bool,
    /// `preview_dress_single = on|off` (default on, owner 12-12: "only applying the current item/removing whatever the
    /// current item replaces, not recreating the entire model every time"): with whole-outfit dressing, a change after
    /// the first dress puts on / takes off only the pieces that differ (`single_plan`); whole outfits stay for the first
    /// dress, Reset, whole-look previews, the parlor copy and as fallback. Off: every change is a whole outfit.
    pub dress_single: bool,
    /// `auto_hide = on|off` (default off, owner 12-11: "the auto-hide function isn't working properly"): items the title
    /// drops from the preview copy are hidden in the menu and remembered in villain-wear-dropped.tsv. Off: only logged.
    pub auto_hide: bool,
    /// `model_swap = on` (needs VISE): the model list's Apply becomes that model where you stand (Kerosene method).
    pub model_swap: bool,
    /// `section_cam = on` (needs preview_copy): the camera frames the body part of the open section (Modmee method).
    pub section_cam: bool,
    /// `noon = on`: the clock is held at 12:00 while the studio is open, and put back when it closes.
    pub noon: bool,
    pub takeover_items: Vec<u32>,
    pub takeover_cycle_s: u32,
    pub settle_s: u32,
    pub wait_s: u32,
    pub resident_s: u32,
    pub verify_s: u32,
    /// `None` = forever (E-SAVE).
    pub hold_s: Option<u32>,
    pub grace_s: u32,
    pub restore_wait_s: u32,
    /// RequestAsset's third argument (Kerosene 0, Menyoo 0x1d; meaning not investigated, A-wardrobe s2).
    pub request_flag: u32,
    /// key[10] LOD mask (Kerosene 0x0F).
    pub lod: u8,
    /// One forced autosave once the hat is held (only with `probe_hat = on` and `probe_hat_hold = forever`).
    pub force_save: bool,
    pub force_delay_s: u32,
    pub force_wait_s: u32,
    pub force_timeout_s: u32,
}

impl Default for ProbeConfig {
    fn default() -> Self {
        ProbeConfig {
            e0: false,
            e0_every: 600,
            e0_rounds: 6,
            items_file: "villain-wear-probe-items.txt".into(),
            hat: false,
            hat_item: None,
            hat_pack: 0,
            hat_model: LUCIA_KEY,
            hat_alt_item: None,
            hat_alt_model: None,
            capture: false,
            capture_dir: None,
            scene: false,
            takeover: false,
            preview_copy: false,
            dress_collection: true,
            dress_single: true,
            auto_hide: false,
            model_swap: false,
            section_cam: false,
            noon: false,
            takeover_items: DEFAULT_TAKEOVER_ITEMS.to_vec(),
            takeover_cycle_s: 8,
            settle_s: 30,
            wait_s: 900,
            resident_s: 10,
            verify_s: 10,
            hold_s: Some(30),
            grace_s: 6,
            restore_wait_s: 120,
            request_flag: 0,
            lod: 0x0f,
            force_save: false,
            force_delay_s: 5,
            force_wait_s: 120,
            force_timeout_s: 120,
        }
    }
}

/// `key = value` (last line wins, `#` starts a comment, key case-insensitive), as `wears_logic::parse_value`, but the value
/// is kept as written (trimmed).
pub fn config_value<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let mut out = None;
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        let Some((k, v)) = line.split_once('=') else { continue };
        if k.trim().eq_ignore_ascii_case(key) {
            out = Some(v.trim());
        }
    }
    out
}

/// `0x...` or plain hex digits (an item id is always hex, as in the catalogs), or decimal with a `d` prefix? No: hex only.
pub fn parse_hex_u64(v: &str) -> Option<u64> {
    let t = v.trim();
    let t = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")).unwrap_or(t);
    if t.is_empty() || t.len() > 16 {
        return None;
    }
    u64::from_str_radix(t, 16).ok()
}

pub fn parse_hex_u32(v: &str) -> Option<u32> {
    parse_hex_u64(v).and_then(|x| u32::try_from(x).ok())
}

impl ProbeConfig {
    /// Parses the config text. Out-of-range or malformed values keep the default and add a warning.
    pub fn parse(text: &str) -> (ProbeConfig, Vec<String>) {
        let mut c = ProbeConfig::default();
        let mut warn = Vec::new();
        let flag = |k: &str| config_value(text, k).is_some_and(|v| v.eq_ignore_ascii_case("on"));
        c.e0 = flag("probe_e0");
        c.hat = flag("probe_hat");
        let on = |slot: &mut bool, k: &str| {
            if let Some(v) = config_value(text, k) {
                *slot = matches!(v.to_ascii_lowercase().as_str(), "on" | "1" | "yes" | "true");
            }
        };
        let mut num = |k: &str, lo: u32, hi: u32, slot: &mut u32| {
            if let Some(v) = config_value(text, k) {
                match v.parse::<u32>() {
                    Ok(n) if (lo..=hi).contains(&n) => *slot = n,
                    _ => warn.push(format!("{k}={v} is not a number in {lo}..={hi}; default {slot} kept")),
                }
            }
        };
        num("probe_e0_every", 30, 36_000, &mut c.e0_every);
        num("probe_e0_rounds", 0, 10_000, &mut c.e0_rounds);
        num("probe_hat_settle_s", 1, 3_600, &mut c.settle_s);
        num("probe_hat_wait_s", 10, 36_000, &mut c.wait_s);
        num("probe_hat_resident_s", 1, 120, &mut c.resident_s);
        num("probe_hat_verify_s", 1, 120, &mut c.verify_s);
        num("probe_hat_grace_s", 0, 120, &mut c.grace_s);
        num("probe_hat_restore_wait_s", 1, 3_600, &mut c.restore_wait_s);
        num("probe_force_save_delay_s", 0, 600, &mut c.force_delay_s);
        num("probe_force_save_wait_s", 1, 3_600, &mut c.force_wait_s);
        num("probe_force_save_timeout_s", 5, 3_600, &mut c.force_timeout_s);
        num("takeover_cycle_s", 2, 600, &mut c.takeover_cycle_s);
        if let Some(v) = config_value(text, "probe_e0_items") {
            let ok = !v.is_empty() && v.len() <= 64 && v.chars().all(|ch| ch.is_ascii_alphanumeric() || "-_.".contains(ch)) && !v.starts_with('.');
            if ok {
                c.items_file = v.to_string();
            } else {
                warn.push(format!("probe_e0_items={v} must be a plain file name beside the DLL; default kept"));
            }
        }
        if let Some(v) = config_value(text, "probe_hat_item") {
            match parse_hex_u32(v) {
                Some(x) if x != 0 => c.hat_item = Some(x),
                _ => warn.push(format!("probe_hat_item={v} is not a nonzero hex item id")),
            }
        }
        if let Some(v) = config_value(text, "probe_hat_pack") {
            match parse_hex_u32(v) {
                Some(x) => c.hat_pack = x,
                None => warn.push(format!("probe_hat_pack={v} is not hex; 0 (default variation) kept")),
            }
        }
        if let Some(v) = config_value(text, "probe_hat_model") {
            match parse_hex_u64(v) {
                Some(x) if x != 0 => c.hat_model = x,
                _ => warn.push(format!("probe_hat_model={v} is not a nonzero hex model key; Lucia kept")),
            }
        }
        if let Some(v) = config_value(text, "probe_hat_alt_item") {
            match parse_hex_u32(v) {
                Some(x) if x != 0 => c.hat_alt_item = Some(x),
                _ => warn.push(format!("probe_hat_alt_item={v} is not a nonzero hex item id")),
            }
        }
        if let Some(v) = config_value(text, "probe_hat_alt_model") {
            match parse_hex_u64(v) {
                Some(x) if x != 0 => c.hat_alt_model = Some(x),
                _ => warn.push(format!("probe_hat_alt_model={v} is not a nonzero hex model key")),
            }
        }
        on(&mut c.capture, "probe_capture");
        c.capture_dir = config_value(text, "probe_capture_dir").filter(|s| !s.is_empty()).map(str::to_owned);
        on(&mut c.scene, "probe_scene");
        on(&mut c.model_swap, "model_swap");
        on(&mut c.noon, "noon");
        on(&mut c.section_cam, "section_cam");
        on(&mut c.preview_copy, "preview_copy");
        if let Some(v) = config_value(text, "preview_dress") {
            match v.to_ascii_lowercase().as_str() {
                "collection" | "on" => c.dress_collection = true,
                "pieces" | "off" => c.dress_collection = false,
                _ => warn.push(format!("preview_dress={v} must be collection or pieces; collection kept")),
            }
        }
        on(&mut c.dress_single, "preview_dress_single");
        on(&mut c.auto_hide, "auto_hide");
        on(&mut c.takeover, "probe_takeover");
        if let Some(v) = config_value(text, "takeover_items") {
            let ids: Vec<Option<u32>> = v.split(',').map(|t| parse_hex_u32(t).filter(|x| *x != 0)).collect();
            if !ids.is_empty() && ids.len() <= 64 && ids.iter().all(Option::is_some) {
                c.takeover_items = ids.into_iter().flatten().collect();
            } else {
                warn.push(format!("takeover_items={v} must be 1..=64 comma-separated nonzero hex item ids; default kept"));
            }
        }
        if let Some(v) = config_value(text, "probe_hat_hold") {
            if v.eq_ignore_ascii_case("forever") {
                c.hold_s = None;
            } else {
                match v.parse::<u32>() {
                    Ok(n) if (1..=3_600).contains(&n) => c.hold_s = Some(n),
                    _ => warn.push(format!("probe_hat_hold={v} is neither forever nor 1..=3600 seconds; 30 kept")),
                }
            }
        }
        if let Some(v) = config_value(text, "probe_hat_request_flag") {
            match parse_hex_u32(v) {
                Some(x) if x <= 0xff => c.request_flag = x,
                _ => warn.push(format!("probe_hat_request_flag={v} is not hex 0..=ff; 0 kept")),
            }
        }
        if let Some(v) = config_value(text, "probe_hat_lod") {
            match parse_hex_u32(v) {
                Some(x) if (1..=0xff).contains(&x) => c.lod = x as u8,
                _ => warn.push(format!("probe_hat_lod={v} is not hex 1..=ff; 0x0f kept")),
            }
        }
        if config_value(text, "probe_force_save").is_some_and(|v| v.eq_ignore_ascii_case("on")) {
            if c.hat && c.hold_s.is_none() {
                c.force_save = true;
            } else {
                warn.push("probe_force_save=on needs probe_hat=on and probe_hat_hold=forever; it stays off".into());
            }
        }
        (c, warn)
    }

    pub fn plan(&self) -> Option<HatPlan> {
        Some(HatPlan {
            item: self.hat_item?,
            pack: self.hat_pack,
            settle_ms: u64::from(self.settle_s) * 1000,
            wait_ms: u64::from(self.wait_s) * 1000,
            resident_ms: u64::from(self.resident_s) * 1000,
            rerequest_ms: 1000,
            verify_ms: u64::from(self.verify_s) * 1000,
            hold_ms: self.hold_s.map(|s| u64::from(s) * 1000),
            grace_ms: u64::from(self.grace_s) * 1000,
            restore_wait_ms: u64::from(self.restore_wait_s) * 1000,
        })
    }
}

// ------------------------------------------------------------------------------------------------ item list

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProbeItem {
    pub item: u32,
    /// 'F', 'M' or 'U' (anything else is 'U').
    pub gender: char,
}

pub const MAX_ITEMS: usize = 1000;

/// One item per line: `item_hex [gender] [anything]`; `#` lines and blank lines skipped; duplicates dropped.
pub fn parse_items(text: &str) -> (Vec<ProbeItem>, Vec<String>) {
    let (mut out, mut warn) = (Vec::new(), Vec::new());
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut f = line.split_whitespace();
        let Some(id) = f.next().and_then(parse_hex_u32).filter(|x| *x != 0) else {
            warn.push(format!("line {}: no hex item id", n + 1));
            continue;
        };
        let gender = match f.next().map(|g| g.to_ascii_uppercase()) {
            Some(g) if g == "F" => 'F',
            Some(g) if g == "M" => 'M',
            _ => 'U',
        };
        if out.iter().any(|p: &ProbeItem| p.item == id) {
            continue;
        }
        if out.len() >= MAX_ITEMS {
            warn.push(format!("more than {MAX_ITEMS} items; the rest ignored"));
            break;
        }
        out.push(ProbeItem { item: id, gender });
    }
    (out, warn)
}

/// The built-in E0 item list: the same ids and genders as `dll/probe-items-default.txt` (generated from
/// catalog-kerosene.tsv and catalog-menyoo.tsv; the file carries the names; probe-pure checks both agree). Used when no
/// `probe_e0_items` file is beside the DLL.
pub const DEFAULT_ITEMS: &[(u32, char)] = &[
    (0x6e2a9db7, 'F'), (0x00da247c, 'F'), (0x01e19206, 'F'), (0x02329f04, 'F'), (0x06ce9b27, 'F'), (0x03a335c5, 'F'),
    (0x39fc8baa, 'F'), (0x018d43c4, 'F'), (0x02693b83, 'F'), (0x008ef27d, 'F'), (0x5eb877b8, 'F'), (0x06ac526e, 'F'),
    (0x01392584, 'F'), (0x51a1206f, 'F'), (0x14a3ed98, 'F'), (0x1c9106fd, 'F'), (0x0b8eb58b, 'F'), (0x00eb36e5, 'F'),
    (0x006fcbca, 'F'), (0x31605944, 'F'), (0x07f6b766, 'F'), (0x058d22f6, 'F'), (0x008eb657, 'F'), (0x02d135cb, 'F'),
    (0x068c4c99, 'F'), (0x016e4f77, 'F'), (0x0099f1ef, 'F'), (0x00897030, 'F'), (0x00aa9854, 'F'), (0x12510f45, 'F'),
    (0x05aaf38d, 'F'), (0x002530c0, 'F'), (0x06cda1e6, 'F'), (0x063f7dd9, 'F'), (0x4f08b5c2, 'F'), (0x0366d6ea, 'F'),
    (0x2d366a6f, 'F'), (0x01338471, 'F'), (0x60740e83, 'F'), (0x07e3474a, 'F'), (0x00c510c1, 'F'), (0x011a40fe, 'F'),
    (0x001fb041, 'F'), (0x00a6056c, 'F'), (0x00aee4ee, 'F'), (0x00b5b40e, 'F'), (0x0108d9c1, 'F'), (0x0109f0ef, 'F'),
    (0x01193d8c, 'F'), (0x012de0b7, 'F'), (0x02b7f402, 'M'), (0x03800c02, 'M'), (0x04317fa0, 'M'), (0x06df1abc, 'M'),
    (0x08e5805d, 'M'), (0x44dbe88b, 'M'), (0x03fc7fc1, 'M'), (0x0cce72ab, 'M'), (0x2a8b7f69, 'M'), (0x6452d4d5, 'M'),
    (0x020ebcbf, 'M'), (0xd63d6549, 'M'), (0x052bb0d0, 'M'), (0x397e1933, 'M'), (0x0a8e76b0, 'M'), (0x033b8480, 'M'),
    (0x0008a1ae, 'M'), (0x0703d646, 'M'), (0x0eb4140c, 'M'), (0x0100faef, 'M'), (0x0dfb4885, 'M'), (0x252e869b, 'M'),
    (0x01054c8c, 'M'), (0x00a7773d, 'M'), (0x00ab5523, 'M'), (0x00663c84, 'M'), (0x00cf3d69, 'M'), (0x00233eb5, 'M'),
    (0x20603c91, 'M'), (0x0aad7ffb, 'M'), (0x569d8c0e, 'M'), (0x2a434c52, 'M'), (0x1312a1fa, 'M'), (0x7641dbfb, 'M'),
    (0xfe635241, 'M'), (0x0225c215, 'M'), (0x27daf62e, 'M'), (0x4389a18c, 'M'), (0x0f59a2b6, 'M'), (0x05bbf12e, 'M'),
    (0x016313ae, 'M'), (0x03544e01, 'M'), (0x003de2ae, 'M'), (0x005cc7ba, 'M'), (0x006b6e89, 'M'), (0x00960f4a, 'M'),
    (0x00bbb6b9, 'M'), (0x00be8414, 'M'), (0x00eaf759, 'M'), (0x010dc4ee, 'M'), (0x01c26b79, 'U'), (0x0e31cc9f, 'U'),
    (0x1a212810, 'U'), (0x1a6c4856, 'U'), (0x1cfb2342, 'U'),
];

/// The built-in list as `ProbeItem`s.
pub fn default_items() -> Vec<ProbeItem> {
    DEFAULT_ITEMS.iter().map(|(item, gender)| ProbeItem { item: *item, gender: *gender }).collect()
}

// ------------------------------------------------------------------------------------------------ log line format

/// Every probe line starts with this tag; the format version is the number after the slash.
pub const LOG_TAG: &str = "VWPROBE/1";

/// A value as it appears in a line: whitespace and `=` become `_`, empty becomes `-`.
pub fn clean(v: &str) -> String {
    if v.is_empty() {
        return "-".into();
    }
    v.chars().map(|c| if c.is_whitespace() || c == '=' { '_' } else { c }).collect()
}

/// `VWPROBE/1 seq=<n> ts=<local time> ms=<since probe start> frame=<probe frame> ev=<event> k=v ...`
pub fn format_line(seq: u64, ts: &str, ms: u64, frame: u64, ev: &str, kv: &[(&str, String)]) -> String {
    let mut s = format!("{LOG_TAG} seq={seq} ts={} ms={ms} frame={frame} ev={}", clean(ts), clean(ev));
    for (k, v) in kv {
        s.push(' ');
        s.push_str(&clean(k));
        s.push('=');
        s.push_str(&clean(v));
    }
    s
}

pub fn hex32(v: u32) -> String {
    format!("0x{v:08x}")
}

pub fn hex64(v: u64) -> String {
    format!("0x{v:x}")
}

pub fn opt_hex(v: Option<u64>) -> String {
    v.map_or("unreadable".into(), hex64)
}

/// `0xITEM,0xITEM,...` (or `-`).
pub fn item_list(v: &[u32]) -> String {
    if v.is_empty() {
        return "-".into();
    }
    v.iter().map(|x| hex32(*x)).collect::<Vec<_>>().join(",")
}

// ------------------------------------------------------------------------------------------------ journal

pub const JOURNAL_HEAD: &str = "villain-wear-probe-journal v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JState {
    /// Snapshot taken, nothing called yet.
    Snapshot,
    /// DirectEquipItem is about to be / was called; outcome not yet verified.
    Equipping,
    /// The hat is verified on the player.
    Applied,
    /// The hat is left on on purpose (`probe_hat_hold = forever`).
    Held,
    Restoring,
    /// Worn list verified equal to the snapshot after restore.
    Restored,
    /// Stopped before any equip call: nothing changed.
    AbortedNoChange,
    /// DirectEquipItem returned 0.
    Refused,
    /// A fault was caught; the title was not called again.
    Fault,
    RestoreFailed,
}

impl JState {
    pub fn name(self) -> &'static str {
        match self {
            JState::Snapshot => "snapshot",
            JState::Equipping => "equipping",
            JState::Applied => "applied",
            JState::Held => "held",
            JState::Restoring => "restoring",
            JState::Restored => "restored",
            JState::AbortedNoChange => "aborted_no_change",
            JState::Refused => "refused",
            JState::Fault => "fault",
            JState::RestoreFailed => "restore_failed",
        }
    }
    pub fn from_name(s: &str) -> Option<JState> {
        [
            JState::Snapshot,
            JState::Equipping,
            JState::Applied,
            JState::Held,
            JState::Restoring,
            JState::Restored,
            JState::AbortedNoChange,
            JState::Refused,
            JState::Fault,
            JState::RestoreFailed,
        ]
        .into_iter()
        .find(|j| j.name() == s)
    }
    /// The player is known to wear what the snapshot says: a new `probe_hat` run may start. Every other state blocks
    /// `probe_hat` until the lead removes the journal (after checking the player or restoring the save backup).
    pub fn clean(self) -> bool {
        matches!(self, JState::Restored | JState::AbortedNoChange)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Journal {
    pub state: JState,
    pub ped: u64,
    pub ent: u32,
    pub mtype: u8,
    pub model: u64,
    pub hat: u32,
    pub pack: u32,
    /// The worn list before any write: (item, category).
    pub snapshot: Vec<(u32, u32)>,
}

/// FNV-1a 64.
pub fn fnv64(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for x in b {
        h ^= u64::from(*x);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

impl Journal {
    pub fn to_text(&self) -> String {
        let mut s = format!(
            "{JOURNAL_HEAD}\nstate={}\nped=0x{:x}\nent=0x{:x}\ntype={}\nmodel=0x{:x}\nhat=0x{:08x}\npack=0x{:08x}\n",
            self.state.name(),
            self.ped,
            self.ent,
            self.mtype,
            self.model,
            self.hat,
            self.pack
        );
        for (i, c) in &self.snapshot {
            s.push_str(&format!("worn=0x{i:08x}:0x{c:08x}\n"));
        }
        let sum = fnv64(s.as_bytes());
        s.push_str(&format!("end checksum={sum:016x}\n"));
        s
    }

    /// Strict: header, every field once, checksum over everything before the `end` line.
    pub fn parse(text: &str) -> Result<Journal, String> {
        let end = text.rfind("end checksum=").ok_or("no end line (torn or not a journal)")?;
        let (body, tail) = text.split_at(end);
        let sum = tail.trim_end().strip_prefix("end checksum=").and_then(|h| u64::from_str_radix(h, 16).ok()).ok_or("bad checksum line")?;
        if fnv64(body.as_bytes()) != sum {
            return Err("checksum mismatch".into());
        }
        let mut lines = body.lines();
        if lines.next() != Some(JOURNAL_HEAD) {
            return Err("not a v1 journal".into());
        }
        let mut f = std::collections::BTreeMap::new();
        let mut snapshot = Vec::new();
        for l in lines {
            let (k, v) = l.split_once('=').ok_or_else(|| format!("bad line {l:?}"))?;
            if k == "worn" {
                let (a, b) = v.split_once(':').ok_or("bad worn line")?;
                snapshot.push((parse_hex_u32(a).ok_or("bad worn item")?, parse_hex_u32(b).ok_or("bad worn category")?));
            } else if f.insert(k.to_string(), v.to_string()).is_some() {
                return Err(format!("field {k} twice"));
            }
        }
        let get = |k: &str| f.get(k).cloned().ok_or_else(|| format!("field {k} missing"));
        Ok(Journal {
            state: JState::from_name(&get("state")?).ok_or("unknown state")?,
            ped: parse_hex_u64(&get("ped")?).ok_or("bad ped")?,
            ent: parse_hex_u32(&get("ent")?).ok_or("bad ent")?,
            mtype: get("type")?.parse().map_err(|_| "bad type")?,
            model: parse_hex_u64(&get("model")?).ok_or("bad model")?,
            hat: parse_hex_u32(&get("hat")?).ok_or("bad hat")?,
            pack: parse_hex_u32(&get("pack")?).ok_or("bad pack")?,
            snapshot,
        })
    }
}

/// What a journal found at start-up (as `Journal::parse` read it) means for `probe_hat`.
pub fn journal_blocks(left: Option<&Result<Journal, String>>) -> Option<String> {
    match left? {
        Ok(j) if j.state.clean() => None,
        Ok(j) => Some(format!("journal_left_state_{}", j.state.name())),
        Err(e) => Some(format!("journal_unreadable_{}", clean(e))),
    }
}

// ------------------------------------------------------------------------------------------------ E0 stability

/// The facts of one E0 round that must not change while nothing is done to the player.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RoundFacts {
    pub ped: usize,
    pub ent: Option<u32>,
    pub mtype: Option<u8>,
    pub model_key: Option<u64>,
    pub meta: Option<usize>,
    pub inv: Option<usize>,
    pub inv_head: Vec<u8>,
    pub worn: Vec<u32>,
    /// (item, fit type 0, fit type 1) from the title's own lookup.
    pub fits: Vec<(u32, Option<bool>, Option<bool>)>,
}

/// Names of the facts that differ between two rounds.
pub fn changed_facts(a: &RoundFacts, b: &RoundFacts) -> Vec<&'static str> {
    let mut v = Vec::new();
    if a.ped != b.ped {
        v.push("ped");
    }
    if a.ent != b.ent {
        v.push("ent");
    }
    if a.mtype != b.mtype {
        v.push("type");
    }
    if a.model_key != b.model_key {
        v.push("model");
    }
    if a.meta != b.meta {
        v.push("meta");
    }
    if a.inv != b.inv {
        v.push("inv");
    }
    if a.inv_head != b.inv_head {
        v.push("inv_head");
    }
    if a.worn != b.worn {
        v.push("worn");
    }
    if a.fits != b.fits {
        v.push("fits");
    }
    v
}

/// E0 verdict: PASS needs at least two rounds with a player, the type and worn list read, no change between rounds in
/// ped/ent/type/model/meta/worn/fits, the title's lookup and the memory replica agreeing for every item, and the hat
/// (if configured) fitting the player's type. Inventory changes are reported, not failed (no count field is located).
pub fn e0_verdict(rounds: u32, type_known: bool, worn_ok: bool, changed: &[&str], disagreements: u32, hat_fit: Option<bool>) -> (&'static str, String) {
    let mut why = Vec::new();
    if rounds < 2 {
        why.push("fewer_than_2_rounds".to_string());
    }
    if !type_known {
        why.push("type_unknown".into());
    }
    if !worn_ok {
        why.push("worn_unreadable".into());
    }
    for c in changed.iter().filter(|c| !matches!(**c, "inv" | "inv_head")) {
        why.push(format!("changed_{c}"));
    }
    if disagreements > 0 {
        why.push(format!("lookup_replica_disagree_{disagreements}"));
    }
    if hat_fit == Some(false) {
        why.push("hat_not_fit".into());
    }
    if why.is_empty() {
        ("PASS", "-".into())
    } else {
        ("FAIL", why.join(","))
    }
}

// ------------------------------------------------------------------------------------------------ E1 hat machine

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HatPlan {
    pub item: u32,
    pub pack: u32,
    pub settle_ms: u64,
    pub wait_ms: u64,
    pub resident_ms: u64,
    pub rerequest_ms: u64,
    pub verify_ms: u64,
    pub hold_ms: Option<u64>,
    pub grace_ms: u64,
    pub restore_wait_ms: u64,
}

impl HatPlan {
    pub fn piece(&self) -> Piece {
        Piece { item: self.item, pack: self.pack }
    }
    /// The pack the title will use (BuildItemKey replaces 0 with the default variation).
    pub fn effective_pack(&self) -> u32 {
        if self.pack == 0 { DEFAULT_PACK } else { self.pack }
    }
}

/// One observation, taken by the DLL with reads only, before each step.
#[derive(Clone, Debug, Default)]
pub struct Sense {
    pub now_ms: u64,
    /// `gate_block` of this sample (None = clear).
    pub gate: Option<&'static str>,
    pub ped: usize,
    pub ent: u32,
    pub mtype: Option<u8>,
    pub model: u64,
    pub worn: Option<Vec<WornSlot>>,
    /// The title's lookup (0x65FB0) of the hat for the player's type.
    pub fit: Option<bool>,
}

/// Everything the machine does besides the title calls.
pub trait HatEnv {
    fn game(&mut self) -> &mut dyn Game;
    fn write_journal(&mut self, j: &Journal) -> bool;
    fn log(&mut self, ev: &str, kv: &[(&str, String)]);
    /// Ownership evidence for `item` at a stage (`B0` before the equip, `B1` after it is verified). Reads only.
    fn ownership(&mut self, stage: &str, item: u32);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Remove(u32),
    Reequip(u32),
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Phase {
    Wait { started: Option<u64>, ok_since: Option<u64>, last_block: Option<&'static str> },
    Request { started: u64, last_req: u64 },
    Verify { started: u64, unreadable_since: Option<u64> },
    Hold { until: Option<u64>, pause_noted: bool, last_items: Vec<u32> },
    Restore { started: u64, ops: Vec<Op>, at: usize, sub: Option<(u64, u64)> },
    RestoreVerify { started: u64, matched_at: Option<u64> },
    Done,
}

/// The final verdict (logged as `ev=hat_done verdict=...`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Applied, verified (item, pack read back), held, restored, verified equal to the snapshot after the grace time.
    Pass,
    /// As Pass, but the expected pack was not among the hat slot's words (pack location unproven).
    PassPackUnseen,
    /// Left on on purpose (`forever`), item verified; `pack_seen` says whether the pack was read back.
    Held { pack_seen: bool },
    /// Restored and verified after an anomaly (reason).
    RestoredAfterAnomaly(String),
    /// Stopped before any equip call; nothing on the player changed.
    NoChange(String),
    /// DirectEquipItem returned 0.
    Refused,
    /// A fault was caught; no further game call.
    Fault(String),
    /// Restore not done or not verified (reason).
    Fail(String),
}

impl Verdict {
    pub fn word(&self) -> &'static str {
        match self {
            Verdict::Pass => "PASS",
            Verdict::PassPackUnseen => "PASS_PACK_UNSEEN",
            Verdict::Held { .. } => "HELD",
            Verdict::RestoredAfterAnomaly(_) => "RESTORED_AFTER_ANOMALY",
            Verdict::NoChange(_) => "NO_CHANGE",
            Verdict::Refused => "REFUSED",
            Verdict::Fault(_) => "FAULT",
            Verdict::Fail(_) => "FAIL",
        }
    }
    pub fn reason(&self) -> String {
        match self {
            Verdict::RestoredAfterAnomaly(r) | Verdict::NoChange(r) | Verdict::Fault(r) | Verdict::Fail(r) => r.clone(),
            Verdict::Held { pack_seen } => format!("pack_seen_{}", if *pack_seen { "yes" } else { "no" }),
            _ => "-".into(),
        }
    }
}

pub struct HatMachine {
    pub plan: HatPlan,
    phase: Phase,
    journal: Option<Journal>,
    anomaly: Option<String>,
    pack_seen: Option<bool>,
    verdict: Option<Verdict>,
    restore_tried: bool,
}

/// At most this many vanished snapshot items are put back during a restore; more is a FAIL without trying.
pub const MAX_REEQUIP: usize = 3;
/// At most this many extra pieces (added by the equip besides the hat) are removed during a restore.
pub const MAX_EXTRA_REMOVE: usize = 4;

fn present(worn: &[WornSlot], item: u32) -> bool {
    worn.iter().any(|w| w.item == item)
}

fn fault_text(e: &GameError) -> String {
    match e {
        GameError::Fault(s) | GameError::Refused(s) => clean(s),
        GameError::NotReady => "not_ready".into(),
        GameError::Unsupported => "unsupported".into(),
    }
}

impl HatMachine {
    pub fn new(plan: HatPlan) -> HatMachine {
        HatMachine {
            plan,
            phase: Phase::Wait { started: None, ok_since: None, last_block: Some("start") },
            journal: None,
            anomaly: None,
            pack_seen: None,
            verdict: None,
            restore_tried: false,
        }
    }

    pub fn verdict(&self) -> Option<&Verdict> {
        self.verdict.as_ref()
    }

    pub fn done(&self) -> bool {
        self.phase == Phase::Done
    }

    /// Kept on in a forever hold: the DLL then only watches (reads), less often.
    pub fn holding_forever(&self) -> bool {
        matches!(self.phase, Phase::Hold { until: None, .. })
    }

    pub fn phase_name(&self) -> &'static str {
        match self.phase {
            Phase::Wait { .. } => "wait",
            Phase::Request { .. } => "request",
            Phase::Verify { .. } => "verify",
            Phase::Hold { .. } => "hold",
            Phase::Restore { .. } => "restore",
            Phase::RestoreVerify { .. } => "restore_verify",
            Phase::Done => "done",
        }
    }

    fn set_state(&mut self, st: JState, env: &mut dyn HatEnv) -> bool {
        let Some(j) = self.journal.as_mut() else { return false };
        j.state = st;
        let ok = env.write_journal(j);
        env.log("hat_journal", &[("state", st.name().into()), ("written", if ok { "yes" } else { "no" }.into())]);
        ok
    }

    fn settle(&mut self, v: Verdict, env: &mut dyn HatEnv) {
        env.log("hat_done", &[("verdict", v.word().into()), ("reason", v.reason()), ("item", hex32(self.plan.item))]);
        self.verdict = Some(v);
    }

    fn finish(&mut self, v: Verdict, env: &mut dyn HatEnv) {
        self.settle(v, env);
        self.phase = Phase::Done;
    }

    fn snapshot_items(&self) -> Vec<u32> {
        let mut v: Vec<u32> = self.journal.as_ref().map(|j| j.snapshot.iter().map(|s| s.0).collect()).unwrap_or_default();
        v.sort_unstable();
        v
    }

    fn fault(&mut self, step: &str, e: &GameError, env: &mut dyn HatEnv) {
        let applied = !matches!(self.phase, Phase::Wait { .. } | Phase::Request { .. });
        env.log("hat_anomaly", &[("step", step.into()), ("reason", format!("fault_{}", fault_text(e))), ("restore", "skipped_after_fault".into())]);
        self.set_state(JState::Fault, env);
        let why = format!("{step}_{}{}", fault_text(e), if applied { "_hat_may_be_on" } else { "" });
        self.finish(Verdict::Fault(why), env);
    }

    /// Starts the one restore. `worn` is the latest list (the hat is removed only if it is in it).
    fn begin_restore(&mut self, reason: Option<String>, worn: Option<&[WornSlot]>, now: u64, env: &mut dyn HatEnv) {
        if self.restore_tried {
            self.finish(Verdict::Fail(format!("second_restore_refused_{}", reason.unwrap_or_default())), env);
            return;
        }
        self.restore_tried = true;
        if let Some(r) = &reason {
            env.log("hat_anomaly", &[("reason", clean(r)), ("restore", "once".into())]);
            self.anomaly = Some(r.clone());
        }
        let mut ops = Vec::new();
        // remove the hat when it is (or may be) on; a missing list means unknown, so remove anyway
        if worn.is_none_or(|w| present(w, self.plan.item)) {
            ops.push(Op::Remove(self.plan.item));
        }
        if let Some(w) = worn {
            let now_items = items_of(w);
            let (mut added, vanished) = diff_items(&self.snapshot_items(), &now_items);
            added.retain(|x| *x != self.plan.item);
            added.dedup();
            if vanished.len() > MAX_REEQUIP || added.len() > MAX_EXTRA_REMOVE {
                self.set_state(JState::RestoreFailed, env);
                self.finish(Verdict::Fail(format!("{}_vanished_{}_extra_too_many_to_restore", vanished.len(), added.len())), env);
                return;
            }
            // pieces the equip added besides the hat (e.g. a companion component) come off too
            ops.extend(added.into_iter().map(Op::Remove));
            ops.extend(vanished.into_iter().map(Op::Reequip));
        }
        let list: Vec<String> = ops.iter().map(|o| match o { Op::Remove(i) => format!("remove:{}", hex32(*i)), Op::Reequip(i) => format!("reequip:{}", hex32(*i)) }).collect();
        env.log("hat_step", &[("step", "restore_begin".into()), ("ops", if list.is_empty() { "-".into() } else { list.join(",") })]);
        self.set_state(JState::Restoring, env);
        self.phase = Phase::Restore { started: now, ops, at: 0, sub: None };
    }

    /// One step. Game calls happen only here, only through `env.game()`, only while the gate is clear.
    pub fn step(&mut self, s: &Sense, env: &mut dyn HatEnv) {
        let now = s.now_ms;
        let plan = self.plan.clone();
        match self.phase.clone() {
            Phase::Done => {}
            Phase::Wait { started, ok_since, last_block } => {
                let started = started.unwrap_or(now);
                if s.gate != last_block {
                    env.log("hat_gate", &[("ok", if s.gate.is_none() { "yes" } else { "no" }.into()), ("reason", s.gate.unwrap_or("-").into())]);
                }
                if now.saturating_sub(started) > plan.wait_ms {
                    self.finish(Verdict::NoChange(format!("gate_timeout_{}", s.gate.unwrap_or("not_settled"))), env);
                    return;
                }
                if s.gate.is_some() {
                    self.phase = Phase::Wait { started: Some(started), ok_since: None, last_block: s.gate };
                    return;
                }
                let since = ok_since.unwrap_or(now);
                if now.saturating_sub(since) < plan.settle_ms {
                    self.phase = Phase::Wait { started: Some(started), ok_since: Some(since), last_block: None };
                    return;
                }
                // settled: the pre-checks, then the snapshot, then the first call
                let refuse = |why: &str| Verdict::NoChange(why.to_string());
                let Some(worn) = s.worn.as_ref() else { return self.finish(refuse("worn_unreadable"), env) };
                let Some(mtype) = s.mtype else { return self.finish(refuse("type_unknown"), env) };
                match s.fit {
                    Some(true) => {}
                    Some(false) => return self.finish(refuse("hat_not_fit_for_type"), env),
                    None => return self.finish(refuse("fit_unknown"), env),
                }
                if present(worn, plan.item) {
                    return self.finish(refuse("hat_already_worn"), env);
                }
                let j = Journal {
                    state: JState::Snapshot,
                    ped: s.ped as u64,
                    ent: s.ent,
                    mtype,
                    model: s.model,
                    hat: plan.item,
                    pack: plan.pack,
                    snapshot: worn.iter().map(|w| (w.item, w.cat)).collect(),
                };
                env.log("hat_snapshot", &[("ped", hex64(s.ped as u64)), ("ent", hex32(s.ent)), ("type", mtype.to_string()), ("count", worn.len().to_string()), ("items", item_list(&items_of(worn)))]);
                self.journal = Some(j);
                if !self.set_state(JState::Snapshot, env) {
                    return self.finish(refuse("journal_write_failed"), env);
                }
                env.ownership("B0", plan.item);
                match env.game().request(plan.piece()) {
                    Ok(()) => {
                        env.log("hat_step", &[("step", "request".into()), ("item", hex32(plan.item)), ("pack", hex32(plan.pack))]);
                        self.phase = Phase::Request { started: now, last_req: now };
                    }
                    Err(e @ GameError::Fault(_)) => self.fault("request", &e, env),
                    Err(e) => {
                        self.set_state(JState::AbortedNoChange, env);
                        self.finish(Verdict::NoChange(format!("request_{}", fault_text(&e))), env);
                    }
                }
            }
            Phase::Request { started, last_req } => {
                if let Some(b) = s.gate {
                    self.set_state(JState::AbortedNoChange, env);
                    return self.finish(Verdict::NoChange(format!("gate_lost_before_equip_{b}")), env);
                }
                match env.game().resident(plan.piece()) {
                    Ok(true) => {
                        env.log("hat_step", &[("step", "resident".into()), ("load_ms", now.saturating_sub(started).to_string())]);
                        // the worn list must still equal the snapshot right before the write
                        let same = s.worn.as_ref().map(|w| items_of(w) == self.snapshot_items());
                        if same != Some(true) {
                            self.set_state(JState::AbortedNoChange, env);
                            return self.finish(Verdict::NoChange("worn_changed_before_equip".into()), env);
                        }
                        if !self.set_state(JState::Equipping, env) {
                            return self.finish(Verdict::NoChange("journal_write_failed".into()), env);
                        }
                        match env.game().equip(plan.piece()) {
                            Ok(()) => {
                                env.log("hat_step", &[("step", "equip".into()), ("ret", "accepted".into()), ("mode", "1".into())]);
                                self.phase = Phase::Verify { started: now, unreadable_since: None };
                            }
                            Err(e @ GameError::Fault(_)) => self.fault("equip", &e, env),
                            Err(GameError::Refused(r)) => {
                                env.log("hat_step", &[("step", "equip".into()), ("ret", "refused".into()), ("why", clean(r))]);
                                self.set_state(JState::Refused, env);
                                // a refused equip should change nothing; the lead checks the next E0 round
                                self.finish(Verdict::Refused, env);
                            }
                            Err(e) => {
                                self.set_state(JState::AbortedNoChange, env);
                                self.finish(Verdict::NoChange(format!("equip_{}", fault_text(&e))), env);
                            }
                        }
                    }
                    Ok(false) => {
                        if now.saturating_sub(started) > plan.resident_ms {
                            self.set_state(JState::AbortedNoChange, env);
                            return self.finish(Verdict::NoChange("resident_timeout".into()), env);
                        }
                        if now.saturating_sub(last_req) >= plan.rerequest_ms {
                            match env.game().request(plan.piece()) {
                                Ok(()) => self.phase = Phase::Request { started, last_req: now },
                                Err(e @ GameError::Fault(_)) => self.fault("rerequest", &e, env),
                                Err(e) => {
                                    self.set_state(JState::AbortedNoChange, env);
                                    self.finish(Verdict::NoChange(format!("rerequest_{}", fault_text(&e))), env);
                                }
                            }
                        }
                    }
                    Err(e @ GameError::Fault(_)) => self.fault("resident", &e, env),
                    Err(e) => {
                        self.set_state(JState::AbortedNoChange, env);
                        self.finish(Verdict::NoChange(format!("resident_{}", fault_text(&e))), env);
                    }
                }
            }
            Phase::Verify { started, unreadable_since } => {
                if let Some(b) = s.gate.filter(|b| *b != "paused") {
                    return self.begin_restore(Some(format!("gate_{b}_during_verify")), s.worn.as_deref(), now, env);
                }
                let Some(worn) = s.worn.as_ref() else {
                    let since = unreadable_since.unwrap_or(now);
                    if now.saturating_sub(since) > 2000 || now.saturating_sub(started) > plan.verify_ms {
                        return self.begin_restore(Some("worn_unreadable_during_verify".into()), None, now, env);
                    }
                    self.phase = Phase::Verify { started, unreadable_since: Some(since) };
                    return;
                };
                if !present(worn, plan.item) {
                    if now.saturating_sub(started) > plan.verify_ms {
                        return self.begin_restore(Some("verify_timeout_hat_not_in_worn".into()), Some(worn), now, env);
                    }
                    self.phase = Phase::Verify { started, unreadable_since: None };
                    return;
                }
                let now_items = items_of(worn);
                let (added, vanished) = diff_items(&self.snapshot_items(), &now_items);
                let pack = plan.effective_pack();
                let slot = worn.iter().find(|w| w.item == plan.item);
                let pack_at = slot.and_then(|w| w.words.iter().position(|x| *x == pack));
                self.pack_seen = Some(pack_at.is_some());
                env.log(
                    "hat_verify",
                    &[
                        ("item", hex32(plan.item)),
                        ("present", "yes".into()),
                        ("pack", hex32(pack)),
                        ("pack_match", if pack_at.is_some() { "yes" } else { "no" }.into()),
                        ("pack_word", pack_at.map_or("-".into(), |k| format!("+0x{:x}", 8 + 4 * k))),
                        ("slot_words", slot.map_or("-".into(), |w| item_list(&w.words))),
                        ("cat", slot.map_or("-".into(), |w| hex32(w.cat))),
                        ("added", item_list(&added)),
                        ("vanished", item_list(&vanished)),
                        ("equip_to_worn_ms", now.saturating_sub(started).to_string()),
                    ],
                );
                env.ownership("B1", plan.item);
                if !vanished.is_empty() {
                    return self.begin_restore(Some("snapshot_item_vanished".into()), Some(worn), now, env);
                }
                if added.len() > 1 + MAX_EXTRA_REMOVE {
                    return self.begin_restore(Some("too_many_items_added".into()), Some(worn), now, env);
                }
                match plan.hold_ms {
                    Some(h) => {
                        self.set_state(JState::Applied, env);
                        env.log("hat_hold", &[("hold_ms", h.to_string())]);
                        self.phase = Phase::Hold { until: Some(now + h), pause_noted: false, last_items: now_items };
                    }
                    None => {
                        self.set_state(JState::Held, env);
                        env.log("hat_hold", &[("hold_ms", "forever".into())]);
                        self.settle(Verdict::Held { pack_seen: pack_at.is_some() }, env);
                        self.phase = Phase::Hold { until: None, pause_noted: false, last_items: now_items };
                    }
                }
            }
            Phase::Hold { until, pause_noted, last_items } => {
                if until.is_none() {
                    // forever: reads and log lines only, never a game call
                    if s.gate == Some("paused") && !pause_noted {
                        env.log("hat_watch", &[("note", "paused".into())]);
                    }
                    if let Some(w) = s.worn.as_ref() {
                        let items = items_of(w);
                        if items != last_items {
                            let (added, removed) = diff_items(&last_items, &items);
                            env.log("hat_watch", &[("ped", hex64(s.ped as u64)), ("hat_present", if present(w, plan.item) { "yes" } else { "no" }.into()), ("added", item_list(&added)), ("removed", item_list(&removed))]);
                            self.phase = Phase::Hold { until, pause_noted: s.gate == Some("paused"), last_items: items };
                            return;
                        }
                    }
                    self.phase = Phase::Hold { until, pause_noted: pause_noted || s.gate == Some("paused"), last_items };
                    return;
                }
                if let Some(b) = s.gate {
                    if b == "paused" {
                        if until.is_some_and(|u| now >= u) {
                            // the hold is over: the restore waits for the pause to end (bounded by restore_wait)
                            env.log("hat_step", &[("step", "hold_over".into()), ("note", "paused".into())]);
                            return self.begin_restore(None, s.worn.as_deref(), now, env);
                        }
                        if !pause_noted {
                            env.log("hat_hold", &[("note", "paused_hold_continues".into())]);
                        }
                        self.phase = Phase::Hold { until, pause_noted: true, last_items };
                        return;
                    }
                    return self.begin_restore(Some(format!("gate_{b}_during_hold")), s.worn.as_deref(), now, env);
                }
                if let Some(w) = s.worn.as_ref() {
                    if !present(w, plan.item) {
                        return self.begin_restore(Some("hat_vanished_during_hold".into()), Some(w), now, env);
                    }
                }
                if until.is_some_and(|u| now >= u) {
                    env.log("hat_step", &[("step", "hold_over".into())]);
                    return self.begin_restore(None, s.worn.as_deref(), now, env);
                }
                self.phase = Phase::Hold { until, pause_noted, last_items };
            }
            Phase::Restore { started, ops, at, sub } => {
                let ped0 = self.journal.as_ref().map_or(0, |j| j.ped as usize);
                if s.ped != ped0 {
                    self.set_state(JState::RestoreFailed, env);
                    return self.finish(Verdict::Fail(format!("ped_replaced_before_restore_new_{}", hex64(s.ped as u64))), env);
                }
                if let Some(b) = s.gate {
                    if now.saturating_sub(started) > plan.restore_wait_ms {
                        self.set_state(JState::RestoreFailed, env);
                        return self.finish(Verdict::Fail(format!("restore_gate_timeout_{b}")), env);
                    }
                    return; // wait (paused, loading...) without calling the title
                }
                let Some(op) = ops.get(at).copied() else {
                    env.log("hat_step", &[("step", "restore_calls_done".into())]);
                    self.phase = Phase::RestoreVerify { started: now, matched_at: None };
                    return;
                };
                match op {
                    Op::Remove(item) => match env.game().unequip(item) {
                        Ok(()) => {
                            env.log("hat_step", &[("step", "remove".into()), ("item", hex32(item))]);
                            self.phase = Phase::Restore { started, ops, at: at + 1, sub: None };
                        }
                        Err(e @ GameError::Fault(_)) => self.fault("remove", &e, env),
                        Err(e) => {
                            self.set_state(JState::RestoreFailed, env);
                            self.finish(Verdict::Fail(format!("remove_{}", fault_text(&e))), env);
                        }
                    },
                    Op::Reequip(item) => {
                        let piece = Piece { item, pack: 0 };
                        let Some((sub_started, last_req)) = sub else {
                            match env.game().request(piece) {
                                Ok(()) => {
                                    env.log("hat_step", &[("step", "reequip_request".into()), ("item", hex32(item)), ("pack", "default".into())]);
                                    self.phase = Phase::Restore { started, ops, at, sub: Some((now, now)) };
                                }
                                Err(e @ GameError::Fault(_)) => self.fault("reequip_request", &e, env),
                                Err(e) => {
                                    self.set_state(JState::RestoreFailed, env);
                                    self.finish(Verdict::Fail(format!("reequip_request_{}", fault_text(&e))), env);
                                }
                            }
                            return;
                        };
                        match env.game().resident(piece) {
                            Ok(true) => match env.game().equip(piece) {
                                Ok(()) => {
                                    env.log("hat_step", &[("step", "reequip".into()), ("item", hex32(item))]);
                                    self.phase = Phase::Restore { started, ops, at: at + 1, sub: None };
                                }
                                Err(e @ GameError::Fault(_)) => self.fault("reequip", &e, env),
                                Err(e) => {
                                    self.set_state(JState::RestoreFailed, env);
                                    self.finish(Verdict::Fail(format!("reequip_{}", fault_text(&e))), env);
                                }
                            },
                            Ok(false) => {
                                if now.saturating_sub(sub_started) > plan.resident_ms {
                                    self.set_state(JState::RestoreFailed, env);
                                    return self.finish(Verdict::Fail(format!("reequip_resident_timeout_{}", hex32(item))), env);
                                }
                                let last = if now.saturating_sub(last_req) >= plan.rerequest_ms {
                                    if let Err(e) = env.game().request(piece) {
                                        if matches!(e, GameError::Fault(_)) {
                                            return self.fault("reequip_rerequest", &e, env);
                                        }
                                    }
                                    now
                                } else {
                                    last_req
                                };
                                self.phase = Phase::Restore { started, ops, at, sub: Some((sub_started, last)) };
                            }
                            Err(e @ GameError::Fault(_)) => self.fault("reequip_resident", &e, env),
                            Err(e) => {
                                self.set_state(JState::RestoreFailed, env);
                                self.finish(Verdict::Fail(format!("reequip_resident_{}", fault_text(&e))), env);
                            }
                        }
                    }
                }
            }
            Phase::RestoreVerify { started, matched_at } => {
                if now.saturating_sub(started) > plan.verify_ms + plan.grace_ms + 2000 {
                    self.set_state(JState::RestoreFailed, env);
                    let left = s.worn.as_ref().map(|w| {
                        let (added, removed) = diff_items(&self.snapshot_items(), &items_of(w));
                        format!("added_{}_missing_{}", item_list(&added), item_list(&removed))
                    });
                    return self.finish(Verdict::Fail(format!("restore_verify_timeout_{}", left.unwrap_or_else(|| "worn_unreadable".into()))), env);
                }
                let Some(w) = s.worn.as_ref() else { return };
                let equal = items_of(w) == self.snapshot_items();
                match (equal, matched_at) {
                    (true, None) => {
                        env.log("hat_restore_verify", &[("equal", "yes".into()), ("hat_present", "no".into()), ("ms", now.saturating_sub(started).to_string()), ("grace_ms", plan.grace_ms.to_string())]);
                        self.phase = Phase::RestoreVerify { started, matched_at: Some(now) };
                    }
                    (true, Some(t)) if now.saturating_sub(t) >= plan.grace_ms => {
                        self.set_state(JState::Restored, env);
                        let v = match (&self.anomaly, self.pack_seen) {
                            (Some(a), _) => Verdict::RestoredAfterAnomaly(a.clone()),
                            (None, Some(true)) => Verdict::Pass,
                            (None, _) => Verdict::PassPackUnseen,
                        };
                        self.finish(v, env);
                    }
                    (true, Some(_)) => {}
                    (false, Some(_)) => {
                        // a late landing changed the list again inside the grace time
                        let (added, removed) = diff_items(&self.snapshot_items(), &items_of(w));
                        env.log("hat_restore_verify", &[("equal", "no_late_change".into()), ("added", item_list(&added)), ("missing", item_list(&removed))]);
                        self.phase = Phase::RestoreVerify { started, matched_at: None };
                    }
                    (false, None) => {}
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ save signals (BP s2, s3)

/// Save state machine word (0 = idle; REQUEST_SAVE refuses while nonzero).
pub const SIG_SAVE_STATE: usize = 0x078c_cd78;
/// Set 1 at the start of save processing, 0 or 2 later.
pub const SIG_IN_PROGRESS: usize = 0x0692_cf3c;
/// Slot being saved (15 = autosave, container SARC0015).
pub const SIG_SLOT: usize = 0x0692_cf38;
/// Autosave flag byte (slot < 0).
pub const SIG_AUTOSAVE: usize = 0x078c_cd7c;
/// Load requested byte (0x28BBF90 sets it; 0x44817F0 refuses while set).
pub const SIG_LOAD: usize = 0x09df_77c0;
/// Second busy word (REQUEST_SAVE refuses while nonzero).
pub const SIG_BUSY2: usize = 0x09df_77c4;
/// Autosave-blocked byte (0x44817F0 refuses while nonzero).
pub const SIG_BLOCKED: usize = 0x078b_27f1;

/// One read of the save signals. `None` = unreadable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SaveSig {
    pub state: Option<u32>,
    pub in_progress: Option<u32>,
    pub slot: Option<u32>,
    pub autosave: Option<u8>,
    pub load: Option<u8>,
    pub busy2: Option<u32>,
    pub blocked: Option<u8>,
}

impl SaveSig {
    pub fn read(m: &dyn Mem, base: usize) -> SaveSig {
        SaveSig {
            state: m.u32(base + SIG_SAVE_STATE),
            in_progress: m.u32(base + SIG_IN_PROGRESS),
            slot: m.u32(base + SIG_SLOT),
            autosave: m.u8(base + SIG_AUTOSAVE),
            load: m.u8(base + SIG_LOAD),
            busy2: m.u32(base + SIG_BUSY2),
            blocked: m.u8(base + SIG_BLOCKED),
        }
    }

    /// The forced autosave may be asked for: state, second busy word, load byte and blocked byte all read as 0.
    pub fn ready_for_force(&self) -> bool {
        self.state == Some(0) && self.busy2 == Some(0) && self.load == Some(0) && self.blocked == Some(0)
    }

    /// Key/value pairs for `ev=save_sig` (`?` = unreadable).
    pub fn fields(&self) -> Vec<(&'static str, String)> {
        let n = |v: Option<u32>| v.map_or("?".to_string(), |x| x.to_string());
        let b = |v: Option<u8>| v.map_or("?".to_string(), |x| x.to_string());
        vec![
            ("state", n(self.state)),
            ("in_progress", n(self.in_progress)),
            ("slot", n(self.slot)),
            ("autosave", b(self.autosave)),
            ("load", b(self.load)),
            ("busy2", n(self.busy2)),
            ("blocked", b(self.blocked)),
        ]
    }
}

// ------------------------------------------------------------------------------------------------ ownership evidence

/// A read-only search for item ids in the player's inventory memory. There is NO located layout for CPedInventory, so
/// this is evidence, not an ownership test: the inventory object's first `ROOT_BYTES` are searched for each id as an
/// aligned u32, and so is the first `BLOCK_BYTES` of every plausible pointer found in that root (at most `MAX_BLOCKS`,
/// one level deep). The worn items, which are owned wardrobe pieces in a vanilla save (INFERRED), calibrate it.
pub const ROOT_BYTES: usize = 0x800;
pub const BLOCK_BYTES: usize = 0x1000;
pub const MAX_BLOCKS: usize = 128;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InvScan {
    /// Hits per searched id, same order as the input.
    pub hits: Vec<u32>,
    /// Blocks read (root included) and blocks that were unreadable.
    pub blocks: u32,
    pub unreadable: u32,
}

pub fn scan_ids(m: &dyn Mem, inv: usize, ids: &[u32]) -> InvScan {
    let mut out = InvScan { hits: vec![0; ids.len()], blocks: 0, unreadable: 0 };
    let mut root = vec![0u8; ROOT_BYTES];
    if !m.bytes(inv, &mut root) {
        out.unreadable += 1;
        return out;
    }
    out.blocks += 1;
    let count = |buf: &[u8], hits: &mut Vec<u32>| {
        for c in buf.chunks_exact(4) {
            let v = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            for (k, id) in ids.iter().enumerate() {
                if v == *id {
                    hits[k] += 1;
                }
            }
        }
    };
    count(&root, &mut out.hits);
    let mut seen: Vec<usize> = Vec::new();
    for c in root.chunks_exact(8) {
        if seen.len() >= MAX_BLOCKS {
            break;
        }
        let v = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        let Some(p) = plausible(v).filter(|p| p % 8 == 0 && *p != inv) else { continue };
        if seen.contains(&p) {
            continue;
        }
        seen.push(p);
        let mut block = vec![0u8; BLOCK_BYTES];
        if m.bytes(p, &mut block) {
            out.blocks += 1;
            count(&block, &mut out.hits);
        } else {
            out.unreadable += 1;
        }
    }
    out
}

/// What the scan suggests about one id. The answer to "owned" stays `unknown` (no proven layout); this is the guess
/// that goes beside it: `likely_yes` / `likely_no` only when at least 3 worn items were searched and at least 80% of
/// them were found (the search can see owned items), else `none`.
pub fn owned_guess(item_hits: u32, worn_found: usize, worn_total: usize) -> &'static str {
    if worn_total < 3 || worn_found * 5 < worn_total * 4 {
        return "none";
    }
    if item_hits > 0 { "likely_yes" } else { "likely_no" }
}

// ------------------------------------------------------------------------------------------------ forced autosave

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForceAction {
    Nothing,
    /// Call lock enter, 0x44817F0, lock leave now (frame thread, guarded).
    Call,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FPhase {
    /// Waiting for the hat to be held and the signals to be clear; `since` = first frame the hat was held.
    Waiting { since: Option<u64> },
    /// Asked; `asked` = time, `seen_busy` = the state word left 0 since.
    Watching { asked: u64, seen_busy: bool },
    Done,
}

/// The one forced autosave of a launch (`probe_force_save = on`). Pure: the DLL feeds time, the hat state, the gate,
/// the lock word and the save signals; it calls the title only when `step` answers `Call`, and reports the result.
pub struct ForceSave {
    phase: FPhase,
    pub delay_ms: u64,
    pub wait_ms: u64,
    pub timeout_ms: u64,
    called: bool,
    /// Try-enters that found the lock taken (no call made).
    pub busy_tries: u32,
    /// First time the hat was seen held (start of the wait bound).
    since: Option<u64>,
}

/// What the attempt on the frame thread came to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForceCall {
    /// The lock was taken, 0x44817F0 returned this, the lock was left.
    Ret(u8),
    /// The try-enter found the lock word not free (this word); nothing was called. Retried on a later frame.
    LockBusy(u64),
    /// The fault guard caught a fault.
    Fault,
}

/// What `step` wants logged (the DLL writes it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ForceEvent {
    None,
    /// `ev=save_done result=<..>` with the slot and autosave flag of the last read.
    Done(&'static str),
}

impl ForceSave {
    pub fn new(delay_ms: u64, wait_ms: u64, timeout_ms: u64) -> ForceSave {
        ForceSave { phase: FPhase::Waiting { since: None }, delay_ms, wait_ms, timeout_ms, called: false, busy_tries: 0, since: None }
    }

    pub fn done(&self) -> bool {
        self.phase == FPhase::Done
    }

    pub fn called(&self) -> bool {
        self.called
    }

    /// Called and not yet finished: the save is being watched.
    pub fn watching(&self) -> bool {
        matches!(self.phase, FPhase::Watching { .. })
    }

    /// One frame. `held` = the hat is verified on and kept; `gate_clear` = the E1 gate; `lock_free` = the save lock word reads 0.
    pub fn step(&mut self, now: u64, held: bool, gate_clear: bool, lock_free: bool, sig: &SaveSig) -> (ForceAction, ForceEvent) {
        match self.phase {
            FPhase::Done => (ForceAction::Nothing, ForceEvent::None),
            FPhase::Waiting { since } => {
                if !held {
                    return (ForceAction::Nothing, ForceEvent::None);
                }
                let since = since.unwrap_or(now);
                self.phase = FPhase::Waiting { since: Some(since) };
                self.since = Some(since);
                if now.saturating_sub(since) > self.delay_ms + self.wait_ms {
                    self.phase = FPhase::Done;
                    return (ForceAction::Nothing, ForceEvent::Done(if self.busy_tries > 0 { "not_asked_lock_busy" } else { "not_asked_conditions_never_clear" }));
                }
                if now.saturating_sub(since) < self.delay_ms || !gate_clear || !lock_free || !sig.ready_for_force() {
                    return (ForceAction::Nothing, ForceEvent::None);
                }
                self.called = true;
                self.phase = FPhase::Watching { asked: now, seen_busy: false };
                (ForceAction::Call, ForceEvent::None)
            }
            FPhase::Watching { asked, seen_busy } => {
                let busy = sig.state.is_some_and(|s| s != 0);
                if seen_busy && sig.state == Some(0) {
                    self.phase = FPhase::Done;
                    return (ForceAction::Nothing, ForceEvent::Done("saved"));
                }
                if now.saturating_sub(asked) > self.timeout_ms {
                    self.phase = FPhase::Done;
                    return (ForceAction::Nothing, ForceEvent::Done(if seen_busy { "timeout_state_never_returned_to_0" } else { "timeout_state_never_left_0" }));
                }
                self.phase = FPhase::Watching { asked, seen_busy: seen_busy || busy };
                (ForceAction::Nothing, ForceEvent::None)
            }
        }
    }

    /// The call's result: 0x44817F0 returned 0 (refused) ends it; a fault ends it.
    /// A busy lock puts it back to waiting (same start, so the wait bound still holds) and does not count as the call.
    pub fn called_result(&mut self, ret: ForceCall) -> ForceEvent {
        match ret {
            ForceCall::Ret(0) => {
                self.phase = FPhase::Done;
                ForceEvent::Done("refused_by_game")
            }
            ForceCall::Ret(_) => ForceEvent::None,
            ForceCall::LockBusy(_) => {
                self.called = false;
                self.busy_tries += 1;
                self.phase = FPhase::Waiting { since: self.since };
                ForceEvent::None
            }
            ForceCall::Fault => {
                self.phase = FPhase::Done;
                ForceEvent::Done("fault")
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ scene watcher (BW, BV-E0)

/// The ped pool global (Modmee RVA_PED_POOL, AC2; hundreds of rip-relative reads in .text). The pool header layout is
/// Menyoo's (MIT, `is_entity_live_in_pool`): storage +0x00, element size +0x08, slot count +0x0C, flags array +0x28,
/// valid mask +0x30. UNVERIFIED for this build: the watcher logs the raw header once and refuses implausible values.
pub const PED_POOL_PTR: usize = 0x0abb_6918;
/// The final camera block (Modmee CV_FINAL, AC2). Layout unknown: logged raw.
pub const CAM_FINAL: usize = pengvin_mod::title::CAMERA;
pub const CAM_BYTES: usize = 0x80;
/// Studio-shot globals (findings/BV s3.2): record count, page pointer, the `StudioShotOutput_%d` counter.
pub const STUDIO_COUNT: usize = 0x0766_6a28;
pub const STUDIO_PAGES: usize = 0x0766_6a30;
pub const STUDIO_OUTPUT_COUNTER: usize = 0x076b_9250;
pub const STUDIO_RECORD: usize = 0x90;
pub const STUDIO_PER_PAGE: usize = 16;
/// Entity position, sector packed (Menyoo `unpack_sector_pos`, entity + 0x70).
pub const ENT_POS: usize = 0x70;
/// At most this many pool slots are walked.
pub const POOL_MAX_SLOTS: u32 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolHeader {
    pub storage: usize,
    pub elem: u32,
    pub count: u32,
    pub flags: usize,
    pub mask: u32,
}

/// Decodes the 0x38-byte pool header; `None` when any value is implausible.
pub fn pool_header(raw: &[u8; 0x38]) -> Option<PoolHeader> {
    let q = |o: usize| u64::from_le_bytes(raw[o..o + 8].try_into().unwrap());
    let d = |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
    let h = PoolHeader { storage: plausible(q(0))?, elem: d(8), count: d(0xc), flags: plausible(q(0x28))?, mask: d(0x30) };
    ((64..=32_768).contains(&h.elem) && h.count != 0 && h.count <= POOL_MAX_SLOTS).then_some(h)
}

/// Whether a slot's flag word marks a live entry (Menyoo's rule: all mask bits set, or nonzero without a mask).
pub fn slot_live(flag: u32, mask: u32) -> bool {
    if mask != 0 { flag & mask == mask } else { flag != 0 }
}

/// Sector-packed position: local x, local y, world z, i16 sector x, i16 sector y (32 m sectors).
pub use pengvin_mod::title::unpack as unpack_sector_pos;

pub fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// The fields BV names in one studio record: +0x70 (name hash), +0x80 (state), +0x88 (store id), +0x8C.
pub fn studio_fields(rec: &[u8]) -> [u32; 4] {
    let d = |o: usize| rec.get(o..o + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()));
    [d(0x70), d(0x80), d(0x88), d(0x8c)]
}

/// Lower-case hex of a byte run, for raw dumps in the log.
pub fn hex_bytes(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The camera block as little-endian f32 values (finite ones printed short, others as `nan`), for the log.
pub fn floats_text(b: &[u8]) -> String {
    b.chunks_exact(4)
        .map(|c| {
            let v = f32::from_le_bytes(c.try_into().unwrap());
            if v.is_finite() && v.abs() < 1.0e7 { format!("{v:.3}") } else { "x".into() }
        })
        .collect::<Vec<_>>()
        .join(",")
}

// ------------------------------------------------------------------------------------------------ wardrobe takeover

/// The home wardrobe's preview copy stood 1.14 m from the player (Run B, 2026-12-10); the pause page copy is elsewhere.
pub const TAKEOVER_RADIUS_M: f32 = 3.0;
/// Jason: Redwood cap (proven in E-SAVE), Adorn Bomber Jacket, Ankle Cushion Logger Boots, Browline Shades.
/// Lucia: 'L' Baseball Cap (proven in E1), Andy's Biker Jacket, Ankle Cushion Logger Boots, Butterfly Shades.
/// The title's own lookup skips the ones that do not fit the stand-in's body.
pub const DEFAULT_TAKEOVER_ITEMS: &[u32] = &[0x06df1abc, 0x0c6bc76f, 0xb4c7e277, 0x614a7a58, 0x6e2a9db7, 0x315c9c28, 0xaf3b792a, 0xaa4393dc];
/// The default list's halves per body: the title's fit lookup accepts the other body's items (a Lucia cap drawn
/// off Jason's head, 2026-12-10), so the default cycle uses only the loaded body's four.
pub const DEFAULT_TAKEOVER_ITEMS_JASON: &[u32] = &[0x06df1abc, 0x0c6bc76f, 0xb4c7e277, 0x614a7a58];
pub const DEFAULT_TAKEOVER_ITEMS_LUCIA: &[u32] = &[0x6e2a9db7, 0x315c9c28, 0xaf3b792a, 0xaa4393dc];
/// The wardrobe re-dresses its copy when the selection moves: ours goes back on, at most once a second.
pub const TAKEOVER_REEQUIP_MS: u64 = 1_000;
/// More re-dresses than this for one item: the wardrobe keeps winning, the next item is tried.
pub const TAKEOVER_MAX_REEQUIP: u32 = 30;
/// The same for whole-outfit dressing, where each re-dress rebuilds and re-applies the copy's whole outfit (~0.5 s, the
/// whole look redrawn). Live logs 12-10/11 (villain-wear-probe.log, 6453 previews): 1262 previews lacked their item at
/// the first readback, re-dressing brought it back in 19 (1.5 %); 2915 re-dresses in all, some items re-dressed every
/// second for 20 s while hovered. Two tries, then the item is skipped (findings/DB-audit.md).
pub const TAKEOVER_MAX_REEQUIP_COLL: u32 = 2;

/// While the menu is open and the copy is dressed by whole outfits, the takeover also steps between scene ticks
/// (500 ms) at this interval: a pick is posted, and an applied look seen, up to 400 ms sooner. Live 12-10/11: the
/// takeover saw a look the script had applied 342 ms later (p50, 1240 applies) only because it stepped every 500 ms
/// (findings/DB-audit.md). Only whole-outfit mode: the piece-by-piece path counts some waits in ticks.
pub const TAKEOVER_FAST_MS: u64 = 33;
/// Piece-by-piece mode: how often a base piece the title keeps pushing off is put back within one preview.
pub const RESTORE_TRIES_PER_PREVIEW: u8 = 1;

/// Whether the takeover steps now between scene ticks (`TAKEOVER_FAST_MS`). `last`: when it last stepped.
pub fn takeover_fast_due(menu_open: bool, collection: bool, now: u64, last: u64) -> bool {
    menu_open && collection && now.saturating_sub(last) >= TAKEOVER_FAST_MS
}

/// A same-model ped near the player, as the scene watcher last saw it.
#[derive(Clone, Copy, Debug)]
pub struct Cand {
    pub ped: usize,
    pub dist_m: Option<f32>,
    /// Height difference to the player (m).
    pub dz_m: Option<f32>,
    pub draw: bool,
    /// When it first appeared it wore exactly the player's worn list (the wardrobe makes a copy of the player).
    pub born_copy: bool,
}

/// Same floor: the wardrobe copy stood at the player's height (Run B: 6.9 and 6.9); the pause page copy 4.4 m higher.
pub const TAKEOVER_MAX_DZ_M: f32 = 0.5;

/// The wardrobe's preview copy, or why there is none. `cands` = every same-model, non-player ped within the watcher's
/// 30 m. All must hold: exactly one such ped, drawn, within `TAKEOVER_RADIUS_M`, on the player's floor, and it appeared
/// wearing the player's exact worn list. Anything uncertain is a refusal: nothing is equipped.
/// When true (`card_capture_salon = on`), `stand_in_verdict` accepts a shop/salon-spawned twin ped (`born_copy = false`)
/// so card capture can dress and photograph the twin sitting in the nail salon chair under the title's salon camera.
pub static SALON_CAPTURE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn stand_in_verdict(cands: &[Cand]) -> Result<usize, &'static str> {
    let c = match cands {
        [] => return Err("no_copy"),
        [c] => c,
        _ => return Err("several_copies"),
    };
    if !c.draw {
        return Err("not_drawn");
    }
    match c.dist_m {
        Some(d) if d <= TAKEOVER_RADIUS_M => {}
        Some(_) => return Err("too_far"),
        None => return Err("position_unknown"),
    }
    match c.dz_m {
        Some(z) if z.abs() <= TAKEOVER_MAX_DZ_M => {}
        Some(_) => return Err("other_floor"),
        None => return Err("position_unknown"),
    }
    if !c.born_copy && !SALON_CAPTURE.load(std::sync::atomic::Ordering::Relaxed) {
        return Err("not_born_as_player_copy");
    }
    Ok(c.ped)
}

/// The two worn lists hold the same items (order ignored); an unreadable one never matches.
pub fn same_worn(a: &Option<Vec<u32>>, b: &Option<Vec<u32>>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => {
            let (mut a, mut b) = (a.clone(), b.clone());
            a.sort_unstable();
            b.sort_unstable();
            !a.is_empty() && a == b
        }
        _ => false,
    }
}

/// The stand-in as read just before a step.
#[derive(Clone, Debug)]
pub struct StandIn {
    pub ped: usize,
    pub ent: u32,
    pub mtype: u8,
    pub worn: Option<Vec<u32>>,
    /// The outfit the stand-in is dressed to as its base when first targeted, instead of what it wears then: the
    /// preview copy starts in its model's default clothes and is dressed to the player's worn list.
    pub base: Option<Vec<u32>>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum TPhase {
    Idle,
    Requesting { item: u32, since: u64 },
    Showing { item: u32, since: u64, equipped: u64, reequips: u32 },
    Stopped(&'static str),
}

impl TPhase {
    fn item(&self) -> Option<u32> {
        match self {
            TPhase::Requesting { item, .. } | TPhase::Showing { item, .. } => Some(*item),
            _ => None,
        }
    }
}

/// Dresses the wardrobe's stand-in with one item at a time. The caller points the title adapter at `StandIn::ped` before
/// each step; the machine refuses a stand-in that is the player.
pub struct Takeover {
    /// A hovered worn chip's piece, left off the shown base (`Op::PreviewOff`).
    preview_off: Option<u32>,
    items: Vec<u32>,
    idx: usize,
    cycle_ms: u64,
    resident_ms: u64,
    /// The stand-in being dressed: (ped, entity id). A recreated copy at the same pool slot has a new entity id.
    target: Option<(usize, u32)>,
    pub phase: TPhase,
    pub(crate) capture_due: bool,
    pub(crate) capture_skips: Vec<u32>,
    /// The item this machine put on, and on which stand-in. Kept while the stand-in is briefly out of sight, so a
    /// returning copy gets it taken off before the next item (equip is additive).
    worn_by_us: Option<(u32, (usize, u32))>,
    /// Consecutive NotReady answers in this phase: a short glitch is retried, not skipped.
    not_ready: u32,
    /// The menu's pick, when there is one: shown instead of the list, kept (no cycling) until the next pick.
    pinned: Option<u32>,
    pick_id: u32,
    pick_told: bool,
    asked: bool,
    epoch: u32,
    session_of: Option<(u64, usize, u32)>,
    seen: Vec<(u32, Seen)>,
    /// The stand-in's own outfit when it was first targeted. Equipping one of ours makes the title drop whatever held
    /// that slot (a hairstyle, a hat); once ours comes off, anything of this list that is missing is put back, so
    /// browsing never strips the copy (owner, 2026-12-10: hair colour on a copy whose hairstyle a pick had evicted).
    baseline: Vec<u32>,
    /// Baseline items the title refused (or would not keep) to put back: not retried for this copy.
    restore_failed: Vec<u32>,
    /// How often each baseline item was put back (an item two baseline items fight over is given up after 2).
    restore_tries: Vec<(u32, u8)>,
    /// What the stand-in wore when first targeted: its base instead when it refuses most of the asked base (run 06:
    /// the preview copy refused all 33 of the player's pieces, then every try-on taken off left its slot bare).
    own_worn: Vec<u32>,
    /// Refusals per base piece while it is put back: DirectEquipItem returns 0 while a piece is not ready or the title's
    /// equip queue is full (Kerosene looks.cpp), so a refused piece is asked again, a few per tick (run 07: all 39 of
    /// the player's pieces asked in one tick and each given up at its first refusal).
    restore_refused: Vec<(u32, u8)>,
    /// Takeover ticks a base piece has waited to be resident (asked for, not loaded yet).
    restore_loading: Vec<(u32, u8)>,
    /// Ticks left to dress a new copy as the player before any preview (0: dressed, or given up waiting).
    dressing: u16,
    /// The copy's own pieces that are not the player's, already asked off once (never asked twice).
    shed: Vec<u32>,
    /// Every item this machine put on this copy: only these are ever taken off again (never the copy's own).
    ours: Vec<u32>,
    /// Earlier and later baselines for Undo / Redo (kept outfits, newest last), each with its `base_vars` and `displaced`.
    undo: Vec<UndoEntry>,
    redo: Vec<UndoEntry>,
    /// Variants of base pieces that came with a kept outfit of the Outfits category (item, variant): they win over the
    /// player's own when the base is dressed or worn. Empty for the player's own outfit.
    base_vars: Vec<(u32, u32)>,
    /// A Keep / Combine that arrived before its item landed: (item, combine, ask).
    pending_keep: Option<(u32, bool, u32)>,
    /// What each kept piece pushed out of the base (item, the pieces it replaced, their variants): taking the item off
    /// puts them back (owner 12-13: "remove it and put back on the item it replaced"). Newest last, at most 64.
    displaced: Vec<DisplacedEntry>,
    /// The look key `displaced` belongs to (last non-zero `set_look_key`).
    displaced_key: u64,
    /// The outfit the copy had when it was first taken (the player's): what Reset goes back to.
    start: Vec<u32>,
    /// Whole-outfit dressing (findings/CL-collection-dressing.md): this stand-in is dressed by one outfit collection per
    /// look (base, or base with the preview in its slot), applied by the copy's script; false = piece by piece.
    coll: bool,
    /// The look posted to the script thread and not answered yet (one at a time).
    coll_job: Option<CollJob>,
    /// The last look the script thread applied to this stand-in (sorted, no repeats).
    coll_applied: Option<(Vec<u32>, Vec<(u32, u32)>)>,
    coll_seq: u32,
    /// Failed applies of the base look on this stand-in (COLL_BASE_FAILS: piece by piece from then on).
    coll_base_fails: u8,
    /// The base look went on: previews may follow.
    coll_dressed: bool,
    /// The script thread said whole-outfit dressing cannot work in this session (sticky).
    coll_off: Option<String>,
    /// Whole-outfit dressing fell back only because the copy's script went quiet (live r18e 07:19: 33 s without a tick
    /// after Reset): it comes back as soon as the script runs again (`takeover_coll_resumed`).
    coll_stalled: bool,
    /// After an apply: compare the stand-in's worn list with the look once (verification line, `takeover_coll_worn`):
    /// (when, the preview it showed with its preview number, the look).
    coll_check: Option<(u64, Option<(u32, u32)>, Vec<u32>)>,
    /// The dressed (item, variant) pairs the copy wears after the last applied look (`DressLink::dress_pairs`); None =
    /// not known (the next change goes whole-outfit). Single equips diff against it (`single_plan`).
    coll_pairs: Option<Vec<(u32, u32)>>,
    /// Single equips given up on this stand-in (a refused equip, run 10: copies refused every DirectEquipItem past ~56
    /// pieces): every change goes whole-outfit until another stand-in is taken.
    single_off: Option<String>,
    /// The next posted look goes whole-outfit, for this reason (Reset).
    whole_next: Option<&'static str>,
    /// Pieces a single change left for the title to swap (`SinglePlan::swap`): removed at the readback when still worn.
    single_swap: Vec<u32>,
    /// Pieces the last kind change (Random, None, Default) put on: they take their title slots from older base pieces
    /// at the next post (`slot_losers`), and the losers leave the base.
    newest_on: Vec<u32>,
    /// The pieces of the latest kind change, kept for the draw check of its look (`newest_on` is taken by the post).
    checked_new: Vec<u32>,
    /// The preview item one readback (taken `COLL_CHECK_MS` after the apply) lacked: a miss counts only when the next
    /// readback lacks it too (run 12: the worn list lacked good items while the look was still being applied).
    miss_pending: Option<(u32, u32)>,
    /// The catalog's category of an item (catalog-kerosene.tsv / catalog-menyoo.tsv, tattoo areas applied); set by the
    /// DLL (`set_catalog`). None in the tests that use the title's numeric slots only.
    catalog: Option<CategoryFn>,
    /// Categories the dress link answered (the title's slot as "slot:<hex>"), for Keep, which has no dress link.
    slot_seen: Vec<(u32, String)>,
    /// Bumped per new preview (a pick or cycle item asked from Idle); a re-equip of the same preview keeps it.
    preview_no: u32,
    /// The preview (item, `preview_no`) whose one colour re-apply was done (cac_core::fur::colour_reapply_due).
    colour_redone: Option<(u32, u32)>,
    /// A look just put on: (due ms, preview item or None for the base look, preview number). Once it has stood still
    /// this long it is dressed whole once more, so the title also applies its colour (findings/DK-black-materials.md:
    /// a piece equipped alone goes on jet black about 1 in 100 times, on its base map without its colour composite;
    /// whole outfits do too, less often, and a second apply with everything loaded draws them right).
    recolour: Option<(u64, Option<u32>, u32)>,
    /// Last `grillz_logic::tint_revision()` applied to the ped, plus timestamp to throttle live wheel drags.
    last_grillz_rev: u64,
    last_grillz_reapply_ms: u64,
    /// Applied previews whose item was missing from the worn list afterwards: (item, preview number of the last miss,
    /// misses in separate previews).
    misses: Vec<(u64, u32, u8)>,
    /// Items missing after two separate previews, not handed to the caller yet (`take_dropped`).
    dropped_new: Vec<(u32, u8)>,
    dropped_all: Vec<u64>,
    /// Fur picks the title did not show on a body (never dropped, only marked: `take_unshown`).
    unshown_new: Vec<(u32, u8)>,
    /// The per-character look book (owner 12-11, the Jason / Lucia edit swap: "edit both of them at once"): the key the
    /// caller says the next stand-in edits (`set_look_key`; 0 = none), the key the current target was taken under, and
    /// each key's base look, Reset start, Undo / Redo history and kept-outfit variants.
    look_key: u64,
    target_key: u64,
    book: Vec<(u64, LookState)>,
    /// The wear style of the current pick (findings/CS-wear-styles.md): (item, variant) from the menu's style row; None
    /// = the item's own (a kept style, the player's, else the default).
    pick_style: Option<(u32, u32)>,
    /// Hair items that have the hidden hat variant (`villain-wear-styles.tsv`; `set_hat_hair`). None = no table.
    hat_hair: Option<HatHairFn>,
    /// The card capture's next item whose look was last handed to the dress link to load ahead (`TAKEOVER_PREFETCH`).
    prefetched: Option<u32>,
    shown: Modes,
    /// A `rebase` is waiting for pswap to dress the player: the step clock at the first step since (None
    /// until then). The copy is left alone while it is set.
    rebase_wait: Option<Option<u64>>,
    /// `pswap::wears::dress_pending`, injectable for tests.
    pending_fn: fn() -> bool,
    /// `pswap::INSTALLED`, injectable for tests.
    installed_fn: fn() -> bool,
    /// The parlor copy (owner 12-11, option A: Mandy shows Lucia's tattoos), as the DLL found it (`set_parlor`).
    parlor: Option<ParlorStand>,
    /// The current target is the parlor copy: its looks are Mandy's clean look plus Lucia's tattoos and the preview,
    /// while Keep, Undo, Redo, Reset and Wear stay on Lucia's look book (`baseline` is Lucia's throughout).
    parlor_target: bool,
    /// Why the parlor copy cannot be dressed (no look book page, no whole-outfit dressing): the DLL goes back to the
    /// clean Lucia copy and reports it. Cleared for a new parlor copy.
    parlor_refused: Option<String>,
    /// A tattoo's place word (`set_place`).
    place: Option<PlaceFn>,
}

/// The parlor copy as the takeover sees it (`Takeover::set_parlor`): which stand-in it is, its clean own look
/// (`parlor_logic::own_base`: Mandy without her tattoos, clothes, hair and underwear, in her bikini look's swimwear,
/// else the parlor's up-do and underwear), her own tattoos (checked against the worn list after every apply), the
/// variants of the bikini pieces and which of them cover the chest (`top`), the hips (`bottom`) or both (`one`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParlorStand {
    pub ped: usize,
    pub ent: u32,
    pub base: Vec<u32>,
    pub own_tattoos: Vec<u32>,
    pub vars: Vec<(u32, u32)>,
    pub top: Vec<u32>,
    pub bottom: Vec<u32>,
    pub one: Vec<u32>,
}

/// A tattoo's place word (core tattoo_places source, e.g. "tattoochestlt"), for the bikini piece over it.
pub type PlaceFn = Box<dyn Fn(u32) -> Option<&'static str> + Send>;

/// The card capture's next item (0 = none): while the current pick shows, its look is built and loaded ahead on the
/// copy's script (`DressLink::prefetch`), so the next card's dressing skips the build and the load. Modmee thumbs.inc
/// "prefetch: each copy already has its next piece asked of the title while the current one is photographed" (KLVS,
/// Z-ROX, GPL-3.0-or-later). Written by the UI thread (card_capture), read by the takeover.
pub static TAKEOVER_PREFETCH: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Whether a hair item has the hidden hat variant (`Takeover::set_hat_hair`).
pub type HatHairFn = Box<dyn Fn(u32) -> bool + Send>;

/// One displaced-pieces entry: (kept item, pieces it replaced, their variants).
pub type DisplacedEntry = (u32, Vec<u32>, Vec<(u32, u32)>);

/// One Undo/Redo history snapshot: `(baseline, base_vars, displaced)`.
pub type UndoEntry = (Vec<u32>, Vec<(u32, u32)>, Vec<DisplacedEntry>);

/// One character's look in the look book (`Takeover::set_look_key`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LookState {
    pub baseline: Vec<u32>,
    pub start: Vec<u32>,
    pub undo: Vec<UndoEntry>,
    pub redo: Vec<UndoEntry>,
    pub base_vars: Vec<(u32, u32)>,
    pub displaced: Vec<DisplacedEntry>,
}

/// A catalog category lookup (`Takeover::set_catalog`).
pub type CategoryFn = Box<dyn Fn(u32) -> Option<String> + Send>;

/// Separate previews an item must be missing from the worn list after its apply before it is called dropped.
pub const DROPPED_AFTER: u8 = 2;

/// One posted look.
#[derive(Clone, Debug, PartialEq)]
struct CollJob {
    seq: u32,
    /// The preview it shows; None = the base look.
    item: Option<u32>,
    look: Vec<u32>,
    /// The variants posted with it (styles, hat hair, outfits' own).
    vars: Vec<(u32, u32)>,
    since: u64,
    /// Some: dressed here on the frame thread piece by piece (`single_plan`), never posted to the copy's script.
    single: Option<SingleWork>,
    /// The colour re-dress itself (`Takeover::recolour`): it schedules no other.
    redress: bool,
}

/// How `Takeover::coll_post` is asked to dress a look.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Post {
    /// A change: piece by piece when it can be (`Takeover::dress_mode`).
    Change,
    /// The preview again (the title dropped it): piece by piece re-equips it even though the look is unchanged.
    Again,
    /// One whole outfit, for this reason.
    Whole(&'static str),
}

/// A change dressed piece by piece: what goes on and comes off, and the copy's dressed pairs once it is done.
#[derive(Clone, Debug, PartialEq)]
struct SingleWork {
    plan: SinglePlan,
    /// The whole look's dressed pairs (variants, twins, colourways): what the copy wears after this change.
    pairs: Vec<(u32, u32)>,
    /// The added pieces' assets were asked for.
    requested: bool,
}

/// `preview_dress_single` (config, default on): a change after the first whole-outfit dress puts on / takes off only
/// the pieces that differ (owner 12-12).
pub static SINGLE_DRESS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
/// More pieces than this to put on, or to take off, in one change: one whole outfit is faster and safer.
pub const SINGLE_MAX_ADD: usize = 8;
pub const SINGLE_MAX_REMOVE: usize = 12;
/// The added pieces' assets not loaded in this long: the change goes whole-outfit instead.
pub const SINGLE_LOAD_MS: u64 = 4_000;

/// What one change does to the copy, piece by piece (`single_plan`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SinglePlan {
    /// (item, variant) to equip, in look order: new items, items whose variant changed, a forced re-equip.
    pub add: Vec<(u32, u32)>,
    /// Items worn before that the new look lacks and no added piece takes the slot of: removed.
    pub remove: Vec<u32>,
    /// Items worn before that the new look lacks, in the slot of an added piece: the title swaps them itself (checked
    /// at the readback, removed then when still worn: a hair colour adds a component, findings/B-appearance #14).
    pub swap: Vec<u32>,
}

/// The piece-by-piece difference between the dressed pairs `prev` (what the copy wears) and `next` (the new look's
/// dressed pairs). `force`: items of `next` equipped again even when unchanged (a preview the title dropped). `slot_of`:
/// an item's game slot (def +0x54), None when unknown (then a lacking item is removed). Err(reason) when the change is
/// too large for single equips (whole outfit instead). Pure.
pub fn single_plan(prev: &[(u32, u32)], next: &[(u32, u32)], force: &[u32], slot_of: &mut dyn FnMut(u32) -> Option<u32>) -> Result<SinglePlan, &'static str> {
    let mut plan = SinglePlan::default();
    for &(i, v) in next {
        if (!prev.contains(&(i, v)) || force.contains(&i)) && !plan.add.iter().any(|a| a.0 == i) {
            plan.add.push((i, v));
        }
    }
    if plan.add.len() > SINGLE_MAX_ADD {
        return Err("large_change_add");
    }
    let add_slots: Vec<u32> = plan.add.iter().filter_map(|a| slot_of(a.0)).collect();
    for &(i, _) in prev {
        if next.iter().any(|n| n.0 == i) || plan.remove.contains(&i) || plan.swap.contains(&i) {
            continue;
        }
        match slot_of(i) {
            Some(sl) if add_slots.contains(&sl) => plan.swap.push(i),
            _ => plan.remove.push(i),
        }
    }
    if plan.remove.len() > SINGLE_MAX_REMOVE {
        return Err("large_change_remove");
    }
    Ok(plan)
}

/// The piece for a dressed pair: the default variant as 0 (BuildItemKey's own default, the per-piece path's piece).
fn pair_piece((item, var): (u32, u32)) -> Piece {
    Piece { item, pack: if var == DEFAULT_PACK { 0 } else { var } }
}

// ------------------------------------------------------------------ whole-outfit dressing (findings/CL)

/// Most (item, variant) pairs one outfit collection holds: COMMIT 0x27743B0 refuses more than 0xFF (findings/BU 4.4).
pub const COLL_MAX_ITEMS: usize = 255;
/// A posted look with no answer from the copy's script in this long: the script thread is not dressing it (fallback).
pub const COLL_ANSWER_MS: u64 = 20_000;
/// Failed applies of the base look before the stand-in is dressed piece by piece instead.
pub const COLL_BASE_FAILS: u8 = 2;
/// The worn list is compared with an applied look this long after the apply (the title's dress job runs later).
pub const COLL_CHECK_MS: u64 = 1_000;
/// How long a look stands still before it is dressed whole once more for its colour (`recolour`).
const RECOLOUR_MS: u64 = 1_500;

/// The script thread's answer to a posted look.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DressAnswer {
    /// Not answered yet (being built, loading, or the copy's script has not run since).
    Pending,
    /// The collection went on the copy in one APPLY: `asked` pairs, `refused` of them turned away by INSERT.
    Applied { asked: u32, refused: u32 },
    /// This look did not go on (not loaded in time, APPLY returned false, every pair refused); the next one may.
    Failed(String),
    /// Whole-outfit dressing cannot work here (VISE absent, a collection native refused, a routine not this build's).
    Unavailable(String),
}

/// The takeover's way to the script thread (`coll_dress.rs` in the DLL, a mock in the tests).
pub trait DressLink {
    /// Ok: this stand-in can be dressed whole-outfit (it is the preview copy and the natives are there).
    fn ready(&mut self, ped: usize) -> Result<(), String>;
    /// Asks for `look` (item ids; the script thread adds the variants) on `ped`; replaces an unanswered older post.
    fn post(&mut self, seq: u32, ped: usize, look: &[u32]);
    /// As `post`, with variants for some of the look's items (outfits of the Outfits category); a link that cannot
    /// carry them posts the items only (each then takes the player's variant or the default).
    fn post_vars(&mut self, seq: u32, ped: usize, look: &[u32], _vars: &[(u32, u32)]) {
        self.post(seq, ped, look)
    }
    fn poll(&mut self, seq: u32) -> DressAnswer;
    /// The copy's script is running now (it answers posts). A link that cannot tell says yes.
    fn alive(&mut self) -> bool {
        true
    }
    /// Builds and loads `look` ahead without applying it; a later `post` of the same look uses it. A link that cannot
    /// does nothing (the default).
    fn prefetch(&mut self, _ped: usize, _look: &[u32], _vars: &[(u32, u32)]) {}
    /// The item's category (its slot): the worn list's def+0x54, else the item record's +0x54. None = not known.
    fn category(&mut self, mtype: u8, item: u32) -> Option<u32>;
    /// The (item, variant) pairs the copy's script would dress `look` with (the player's variants, fur defaults, live
    /// twins and colourways), for single equips (`single_plan`). None: not known (the change goes whole-outfit).
    fn dress_pairs(&mut self, _look: &[u32], _vars: &[(u32, u32)]) -> Option<Vec<(u32, u32)>> {
        None
    }
}

/// Catalog categories whose items stack: a preview or keep of one never replaces another of the same category
/// (several tattoos, earrings, rings, bracelets, chains, makeup layers, nails worn at once). "Other" and
/// "Other (grooming)" are mixed bags (INFERRED: no conflict known). Watches are single (one wrist piece).
/// "People's Pieces" stack too (12-13): one previewed piece of a character's own must not take every other body piece
/// of that character off (they share the category, not a slot).
pub const STACKING_CATEGORIES: [&str; 9] = [
    "Tattoos",
    "Piercings & Earrings",
    "Rings",
    "Bracelets",
    "Necklaces & Chains",
    "Makeup",
    "Other",
    "Other (grooming)",
    PEOPLES_PIECES,
];

/// A tattoo category: "Tattoos" or a placed "<Area> Tattoos" (core `Catalog::set_tattoo_zones`).
pub fn is_tattoo_category(cat: &str) -> bool {
    cat == "Tattoos" || cat.ends_with(" Tattoos")
}

/// What a category replaces: the slot group key, or None when the category stacks (`STACKING_CATEGORIES`, every
/// tattoo area). Head group: Masks, Hats & Caps, Helmets and Glasses replace one another (owner run 12: a kept mask
/// made the kept hat drop; masks would not show over hats).
/// Every other category replaces its own category (a second T-shirt, pants, shoes or hairstyle stayed drawn beside the
/// player's in run 11).
pub fn slot_group(cat: &str) -> Option<&str> {
    if is_tattoo_category(cat) || STACKING_CATEGORIES.contains(&cat) {
        return None;
    }
    Some(match cat {
        "Masks" | "Hats & Caps" | "Helmets" | "Glasses" => "head:gear",
        "Brows" | "Eyebrows" => "face:brows",
        "Nails" | "Fingernails" => "nails:finger",
        "Toenails" => "nails:toe",
        // tails are one place, shared by the animal suits that have their own tail (owner 12-11: "two tails")
        c => cac_core::catalog::shared_place(c),
    })
}

/// Torso, back and arm cover: stripped from the look while a tattoo of those areas, a bra or a bikini top is previewed.
pub const TATTOO_STRIP_TOP: [&str; 12] = [
    "T-Shirts & Tops",
    "Shirts",
    "Hoodies",
    "Sweatshirts",
    "Jackets & Coats",
    "Vests & Gilets",
    "Body Armor",
    "Dresses & Jumpsuits",
    "Coveralls & Unitards",
    "Outfits & Uniforms", "Animal Suits",
    "Bodysuits & Swimsuits",
];
/// Mandy's bikini set + Bun & Asymmetrical Side Fringe (owner 12-13: Tattoos tab and Parlor capture look).
pub const PARLOR_BRA: u32 = 0x191c_995c;
/// Tied-up hairstyle for parlor mode (Bun & Asymmetrical Side Fringe, keeps neck and upper back clear).
pub const PARLOR_UPDO: u32 = 0x07f3_877b;
/// Parlor mode (owner 12-11: "the change should just happen while in the tattoo tab, not once per draw"): while the
/// Tattoos tab is open, or the card capture works through its tattoo block, every look shown on the copy (its base and
/// each tattoo preview) is the parlor's: down to underwear (`TATTOO_STRIP_ALL`) and, for a woman, the parlor's bra
/// when she wears none and the up-do in place of her hairstyle. Set by the overlay (tab) and the card capture; the
/// takeover re-shows the current look once when it changes. The base (Keep, Undo, Wear) is never changed by it.
pub static PARLOR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The overlay's half of `PARLOR` (the Tattoos tab open) and the card capture's (its tattoo block).
pub static PARLOR_TAB: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static PARLOR_CAPTURE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// True while card capture frames ears, neck, or upper back: swaps loose female hair to `PARLOR_UPDO` (keeping
/// custom hair tint) on both the base shot and each earring/tattoo shot so hair never hides the item (owner 12-14).
pub static CAPTURE_UPDO: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn capture_updo_on() -> bool {
    CAPTURE_UPDO.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn parlor_on() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    PARLOR.load(Relaxed) || PARLOR_TAB.load(Relaxed) || PARLOR_CAPTURE.load(Relaxed)
}

/// External add-on tab strip mode: while an add-on tab is open, strip categories requested by the add-on
/// from the shown look without changing `base`, so clothes redraw on top when leaving the tab.
pub static ADDON_TAB: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// True while the Hair, Eyes, or Face tab is open: temporarily hides worn masks on the preview copy without altering base.
pub static MASK_HIDE_TAB: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set by `dll/src/mat_override.rs` when a map-19 per-part RGB write lands: triggers a preview re-dress so the new
/// mask colours appear live immediately.
pub static MAT_OVERRIDE_DIRTY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn addon_tab_on() -> bool {
    ADDON_TAB.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn mask_hide_tab_on() -> bool {
    MASK_HIDE_TAB.load(std::sync::atomic::Ordering::Relaxed)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Modes {
    parlor: bool,
    addon_tab: bool,
    mask_hide_tab: bool,
    capture_updo: bool,
}

impl Modes {
    fn now() -> Modes {
        Modes { parlor: parlor_on(), addon_tab: addon_tab_on(), mask_hide_tab: mask_hide_tab_on(), capture_updo: capture_updo_on() }
    }
}

/// Temporarily hides worn masks (category `"Masks"` or mask slot `7505ef42`) while on Hair, Eyes, or Face tabs.
pub fn mask_hide_look(c: &mut Composed, cat: &mut dyn FnMut(u32) -> Option<String>) {
    let mut keep = Vec::with_capacity(c.look.len());
    for &i in &c.look {
        let is_mask = cat(i).is_some_and(|k| k == "Masks" || k.contains("7505ef42"));
        if is_mask {
            c.stripped.push(i);
        } else {
            keep.push(i);
        }
    }
    c.look = keep;
    c.stripped.sort_unstable();
    c.stripped.dedup();
}

/// A shown look while an external add-on tab is open: categories the add-on marks for stripping come off into
/// `stripped` (plus any hidden IDs registered by the add-on). `base` is untouched, so leaving the tab redraws clothes.
pub fn addon_tab_look(c: &mut Composed, cat: &mut dyn FnMut(u32) -> Option<String>) {
    let hidden = cac_core::addon::hidden_strip_ids();
    let mut keep = Vec::with_capacity(c.look.len());
    for &i in &c.look {
        let strip_it = hidden.contains(&i)
            || cat(i).is_some_and(|k| cac_core::addon::tab_strip_cat(&k));
        if strip_it {
            c.stripped.push(i);
        } else {
            keep.push(i);
        }
    }
    keep.sort_unstable();
    keep.dedup();
    c.look = keep;
    c.stripped.sort_unstable();
    c.stripped.dedup();
}

/// A shown look in parlor mode: the pieces of `TATTOO_STRIP_ALL` off (into `stripped`); for a woman (`female`) the
/// parlor's bra when no bra or bikini top is on, and `PARLOR_UPDO` in place of her hairstyles. Sorted, no repeats.
/// `clear_tattoos` (the capture's tattoo block, owner 12-11: "remove all tattoos from the model first"): every tattoo
/// item but `preview` comes off too, so a card shows only its own tattoo.
pub fn parlor_look(c: &mut Composed, female: bool, clear_tattoos: bool, preview: Option<u32>, cat: &mut dyn FnMut(u32) -> Option<String>) {
    let mut keep = Vec::with_capacity(c.look.len());
    let mut hair = false;
    let mut has_top = false;
    let mut has_bottom = false;
    for &i in &c.look {
        let k = cat(i);
        let kc = k.as_deref().unwrap_or("");
        let strip_under = female && matches!(kc, "Underwear" | "Bras & Bikini Tops") && i != PARLOR_BRA && i != PARLOR_BRIEF_F;
        if TATTOO_STRIP_ALL.contains(&kc) || strip_under || (female && kc == "Hairstyles" && i != PARLOR_UPDO) || (clear_tattoos && is_tattoo_category(kc) && Some(i) != preview) {
            hair |= kc == "Hairstyles";
            c.stripped.push(i);
        } else {
            has_top |= i == PARLOR_BRA;
            has_bottom |= i == PARLOR_BRIEF_F;
            keep.push(i);
        }
    }
    if female {
        if !has_top {
            keep.push(PARLOR_BRA);
        }
        if !has_bottom {
            keep.push(PARLOR_BRIEF_F);
        }
        if hair || !keep.contains(&PARLOR_UPDO) {
            keep.push(PARLOR_UPDO);
        }
    }
    keep.sort_unstable();
    keep.dedup();
    c.look = keep;
    c.stripped.sort_unstable();
    c.stripped.dedup();
}

/// The catalog category a strip gives a piece the catalog does not know (or knows only as "People's Pieces"), by its
/// worn slot (item def +0x54,
/// Menyoo wardrobe cat_hash): head gear, face and hand pieces (run 38, 12-11: "it also isn't removing mask").
/// A piece's category for a strip: the catalog's, but a piece the catalog does not know or knows only as one of
/// "People's Pieces" goes by its worn slot (`worn_slot_category`, asked of the dress link once, then remembered in
/// `seen`); a slot with no clothing category keeps the catalog's.
fn strip_category(i: u32, catalog: Option<&CategoryFn>, seen: &mut Vec<(u32, String)>, slot_seen: &[(u32, String)], mtype: u8, dress: &mut dyn DressLink) -> Option<String> {
    let cat = catalog.and_then(|f| f(i));
    if cat.as_deref().is_some_and(|c| c != PEOPLES_PIECES) {
        return cat;
    }
    let known = seen.iter().chain(slot_seen.iter()).find(|(x, _)| *x == i).map(|(_, c)| c.clone());
    let slot = known.or_else(|| {
        let c = format!("slot:{:x}", dress.category(mtype, i)?);
        seen.push((i, c.clone()));
        Some(c)
    });
    slot.and_then(|c| c.strip_prefix("slot:").and_then(|h| u32::from_str_radix(h, 16).ok())).and_then(worn_slot_category).map(str::to_string).or(cat)
}

pub const PEOPLES_PIECES: &str = "People's Pieces";

/// The stand-in's worn (item, slot) pairs, set by the live side each takeover tick (`set_copy_slots`).
pub static COPY_SLOTS: std::sync::Mutex<Vec<(u32, u32)>> = std::sync::Mutex::new(Vec::new());

pub fn set_copy_slots(pairs: Vec<(u32, u32)>) {
    if let Ok(mut g) = COPY_SLOTS.try_lock() {
        *g = pairs;
    }
}

/// Eye slots kept in Saved Looks (excluded from `MODEL_ANATOMY_SLOTS` so saved looks can carry eye pieces).
pub const EYE_SLOTS: [u32; 3] = [0xEA24_B45E, 0x87BB_F6B1, 0x53A7_715F];

/// Character-model anatomy slots that belong to the ped model itself, NOT to a Saved Look
/// (all of `ESSENTIAL_ANATOMY_SLOTS` except `EYE_SLOTS` and brows `0x7C50_AD43`).
pub const MODEL_ANATOMY_SLOTS: [u32; 32] = [
    // basetops / basebottoms (+alt, proxy)
    0x3459_6CE1, 0x4E34_7DC1, 0xB094_E700, 0x6EDE_472E, 0x05DC_C7A8, 0x121D_2B2B,
    // bodyuppers / bodylowers (+alt, proxy)
    0x3817_131D, 0x4492_5BFD, 0xCFDF_F07D, 0x4B89_4C48, 0x71D8_70AD, 0xA684_DF51,
    // fullbody
    0xAC82_AD6B, 0x20AA_FA4D, 0x5E03_C64B,
    // heads
    0x378A_D10C, 0xC43C_D230, 0x6132_6BC9,
    // teeth
    0x96ED_AE5C, 0x5CA2_11D2, 0xC348_277E,
    // eyelashes
    0xDE72_533B, 0x9FA9_B61D, 0xDD78_6BF7,
    // eyecaps
    0xF87B_A513, 0xEE60_2204, 0x123A_A1AB,
    // fingernails
    0xB7F3_ECA1, 0xC97C_0C01, 0x2F85_56CD,
    // skintone, fitness
    0x2B7F_9BC8, cac_body_pure::fitness::FITNESS_SLOT,
];

/// Returns `true` if `item`'s known engine slot (`COPY_SLOTS` or `people_slots::learned_slot`)
/// is a character-model anatomy slot (`MODEL_ANATOMY_SLOTS`).
pub fn is_model_anatomy_piece(item: u32) -> bool {
    worn_slot(item).is_some_and(|s| MODEL_ANATOMY_SLOTS.contains(&s))
}

fn worn_slot(item: u32) -> Option<u32> {
    COPY_SLOTS.try_lock().ok().and_then(|g| g.iter().find(|p| p.0 == item).map(|p| p.1)).or_else(|| crate::people_slots::learned_slot(item))
}

/// Owner 12-13 (hair did not go on Mandy; her bikini changed for a tattoo): a piece no catalog or body table knows
/// gets the catalog category of the slot it is worn in (the stand-in's worn list, else a slot learned from people).
pub fn worn_piece_category(item: u32) -> Option<String> {
    worn_slot_category(worn_slot(item)?).map(str::to_string)
}

pub fn worn_slot_category(slot: u32) -> Option<&'static str> {
    Some(match slot {
        // Headwear (primary + alt + proxy, Kerosene metaped.cpp)
        0x9925_c067 | 0x1d79_b81c | 0xf9c3_eb12
        | 0xb8f8_d0ae | 0x2406_af37 | 0x5519_b61a
        | 0x8325_8230 | 0x515c_25f5 | 0xd252_b18f
        | 0xcdd4_aeb5 | 0x1b59_d99e | 0x589a_d0ae => "Hats & Caps",
        0x119f_1244 | 0xfc12_c26e | 0x6aa9_8185 => "Helmets",
        // Accessories (primary + alt + proxy)
        0x7505_ef42 | 0xad29_236e | 0xd06b_d5b2 => "Masks",
        0xd49a_5421 | 0xbe05_4c73 | 0x1c1d_d8ce
        | 0x7a4c_dfc3 | 0xbd36_ae49 | 0x3599_a872 => "Glasses",
        0xeabe_0032 | 0xbf41_715d | 0x8947_a41c => "Gloves",
        0xbcc9_a791 | 0xc721_c2ab | 0x2997_2bf5 => "Headphones & Earbuds",
        0x284f_1925 | 0xc978_9984 | 0x3576_38ea
        | 0x5fc2_9285 | 0xfe75_e818 | 0xe552_53e8 => "Necklaces & Chains",
        0x7939_aa29 | 0x804b_c50d | 0x7b43_4c9a => "Rings",
        0xe42f_a6f7 | 0xa268_acaa | 0x0ca8_9e78 => "Bracelets",
        0x7fe8_4e9e | 0xfa35_111f | 0x5b72_184a => "Watches",
        0x1b2a_e76c | 0x0f33_4493 | 0x4835_f342
        | 0x8ac8_0303 | 0xb37e_0058 => "Piercings & Earrings",
        0x9ee0_c21a | 0xa0d2_7180 | 0x874e_227f | 0x1c25_fcff
        | 0x8d15_0d40 | 0xb699_a081 | 0x5fa9_3914
        | 0xb57e_3aa1 | 0x9b20_585a | 0x6a35_25f3
        | 0xbc87_a0f7 | 0xf8f6_ea7d | 0xb6aa_477f
        | 0x1ed4_d745 | 0x7506_0bed | 0x9899_d996
        | 0x9bd3_32fb | 0x2bef_17a5 | 0x3efb_f17a
        | 0xe193_801e | 0xf6c2_9cf8 | 0x423d_8367
        | 0xeca1_a362 | 0x95c3_92b3 | 0x813b_3d06
        | 0x8fbe_d3b0 => "Bags",
        // Clothing (primary + alt + proxy; story/NPC outfits often use alt* / proxy* slots)
        0x1b3e_549c | 0xd0c4_e8d3 | 0xc4f2_5eb5 => "Shirts",
        0x3f50_f104 | 0xcdc8_e407 | 0xc188_15d6
        | 0xb717_4333 | 0x2530_336d | 0x1d36_a415 => "T-Shirts & Tops",
        0x690f_fee0 | 0x2caa_4535 | 0x332e_92d8 => "Sweatshirts",
        0x70d4_be6a | 0x0818_a780 | 0x7c3c_43e7 => "Hoodies",
        0xb82d_0dba | 0xad66_4d61 | 0x53d3_02d9
        | 0xe06d_30ce | 0xece2_d351 | 0x9deb_fcc2 => "Jackets & Coats",
        0x485e_e834 | 0x52b1_6a2e | 0x995b_4f19
        | 0xac64_1c9a | 0x69be_105f | 0x58fe_d40c => "Vests & Gilets",
        0xe067_789f | 0xf6da_9db6 | 0x9864_7411 => "Dresses & Jumpsuits",
        0x1d4c_528a | 0xc9a2_3663 | 0xaed5_6539 => "Pants",
        0x9173_11a8 | 0x49c1_2ce0 | 0xf5d2_08e9 => "Shorts",
        0xa0e3_ab7f | 0xdab8_7ace | 0xfc36_4cf7 => "Skirts",
        0xf408_b0aa | 0x69aa_3651 | 0xeb06_8982 | 0x4217_f5c3 => "Leggings",
        0x777e_c6ef | 0x2393_dfc8 | 0xabde_f141
        | 0xd7c6_badd | 0xc694_e875 | 0xf861_e7ca => "Shoes",
        0x7b42_0f92 | 0x0f8c_1911 | 0x6034_e61e => "Socks",
        0xa997_270c | 0x0502_8601 | 0xf8b7_60f6 => "Bras & Bikini Tops",
        0x768b_c00a | 0x3e3e_663e | 0xc78a_7e1b
        | 0xb26e_035d | 0x156c_4292 | 0x8be5_b104 => "Underwear",
        0x1fa3_2872 | 0x12e1_16b2 | 0xdbf7_78a1 | 0xf6d4_976d => "Bodysuits & Swimsuits",
        0xf8bb_65be | 0xd619_25ee | 0x67c0_9ec8
        | 0x2385_8dce | 0xdf42_ddf8 | 0x1280_5080
        | 0x8e88_bcde | 0xf310_23b4 | 0xd881_4344 => "Body Armor",
        0x596d_bab8 | 0x37ae_0be7
        | 0x76f0_e272 | 0x35c9_7fe3 | 0x1d59_e7c9
        | 0xbf71_8b3a | 0xd2f5_5047 | 0x398a_31b5
        | 0x877a_2cf7 | 0x8133_2d8c | 0x507c_807d => "Outfits & Uniforms",
        // Non-clothing (never become removable chips via worn_piece_label)
        0x864b_03ae | 0x7c36_89dc | 0xdcee_8c18 => "Hairstyles",
        0x83bc_550a => "Hair Color",
        0x44d2_709f | 0x1a19_ee85 | 0x129c_4311 => "Facial Hair",
        _ if crate::parlor_logic::is_tattoo_slot(slot) => "Tattoos",
        _ => return None,
    })
}

/// A general name for a worn piece no catalog names (owner 12-13: "Item 03FF7..." chips; "describe them generally"),
/// from the slot its worn list gives it: "Top", "Shoes", "Skin detail". `whose` (the story character whose look it
/// came with) is added as "Mandy's top". Not a clothing slot (hair, head, body, skin): empty, no chip.
pub fn worn_piece_label(slot: u32, whose: Option<&str>) -> String {
    let what = match worn_slot_category(slot) {
        Some("Masks") => "mask",
        Some("Hats & Caps") => "hat",
        Some("Helmets") => "helmet",
        Some("Glasses") => "glasses",
        Some("Gloves") => "gloves",
        Some("Headphones & Earbuds") => "headphones",
        Some("Necklaces & Chains") => "necklace",
        Some("Rings") => "ring",
        Some("Bracelets") => "bracelet",
        Some("Watches") => "watch",
        Some("Piercings & Earrings") => "piercing",
        Some("Bags") => "bag",
        Some("Shirts") => "shirt",
        Some("T-Shirts & Tops") => "top",
        Some("Sweatshirts") => "sweatshirt",
        Some("Hoodies") => "hoodie",
        Some("Jackets & Coats") => "jacket",
        Some("Vests & Gilets") => "vest",
        Some("Dresses & Jumpsuits") => "dress",
        Some("Pants") => "pants",
        Some("Shorts") => "shorts",
        Some("Skirts") => "skirt",
        Some("Leggings") => "leggings",
        Some("Shoes") => "shoes",
        Some("Socks") => "socks",
        Some("Bras & Bikini Tops") => "bikini top",
        Some("Underwear") => "underwear or swimwear",
        Some("Bodysuits & Swimsuits") => "swimsuit",
        Some("Body Armor") => "armor",
        Some("Outfits & Uniforms") => "outfit piece",
        // owner 12-13: hair, head, body and skin pieces are no clothing: no chip (taking one off stripped Mandy's look)
        _ => return String::new(),
    };
    match whose {
        Some(w) if !w.is_empty() => format!("{w}'s {what}"),
        _ => {
            let mut c = what.chars();
            c.next().map_or_else(String::new, |f| f.to_uppercase().chain(c).collect())
        }
    }
}

/// Names for the uncatalogued pieces of a worn list (`worn_piece_label`); a second piece of the same kind is
/// numbered ("Mandy's top 2"). `named` says which items a catalog already names (left out).
pub fn worn_piece_labels(worn: &[(u32, u32)], whose: Option<&str>, named: &dyn Fn(u32) -> bool) -> Vec<(u32, String, String)> {
    let mut out: Vec<(u32, String, String)> = Vec::new();
    for &(item, slot) in worn {
        if item == 0 || named(item) || out.iter().any(|(i, _, _)| *i == item) {
            continue;
        }
        let base = worn_piece_label(slot, whose);
        if base.is_empty() {
            continue;
        }
        let n = out.iter().filter(|(_, l, _)| *l == base || l.strip_prefix(base.as_str()).is_some_and(|r| r.starts_with(' ') && r[1..].parse::<u32>().is_ok())).count();
        let category = worn_slot_category(slot).unwrap_or_default().to_string();
        out.push((item, if n == 0 { base } else { format!("{base} {}", n + 1) }, category));
    }
    out
}

/// The neutral briefs that go on when a strip leaves the groin bare (owner 12-11: "never a bare torso or groin in a
/// card"): Menyoo "Black Briefs Underwear #01" (F) and "Black Boxers Underwear #01" (M). Look UNVERIFIED in the title.
/// Mandy's bikini bottom piece (`0x662d_9bf7`), paired with `PARLOR_BRA` (`0x191c_995c`).
pub const PARLOR_BRIEF_F: u32 = 0x662d_9bf7;
pub const PARLOR_BRIEF_M: u32 = 0x4f17_7835;
/// Low-hash main-table female fallback underwear (`0x008ef27d` Black Patterned Bra #01, `0x04f10343` Swimwear
/// Underwear #01): both hashes are strictly below every `Animal Suits` item (`>= 0x1a63cd8e`), so the fursuit
/// wins when it equips while these keep Lucia covered if the fursuit fails or is still streaming.
pub const FUR_FALLBACK_BRA_F: u32 = 0x008e_f27d;
pub const FUR_FALLBACK_BRIEF_F: u32 = 0x04f1_0343;
/// What covers the groin / a woman's chest (a strip that leaves one of them bare puts the parlor's piece there).
pub const LOWER_COVER: [&str; 11] = ["Pants", "Shorts", "Skirts", "Leggings", "Underwear", "Bikini Bottoms & Leggings", "Dresses & Jumpsuits", "Coveralls & Unitards", "Outfits & Uniforms", "Animal Suits", "Bodysuits & Swimsuits"];
pub const UPPER_COVER: [&str; 11] = [
    "T-Shirts & Tops",
    "Shirts",
    "Hoodies",
    "Sweatshirts",
    "Body Armor",
    "Dresses & Jumpsuits",
    "Coveralls & Unitards",
    "Outfits & Uniforms", "Animal Suits",
    "Bodysuits & Swimsuits",
    "Bras & Bikini Tops",
];

/// The finer slot of a piece of the Menyoo "Underwear" category, which holds bras, briefs and swimsuits alike (owner
/// 12-11: a bra card stripped her bottoms; every Underwear card used the hips view): by its name, "Bras & Bikini Tops"
/// for a bra or bikini top, "Bodysuits & Swimsuits" for a one-piece, None (stays "Underwear": a bottom) otherwise.
/// A piercing's place by its name (owner 12-12: "Nose rings don't go to nose cam", "brow piercings aren't going to brow
/// cam either"): nose, septum, brow, lip, medusa, beauty mark and tongue pieces frame the face, the rest the ear.
pub fn piercing_part(name: &str) -> Option<&'static str> {
    let n = name.to_ascii_lowercase();
    ["nose", "septum", "brow", "lip", "medusa", "monroe", "beauty mark", "tongue", "nostril", "bridge", "cheek", "labret"]
        .iter()
        .any(|w| n.contains(w))
        .then_some("Face Piercings")
}

/// Which wrist a Bracelet or Watch sits on (proven offline from `packs.rpf` LOD0 mesh vertex X bounds:
/// `+X` = ped right wrist, `-X` = ped left wrist, spans both = both wrists).
pub fn wrist_part(item: u32) -> &'static str {
    const RIGHT_WRIST: [u32; 20] = [
        0x0aad_7ffb, 0x1411_47a2, 0x1565_74ec, 0x24b8_a213, 0x36f9_4694, 0x4275_e4af, 0x481c_ccc9, 0x5054_794a,
        0x543c_083b, 0x69f2_33a7, 0x75c4_8204, 0x7baf_d722, 0x887b_dc26, 0x8b6b_7699, 0x9595_5ccb, 0x9d35_9a2d,
        0xc80f_00cb, 0xd6ee_987e, 0xde36_a70e, 0xecac_6fce,
    ];
    const BOTH_WRISTS: [u32; 2] = [0x0cce_72ab, 0xc30a_df25];
    if BOTH_WRISTS.binary_search(&item).is_ok() {
        "Bracelets"
    } else if RIGHT_WRIST.binary_search(&item).is_ok() {
        "Right Wrist"
    } else {
        "Left Wrist"
    }
}

/// Full-torso body chains filed under `Necklaces & Chains` frame as `Upper` instead of `Neck`.
pub fn necklace_part(name: &str) -> Option<&'static str> {
    name.to_ascii_lowercase().contains("body chain").then_some("T-Shirts & Tops")
}

pub fn underwear_part(name: &str) -> Option<&'static str> {
    let n = name.to_ascii_lowercase();
    let words: Vec<&str> = n.split(|c: char| !c.is_ascii_alphanumeric() && c != '-').filter(|w| !w.is_empty()).collect();
    if words.iter().any(|w| matches!(*w, "bodysuit" | "swimsuit" | "one-piece" | "teddy" | "corset" | "monokini")) || n.contains("one piece") {
        return Some("Bodysuits & Swimsuits");
    }
    if words.iter().any(|w| matches!(*w, "bra" | "bralette" | "bandeau")) || n.contains("bikini top") {
        return Some("Bras & Bikini Tops");
    }
    None
}

/// Covers a bare lower (or female upper) with the parlor's briefs (and bra) so removing or replacing a covering
/// garment never leaves the character unclothed in SFW mode.
pub fn cover_bare_pieces(look: &mut Vec<u32>, gender: Option<cac_core::Gender>, cat: &mut dyn FnMut(u32) -> Option<String>) -> bool {
    let cats: Vec<Option<String>> = look.iter().map(|&i| cat(i)).collect();
    let has = |set: &[&str], extra: &[u32]| {
        cats.iter().zip(look.iter()).any(|(k, &i)| {
            extra.contains(&i) || k.as_deref().is_some_and(|k| set.contains(&k))
        })
    };
    let lower = has(&LOWER_COVER, &[PARLOR_BRIEF_F, PARLOR_BRIEF_M, FUR_FALLBACK_BRIEF_F]);
    let upper = has(&UPPER_COVER, &[PARLOR_BRA, FUR_FALLBACK_BRA_F]);
    let mut changed = false;
    if !lower {
        look.push(if gender == Some(cac_core::Gender::Male) { PARLOR_BRIEF_M } else { PARLOR_BRIEF_F });
        changed = true;
    }
    if !upper && gender == Some(cac_core::Gender::Female) {
        look.push(PARLOR_BRA);
        changed = true;
    }
    if changed {
        look.sort_unstable();
        look.dedup();
    }
    changed
}

/// A preview's strip (or replacing a covering garment) left the groin (or a woman's chest) bare: the parlor's briefs
/// (and bra) go on. Never for an external add-on category.
pub fn cover_bare(c: &mut Composed, preview_cat: Option<&str>, gender: Option<cac_core::Gender>, cat: &mut dyn FnMut(u32) -> Option<String>) {
    if preview_cat.is_some_and(cac_core::addon::is_addon_category) {
        return;
    }
    // For female models wearing or previewing an Animal Suit, include low-hash main-table fallback bra/briefs
    // even when nothing was stripped/replaced (e.g. committed base render) so Lucia is never left bare if the
    // fursuit drops or streams slowly, without out-hashing any fursuit (>= 0x1a63cd8e).
    if gender == Some(cac_core::Gender::Female) {
        let animal_suit_hashes: Vec<u32> = c
            .look
            .iter()
            .copied()
            .filter(|&i| cat(i).as_deref() == Some("Animal Suits"))
            .collect();
        if !animal_suit_hashes.is_empty()
            && animal_suit_hashes.iter().all(|&h| h > FUR_FALLBACK_BRA_F && h > FUR_FALLBACK_BRIEF_F)
        {
            if !c.look.contains(&FUR_FALLBACK_BRA_F) {
                c.look.push(FUR_FALLBACK_BRA_F);
            }
            if !c.look.contains(&FUR_FALLBACK_BRIEF_F) {
                c.look.push(FUR_FALLBACK_BRIEF_F);
            }
            c.look.sort_unstable();
            c.look.dedup();
        }
    }
    if c.stripped.is_empty() && !c.replaced.iter().any(|&i| cat(i).as_deref().is_some_and(is_cover)) {
        return;
    }
    cover_bare_pieces(&mut c.look, gender, cat);
}

/// Everything but underwear, stripped while any tattoo is previewed (owner 12-11: "strip them to underwear for
/// visibility, same as the parlor does"): tops, bottoms, one-pieces, shoes and socks, head gear, neck, wrist and hand
/// pieces. Bras, bikini tops, underwear, hair (replaced by `PARLOR_UPDO` for a woman), piercings and makeup stay.
pub const TATTOO_STRIP_ALL: [&str; 30] = [
    "T-Shirts & Tops",
    "Shirts",
    "Hoodies",
    "Sweatshirts",
    "Jackets & Coats",
    "Vests & Gilets",
    "Body Armor",
    "Dresses & Jumpsuits",
    "Coveralls & Unitards",
    "Outfits & Uniforms", "Animal Suits",
    "Bodysuits & Swimsuits",
    "Pants",
    "Shorts",
    "Skirts",
    "Leggings",
    "Bikini Bottoms & Leggings",
    "Shoes",
    "Socks",
    "Masks",
    "Hats & Caps",
    "Helmets",
    "Glasses",
    "Necklaces & Chains",
    "Scarves",
    "Gloves",
    "Watches",
    "Bracelets",
    "Rings",
    "Bags",
];
/// Leg cover: stripped while a leg tattoo is previewed.
pub const TATTOO_STRIP_LEGS: [&str; 10] = [
    "Pants",
    "Shorts",
    "Skirts",
    "Leggings",
    "Bikini Bottoms & Leggings",
    "Dresses & Jumpsuits",
    "Coveralls & Unitards",
    "Outfits & Uniforms", "Animal Suits",
    "Bodysuits & Swimsuits",
];
/// Outer layers over underwear bottoms: stripped while underwear (briefs, bikini bottoms) is previewed.
pub const UNDERWEAR_STRIP_LOWER: [&str; 8] = ["Pants", "Shorts", "Skirts", "Dresses & Jumpsuits", "Coveralls & Unitards", "Outfits & Uniforms", "Animal Suits", "Bodysuits & Swimsuits"];
/// Neck and head cover: stripped while a neck or head tattoo is previewed.
pub const TATTOO_STRIP_NECK: [&str; 4] = ["Masks", "Hats & Caps", "Helmets", "Necklaces & Chains"];
/// Upper-body worn slots (Menyoo names.json cat_hash; parlor_logic COVERING_SLOTS' tops plus gloves): a piece with no
/// catalog name whose slot is one of these comes off for a torso, back or arm tattoo (owner 12-12: Lucia's own fishnet
/// sleeves stayed on, an unnamed base piece the category strip could not see).
pub const TOP_COVER_SLOTS: [u32; 10] = [0xb717_4333, 0x3f50_f104, 0x1b3e_549c, 0xb82d_0dba, 0x70d4_be6a, 0x485e_e834, 0x690f_fee0, 0xe067_789f, 0x37ae_0be7, 0xeabe_0032];

/// Whether an unnamed piece's `slot:<hex>` category falls under a top strip.
fn slot_covers(cover: &[&str], c: &str) -> bool {
    cover.contains(&"T-Shirts & Tops")
        && c.strip_prefix("slot:").and_then(|h| u32::from_str_radix(h, 16).ok()).is_some_and(|v| TOP_COVER_SLOTS.contains(&v))
}

pub fn hidden_cover(cat: &str) -> Vec<u32> {
    crate::addon_host::hidden_strip_ids_for_cat(cat)
}

/// The clothing categories a previewed tattoo strips (parlor style, owner 12-10): by the area its category names
/// (catalog-tattoo-zones.tsv, applied to the catalog by core `set_tattoo_zones`). An unplaced "Tattoos" item strips
/// nothing.
pub fn tattoo_strip(cat: &str) -> &'static [&'static str] {
    match cat {
        "Left Arm Tattoos" | "Right Arm Tattoos" | "Torso Tattoos" | "Back Tattoos" => &TATTOO_STRIP_TOP,
        "Left Leg Tattoos" | "Right Leg Tattoos" | "Back of Left Leg Tattoos" | "Back of Right Leg Tattoos" => &TATTOO_STRIP_LEGS,
        "Neck Tattoos" | "Face Tattoos" => &TATTOO_STRIP_NECK,
        // underwear is shown uncovered too (owner 12-10 run 12: "underwear should strip other clothing"); a keep still
        // goes under the saved outfit
        "Underwear" | "Bikini Bottoms & Leggings" => &UNDERWEAR_STRIP_LOWER,
        "Bras & Bikini Tops" => &TATTOO_STRIP_TOP,
        // hair and face are shown uncovered (owner 12-10 run 12: "mask should be taken off when trying to apply new
        // hairs/facial hair")
        "Hairstyles" | "Hair Color" => &["Masks", "Hats & Caps", "Helmets"],
        // the wrist shown bare (owner 12-12: "remove the arm covering to show the watch"): sleeves and gloves off
        "Watches" | "Bracelets" => &["Shirts", "Hoodies", "Sweatshirts", "Jackets & Coats", "Gloves"],
        "Facial Hair" | "Facial Hair & Brow Color" | "Eyebrows" | "Brows" | "Lashes" | "Makeup" | "Lipstick" | "Eyeshadow" | "Eyeliner" | "Blush" | "Grills" => &["Masks", "Helmets"],
        "Toenails" => &["Shoes", "Socks"],
        _ => &[],
    }
}

/// Composes a whole-body preset look owned by a registered external add-on over `base`.
pub fn preset_look(base: &[u32], preset: u32, body: Option<cac_core::Gender>, cat: &mut dyn FnMut(u32) -> Option<String>) -> Composed {
    let g = body.unwrap_or(cac_core::Gender::Any);
    match crate::addon_host::preset_look(preset, g, base, cat) {
        Some((mut look, mut stripped)) => {
            look.truncate(COLL_MAX_ITEMS);
            look.sort_unstable();
            stripped.sort_unstable();
            Composed { look, replaced: Vec::new(), stripped }
        }
        None => Composed { look: base.to_vec(), replaced: Vec::new(), stripped: Vec::new() },
    }
}

/// A preview id that is a whole look and no game item: an external add-on preset or an outfit of the Outfits category
/// (`cac_core::outfits`). Never equipped, never looked up, never in a base.
pub fn is_whole_look(id: u32) -> bool {
    cac_core::addon::is_preset(id) || cac_core::outfits::is_outfit(id)
}

/// Non-clothing appearance categories kept when dressing an outfit over `base`.
fn outfit_keeps_category(cat: &str) -> bool {
    matches!(
        cat,
        "Hairstyles"
            | "Hair Color"
            | "Facial Hair"
            | "Facial Hair & Brow Color"
            | "Eyebrows"
            | "Brows"
            | "Lashes"
            | "Makeup"
            | "Lipstick"
            | "Eyeshadow"
            | "Eyeliner"
            | "Blush"
            | "Nails"
            | "Fingernails"
            | "Toenails"
            | "Grills"
    ) || is_tattoo_category(cat)
}

/// The edited body wears another character's look through the appearance swap (appearance.rs sets it each tick): an
/// outfit card's own body parts and hairstyle are left out (`outfit_look_for`).
pub static OVER_APPEARANCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A look built for a played (swapped-in) model that lost more than a quarter of its pieces to the title's refusals:
/// not applied (the model's body and skin pieces are among them; run 38 Raul 22 of 40, Mandy parlor the same).
pub fn own_pieces_lost(foreign: bool, asked: u32, refused: u32) -> bool {
    foreign && refused > 0 && refused * 4 > asked
}

pub fn outfit_look(base: &[u32], outfit: &[u32], cat: &mut dyn FnMut(u32) -> Option<String>) -> Composed {
    if crate::outfits_logic::swap().is_some() {
        return outfit_look_over(base, outfit, cat, true, false);
    }
    // a person tried on (not played yet) dresses from that model's own pieces too: the last outfit's go (owner 12-16:
    // kept outfits piled up to 117 pieces and the title dropped the tops)
    let other = crate::model_swap::playing_other() || crate::model_swap::foreign_catalog();
    outfit_look_for(base, outfit, cat, other)
}

/// `outfit_look`; `own_model`: another model than the player's is played (uncatalogued base pieces go).
pub fn outfit_look_for(base: &[u32], outfit: &[u32], cat: &mut dyn FnMut(u32) -> Option<String>, own_model: bool) -> Composed {
    outfit_look_over(base, outfit, cat, own_model, OVER_APPEARANCE.load(std::sync::atomic::Ordering::Relaxed))
}

/// `outfit_look_for`; `over_appearance`: the edited body wears an appearance (its body, head, skin and hair stay).
pub fn outfit_look_over(base: &[u32], outfit: &[u32], cat: &mut dyn FnMut(u32) -> Option<String>, own_model: bool, over_appearance: bool) -> Composed {
    let mut outfit = cac_core::outfits::over_body(over_appearance, outfit);
    if over_appearance {
        outfit.retain(|i| cat(*i).as_deref() != Some(APPEARANCE_KEEPS_CATEGORY));
    }
    let mut look: Vec<u32> = Vec::with_capacity(outfit.len() + 16);
    for &i in &outfit {
        if i != 0 && !look.contains(&i) && !is_whole_look(i) {
            look.push(i);
        }
    }
    look.truncate(COLL_MAX_ITEMS);
    let own = look.len();
    // the slots the outfit fills: catalog slot groups, game slots
    let mut filled: Vec<String> = Vec::new();
    for &i in &look {
        if let Some(c) = cat(i) {
            let key = if c.starts_with("slot:") { Some(c.clone()) } else { slot_group(&c).map(str::to_string) };
            if let Some(k) = key.filter(|k| !filled.contains(k)) {
                filled.push(k);
            }
        }
    }
    let mut replaced = Vec::new();
    for &b in base {
        if b == 0 || look.contains(&b) || replaced.contains(&b) || is_whole_look(b) {
            continue;
        }
        let goes = match cat(b) {
            None => own_model,
            Some(c) if c.starts_with("slot:") => own_model || filled.contains(&c),
            Some(c) => {
                let slot_taken = slot_group(&c).is_some_and(|g| filled.iter().any(|f| f == g));
                let stays = outfit_keeps_category(&c) || cac_core::addon::is_addon_category(&c);
                slot_taken || !stays
            }
        };
        if goes {
            replaced.push(b);
        } else if look.len() < COLL_MAX_ITEMS {
            look.push(b);
        }
    }
    debug_assert!(look.len() >= own);
    look.sort_unstable();
    replaced.sort_unstable();
    Composed { look, replaced, stripped: Vec::new() }
}

/// The catalog category an outfit card does not change over an appearance (its hair stays the look's).
pub const APPEARANCE_KEEPS_CATEGORY: &str = "Hairstyles";

/// Which bare areas a clothing category covers: (upper, lower). Upper = tops, bras and bikini tops, dresses and
/// full-body pieces; lower = pants, shorts, skirts, leggings, underwear, swimwear bottoms, dresses and full-body pieces.
pub fn covers(cat: &str) -> (bool, bool) {
    (cat == "Bras & Bikini Tops" || TATTOO_STRIP_TOP.contains(&cat), LOWER_COVER.contains(&cat))
}

/// The look as drawn (against clipping): extension-managed body layers stay in the base, but while covered by upper
/// or lower clothing, layers flagged by the active add-on's `hide_under_clothes` hook are left out of the drawn list.
/// When no add-on is loaded, the look is unchanged. Returns (shown, hidden), both in look order.
pub fn hide_covered(look: &[u32], cat: &mut dyn FnMut(u32) -> Option<String>) -> (Vec<u32>, Vec<u32>) {
    if !crate::addon_host::is_loaded() {
        return (look.to_vec(), Vec::new());
    }
    let (mut upper, mut lower) = (false, false);
    for &i in look {
        if let Some(c) = cat(i) {
            let (u, l) = covers(&c);
            upper |= u;
            lower |= l;
        }
    }
    let mut shown = Vec::with_capacity(look.len());
    let mut hidden = Vec::new();
    for &i in look {
        let hide = cat(i).is_some_and(|c| cac_core::addon::is_addon_category(&c))
            && crate::addon_host::hide_under_clothes(i, upper, lower);
        if hide {
            hidden.push(i);
        } else {
            shown.push(i);
        }
    }
    (shown, hidden)
}

/// A takeover pick is on the copy: in the worn list (or its live skin-matched extension child), or (an add-on preset)
/// its look is the one shown.
fn pick_on_copy(phase: &TPhase, item: u32, worn: &[u32]) -> bool {
    if is_whole_look(item) {
        matches!(phase, TPhase::Showing { item: i, .. } if *i == item)
    } else {
        worn.contains(&item) || crate::add_items_logic::worn_has_skin_child(worn, item)
    }
}

/// One composed look.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Composed {
    /// Sorted, no repeats, no zero ids, at most COLL_MAX_ITEMS (the preview always kept).
    pub look: Vec<u32>,
    /// Base items the preview took the place of (same slot group), sorted.
    pub replaced: Vec<u32>,
    /// Base items left off while a tattoo is previewed (its area's cover), sorted; empty when `strip` is false.
    pub stripped: Vec<u32>,
}

/// One-piece garments (a dress, a jumpsuit, coveralls, a bodysuit or swimsuit, a uniform, an animal/fur suit) cover
/// torso and legs.
const ONE_PIECE: [&str; 5] = ["Dresses & Jumpsuits", "Coveralls & Unitards", "Bodysuits & Swimsuits", "Outfits & Uniforms", "Animal Suits"];
/// Upper-body garments that occupy the torso slot and clash with each other, with worn bras/bandeaus, and with
/// one-pieces (owner 12-12 r19m-c: 20 T-Shirts & Tops, 5 Shirts, 2 Sweatshirts with hash < 0x28d00594 were dropped
/// by the title against a worn Stretch Bandeau in `Bras & Bikini Tops`).
const TOPS: [&str; 4] = ["T-Shirts & Tops", "Shirts", "Hoodies", "Sweatshirts"];
/// Lower-body garments that occupy the legs slot and clash with each other and with one-pieces (owner 12-12 r19m-c:
/// 51 Pants and 13 Skirts with hash < 0xdaf6ac13 were dropped by the title against worn Cuffed Denim Shorts).
const BOTTOMS: [&str; 4] = ["Pants", "Shorts", "Skirts", "Leggings"];

/// A preview of `preview` takes `worn` off although they are not one slot: a one-piece over tops, bottoms, bras, or
/// another one-piece; a top over another top, a worn bra/bandeau, or a one-piece; or a bottom over another bottom or a
/// one-piece (owner 12-12 capture run r19m-c: 22/22 dresses, 51/62 pants, 13/16 skirts, 20 tops refused over worn
/// shorts/bandeau, `not_worn_after_reapply`). Note: previewing `Bras & Bikini Tops` over a dress is handled by
/// `tattoo_strip` + `cover_bare` so the dress lands in `stripped` and the copy is never left bottomless.
pub fn body_clash(preview: &str, worn: &str) -> bool {
    let one = |c: &str| ONE_PIECE.contains(&c);
    let top = |c: &str| TOPS.contains(&c);
    let bot = |c: &str| BOTTOMS.contains(&c);
    let bra = |c: &str| c == "Bras & Bikini Tops";
    (one(preview) && (top(worn) || bot(worn) || bra(worn) || one(worn)))
        || (top(preview) && (top(worn) || bra(worn) || one(worn)))
        || (bot(preview) && (bot(worn) || one(worn)))
}

/// The look for one apply: the base (no repeats, no zero ids) with `preview` in place of every base item of the same
/// slot group (`slot_group` of the catalog category `cat` names; a stacking category replaces nothing). With `strip`
/// and a tattoo preview, base items covering the tattoo's area are left off (`tattoo_strip`). A category not known
/// on either side replaces nothing: the title resolves that conflict itself (UNVERIFIED how).
/// Taking a kept piece off (owner 12-13): the pieces it replaced go back on `base`, each only where it replaces
/// nothing now (a piece worn since in its slot stays). Returns those put back.
pub fn put_back(base: &mut Vec<u32>, replaced: &[u32], cat: &mut dyn FnMut(u32) -> Option<String>) -> Vec<u32> {
    let mut put = Vec::new();
    for &r in replaced {
        if r == 0 || base.contains(&r) || is_whole_look(r) {
            continue;
        }
        if compose_look(base, Some(r), false, cat).replaced.is_empty() {
            base.push(r);
            put.push(r);
        }
    }
    put
}

/// Pieces of `look` that lose their title slot to one of `newest` (the title draws one piece per slot, so the older one
/// would silently not draw and the guard would not know). Stacking categories never clash: tattoos, jewellery and a
/// character's own pieces share slot values without replacing each other.
fn slot_losers(look: &[u32], newest: &[u32], slot: &mut dyn FnMut(u32) -> Option<u32>, cat: &dyn Fn(u32) -> Option<String>) -> Vec<u32> {
    let stacks = |i: u32| cat(i).is_some_and(|c| STACKING_CATEGORIES.contains(&c.as_str()) || is_tattoo_category(&c));
    let won: Vec<u32> = newest.iter().copied().filter(|n| look.contains(n) && !stacks(*n)).filter_map(|n| slot(n)).collect();
    if won.is_empty() {
        return Vec::new();
    }
    look.iter().copied().filter(|i| !newest.contains(i) && !stacks(*i) && slot(*i).is_some_and(|c| won.contains(&c))).collect()
}

/// The underwear every look wears under its clothes when it brings none of its own: (female chest, female hips, male
/// hips), Menyoo catalog items Black Bra #02, Black Briefs Underwear #01, Black Boxers Underwear #01.
pub const MODEST_FALLBACK: (u32, u32, u32) = (0x2e61_2e46, 0xafea_d15f, 0x4f17_7835);

/// Categories of clothes over the chest / over the hips: one the title leaves off leaves the base (`step_coll`).
const CHEST_COVER: [&str; 11] = [
    "T-Shirts & Tops", "Shirts", "Sweatshirts", "Hoodies", "Jackets & Coats", "Dresses & Jumpsuits", "Bodysuits & Swimsuits",
    "Coveralls & Unitards", "Outfits & Uniforms", "Bras & Bikini Tops", "Vests & Gilets",
];
const HIP_COVER: [&str; 8] = [
    "Pants", "Shorts", "Skirts", "Dresses & Jumpsuits", "Bodysuits & Swimsuits", "Coveralls & Unitards", "Outfits & Uniforms",
    "Bikini Bottoms & Leggings",
];

/// Whether a category covers the chest or the hips.
fn covers_body(cat: &str) -> bool {
    CHEST_COVER.contains(&cat) || HIP_COVER.contains(&cat)
}

/// Clothes the title left off a look this session (owner 12-16: "these casual shirts always dress nude and then bra
/// pops in"). Session only: what never draws is learned by the card capture (`card_capture::unwearable_on`, per
/// variant and body), since a live readback cannot tell a refused piece from one that lost its slot to another
/// (12-16: the bandeau and our own bra were learned that way and then stripped from every look).
static UNDRAWN_COVER: std::sync::Mutex<Vec<(u8, u32)>> = std::sync::Mutex::new(Vec::new());

/// The lead's own hairstyle (from their outfit at takeover), worn in place of one the title leaves off (0: unknown).
pub static LEAD_HAIR: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Categories that share the hair's slot: a hairstyle missing under one of these lost the slot, it was not refused.
pub fn is_headwear_cat(cat: &str) -> bool {
    matches!(cat, "Hats & Caps" | "Helmets" | "Masks")
}

/// Forgets what the previous lead taught this session (the lead's own hairstyle and the clothes the title left off):
/// a different lead model or a save load starts clean.
pub fn reset_lead_session() {
    LEAD_HAIR.store(0, std::sync::atomic::Ordering::Relaxed);
    UNDRAWN_COVER.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// Bumped whenever `note_undrawn_cover` learns a piece: the menu hides it at once instead of at its next 5 s refresh.
pub static UNDRAWN_REV: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Notes clothes the title left off; true if any is new.
pub fn note_undrawn_cover(items: &[u32]) -> bool {
    let mut v = UNDRAWN_COVER.lock().unwrap_or_else(|e| e.into_inner());
    let mut new = false;
    let body = body_byte();
    for &i in items {
        if !v.contains(&(body, i)) && v.len() < 2048 {
            v.push((body, i));
            new = true;
        }
    }
    if new {
        UNDRAWN_REV.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    new
}

/// Clothes the title left off a look this session.
pub fn undrawn_items() -> Vec<u32> {
    let body = body_byte();
    UNDRAWN_COVER.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|(b, _)| *b == body).map(|(_, i)| *i).collect()
}


/// Whether an Underwear item is worn on the chest (a bra) rather than the hips.
fn underwear_on_chest(name: &str) -> bool {
    name.contains("Bra") && !name.contains("Underwear")
}

/// A part of the body no piece of the look covers gets underwear (owner 12-16: "they should never be fully bare"). The
/// look's own clothes are trusted: a top or bottom is never doubled with ours, since ours could take its slot and win
/// (owner 12-16: Wear gave Lucia the bra instead of her tank top). A piece that does not draw on this body
/// (`undrawn`: the card capture's record, and pieces the title left off this session) counts as bare and stays out,
/// since it would take the underwear's slot and draw nothing. `info` answers an item's (category, name).
/// Unknown body: as female. Never with the add-on (NSFWear) installed.
pub fn modest(look: &mut Vec<u32>, male: bool, undrawn: &dyn Fn(u32) -> bool, info: &dyn Fn(u32) -> Option<(String, String)>) {
    if cac_core::addon::is_loaded() {
        return;
    }
    look.retain(|i| !undrawn(*i));
    let (mut chest, mut hips) = (male, false);
    for i in look.iter() {
        let Some((cat, name)) = info(*i) else { continue };
        // a piece the card pictures caught showing nudity covers nothing there (cac_core::bare, owner 12-17)
        let (bare_chest, bare_hips) = cac_core::bare::of(*i);
        if cat == "Underwear" {
            if underwear_on_chest(&name) {
                chest |= !bare_chest;
            } else {
                hips |= !bare_hips;
            }
            continue;
        }
        chest |= CHEST_COVER.contains(&cat.as_str()) && !bare_chest;
        hips |= (HIP_COVER.contains(&cat.as_str()) || cat == "Leggings") && !bare_hips;
    }
    // first in the look, never twice
    let under = if male { MODEST_FALLBACK.2 } else { MODEST_FALLBACK.1 };
    if !hips && !look.contains(&under) {
        look.insert(0, under);
    }
    if !chest && !look.contains(&MODEST_FALLBACK.0) {
        look.insert(0, MODEST_FALLBACK.0);
    }
}

/// How long a kit taken off the player stays out of the worn base (ms). The title works a removal off a moment after
/// the call, so a worn read right after still lists the kit (ExtendedShops 1.2.1 behaviour, own implementation).
pub const TAKEN_OFF_MS: u64 = 5_000;
static TAKEN_OFF: std::sync::Mutex<Vec<(u32, u64)>> = std::sync::Mutex::new(Vec::new());
static TAKEN_OFF_CLOCK: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

fn taken_off_now() -> u64 {
    TAKEN_OFF_CLOCK.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// A new look for the player: `off` was just taken off, `look` is what it wears now (worn again = no longer off).
pub fn note_dressed(look: &[u32], off: &[u32]) {
    if let Ok(mut l) = TAKEN_OFF.lock() {
        taken_off_update(&mut l, look, off, taken_off_now());
    }
}

/// The player's worn items without those just taken off.
pub fn drop_taken_off(worn: &mut Vec<u32>) {
    if let Ok(l) = TAKEN_OFF.lock() {
        taken_off_filter(&l, worn, taken_off_now());
    }
}

fn taken_off_update(l: &mut Vec<(u32, u64)>, look: &[u32], off: &[u32], now: u64) {
    l.retain(|(i, at)| now.saturating_sub(*at) < TAKEN_OFF_MS && !look.contains(i) && !off.contains(i));
    l.extend(off.iter().filter(|i| **i != 0 && !look.contains(i)).map(|i| (*i, now)));
}

fn taken_off_filter(l: &[(u32, u64)], worn: &mut Vec<u32>, now: u64) {
    worn.retain(|w| !l.iter().any(|(i, at)| i == w && now.saturating_sub(*at) < TAKEN_OFF_MS));
}

/// The leads' own brow kits (Jason, Lucia): no catalog item, part of every base face. A brows kit brings its own,
/// and two on one face are refused (ExtendedShops GPL b8a3078 `kept_styles_tied_hair`, GPL-3.0).
pub const BASE_BROW_KITS: [u32; 4] = [0xF63C_8256, 0x025F_155A, 0x2E50_B2E8, 0xAACA_11B0];
/// The leads' own lash kits (Jason, Lucia), the same way for a lashes kit.
pub const BASE_LASH_KITS: [u32; 4] = [0x1C25_D5E8, 0x5D08_BCE5, 0x5305_781B, 0xD76E_68C3];

/// The base face kits a kit of this category takes the place of.
fn own_face_of(cat: &str) -> &'static [u32] {
    match cat {
        "Brows" | "Eyebrows" => &BASE_BROW_KITS,
        "Lashes" => &BASE_LASH_KITS,
        _ => &[],
    }
}

pub fn compose_look(base: &[u32], preview: Option<u32>, strip: bool, cat: &mut dyn FnMut(u32) -> Option<String>) -> Composed {
    // a whole-body preset of an external add-on tab is no item: it is the look itself, for a preview and for a keep alike
    if let Some(p) = preview.filter(|p| cac_core::addon::is_preset(*p)) {
        // the edited target's body (an NPC target's own, not the played lead's)
        return preset_look(base, p, edited_body(), cat);
    }
    // an outfit of the Outfits category: its pieces take the place of the look (an outfit no longer in the table, or
    // the placeholder card, changes nothing)
    if let Some(o) = preview.filter(|p| cac_core::outfits::is_outfit(*p)) {
        return match crate::outfits_logic::outfit_pairs(o) {
            Some(pairs) => outfit_look(base, &pairs.iter().map(|p| p.0).collect::<Vec<_>>(), cat),
            None => compose_look(base, None, strip, cat),
        };
    }
    let mut look: Vec<u32> = Vec::with_capacity(base.len() + 1);
    for b in base {
        if *b != 0 && !look.contains(b) {
            look.push(*b);
        }
    }
    let preview = preview.filter(|p| *p != 0);
    let mut replaced = Vec::new();
    let mut stripped = Vec::new();
    if let Some(p) = preview {
        if let Some(pc) = cat(p) {
            let group = slot_group(&pc).map(str::to_string);
            let cover = if strip { tattoo_strip(&pc) } else { &[] };
            let hidden = if strip { hidden_cover(&pc) } else { Vec::new() };
            let own_face = own_face_of(&pc);
            look.retain(|b| {
                if *b == p {
                    return true;
                }
                if own_face.contains(b) {
                    replaced.push(*b);
                    return false;
                }
                let bc = cat(*b);
                if let (Some(g), Some(bc)) = (group.as_deref(), bc.as_deref()) {
                    if slot_group(bc) == Some(g) || body_clash(&pc, bc) {
                        replaced.push(*b);
                        return false;
                    }
                }
                if bc.as_deref().is_some_and(|c| cover.contains(&c) || slot_covers(cover, c) || (strip && crate::addon_host::preview_strip_cat(&pc, c))) || hidden.contains(b) {
                    stripped.push(*b);
                    return false;
                }
                // (owner 12-10, later: "keep the dye on when trying hairstyles": hair colours are their own option,
                // so a kept dye stays over every hairstyle tried; the earlier dye removal is gone)
                true
            });
        }
        if !look.contains(&p) {
            look.push(p);
        }
    }
    while look.len() > COLL_MAX_ITEMS {
        match look.iter().position(|x| Some(*x) != preview) {
            Some(i) => {
                look.remove(i);
            }
            None => break,
        }
    }
    look.sort_unstable();
    replaced.sort_unstable();
    stripped.sort_unstable();
    Composed { look, replaced, stripped }
}

/// As `with_vars`, with `over` first: the variants an outfit of the Outfits category gives its own pieces (a previewed
/// outfit's, then the kept outfits' of the base), wear styles and hat hair (`look_style_vars`). A variant 0 there
/// means the default and is passed over; `HAIR_UNHIDDEN` takes the player's variant unless it is the hat variant.
/// Pairs left on the default variant whose item has no default element get the item's first listed variant
/// (`alt`; findings/DO-fur-on-lucia.md: the novelty shoes 7c92e429 / 37d14207 list only low_fh / mid_fh / calf
/// variants, and with the default one the title accepts and applies the look but never wears them, on both bodies).
/// Only items `alt` answers for change. Returns the items changed. Pure.
pub fn fix_missing_default(pairs: &mut [(u32, u32)], alt: &dyn Fn(u32) -> Option<u32>) -> Vec<u32> {
    let mut changed = Vec::new();
    for (item, var) in pairs.iter_mut() {
        if *var == DEFAULT_PACK {
            if let Some(v) = alt(*item).filter(|v| *v != 0 && *v != DEFAULT_PACK) {
                *var = v;
                changed.push(*item);
            }
        }
    }
    changed
}

/// Non-fur items whose metaped record has no default (`44e21c90`) element and that the title refuses when sent the
/// default variant (findings/DR-lucia-refused-72.md Class A: Pullover Hoodie #07, Sneakers #50, White Boots #05;
/// 2026-12-14 audit Class C concrete `fr1` children with 1 element, absent from `styles.tsv`: Casual Shirt #18,
/// Jacket #01).
const NO_DEFAULT_EXTRA: &[(u32, Option<u32>)] = &[
    (0x017e_2aa8, None),
    (0xeba8_4116, None),
    (0xedef_a407, None),
    (0x3167_a59a, Some(0x85c1_961a)),
    (0x0504_0263, Some(0x788c_69c1)),
    // Eris Rook 5 High (shoessneakers_fr1_016_low_fh_full): base 9ca3b426 defines only 1e2f0834/c90f7944/3d26f8c9
    // with no 44e21c90; sending 44e21c90 fell back to male parent 4dbbbc3e (missing MH_Toe bones -> stretched toes).
    (0x9ca3_b426, Some(0x1e2f_0834)),
    (0x6976_bd84, Some(0x1e2f_0834)),
    (0xe772_3979, Some(0x1e2f_0834)),
    (0x854e_5478, Some(0x1e2f_0834)),
    (0x6afe_2bff, Some(0x1e2f_0834)),
    (0x6732_b7ec, Some(0x1e2f_0834)),
    (0xd4e9_33b9, Some(0x1e2f_0834)),
    (0x52b9_900a, Some(0x1e2f_0834)),
    (0x2c18_c2c9, Some(0x1e2f_0834)),
    (0x104f_0b36, Some(0x1e2f_0834)),
    (0x428c_efb1, Some(0x1e2f_0834)),
    (0x204b_ab2f, Some(0x1e2f_0834)),
    (0xacab_43ec, Some(0x1e2f_0834)),
    (0x850e_74b3, Some(0x1e2f_0834)),
];

/// `fix_missing_default` for fur items (`FUR_ITEMS`) and the verified non-fur items lacking a default element
/// (`NO_DEFAULT_EXTRA`), with an explicit fallback winning over `no_default_var` when pinned.
pub fn fix_fur_default_vars(pairs: &mut [(u32, u32)], no_default_var: &dyn Fn(u32) -> Option<u32>) -> Vec<u32> {
    fix_missing_default(pairs, &|i| {
        if let Some(&(_, fallback)) = NO_DEFAULT_EXTRA.iter().find(|&&(id, _)| id == i) {
            return fallback.or_else(|| no_default_var(i));
        }
        if is_fur(i) {
            return no_default_var(i);
        }
        None
    })
}

pub fn with_vars_over(look: &[u32], over: &[(u32, u32)], player: &[(u32, u32)]) -> (Vec<(u32, u32)>, usize) {
    let mut known = 0;
    let pairs = look
        .iter()
        .map(|i| {
            let given = over.iter().find(|(h, v)| h == i && *v != 0);
            let unhidden = given.is_some_and(|(_, v)| *v == HAIR_UNHIDDEN);
            let given = given.filter(|_| !unhidden).or_else(|| player.iter().find(|(h, _)| h == i).filter(|(_, v)| *v != 0 && !(unhidden && *v == HAT_HAIR_VAR)));
            match given {
                Some((_, v)) => {
                    known += 1;
                    (*i, *v)
                }
                None => (*i, DEFAULT_PACK),
            }
        })
        .collect();
    (pairs, known)
}

/// An `over` variant (`look_style_vars`, read by `with_vars_over`): this hair is not under a hat; it takes the
/// player's variant unless that is the hidden hat variant, which becomes the default. Never sent to the title.
pub const HAIR_UNHIDDEN: u32 = 1;

pub use cac_core::styles::HAT_HAIR_VAR;

/// The variants a look takes from the menu and the headwear (findings/CS-wear-styles.md), in the order `with_vars_over`
/// reads them (first wins): with a hair-hiding hat or helmet in `look`, each hair item that has the hidden hat variant
/// gets `HAT_HAIR_VAR` (owner 12-11: "hats are worn but hidden"); then the previewed piece's chosen style; then `rest`
/// (outfits' and kept pieces' own variants; a hat variant there is dropped while no headwear is worn); last, without
/// headwear, `HAIR_UNHIDDEN` for those hair items, so a player's hat hair never outlives the hat. Pieces not in the
/// look are left out.
pub fn look_style_vars(look: &[u32], preview: Option<(u32, u32)>, rest: &[(u32, u32)], cat: &mut dyn FnMut(u32) -> Option<String>, has_hat_hair: &dyn Fn(u32) -> bool) -> Vec<(u32, u32)> {
    let (hat, hair) = cac_core::styles::hat_hair(look, cat, has_hat_hair);
    let mut out: Vec<(u32, u32)> = Vec::with_capacity(rest.len() + hair.len() + 1);
    if hat {
        out.extend(hair.iter().map(|h| (*h, HAT_HAIR_VAR)));
    }
    if let Some((i, v)) = preview.filter(|(i, v)| *v != 0 && look.contains(i)) {
        out.push((i, v));
    }
    out.extend(rest.iter().copied().filter(|(i, v)| look.contains(i) && (hat || *v != HAT_HAIR_VAR)));
    if !hat {
        out.extend(hair.iter().map(|h| (*h, HAIR_UNHIDDEN)));
    }
    out
}

/// The cell INSERT_OUTFIT_COLLECTION_ITEM takes: `variant << 32 | item` (findings/BU 2.1).
pub fn coll_pair(item: u32, var: u32) -> u64 {
    (u64::from(var) << 32) | u64::from(item)
}

/// A collection id REQUEST_OUTFIT_COLLECTION handed out (0xFFFF in the low half = none free; Modmee coll_valid).
pub fn coll_valid(c: u32) -> bool {
    c & 0xFFFF != 0xFFFF
}

/// The request key GET_APPEARANCE_OF_OUTFIT_COLLECTION returns in two cells (second cell: low 32 bits only, Modmee
/// coll_request_id); None when both are zero (no key).
pub fn coll_key(r0: u64, r1: u64) -> Option<(u64, u64)> {
    let k = (r0, r1 & 0xFFFF_FFFF);
    (k != (0, 0)).then_some(k)
}

/// The base after a None / Default change: `off` items leave, `on` items join (in their variants). Pure.
pub fn base_after_kind_change(base: &[u32], vars: &[(u32, u32)], off: &[u32], on: &[(u32, u32)]) -> (Vec<u32>, Vec<(u32, u32)>) {
    let mut b: Vec<u32> = base.iter().copied().filter(|x| !off.contains(x)).collect();
    let mut v: Vec<(u32, u32)> = vars.iter().copied().filter(|(i, _)| !off.contains(i) && !on.iter().any(|(j, _)| j == i)).collect();
    for &(i, var) in on {
        if !b.contains(&i) {
            b.push(i);
        }
        if var != 0 && var != DEFAULT_PACK {
            v.push((i, var));
        }
    }
    (b, v)
}

/// The fur list (villain-wear-furry.tsv, sorted), set once by the overlay: fur items are unisex (owner 12-11).
pub static FUR_ITEMS: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();

/// A fur pick the title's fit lookup refused on this body (owner 12-11: "Make the fur items unisex"): its twin of the
/// other rig when that one fits, else the pick itself (put on anyway; the title may still refuse it). None: not a fur
/// item (the misfit stands). Logged as `takeover_fur_crossfit`.
/// Items put on through a crossfit apply (not on the fur list, e.g. a twin): never dropped either.
static CROSSFIT_ITEMS: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());

fn is_fur(item: u32) -> bool {
    FUR_ITEMS.get().is_some_and(|f| f.binary_search(&item).is_ok())
}

/// A fur item or one a crossfit apply put on: marked when not shown, never auto-dropped.
fn is_fur_or_crossfit(item: u32) -> bool {
    is_fur(item) || CROSSFIT_ITEMS.lock().is_ok_and(|c| c.contains(&item))
}

fn note_crossfit(item: u32) {
    if let Ok(mut c) = CROSSFIT_ITEMS.lock() {
        if !c.contains(&item) && c.len() < 256 {
            c.push(item);
        }
    }
}

/// The edited body as the byte the dropped / unshown lists key on: 0 unknown, 1 male, 2 female.
pub fn body_byte() -> u8 {
    match edited_body() {
        Some(cac_core::Gender::Male) => 1,
        Some(cac_core::Gender::Female) => 2,
        _ => 0,
    }
}

static WEAR_REFUSED: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());

/// The takeover could not wear `item`: the menu reverts its WORN badge (`App::report_wear_refused`).
fn note_wear_refused(item: u32) {
    let mut v = WEAR_REFUSED.lock().unwrap_or_else(|e| e.into_inner());
    if v.len() < 64 {
        v.push(item);
    }
}

/// A fur pick swapped for its twin made for the edited body's rig, before the fit check (owner 12-12).
fn fur_rig(item: u32, female: bool, log: &mut dyn FnMut(&str, &[(&str, String)])) -> u32 {
    if !is_fur(item) {
        return item;
    }
    match cac_core::fur::rig_twin(item, female) {
        Some(t) => {
            log("takeover_fur_rig", &[("item", format!("{item:08x}")), ("use", format!("{t:08x}")), ("body", if female { "female" } else { "male" }.into())]);
            note_crossfit(t);
            t
        }
        None => item,
    }
}

/// A hairstyle made for the other body's head swapped for the same cut made for the edited body (Modmee 0.31.17 Mullet
/// fit, owner 12-13): only pairs checked in the title (`cac_core::hairfit::CHECKED`). Logged as `takeover_hair_rig`.
fn hair_rig(item: u32, female: bool, log: &mut dyn FnMut(&str, &[(&str, String)])) -> u32 {
    match cac_core::hairfit::rig_twin(item, female) {
        Some(t) => {
            log("takeover_hair_rig", &[("item", format!("{item:08x}")), ("use", format!("{t:08x}")), ("body", if female { "female" } else { "male" }.into())]);
            t
        }
        None => item,
    }
}

fn fur_misfit(item: u32, mtype: u8, fit: &mut dyn FnMut(u8, u32) -> FitAnswer, log: &mut dyn FnMut(&str, &[(&str, String)])) -> Option<u32> {
    let fur = is_fur(item);
    let twin_fits = if fur { cac_core::fur::twin(item).and_then(|t| fit(mtype, t).ok().flatten()) } else { None };
    match cac_core::fur::crossfit(item, fur, twin_fits) {
        cac_core::fur::CrossFit::Refuse => None,
        cac_core::fur::CrossFit::UseTwin(t) => {
            log("takeover_fur_crossfit", &[("item", format!("{item:08x}")), ("use", format!("{t:08x}")), ("why", "twin_fits".into())]);
            note_crossfit(t);
            Some(t)
        }
        cac_core::fur::CrossFit::Apply => {
            log("takeover_fur_crossfit", &[("item", format!("{item:08x}")), ("use", format!("{item:08x}")), ("why", "no_fitting_twin_applied_anyway".into())]);
            note_crossfit(item);
            Some(item)
        }
    }
}

/// The loaded protagonist's body for the menu's "Fits my body" filter: 0 unknown, 1 male (Jason), 2 female (Lucia).
/// Written by the scene watcher, read by the UI thread.
pub static PLAYER_BODY: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The edited target's body for whole-body presets and the covering rule (owner 12-11): 0 = follow `PLAYER_BODY` (no
/// target chosen), 1 male, 2 female, 3 a person whose body is not known (no layer is added). Written by the UI thread.
pub static EDITED_BODY: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The `EDITED_BODY` code for the overlay's target: a person's body (`npc_body`: `Some(None)` unknown = 3), else the
/// lead copy's own body (12-14 partner diagnostic: Jason's copy was edited as Lucia, 0 = follow the played body, so the
/// still pose, twin pieces and covering rule all took the female body), else 0 = follow `PLAYER_BODY`.
pub fn edited_body_code(npc_body: Option<Option<cac_core::Gender>>, lead_body: Option<cac_core::Gender>) -> u8 {
    use cac_core::Gender;
    match (npc_body, lead_body) {
        (Some(Some(Gender::Male)), _) => 1,
        (Some(Some(Gender::Female)), _) => 2,
        (Some(_), _) => 3,
        (None, Some(Gender::Male)) => 1,
        (None, Some(Gender::Female)) => 2,
        (None, _) => 0,
    }
}

/// The edited target's body (see `EDITED_BODY`).
pub fn edited_body() -> Option<cac_core::Gender> {
    let b = match EDITED_BODY.load(std::sync::atomic::Ordering::Relaxed) {
        0 => PLAYER_BODY.load(std::sync::atomic::Ordering::Relaxed),
        b => b,
    };
    match b {
        1 => Some(cac_core::Gender::Male),
        2 => Some(cac_core::Gender::Female),
        _ => None,
    }
}

/// The title's own fit answer for every catalog item on the loaded body: filled a slice per scene tick on the title's
/// frame thread (`step`), read by the UI thread (`refused`) so "Fits my body" hides what the title would refuse
/// (owner, 2026-12-10: makeup listed for Jason but every one refused). States: 0 not asked yet, 1 fits, 2 refused.
pub struct FitTable {
    items: Vec<u32>,
    state: Vec<std::sync::atomic::AtomicU8>,
    /// The body type the answers are for (`u16::MAX` = none yet).
    mtype: std::sync::atomic::AtomicU16,
    cursor: std::sync::atomic::AtomicUsize,
    /// Bumped whenever answers change, so the UI rebuilds its filter only then.
    version: std::sync::atomic::AtomicU32,
}

/// Lookups per scene tick (500 ms): the whole catalog (~11.7k) in about 15 s.
pub const FIT_PER_TICK: usize = 400;

pub static FIT_TABLE: std::sync::OnceLock<FitTable> = std::sync::OnceLock::new();

impl FitTable {
    pub fn new(mut items: Vec<u32>) -> FitTable {
        use std::sync::atomic::*;
        items.sort_unstable();
        items.dedup();
        let state = items.iter().map(|_| AtomicU8::new(0)).collect();
        FitTable { items, state, mtype: AtomicU16::new(u16::MAX), cursor: AtomicUsize::new(0), version: AtomicU32::new(0) }
    }

    /// Asks `fit` about the next slice for body `mtype` (a new body starts over). `fit` = Some(fits) or None (no
    /// answer: the item stays unasked). Returns false when a lookup faulted (`Err`): the caller stops asking.
    pub fn step(&self, mtype: u8, fit: &mut dyn FnMut(u8, u32) -> Result<Option<bool>, ()>) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        if self.mtype.swap(u16::from(mtype), Relaxed) != u16::from(mtype) {
            for s in &self.state {
                s.store(0, Relaxed);
            }
            self.cursor.store(0, Relaxed);
            self.version.fetch_add(1, Relaxed);
        }
        let start = self.cursor.load(Relaxed);
        if start >= self.items.len() {
            return true;
        }
        let end = (start + FIT_PER_TICK).min(self.items.len());
        let mut changed = false;
        for i in start..end {
            match fit(mtype, self.items[i]) {
                Err(()) => return false,
                Ok(Some(f)) => {
                    self.state[i].store(if f { 1 } else { 2 }, Relaxed);
                    changed = true;
                }
                Ok(None) => {}
            }
        }
        self.cursor.store(end, Relaxed);
        if changed {
            self.version.fetch_add(1, Relaxed);
        }
        true
    }

    pub fn version(&self) -> u32 {
        self.version.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Sets one item's answer (an item added to the title's table after it was asked: add_items). False = not listed.
    pub fn set_answer(&self, item: u32, fits: bool) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let Ok(i) = self.items.binary_search(&item) else { return false };
        self.state[i].store(if fits { 1 } else { 2 }, Relaxed);
        self.version.fetch_add(1, Relaxed);
        true
    }

    /// The items the title refused for the current body.
    pub fn refused(&self) -> Vec<u32> {
        use std::sync::atomic::Ordering::Relaxed;
        self.items.iter().zip(&self.state).filter(|(_, s)| s.load(Relaxed) == 2).map(|(i, _)| *i).collect()
    }
}

pub fn body_of_model(key: u64) -> u8 {
    match key {
        0xfbf1_dae4_1545_b75d => 1,
        LUCIA_KEY => 2,
        _ => 0,
    }
}

/// The `PLAYER_BODY` code for a body marker type (`PlayerRead::mtype`: 0 = male marker, else female).
pub fn body_of_mtype(mtype: u8) -> u8 {
    if mtype == 0 { 1 } else { 2 }
}

/// NotReady answers retried before an item is skipped.
pub const TAKEOVER_NOT_READY_RETRIES: u32 = 4;
/// Base pieces put back per takeover tick (the title's equip queue turns away a burst).
pub const RESTORE_PER_TICK: usize = 16;
/// A new copy is dressed as the player before the first preview, for at most this many ticks (owner 12-10 r17p:
/// "default jason gets loaded still": the base went on 6 a tick and only between previews, so it never caught up).
pub const DRESS_TICKS: u16 = 24;
/// Longest a `rebase` waits for pswap to dress the player before the copy is taken anyway.
pub const REBASE_TIMEOUT_MS: u64 = 1500;
/// Refusals of one base piece before it is given up (about 15 s at the takeover's 500 ms tick).
pub const RESTORE_REFUSALS: u8 = 30;
/// Ticks a base piece may take to load before it is given up (about 15 s at the takeover's 500 ms tick).
pub const RESTORE_LOAD_TICKS: u8 = 30;

/// What the title's fit lookup said: Ok(Some(false)) skips the item, Ok(None) = unknown (tried anyway, BuildItemKey refuses
/// a misfit), Err = the lookup faulted (the takeover stops).
pub type FitAnswer = Result<Option<bool>, ()>;

fn piece(item: u32) -> Piece {
    Piece { item, pack: 0 }
}

/// Whether a readback that lacked the shown `item` (preview number `no`) takes the pinned pick back to the base: only
/// while the pick is that item, the readback is about the preview still on the copy (`preview_no`), and no other look is
/// in flight (a style change of the same item posts a new look; the older readback must not undo it).
fn not_drawn_revert(pinned: Option<u32>, item: u32, no: u32, preview_no: u32, job_in_flight: bool) -> bool {
    pinned == Some(item) && no == preview_no && !job_in_flight
}

fn item_or_dash(item: Option<u32>) -> String {
    item.map_or("-".into(), |i| format!("{i:08x}"))
}

fn copy_slots() -> Vec<(u32, u32)> {
    COPY_SLOTS.try_lock().map(|g| g.clone()).unwrap_or_default()
}

fn copy_slot(slots: &[(u32, u32)], item: u32) -> Option<u32> {
    slots.iter().find(|p| p.0 == item).map(|p| p.1).or_else(|| crate::people_slots::learned_slot(item))
}

fn is_cover(cat: &str) -> bool {
    UPPER_COVER.contains(&cat) || LOWER_COVER.contains(&cat)
}

fn bump(counts: &mut Vec<(u32, u8)>, item: u32) -> u8 {
    match counts.iter_mut().find(|(i, _)| *i == item) {
        Some((_, n)) => {
            *n += 1;
            *n
        }
        None => {
            counts.push((item, 1));
            1
        }
    }
}

impl Takeover {
    pub fn new(items: Vec<u32>, cycle_s: u32, resident_s: u32) -> Takeover {
        Takeover { items, capture_due: false, capture_skips: Vec::new(), idx: 0, cycle_ms: u64::from(cycle_s) * 1000, resident_ms: u64::from(resident_s) * 1000, target: None, phase: TPhase::Idle, worn_by_us: None, not_ready: 0, pinned: None, pick_id: 0, pick_told: true, asked: false, epoch: 1, session_of: None, seen: Vec::new(), baseline: Vec::new(), restore_failed: Vec::new(), restore_tries: Vec::new(), own_worn: Vec::new(), restore_refused: Vec::new(), restore_loading: Vec::new(), dressing: 0, shed: Vec::new(), ours: Vec::new(), undo: Vec::new(), redo: Vec::new(), base_vars: Vec::new(), pending_keep: None, displaced: Vec::new(), displaced_key: 0, preview_off: None, rebase_wait: None, pending_fn: crate::pswap::wears::dress_pending, installed_fn: || crate::pswap::INSTALLED.load(std::sync::atomic::Ordering::Acquire), start: Vec::new(), coll: false, coll_job: None, coll_applied: None, coll_seq: 0, coll_base_fails: 0, coll_dressed: false, coll_off: None, coll_stalled: false, coll_check: None, coll_pairs: None, single_off: None, whole_next: None, single_swap: Vec::new(), newest_on: Vec::new(), checked_new: Vec::new(), miss_pending: None, catalog: None, slot_seen: Vec::new(), preview_no: 0, colour_redone: None, recolour: None, last_grillz_rev: crate::grillz_logic::tint_revision(), last_grillz_reapply_ms: 0, misses: Vec::new(), dropped_new: Vec::new(), dropped_all: Vec::new(), unshown_new: Vec::new(), look_key: 0, target_key: 0, book: Vec::new(), pick_style: None, hat_hair: None, prefetched: None, shown: Modes::default(), parlor: None, parlor_target: false, parlor_refused: None, place: None }
    }

    /// The character the next stand-in edits (the look book's key; 0 = no book: start from what it wears). A stand-in
    /// taken under a key that has a page gets that page's base, Reset start and Undo / Redo back instead of a new start.
    pub fn set_look_key(&mut self, key: u64) {
        // what a kept item replaced belongs to that character: never put back onto another (0 = no stand-in, e.g. the
        // menu closed: the same character after it keeps its list)
        if key != 0 {
            if self.displaced_key != 0 && self.displaced_key != key {
                self.displaced.clear();
            }
            self.displaced_key = key;
        }
        self.look_key = key;
    }

    /// The parlor copy for this tick (None = none stands). A new copy (another ped or entity) clears an old refusal.
    pub fn set_parlor(&mut self, p: Option<ParlorStand>) {
        if let Some(n) = p.as_ref() {
            if self.parlor.as_ref().is_none_or(|o| (o.ped, o.ent) != (n.ped, n.ent)) {
                self.parlor_refused = None;
            }
        }
        self.parlor = p;
    }

    /// The tattoo place lookup (the DLL's catalog).
    pub fn set_place(&mut self, f: PlaceFn) {
        self.place = Some(f);
    }

    /// Why the parlor copy is not dressed (sticky for that copy), None = it may be.
    pub fn parlor_refused(&self) -> Option<&str> {
        self.parlor_refused.as_deref()
    }

    /// The takeover holds a look book page for the edited lead (or edits them now): only then may the parlor copy
    /// stand in, so Keep, Undo and Wear write the lead's book and never take Mandy's own look as a base.
    pub fn parlor_book_ready(&self) -> bool {
        let k = self.look_key;
        k != 0 && ((self.target.is_some() && self.target_key == k && !self.baseline.is_empty()) || self.look_page(k).is_some_and(|p| !p.baseline.is_empty()))
    }

    /// An item's category as the takeover knows it (catalog, else a slot the dress link answered).
    pub fn category(&self, item: u32) -> Option<String> {
        self.known_cat(item)
    }

    /// The current target's look into its page (no page for key 0).
    fn stash(&mut self) {
        let k = self.target_key;
        if k == 0 || self.target.is_none() {
            return;
        }
        // a refused parlor copy holds no lead's look (its base may be its own): nothing of it goes into the book
        if self.parlor_target && self.parlor_refused.is_some() {
            return;
        }
        let st = LookState { baseline: self.baseline.clone(), start: self.start.clone(), undo: self.undo.clone(), redo: self.redo.clone(), base_vars: self.base_vars.clone(), displaced: self.displaced.clone() };
        match self.book.iter_mut().find(|(key, _)| *key == k) {
            Some(e) => e.1 = st,
            None => self.book.push((k, st)),
        }
    }

    /// A key's page, if it has one (tests and the menu's status).
    pub fn look_page(&self, key: u64) -> Option<&LookState> {
        self.book.iter().find(|(k, _)| *k == key).map(|(_, s)| s)
    }

    fn plan_dressing(&mut self, whole: bool, log: &mut dyn FnMut(&str, &[(&str, String)])) {
        self.dressing = if !whole && self.baseline != self.own_worn { DRESS_TICKS } else { 0 };
        if self.dressing > 0 {
            log("takeover_dressing", &[("base", self.baseline.len().to_string()), ("own", self.own_worn.len().to_string()), ("mode", "per_piece".into())]);
        }
    }

    pub fn menu_opened(&mut self) {
        self.book.clear();
        self.idx = self.items.len();
        self.begin_session();
        self.session_of = self.target.map(|who| self.identity(who));
    }

    fn identity(&self, who: (usize, u32)) -> (u64, usize, u32) {
        if self.look_key != 0 { (self.look_key, 0, 0) } else { (0, who.0, who.1) }
    }

    pub fn bind_session(&mut self, stand: Option<&StandIn>) {
        let Some(stand) = stand else { return };
        let identity = self.identity((stand.ped, stand.ent));
        if self.session_of.is_some_and(|previous| previous != identity) {
            self.begin_session();
        }
        self.session_of = Some(identity);
    }

    pub fn session(&self) -> u32 {
        if self.stopped() || self.session_of.is_none() { 0 } else { self.epoch }
    }

    pub fn take_seen(&mut self) -> Vec<(u32, Seen)> {
        std::mem::take(&mut self.seen)
    }

    fn begin_session(&mut self) {
        self.drop_asks(Seen::Stale);
        self.pick_style = None;
        self.preview_off = None;
        self.epoch = self.epoch.wrapping_add(1).max(1);
        self.session_of = None;
    }

    fn answer(&mut self, id: u32, seen: Seen) {
        if id != 0 {
            self.seen.push((id, seen));
        }
    }

    fn tell_pick(&mut self, seen: Seen) {
        if !self.pick_told {
            self.pick_told = true;
            self.answer(self.pick_id, seen);
        }
    }

    fn drop_pick(&mut self, seen: Seen) {
        self.tell_pick(seen);
        self.pinned = None;
        self.pick_id = 0;
    }

    fn drop_keep(&mut self, seen: Seen) {
        if let Some((_, _, id)) = self.pending_keep.take() {
            self.answer(id, seen);
        }
    }

    fn drop_asks(&mut self, seen: Seen) {
        self.drop_pick(seen);
        self.drop_keep(seen);
    }

    fn keep_on_pick(&self) -> bool {
        self.pending_keep.is_some_and(|k| Some(k.0) == self.pinned)
    }

    fn style_of(&self, item: u32) -> u32 {
        self.pick_style.filter(|(i, _)| *i == item).map_or(0, |s| s.1)
    }

    fn refuse_pick(&mut self) {
        if self.keep_on_pick() {
            self.drop_keep(Seen::Refused);
        }
        self.drop_pick(Seen::Refused);
    }

    fn finish_keep(&mut self, item: u32, seen: Seen) {
        self.drop_pick(if self.pinned == Some(item) && seen == Seen::Kept { Seen::Shown } else { Seen::Replaced });
        self.drop_keep(seen);
        self.phase = TPhase::Idle;
    }

    fn base_changed(&mut self) {
        self.forget_restores();
        self.drop_asks(Seen::Replaced);
        self.phase = TPhase::Idle;
    }

    fn redress(&mut self) {
        self.coll_applied = None;
        self.coll_dressed = false;
        self.coll_pairs = None;
    }

    fn leave_target(&mut self) {
        self.phase = TPhase::Idle;
        self.not_ready = 0;
        self.drop_look();
    }

    fn drop_look(&mut self) {
        self.coll_job = None;
        self.coll_applied = None;
        self.coll_check = None;
        self.coll_pairs = None;
        self.single_swap.clear();
    }

    fn put_on(&mut self, item: u32, who: (usize, u32)) {
        self.worn_by_us = Some((item, who));
        if !self.ours.contains(&item) {
            self.ours.push(item);
        }
    }

    fn skip_wear(&mut self, item: u32) {
        note_wear_refused(item);
        if self.capture_skips.len() < 32 {
            self.capture_skips.push(item);
        }
    }

    fn now_showing(&mut self, item: u32, now: u64) {
        self.capture_due = true;
        self.not_ready = 0;
        self.phase = TPhase::Showing { item, since: now, equipped: now, reequips: 0 };
        self.tell_pick(Seen::Shown);
    }

    fn cycle_done(&mut self, since: u64, now: u64) -> bool {
        let done = self.pinned.is_none() && now.saturating_sub(since) >= self.cycle_ms;
        if done {
            self.idx += 1;
            self.phase = TPhase::Idle;
        }
        done
    }

    fn cycle_pick(&mut self, mtype: u8, fit: &mut dyn FnMut(u8, u32) -> FitAnswer, log: &mut dyn FnMut(&str, &[(&str, String)])) -> Option<u32> {
        let first = self.idx;
        while let Some(&item) = self.items.get(self.idx) {
            match fit(mtype, item) {
                Err(()) => {
                    self.stop("fault", log);
                    return None;
                }
                Ok(Some(false)) => self.idx += 1,
                Ok(_) => return Some(item),
            }
        }
        if first == 0 {
            self.stop("no_item_fits", log);
        }
        None
    }

    fn request_preview(&mut self, item: u32, now: u64, game: &mut dyn Game, log: &mut dyn FnMut(&str, &[(&str, String)])) {
        match game.request(piece(item)) {
            Ok(()) => {
                self.not_ready = 0;
                self.phase = TPhase::Requesting { item, since: now };
                self.restore_tries.clear();
            }
            Err(e) => self.failed(item, "request", e, log),
        }
    }

    fn preview(&mut self, item: u32, now: u64, s: &StandIn, dress: &mut dyn DressLink, log: &mut dyn FnMut(&str, &[(&str, String)])) {
        self.not_ready = 0;
        self.phase = TPhase::Requesting { item, since: now };
        self.preview_no = self.preview_no.wrapping_add(1);
        self.coll_post(now, Some(item), Post::Change, s, dress, log)
    }

    fn take_mat_dirty(&self) -> bool {
        self.coll_job.is_none() && MAT_OVERRIDE_DIRTY.swap(false, std::sync::atomic::Ordering::AcqRel)
    }

    fn grillz_due(&self, now: u64) -> Option<u64> {
        let rev = crate::grillz_logic::tint_revision();
        (rev != self.last_grillz_rev && self.coll_job.is_none() && now.saturating_sub(self.last_grillz_reapply_ms) >= 120).then_some(rev)
    }

    fn grillz_redo(&mut self, item: u32, rev: u64, now: u64, log: &mut dyn FnMut(&str, &[(&str, String)])) {
        self.last_grillz_reapply_ms = now;
        log("takeover_grillz_tint_reapply", &[("item", format!("{item:08x}")), ("rev", rev.to_string())]);
        self.whole_next = Some("grillz_tint");
    }

    fn forget_restores(&mut self) {
        self.restore_failed.clear();
        self.restore_tries.clear();
        self.restore_refused.clear();
        self.restore_loading.clear();
    }

    fn idle_redress(&mut self, now: u64, s: &StandIn, log: &mut dyn FnMut(&str, &[(&str, String)])) -> Option<(Option<u32>, Post)> {
        if let Some(rev) = self.grillz_due(now) {
            self.last_grillz_rev = rev;
            if let Some(g) = s.worn.as_ref().and_then(|w| w.iter().copied().find(|&it| crate::grillz_logic::is_recolorable_grill(it))) {
                self.grillz_redo(g, rev, now, log);
                return Some((Some(g), Post::Again));
            }
        }
        let updo = capture_updo_on();
        if self.pinned.is_none() && updo != self.shown.capture_updo && self.coll_job.is_none() {
            log("takeover_updo", &[("on", updo.to_string())]);
            return Some((None, Post::Change));
        }
        None
    }

    fn fit_pick(&mut self, item: u32, mtype: u8, fit: &mut dyn FnMut(u8, u32) -> FitAnswer, log: &mut dyn FnMut(&str, &[(&str, String)])) -> Option<u32> {
        // an add-on preset or an outfit is no item: nothing for the title's fit lookup; virtual add-on cards check their anchor
        let female = match edited_body() {
            Some(cac_core::Gender::Female) => Some(true),
            Some(cac_core::Gender::Male) => Some(false),
            _ => None,
        };
        let mut item = match female.filter(|_| !is_whole_look(item)) {
            Some(f) => hair_rig(fur_rig(item, f, log), f, log),
            None => item,
        };
        let bypass_fit = is_whole_look(item) || self.known_cat(item).is_some_and(|c| matches!(c.as_str(), "Lipstick" | "Eyeshadow" | "Eyeliner" | "Blush" | "Brows" | "Lashes" | "Makeup" | "Fingernails" | "Toenails" | "Nails" | "Grills"));
        let fits = if bypass_fit { Ok(None) } else { fit(mtype, cac_core::addon::fit_anchor(item)) };
        let Ok(fits) = fits else {
            self.stop("fault", log);
            return None;
        };
        if fits == Some(false) {
            let Some(use_item) = fur_misfit(item, mtype, fit, log) else {
                log("takeover_misfit", &[("item", format!("{item:08x}")), ("mtype", mtype.to_string())]);
                self.skip_wear(item);
                self.refuse_pick();
                return None;
            };
            item = use_item;
        }
        Some(item)
    }

    fn show(&mut self, id: u32, item: u32, var: u32, told: bool) {
        let current = self.phase.item();
        let old = self.style_of(item);
        if self.keep_on_pick() && self.pinned != Some(item) {
            self.drop_keep(Seen::Replaced);
        }
        self.drop_pick(Seen::Replaced);
        self.pick_style = (var != 0).then_some((item, var));
        self.pinned = Some(item);
        self.pick_id = id;
        self.pick_told = told;
        if current != Some(item) || old != var {
            self.phase = TPhase::Idle;
            self.not_ready = 0;
        } else if matches!(self.phase, TPhase::Showing { .. }) {
            self.tell_pick(Seen::Shown);
        }
    }

    /// The catalog's category lookup for slot replacement, tattoo stripping and Keep.
    pub fn set_catalog(&mut self, f: CategoryFn) {
        self.catalog = Some(f);
    }

    /// Items the takeover could not wear (skipped, misfit, dropped) since the last call, for the menu's WORN badge.
    pub fn take_wear_refused() -> Vec<u32> {
        std::mem::take(&mut *WEAR_REFUSED.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// Items found dropped since the last call (missing from the worn list after DROPPED_AFTER separate previews).
    /// Each with the body it was dropped on (`body_byte`): a piece refused on one body stays on the other.
    pub fn take_dropped(&mut self) -> Vec<(u32, u8)> {
        std::mem::take(&mut self.dropped_new)
    }

    /// Fur items (or any crossfit apply) the title did not show on a body since the last call: marked in the menu, never
    /// hidden (owner 12-11 run 37: "Why are items disappearing from the menu").
    pub fn take_unshown(&mut self) -> Vec<(u32, u8)> {
        std::mem::take(&mut self.unshown_new)
    }

    /// An item's category: the catalog's, else one the dress link answered earlier.
    fn known_cat(&self, item: u32) -> Option<String> {
        let cat = self.catalog.as_ref().and_then(|f| f(item));
        if let Some(ref c) = cat {
            if c != "People's Pieces" {
                return cat;
            }
        }
        worn_piece_category(item)
            .or_else(|| self.slot_seen.iter().find(|(i, _)| *i == item).map(|(_, c)| c.clone()))
            .or(cat)
    }

    /// The look for `item` over the base: catalog first, then the dress link's slot (remembered for Keep).
    fn compose(&mut self, item: Option<u32>, modes: Modes, mtype: u8, dress: &mut dyn DressLink) -> Composed {
        // the parlor copy: Mandy's clean look plus Lucia's tattoos and the preview (Lucia's base itself is never put on
        // Mandy); a bikini piece over the preview's place off for this look only
        let parlor = self.parlor_target;
        if let Some(p) = self.parlor.as_ref().filter(|_| parlor) {
            let display = crate::parlor_logic::display_base(&p.base, &self.baseline, &mut |i| self.known_cat(i));
            let clear = PARLOR_CAPTURE.load(std::sync::atomic::Ordering::Relaxed);
            let place = item.and_then(|i| self.place.as_ref().and_then(|f| f(i)));
            return crate::parlor_logic::mandy_look(&display, item, clear, p, place, &mut |i| self.known_cat(i));
        }
        let base = self.baseline.clone();
        let body = edited_body();
        let female = body == Some(cac_core::Gender::Female);
        let mut seen: Vec<(u32, String)> = Vec::new();
        let catalog = self.catalog.as_ref();
        let cat_of = |i: u32| catalog.and_then(|f| f(i)).or_else(|| worn_piece_category(i));
        let c = compose_look(&base, item, true, &mut |i| {
            if let Some(c) = cat_of(i) {
                return Some(c);
            }
            let c = dress.category(mtype, i).map(|c| format!("slot:{c:x}"))?;
            seen.push((i, c.clone()));
            Some(c)
        });
        let mut c = c;
        // a woman's torso, back or arm tattoo preview: her chest stays covered, parlor style
        if female {
            let top_area = item.and_then(cat_of).is_some_and(|pc| tattoo_strip(&pc).contains(&"T-Shirts & Tops") && pc.ends_with(" Tattoos"));
            let has_bra = c.look.iter().any(|&i| cat_of(i).as_deref() == Some("Bras & Bikini Tops"));
            if top_area && !has_bra && !c.look.contains(&PARLOR_BRA) {
                c.look.push(PARLOR_BRA);
                c.look.sort_unstable();
            }
        }
        // External add-on tab strip mode: strip clothing while on the add-on tab without altering base
        if modes.addon_tab {
            let mut strip_cat = |i: u32| strip_category(i, catalog, &mut seen, &self.slot_seen, mtype, &mut *dress);
            addon_tab_look(&mut c, &mut strip_cat);
        } else if modes.parlor {
            // parlor mode (the Tattoos tab, the capture's tattoo block): every shown look the parlor's, once per mode
            let clear = PARLOR_CAPTURE.load(std::sync::atomic::Ordering::Relaxed);
            // her clothes come off only once Mandy's bikini can go on (else she would show bare, owner 12-13)
            let cover_ok = !female || crate::pack_hold::parlor_cover_known();
            // a piece the catalog does not know goes by the worn slot the dress link answered (run 38, 12-11: "it also
            // isn't removing mask"): masks, hats, glasses and gloves come off too
            let mut strip_cat = |i: u32| strip_category(i, catalog, &mut seen, &self.slot_seen, mtype, &mut *dress);
            if cover_ok {
                parlor_look(&mut c, female, clear, item, &mut strip_cat);
            } else {
                crate::probe_live::emit_ext("parlor_wait", &[("why", "mandy_bikini_not_known_yet".into())]);
            }
        } else if modes.mask_hide_tab && !item.is_some_and(|i| cac_core::mat_override::preset_of(i).is_some()) {
            let mut strip_cat = |i: u32| strip_category(i, catalog, &mut seen, &self.slot_seen, mtype, &mut *dress);
            mask_hide_look(&mut c, &mut strip_cat);
        } else if modes.capture_updo && female {
            let mut strip_cat = |i: u32| strip_category(i, catalog, &mut seen, &self.slot_seen, mtype, &mut *dress);
            let mut dropped = Vec::new();
            c.look.retain(|&i| {
                let is_hair = i != PARLOR_UPDO && strip_cat(i).as_deref() == Some("Hairstyles");
                if is_hair {
                    dropped.push(i);
                }
                !is_hair
            });
            if !dropped.is_empty() || !c.look.contains(&PARLOR_UPDO) {
                c.stripped.extend(dropped);
                c.look.push(PARLOR_UPDO);
                c.look.sort_unstable();
                c.look.dedup();
                c.stripped.sort_unstable();
                c.stripped.dedup();
            }
        }
        // a strip (or replacing a covering garment) never leaves the character unclothed (except on an add-on tab)
        if !modes.addon_tab {
            let pc = item.and_then(cat_of);
            cover_bare(&mut c, pc.as_deref(), body, &mut |i| cat_of(i));
        }
        for (i, c) in seen {
            if !self.slot_seen.iter().any(|(x, _)| *x == i) {
                if self.slot_seen.len() >= 4096 {
                    self.slot_seen.clear();
                }
                self.slot_seen.push((i, c));
            }
        }
        // extension-managed body layers covered by clothing are left out of what is drawn; base keeps them
        let (shown, hidden) = hide_covered(&c.look, &mut |i| self.known_cat(i));
        c.look = shown;
        c.stripped.extend(hidden);
        c.stripped.sort_unstable();
        c
    }

    pub fn wear_look(&self) -> (Vec<u32>, Vec<(u32, u32)>) {
        let pieces = hide_covered(&self.baseline, &mut |i| self.known_cat(i)).0;
        let variants = self.post_vars_for(&pieces, None);
        (pieces, variants)
    }

    /// Replaces the cycle list (the default list narrowed to the loaded body); preserves a cleared/stopped cycle.
    pub fn use_items(&mut self, items: &[u32]) {
        if self.items != items && !items.is_empty() {
            let ended = self.idx >= self.items.len();
            self.items = items.to_vec();
            self.idx = if ended { self.items.len() } else { 0 };
        }
    }

    /// The copy's base look: the player's outfit with every keep applied (what Wear puts on the player).
    pub fn baseline(&self) -> &[u32] {
        &self.baseline
    }

    /// The variants a kept outfit gave the base's pieces (Wear dresses the player with them).
    pub fn base_vars(&self) -> &[(u32, u32)] {
        &self.base_vars
    }

    /// A new base (undoable): the old `(baseline, base_vars, displaced)` goes on the undo list, redo is cleared.
    fn push_base_with_displaced(&mut self, look: Vec<u32>, vars: Vec<(u32, u32)>, displaced: Vec<DisplacedEntry>) {
        let old = (
            std::mem::replace(&mut self.baseline, look),
            std::mem::replace(&mut self.base_vars, vars),
            std::mem::replace(&mut self.displaced, displaced),
        );
        self.undo.push(old);
        self.redo.clear();
    }

    /// A new base (undoable) preserving the current `displaced` list.
    fn push_base(&mut self, look: Vec<u32>, vars: Vec<(u32, u32)>) {
        let displaced = self.displaced.clone();
        self.push_base_with_displaced(look, vars, displaced);
    }

    /// The variants for a posted look: the previewed outfit's own first, then the base's.
    fn look_vars(&self, item: Option<u32>) -> Vec<(u32, u32)> {
        let mut v = item.filter(|i| cac_core::outfits::is_outfit(*i)).and_then(crate::outfits_logic::outfit_pairs).unwrap_or_default();
        // the parlor copy: her bikini pieces in their own variants
        if let Some(p) = self.parlor.as_ref().filter(|_| self.parlor_target) {
            v.extend(p.vars.iter().copied());
        }
        v.extend(self.base_vars.iter().copied());
        v
    }

    /// Everything a posted look's pairs take from the takeover (`look_style_vars`): the hat's hair, the previewed
    /// piece's style, the previewed outfit's and the base's own variants.
    fn post_vars_for(&self, look: &[u32], item: Option<u32>) -> Vec<(u32, u32)> {
        let preview = self.pick_style.filter(|(i, _)| Some(*i) == item);
        let none = |_: u32| false;
        let hat: &dyn Fn(u32) -> bool = match &self.hat_hair {
            Some(f) => f.as_ref(),
            None => &none,
        };
        look_style_vars(look, preview, &self.look_vars(item), &mut |i| self.known_cat(i), hat)
    }

    /// Hair items with the hidden hat variant (from the style table): a look with headwear hides them (`look_style_vars`).
    pub fn set_hat_hair(&mut self, f: HatHairFn) {
        self.hat_hair = Some(f);
    }

    pub fn stopped(&self) -> bool {
        matches!(self.phase, TPhase::Stopped(_))
    }

    /// The shown pick's one colour re-apply is due (fur or DK black-prone item, worn, ~1 s on, not yet done).
    fn colour_due(&self, item: u32, gone: bool, shown_ms: u64) -> bool {
        cac_core::fur::colour_reapply_due(item, is_fur(item), gone, shown_ms, self.colour_redone == Some((item, self.preview_no)))
    }

    fn stop(&mut self, why: &'static str, log: &mut dyn FnMut(&str, &[(&str, String)])) {
        self.drop_asks(Seen::Stale);
        self.phase = TPhase::Stopped(why);
        log("takeover_stopped", &[("reason", why.into())]);
    }

    /// A failed call: a fault stops the takeover, a short run of NotReady is retried in place, anything else skips
    /// the item.
    fn failed(&mut self, item: u32, at: &str, e: GameError, log: &mut dyn FnMut(&str, &[(&str, String)])) {
        match e {
            GameError::Fault(_) => self.stop("fault", log),
            GameError::NotReady if self.not_ready < TAKEOVER_NOT_READY_RETRIES => self.not_ready += 1,
            e => {
                log("takeover_skip", &[("item", format!("{item:08x}")), ("at", at.into()), ("why", format!("{e:?}"))]);
                self.skip_wear(item);
                if self.pinned == Some(item) || (self.pinned.is_some() && self.phase.item() == Some(item)) {
                    self.refuse_pick();
                }
                self.not_ready = 0;
                self.idx += 1;
                self.phase = TPhase::Idle;
            }
        }
    }

    pub fn rebase(&mut self, log: &mut dyn FnMut(&str, &[(&str, String)])) {
        if self.stopped() {
            return;
        }
        self.begin_session();
        self.book.clear();
        self.target = None;
        self.target_key = 0;
        self.worn_by_us = None;
        self.redress();
        self.phase = TPhase::Idle;
        self.rebase_wait = Some(None);
        log("takeover_rebase_asked", &[("key", format!("0x{:x}", self.look_key))]);
    }

    pub fn apply(&mut self, ask: Ask, worn: Option<&[u32]>, log: &mut dyn FnMut(&str, &[(&str, String)])) {
        let Ask { id, epoch, op } = ask;
        if epoch != self.epoch || self.stopped() {
            return self.answer(id, Seen::Stale);
        }
        match op {
            fitting::Op::Show { item, style } => {
                self.asked = true;
                self.show(id, item, style, false);
            }
            fitting::Op::Clear(owner) => {
                self.asked = true;
                self.idx = self.items.len();
                let mine = self.pinned.is_some() && owner.is_none_or(|o| o == self.pick_id);
                match self.pending_keep.filter(|k| Some(k.0) == self.pinned).map(|k| k.2) {
                    Some(keep) if mine => {
                        self.tell_pick(Seen::Replaced);
                        self.pick_id = keep;
                        self.pick_told = true;
                        self.answer(id, Seen::Clean);
                    }
                    _ if mine => {
                        self.drop_pick(Seen::Replaced);
                        self.not_ready = 0;
                        self.phase = TPhase::Idle;
                        self.answer(id, Seen::Off);
                        log("takeover_clear", &[("id", id.to_string())]);
                    }
                    _ => self.answer(id, Seen::Clean),
                }
            }
            _ if self.target.is_none() => self.answer(id, Seen::Stale),
            fitting::Op::Refresh => {
                self.redress();
                self.phase = TPhase::Idle;
            }
            fitting::Op::KindChange(off, on) => {
                let (b, v) = base_after_kind_change(&self.baseline, &self.base_vars, &off, &on);
                if b != self.baseline || v != self.base_vars {
                    self.push_base(b, v);
                }
                self.newest_on = on.iter().map(|(i, _)| *i).collect();
                self.base_changed();
                let on_ids: Vec<u32> = on.iter().map(|(i, _)| *i).collect();
                log("takeover_kind_change", &[("off", off.len().to_string()), ("on", on.len().to_string()), ("base", self.baseline.len().to_string()), ("on_ids", item_list(&on_ids))]);
            }
            fitting::Op::Keep { item, style, combine } => {
                self.asked = true;
                if self.pinned != Some(item) || self.style_of(item) != style {
                    self.show(id, item, style, true);
                }
                self.drop_keep(Seen::Replaced);
                self.pending_keep = Some((item, combine, id));
                // on the copy now is enough: whether our preview put it there or it came back by itself (run 05: no
                // keep ever landed while the preview had moved on to the next pick)
                let landed = worn.is_some_and(|w| pick_on_copy(&self.phase, item, w));
                // a repeated Keep of the outfit that is already the base changes nothing (its card shows worn)
                // (only when the base is that outfit alone: with other pieces over it, the card puts the outfit back whole;
                // owner 12-16: a one-outfit character could never get its outfit back)
                if cac_core::outfits::is_outfit(item)
                    && crate::outfits_logic::worn_outfits(&crate::outfits_logic::snapshot().1, &self.baseline).contains(&item)
                    && crate::outfits_logic::outfit_pairs(item).is_some_and(|p| self.baseline.iter().all(|b| p.iter().any(|(i, _)| i == b) || is_model_anatomy_piece(*b)))
                {
                    self.finish_keep(item, Seen::Kept);
                    log("outfit_keep_noop", &[("outfit", format!("{item:08x}")), ("base", self.baseline.len().to_string())]);
                    return;
                }
                log("takeover_cmd", &[("keep", format!("{item:08x}")), ("combine", combine.to_string()), ("on_copy", landed.to_string()), ("ours", self.worn_by_us.map_or("-".into(), |(i, _)| format!("{i:08x}")))]);
                if landed {
                    self.keep(item, combine, worn.unwrap_or_default(), log);
                }
            }
            fitting::Op::ApplyLook(raw_items, mut vars) => {
                let copy_slots = copy_slots();
                let slot_of = |item: u32| copy_slot(&copy_slots, item);
                let is_eye_piece = |item: u32| slot_of(item).is_some_and(|s| EYE_SLOTS.contains(&s)) || crate::add_items_logic::is_eye_child(item);
                let anatomy = |item: u32| slot_of(item).is_some_and(|s| MODEL_ANATOMY_SLOTS.contains(&s)) || (self.catalog.is_some() && self.known_cat(item).is_none() && !is_eye_piece(item));
                let mut items: Vec<u32> = Vec::with_capacity(raw_items.len());
                for i in raw_items {
                    if i == 0 || (0xB0D1_0001..=0xB0D1_0003).contains(&i) {
                        continue;
                    }
                    if !anatomy(i) && !items.contains(&i) {
                        items.push(i);
                    }
                }
                if items.is_empty() {
                    log("takeover_apply_look_empty", &[]);
                    return;
                }
                let look_has_eye = items.iter().any(|&i| is_eye_piece(i));
                for &b in &self.baseline {
                    if items.contains(&b) {
                        continue;
                    }
                    if !anatomy(b) && !(is_eye_piece(b) && !look_has_eye) {
                        continue;
                    }
                    items.push(b);
                    if !vars.iter().any(|(i, _)| *i == b) {
                        if let Some(&v) = self.base_vars.iter().find(|(i, _)| *i == b) {
                            vars.push(v);
                        }
                    }
                }
                if !copy_slots.is_empty() {
                    let _ = crate::fitness::preserve_fitness_slot(&copy_slots, &mut items);
                }
                if !crate::addon_host::is_loaded() {
                    cover_bare_pieces(&mut items, edited_body(), &mut |i| self.known_cat(i));
                }
                vars.retain(|(i, v)| *v != 0 && !(0xB0D1_0001..=0xB0D1_0003).contains(i) && items.contains(i));
                self.push_base_with_displaced(items, vars, Vec::new());
                self.base_changed();
                self.preview_off = None;
                self.whole_next = Some("saved_look");
                log("takeover_apply_look", &[("base", self.baseline.len().to_string()), ("vars", self.base_vars.len().to_string())]);
            }
            fitting::Op::PreviewOff(item) => {
                self.preview_off = item;
                log("takeover_preview_off", &[("item", item_or_dash(item))]);
            }
            fitting::Op::Remove(item) => {
                self.preview_off = None;
                // a worn piece taken off: strip it and leave it removed (undoable); never put back
                // previously displaced items, and fall back to parlor underwear only if bare.
                if self.baseline.contains(&item) {
                    let mut b = self.baseline.clone();
                    b.retain(|x| *x != item);
                    let vars: Vec<(u32, u32)> = self.base_vars.iter().copied().filter(|(i, _)| *i != item).collect();
                    let mut displaced = self.displaced.clone();
                    displaced.retain(|d| d.0 != item);
                    let removed_cover = self.known_cat(item).as_deref().is_some_and(is_cover) || matches!(item, PARLOR_BRIEF_F | PARLOR_BRIEF_M | PARLOR_BRA);
                    if removed_cover && !addon_tab_on() {
                        cover_bare_pieces(&mut b, edited_body(), &mut |i| self.known_cat(i));
                    }
                    self.push_base_with_displaced(b, vars, displaced);
                    self.base_changed();
                }
                log("takeover_remove", &[("item", format!("{item:08x}")), ("base", self.baseline.len().to_string())]);
            }
            fitting::Op::Reset => {
                if self.baseline != self.start || !self.base_vars.is_empty() {
                    self.push_base_with_displaced(self.start.clone(), Vec::new(), Vec::new());
                } else {
                    self.displaced.clear();
                }
                self.base_changed();
                // Reset is the one base change dressed whole (owner 12-12): the copy goes back to its start cleanly
                self.whole_next = Some("reset");
                log("takeover_reset", &[("base", self.baseline.len().to_string())]);
            }
            fitting::Op::Worn => {
                self.start = self.baseline.clone();
                log("takeover_worn_start", &[("base", self.baseline.len().to_string())]);
            }
            fitting::Op::Undo | fitting::Op::Redo => {
                let undo = op == fitting::Op::Undo;
                let (from, to) = if undo { (&mut self.undo, &mut self.redo) } else { (&mut self.redo, &mut self.undo) };
                let Some((b, v, d)) = from.pop() else { return };
                to.push((std::mem::replace(&mut self.baseline, b), std::mem::replace(&mut self.base_vars, v), std::mem::replace(&mut self.displaced, d)));
                self.base_changed();
                log(if undo { "takeover_undo" } else { "takeover_redo" }, &[("base", self.baseline.len().to_string())]);
            }
        }
    }

    /// The kept look becomes the base: the composed look (the item in place of the base items of its slot group,
    /// nothing stripped for a tattoo), never the worn readback (run 11: the readback still held the replaced piece and
    /// the title kept drawing it). Combine: the base with the item added, nothing replaced.
    fn keep(&mut self, item: u32, combine: bool, _worn: &[u32], log: &mut dyn FnMut(&str, &[(&str, String)])) {
        // a whole outfit is kept whole: held A combines nothing into it
        let outfit = cac_core::outfits::is_outfit(item);
        let combine = combine && !outfit;
        if outfit && crate::outfits_logic::outfit_pairs(item).is_none() {
            self.finish_keep(item, Seen::Refused);
            log("outfit_skip", &[("outfit", format!("{item:08x}")), ("why", "keep_not_in_table".into())]);
            return;
        }
        // the wear style chosen for this item in the menu (0: none chosen, the item keeps its own)
        let style = self.style_of(item);
        // a kept piece in another style: the base keeps its pieces, the piece's variant changes (undoable)
        if item != 0 && style != 0 && !outfit && self.baseline.contains(&item) && !self.base_vars.contains(&(item, style)) {
            let mut vars: Vec<(u32, u32)> = vec![(item, style)];
            vars.extend(self.base_vars.iter().copied().filter(|(i, _)| *i != item));
            let base = self.baseline.clone();
            self.push_base(base, vars);
            self.worn_by_us = None;
            self.finish_keep(item, Seen::Kept);
            log("takeover_keep_style", &[("item", format!("{item:08x}")), ("var", format!("{style:08x}"))]);
            return;
        }
        // a keep of what the base already holds changes nothing and leaves no undo step (run 12: five keeps of one
        // mask needed five Undos)
        if item != 0 && self.baseline.contains(&item) {
            self.worn_by_us = None;
            self.finish_keep(item, Seen::Kept);
            log("takeover_keep_already", &[("item", format!("{item:08x}"))]);
            return;
        }
        let (mut base, replaced) = if combine {
            let mut b = self.baseline.clone();
            let mut removed = Vec::new();
            if item != 0 {
                let copy_slots = copy_slots();
                let slot_of = |id: u32| copy_slot(&copy_slots, id);
                if let Some(item_slot) = slot_of(item) {
                    b.retain(|&x| {
                        if x != item && slot_of(x) == Some(item_slot) {
                            removed.push(x);
                            false
                        } else {
                            true
                        }
                    });
                } else if let Some(item_cat) = self.known_cat(item) {
                    if !is_tattoo_category(&item_cat) && !cac_core::addon::is_addon_category(&item_cat) {
                        b.retain(|&x| {
                            if x != item && self.known_cat(x).as_deref() == Some(item_cat.as_str()) {
                                removed.push(x);
                                false
                            } else {
                                true
                            }
                        });
                    }
                }
                if !b.contains(&item) {
                    b.push(item);
                }
            }
            (b, removed)
        } else {
            let base = self.baseline.clone();
            let mut c = compose_look(&base, Some(item), false, &mut |i| self.known_cat(i));
            if item != 0 && !outfit {
                let copy_slots = copy_slots();
                let slot_of = |id: u32| copy_slot(&copy_slots, id);
                let item_slot = slot_of(item);
                let item_cat = self.known_cat(item);
                let cover: &[&str] = match item_cat.as_deref() {
                    Some("Bras & Bikini Tops") => &TATTOO_STRIP_TOP,
                    Some("Underwear" | "Bikini Bottoms & Leggings") => &UNDERWEAR_STRIP_LOWER,
                    _ => &[],
                };
                c.look.retain(|&x| {
                    if x == item {
                        return true;
                    }
                    if item_slot.is_some() && slot_of(x) == item_slot {
                        c.replaced.push(x);
                        return false;
                    }
                    if !cover.is_empty() {
                        let xc = self.known_cat(x);
                        let covered = xc.as_deref().is_some_and(|k| cover.contains(&k) || slot_covers(cover, k))
                            || (cover == &TATTOO_STRIP_TOP && slot_of(x).is_some_and(|s| TOP_COVER_SLOTS.contains(&s)));
                        if covered {
                            c.replaced.push(x);
                            return false;
                        }
                    }
                    true
                });
            }
            (c.look, c.replaced)
        };
        let mut restored_vars: Vec<(u32, u32)> = Vec::new();
        let mut displaced = self.displaced.clone();
        if !combine && !addon_tab_on() {
            let is_addon_item = self.known_cat(item).is_some_and(|c| cac_core::addon::is_addon_category(&c));
            if !is_addon_item {
                for op in replaced.iter().copied().filter(|&i| self.known_cat(i).as_deref().is_some_and(|k| ONE_PIECE.contains(&k))) {
                    if let Some(k) = displaced.iter().position(|d| d.0 == op) {
                        let (_, pieces, old_vars) = displaced.remove(k);
                        let put = put_back(&mut base, &pieces, &mut |i| self.known_cat(i));
                        restored_vars.extend(old_vars.iter().copied().filter(|(i, _)| put.contains(i)));
                    }
                }
                if replaced.iter().any(|&i| self.known_cat(i).as_deref().is_some_and(is_cover)) {
                    cover_bare_pieces(&mut base, edited_body(), &mut |i| self.known_cat(i));
                }
            }
        }
        if !replaced.is_empty() {
            log("takeover_keep_replaced", &[("item", format!("{item:08x}")), ("replaced", item_list(&replaced))]);
            let vars: Vec<(u32, u32)> = self.base_vars.iter().copied().filter(|(i, _)| replaced.contains(i)).collect();
            displaced.retain(|d| d.0 != item);
            if displaced.len() >= 64 {
                displaced.remove(0);
            }
            displaced.push((item, replaced.clone(), vars));
        }
        // the variants the kept outfit gives its pieces go with the base; those of pieces no longer in it are dropped
        let mut vars: Vec<(u32, u32)> = if outfit { crate::outfits_logic::outfit_pairs(item).unwrap_or_default() } else { Vec::new() };
        // the kept piece's chosen style goes with it (a later Wear, Undo and Redo keep it)
        if style != 0 && !outfit {
            vars.insert(0, (item, style));
        }
        for v in restored_vars.iter().chain(self.base_vars.iter()) {
            if !vars.iter().any(|(i, _)| *i == v.0) {
                vars.push(*v);
            }
        }
        vars.retain(|(i, _)| base.contains(i));
        if outfit {
            log("outfit_keep", &[("outfit", format!("{item:08x}")), ("base", base.len().to_string()), ("vars", vars.len().to_string()), ("replaced", replaced.len().to_string())]);
        }
        self.push_base_with_displaced(base, vars, displaced);
        if combine {
            // Re-post the combined baseline immediately so both combined items draw together
            // instead of leaving the preview copy with only the last hovered item (M08).
            MAT_OVERRIDE_DIRTY.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        self.forget_restores();
        self.worn_by_us = None; // it stays on: no longer a preview
        self.finish_keep(item, Seen::Kept);
        log(if combine { "takeover_combine" } else { "takeover_keep" }, &[("item", format!("{item:08x}")), ("base", self.baseline.len().to_string())]);
    }

    /// An applied preview whose item the worn list did not hold: counted once per preview; DROPPED_AFTER separate
    /// previews make it dropped (`takeover_dropped`, `take_dropped`).
    fn preview_missed(&mut self, item: u32, no: u32, body: u8, log: &mut dyn FnMut(&str, &[(&str, String)])) {
        let key = u64::from(item) | (u64::from(body) << 32);
        if self.dropped_all.contains(&key) {
            return;
        }
        // Protected external add-on layers are never auto-hidden/dropped from the menu on transient readback misses.
        if cac_core::addon::is_protected_item(item) {
            log("takeover_addon_unshown", &[("item", format!("{item:08x}")), ("body", body.to_string())]);
            return;
        }
        // a fur item (or one put on through a crossfit) is never dropped: it only does not show on this body; marked
        if is_fur_or_crossfit(item) {
            if !self.unshown_new.contains(&(item, body)) {
                self.unshown_new.push((item, body));
                log("takeover_fur_unshown", &[("item", format!("{item:08x}")), ("body", body.to_string())]);
            }
            return;
        }
        let n = match self.misses.iter_mut().find(|(k, _, _)| *k == key) {
            Some((_, last, n)) => {
                if *last != no {
                    *last = no;
                    *n = n.saturating_add(1);
                }
                *n
            }
            None => {
                if self.misses.len() >= 1024 {
                    self.misses.remove(0);
                }
                self.misses.push((key, no, 1));
                1
            }
        };
        log("takeover_preview_missing", &[("item", format!("{item:08x}")), ("previews", n.to_string())]);
        if n >= DROPPED_AFTER {
            note_wear_refused(item);
            self.dropped_all.push(key);
            let hidden = crate::dropped::AUTO_HIDE.load(std::sync::atomic::Ordering::Relaxed);
            if hidden {
                self.dropped_new.push((item, body));
            }
            log("takeover_dropped", &[("item", format!("{item:08x}")), ("previews", n.to_string()), ("body", body.to_string()), ("hidden", if hidden { "yes" } else { "no" }.into())]);
        }
    }

    /// Another worn piece in the tail place (`fur:tail`: tails and animal suits) when `item` is in it: the title drops
    /// one of two clashing pieces itself, which is no preview miss.
    fn tail_clash(&self, item: u32, worn: &[u32]) -> Option<u32> {
        let place = |i: u32| self.known_cat(i).filter(|c| slot_group(c) == Some("fur:tail"));
        place(item)?;
        worn.iter().copied().find(|&w| w != item && place(w).is_some())
    }

    /// Whole-outfit dressing is in use for the current stand-in.
    pub fn collection(&self) -> bool {
        self.coll
    }

    /// How one change is dressed (`coll_post`, `takeover_dress_mode`): Ok = piece by piece with this plan and the new
    /// dressed pairs, Err = one whole outfit, for this reason.
    fn dress_mode(&mut self, how: Post, item: Option<u32>, look: &[u32], vars: &[(u32, u32)], s: &StandIn, dress: &mut dyn DressLink) -> Result<(SinglePlan, Vec<(u32, u32)>), String> {
        if let Post::Whole(why) = how {
            return Err(why.into());
        }
        if !self.coll_dressed {
            return Err("first_dress".into());
        }
        if item.is_some_and(is_whole_look) {
            self.whole_next = Some("after_whole_look");
            return Err("whole_look".into());
        }
        // Protected extension layers & synthetic skin children: DirectEquipItem (`single`) ignores some body layers,
        // whereas whole-outfit `collection` equips them cleanly.
        if item.is_some_and(|i| cac_core::addon::is_protected_item(i) || crate::add_items_logic::is_skin_child(i)) {
            return Err("addon_layer".into());
        }
        // Lower-body / underwear / bikini / leggings / one-piece previews: single-mode `unequip` + `equip` flashes
        // bottomless between calls and can engine-displace baseline bottoms on `not_drawn`. Atomic `collection` prevents it.
        if let Some(i) = item {
            if self.known_cat(i).is_some_and(|c| covers(&c).1) {
                return Err("lower_atomic".into());
            }
        }
        // a piece that shows nudity (cac_core::bare) needs the modesty guard's underwear, which only the whole
        // `collection` post adds (coll_dress::covered): a single swap would show it bare (owner 12-17)
        if !cac_core::addon::is_loaded() && look.iter().any(|i| cac_core::bare::shows_nudity(*i)) {
            return Err("bare_cover".into());
        }
        if let Some(why) = self.whole_next.take() {
            return Err(why.into());
        }
        if !SINGLE_DRESS.load(std::sync::atomic::Ordering::Relaxed) {
            return Err("config_off".into());
        }
        if self.parlor_target {
            // Mandy's own pieces must stay off on every capture: the parlor copy keeps whole outfits
            return Err("parlor_copy".into());
        }
        if let Some(why) = self.single_off.as_ref() {
            return Err(format!("single_off_{why}"));
        }
        let Some(prev) = self.coll_pairs.clone() else { return Err("worn_unknown".into()) };
        let Some(next) = dress.dress_pairs(look, vars) else { return Err("no_pairs".into()) };
        let force: Vec<u32> = match (how, item) {
            (Post::Again, Some(i)) => vec![i],
            _ => Vec::new(),
        };
        let mtype = s.mtype;
        let plan = single_plan(&prev, &next, &force, &mut |i| dress.category(mtype, cac_core::addon::fit_anchor(i))).map_err(str::to_string)?;
        if plan.add.iter().any(|(i, _)| crate::add_items_logic::is_skin_child(*i) || cac_core::addon::is_protected_item(*i))
            || plan.remove.iter().any(|i| crate::add_items_logic::is_skin_child(*i) || cac_core::addon::is_protected_item(*i))
        {
            return Err("addon_diff".into());
        }
        // Reverting to base (`item == None`) after removing a previewed piece: DirectEquipItem may have
        // engine-displaced a baseline top/bottom whose catalog category differed from the previewed item,
        // so single-mode removal alone would leave that slot bare. Re-dress the full baseline collection.
        if item.is_none() && !plan.remove.is_empty() {
            return Err("revert_to_base".into());
        }
        Ok((plan, next))
    }

    /// Full-head fur/mascot masks: strip hair that has no HAT_HAIR_VAR (e.g. NPC hair like Mandy's 0x4f8b73eb)
    /// so it never pokes through Cat/Fox/Wolf/GS masks. Hair with HAT_HAIR_VAR stays and gets tucked.
    /// Must be applied identically in both `coll_post` and `TPhase::Idle`'s base comparison so `coll_applied` matches.
    fn strip_mask_hair(&self, look: &mut Vec<u32>, mtype: u8, dress: &mut dyn DressLink) {
        if look.iter().any(|i| cac_core::styles::HAIR_HIDING_ITEMS.contains(i)) {
            let has_hat = |i: u32| self.hat_hair.as_ref().is_some_and(|f| f(i));
            look.retain(|&i| {
                if has_hat(i) {
                    return true;
                }
                let is_hair = dress.category(mtype, i) == Some(0x864b_03ae)
                    || self.catalog.as_ref().and_then(|f| f(i)).as_deref() == Some("Hairstyles")
                    || worn_piece_category(i).as_deref() == Some("Hairstyles");
                !is_hair
            });
        }
    }

    /// Posts one look: the base, or the base with `item` in its slot. Never while another is unanswered. A change
    /// after the first dress is dressed piece by piece when it can be (`dress_mode`), else posted whole to the script.
    fn coll_post(&mut self, now: u64, item: Option<u32>, how: Post, s: &StandIn, dress: &mut dyn DressLink, log: &mut dyn FnMut(&str, &[(&str, String)])) {
        let modes = Modes::now();
        self.shown = modes;
        let Composed { mut look, replaced, stripped } = self.compose(item, modes, s.mtype, dress);
        if let (None, Some(off)) = (item, self.preview_off) {
            look.retain(|i| *i != off); // a hovered worn chip (PreviewOff)
            if !modes.addon_tab && self.known_cat(off).as_deref().is_some_and(is_cover) {
                cover_bare_pieces(&mut look, edited_body(), &mut |i| self.known_cat(i));
            }
        }
        self.strip_mask_hair(&mut look, s.mtype, dress);
        // the newest piece takes its title slot from older ones before the dress (owner 12-17: a Random jacket over
        // coveralls left her bare): the modesty guard then sees what will really be worn and covers it in the same dress
        if !cac_core::addon::is_loaded() && !crate::card_capture::is_on() && !crate::model_swap::foreign_catalog() {
            let mtype = s.mtype;
            let newest = std::mem::take(&mut self.newest_on);
            if !newest.is_empty() {
                self.checked_new = newest.clone();
            }
            let lost = slot_losers(&look, &newest, &mut |i| dress.category(mtype, i), &|i| self.known_cat(i));
            if !lost.is_empty() {
                // a kind change's losers leave the base: Wear and every later look go without them
                look.retain(|i| !lost.contains(i));
                self.baseline.retain(|i| !lost.contains(i));
                self.base_vars.retain(|(i, _)| !lost.contains(i));
                log("takeover_slot_taken", &[("by", item_list(&newest)), ("items", item_list(&lost))]);
            }
            let shown: Vec<u32> = item.filter(|p| !cac_core::outfits::is_outfit(*p) && !cac_core::addon::is_preset(*p)).into_iter().collect();
            let lost = slot_losers(&look, &shown, &mut |i| dress.category(mtype, i), &|i| self.known_cat(i));
            if !lost.is_empty() {
                look.retain(|i| !lost.contains(i));
                log("takeover_slot_taken", &[("by", item_list(&shown)), ("items", item_list(&lost))]);
            }
        }
        self.coll_seq = self.coll_seq.wrapping_add(1).max(1);
        let seq = self.coll_seq;
        if !self.coll_dressed && item.is_none() {
            log("takeover_dressing", &[("base", self.baseline.len().to_string()), ("own", self.own_worn.len().to_string()), ("mode", "collection".into())]);
        }
        log(
            "takeover_coll_post",
            &[
                ("seq", seq.to_string()),
                ("item", item_or_dash(item)),
                ("pieces", look.len().to_string()),
                ("replaced", item_list(&replaced)),
                ("stripped", item_list(&stripped)),
            ],
        );
        let vars = self.post_vars_for(&look, item);
        if let Some((i, v)) = self.pick_style.filter(|(i, v)| Some(*i) == item && *v != 0) {
            log("takeover_style", &[("seq", seq.to_string()), ("item", format!("{i:08x}")), ("var", format!("{v:08x}"))]);
        }
        if let Some(o) = item.filter(|i| cac_core::outfits::is_outfit(*i)) {
            log("outfit_preview", &[("seq", seq.to_string()), ("outfit", format!("{o:08x}")), ("pieces", look.len().to_string()), ("vars", vars.len().to_string()), ("replaced", replaced.len().to_string())]);
        }
        let single = match self.dress_mode(how, item, &look, &vars, s, dress) {
            Ok((plan, pairs)) => {
                log(
                    "takeover_dress_mode",
                    &[
                        ("seq", seq.to_string()),
                        ("item", item_or_dash(item)),
                        ("dress_mode", "single".into()),
                        ("reason", if matches!(how, Post::Again) { "reequip".into() } else { "change".into() }),
                        ("add", if plan.add.is_empty() { "-".into() } else { plan.add.iter().map(|(i, v)| format!("{i:08x}:{v:08x}")).collect::<Vec<_>>().join(",") }),
                        ("remove", item_list(&plan.remove)),
                        ("swap", item_list(&plan.swap)),
                    ],
                );
                Some(SingleWork { plan, pairs, requested: false })
            }
            Err(why) => {
                log("takeover_dress_mode", &[("seq", seq.to_string()), ("item", item_or_dash(item)), ("dress_mode", "collection".into()), ("reason", clean(&why)), ("pieces", look.len().to_string())]);
                dress.post_vars(seq, s.ped, &look, &vars);
                None
            }
        };
        let redress = how == Post::Whole("recolour");
        self.coll_job = Some(CollJob { seq, item, look, vars, since: now, single, redress });
    }

    /// One tick of a change dressed piece by piece (`SingleWork`): the added pieces' assets are asked for, and once all
    /// are resident the lacking pieces come off and the added ones go on, one DirectEquipItem each. The answer is the
    /// script's would be: Applied when done, Failed (the change then goes whole-outfit) when a piece is refused or does
    /// not load in SINGLE_LOAD_MS. Err(()) = a game call faulted (the takeover stops).
    fn single_step(&mut self, now: u64, game: &mut dyn Game, log: &mut dyn FnMut(&str, &[(&str, String)])) -> Result<DressAnswer, ()> {
        let Some(job) = self.coll_job.as_mut() else { return Ok(DressAnswer::Pending) };
        let since = job.since;
        let Some(w) = job.single.as_mut() else { return Ok(DressAnswer::Pending) };
        if !w.requested {
            for &p in &w.plan.add {
                match game.request(pair_piece(p)) {
                    Ok(()) => {}
                    Err(GameError::Fault(_)) => return Err(()),
                    Err(GameError::NotReady) if now.saturating_sub(since) <= SINGLE_LOAD_MS => return Ok(DressAnswer::Pending),
                    Err(e) => return Ok(DressAnswer::Failed(format!("request {:08x}: {e:?}", p.0))),
                }
            }
            w.requested = true;
            return Ok(DressAnswer::Pending);
        }
        for &p in &w.plan.add {
            match game.resident(pair_piece(p)) {
                Ok(true) => {}
                Ok(false) | Err(GameError::NotReady) => {
                    if now.saturating_sub(since) > SINGLE_LOAD_MS {
                        return Ok(DressAnswer::Failed(format!("not_resident {:08x}", p.0)));
                    }
                    return Ok(DressAnswer::Pending);
                }
                Err(GameError::Fault(_)) => return Err(()),
                Err(e) => return Ok(DressAnswer::Failed(format!("resident {:08x}: {e:?}", p.0))),
            }
        }
        let plan = w.plan.clone();
        for &r in &plan.remove {
            match game.unequip(r) {
                Ok(()) => {}
                Err(GameError::Fault(_)) => return Err(()),
                Err(e) => {
                    log("takeover_single_off_failed", &[("item", format!("{r:08x}")), ("why", clean(&format!("{e:?}")))]);
                    return Ok(DressAnswer::Failed(format!("unequip {r:08x}: {e:?}")));
                }
            }
        }
        for &p in &plan.add {
            match game.equip(pair_piece(p)) {
                Ok(()) => {}
                Err(GameError::Fault(_)) => return Err(()),
                Err(e) => {
                    log("takeover_single_refused", &[("item", format!("{:08x}", p.0)), ("var", format!("{:08x}", p.1)), ("why", clean(&format!("{e:?}"))), ("worn_pairs", self.coll_pairs.as_ref().map_or(0, |v| v.len()).to_string())]);
                    // run 10: a copy that refused one equip refused every later one; whole outfits from now on
                    if matches!(e, GameError::Refused(_)) {
                        self.single_off = Some("refused".into());
                    }
                    return Ok(DressAnswer::Failed(format!("equip {:08x}: {e:?}", p.0)));
                }
            }
        }
        Ok(DressAnswer::Applied { asked: plan.add.len() as u32, refused: 0 })
    }

    /// Back to piece by piece for this stand-in (logged); the per-piece path dresses it as before.
    fn coll_fallback(&mut self, why: &str, log: &mut dyn FnMut(&str, &[(&str, String)])) {
        if self.parlor_target && self.parlor_refused.is_none() {
            // piece by piece would put Lucia's base pieces back on Mandy: the parlor copy is given up instead
            self.parlor_refused = Some(format!("whole-outfit dressing stopped: {why}"));
            log("parlor_refused", &[("why", clean(&format!("collection_fallback_{why}")))]);
        }
        self.coll = false;
        self.coll_job = None;
        self.coll_check = None;
        self.phase = TPhase::Idle;
        self.not_ready = 0;
        log("takeover_coll_fallback", &[("reason", clean(why))]);
        self.plan_dressing(self.coll_dressed, log);
    }

    /// One takeover tick in whole-outfit mode: never an equip or unequip; every change is one look posted to the copy's
    /// script, which builds an outfit collection, waits for it to load and applies it in one call. The base look goes
    /// on first, previews only after it. An equip queue that refuses piece number 57 (run 10) is not involved: every look
    /// replaces the whole outfit, so the copy never wears more than base + 1 pieces (UNVERIFIED in the title: that an applied
    /// collection replaces rather than adds; Modmee's Naked strips clothes this way).
    fn step_coll(&mut self, now: u64, s: &StandIn, who: (usize, u32), fit: &mut dyn FnMut(u8, u32) -> FitAnswer, game: &mut dyn Game, dress: &mut dyn DressLink, log: &mut dyn FnMut(&str, &[(&str, String)])) {
        // what the title made of the last applied look, said once
        if let (Some((at, shown, look)), Some(w)) = (self.coll_check.clone(), s.worn.as_ref()) {
            if now >= at {
                let missing: Vec<u32> = look
                    .iter()
                    .copied()
                    .filter(|i| !w.contains(i) && !crate::add_items_logic::worn_has_skin_child(w, *i))
                    .collect();
                let extra: Vec<u32> = w.iter().copied().filter(|i| !look.contains(i)).collect();
                let first6 = |v: &[u32]| if v.is_empty() { "-".to_string() } else { item_list(&v[..v.len().min(6)]) };
                log(
                    "takeover_coll_worn",
                    &[
                        ("look", look.len().to_string()),
                        ("worn", w.len().to_string()),
                        ("missing", missing.len().to_string()),
                        ("extra", extra.len().to_string()),
                        ("missing_ids", first6(&missing)),
                        ("extra_ids", first6(&extra)),
                    ],
                );
                self.coll_check = None;
                let addon = cac_core::addon::is_loaded();
                let capture = crate::card_capture::is_on();
                let foreign = crate::model_swap::foreign_catalog();
                let learn = !addon && !capture && !foreign;
                // a character's own outfit the title left pieces off: their underwear from now on, so never bare (owner 12-16)
                if !missing.is_empty() && foreign && !addon && !capture && crate::coll_dress::under_npc(true) {
                    log("takeover_npc_underwear", &[("missing", item_list(&missing[..missing.len().min(6)]))]);
                    return self.coll_post(now, shown.map(|(i, _)| i), Post::Whole("npc_underwear"), s, dress, log);
                }
                // a piece just put on (a Random look, a card's kind change) that the title left off is known bad on this
                // body: Random and the cards leave it out from now on (owner 12-17: "remove known bad items from random").
                // Older base pieces never are (owner 12-17: banned shorts stayed off after the menu reopened); pieces that
                // lost their slot to a newer one already left the look before the dress (`slot_losers`)
                if learn {
                    let bad: Vec<u32> = missing.iter().copied().filter(|i| self.checked_new.contains(i) && self.known_cat(*i).is_some_and(|c| covers_body(&c))).collect();
                    if note_undrawn_cover(&bad) {
                        log("takeover_new_undrawn", &[("items", item_list(&bad))]);
                    }
                }
                // base clothes the title left off (slot unknown before the dress, or refused) leave the base and the look
                // goes on again, so the underwear covers what they left bare. Never a session ban: the same piece is
                // worn again whenever it is picked (owner 12-17: banned shorts stayed off after the menu reopened)
                if learn {
                    let bare: Vec<u32> = missing.iter().copied().filter(|i| self.baseline.contains(i) && self.known_cat(*i).is_some_and(|c| covers_body(&c))).collect();
                    if !bare.is_empty() {
                        self.baseline.retain(|i| !bare.contains(i));
                        self.base_vars.retain(|(i, _)| !bare.contains(i));
                        log("takeover_cover_missing", &[("items", item_list(&bare))]);
                        return self.coll_post(now, shown.map(|(i, _)| i), Post::Whole("cover_missing"), s, dress, log);
                    }
                }
                // a hairstyle the title left off left the lead bald: it stays out, and the lead's own hair goes back on
                // (owner 12-16: Random character gave bald NPC looks)
                if !capture && !foreign {
                    let hair: Vec<u32> = missing.iter().copied().filter(|i| self.known_cat(*i).as_deref() == Some("Hairstyles")).collect();
                    if let Some(own) = self.own_worn.iter().copied().find(|i| self.known_cat(*i).as_deref() == Some("Hairstyles") && !hair.contains(i)) {
                        LEAD_HAIR.store(own, std::sync::atomic::Ordering::Relaxed);
                    }
                    // a hairstyle under a hat or mask is hidden by the slot clash, not refused: never banned for that
                    let headwear = look.iter().any(|i| self.known_cat(*i).is_some_and(|c| is_headwear_cat(&c)));
                    if !headwear && note_undrawn_cover(&hair) {
                        log("takeover_hair_missing", &[("items", item_list(&hair))]);
                        return self.coll_post(now, shown.map(|(i, _)| i).filter(|i| !hair.contains(i)), Post::Whole("hair_missing"), s, dress, log);
                    }
                }
                // a single change's same-slot pieces the title did not swap itself come off now
                let left: Vec<u32> = std::mem::take(&mut self.single_swap).into_iter().filter(|i| w.contains(i)).collect();
                if !left.is_empty() {
                    log("takeover_single_swap_left", &[("items", item_list(&left))]);
                    for x in left {
                        match game.unequip(x) {
                            Ok(()) => {}
                            Err(GameError::Fault(_)) => return self.stop("fault", log),
                            Err(e) => log("takeover_single_off_failed", &[("item", format!("{x:08x}")), ("why", clean(&format!("{e:?}")))]),
                        }
                    }
                }
                // the parlor copy: none of Mandy's own tattoos may be left after an apply (owner: "remove Mandy's own
                // tattoos before each capture")
                if let Some(p) = self.parlor.as_ref().filter(|_| self.parlor_target) {
                    let left: Vec<u32> = p.own_tattoos.iter().copied().filter(|i| w.contains(i)).collect();
                    log("parlor_worn", &[("own_tattoos_left", left.len().to_string()), ("left_ids", first6(&left)), ("item", shown.map_or("-".into(), |(i, _)| format!("{i:08x}")))]);
                }
                if let Some((item, no)) = shown {
                    if !missing.contains(&item) || is_whole_look(item) {
                        self.miss_pending = None;
                    } else if let Some(other) = self.tail_clash(item, w) {
                        // a suit / tail clash the title settled itself: not a preview miss
                        self.miss_pending = None;
                        log("takeover_clash_not_missed", &[("item", format!("{item:08x}")), ("with", format!("{other:08x}"))]);
                    } else {
                        // owner 12-13: the first lacking readback (a second after the title applied it) counts; the
                        // copy must not stand bare while a second look is waited for
                        self.miss_pending = None;
                        self.preview_missed(item, no, body_byte(), log);
                        // owner 12-13: a try-on the title does not draw never leaves the copy bare; it goes back to
                        // the base (what is worn plus the last kept choices), dressed whole.
                        // (only while that readback is still about the preview on the copy: a newer pick, or a look in
                        // flight for the same item in another style, is not undone by the older readback)
                        if not_drawn_revert(self.pinned, item, no, self.preview_no, self.coll_job.is_some()) {
                            self.refuse_pick();
                            self.not_ready = 0;
                            self.idx = self.items.len();
                            self.phase = TPhase::Idle;
                            self.coll_applied = None;
                            self.whole_next = Some("not_drawn");
                            log("takeover_not_drawn_reverted", &[("item", format!("{item:08x}")), ("base", self.baseline.len().to_string())]);
                        }
                    }
                }
            }
        }
        // the answer to the look in flight
        if let Some(job) = self.coll_job.clone() {
            let answer = if job.single.is_some() {
                match self.single_step(now, game, log) {
                    Err(()) => return self.stop("fault", log),
                    Ok(a) => a,
                }
            } else {
                dress.poll(job.seq)
            };
            match answer {
                DressAnswer::Pending => {
                    if now.saturating_sub(job.since) > COLL_ANSWER_MS {
                        self.coll_stalled = true;
                        self.coll_fallback("no_answer_from_the_copy_script", log);
                    }
                    return;
                }
                DressAnswer::Applied { asked, refused } => {
                    self.coll_job = None;
                    let mode = if job.single.is_some() { "single" } else { "collection" };
                    log(
                        "takeover_coll_applied",
                        &[
                            ("seq", job.seq.to_string()),
                            ("item", item_or_dash(job.item)),
                            ("pieces", asked.to_string()),
                            ("refused", refused.to_string()),
                            ("wait_ms", now.saturating_sub(job.since).to_string()),
                            ("dress_mode", mode.into()),
                        ],
                    );
                    // what the copy wears now, for the next change's diff
                    match job.single.as_ref() {
                        Some(w) => {
                            self.coll_pairs = Some(w.pairs.clone());
                            self.single_swap = w.plan.swap.clone();
                        }
                        None => {
                            self.coll_pairs = dress.dress_pairs(&job.look, &job.vars);
                            self.single_swap.clear();
                        }
                    }
                    // every look once more after it settles, whole: some go on black the first time (owner 12-16). Not a
                    // character's own outfits: rebuilt from the list, the title refuses some of their pieces (owner 12-16
                    // video: a police officer dressed whole, then bare after the second dress)
                    self.recolour = (!job.redress && !crate::model_swap::foreign_catalog()).then_some((now + RECOLOUR_MS, job.item, self.preview_no));
                    if self.miss_pending.map(|p| p.0) != job.item {
                        self.miss_pending = None;
                    }
                    self.coll_check = Some((now + COLL_CHECK_MS, job.item.map(|i| (i, self.preview_no)), job.look.clone()));
                    self.coll_applied = Some((job.look, job.vars));
                    match job.item {
                        None => {
                            self.worn_by_us = None;
                            if !self.coll_dressed {
                                self.coll_dressed = true;
                                log("takeover_dressed", &[("mode", "collection".into()), ("pieces", asked.to_string()), ("refused", refused.to_string())]);
                            }
                        }
                        Some(item) => {
                            // Only restore base outfit if ALL pieces of a whole-look preview were refused.
                            if asked > 0 && refused >= asked && is_whole_look(item) && !addon_tab_on() {
                                log("takeover_preview_refused_restore", &[("item", format!("{item:08x}")), ("refused", refused.to_string())]);
                                self.failed(item, "collection", GameError::Refused("preview_all_refused"), log);
                                return self.coll_post(now, None, Post::Whole("preview_refused"), s, dress, log);
                            }
                            self.put_on(item, who);
                            if let TPhase::Requesting { item: i, since } = self.phase {
                                if i == item {
                                    self.now_showing(item, now);
                                    log("takeover_shown", &[("item", format!("{item:08x}")), ("ped", format!("0x{:x}", s.ped)), ("wait_ms", now.saturating_sub(since).to_string()), ("mode", mode.into())]);
                                }
                            }
                            // else: a pick replaced while it loaded; the next look follows below
                        }
                    }
                    return; // the next tick reads the dressed list
                }
                DressAnswer::Failed(why) if job.single.is_some() => {
                    // the same look whole: nothing of a half-done change is left (the collection replaces the outfit)
                    self.coll_job = None;
                    log("takeover_single_failed", &[("seq", job.seq.to_string()), ("item", item_or_dash(job.item)), ("why", clean(&why)), ("wait_ms", now.saturating_sub(job.since).to_string())]);
                    self.coll_pairs = None;
                    return self.coll_post(now, job.item, Post::Whole("single_failed"), s, dress, log);
                }
                DressAnswer::Failed(why) => {
                    self.coll_job = None;
                    log("takeover_coll_failed", &[("seq", job.seq.to_string()), ("item", item_or_dash(job.item)), ("why", clean(&why))]);
                    match job.item {
                        None => {
                            self.coll_base_fails += 1;
                            if self.coll_base_fails >= COLL_BASE_FAILS {
                                self.coll_fallback("base_look_failed", log);
                            }
                        }
                        Some(item) => {
                            if self.phase.item() == Some(item) {
                                self.failed(item, "collection", GameError::Refused("collection_apply_failed"), log);
                            }
                        }
                    }
                    return;
                }
                DressAnswer::Unavailable(why) => {
                    self.coll_off = Some(why.clone());
                    return self.coll_fallback(&why, log);
                }
            }
        }
        // the player's outfit first, whole, before any preview
        if !self.coll_dressed {
            return self.coll_post(now, None, Post::Whole("first_dress"), s, dress, log);
        }
        match self.phase.clone() {
            TPhase::Stopped(_) => {}
            TPhase::Requesting { .. } => {
                // its look was dropped (the copy was out of sight): asked again from Idle
                self.phase = TPhase::Idle;
            }
            TPhase::Showing { item, since, equipped, reequips } => {
                if self.cycle_done(since, now) {
                    return;
                }
                // parlor mode, add-on tab strip, or live per-part RGB material override changed: re-show current pick once
                let mat_dirty = self.take_mat_dirty();
                let modes = Modes::now();
                if (modes != self.shown || mat_dirty) && self.coll_job.is_none() {
                    log("takeover_parlor", &[("on", modes.parlor.to_string()), ("addon_tab", modes.addon_tab.to_string()), ("updo", modes.capture_updo.to_string()), ("mat_dirty", mat_dirty.to_string()), ("item", format!("{item:08x}"))]);
                    return self.coll_post(now, Some(item), if mat_dirty { Post::Whole("material") } else { Post::Change }, s, dress, log);
                }
                // a piece put on alone, settled: dressed whole once so its colour is applied too
                if self.coll_job.is_none() && self.recolour.is_some_and(|(due, i, no)| i == Some(item) && no == self.preview_no && now >= due) {
                    self.recolour = None;
                    log("takeover_recolour", &[("item", format!("{item:08x}"))]);
                    return self.coll_post(now, Some(item), Post::Whole("recolour"), s, dress, log);
                }
                // the card capture's next item: prefetch its whole collection only when whole-outfit mode is active
                // (when single-item dressing is on, DirectEquipItem equips the piece directly and avoids whole-collection slot collisions)
                let next = TAKEOVER_PREFETCH.load(std::sync::atomic::Ordering::Relaxed);
                if (!SINGLE_DRESS.load(std::sync::atomic::Ordering::Relaxed) || self.parlor_target)
                    && next != 0
                    && next != item
                    && self.pinned == Some(item)
                    && self.prefetched != Some(next)
                    && !is_whole_look(next)
                    && !cac_core::outfits::is_outfit(next)
                {
                    self.prefetched = Some(next);
                    let look = self.compose(Some(next), Modes::now(), s.mtype, dress).look;
                    let vars = self.post_vars_for(&look, Some(next));
                    log("takeover_prefetch", &[("item", format!("{next:08x}")), ("pieces", look.len().to_string())]);
                    dress.prefetch(s.ped, &look, &vars);
                }
                let gone = !is_whole_look(item)
                    && s.worn
                        .as_ref()
                        .is_some_and(|w| !w.contains(&item) && !crate::add_items_logic::worn_has_skin_child(w, item));
                if let Some(rev) = self.grillz_due(now).filter(|_| !is_whole_look(item) && crate::grillz_logic::is_recolorable_grill(item)) {
                    self.last_grillz_rev = rev;
                    self.grillz_redo(item, rev, now, log);
                    self.phase = TPhase::Showing { item, since, equipped: now, reequips };
                    return self.coll_post(now, Some(item), Post::Again, s, dress, log);
                }
                if self.coll_job.is_none() && !is_whole_look(item) && self.colour_due(item, gone, now.saturating_sub(equipped)) {
                    self.colour_redone = Some((item, self.preview_no));
                    // owner 12-12 ("only apply the current item, not recreate the entire model"): the one colour
                    // re-apply re-equips the pick alone (dress_mode falls back to a whole outfit when single equips are off)
                    log("takeover_colour_reapply", &[("item", format!("{item:08x}")), ("after_ms", now.saturating_sub(equipped).to_string()), ("mode", "single".into())]);
                    self.phase = TPhase::Showing { item, since, equipped: now, reequips };
                    return self.coll_post(now, Some(item), Post::Again, s, dress, log);
                }
                if !gone || now.saturating_sub(equipped) < TAKEOVER_REEQUIP_MS {
                    return;
                }
                if reequips >= TAKEOVER_MAX_REEQUIP_COLL {
                    return self.failed(item, "reequip", GameError::Refused("not_worn_after_reapply"), log);
                }
                self.phase = TPhase::Showing { item, since, equipped: now, reequips: reequips + 1 };
                log("takeover_reequip", &[("item", format!("{item:08x}")), ("n", (reequips + 1).to_string()), ("mode", "collection".into())]);
                self.coll_post(now, Some(item), Post::Again, s, dress, log);
            }
            TPhase::Idle => {
                if let Some(post) = self.idle_redress(now, s, log) {
                    return self.coll_post(now, post.0, post.1, s, dress, log);
                }
                if let Some(item) = self.pinned {
                    // an outfit that is not in the table (the placeholder card, a table read again since): nothing shown
                    if cac_core::outfits::is_outfit(item) && crate::outfits_logic::outfit_pairs(item).is_none() {
                        log("outfit_skip", &[("outfit", format!("{item:08x}")), ("why", "not_in_table".into())]);
                        self.refuse_pick();
                        return;
                    }
                    if let Some(item) = self.fit_pick(item, s.mtype, fit, log) {
                        self.preview(item, now, s, dress, log);
                    }
                    return;
                }
                if !self.asked && self.idx < self.items.len() {
                    if let Some(item) = self.cycle_pick(s.mtype, fit, log) {
                        self.preview(item, now, s, dress, log);
                    }
                    return;
                }
                // nothing previewed: the copy wears its base (after a clear, an undo, a reset, a keep)
                // (a style change of a base piece, an undo of one, changes the variants only: posted too)
                let mut base = self.compose(None, Modes::now(), s.mtype, dress).look;
                if let Some(off) = self.preview_off {
                    base.retain(|i| *i != off); // a hovered worn chip: shown without that piece
                }
                self.strip_mask_hair(&mut base, s.mtype, dress);
                let vars = self.post_vars_for(&base, None);
                if self.take_mat_dirty() {
                    self.coll_post(now, None, Post::Whole("material"), s, dress, log);
                } else if self.coll_applied.as_ref() != Some(&(base, vars)) {
                    self.coll_post(now, None, Post::Change, s, dress, log);
                } else if self.coll_job.is_none() && self.recolour.is_some_and(|(due, i, no)| i.is_none() && no == self.preview_no && now >= due) {
                    self.recolour = None;
                    log("takeover_recolour", &[("item", "-".into())]);
                    self.coll_post(now, None, Post::Whole("recolour"), s, dress, log);
                }
            }
        }
    }

    pub fn step(
        &mut self,
        now: u64,
        player_ped: usize,
        s: Option<&StandIn>,
        fit: &mut dyn FnMut(u8, u32) -> FitAnswer,
        game: &mut dyn Game,
        dress: &mut dyn DressLink,
        log: &mut dyn FnMut(&str, &[(&str, String)]),
    ) {
        if self.stopped() || self.items.is_empty() {
            return;
        }
        let Some(s) = s else {
            self.stash();
            if let Some((ped, _)) = self.target.take() {
                log("takeover_lost", &[("ped", format!("0x{ped:x}"))]);
                // an unanswered look belongs to that copy; the next one starts from its base look again
                self.leave_target();
            }
            return;
        };
        if s.ped == 0 || s.ped == player_ped {
            return self.stop("target_is_player", log);
        }
        let who = (s.ped, s.ent);
        if let Some(since) = self.rebase_wait {
            let since = since.unwrap_or(now);
            self.rebase_wait = Some(Some(since));
            // nothing left to dress (a pick of what is worn, a close with nothing tried) goes on at once
            let done = !(self.installed_fn)() || !(self.pending_fn)() || now.saturating_sub(since) >= REBASE_TIMEOUT_MS;
            if !done {
                // pswap is still dressing the player: the copy is left to its dress (no repair, no old base)
                return;
            }
            self.rebase_wait = None;
            log("takeover_rebase", &[("key", format!("0x{:x}", self.look_key)), ("base", s.base.as_ref().or(s.worn.as_ref()).map_or(0, |b| b.len()).to_string())]);
        }
        if self.target != Some(who) || self.target_key != self.look_key {
            self.stash();
            log("takeover_target", &[("ped", format!("0x{:x}", s.ped)), ("ent", s.ent.to_string()), ("mtype", s.mtype.to_string()), ("worn", s.worn.as_ref().map_or("unreadable".into(), |w| w.len().to_string()))]);
            self.target = Some(who);
            self.leave_target();
            if self.worn_by_us.is_some_and(|(_, on)| on != who) {
                self.worn_by_us = None; // another copy: ours went with the old one
            }
            self.single_off = None;
            self.coll_dressed = false;
            self.prefetched = None;
            self.coll_base_fails = 0;
            self.coll = match self.coll_off.clone().map_or_else(|| dress.ready(s.ped), Err) {
                Ok(()) => true,
                Err(why) => {
                    log("takeover_mode", &[("mode", "per_piece".into()), ("why", clean(&why))]);
                    false
                }
            };
            if self.coll {
                log("takeover_mode", &[("mode", "collection".into())]);
                self.worn_by_us = None; // every look replaces the whole outfit: nothing is taken off piece by piece
            }
            let mut restored = false;
            // a copy that already wears ours (it came back) keeps the baseline it had
            if self.worn_by_us.is_none() {
                self.own_worn = s.worn.clone().unwrap_or_default();
                self.forget_restores();
                self.shed.clear();
                self.ours.clear();
                self.drop_keep(Seen::Stale);
                // this character's page from earlier in the session (Jason / Lucia edit swap): its look comes back
                let page = (self.look_key != 0).then(|| self.look_page(self.look_key).cloned()).flatten();
                restored = page.is_some();
                let pg = page.unwrap_or_else(|| {
                    let base = s.base.clone().or_else(|| s.worn.clone()).unwrap_or_default();
                    LookState { start: base.clone(), baseline: base, displaced: std::mem::take(&mut self.displaced), ..LookState::default() }
                });
                self.baseline = pg.baseline;
                self.start = pg.start;
                self.undo = pg.undo;
                self.redo = pg.redo;
                self.base_vars = pg.base_vars;
                self.displaced = pg.displaced;
                self.plan_dressing(self.coll, log);
                if restored {
                    log("takeover_book_restored", &[("key", format!("0x{:x}", self.look_key)), ("base", self.baseline.len().to_string()), ("undo", self.undo.len().to_string())]);
                }
            }
            self.target_key = self.look_key;
            // the parlor copy (Mandy) stands in only with the lead's book page in hand and whole-outfit dressing on
            self.parlor_target = self.parlor.as_ref().is_some_and(|p| (p.ped, p.ent) == who);
            if self.parlor_target {
                let why = if !self.coll {
                    Some("no whole-outfit dressing for the parlor copy")
                } else if !restored {
                    Some("no look book page for the edited lead")
                } else {
                    None
                };
                match why {
                    Some(w) => {
                        self.parlor_refused = Some(w.into());
                        log("parlor_refused", &[("why", clean(w))]);
                    }
                    None => {
                        let own = self.parlor.as_ref().map_or(0, |p| p.base.len());
                        log("parlor_target", &[("ped", format!("0x{:x}", s.ped)), ("own", own.to_string()), ("lead_base", self.baseline.len().to_string()), ("key", format!("0x{:x}", self.look_key))]);
                    }
                }
            }
        }
        // a keep that was asked before its item was on the copy: kept the moment it is (any phase)
        if let (Some((k, combine, _)), Some(w)) = (self.pending_keep, s.worn.as_ref()) {
            if pick_on_copy(&self.phase, k, w) {
                let w = w.clone();
                return self.keep(k, combine, &w, log);
            }
        }
        // the parlor copy refused (no book page, no whole-outfit dressing): nothing is put on it; the DLL takes the
        // Lucia copy back next tick
        if self.parlor_target && self.parlor_refused.is_some() {
            return;
        }
        // whole-outfit dressing back after a stall: the copy's script runs again; the base goes on whole first
        if !self.coll && self.coll_stalled && self.coll_off.is_none() && dress.alive() && dress.ready(s.ped).is_ok() {
            self.coll_stalled = false;
            self.coll = true;
            self.coll_dressed = false;
            self.drop_look();
            self.worn_by_us = None;
            self.restore_tries.clear();
            self.restore_failed.clear();
            self.phase = TPhase::Idle;
            log("takeover_coll_resumed", &[("base", self.baseline.len().to_string())]);
        }
        if self.coll {
            return self.step_coll(now, s, who, fit, game, dress, log);
        }
        // a whole outfit is one collection: piece by piece it is not shown (whole-outfit dressing is off for this copy)
        if let Some(o) = self.pinned.filter(|i| cac_core::outfits::is_outfit(*i)) {
            log("outfit_skip", &[("outfit", format!("{o:08x}")), ("why", "needs_collection_dressing".into())]);
            self.refuse_pick();
            if self.phase.item() == Some(o) {
                self.phase = TPhase::Idle;
            }
        }
        let n = self.items.len();
        match self.phase.clone() {
            TPhase::Stopped(_) => {}
            TPhase::Idle => {
                if let Some(post) = self.idle_redress(now, s, log) {
                    return self.coll_post(now, post.0, post.1, s, dress, log);
                }
                // our previous item comes off first (also before any stop below)
                let mut just_off = None;
                if let Some((prev, _)) = self.worn_by_us {
                    match game.unequip(prev) {
                        Ok(()) => {
                            log("takeover_off", &[("item", format!("{prev:08x}"))]);
                            self.worn_by_us = None;
                            self.not_ready = 0;
                            just_off = Some(prev);
                        }
                        Err(GameError::Fault(_)) => return self.stop("fault", log),
                        Err(GameError::NotReady) if self.not_ready < TAKEOVER_NOT_READY_RETRIES => {
                            self.not_ready += 1;
                            return;
                        }
                        Err(e) => {
                            log("takeover_off_failed", &[("item", format!("{prev:08x}")), ("why", format!("{e:?}"))]);
                            self.worn_by_us = None;
                            self.not_ready = 0;
                        }
                    }
                }
                // anything of the copy's own outfit that one of ours evicted goes back on first
                if self.worn_by_us.is_none() {
                    if let Some(w) = s.worn.as_ref() {
                        // ours that the base no longer holds (an undo, a replaced keep) come off
                        let extra: Vec<u32> = w.iter().copied().filter(|i| self.ours.contains(i) && !self.baseline.contains(i) && Some(*i) != just_off).collect();
                        let mut acted = false;
                        for x in extra {
                            match game.unequip(x) {
                                Ok(()) => {
                                    log("takeover_off", &[("item", format!("{x:08x}"))]);
                                    acted = true;
                                }
                                Err(GameError::Fault(_)) => return self.stop("fault", log),
                                Err(e) => log("takeover_off_failed", &[("item", format!("{x:08x}")), ("why", format!("{e:?}"))]),
                            }
                        }
                        // a restore that landed starts its count again: the next preview in the same slot pushing it off
                        // again is not a conflict (run 07: kept pieces were given up after two previews)
                        // (live r18e 07:20: a fur suit and her own pieces in the same slots put back in turn every 0.5 s:
                        // a count cleared on landing never reached the limit) counts hold until the next preview
                        let mut missing: Vec<u32> = self.baseline.iter().copied().filter(|b| !w.contains(b) && !self.restore_failed.contains(b)).collect();
                        // two base items the title will not wear together: each is put on once per preview, then given up
                        // (logged `takeover_restore_conflict`; owner 12-11: a fur suit flickered against her own pieces)
                        missing.retain(|m| {
                            let n = self.restore_tries.iter().find(|(i, _)| i == m).map_or(0, |(_, n)| *n);
                            if n >= RESTORE_TRIES_PER_PREVIEW {
                                log("takeover_restore_conflict", &[("item", format!("{m:08x}"))]);
                                self.restore_failed.push(*m);
                                return false;
                            }
                            true
                        });
                        if acted && missing.is_empty() {
                            return; // the next tick reads the list after the removals
                        }
                        let outstanding = !missing.is_empty();
                        if !missing.is_empty() {
                            // run 09 (12-10): the player's pieces put straight on the preview copy were all refused
                            // (DirectEquipItem returned 0, 24 of 24): the copy's asset is asked for first, as for a
                            // preview, and put on once resident. A piece still loading never holds up the previews.
                            let mut equipped_any = false;
                            for m in missing.into_iter().take(RESTORE_PER_TICK) {
                                match game.resident(piece(m)) {
                                    Ok(true) => {}
                                    Ok(false) => {
                                        match game.request(piece(m)) {
                                            Err(GameError::Fault(_)) => return self.stop("fault", log),
                                            _ => {}
                                        }
                                        let n = bump(&mut self.restore_loading, m);
                                        if n >= RESTORE_LOAD_TICKS {
                                            log("takeover_restore_failed", &[("item", format!("{m:08x}")), ("why", "not_resident".into()), ("asks", n.to_string())]);
                                            self.restore_failed.push(m);
                                        }
                                        continue;
                                    }
                                    Err(GameError::Fault(_)) => return self.stop("fault", log),
                                    Err(_) => {}
                                }
                                match game.equip(piece(m)) {
                                    Ok(()) => {
                                        equipped_any = true; // only a piece that went on holds up the previews a tick
                                        log("takeover_restore", &[("item", format!("{m:08x}"))]);
                                        bump(&mut self.restore_tries, m);
                                        self.restore_refused.retain(|(i, _)| *i != m);
                                    }
                                    Err(GameError::Fault(_)) => return self.stop("fault", log),
                                    Err(e) => {
                                        let n = bump(&mut self.restore_refused, m);
                                        if n >= RESTORE_REFUSALS {
                                            log("takeover_restore_failed", &[("item", format!("{m:08x}")), ("why", format!("{e:?}")), ("asks", n.to_string())]);
                                            self.restore_failed.push(m);
                                        }
                                    }
                                }
                            }
                            // most of the asked base refused: the stand-in's own clothes become its base, so a
                            // try-on taken off gives back what was under it instead of a bare slot
                            if self.restore_failed.len() * 2 > self.baseline.len() && !self.own_worn.is_empty() && self.baseline != self.own_worn {
                                log("takeover_base_own", &[("refused", self.restore_failed.len().to_string()), ("own", self.own_worn.len().to_string())]);
                                self.baseline = self.own_worn.clone();
                                self.start = self.baseline.clone();
                                self.forget_restores();
                            }
                            if equipped_any {
                                if self.dressing > 0 {
                                    self.dressing -= 1;
                                }
                                return; // the next tick reads the restored list
                            }
                        }
                        // a new copy: the player's outfit goes on before any preview (pieces still loading are waited
                        // for, up to DRESS_TICKS), then the copy's own pieces the player does not wear come off, once each
                        if self.dressing > 0 {
                            self.dressing -= 1;
                            if outstanding && self.dressing > 0 {
                                return;
                            }
                            if self.baseline != self.own_worn {
                                let own: Vec<u32> = w.iter().copied().filter(|i| !self.baseline.contains(i) && !self.ours.contains(i) && !self.shed.contains(i)).collect();
                                for x in own {
                                    self.shed.push(x);
                                    match game.unequip(x) {
                                        Ok(()) => log("takeover_shed", &[("item", format!("{x:08x}"))]),
                                        Err(GameError::Fault(_)) => return self.stop("fault", log),
                                        Err(e) => log("takeover_shed_failed", &[("item", format!("{x:08x}")), ("why", format!("{e:?}"))]),
                                    }
                                }
                            }
                            log("takeover_dressed", &[("missing", if outstanding { "some" } else { "none" }.into()), ("failed", self.restore_failed.len().to_string()), ("shed", self.shed.len().to_string())]);
                            self.dressing = 0;
                            return; // the next tick reads the dressed list
                        }
                    }
                }
                let pick = match self.pinned {
                    Some(item) => self.fit_pick(item, s.mtype, fit, log),
                    None if self.asked || self.idx >= n => None,
                    None => self.cycle_pick(s.mtype, fit, log),
                };
                if let Some(item) = pick {
                    self.request_preview(item, now, game, log);
                }
            }
            TPhase::Requesting { item, since } => match game.resident(piece(item)) {
                Ok(true) => match game.equip(piece(item)) {
                    Ok(()) => {
                        self.put_on(item, who);
                        self.now_showing(item, now);
                        log("takeover_shown", &[("item", format!("{item:08x}")), ("ped", format!("0x{:x}", s.ped)), ("wait_ms", now.saturating_sub(since).to_string())]);
                    }
                    Err(e) => self.failed(item, "equip", e, log),
                },
                Ok(false) if now.saturating_sub(since) > self.resident_ms => self.failed(item, "resident", GameError::Refused("timeout"), log),
                Ok(false) => {}
                Err(e) => self.failed(item, "resident", e, log),
            },
            TPhase::Showing { item, since, equipped, reequips } => {
                if self.cycle_done(since, now) {
                    return;
                }
                let gone = s.worn.as_ref().is_some_and(|w| !w.contains(&item));
                if self.colour_due(item, gone, now.saturating_sub(equipped)) {
                    // the piece-by-piece path misses the colour composite far more often (DK s0): one more equip
                    self.colour_redone = Some((item, self.preview_no));
                    match game.equip(piece(item)) {
                        Ok(()) => {
                            self.phase = TPhase::Showing { item, since, equipped: now, reequips };
                            log("takeover_colour_reapply", &[("item", format!("{item:08x}")), ("after_ms", now.saturating_sub(equipped).to_string()), ("mode", "piece".into())]);
                        }
                        Err(e) => self.failed(item, "colour_reapply", e, log),
                    }
                    return;
                }
                if !gone || now.saturating_sub(equipped) < TAKEOVER_REEQUIP_MS {
                    return;
                }
                if reequips >= TAKEOVER_MAX_REEQUIP {
                    return self.failed(item, "reequip", GameError::Refused("wardrobe_keeps_replacing"), log);
                }
                match game.equip(piece(item)) {
                    Ok(()) => {
                        self.not_ready = 0;
                        self.phase = TPhase::Showing { item, since, equipped: now, reequips: reequips + 1 };
                        log("takeover_reequip", &[("item", format!("{item:08x}")), ("n", (reequips + 1).to_string())]);
                    }
                    Err(e) => self.failed(item, "reequip", e, log),
                }
            }
        }
    }

}

/// Mandy parlor diagnostics: `now` without the items `prev` did not have, and `now` with those new items moved last
/// (both keep the rest in `now`'s order).
pub fn parlor_diag_orders(prev: &[(u32, u32)], now: &[(u32, u32)]) -> (Vec<(u32, u32)>, Vec<(u32, u32)>) {
    let old = |p: &(u32, u32)| prev.iter().any(|q| q.0 == p.0);
    let minus: Vec<(u32, u32)> = now.iter().copied().filter(old).collect();
    let mut last = minus.clone();
    last.extend(now.iter().copied().filter(|p| !old(p)));
    (minus, last)
}

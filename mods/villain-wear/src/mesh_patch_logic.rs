//! Mesh patch, the pure part (findings/DZ-mesh-patch.md). Retargeted geometry goes in through the title's memory: the
//! worn piece's vertex blocks (u32 0x4042, stream table, base f32x3 +0x60, axis mode u32 +0x6C, step f32x3 +0x70,
//! 8-byte position words from +0x80) and Beachy Waves' strand blocks (u32 points start/end +0x44/+0x48, u16 strand
//! count +0x58, u32 points per strand +0x5C, f16 x,y,z + u16 per point) are found from the ped's appearance list,
//! identified by the sha256 of their original bytes, and edited in place. Method from Modmee 0.31.0 clothmesh.inc /
//! facemesh.inc (GPL-3.0, KLVS and Z-ROX; reimplemented from the facts, credit in NOTICE.md).
//!
//! Data beside the DLL: `villain-wear-meshpatch/index.tsv` + `<id>.bin` (+ `<id>.box.bin`), made offline by
//! tools/meshpatch/pack.py. Config: `mesh_patch = off|on` (default on), `mesh_patch_header = on|off` (default on:
//! a block whose box the retarget grew gets the new box too; off: the words re-encoded into the block's own box, refused
//! when that clamps a point further than `mesh_patch_clamp_mm`, default 3). No I/O here: `mesh_patch.rs` is the title
//! side. Host-tested by dll/probe-pure.

use std::collections::HashMap;

use crate::probe_logic::config_value;

pub const KEY: &str = "mesh_patch";
pub const KEY_HEADER: &str = "mesh_patch_header";
pub const KEY_CLAMP: &str = "mesh_patch_clamp_mm";
pub const KEY_STRANDS: &str = "mesh_patch_strands";
/// The folder beside the DLL and its index.
pub const DIR: &str = "villain-wear-meshpatch";
pub const INDEX: &str = "index.tsv";
pub const VB_MAGIC: u32 = 0x4042;
/// Header bytes read per candidate: a vertex block's whole header; a strand block's needs 0x60.
pub const HDR: usize = 0x80;
pub const MAX_VERTS: u32 = 200_000;
/// The ps (points start) a strand block may have at most (the files: 0x43c .. a few KiB).
pub const MAX_STRAND_PS: u32 = 0x10_0000;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub on: bool,
    pub header: bool,
    pub clamp_mm: f32,
    pub strands: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config { on: true, header: true, clamp_mm: 3.0, strands: false }
    }
}

fn on_off(text: &str, key: &str, default: bool, warns: &mut Vec<String>) -> bool {
    match config_value(text, key).map(|v| v.to_ascii_lowercase()) {
        None => default,
        Some(v) => match v.as_str() {
            "on" => true,
            "off" => false,
            "" => default,
            _ => {
                warns.push(format!("{key} = {v}: not off|on; {}", if default { "on" } else { "off" }));
                default
            }
        },
    }
}

pub fn parse_config(text: &str) -> (Config, Vec<String>) {
    let mut w = Vec::new();
    let d = Config::default();
    let on = on_off(text, KEY, d.on, &mut w);
    let header = on_off(text, KEY_HEADER, d.header, &mut w);
    let strands = on_off(text, KEY_STRANDS, d.strands, &mut w);
    let clamp_mm = match config_value(text, KEY_CLAMP) {
        None | Some("") => d.clamp_mm,
        Some(v) => match v.parse::<f32>() {
            Ok(f) if f.is_finite() && (0.0..=1000.0).contains(&f) => f,
            _ => {
                w.push(format!("{KEY_CLAMP} = {v}: not a number 0..1000; {}", d.clamp_mm));
                d.clamp_mm
            }
        },
    };
    (Config { on, header, clamp_mm, strands }, w)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Vb,
    Strand,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Rig {
    Mr1,
    Fr1,
}

impl Rig {
    pub fn as_str(self) -> &'static str {
        match self {
            Rig::Mr1 => "mr1",
            Rig::Fr1 => "fr1",
        }
    }
    pub fn of_body(g: Option<cac_core::Gender>) -> Option<Rig> {
        match g {
            Some(cac_core::Gender::Male) => Some(Rig::Mr1),
            Some(cac_core::Gender::Female) => Some(Rig::Fr1),
            _ => None,
        }
    }
}

/// One patched block (index.tsv row, columns as tools/meshpatch/pack.py HEADER).
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub id: String,
    pub kind: Kind,
    pub rig: Rig,
    pub label: String,
    pub entry: u32,
    pub block: u32,
    pub n: u32,
    /// sha256 of the original key bytes (vb: header 0x80 + words; strand: +0x44..+0x4C, +0x58..+0x60, points).
    pub orig: [u8; 32],
    /// sha256 of the original words only (a header difference vs another block, for the log).
    pub words: [u8; 32],
    pub payload_sha: [u8; 32],
    pub payload_bytes: usize,
    pub box_changed: bool,
    pub clamped: u32,
    pub clamp_max_mm: f32,
    pub box_sha: Option<[u8; 32]>,
}

pub fn hex_digest(s: &str) -> Option<[u8; 32]> {
    let s = s.trim();
    if s.len() != 64 {
        return None;
    }
    let mut o = [0u8; 32];
    for (i, b) in o.iter_mut().enumerate() {
        *b = u8::from_str_radix(s.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some(o)
}

pub fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

const COLS: [&str; 18] = [
    "id", "kind", "rig", "label", "entry", "block", "offset", "n", "orig_sha256", "words_sha256", "new_sha256", "payload_sha256",
    "payload_bytes", "box_changed", "clamped", "clamp_max_mm", "err_max_mm", "box_sha256",
];

/// index.tsv: `#` comments, a header line naming the columns, one row per block. Returns rows and warnings (a bad row
/// is left out, never half used).
pub fn parse_index(text: &str) -> (Vec<Row>, Vec<String>) {
    let (mut rows, mut warns) = (Vec::new(), Vec::new());
    let mut col: Option<HashMap<&str, usize>> = None;
    for (ln, line) in text.lines().enumerate() {
        let line = line.trim_end_matches('\r');
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        let Some(c) = col.as_ref() else {
            let m: HashMap<&str, usize> = f.iter().enumerate().map(|(i, s)| (s.trim(), i)).collect();
            if let Some(miss) = COLS.iter().find(|k| !m.contains_key(*k)) {
                warns.push(format!("{INDEX}: header line {} has no column {miss}; nothing used", ln + 1));
                return (Vec::new(), warns);
            }
            col = Some(m);
            continue;
        };
        let g = |k: &str| f.get(c[k]).map(|s| s.trim()).unwrap_or("");
        let row = (|| -> Option<Row> {
            let id = g("id");
            if id.is_empty() || !id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_') {
                return None;
            }
            Some(Row {
                id: id.to_string(),
                kind: match g("kind") {
                    "vb" => Kind::Vb,
                    "strand" => Kind::Strand,
                    _ => return None,
                },
                rig: match g("rig") {
                    "mr1" => Rig::Mr1,
                    "fr1" => Rig::Fr1,
                    _ => return None,
                },
                label: g("label").to_string(),
                entry: g("entry").parse().ok()?,
                block: g("block").parse().ok()?,
                n: g("n").parse().ok().filter(|n| (1..=MAX_VERTS).contains(n))?,
                orig: hex_digest(g("orig_sha256"))?,
                words: hex_digest(g("words_sha256"))?,
                payload_sha: hex_digest(g("payload_sha256"))?,
                payload_bytes: g("payload_bytes").parse().ok()?,
                box_changed: g("box_changed") == "1",
                clamped: g("clamped").parse().ok()?,
                clamp_max_mm: g("clamp_max_mm").parse().ok().filter(|f: &f32| f.is_finite())?,
                box_sha: match g("box_sha256") {
                    "-" => None,
                    s => Some(hex_digest(s)?),
                },
            })
        })();
        match row {
            Some(r) if payload_len(r.kind, r.n) == r.payload_bytes && (r.kind == Kind::Strand) == r.box_sha.is_none() => rows.push(r),
            _ => warns.push(format!("{INDEX}: line {} unreadable; left out", ln + 1)),
        }
    }
    if col.is_none() {
        warns.push(format!("{INDEX}: no header line; nothing used"));
    }
    (rows, warns)
}

/// The payload (`<id>.bin`) size: vb = new header +0x60..+0x80 then n words; strand = n points.
pub fn payload_len(kind: Kind, n: u32) -> usize {
    match kind {
        Kind::Vb => 0x20 + 8 * n as usize,
        Kind::Strand => 8 * n as usize,
    }
}

/// A row's files checked against the index (a payload that does not hash to the row is refused, the row unused).
pub fn verify_payload(row: &Row, payload: &[u8], boxp: Option<&[u8]>) -> Result<(), String> {
    if payload.len() != row.payload_bytes || sha256(payload) != row.payload_sha {
        return Err(format!("{}.bin does not match the index (size or sha256)", row.id));
    }
    if row.kind == Kind::Vb {
        // the axis mode is never ours to change
        let Some(b) = boxp else { return Err(format!("{}.box.bin missing", row.id)) };
        if b.len() != 8 * row.n as usize || Some(sha256(b)) != row.box_sha {
            return Err(format!("{}.box.bin does not match the index (size or sha256)", row.id));
        }
    }
    Ok(())
}

/// Vertex count of a vertex block from its header: u32 0x4042 at +0, positions from +0x80 to the next stream of the
/// stream table (Modmee fm_parse). None when not a vertex block.
pub fn vb_count(hdr: &[u8]) -> Option<u32> {
    if hdr.len() < HDR || u32_at(hdr, 0) != VB_MAGIC {
        return None;
    }
    let mut mn = u32::MAX;
    for s in 1..23usize {
        let v = u32_at(hdr, s * 4);
        let off = (v >> 8) * 2;
        if v != 0 && s * 4 < 0x5C && off > 0x80 && off < mn {
            mn = off;
        }
    }
    let n = (mn != u32::MAX).then(|| (mn - 0x80) / 8)?;
    (1..=MAX_VERTS).contains(&n).then_some(n)
}

/// A strand block's points start and point count from its first 0x60 bytes. None when not plausible.
pub fn strand_layout(hdr: &[u8]) -> Option<(u32, u32)> {
    if hdr.len() < 0x60 {
        return None;
    }
    let (ps, pe) = (u32_at(hdr, 0x44), u32_at(hdr, 0x48));
    let ns = u16::from_le_bytes([hdr[0x58], hdr[0x59]]) as u32;
    let npt = u32_at(hdr, 0x5C);
    let n = ns.checked_mul(npt)?;
    (ns > 0 && npt > 0 && npt <= 256 && (0x60..MAX_STRAND_PS).contains(&ps) && pe > ps && pe - ps == n * 8 && n <= MAX_VERTS).then_some((ps, n))
}

/// The key hash of a block in memory: `hdr` its first `HDR` bytes, `body` the n words (vb, from +0x80) or n points.
pub fn key_hash(kind: Kind, hdr: &[u8], body: &[u8]) -> [u8; 32] {
    let mut s = Sha256::new();
    match kind {
        Kind::Vb => s.update(&hdr[..0x80]),
        Kind::Strand => {
            s.update(&hdr[0x44..0x4C]);
            s.update(&hdr[0x58..0x60]);
        }
    }
    s.update(body);
    s.finish()
}

/// Where in the block the key body starts (vb +0x80; strand its points start).
pub fn body_at(kind: Kind, hdr: &[u8]) -> Option<(usize, u32)> {
    match kind {
        Kind::Vb => vb_count(hdr).map(|n| (0x80, n)),
        Kind::Strand => strand_layout(hdr).map(|(ps, n)| (ps as usize, n)),
    }
}

/// What to write for a row in a block: (offset in the block, bytes). `payload`/`boxp` verified (`verify_payload`).
pub fn plan(row: &Row, cfg: &Config, payload: &[u8], boxp: Option<&[u8]>, body_off: usize) -> Result<(usize, Vec<u8>), String> {
    match row.kind {
        Kind::Strand => Ok((body_off, payload.to_vec())),
        Kind::Vb if !row.box_changed => Ok((0x80, payload[0x20..].to_vec())),
        Kind::Vb if cfg.header => Ok((0x60, payload.to_vec())),
        Kind::Vb => {
            if row.clamp_max_mm > cfg.clamp_mm {
                return Err(format!("in-box words clamp {:.1} mm > {KEY_CLAMP} {:.1}", row.clamp_max_mm, cfg.clamp_mm));
            }
            Ok((0x80, boxp.ok_or("no box payload")?.to_vec()))
        }
    }
}

/// Who uses a block now: our ped of a known rig, our ped of no known rig, or anybody else.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum User {
    Ours(Rig),
    OursUnknown,
    Other,
}

/// The shared-block rule (the block is the drawable's, so EVERY ped wearing the piece shows the edit): patch only when
/// every user is one of ours with the row's body. Err = the log reason.
/// Rig mismatch is checked before `shared` so an opposite-rig block worn by our ped AND an NPC returns `"rig"`
/// (no wasted slow `shared` poll storm).
pub fn may_patch(rig: Rig, users: &[User]) -> Result<(), &'static str> {
    if users.iter().any(|u| matches!(u, User::OursUnknown) || matches!(u, User::Ours(r) if *r != rig)) {
        return Err("rig");
    }
    if users.iter().any(|u| *u == User::Other) {
        return Err("shared");
    }
    if users.is_empty() {
        return Err("unused");
    }
    Ok(())
}

/// The rows by (kind, n): the cheap first test for a candidate block.
#[derive(Default, Debug)]
pub struct Lookup {
    pub by_n: HashMap<(Kind, u32), Vec<usize>>,
}

impl Lookup {
    pub fn new(rows: &[Row]) -> Self {
        let mut by_n: HashMap<(Kind, u32), Vec<usize>> = HashMap::new();
        for (i, r) in rows.iter().enumerate() {
            by_n.entry((r.kind, r.n)).or_default().push(i);
        }
        Lookup { by_n }
    }
    pub fn has(&self, kind: Kind, n: u32) -> bool {
        self.by_n.contains_key(&(kind, n))
    }
    /// The row whose original hash is `key` among the rows of (kind, n); `Err(true)` when only the words match (the
    /// header differs: logged, refused), `Err(false)` when nothing matches. `words` is computed lazily only on a key
    /// miss when at least one row shares `(kind, n)`.
    pub fn find<F: FnOnce() -> [u8; 32]>(&self, rows: &[Row], kind: Kind, n: u32, key: &[u8; 32], words: F) -> Result<usize, bool> {
        let list = self.by_n.get(&(kind, n)).map(|v| v.as_slice()).unwrap_or(&[]);
        if list.is_empty() {
            return Err(false);
        }
        if let Some(i) = list.iter().copied().find(|&i| rows[i].orig == *key) {
            return Ok(i);
        }
        let w = words();
        Err(list.iter().any(|&i| rows[i].words == w))
    }
}

/// Full passes still run after the worn signature last changed, even when it stays the same: the blocks of a
/// fresh re-dress may still be streaming in (no node pointers yet, or outside the allocation), and a pass that
/// found nothing would otherwise never come back until the next re-dress (EH r18h P2 5). 20 x 500 ms = 10 s.
pub const RETRY_PASSES: u8 = 50;

/// Whether this tick runs a full pass, and the retry count to keep. `sig`/`last` the worn signature now / at the
/// last pass, `ours_ok` every patched block still holds our bytes, `left` passes still owed since the last change.
pub fn pass_due(sig: u64, last: u64, ours_ok: bool, left: u8) -> (bool, u8) {
    if sig != last {
        (true, RETRY_PASSES)
    } else if !ours_ok {
        (true, left)
    } else if left > 0 {
        (true, left - 1)
    } else {
        (false, 0)
    }
}

/// Folder of the fur rows (masks, costume animal suits, gloves, tail belt, shoes, fur strands; about 2.5 MB). Ships with
/// the mod itself on both platforms (data folder / beside the DLL), unlike the large optional hair pack in `DIR`.
pub const FUR_DIR: &str = "villain-wear-meshpatch-fur";

/// Hair retarget rows (the big optional pack): strand rows labelled `hair_*` or by hair drawable `935c3e48-*`.
pub fn is_hair_row(row: &Row) -> bool {
    row.label.starts_with("hair_") || row.label.starts_with("935c3e48")
}

/// Rows of the optional hair pack (`base`) and of the shipped fur folder, one list. With a fur folder present, the
/// base keeps only its hair rows: an old full pack still carries (older) fur rows, which must not compete with it.
/// Without one the base is used whole. The flag is true for rows from the fur
/// folder, so payloads are read from the folder the row came from.
pub fn merge_rows(base: Vec<Row>, fur: Vec<Row>) -> (Vec<Row>, Vec<bool>) {
    let have_fur = !fur.is_empty();
    let mut rows = Vec::with_capacity(base.len() + fur.len());
    let mut from_fur = Vec::with_capacity(base.len() + fur.len());
    for r in base {
        if !have_fur || is_hair_row(&r) {
            rows.push(r);
            from_fur.push(false);
        }
    }
    for r in fur {
        rows.push(r);
        from_fur.push(true);
    }
    (rows, from_fur)
}

/// The walk time budget (us) of a pass: no limit on the passes right after the worn lists changed (the first one and
/// its retries), as in 0.1.10, so a fursuit is patched in the pass that first sees its blocks (owner 12-17: a 2 ms /
/// 8 ms capped walk left previewed fursuits unpatched); the normal small one on every later check.
pub const FIRST_PASS_BUDGET_US: u128 = u128::MAX;

pub fn walk_budget_us(first_pass_after_change: bool, normal_us: u128) -> u128 {
    if first_pass_after_change { normal_us.max(FIRST_PASS_BUDGET_US) } else { normal_us }
}

/// Whether a block we patched is put back to its original bytes now (plan F1: only on a complete walk).
/// `listed` the block is still under a worn model, `holds` it still holds our bytes, `cutscene` a cutscene plays,
/// `partial_walk` the walk stopped at its time budget so `listed` is incomplete.
pub fn restore_now(listed: bool, geo_ok: bool, holds: bool, cutscene: bool, partial_walk: bool) -> bool {
    if listed && geo_ok && holds {
        return false;
    }
    !(holds && (cutscene || partial_walk))
}

/// One summary per fur item (plan F7): when its last block landed, or that it gave up.
#[derive(Debug, Default)]
pub struct ItemRun {
    pub key: String,
    pub start_ms: u64,
    pub last_ms: u64,
    pub applied: Vec<usize>,
    pub refused: Vec<usize>,
    pub said: bool,
}

#[derive(Debug, Default)]
pub struct ItemTracker {
    pub runs: Vec<ItemRun>,
}

impl ItemTracker {
    pub const fn new() -> Self {
        Self { runs: Vec::new() }
    }

    fn run(&mut self, key: &str, now: u64) -> &mut ItemRun {
        if let Some(i) = self.runs.iter().position(|r| r.key == key) {
            if self.runs[i].said {
                // a new equip after the item was reported: a new run
                self.runs.remove(i);
            } else {
                return &mut self.runs[i];
            }
        }
        if self.runs.len() >= 128 {
            self.runs.remove(0);
        }
        self.runs.push(ItemRun { key: key.to_string(), start_ms: now, last_ms: now, ..ItemRun::default() });
        self.runs.last_mut().expect("just pushed")
    }

    pub fn applied(&mut self, key: &str, block: usize, now: u64) {
        let r = self.run(key, now);
        r.refused.retain(|&b| b != block);
        if !r.applied.contains(&block) {
            r.applied.push(block);
            r.last_ms = now;
        }
    }

    pub fn refused(&mut self, key: &str, block: usize, now: u64) {
        let r = self.run(key, now);
        if !r.applied.contains(&block) && !r.refused.contains(&block) {
            r.refused.push(block);
        }
    }

    /// The log lines owed once no pass is owed any more (`quiet`): "done" for an item with blocks written, "gave up" for
    /// one whose blocks were only refused. Each run is reported once.
    pub fn settle(&mut self, quiet: bool) -> Vec<String> {
        let mut out = Vec::new();
        if !quiet {
            return out;
        }
        for r in self.runs.iter_mut().filter(|r| !r.said) {
            r.said = true;
            out.push(if r.applied.is_empty() {
                format!("mesh_patch_gave_up item={} refused={} (nothing written; stays in the title's own fit)", r.key, r.refused.len())
            } else {
                format!(
                    "mesh_patch_done item={} ms={} blocks={} refused={}",
                    r.key,
                    r.last_ms.saturating_sub(r.start_ms),
                    r.applied.len(),
                    r.refused.len()
                )
            });
        }
        out
    }
}

/// Gap between slow re-check passes while a block was refused as `shared` (ms).
pub const SHARED_POLL_MS: u64 = 500;
/// Slow re-check passes owed after a `shared` refusal (120 x 500 ms = 60 s), reset by every re-dress.
pub const SHARED_POLLS: u8 = 120;

/// Whether a quiet tick (no pass owed by `pass_due`) still runs a pass because a block was refused as `shared`:
/// another pool ped (the title's item-menu preview ped, a ped being torn down) held the same model when the piece was
/// put back on, and the fast retries (`RETRY_PASSES` x 33 ms, about 1.7 s) ended before it let go. `pending` slow
/// polls owed, `now`/`next` the clock and the earliest time of the next poll. Without this a mask put back through the
/// title's item menu kept its stock strand zones and fit for good (owner 12-13).
pub fn shared_poll_due(due: bool, pending: u8, now: u64, next: u64) -> bool {
    !due && pending > 0 && now >= next
}

/// Live body morph parameters (native character DOFs + `body_shape` sliders: chest, belly, butt/hips)
/// applied to female-fitted male fursuit body meshes (`004`/`005`), their fur strands, and Fox tail.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ChestMorph {
    pub size: f32,
    pub fat: f32,
    pub muscle: f32,
    pub height: f32,
    pub spacing: f32,
    pub round: f32,
    pub cleavage: f32,
    pub belly: f32,
    pub butt: f32,
    pub hips: f32,
}

impl ChestMorph {
    /// Quantized signature (0.02 slider steps) so any slider drag or character switch triggers a live re-morph.
    pub fn sig(self) -> u64 {
        let vals = [
            self.size, self.fat, self.muscle, self.height, self.spacing,
            self.round, self.cleavage, self.belly, self.butt, self.hips,
        ];
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for v in vals {
            let q = (v.clamp(-2.0, 3.0) * 50.0).round() as i16 as u16 as u64;
            h ^= q;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        h
    }
}

/// Whether an index row is a female-fitted male fursuit body (mesh or strand) that should receive live chest morphing.
pub fn is_fursuit_body_row(row: &Row) -> bool {
    if row.rig != Rig::Fr1 {
        return false;
    }
    row.label.starts_with("costumeanimal_mr1_000")
        || row.label.starts_with("costumeanimal_mr1_004")
        || row.label.starts_with("costumeanimal_mr1_005")
        || row.label.starts_with("fur_ae55c064")
        || row.label.starts_with("fur_83350801")
        || row.label.starts_with("fur_408405aa")
        || row.label.starts_with("fur_6515cecd")
        || row.label.starts_with("fur_6df7e091")
        || row.label.starts_with("fur_f8d36144")
        || row.label.starts_with("fur_1a63cd8e")
}

/// Whether an index row is a female-fitted male fursuit tail (mesh or strand) that needs rear/up alignment
/// to sit cleanly on Lucia's curved glutes instead of sunk forward into the butt.
pub fn is_fursuit_tail_row(row: &Row) -> bool {
    if row.rig != Rig::Fr1 {
        return false;
    }
    row.label.starts_with("beltattachmentnovelty_mr1_000")
        || row.label.starts_with("fur_7fe398da")
        || row.label.starts_with("fur_918a3c27")
}

/// Bind-space offset for female-fitted Fox tail VBs and strands (zero: keeps tail VB and fur sim aligned).
pub fn tail_shift(_m: ChestMorph) -> [f32; 3] {
    [0.0, 0.0, 0.0]
}

/// Smooth chest/breast + belly displacement in model bind space (X right/left, -Y front, +Z up).
pub fn breast_disp(p: [f32; 3], m: ChestMorph) -> [f32; 3] {
    // Front torso (-Y) only; back/glutes stay at retargeted shell so back fur strands stay flush.
    if p[1] >= -0.01 {
        return [0.0, 0.0, 0.0];
    }
    // 10 cm ramp (was 5 cm): a steep ramp sheared the side wall of the chest and opened a strand gap (owner 12-12 "hole").
    let front = ((-0.02 - p[1]) / 0.10).clamp(0.0, 1.0);
    let front = front * front * (3.0 - 2.0 * front);
    let size = m.size.max(0.0);
    let fat = m.fat.max(0.0);
    let muscle = m.muscle.max(0.0);
    let height = m.height.clamp(-1.0, 1.0);
    let round = m.round.clamp(-1.0, 1.0);
    let cleavage = m.cleavage.clamp(-1.0, 1.0);
    let fwd = (0.008 + size * 0.040 + fat * 0.015 + muscle * 0.006 + m.size.min(0.0) * 0.008).max(0.004);
    let cx_abs = (0.096 + m.spacing.clamp(-1.0, 1.0) * 0.016 - cleavage * 0.012).clamp(0.068, 0.132);
    let cz = 0.200 + height * 0.026;
    // Broad, rounded footprint (wide rx + softer lower rz_dn + smooth sternum blend) to avoid triangular peaks.
    let rx = 0.156 + size * 0.022 + round.max(0.0) * 0.012;
    let rz_up = 0.160 + size * 0.018 + round.max(0.0) * 0.010;
    let rz_dn = 0.142 + size * 0.020;

    let mut ch = [0.0f32; 3];
    for sign in [-1.0f32, 1.0f32] {
        let cx = sign * cx_abs;
        let dx = (p[0] - cx) / rx;
        let rz = if p[2] >= cz { rz_up } else { rz_dn };
        let dz = (p[2] - cz) / rz;
        let r2 = dx * dx + dz * dz;
        if r2 < 1.0 {
            // Broad quartic smooth dome: zero 2nd derivative at apex (never pointy/triangular), C1-smooth rim.
            let q = 1.0 - r2 * r2;
            let w = q * q * (3.0 - 2.0 * q) * front;
            ch[0] += ((p[0] - cx) * (size * 0.05) + sign * (0.006 + size * 0.010)) * w;
            ch[1] -= fwd * w;
            ch[2] += w * (height * 0.010 - size * 0.012);
            // Upper-outer fill so fox/cat suits curve smoothly toward the armpit without a sharp ridge.
            let out_t = (sign * (p[0] - cx) / rx).clamp(0.0, 1.0);
            let up_t = ((p[2] - cz) / rz_up).clamp(0.0, 1.0);
            let pad = out_t * (1.0 - out_t) * 4.0 * up_t * (1.0 - up_t) * 4.0 * w;
            ch[0] += sign * 0.005 * pad;
            ch[1] -= fwd * 0.18 * pad;
        }
    }
    let max_fwd = fwd * (1.05 + cleavage.max(0.0) * 0.08);
    if ch[1] < -max_fwd {
        ch[1] = -max_fwd;
    }
    let mut out = ch;

    // Upper chest / sternum / collarbone / front-shoulder clearance (-Y and slight +Z over clavicle)
    // for all fr1-fitted fursuits (Z 0.24..0.50, |X| < 0.25). Applied after max_fwd so size=0 still clears.
    if p[1] < -0.01 && p[2] > 0.24 && p[2] < 0.50 && p[0].abs() < 0.25 {
        let fu = ((-0.01 - p[1]) / 0.05).clamp(0.0, 1.0);
        let fu = fu * fu * (3.0 - 2.0 * fu);
        let ux = p[0] / 0.25;
        let uz = (p[2] - 0.37) / 0.13;
        let r2 = ux * ux + uz * uz;
        if r2 < 1.0 {
            let t = 1.0 - r2;
            out[1] -= 0.014 * t * t * fu;
        }
    }

    // Clavicle & top-of-shoulder clearance (+Z lift and -Y relief across Z 0.36..0.50, |X| 0.04..0.25)
    // so cat/fox suit necklines and shoulder caps never clip female collarbones/deltoids.
    if p[2] > 0.36 && p[2] < 0.50 && p[0].abs() > 0.04 && p[0].abs() < 0.25 && p[1] > -0.15 && p[1] < 0.08 {
        let sx = ((p[0].abs() - 0.145) / 0.105).clamp(-1.0, 1.0);
        let sz = ((p[2] - 0.43) / 0.07).clamp(-1.0, 1.0);
        let sy = ((p[1] + 0.035) / 0.115).clamp(-1.0, 1.0);
        let r2 = sx * sx + sz * sz + sy * sy;
        if r2 < 1.0 {
            let t = 1.0 - r2;
            let s = t * t;
            out[2] += 0.008 * s;
            if p[1] < 0.02 {
                out[1] -= 0.009 * s;
            }
        }
    }

    // Gentle waist / lower-ribcage taper (Z 0.00..0.24, torso |X| < 0.22) softens the boxy male ribcage
    // into a natural female waist curve identically across VB and strands.
    if p[2] > 0.00 && p[2] < 0.24 && p[0].abs() > 0.06 && p[0].abs() < 0.22 {
        let wz = ((p[2] - 0.12) / 0.12).clamp(-1.0, 1.0);
        let w = (1.0 - wz * wz).powi(2);
        let wx = ((0.22 - p[0].abs()) / 0.04).clamp(0.0, 1.0);
        let wx = wx * wx * (3.0 - 2.0 * wx);
        out[0] -= p[0] * 0.055 * w * wx;
    }

    // Front belly fullness (-Y) when belly fat/roundness sliders are raised.
    let belly = m.belly.max(0.0);
    if belly > 0.01 {
        let bx = p[0] / 0.145;
        let bz = (p[2] - 0.015) / 0.125;
        let r2 = bx * bx + bz * bz;
        if r2 < 1.0 {
            let t = 1.0 - r2;
            out[1] -= belly * 0.036 * t * t.sqrt() * front;
        }
    }
    out
}

pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e = -14i32;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (f << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | (0xFF << 23) | (frac << 13));
    }
    f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (frac << 13))
}

fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
    let frac = b & 0x007F_FFFF;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (frac | 0x0080_0000) >> (1 - exp);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    if exp >= 31 {
        return sign | 0x7BFF; // clamp to finite f16 max
    }
    let rounded = frac + 0x1000;
    if (rounded & 0x0080_0000) != 0 {
        sign | (((exp + 1).min(30) as u16) << 10)
    } else {
        sign | ((exp as u16) << 10) | ((rounded >> 13) as u16)
    }
}

/// Translates every point of a tail strand payload by `shift` plus smooth upward/backward clearance
/// along the entire top/back ridge of the tail (root to tip, no Z-cutoff seam).
pub fn shift_strand_payload(payload: &[u8], n: u32, shift: [f32; 3]) -> Vec<u8> {
    let mut out = payload.to_vec();
    let count = (n as usize).min(out.len() / 8);
    for i in 0..count {
        let o = i * 8;
        let x = f16_to_f32(u16::from_le_bytes([out[o], out[o + 1]]));
        let y = f16_to_f32(u16::from_le_bytes([out[o + 2], out[o + 3]]));
        let z = f16_to_f32(u16::from_le_bytes([out[o + 4], out[o + 5]]));
        let ty = ((y - 0.11) / 0.06).clamp(0.0, 1.0);
        let ty = ty * ty * (3.0 - 2.0 * ty);
        let tz = ((-0.06 - z) / 0.06).clamp(0.0, 1.0);
        let tz = tz * tz * (3.0 - 2.0 * tz);
        let clear = ty * tz;
        let dy_clear = 0.016 * clear;
        let dz_clear = 0.018 * clear;
        out[o..o + 2].copy_from_slice(&f32_to_f16(x + shift[0]).to_le_bytes());
        out[o + 2..o + 4].copy_from_slice(&f32_to_f16(y + shift[1] + dy_clear).to_le_bytes());
        out[o + 4..o + 6].copy_from_slice(&f32_to_f16(z + shift[2] + dz_clear).to_le_bytes());
    }
    out
}

/// Translates every vertex of a VB payload by a constant bind-space offset `shift` (just shifts header `off`).
pub fn shift_vb_payload(payload: &[u8], n: u32, shift: [f32; 3]) -> Option<Vec<u8>> {
    if payload.len() != 0x20 + 8 * n as usize || n == 0 {
        return None;
    }
    let rd_f32 = |o: usize| f32::from_le_bytes([payload[o], payload[o + 1], payload[o + 2], payload[o + 3]]);
    let rot = u32_at(payload, 0x0C);
    if rot > 2 {
        return None;
    }
    let ds = match rot {
        0 => [shift[2], shift[1], -shift[0]],
        1 => [shift[2], shift[0], shift[1]],
        _ => shift,
    };
    let mut out = payload.to_vec();
    for j in 0..3 {
        let v = rd_f32(j * 4) + ds[j];
        out[j * 4..j * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    Some(out)
}

pub fn is_cat_fursuit_row(row: &Row) -> bool {
    row.rig == Rig::Fr1
        && (row.label.starts_with("fur_1a63cd8e") || row.label.starts_with("costumeanimal_mr1_005"))
}

/// Extra forward (-Y) chest offset for Cat suit (zero: `breast_disp` already handles rounded bust contour +
/// upper-sternum/clavicle clearance identically to Fox suit; an extra sternum oval flattened the cleavage valley).
fn cat_chest_dy(_p: [f32; 3]) -> f32 {
    0.0
}

pub fn morph_strand_payload_for(payload: &[u8], n: u32, m: ChestMorph, cat_slim: bool) -> Vec<u8> {
    let mut out = payload.to_vec();
    let count = (n as usize).min(out.len() / 8);
    for i in 0..count {
        let o = i * 8;
        let x = f16_to_f32(u16::from_le_bytes([out[o], out[o + 1]]));
        let y = f16_to_f32(u16::from_le_bytes([out[o + 2], out[o + 3]]));
        let z = f16_to_f32(u16::from_le_bytes([out[o + 4], out[o + 5]]));
        let mut d = breast_disp([x, y, z], m);
        if cat_slim {
            d[1] += cat_chest_dy([x, y, z]);
        }
        // Extra +5 mm forward clearance on morphed chest strands so breathing never pokes mesh through fur.
        if d[1] < -0.002 {
            d[1] -= 0.005 * (d[1].abs() / 0.025).clamp(0.0, 1.0);
        }
        // Smooth radial outward + backward clearance across upper butt, lower back, and waist/hip sides
        // (gentle upper taper to z=+0.24 avoids any V-shadow shelf across the lower back while leaving upper back >=0.25 untouched; arms |x| >= 0.25 untouched).
        if y > -0.04 && z > -0.32 && z < 0.24 && x.abs() < 0.25 {
            let z_lo = ((z + 0.32) / 0.12).clamp(0.0, 1.0);
            let z_hi = ((0.24 - z) / 0.16).clamp(0.0, 1.0);
            let wz = z_lo * z_lo * (3.0 - 2.0 * z_lo) * z_hi * z_hi * (3.0 - 2.0 * z_hi);
            let wx_t = ((0.25 - x.abs()) / 0.04).clamp(0.0, 1.0);
            let wx = wx_t * wx_t * (3.0 - 2.0 * wx_t);
            let wy_t = ((y + 0.04) / 0.08).clamp(0.0, 1.0);
            let wy = wy_t * wy_t * (3.0 - 2.0 * wy_t);
            let w = wz * wx * wy;
            let yp = y.max(0.0);
            let r = (x * x + yp * yp).sqrt();
            if r > 0.04 {
                d[0] += (x / r) * 0.014 * w;
                d[1] += (yp / r) * 0.014 * w;
            }
            if y > 0.02 {
                let by = ((y - 0.02) / 0.06).clamp(0.0, 1.0);
                let by = by * by * (3.0 - 2.0 * by);
                d[1] += 0.008 * w * by;
            }
        }
        if d[0] == 0.0 && d[1] == 0.0 && d[2] == 0.0 {
            continue;
        }
        out[o..o + 2].copy_from_slice(&f32_to_f16(x + d[0]).to_le_bytes());
        out[o + 2..o + 4].copy_from_slice(&f32_to_f16(y + d[1]).to_le_bytes());
        out[o + 4..o + 6].copy_from_slice(&f32_to_f16(z + d[2]).to_le_bytes());
    }
    out
}

pub fn morph_vb_payload_for(payload: &[u8], n: u32, m: ChestMorph, cat_slim: bool) -> Option<Vec<u8>> {
    let count = n as usize;
    if payload.len() != 0x20 + 8 * count || count == 0 {
        return None;
    }
    let rd_f32 = |o: usize| f32::from_le_bytes([payload[o], payload[o + 1], payload[o + 2], payload[o + 3]]);
    let off = [rd_f32(0) as f64, rd_f32(4) as f64, rd_f32(8) as f64];
    let rot = u32_at(payload, 0x0C);
    let sc = [rd_f32(0x10) as f64, rd_f32(0x14) as f64, rd_f32(0x18) as f64];
    if rot > 2 || sc.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return None;
    }
    let mut stored = Vec::with_capacity(count);
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for i in 0..count {
        let o = 0x20 + i * 8;
        let w0 = u16::from_le_bytes([payload[o], payload[o + 1]]) as u32;
        let w1 = u16::from_le_bytes([payload[o + 2], payload[o + 3]]) as u32;
        let w2 = u16::from_le_bytes([payload[o + 4], payload[o + 5]]) as u32;
        let w3 = u16::from_le_bytes([payload[o + 6], payload[o + 7]]) as u32;
        let c = [((w1 << 8) | (w0 >> 8)) as f64, ((w2 << 8) | (w0 & 255)) as f64, w3 as f64];
        let s = [c[0] * sc[0] + off[0], c[1] * sc[1] + off[1], c[2] * sc[2] + off[2]];
        let w = match rot {
            0 => [-s[2] as f32, s[1] as f32, s[0] as f32],
            1 => [s[1] as f32, s[2] as f32, s[0] as f32],
            _ => [s[0] as f32, s[1] as f32, s[2] as f32],
        };
        let mut d = breast_disp(w, m);
        if cat_slim {
            d[1] += cat_chest_dy(w);
        }
        let nw = [w[0] as f64 + d[0] as f64, w[1] as f64 + d[1] as f64, w[2] as f64 + d[2] as f64];
        let ns = match rot {
            0 => [nw[2], nw[1], -nw[0]],
            1 => [nw[2], nw[0], nw[1]],
            _ => [nw[0], nw[1], nw[2]],
        };
        for j in 0..3 {
            lo[j] = lo[j].min(ns[j]);
            hi[j] = hi[j].max(ns[j]);
        }
        stored.push(ns);
    }
    let tops = [((1u32 << 24) - 1) as f64, ((1u32 << 24) - 1) as f64, ((1u32 << 16) - 1) as f64];
    let mut new_off = off;
    let mut new_sc = sc;
    for j in 0..3 {
        let cur_hi = off[j] + sc[j] * tops[j];
        if lo[j] < off[j] || hi[j] > cur_hi {
            let mn = lo[j].min(off[j]);
            let mx = hi[j].max(cur_hi);
            new_off[j] = mn;
            new_sc[j] = ((mx - mn) / tops[j]).max(1e-7);
        }
    }
    let mut out = payload.to_vec();
    for j in 0..3 {
        out[j * 4..j * 4 + 4].copy_from_slice(&(new_off[j] as f32).to_le_bytes());
        out[0x10 + j * 4..0x10 + j * 4 + 4].copy_from_slice(&(new_sc[j] as f32).to_le_bytes());
    }
    for (i, ns) in stored.iter().enumerate() {
        let o = 0x20 + i * 8;
        let mut c = [0u32; 3];
        for j in 0..3 {
            c[j] = ((ns[j] - new_off[j]) / new_sc[j]).round().clamp(0.0, tops[j]) as u32;
        }
        let w0 = (((c[0] & 255) << 8) | (c[1] & 255)) as u16;
        let w1 = (c[0] >> 8) as u16;
        let w2 = (c[1] >> 8) as u16;
        let w3 = c[2] as u16;
        out[o..o + 2].copy_from_slice(&w0.to_le_bytes());
        out[o + 2..o + 4].copy_from_slice(&w1.to_le_bytes());
        out[o + 4..o + 6].copy_from_slice(&w2.to_le_bytes());
        out[o + 6..o + 8].copy_from_slice(&w3.to_le_bytes());
    }
    Some(out)
}

/// A cheap signature of a ped's appearance list (the element array bytes): changes on every re-dress.
pub fn fnv64(data: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in data {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

// ------------------------------------------------------------------------------------------------ sha256 (FIPS 180-4)

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
    0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
    0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    len: usize,
    total: u64,
}

impl Sha256 {
    pub fn new() -> Self {
        Sha256 {
            h: [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19],
            buf: [0; 64],
            len: 0,
            total: 0,
        }
    }
    fn block(&mut self) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([self.buf[4 * i], self.buf[4 * i + 1], self.buf[4 * i + 2], self.buf[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, y) in self.h.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *x = x.wrapping_add(y);
        }
    }
    pub fn update(&mut self, mut data: &[u8]) {
        self.total += data.len() as u64;
        while !data.is_empty() {
            let k = (64 - self.len).min(data.len());
            self.buf[self.len..self.len + k].copy_from_slice(&data[..k]);
            self.len += k;
            data = &data[k..];
            if self.len == 64 {
                self.block();
                self.len = 0;
            }
        }
    }
    pub fn finish(mut self) -> [u8; 32] {
        let bits = self.total.wrapping_mul(8);
        self.update(&[0x80]);
        while self.len != 56 {
            self.update(&[0]);
        }
        self.buf[56..].copy_from_slice(&bits.to_be_bytes());
        self.block();
        let mut o = [0u8; 32];
        for (i, v) in self.h.iter().enumerate() {
            o[4 * i..4 * i + 4].copy_from_slice(&v.to_be_bytes());
        }
        o
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut s = Sha256::new();
    s.update(data);
    s.finish()
}

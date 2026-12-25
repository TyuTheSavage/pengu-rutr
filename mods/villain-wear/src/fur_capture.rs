//! Fur capture: a read-only probe that dumps what a worn fur item is made of, so the strand fur (whiskers, brows,
//! body fur strands) can later be refitted from the male body to the female one. Config `fur_capture = on|off`
//! (default off) in villain-wear-render.txt. Nothing is written into the title's memory.
//!
//! Ported walks (reimplemented, GPL-3.0-or-later, credit "KLVS and Z-ROX", Modmee Character Editor 0.31.x):
//!  - the worn pieces' models: ped +0x28 draw handler, +0x150 appearance, +0x28 element count, +0x30 elements of
//!    0x50 bytes, three LOD model pointers 0x18 apart (clothmesh.inc cm_walk, as `mesh_patch` does);
//!  - the strand hair of a ped: appearance +0x1C piece count, +0x20 pieces of 0x110 (item +0x10, place +0x1C), +0x384
//!    bits of the strand-bearing pieces, [+0xE0] + piece * 0x10 the piece's hair handle list (ptr, u16 count), a
//!    handle resolved through the hair instance pool (gen 0x07C17778, ptrs 0x07C177A8) (haircol_game.inc hc_walk,
//!    hc_inst; findings/DY-hair-colour.md);
//!  - the skeleton: the entity's vtable +0xA8 getter, the object's header (posehook.inc st_open, as `face_sculpt`).
//!    The getter is the only title routine called; guarded.
//! Block recognisers from `mesh_patch_logic`: vertex blocks (u32 0x4042, `vb_count`) and strand blocks
//! (`strand_layout`, findings/DZ-mesh-patch.md, from the Beachy Waves streamed dumps).
//!
//! When: every `TICK_MS` on the script thread (vise_link). Subjects: the preview copy (`preview_copy::COPY_PED`, menu
//! open) and the played character. Once a subject has worn a fur item (`probe_logic::FUR_ITEMS`) for `SETTLE_MS`
//! (longer, up to `STRAND_WAIT_MS`, while no strand data turned up), one capture per (item, body model) per run.
//! The element models present while the subject wore no fur item are the baseline: elements new since then are the
//! item's ("target" elements, full pointer-graph dumps); without a baseline every element is a target.
//!
//! Output beside the DLL: `fur-capture/<item>-<model>.bin` (chunks, below) and `.txt` (summary, one line per chunk
//! plus what was found and what is missing). Chunk: b"FC", u8 tag length, tag (ascii), u64 address, u32 length, bytes.
//! Bounded: `BUDGET` bytes per capture, `MAX_NODES` graph nodes per root, every read through `crate::mem` (a fault is
//! a failed read). Probe events: `fur_capture` (one per capture), `fur_capture_wait` (strand data not yet seen),
//! `fur_capture_write_failed`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::sync::Mutex;

use crate::live::ProcMem;
use crate::mem;
use crate::mesh_patch_logic as ml;
use crate::preview_copy::{base, now_ms, rd};
use crate::probe_logic::{config_value, read_ped, read_worn};

pub static ON: AtomicBool = AtomicBool::new(false);

pub const KEY: &str = "fur_capture";
pub const DIR: &str = "fur-capture";
const RVA_PLAYER_PED: usize = 0x0AB5_6E38;
const RVA_INST_GEN: usize = 0x07C1_7778;
const RVA_INST_PTR: usize = 0x07C1_77A8;
const TICK_MS: u64 = 250;
const SETTLE_MS: u64 = 2_000;
const STRAND_WAIT_MS: u64 = 5_000;
/// Bytes per capture file (chunk payloads).
const BUDGET: usize = 48 << 20;
const MAX_NODES: usize = 384;
const NODE_BIG: usize = 0x400;
/// Bytes after a vertex block's last stream offset: n * this (the last stream's stride is not known; 0x20 covers it).
const VB_TAIL_PER_VERT: usize = 0x20;
const VB_MAX: usize = 8 << 20;
/// Bytes after a strand block's points end (per-strand roots / bindings, if any, are not located yet).
const STRAND_TAIL: usize = 0x2_0000;
const STRAND_MAX: usize = 4 << 20;

/// `fur_capture = on|off` (default off); anything else is off.
pub fn parse_config(text: &str) -> bool {
    matches!(config_value(text, KEY).map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("on" | "true" | "1" | "yes"))
}

/// Called from `probe_live::configure` with the render config text.
pub fn configure(cfg_text: &str) {
    let on = parse_config(cfg_text);
    ON.store(on, Relaxed);
    if on {
        crate::log(&format!(
            "fur_capture: ON (read only): preview copy and played character, each fur item once per body model after {} ms; output {}/",
            SETTLE_MS, DIR
        ));
    }
}

fn ev(name: &str, kv: &[(&str, String)]) {
    crate::probe_live::emit_ext(name, kv);
}

/// Output file stem for an item on a body model.
pub fn stem(item: u32, model: u64) -> String {
    format!("{item:08x}-{model:016x}")
}

/// One chunk in the .bin format.
pub fn chunk_bytes(tag: &str, at: usize, data: &[u8]) -> Vec<u8> {
    let t = &tag.as_bytes()[..tag.len().min(255)];
    let mut v = Vec::with_capacity(2 + 1 + t.len() + 12 + data.len());
    v.extend_from_slice(b"FC");
    v.push(t.len() as u8);
    v.extend_from_slice(t);
    v.extend_from_slice(&(at as u64).to_le_bytes());
    v.extend_from_slice(&(data.len() as u32).to_le_bytes());
    v.extend_from_slice(data);
    v
}

/// How many bytes of a vertex block to dump: up to the largest stream offset plus a tail per vertex.
pub fn vb_extent(hdr: &[u8], n: u32) -> usize {
    let mut mx = 0x80usize;
    for s in 1..23usize {
        if s * 4 + 4 > hdr.len() || s * 4 >= 0x5C {
            break;
        }
        let v = u32::from_le_bytes(hdr[s * 4..s * 4 + 4].try_into().unwrap_or_default());
        mx = mx.max(((v >> 8) as usize) * 2);
    }
    (mx + n as usize * VB_TAIL_PER_VERT).min(VB_MAX)
}

/// Item ids worn by the subject that are fur items (`fur` sorted or not).
pub fn fur_worn(worn: &[u32], fur: &[u32]) -> Vec<u32> {
    let mut v: Vec<u32> = worn.iter().copied().filter(|i| fur.contains(i)).collect();
    v.sort_unstable();
    v.dedup();
    v
}

fn plain(v: u64) -> bool {
    (0x1_0000..0x7FFF_FFFF_0000).contains(&v) && v & 7 == 0
}

/// Reads up to `len` bytes, page by page after a failed whole read; the readable prefix (maybe empty).
fn read_upto(at: usize, len: usize) -> Vec<u8> {
    let mut v = vec![0u8; len];
    if mem::bytes(at, &mut v) {
        return v;
    }
    let mut got = 0usize;
    while got < len {
        let k = (0x1000 - ((at + got) & 0xFFF)).min(len - got);
        if !mem::bytes(at + got, &mut v[got..got + k]) {
            break;
        }
        got += k;
    }
    v.truncate(got);
    v
}

fn image_size(b: usize) -> usize {
    let pe = mem::u32(b + 0x3c).unwrap_or(0) as usize;
    mem::u32(b + pe + 0x50).unwrap_or(0) as usize
}

#[derive(Default)]
struct Counts {
    nodes: usize,
    vb: usize,
    strand: usize,
    hair_inst: usize,
    targets: usize,
}

struct Cap {
    bin: Vec<u8>,
    txt: String,
    seen: HashSet<usize>,
    blocks: HashSet<usize>,
    vmas: Option<mem::Vmas>,
    img: (usize, usize),
    n: Counts,
    over: bool,
}

impl Cap {
    fn readable(&self, a: usize) -> Option<usize> {
        match &self.vmas {
            Some(v) => v.of(a).filter(|m| m.2).map(|m| m.1),
            None => Some(a.saturating_add(NODE_BIG)),
        }
    }

    /// Dumps `len` bytes at `at` (clamped to the mapping and the budget) as a chunk; returns the bytes read.
    fn take(&mut self, tag: &str, at: usize, len: usize) -> Vec<u8> {
        let Some(hi) = self.readable(at) else {
            let _ = writeln!(self.txt, "  {tag} @{at:#x}: not mapped");
            return Vec::new();
        };
        let room = BUDGET.saturating_sub(self.bin.len());
        let len = len.min(hi.saturating_sub(at)).min(room);
        if len == 0 {
            self.over |= room == 0;
            return Vec::new();
        }
        let d = read_upto(at, len);
        let _ = writeln!(self.txt, "  {tag} @{at:#x} len {:#x}{}", d.len(), if d.len() < len { " (short read)" } else { "" });
        self.bin.extend_from_slice(&chunk_bytes(tag, at, &d));
        d
    }

    fn in_image(&self, v: usize) -> bool {
        v >= self.img.0 && v < self.img.0 + self.img.1
    }

    /// `v` as a vertex or strand block: dumped whole (bounded). True when it was one.
    fn try_block(&mut self, v: usize, tag: &str) -> bool {
        if v & 0xF != 0 || self.in_image(v) {
            return false;
        }
        if self.blocks.contains(&v) {
            return true;
        }
        let mut hdr = [0u8; ml::HDR];
        if self.readable(v).is_none() || !mem::bytes(v, &mut hdr) {
            return false;
        }
        if let Some(n) = ml::vb_count(&hdr) {
            self.blocks.insert(v);
            self.n.vb += 1;
            let _ = writeln!(self.txt, "  VB {tag} @{v:#x} verts {n} 64k-aligned {} kind(+0x6C) {}", v & 0xFFFF == 0, u32::from_le_bytes(hdr[0x6C..0x70].try_into().unwrap_or_default()));
            let ext = vb_extent(&hdr, n);
            self.take(&format!("vb:{tag}"), v, ext);
            return true;
        }
        if let Some((ps, n)) = ml::strand_layout(&hdr) {
            self.blocks.insert(v);
            self.n.strand += 1;
            let ns = u16::from_le_bytes([hdr[0x58], hdr[0x59]]);
            let _ = writeln!(self.txt, "  STRAND {tag} @{v:#x} points {n} strands {ns} points_at {ps:#x}");
            let ext = (ps as usize + n as usize * 8 + STRAND_TAIL).min(STRAND_MAX);
            self.take(&format!("strand:{tag}"), v, ext);
            return true;
        }
        false
    }

    /// Breadth-first pointer graph from `root`, `depth` hops, node chunks when `nodes`; blocks dumped wherever met.
    fn graph(&mut self, root: usize, tag: &str, depth: u32, node_len: usize, nodes: bool) {
        let mut q = VecDeque::from([(root, 0u32)]);
        let mut count = 0usize;
        while let Some((at, d)) = q.pop_front() {
            if count >= MAX_NODES || self.over {
                let _ = writeln!(self.txt, "  graph {tag}: stopped at {count} nodes{}", if self.over { " (budget)" } else { "" });
                return;
            }
            if !self.seen.insert(at) || self.try_block(at, tag) {
                continue;
            }
            count += 1;
            let buf = if nodes {
                self.n.nodes += 1;
                self.take(&format!("node:{tag}:d{d}"), at, node_len)
            } else {
                let hi = self.readable(at).unwrap_or(at);
                read_upto(at, node_len.min(hi.saturating_sub(at)))
            };
            for (i, w) in buf.chunks_exact(8).enumerate() {
                let v = u64::from_le_bytes(w.try_into().unwrap_or_default());
                if !plain(v) {
                    continue;
                }
                let v = v as usize;
                if self.in_image(v) {
                    if nodes && i < 4 {
                        let _ = writeln!(self.txt, "    @{at:#x}+{:#x} -> image+{:#x}", i * 8, v - self.img.0);
                    }
                    continue;
                }
                if self.readable(v).is_none() {
                    continue;
                }
                if self.try_block(v, tag) {
                    let _ = writeln!(self.txt, "    (from @{at:#x}+{:#x})", i * 8);
                    continue;
                }
                if d < depth && !self.seen.contains(&v) {
                    q.push_back((v, d + 1));
                }
            }
        }
    }
}

/// A hair handle to its instance (Modmee hc_inst; as hair_colour::inst).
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
    rd(ptrs + i * 8).filter(|p| *p >= 0x1_0000 && p & 7 == 0)
}

/// The element model pointers of a ped (3 LODs per element), index-tagged.
fn element_models(ped: usize) -> Option<Vec<(usize, usize, usize)>> {
    let app = rd(ped + 0x28).filter(|v| plain(*v as u64)).and_then(|h| rd(h + 0x150)).filter(|v| plain(*v as u64))?;
    let cnt = mem::u32(app + 0x28).filter(|c| (1..=64).contains(c))? as usize;
    let arr = rd(app + 0x30).filter(|v| plain(*v as u64))?;
    let mut raw = vec![0u8; cnt * 0x50];
    if !mem::bytes(arr, &mut raw) {
        return None;
    }
    let mut out = Vec::new();
    for e in 0..cnt {
        for l in 0..3 {
            let o = e * 0x50 + l * 0x18;
            let v = u64::from_le_bytes(raw[o..o + 8].try_into().ok()?);
            if plain(v) {
                out.push((e, l, v as usize));
            }
        }
    }
    Some(out)
}

struct Subject {
    who: &'static str,
    ped: usize,
    model: u64,
    mtype: Option<u8>,
    item: u32,
    slot_words: Option<[u32; 8]>,
}

/// One capture. Returns (bin, txt, counts, missing).
fn capture(b: usize, s: &Subject, baseline: Option<&HashSet<usize>>) -> (Vec<u8>, String, Counts, Vec<&'static str>) {
    let mut c = Cap {
        bin: b"VWFURCAP1\n".to_vec(),
        txt: String::new(),
        seen: HashSet::new(),
        blocks: HashSet::new(),
        vmas: mem::Vmas::read(),
        img: (b, image_size(b)),
        n: Counts::default(),
        over: false,
    };
    let mut missing: Vec<&'static str> = Vec::new();
    let _ = writeln!(
        c.txt,
        "fur_capture item {:08x} model {:016x} subject {} mtype {:?} (0 male) twin {:?} ped {:#x} image {:#x}\nworn slot words {:08x?}",
        s.item, s.model, s.who, s.mtype, cac_core::fur::twin(s.item).map(|t| format!("{t:08x}")), s.ped, b, s.slot_words
    );
    let handler = rd(s.ped + 0x28).filter(|v| plain(*v as u64));
    let app = handler.and_then(|h| rd(h + 0x150)).filter(|v| plain(*v as u64));
    let Some(app) = app else {
        missing.push("appearance");
        return (c.bin, c.txt, c.n, missing);
    };
    c.take("ped", s.ped, NODE_BIG);
    if let Some(h) = handler {
        c.take("handler", h, NODE_BIG);
    }
    let app_raw = c.take("appearance", app, 0x400);
    let u32_at = |o: usize| app_raw.get(o..o + 4).map(|x| u32::from_le_bytes(x.try_into().unwrap_or_default()));
    let u64_at = |o: usize| app_raw.get(o..o + 8).map(|x| u64::from_le_bytes(x.try_into().unwrap_or_default()));

    // pieces, strand bits, hair handle lists
    let n_pieces = u32_at(0x1C).filter(|n| *n <= 224).unwrap_or(0) as usize;
    let pieces = u64_at(0x20).filter(|v| plain(*v)).map(|v| v as usize);
    let lists = u64_at(0xE0).filter(|v| plain(*v)).map(|v| v as usize);
    let bits: Vec<u8> = app_raw.get(0x384..0x384 + 28).map(|x| x.to_vec()).unwrap_or_default();
    let mut fur_piece = None;
    let _ = writeln!(c.txt, "pieces {n_pieces} at {pieces:#x?} hair lists at {lists:#x?}");
    if let Some(p) = pieces.filter(|_| n_pieces > 0) {
        let raw = c.take("pieces", p, n_pieces * 0x110);
        for i in 0..n_pieces {
            let Some(e) = raw.get(i * 0x110..i * 0x110 + 0x20) else { break };
            let item = u32::from_le_bytes(e[0x10..0x14].try_into().unwrap_or_default());
            let place = u32::from_le_bytes(e[0x1C..0x20].try_into().unwrap_or_default());
            let strand = bits.get(i >> 3).is_some_and(|x| x >> (i & 7) & 1 == 1);
            let _ = writeln!(c.txt, "  piece {i}: item {item:08x} place {place:08x} strand_bit {strand}");
            if item == s.item && fur_piece.is_none() {
                fur_piece = Some((i, strand));
            }
        }
    } else {
        missing.push("pieces");
    }
    if fur_piece.is_none() {
        missing.push("fur_piece");
    }
    let mut handle_lists: Vec<(usize, Vec<u32>)> = Vec::new();
    if let Some(l) = lists.filter(|_| n_pieces > 0) {
        let raw = c.take("hair_lists", l, n_pieces * 0x10);
        for i in 0..n_pieces {
            let Some(e) = raw.get(i * 0x10..i * 0x10 + 0x10) else { break };
            let p = u64::from_le_bytes(e[0..8].try_into().unwrap_or_default());
            let cnt = u16::from_le_bytes([e[8], e[9]]) as usize;
            if !plain(p) || cnt == 0 || cnt > 64 {
                continue;
            }
            let hs = read_upto(p as usize, cnt * 4);
            let v: Vec<u32> = hs.chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().unwrap_or_default())).collect();
            let _ = writeln!(c.txt, "  piece {i}: {} hair handle(s) {:08x?}", v.len(), v);
            handle_lists.push((i, v));
        }
    } else {
        missing.push("hair_lists");
    }
    // the fur piece's hair instances first, then the others' (Lucia's own hair/brows: the female reference)
    handle_lists.sort_by_key(|(i, _)| if Some(*i) == fur_piece.map(|f| f.0) { 0 } else { 1 });
    let mut fur_insts = 0usize;
    for (i, hs) in &handle_lists {
        let is_fur = Some(*i) == fur_piece.map(|f| f.0);
        for (k, h) in hs.iter().enumerate() {
            let Some(inst) = hair_inst(b, *h) else {
                let _ = writeln!(c.txt, "  piece {i} handle {h:08x}: no instance");
                continue;
            };
            c.n.hair_inst += 1;
            fur_insts += usize::from(is_fur);
            let tag = format!("{}hair:p{i}:h{k}", if is_fur { "fur" } else { "" });
            let _ = writeln!(c.txt, "hair instance {tag} handle {h:08x} @{inst:#x} colour set {:08x?}", mem::u32(inst + 0x1F0));
            c.graph(inst, &tag, if is_fur { 3 } else { 2 }, NODE_BIG, true);
        }
    }
    if fur_insts == 0 {
        missing.push("fur_hair_instance");
    }

    // elements: target ones (new since the no-fur baseline) get full graphs, the others vertex/strand blocks only
    match element_models(s.ped) {
        Some(els) => {
            if let (Some(cnt), Some(arr)) = (u32_at(0x28), u64_at(0x30)) {
                c.take("elements", arr as usize, (cnt.min(64) as usize) * 0x50);
            }
            let target = |m: usize| baseline.is_none_or(|bl| !bl.contains(&m));
            let _ = writeln!(c.txt, "elements: {} model(s), baseline {}", els.len(), if baseline.is_some() { "yes" } else { "none (all targets)" });
            for &(e, l, m) in els.iter().filter(|x| target(x.2)) {
                c.n.targets += 1;
                let _ = writeln!(c.txt, "TARGET element {e} lod {l} model @{m:#x}");
                c.graph(m, &format!("el{e}:l{l}"), 3, NODE_BIG, true);
            }
            for &(e, l, m) in els.iter().filter(|x| !target(x.2)) {
                let _ = writeln!(c.txt, "element {e} lod {l} model @{m:#x} (baseline: blocks only)");
                c.graph(m, &format!("base_el{e}:l{l}"), 2, NODE_BIG, false);
            }
            if c.n.targets == 0 {
                missing.push("target_element");
            }
        }
        None => missing.push("elements"),
    }

    // skeleton (the body the strands must follow)
    match skeleton(b, s.ped, c.img) {
        Some((obj, data)) => {
            let _ = writeln!(c.txt, "skeleton obj @{obj:#x} data @{data:#x?}");
            c.take("skel_obj", obj, NODE_BIG);
            if let Some(d) = data {
                c.graph(d, "skel_data", 1, 0x1000, true);
            }
        }
        None => missing.push("skeleton"),
    }
    if c.n.strand == 0 {
        missing.push("strand_block");
    }
    if c.over {
        missing.push("budget_reached");
    }
    let _ = writeln!(
        c.txt,
        "summary: nodes {} vb {} strand {} hair_inst {} (fur {fur_insts}) targets {} bytes {} missing {:?}",
        c.n.nodes, c.n.vb, c.n.strand, c.n.hair_inst, c.n.targets, c.bin.len(), missing
    );
    (c.bin, c.txt, c.n, missing)
}

/// The skeleton object and its data pointer (obj +0x18) of a ped (Modmee st_open; guarded getter call).
fn skeleton(b: usize, ped: usize, img: (usize, usize)) -> Option<(usize, Option<usize>)> {
    let in_image = |a: usize| img.1 > 0 && a >= img.0 && a < img.0 + img.1;
    let vt = rd(ped).filter(|v| in_image(*v))?;
    let getter = rd(vt + 0xA8).filter(|v| in_image(*v))?;
    let _ = b;
    // SAFETY: a getter of the entity's own vtable (inside the title image), one pointer argument; guarded (face_sculpt).
    let f: extern "win64" fn(usize) -> usize = unsafe { std::mem::transmute(getter) };
    let obj = crate::guard::guarded(|| f(ped)).ok().filter(|o| *o >= 0x1_0000 && o & 7 == 0)?;
    mem::u64(obj)?; // readable
    Some((obj, rd(obj + 0x18).filter(|v| plain(*v as u64))))
}

#[derive(Default)]
struct St {
    next: u64,
    done: HashSet<(u32, u64)>,
    first_seen: HashMap<(usize, u32), u64>,
    waited: HashSet<(u32, u64)>,
    baseline: HashMap<usize, HashSet<usize>>,
    busy: bool,
}

static ST: Mutex<Option<St>> = Mutex::new(None);

pub fn tick() {
    if !ON.load(Relaxed) {
        return;
    }
    let Some(fur) = crate::probe_logic::FUR_ITEMS.get() else { return };
    let Ok(mut g) = ST.try_lock() else { return };
    let st = g.get_or_insert_with(St::default);
    let now = now_ms();
    if now < st.next || st.busy {
        return;
    }
    st.next = now + TICK_MS;
    let b = base();
    if b == 0 {
        return;
    }
    let copy = crate::target::status().copy;
    let player = rd(b + RVA_PLAYER_PED).unwrap_or(0);
    let mut subjects: Vec<(&'static str, usize)> = Vec::new();
    if copy != 0 && crate::preview_copy::WANT.load(Relaxed) {
        subjects.push(("copy", copy));
    }
    if player != 0 && player != copy {
        subjects.push(("player", player));
    }
    st.first_seen.retain(|(p, _), _| subjects.iter().any(|s| s.1 == *p));
    st.baseline.retain(|p, _| subjects.iter().any(|s| s.1 == *p));
    for (who, ped) in subjects {
        let r = read_ped(&ProcMem, b, ped);
        let Some(meta) = r.meta else { continue };
        let Ok((worn, _)) = read_worn(&ProcMem, meta) else { continue };
        let items: Vec<u32> = worn.iter().map(|w| w.item).collect();
        let furs = fur_worn(&items, fur);
        let model = r.model_key.unwrap_or(0);
        if furs.is_empty() {
            if let Some(els) = element_models(ped) {
                st.baseline.insert(ped, els.into_iter().map(|x| x.2).collect());
            }
            st.first_seen.retain(|(p, _), _| *p != ped);
            continue;
        }
        st.first_seen.retain(|(p, i), _| *p != ped || furs.contains(i));
        for item in furs {
            if st.done.contains(&(item, model)) {
                continue;
            }
            let t0 = *st.first_seen.entry((ped, item)).or_insert(now);
            if now.saturating_sub(t0) < SETTLE_MS {
                continue;
            }
            let s = Subject {
                who,
                ped,
                model,
                mtype: r.mtype,
                item,
                slot_words: worn.iter().find(|w| w.item == item).map(|w| w.words),
            };
            // only fur items new since the baseline make the baseline meaningful: with several fur items on, elements
            // of the others count as targets too (said in the summary).
            let (bin, txt, n, missing) = capture(b, &s, st.baseline.get(&ped));
            if n.strand == 0 && now.saturating_sub(t0) < STRAND_WAIT_MS {
                if st.waited.insert((item, model)) {
                    ev("fur_capture_wait", &[("item", format!("{item:08x}")), ("model", format!("{model:016x}")), ("who", who.into()), ("why", "no strand block yet".into())]);
                }
                continue;
            }
            st.done.insert((item, model));
            let name = stem(item, model);
            ev(
                "fur_capture",
                &[
                    ("item", format!("{item:08x}")),
                    ("model", format!("{model:016x}")),
                    ("who", who.into()),
                    ("mtype", format!("{:?}", r.mtype)),
                    ("hair_inst", n.hair_inst.to_string()),
                    ("strand", n.strand.to_string()),
                    ("vb", n.vb.to_string()),
                    ("nodes", n.nodes.to_string()),
                    ("targets", n.targets.to_string()),
                    ("bytes", bin.len().to_string()),
                    ("missing", if missing.is_empty() { "none".into() } else { missing.join(",") }),
                    ("file", format!("{DIR}/{name}.bin")),
                ],
            );
            write_out(name, bin, txt);
            return; // one capture per tick: the script thread is not held for several
        }
    }
}

fn write_out(name: String, bin: Vec<u8>, txt: String) {
    let Some(dir) = crate::beside(DIR) else {
        ev("fur_capture_write_failed", &[("file", name), ("why", "no data dir".into())]);
        return;
    };
    let spawned = std::thread::Builder::new().name("fur_capture_write".into()).spawn(move || {
        let r = std::fs::create_dir_all(&dir)
            .and_then(|_| std::fs::write(dir.join(format!("{name}.bin")), &bin))
            .and_then(|_| std::fs::write(dir.join(format!("{name}.txt")), txt.as_bytes()));
        match r {
            Ok(()) => crate::log(&format!("fur_capture: wrote {DIR}/{name}.bin ({} bytes) + .txt", bin.len())),
            Err(e) => ev("fur_capture_write_failed", &[("file", name), ("why", e.to_string())]),
        }
    });
    if spawned.is_err() {
        crate::log("fur_capture: writer thread not started");
    }
}

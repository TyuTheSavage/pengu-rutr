//! Live recolour test (findings/CO-live-recolor.md section 5; owner approval 12-10 for ONE test). Off unless
//! `recolor_test = on` in villain-wear-render.txt. Pure logic and its tests: dll/probe-pure/src/recolor_logic.rs.
//!
//! Runs on its own thread, every 250 ms, and only while the preview copy (`preview_copy::COPY_PED`, menu open) wears
//! `recolor_item` and the player does NOT (else `recolor_refused why=player_wears_it`, nothing read or written).
//! Step 1 (read-only): signature scan of committed private/mapped memory for the item's swatch slot (first 16 bytes of
//! the data.rpf PSIN slot), field-by-field compare of the live slot and record with the file copy, page protection, and
//! a bounded dump of the copy's worn-slot blocks and appearance entries, searched for the slot/record address and the
//! colour (bytes, /255 floats, linear floats). Step 2: ONE aligned 4-byte write of `recolor_rgba` (only if the fields
//! matched and the page is already read-write: never VirtualProtect), read back after 3 s and at each re-dress of the
//! item, restored when the menu closes, the copy goes, the item comes off, the player puts it on, on unload, or on any
//! fault. Reads: ReadProcessMemory (`mem`), never a fault. The write: `guard::guarded` volatile store.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::*};
use std::time::{Duration, Instant};



use crate::live::ProcMem;
use crate::probe_logic::{hex32, hex64, plausible, read_ped, read_player, read_worn, Mem};
use crate::recolor_logic::*;
use crate::{guard, mem};

const TICK_MS: u64 = 250;
const CHUNK: usize = 4 << 20;
const MAX_SCAN_BYTES: u64 = 64 << 30;
const MAX_SIG_HITS: usize = 16;
const MAX_HIT_LINES: usize = 64;
const APP_ENTRIES: usize = 64;
const APP_ENTRY: usize = 0x110;

/// The write in place (for the unload path): address, original and written bytes.
static W_LIVE: AtomicBool = AtomicBool::new(false);
static W_ADDR: AtomicUsize = AtomicUsize::new(0);
static W_ORIG: AtomicU32 = AtomicU32::new(0);
static W_NEW: AtomicU32 = AtomicU32::new(0);

fn ev(name: &str, kv: &[(&str, String)]) {
    if crate::probe_live::log_running() {
        crate::probe_live::emit_ext(name, kv);
    } else {
        let t: Vec<String> = kv.iter().map(|(k, v)| format!("{k}={v}")).collect();
        crate::log(&format!("{name} {}", t.join(" ")));
    }
}

/// Called from `probe_live::configure` with the render config text. `recolor_test` off: returns at once.
pub fn configure(base: usize, cfg_text: &str) {
    let (cfg, warnings) = RecolorConfig::parse(cfg_text);
    if !cfg.on {
        return;
    }
    for w in &warnings {
        crate::log(&format!("recolor_test: {w}"));
    }
    crate::log(&format!(
        "recolor_test: ON (findings/CO s5): item {:08x} layer {} rgba {} file copy {}; runs only on the preview copy",
        cfg.item,
        cfg.layer.name(),
        hex(&cfg.rgba),
        cfg.file_src
    ));
    let spawned = std::thread::Builder::new().name("villain-wear-recolor".into()).spawn(move || {
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(base, cfg))).is_err() {
            restore("panic");
        }
    });
    if spawned.is_err() {
        crate::log("recolor_test: thread NOT started; nothing will run");
    }
}

struct Located {
    slot: usize,
    record: Option<usize>,
    target: usize,
    orig: [u8; 4],
}

struct Ctx {
    base: usize,
    cfg: RecolorConfig,
    loc: Option<Located>,
}

fn run(base: usize, cfg: RecolorConfig) {
    // let the probe log writer start first
    std::thread::sleep(Duration::from_secs(2));
    ev(
        "recolor_config",
        &[
            ("item", hex32(cfg.item)),
            ("layer", cfg.layer.name()),
            ("rgba", hex(&cfg.rgba)),
            ("file_copy", cfg.file_src.into()),
            ("slot_off", cfg.file.as_ref().map_or("-".into(), |f| hex32(f.slot_off))),
        ],
    );
    let mut ctx = Ctx { base, cfg, loc: None };
    let mut m = Machine::default();
    let start = Instant::now();
    loop {
        std::thread::sleep(Duration::from_millis(TICK_MS));
        let s = seen(&ctx, start);
        let mut acts = m.step(&s);
        while !acts.is_empty() {
            let mut next = Vec::new();
            for a in acts {
                next.extend(handle(a, &mut m, &mut ctx, &s));
            }
            acts = next;
        }
        if m.done() && !W_LIVE.load(Acquire) {
            ev("recolor_done", &[("writes", m.writes.to_string())]);
            return;
        }
    }
}

fn seen(ctx: &Ctx, start: Instant) -> Seen {
    let item = ctx.cfg.item;
    let copy = crate::target::status().copy;
    let pr = read_player(&ProcMem, ctx.base);
    let player_wears = (pr.ped != 0)
        .then_some(())
        .and(pr.meta)
        .and_then(|m| read_worn(&ProcMem, m).ok())
        .map(|(w, _)| w.iter().any(|x| x.item == item));
    let (mut copy_wears, mut dress) = (None, None);
    if copy != 0 {
        if let Some(meta) = read_ped(&ProcMem, ctx.base, copy).meta {
            match worn_slot_of(&ProcMem, meta, item) {
                Ok(Some((at, b))) => {
                    copy_wears = Some(true);
                    dress = Some(dress_sig(at, &b));
                }
                Ok(None) => copy_wears = Some(false),
                Err(_) => {}
            }
        }
    }
    Seen {
        now_ms: start.elapsed().as_millis() as u64,
        menu_open: crate::preview_copy::WANT.load(Relaxed),
        copy,
        copy_is_player: copy != 0 && copy == pr.ped,
        copy_wears,
        player_wears,
        dress,
        unloading: crate::stopping(),
    }
}

fn handle(a: Act, m: &mut Machine, ctx: &mut Ctx, s: &Seen) -> Vec<Act> {
    let item = hex32(ctx.cfg.item);
    match a {
        Act::Refuse(why) => ev("recolor_refused", &[("why", why.into()), ("item", item)]),
        Act::Wait(why) => ev("recolor_wait", &[("why", why.into()), ("item", item)]),
        Act::Locate => {
            let allowed = locate(ctx, s);
            m.located(allowed);
        }
        Act::Write => {
            let ok = write(ctx);
            return m.wrote(ok, s);
        }
        Act::After => observe(ctx, s, "recolor_after"),
        Act::Redressed => observe(ctx, s, "recolor_redress"),
        Act::Restore(why) => restore(why),
    }
    Vec::new()
}

// ------------------------------------------------------------------------------------------------ step 1

fn scan(sig: &[u8; 16]) -> (Vec<usize>, u32, u64, u32, u64) {
    let t0 = Instant::now();
    let mut hits = Vec::new();
    let (mut regions, mut bytes, mut failed) = (0u32, 0u64, 0u32);
    let mut hay = vec![0u8; CHUNK];
    let buf_lo = hay.as_ptr() as usize;
    let buf_hi = buf_lo + CHUNK;
    let local = 0u8;
    let stack = mem::vma_of(&local as *const u8 as usize).map_or((0, 0), |(lo, hi, _, _)| (lo, hi));
    'outer: for (rbase, next) in mem::vmas(false) {
        let mine = (rbase == stack.0 && next == stack.1) || (buf_lo >= rbase && buf_hi <= next);
        if mine {
            continue;
        }
        regions += 1;
        let mut pos = rbase;
        while pos + 16 <= next {
            if crate::stopping() || bytes >= MAX_SCAN_BYTES {
                break 'outer;
            }
            let len = CHUNK.min(next - pos);
            if mem::bytes(pos, &mut hay[..len]) {
                scan_chunk(&hay[..len], pos, sig, &mut hits, MAX_SIG_HITS);
            } else {
                failed += 1;
            }
            bytes += len as u64;
            if len < CHUNK || pos + len >= next {
                break;
            }
            pos += len - 8;
            if bytes % (256 << 20) < CHUNK as u64 {
                std::thread::yield_now();
            }
        }
    }
    hits.sort_unstable();
    hits.dedup();
    (hits, regions, bytes, failed, t0.elapsed().as_millis() as u64)
}

fn fields_ev(part: &str, f: &[Field]) {
    for x in f {
        ev("recolor_field", &[("part", part.into()), ("name", x.name.into()), ("match", if x.ok { "yes" } else { "no" }.into()), ("live", x.live.clone()), ("file", x.file.clone())]);
    }
}

fn page_ev(what: &str, at: usize) -> bool {
    let w = mem::is_writable(at, 4);
    ev("recolor_page", &[("what", what.into()), ("at", hex64(at as u64)), ("writable", if w { "yes" } else { "no" }.into())]);
    w
}

/// Step 1. True = the write may happen (all checks passed).
fn locate(ctx: &mut Ctx, s: &Seen) -> bool {
    let item = hex32(ctx.cfg.item);
    let Some(file) = ctx.cfg.file.clone() else {
        ev("recolor_found", &[("item", item), ("result", "no_file_copy".into()), ("why", "item_has_no_swatch_slot_in_data_rpf_psin".into())]);
        perped_dump(ctx, s.copy, &[], "locate");
        ev("recolor_refused", &[("why", "no_file_copy".into()), ("write", "none".into())]);
        return false;
    };
    let sig = file.signature();
    let (hits, regions, bytes, failed, ms) = scan(&sig);
    ev("recolor_scan", &[("regions", regions.to_string()), ("mib", (bytes >> 20).to_string()), ("failed_chunks", failed.to_string()), ("ms", ms.to_string()), ("hits", hits.len().to_string())]);
    let file_slot = file.slot();
    let mut needles = Vec::new();
    colour_needles("rgba", "rgb_f32", "rgb_lin", [file_slot[8], file_slot[9], file_slot[10], file_slot[11]], &mut needles);
    if hits.len() != 1 {
        let addrs: Vec<String> = hits.iter().map(|a| hex64(*a as u64)).collect();
        ev("recolor_found", &[("item", item), ("result", format!("hits_{}", hits.len())), ("addrs", if addrs.is_empty() { "-".into() } else { addrs.join(",") })]);
        perped_dump(ctx, s.copy, &needles, "locate");
        ev("recolor_refused", &[("why", if hits.is_empty() { "slot_not_found" } else { "slot_not_unique" }.into()), ("write", "none".into())]);
        return false;
    }
    let slot = hits[0];
    let mut live = [0u8; SLOT_LEN];
    if !mem::bytes(slot, &mut live) {
        ev("recolor_refused", &[("why", "slot_unreadable".into()), ("write", "none".into())]);
        return false;
    }
    let psin = slot.wrapping_sub(file.slot_off as usize);
    let header = mem::u32(psin).map_or("unreadable".to_string(), |h| if h.to_le_bytes() == *b"PSIN" { "PSIN".into() } else { hex32(h) });
    let sf = check_slot(&live, &file);
    let rec_at = record_addr(slot, u64_at(&live, 0x18), &file);
    ev(
        "recolor_found",
        &[
            ("item", item),
            ("result", "one".into()),
            ("addr", hex64(slot as u64)),
            ("psin_base", hex64(psin as u64)),
            ("psin_header", header),
            ("slot_match", if sf.iter().all(|x| x.ok) { "all" } else { "partial" }.into()),
            ("record", rec_at.map_or("-".into(), |(a, _)| hex64(a as u64))),
            ("ptr_form", rec_at.map_or("-", |(_, f)| f).into()),
        ],
    );
    fields_ev("slot", &sf);
    let mut rf = None;
    if let (Some((ra, _)), Some(frec)) = (rec_at, file.record()) {
        let mut lrec = [0u8; REC_SIZE];
        if mem::bytes(ra, &mut lrec) {
            let f = check_record(&lrec, &frec);
            fields_ev("record", &f);
            rf = Some(f);
        } else {
            ev("recolor_field", &[("part", "record".into()), ("name", "all".into()), ("match", "unreadable".into())]);
        }
    }
    let (in_rec, off) = ctx.cfg.layer.target();
    let target = if in_rec { rec_at.filter(|_| rf.is_some()).map(|(a, _)| a + off) } else { Some(slot + off) };
    let mut needles = vec![Needle::Ptr("slot_ptr", slot as u64)];
    if let Some((ra, _)) = rec_at {
        needles.push(Needle::Ptr("record_ptr", ra as u64));
    }
    let orig = target.and_then(mem::u32).map(u32::to_le_bytes);
    colour_needles("rgba", "rgb_f32", "rgb_lin", orig.unwrap_or([live[8], live[9], live[10], live[11]]), &mut needles);
    perped_dump(ctx, s.copy, &needles, "locate");
    if let Err(why) = write_allowed(ctx.cfg.layer, &sf, rf.as_deref()) {
        ev("recolor_refused", &[("why", why.into()), ("write", "none".into())]);
        return false;
    }
    let (Some(target), Some(orig)) = (target, orig) else {
        ev("recolor_refused", &[("why", "target_unreadable".into()), ("write", "none".into())]);
        return false;
    };
    if target % 4 != 0 {
        ev("recolor_refused", &[("why", "target_unaligned".into()), ("at", hex64(target as u64))]);
        return false;
    }
    if !page_ev("target", target) {
        ev("recolor_refused", &[("why", "page_not_writable".into()), ("write", "none".into())]);
        return false;
    }
    ctx.loc = Some(Located { slot, record: rec_at.map(|(a, _)| a), target, orig });
    true
}

/// The copy's worn slot of the item and its per-ped blocks (bounded), searched for `needles`. Read-only.
fn perped_dump(ctx: &Ctx, copy: usize, needles: &[Needle], tag: &str) {
    let mut lines = 0usize;
    let mut blocks = 0u32;
    let search = |name: String, at: usize, b: &[u8], lines: &mut usize| {
        for (off, what) in find_needles(b, needles, MAX_HIT_LINES) {
            if *lines >= MAX_HIT_LINES {
                return;
            }
            *lines += 1;
            ev("recolor_perped", &[("tag", tag.into()), ("block", name.clone()), ("off", format!("{off:#x}")), ("what", what.into()), ("at", hex64((at + off) as u64))]);
        }
    };
    let r = read_ped(&ProcMem, ctx.base, copy);
    let Some(meta) = r.meta else {
        ev("recolor_perped_done", &[("tag", tag.into()), ("result", "copy_unreadable".into())]);
        return;
    };
    match worn_slot_of(&ProcMem, meta, ctx.cfg.item) {
        Ok(Some((slot, b))) => {
            ev("recolor_perped_slot", &[("tag", tag.into()), ("slot", hex64(slot as u64)), ("bytes", hex(&b))]);
            search("worn_slot".into(), slot, &b, &mut lines);
            blocks += 1;
            for (name, off, len) in [("slot+08", 0x08usize, 0x40usize), ("slot+18", 0x18, 0x40), ("slot+20", 0x20, 0x48)] {
                let Some(p) = plausible(u64_at(&b, off)) else { continue };
                let mut blk = vec![0u8; len];
                if mem::bytes(p, &mut blk) {
                    blocks += 1;
                    ev("recolor_perped_block", &[("tag", tag.into()), ("block", name.into()), ("at", hex64(p as u64)), ("bytes", hex(&blk))]);
                    search(name.into(), p, &blk, &mut lines);
                }
            }
        }
        Ok(None) => ev("recolor_perped_slot", &[("tag", tag.into()), ("slot", "not_worn".into())]),
        Err(e) => ev("recolor_perped_slot", &[("tag", tag.into()), ("slot", e.into())]),
    }
    // appearance: ped +0x28 (draw handler) -> +0x150; entries of 0x110 from +0x20 (CO s1, 0x27BE7F0)
    let app = r.draw.and_then(plausible).and_then(|h| ProcMem.u64(h + 0x150)).and_then(plausible);
    match app {
        Some(app) => {
            let start = app + 0x20;
            let mut n = APP_ENTRIES;
            let mut all = vec![0u8; n * APP_ENTRY];
            while n > 0 && !mem::bytes(start, &mut all[..n * APP_ENTRY]) {
                n /= 2;
            }
            ev("recolor_perped_app", &[("tag", tag.into()), ("appearance", hex64(app as u64)), ("entries_read", n.to_string())]);
            if n > 0 {
                blocks += 1;
                for (off, what) in find_needles(&all[..n * APP_ENTRY], needles, MAX_HIT_LINES) {
                    if lines >= MAX_HIT_LINES {
                        break;
                    }
                    lines += 1;
                    ev("recolor_perped", &[("tag", tag.into()), ("block", format!("app[{}]", off / APP_ENTRY)), ("off", format!("{:#x}", off % APP_ENTRY)), ("what", what.into()), ("at", hex64((start + off) as u64))]);
                }
                for i in 0..n {
                    let e = &all[i * APP_ENTRY..(i + 1) * APP_ENTRY];
                    for (name, o) in [("shader", 0x08usize), ("params", 0xA8usize)] {
                        let Some(p) = plausible(u64_at(e, o)) else { continue };
                        let mut blk = [0u8; 0x200];
                        if mem::bytes(p, &mut blk) {
                            blocks += 1;
                            search(format!("app[{i}].{name}"), p, &blk, &mut lines);
                        }
                    }
                }
            }
        }
        None => ev("recolor_perped_app", &[("tag", tag.into()), ("appearance", "unreadable".into())]),
    }
    ev("recolor_perped_done", &[("tag", tag.into()), ("blocks", blocks.to_string()), ("hits", lines.to_string()), ("capped", if lines >= MAX_HIT_LINES { "yes" } else { "no" }.into())]);
}

// ------------------------------------------------------------------------------------------------ step 2

/// The one write. True = written and read back as written.
fn write(ctx: &Ctx) -> bool {
    let Some(l) = ctx.loc.as_ref() else { return false };
    let new = ctx.cfg.rgba;
    if mem::u32(l.target).map(u32::to_le_bytes) != Some(l.orig) {
        ev("recolor_refused", &[("why", "target_changed_since_locate".into()), ("write", "none".into())]);
        return false;
    }
    W_ADDR.store(l.target, Release);
    W_ORIG.store(u32::from_le_bytes(l.orig), Release);
    W_NEW.store(u32::from_le_bytes(new), Release);
    W_LIVE.store(true, Release);
    let at = l.target;
    let v = u32::from_le_bytes(new);
    // SAFETY: a 4-aligned address on a committed read-write page (checked in `locate`); a fault comes back as Err.
    let r = guard::guarded(|| unsafe { std::ptr::write_volatile(at as *mut u32, v) });
    let back = mem::u32(at).map(u32::to_le_bytes);
    match r {
        Ok(()) => {
            let ok = back == Some(new);
            ev(
                "recolor_write",
                &[
                    ("addr", hex64(at as u64)),
                    ("layer", ctx.cfg.layer.name()),
                    ("old", hex(&l.orig)),
                    ("new", hex(&new)),
                    ("readback", back.map_or("unreadable".into(), |b| hex(&b))),
                    ("ok", if ok { "yes" } else { "no" }.into()),
                    ("slot", hex64(l.slot as u64)),
                    ("record", l.record.map_or("-".into(), |a| hex64(a as u64))),
                ],
            );
            ok
        }
        Err(f) => {
            ev("recolor_fault", &[("step", "write".into()), ("code", hex32(f.code)), ("at", hex64(f.address as u64)), ("data", hex64(f.data as u64))]);
            false
        }
    }
}

fn observe(ctx: &Ctx, s: &Seen, name: &str) {
    let Some(l) = ctx.loc.as_ref() else { return };
    let now = mem::u32(l.target).map(u32::to_le_bytes);
    let slot = read_ped(&ProcMem, ctx.base, s.copy).meta.and_then(|m| worn_slot_of(&ProcMem, m, ctx.cfg.item).ok().flatten());
    ev(
        name,
        &[
            ("copy_wears", if s.copy_wears == Some(true) { "yes" } else { "no" }.into()),
            ("worn_slot", slot.as_ref().map_or("-".into(), |(a, _)| hex64(*a as u64))),
            ("worn_bytes", slot.as_ref().map_or("-".into(), |(_, b)| hex(b))),
            ("target_now", now.map_or("unreadable".into(), |b| hex(&b))),
            ("written", if now == Some(ctx.cfg.rgba) { "still" } else { "gone" }.into()),
        ],
    );
    let mut needles = vec![Needle::Ptr("slot_ptr", l.slot as u64)];
    if let Some(r) = l.record {
        needles.push(Needle::Ptr("record_ptr", r as u64));
    }
    colour_needles("new_rgba", "new_f32", "new_lin", ctx.cfg.rgba, &mut needles);
    colour_needles("rgba", "rgb_f32", "rgb_lin", l.orig, &mut needles);
    perped_dump(ctx, s.copy, &needles, if name == "recolor_after" { "after" } else { "redress" });
}

/// Puts the original bytes back if our write is still what is there; logs `recolor_restore`.
fn restore(why: &str) {
    if !W_LIVE.load(Acquire) {
        ev("recolor_restore", &[("why", why.into()), ("result", "nothing_written".into())]);
        return;
    }
    let at = W_ADDR.load(Acquire);
    let (orig, new) = (W_ORIG.load(Acquire), W_NEW.load(Acquire));
    let cur = mem::u32(at);
    let result = if cur == Some(new) {
        // SAFETY: the address we wrote before (4-aligned, read-write); a fault comes back as Err.
        match guard::guarded(|| unsafe { std::ptr::write_volatile(at as *mut u32, orig) }) {
            Ok(()) if mem::u32(at) == Some(orig) => "restored",
            Ok(()) => "readback_differs",
            Err(f) => {
                ev("recolor_fault", &[("step", "restore".into()), ("code", hex32(f.code)), ("at", hex64(f.address as u64))]);
                "fault"
            }
        }
    } else if cur == Some(orig) {
        "already_original"
    } else {
        "changed_by_game_not_written"
    };
    W_LIVE.store(false, Release);
    ev(
        "recolor_restore",
        &[
            ("why", why.into()),
            ("result", result.into()),
            ("addr", hex64(at as u64)),
            ("orig", hex(&orig.to_le_bytes())),
            ("found", cur.map_or("unreadable".into(), |c| hex(&c.to_le_bytes()))),
        ],
    );
}

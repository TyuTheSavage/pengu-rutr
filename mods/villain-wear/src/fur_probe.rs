//! Fur discovery probe (findings/DD-fur-materials.md section 6). Off unless `recolor_fur = on` in
//! villain-wear-render.txt. Pure logic and its tests: dll/src/fur_probe_logic.rs.
//!
//! Own thread, every 250 ms, only while the preview copy (menu open) wears `recolor_item` (or, r18h, one of
//! `recolor_fur_items`: each listed item is tested once, whichever the copy wears first; an item without tints is
//! read-only, its colour check = `recolor_fur_expect` lines from the palette table) and the player does NOT.
//! A whole tint (`item:390600/e9e800`) replaces the three rows in one aligned store; byte 3 is kept, `before` / `after`
//! are logged at the write and at the restore.
//! 1. Read-only: one appearance snapshot of the copy before the item is on it, then with the item on: the item's
//!    in-memory metaped record (def + 0x50) compared with the file values, the appearance entries that changed (their
//!    param lists: id, 12-byte value, colour-like floats), searched for the file's material colours.
//! 2. Only for a zone-tinted item whose record matched and whose page is already read-write (never VirtualProtect):
//!    for each candidate zone, ONE aligned 4-byte store of the tint with that zone's palette index replaced, held
//!    `recolor_fur_hold_ms`, then the original put back; logged `recolor_fur_*`. Restored at once when the menu closes,
//!    the copy goes, the player puts the item on, on unload or on a fault. Reads: ReadProcessMemory (`mem`).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::*};
use std::time::{Duration, Instant};



use crate::fur_probe_logic::*;
use crate::live::ProcMem;
use crate::probe_logic::{hex32, hex64, plausible, read_ped, read_player, read_worn, Mem};
use crate::recolor_logic::{colour_needles, dress_sig, find_needles, hex, u64_at, worn_slot_of, Needle};
use crate::{guard, mem};

const TICK_MS: u64 = 250;
const MAX_ENTRY_LOGS: usize = 8;
const MAX_PARAM_LINES: usize = 96;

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

/// Called from `probe_live::configure` with the render config text. `recolor_fur` off: returns at once.
pub fn configure(base: usize, cfg_text: &str) {
    let (cfg, warnings) = FurConfig::parse(cfg_text);
    if !cfg.on {
        return;
    }
    for w in &warnings {
        crate::log(&format!("recolor_fur: {w}"));
    }
    let list: Vec<String> = cfg.items.iter().map(|p| format!("{:08x}{}", p.item, if p.tints.is_empty() { String::new() } else { format!(":{}", p.tints.iter().map(|t| hex(t)).collect::<Vec<_>>().join("/")) })).collect();
    crate::log(&format!("recolor_fur: ON (findings/DD s6, DX): items {} zones {:?} indices {:02x?} hold {} ms; preview copy only", list.join(","), cfg.zones, cfg.indices, cfg.hold_ms));
    let spawned = std::thread::Builder::new().name("villain-wear-fur".into()).spawn(move || {
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(base, cfg))).is_err() {
            restore("panic");
        }
    });
    if spawned.is_err() {
        crate::log("recolor_fur: thread NOT started; nothing will run");
    }
}

struct Ctx {
    base: usize,
    item: u32,
    /// The item has candidates (else read-only: record, dumps, colour check).
    has_plan: bool,
    row: Option<&'static FileRow>,
    off: Option<Vec<EntrySnap>>,
    /// The record's tint address (def + 0x50 + 0x20) and the tint read at locate.
    tint_at: usize,
    tint: [u8; 4],
}

/// One item of the run (r18h: several items, each tested once while the copy wears it).
struct Item {
    plan: Vec<FurStep>,
    m: FurMachine,
    ctx: Ctx,
}

fn run(base: usize, cfg: FurConfig) {
    std::thread::sleep(Duration::from_secs(2));
    let pal = crate::characters::fur_palettes();
    let mut items: Vec<Item> = cfg
        .items
        .iter()
        .map(|p| {
            let row = file_row(p.item);
            let plan = cfg.plan(p);
            ev(
                "recolor_fur_config",
                &[
                    ("item", hex32(p.item)),
                    ("plan", if plan.is_empty() { "read_only".into() } else { plan.iter().map(|s| format!("{s:?}")).collect::<Vec<_>>().join(";") }),
                    ("hold_ms", cfg.hold_ms.to_string()),
                    ("file_kind", row.map_or("-".into(), |r| hex32(r.kind))),
                    ("file_tint", row.map_or("-".into(), |r| hex(&r.tint))),
                    ("file_mat", row.map_or("-".into(), |r| hex32(r.mat))),
                ],
            );
            if let Some(r) = row {
                expect(&pal, r.kind, r.tint, p.item, "file");
            }
            Item { m: FurMachine::new(plan.iter().map(|s| s.label()).collect(), cfg.hold_ms), ctx: Ctx { base, item: p.item, has_plan: !plan.is_empty(), row, off: None, tint_at: 0, tint: [0; 4] }, plan }
        })
        .collect();
    let mut shared_off: Option<Vec<EntrySnap>> = None;
    let start = Instant::now();
    loop {
        std::thread::sleep(Duration::from_millis(TICK_MS));
        if items.iter().all(|i| i.m.done()) && !W_LIVE.load(Acquire) {
            ev("recolor_fur_done", &[("items", items.len().to_string()), ("writes", items.iter().map(|i| i.m.writes).sum::<u32>().to_string())]);
            return;
        }
        let seen_all: Vec<Option<FurSeen>> = items.iter().map(|i| (!i.m.done()).then(|| seen(&i.ctx, start))).collect();
        // the item mid-run, else the first one the copy wears now, else the first not done (its waits and refusals)
        let k = items
            .iter()
            .position(|i| !matches!(i.m.phase, FurPhase::Waiting | FurPhase::Done))
            .or_else(|| (0..items.len()).find(|&j| seen_all[j].is_some_and(|s| s.copy_wears == Some(true))))
            .or_else(|| (0..items.len()).find(|&j| seen_all[j].is_some()));
        let Some(k) = k else { continue };
        let Some(s) = seen_all[k] else { continue };
        let none_worn = seen_all.iter().all(|x| x.is_none_or(|s| s.copy_wears != Some(true)));
        let it = &mut items[k];
        for a in it.m.step(&s) {
            match a {
                FurAct::Refuse(why) => ev("recolor_fur_refused", &[("item", hex32(it.ctx.item)), ("why", why.into())]),
                FurAct::Wait(why) => ev("recolor_fur_wait", &[("item", hex32(it.ctx.item)), ("why", why.into())]),
                FurAct::SnapOff => {
                    // one "off" snapshot for the run, taken while the copy wears none of the listed items
                    if shared_off.is_none() && none_worn {
                        shared_off = snapshot(&it.ctx, s.copy).map(|(_, v)| v);
                        ev("recolor_fur_snap", &[("what", "off".into()), ("entries", shared_off.as_ref().map_or("unreadable".into(), |v| v.len().to_string()))]);
                    }
                }
                FurAct::Locate => {
                    if it.ctx.off.is_none() {
                        it.ctx.off = shared_off.clone();
                    }
                    let ok = locate(&mut it.ctx, &s, &pal);
                    it.m.located(ok);
                }
                FurAct::Write(_) => {
                    let step = match it.m.phase {
                        FurPhase::Ready { next } => it.plan.get(next).copied(),
                        _ => None,
                    };
                    let ok = step.is_some_and(|st| write(&it.ctx, st, &pal));
                    it.m.wrote(ok, &s);
                }
                FurAct::Redressed(z) => {
                    ev("recolor_fur_redress", &[("item", hex32(it.ctx.item)), ("zone", z.to_string()), ("copy_wears", if s.copy_wears == Some(true) { "yes" } else { "no" }.into()), ("kind_now", mem::u32(it.ctx.tint_at.saturating_sub(TINT_OFF) + 0x1c).map_or("unreadable".into(), hex32)), ("tint_now", mem::u32(it.ctx.tint_at).map_or("unreadable".into(), |v| hex(&v.to_le_bytes())))]);
                    if s.copy_wears == Some(true) {
                        dump_entries(&it.ctx, s.copy, "redress");
                    }
                }
                FurAct::Restore(why) => restore(why),
            }
        }
        if it.m.done() {
            ev("recolor_fur_item_done", &[("item", hex32(it.ctx.item)), ("writes", it.m.writes.to_string())]);
        }
    }
}

/// What the palette table says a tint shows (the owner compares it with the copy): one line per zone that is on.
fn expect(pal: &cac_core::fur_palette::PaletteTable, palette: u32, tint: [u8; 4], item: u32, tag: &str) {
    let p = pal.by_hash(palette);
    for z in 0..3usize {
        if tint[z] == 0xff {
            continue;
        }
        let sw = p.and_then(|p| p.rows.iter().find(|r| r.row == tint[z]));
        ev(
            "recolor_fur_expect",
            &[
                ("item", hex32(item)),
                ("tag", tag.into()),
                ("zone", z.to_string()),
                ("palette", p.map_or_else(|| hex32(palette), |p| p.name.clone())),
                ("row", format!("{:02x}", tint[z])),
                ("mid", sw.map_or("-".into(), |s| format!("{:02x}{:02x}{:02x}", s.mid[0], s.mid[1], s.mid[2]))),
                ("name", sw.map_or("-".into(), |s| s.label.replace(' ', "_"))),
            ],
        );
    }
}

fn seen(ctx: &Ctx, start: Instant) -> FurSeen {
    let item = ctx.item;
    let copy = crate::target::status().copy;
    let pr = read_player(&ProcMem, ctx.base);
    let player_wears = (pr.ped != 0).then_some(()).and(pr.meta).and_then(|m| read_worn(&ProcMem, m).ok()).map(|(w, _)| w.iter().any(|x| x.item == item));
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
    FurSeen {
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

/// The copy's appearance (draw handler +0x150) and its first `APP_ENTRIES` entries (fewer if unreadable).
fn snapshot(ctx: &Ctx, copy: usize) -> Option<(usize, Vec<EntrySnap>)> {
    let r = read_ped(&ProcMem, ctx.base, copy);
    let app = r.draw.and_then(plausible).and_then(|h| ProcMem.u64(h + 0x150)).and_then(plausible)?;
    let mut n = APP_ENTRIES;
    let mut all = vec![0u8; n * APP_ENTRY];
    while n > 0 && !mem::bytes(app + 0x20, &mut all[..n * APP_ENTRY]) {
        n /= 2;
    }
    Some((app, (0..n).map(|i| entry_snap(&all[i * APP_ENTRY..(i + 1) * APP_ENTRY])).collect()))
}

fn page_writable(at: usize) -> (bool, u32) {
    let w = mem::is_writable(at, 4);
    (w, if w { 0x04 } else { 0x02 })
}

/// Step 1. True = the candidate writes may run.
fn locate(ctx: &mut Ctx, s: &FurSeen, pal: &cac_core::fur_palette::PaletteTable) -> bool {
    let Some(meta) = read_ped(&ProcMem, ctx.base, s.copy).meta else {
        ev("recolor_fur_refused", &[("why", "copy_unreadable".into())]);
        return false;
    };
    let Ok(Some((slot, b))) = worn_slot_of(&ProcMem, meta, ctx.item) else {
        ev("recolor_fur_refused", &[("why", "worn_slot_unreadable".into())]);
        return false;
    };
    let Some(def) = plausible(u64_at(&b, 0)) else {
        ev("recolor_fur_refused", &[("why", "def_pointer_implausible".into())]);
        return false;
    };
    let rec = def + REC_IN_DEF;
    let mut live = [0u8; REC_CHECK_LEN];
    let readable = mem::bytes(rec, &mut live);
    ev("recolor_fur_record", &[("slot", hex64(slot as u64)), ("def", hex64(def as u64)), ("record", hex64(rec as u64)), ("bytes", if readable { hex(&live) } else { "unreadable".into() })]);
    dump_entries(ctx, s.copy, "on");
    let Some(row) = ctx.row else {
        ev("recolor_fur_refused", &[("why", "no_file_row".into()), ("write", "none".into())]);
        return false;
    };
    if !readable {
        ev("recolor_fur_refused", &[("why", "record_unreadable".into()), ("write", "none".into())]);
        return false;
    }
    let f = check_record(&live, row);
    // the colour check: what the LIVE palette hash and rows should show (before any write)
    expect(pal, u32::from_le_bytes(live[0x1c..0x20].try_into().unwrap()), live[TINT_OFF..TINT_OFF + 4].try_into().unwrap(), ctx.item, "before");
    for x in &f {
        ev("recolor_fur_field", &[("name", x.name.into()), ("match", if x.ok() { "yes" } else { "no" }.into()), ("live", hex32(x.live)), ("file", hex32(x.file))]);
    }
    if let Err(why) = write_allowed(&f) {
        ev("recolor_fur_refused", &[("why", why.into()), ("write", "none".into())]);
        return false;
    }
    if !ctx.has_plan || tinted_zones(row).is_empty() {
        ev("recolor_fur_refused", &[("why", if tinted_zones(row).is_empty() { "item_tints_no_zone" } else { "read_only_item" }.into()), ("write", "none".into())]);
        return false;
    }
    let at = rec + TINT_OFF;
    let (w, prot) = page_writable(at);
    ev("recolor_fur_page", &[("at", hex64(at as u64)), ("protect", hex32(prot)), ("writable", if w { "yes" } else { "no" }.into())]);
    if !w || at % 4 != 0 {
        ev("recolor_fur_refused", &[("why", if w { "unaligned" } else { "page_not_writable" }.into()), ("write", "none".into())]);
        return false;
    }
    ctx.tint_at = at;
    ctx.tint = row.tint;
    true
}

/// The copy's appearance entries that changed with the item on (vs the off snapshot), their param lists, and hits
/// of the file's material colours. Read-only, bounded.
fn dump_entries(ctx: &Ctx, copy: usize, tag: &str) {
    let Some((app, on)) = snapshot(ctx, copy) else {
        ev("recolor_fur_app", &[("tag", tag.into()), ("appearance", "unreadable".into())]);
        return;
    };
    let changed = changed_entries(ctx.off.as_deref(), &on);
    ev("recolor_fur_app", &[("tag", tag.into()), ("appearance", hex64(app as u64)), ("entries", on.len().to_string()), ("off_snapshot", if ctx.off.is_some() { "yes" } else { "no" }.into()), ("changed", format!("{changed:?}"))]);
    let mut needles: Vec<Needle> = Vec::new();
    if let Some(row) = ctx.row {
        for (_, c) in row.parts {
            colour_needles("file_rgba", "file_f32", "file_lin", *c, &mut needles);
        }
    }
    let mut lines = 0usize;
    for &i in changed.iter().take(MAX_ENTRY_LOGS) {
        let e = on[i];
        ev("recolor_fur_entry", &[("tag", tag.into()), ("index", i.to_string()), ("at", hex64((app + 0x20 + i * APP_ENTRY) as u64)), ("shader", hex64(e.shader)), ("count", e.count.to_string()), ("params", hex64(e.params))]);
        let Some(p) = plausible(e.params) else { continue };
        let n = e.count.min(MAX_PARAMS) as usize;
        let mut b = vec![0u8; n * PARAM];
        if n == 0 || !mem::bytes(p, &mut b) {
            continue;
        }
        for (k, it) in parse_params(&b).iter().enumerate() {
            if lines >= MAX_PARAM_LINES {
                break;
            }
            let col = colour_like(&it.value);
            if is_texture_id(it.id) && col.is_none() {
                continue;
            }
            lines += 1;
            ev(
                "recolor_fur_param",
                &[
                    ("tag", tag.into()),
                    ("entry", i.to_string()),
                    ("k", k.to_string()),
                    ("id", format!("{:#x}", it.id)),
                    ("extra", format!("{:#x}", it.extra)),
                    ("value", value_hex(it)),
                    ("colour", col.map_or("-".into(), |c| format!("{:.3},{:.3},{:.3}", c[0], c[1], c[2]))),
                    ("at", hex64((p + k * PARAM) as u64)),
                ],
            );
        }
        for (off, what) in find_needles(&b, &needles, 16) {
            ev("recolor_fur_hit", &[("tag", tag.into()), ("entry", i.to_string()), ("block", "params".into()), ("off", format!("{off:#x}")), ("what", what.into())]);
        }
        if let Some(sh) = plausible(e.shader) {
            let mut blk = [0u8; 0x400];
            if mem::bytes(sh, &mut blk) {
                for (off, what) in find_needles(&blk, &needles, 16) {
                    ev("recolor_fur_hit", &[("tag", tag.into()), ("entry", i.to_string()), ("block", "shader".into()), ("off", format!("{off:#x}")), ("what", what.into())]);
                }
            }
        }
    }
    ev("recolor_fur_app_done", &[("tag", tag.into()), ("param_lines", lines.to_string()), ("capped", if lines >= MAX_PARAM_LINES { "yes" } else { "no" }.into())]);
}

/// One candidate (a zone's index or a whole tint). True = written and read back.
fn write(ctx: &Ctx, step: FurStep, pal: &cac_core::fur_palette::PaletteTable) -> bool {
    let at = ctx.tint_at;
    let z = step.label();
    let Some(cur) = mem::u32(at).map(u32::to_le_bytes) else {
        ev("recolor_fur_refused", &[("why", "tint_unreadable".into()), ("zone", z.to_string())]);
        return false;
    };
    if cur != ctx.tint {
        ev("recolor_fur_refused", &[("why", "tint_changed_since_locate".into()), ("live", hex(&cur)), ("file", hex(&ctx.tint))]);
        return false;
    }
    let new = match step_value(cur, step, ctx.tint) {
        Ok(v) => v,
        Err(why) => {
            ev("recolor_fur_refused", &[("item", hex32(ctx.item)), ("why", why.into()), ("step", format!("{step:?}"))]);
            return false;
        }
    };
    W_ADDR.store(at, Release);
    W_ORIG.store(u32::from_le_bytes(cur), Release);
    W_NEW.store(u32::from_le_bytes(new), Release);
    W_LIVE.store(true, Release);
    let v = u32::from_le_bytes(new);
    // SAFETY: a 4-aligned address on a committed read-write page (checked in `locate`); a fault comes back as Err.
    match guard::guarded(|| unsafe { std::ptr::write_volatile(at as *mut u32, v) }) {
        Ok(()) => {
            let back = mem::u32(at).map(u32::to_le_bytes);
            let ok = back == Some(new);
            ev("recolor_fur_write", &[("item", hex32(ctx.item)), ("zone", if z == ALL_ZONES { "all".into() } else { z.to_string() }), ("addr", hex64(at as u64)), ("before", hex(&cur)), ("new", hex(&new)), ("after", back.map_or("unreadable".into(), |b| hex(&b))), ("ok", if ok { "yes" } else { "no" }.into())]);
            if ok {
                let kind = mem::u32(at - TINT_OFF + 0x1c).unwrap_or(0);
                expect(pal, kind, new, ctx.item, "written");
            } else {
                restore("write_failed");
            }
            ok
        }
        Err(f) => {
            W_LIVE.store(false, Release);
            ev("recolor_fur_fault", &[("step", "write".into()), ("code", hex32(f.code)), ("at", hex64(f.address as u64))]);
            false
        }
    }
}

/// Puts the original tint back if our value is still what is there; logs `recolor_fur_restore`.
fn restore(why: &str) {
    if !W_LIVE.load(Acquire) {
        ev("recolor_fur_restore", &[("why", why.into()), ("result", "nothing_written".into())]);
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
                ev("recolor_fur_fault", &[("step", "restore".into()), ("code", hex32(f.code)), ("at", hex64(f.address as u64))]);
                "fault"
            }
        }
    } else if cur == Some(orig) {
        "already_original"
    } else {
        "changed_by_game_not_written"
    };
    W_LIVE.store(false, Release);
    let after = mem::u32(at);
    ev("recolor_fur_restore", &[("why", why.into()), ("result", result.into()), ("addr", hex64(at as u64)), ("orig", hex(&orig.to_le_bytes())), ("before", cur.map_or("unreadable".into(), |c| hex(&c.to_le_bytes()))), ("after", after.map_or("unreadable".into(), |c| hex(&c.to_le_bytes())))]);
}

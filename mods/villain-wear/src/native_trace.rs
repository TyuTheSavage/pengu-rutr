//! Native call tracer (findings/DH-native-trace.md). Read-only: logs what the title's own scripts call while the owner
//! browses a shop (tattoo parlor, nail salon), so the shop's animations and cameras can be replayed on our preview
//! copy. Nothing is changed in what the title does: each traced native's HANDLER gets a post-call stub
//! (`hook::hook_entry_after_tagged`) that runs the handler unchanged, then hands us its call context; we read the
//! arguments and results and write one `ev=native_trace` line to villain-wear-probe.log.
//!
//! Which handlers: [`l::KNOWN`] (VISE 0.4.0's native map entries of the default set) plus, for `native_trace_set`
//! names outside it, VISE's map file beside our DLL (`profiles/natives.1.0.2.1.json`). Before a handler is patched:
//! its embedded hash must match (VISE's `cmp [rcx+10h],0; js` stub check), its first bytes must decode as whole,
//! position-independent instructions, VISE (when attached) must resolve the name to the same hash, and `write_live`
//! checks the bytes again with every other thread suspended. All patches go in at once, or none.
//!
//! Only calls from game scripts are logged: the caller's return address must be inside the title's image (the script
//! VM). VISE's native trampoline, VISE plugins and our own calls (which go through VISE) return into vise_core.dll and
//! are skipped before anything is read. Per native: identical consecutive calls are folded (`rep=` on the next
//! different one), and at most `native_trace_rate` lines a second are written (`drop=` counts the rest).
//!
//! Faults: every read goes through ReadProcessMemory (`mem::bytes`, never faults) inside `guard::guarded`; a fault or
//! panic in the callback turns tracing off at once and the next VISE tick takes every hook back out.
//!
//! Config: `native_trace = on|off` (default off), `native_trace_set = A, B` (add) / `only: A, B` (replace) / `-A`
//! (remove), `native_trace_rate = 20`.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, AtomicUsize, Ordering::*};
use std::sync::{Mutex, OnceLock};

use crate::native_trace_logic as l;

/// Wanted by the config.
static WANT: AtomicBool = AtomicBool::new(false);
/// Hooks in place and the callback may log.
static ON: AtomicBool = AtomicBool::new(false);
/// 0 = not tried, 1 = hooked, 2 = off for good (failed, faulted or unhooked).
static STATE: AtomicU8 = AtomicU8::new(0);
static FAULTED: AtomicBool = AtomicBool::new(false);
static RATE: AtomicU32 = AtomicU32::new(l::DEFAULT_RATE);
static GAME_LO: AtomicUsize = AtomicUsize::new(0);
static GAME_HI: AtomicUsize = AtomicUsize::new(0);
static SPEC: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// What the callback needs per hooked native, indexed by the stub's tag. Set once, before the hooks are written.
struct Slot {
    short: &'static str,
    sig: Option<(Vec<l::Ty>, Option<l::Ty>)>,
}
static TABLE: OnceLock<Vec<Slot>> = OnceLock::new();
static GATES: Mutex<Vec<l::Gate>> = Mutex::new(Vec::new());
/// The patches in place (to take them out again).
static PATCHES: Mutex<Vec<crate::hook::Patch>> = Mutex::new(Vec::new());

/// Whether the tracer is wanted (the probe log's writer must start for it).
pub fn on() -> bool {
    WANT.load(Relaxed)
}

/// Main thread at load (from probe_live::configure, before its early return).
pub fn configure(cfg_text: &str) {
    let (cfg, warns) = l::parse_config(cfg_text);
    for w in warns {
        crate::log(&format!("native_trace: {w}"));
    }
    RATE.store(cfg.rate, Relaxed);
    if let Ok(mut s) = SPEC.lock() {
        *s = cfg.set.clone();
    }
    WANT.store(cfg.on, Relaxed);
    if cfg.on {
        crate::log(&format!("native_trace: ON (read-only), set {} items, {} lines/s per native; ev=native_trace lines", cfg.set.len(), cfg.rate));
    }
}

fn emit(ev: &str, kv: &[(&str, String)]) {
    crate::probe_live::emit_ext(ev, kv);
}

/// VISE tick (script thread): hooks once, takes the hooks out after a fault.
pub fn tick() {
    if !WANT.load(Relaxed) {
        return;
    }
    if FAULTED.load(Acquire) && STATE.load(Acquire) == 1 {
        off("fault or panic inside the native callback");
        return;
    }
    if STATE.load(Acquire) != 0 {
        return;
    }
    let base = crate::preview_copy::base();
    if base == 0 {
        return;
    }
    STATE.store(2, Release); // one try only
    match crate::guard::guarded(|| install(base)) {
        Ok(Ok(n)) => {
            STATE.store(1, Release);
            ON.store(true, Release);
            emit("native_trace_on", &[("hooked", n.to_string()), ("rate", RATE.load(Relaxed).to_string())]);
            crate::log(&format!("native_trace: {n} handlers hooked"));
        }
        Ok(Err(why)) => {
            emit("native_trace_off", &[("why", why.clone())]);
            crate::log(&format!("native_trace: not hooked ({why})"));
        }
        Err(_) => {
            emit("native_trace_off", &[("why", "fault while checking handlers".into())]);
            crate::log("native_trace: not hooked (fault while checking handlers)");
        }
    }
}

/// Turns tracing off and takes every hook out (bytes checked again under `write_live`). If that fails the stubs stay
/// but do nothing (ON is false: the callback returns at its first instruction).
fn off(why: &str) {
    ON.store(false, Release);
    STATE.store(2, Release);
    let undo: Vec<crate::hook::Patch> = PATCHES.lock().map(|p| p.iter().map(crate::hook::undo).collect()).unwrap_or_default();
    let unhooked = undo.is_empty() || crate::hook::write_live(&undo).is_ok();
    if unhooked {
        if let Ok(mut p) = PATCHES.lock() {
            p.clear();
        }
    }
    let (rep, dropped) = GATES.lock().map(|g| g.iter().fold((0, 0), |a, x| (a.0 + x.pending().0, a.1 + x.pending().1))).unwrap_or((0, 0));
    emit("native_trace_off", &[("why", why.to_string()), ("unhooked", if unhooked { "yes" } else { "no" }.into()), ("rep", rep.to_string()), ("drop", dropped.to_string())]);
    crate::log(&format!("native_trace: turned off ({why}); unhooked={unhooked}"));
}

fn image_size(base: usize) -> usize {
    let pe = crate::mem::u32(base + 0x3c).unwrap_or(0) as usize;
    crate::mem::u32(base + pe + 0x50).unwrap_or(0) as usize
}

/// Checks every selected handler and writes all hooks at once. Returns how many.
fn install(base: usize) -> Result<usize, String> {
    let size = image_size(base);
    if size == 0 {
        return Err("title image size unreadable".into());
    }
    GAME_LO.store(base, Relaxed);
    GAME_HI.store(base + size, Relaxed);
    let spec = SPEC.lock().map(|s| s.clone()).unwrap_or_default();
    // the map file only matters for names outside KNOWN; a missing file is fine
    let map = crate::beside_read(l::MAP_FILE).and_then(|p| std::fs::read_to_string(p).ok()).map(|t| l::parse_map(&t)).unwrap_or_default();
    let sel = l::select(&spec, &map);
    for u in &sel.unmatched {
        emit("native_trace_missing", &[("spec", u.clone()), ("why", "no native of that name in this build's map".into())]);
    }
    if sel.cut > 0 {
        emit("native_trace_cut", &[("over", sel.cut.to_string()), ("max", l::MAX_HOOKS.to_string())]);
    }
    let mut slots = Vec::new();
    let mut patches = Vec::new();
    for e in &sel.chosen {
        let short: &'static str = Box::leak(e.name.rsplit("::").next().unwrap_or(&e.name).to_string().into_boxed_str());
        let skip = |why: String| emit("native_trace_skip", &[("n", short.to_string()), ("hash", format!("0x{:016x}", e.hash)), ("why", why)]);
        if e.rva as usize >= size {
            skip("rva outside the image".into());
            continue;
        }
        let at = base + e.rva as usize;
        let mut code = [0u8; 80];
        if !crate::mem::bytes(at, &mut code) {
            skip("handler unreadable".into());
            continue;
        }
        let Some(target) = l::js_target(&code, at as u64) else {
            skip("no cmp [rcx+10h],0 / js stub".into());
            continue;
        };
        let mut block = [0u8; 24];
        if !(target as usize >= base && (target as usize) < base + size && crate::mem::bytes(target as usize, &mut block) && l::block_has_hash(&block, e.hash)) {
            skip("embedded hash does not match".into());
            continue;
        }
        if crate::vise_link::attached() {
            if let Some(h) = crate::vise_link::resolve(&e.name) {
                if h != e.hash {
                    skip(format!("VISE resolves the name to 0x{h:016x}"));
                    continue;
                }
            }
        }
        let Some(n) = l::prologue_len(&code) else {
            skip(format!("prologue not decodable: {:02x?}", &code[..8]));
            continue;
        };
        if crate::hook::is_our_code(at) {
            skip("already ours".into());
            continue;
        }
        match crate::hook::hook_entry_after_tagged(at, &code[..n], on_call, slots.len() as u64, "native_trace") {
            Ok(p) => {
                emit("native_trace_hook", &[("n", short.to_string()), ("hash", format!("0x{:016x}", e.hash)), ("rva", format!("0x{:08x}", e.rva)), ("sig", l::sig_of(e.hash).to_string())]);
                slots.push(Slot { short, sig: l::parse_sig(l::sig_of(e.hash)) });
                patches.push(p);
            }
            Err(why) => skip(why),
        }
    }
    if patches.is_empty() {
        return Err("no handler passed the checks".into());
    }
    let n = slots.len();
    if let Ok(mut g) = GATES.lock() {
        *g = vec![l::Gate::new(); n];
    }
    if TABLE.set(slots).is_err() {
        return Err("table already set".into());
    }
    match crate::hook::write_live(&patches) {
        Ok(_) => {
            if let Ok(mut p) = PATCHES.lock() {
                *p = patches;
            }
            Ok(n)
        }
        Err(f) => Err(format!("{} (modified={})", f.reason, f.modified)),
    }
}

/// Script thread id of the calling thread: the title's TLS block (slot 0) +0x1454, as VISE 0.4.0 core_dll.cpp
/// `read_title_tls_thunk` reads it. `None` when not readable.
fn script_tid() -> Option<u32> {
    let tls: usize;
    // SAFETY: reads this thread's TEB ThreadLocalStoragePointer (gs:[0x58] on x64 Windows); no write.
    unsafe { std::arch::asm!("mov {}, gs:[0x58]", out(reg) tls, options(nostack, readonly, preserves_flags)) };
    let slot0 = crate::mem::u64(tls)? as usize;
    crate::mem::u32(slot0 + 0x1454).filter(|&t| t != u32::MAX)
}

fn string_at(p: u64) -> Option<String> {
    let mut b = [0u8; 72];
    // a string may end near a page end: try the full read, then a short one
    if crate::mem::bytes(p as usize, &mut b) || crate::mem::bytes(p as usize, &mut b[..16]) {
        l::c_string(&b)
    } else {
        None
    }
}

/// The post-call stub's callback: `ctx` = the handler's call context, `ret` = where its caller returns, `tag` = index
/// into TABLE. Runs on the title's script thread right after the handler.
unsafe extern "win64" fn on_call(ctx: usize, ret: usize, tag: u64) {
    if !ON.load(Relaxed) {
        return;
    }
    let (lo, hi) = (GAME_LO.load(Relaxed), GAME_HI.load(Relaxed));
    if !l::from_game(ret, lo, hi - lo) {
        return;
    }
    let r = std::panic::catch_unwind(|| crate::guard::guarded(|| record(ctx, ret - lo, tag as usize)));
    if !matches!(r, Ok(Ok(()))) {
        ON.store(false, Relaxed);
        FAULTED.store(true, Release);
    }
}

fn record(ctx: usize, caller_rva: usize, idx: usize) {
    let Some(slot) = TABLE.get().and_then(|t| t.get(idx)) else { return };
    let mut head = [0u8; 0x18];
    if !crate::mem::bytes(ctx, &mut head) {
        return;
    }
    let args_p = u64::from_le_bytes(head[0..8].try_into().unwrap()) as usize;
    let res_p = u64::from_le_bytes(head[8..16].try_into().unwrap()) as usize;
    let argc = i32::from_le_bytes(head[16..20].try_into().unwrap());
    if argc < 0 {
        return; // the handler's metadata query, not a call
    }
    let n = (argc as usize).min(32);
    let mut raw = [0u8; 32 * 8];
    if n > 0 && !crate::mem::bytes(args_p, &mut raw[..n * 8]) {
        return;
    }
    let cells: Vec<u64> = raw[..n * 8].chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
    let mut rb = [0u8; 32];
    let mut ret = [0u64; 4];
    if res_p != 0 && crate::mem::bytes(res_p, &mut rb) {
        for (i, c) in rb.chunks_exact(8).enumerate() {
            ret[i] = u64::from_le_bytes(c.try_into().unwrap());
        }
    }
    let tid = script_tid();
    let key = l::call_key(&cells, &ret, tid.unwrap_or(u32::MAX));
    let now = crate::preview_copy::now_ms();
    let verdict = {
        let Ok(mut g) = GATES.try_lock() else { return }; // another script thread is logging: skip this one
        match g.get_mut(idx) {
            Some(gate) => gate.check(key, now, RATE.load(Relaxed)),
            None => return,
        }
    };
    let l::Verdict::Emit { rep, dropped } = verdict else { return };
    let string = |p: u64| string_at(p);
    let sig = slot.sig.as_ref();
    let mut kv: Vec<(&str, String)> = vec![
        ("n", slot.short.to_string()),
        ("tid", tid.map_or("-".into(), |t| t.to_string())),
        ("argc", argc.to_string()),
        ("a", l::fmt_args(sig.map(|s| s.0.as_slice()), &cells, &string)),
    ];
    if let Some(r) = l::fmt_ret(sig, &ret, &string) {
        kv.push(("r", r));
    }
    // ScriptedAnimParams pointer (PLAY_ENTITY_SCRIPTED_ANIM): the clip, flags, blend and placement
    if let Some((args, _)) = sig {
        let mut i = 0;
        for t in args {
            if *t == l::Ty::Anim {
                if let Some(&p) = cells.get(i) {
                    let mut b = [0u8; 0x90];
                    if p != 0 && crate::mem::bytes(p as usize, &mut b) {
                        if let Some(s) = l::fmt_anim_params(&b) {
                            kv.push(("anim", s));
                        }
                    }
                }
            }
            i += t.cells();
        }
    }
    if rep > 0 {
        kv.push(("rep", rep.to_string()));
    }
    if dropped > 0 {
        kv.push(("drop", dropped.to_string()));
    }
    kv.push(("caller", format!("0x{caller_rva:x}")));
    emit("native_trace", &kv);
}

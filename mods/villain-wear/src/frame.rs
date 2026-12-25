//! The every-frame hook: the title's frame body (RVA 0xB0BED0) calls four routines in a row; ours
//! goes on the call at 0xB0BEE3 (to 0xB0BF00), the last of them. That call is not patched by any tool
//! known here: Menyoo patches the first (0xB0BED4) and a call inside it (0xB0C9BD), the Vicky mod
//! uses a different frame site (0x21F1FE4). The call is made every frame, also while the title is paused
//! (it sits in the frame body itself, not behind the pause check that guards 0xB0C9BD).
//!
//! Chaining: if the call at our site already goes somewhere other than 0xB0BF00 (another tool put its
//! thunk there), ours is placed in front of whatever it calls now; the other tool's code still runs.
//! The thunk runs `tick` and then jumps to the call's target, so the call's own return goes to the title.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::sync::OnceLock;
use std::time::Instant;



use crate::hook::{self, Regs};
use crate::{guard, log, mem};

use crate::ident::FRAME_SITE as SITE;

/// Bytes patched by other tools still in play (Menyoo): (RVA in the title image, length). Villain Wear's own
/// 5-byte patch must not overlap any of them: checked at compile time (the neighbouring call at 0xB0BED4 is
/// Menyoo's; ours is a different instruction). Villain Wear replaces the Vicky mod, so Vicky's sites are
/// ours to hook, listed in `wears` when they are ported.
const OTHER_TOOLS_PATCHES: [(u32, u32); 2] = [
    (0xB0BED4, 5), // Menyoo: frame body call site
    (0xB0C9BD, 5), // Menyoo: call inside it
];
const fn clear_of_other_tools(site: u32, len: u32) -> bool {
    let mut i = 0;
    while i < OTHER_TOOLS_PATCHES.len() {
        let (o, ol) = OTHER_TOOLS_PATCHES[i];
        if site < o + ol && o < site + len {
            return false;
        }
        i += 1;
    }
    true
}
const _: () = assert!(clear_of_other_tools(SITE as u32, 5), "Villain Wear's hook site overlaps another tool's patch");
const SITE_TARGET: usize = 0x00b0_bf00;

static IN_TICK: AtomicBool = AtomicBool::new(false);
/// Who enters the hook, from which threads, and whether entries overlap (see cac_core::telemetry).
static STATS: cac_core::FrameStats = cac_core::FrameStats::new();
/// Thread changes and overlaps are logged this many times each (every one is counted regardless).
const LOG_LIMIT: u32 = 25;
static CHANGES_LOGGED: AtomicU32 = AtomicU32::new(0);
static OVERLAPS_LOGGED: AtomicU32 = AtomicU32::new(0);
static STARTED: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
static BASE: AtomicUsize = AtomicUsize::new(0);
static CLOCK: OnceLock<Instant> = OnceLock::new();

/// Nanoseconds on a monotonic clock (QueryPerformanceCounter underneath).
fn now_ns() -> u64 {
    CLOCK.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// The last 64 entries `(seq, tid, ns)`, dumped at entry 600 and 6000: shows what the frame thread did
/// after the first few thread changes (the first run logged only five).
const RING: usize = 64;
static RING_SEQ: [AtomicU64; RING] = [const { AtomicU64::new(0) }; RING];
static RING_TID: [AtomicU32; RING] = [const { AtomicU32::new(0) }; RING];
static RING_NS: [AtomicU64; RING] = [const { AtomicU64::new(0) }; RING];

/// RVAs from findings/H and J (static analysis, unproven at run time).
const TITLE_TLS_INDEX: usize = 0x06E0_8B2C;
const LOCKS: [(&str, usize); 3] = [("stream", 0x074F_C280), ("recursive-A", 0x0789_5A98), ("recursive-B", 0x0958_85C0)];

/// Where a `call rel32` at `site` goes, if the bytes are one.
fn call_target(site: usize) -> Option<usize> {
    let mut b = [0u8; 5];
    if !mem::bytes(site, &mut b) || b[0] != 0xE8 {
        return None;
    }
    Some((site as i64 + 5 + i64::from(i32::from_le_bytes([b[1], b[2], b[3], b[4]]))) as usize)
}

/// Whether the mapped image has this title build's frame code (`ident::verify_image`): the frame body and its call
/// site. This is also what `find_game` uses to tell the mapped image from a copy of the file.
pub fn code_ready(base: usize) -> bool {
    crate::ident::verify_image(&mut |rva, b| mem::bytes(base + rva, b)).is_ok()
}

/// The frame hook's installation state (see `install_state`).
pub static INSTALL: crate::install_state::Installer = crate::install_state::Installer::new();

/// Places the hook, once. `Ok(chained)`: placed (working, maybe degraded); `chained` is whether it went in front of
/// another tool's hook. `Err`: not placed; `INSTALL.state()` says whether a retry is allowed.
pub fn install(base: usize) -> Result<bool, String> {
    use crate::install_state::Outcome;
    let mut chained = false;
    let state = INSTALL.run(|| {
        // The executable is identified by its code before any fixed address is touched.
        if let Err(e) = crate::ident::verify_image(&mut |rva, b| mem::bytes(base + rva, b)) {
            return Outcome::FailedBefore(format!("this is not the title build the hook was made for: {e}"));
        }
        BASE.store(base, Relaxed);
        let _ = now_ns(); // starts the clock before any entry
        let Some(target) = call_target(base + SITE) else {
            return Outcome::FailedBefore("frame hook: the bytes at the site are not a call".into());
        };
        chained = target != base + SITE_TARGET;
        if chained {
            log(&format!("frame hook: the call at {:#x} already goes to {target:#x}; chaining in front of it", base + SITE));
        }
        let patch = match hook::redirect_call(base + SITE, target, tick, false, "frame hook") {
            Ok(p) => p,
            Err(e) => return Outcome::FailedBefore(e),
        };
        hook::outcome_of(hook::write_live(&[patch]))
    });
    match state {
        Ok(s) if s.is_working() => Ok(chained),
        Ok(s) => Err(format!("{:?}: {}", s, INSTALL.detail())),
        Err(s) => Err(format!("not attempted: the frame hook is already {s:?}")),
    }
}

/// The value of the thread's TEB slot at `offset` (gs:[offset]).
pub(crate) fn teb(offset: usize) -> u64 {
    let v: u64;
    // SAFETY: reads the thread environment block through gs, always mapped on Windows x64.
    unsafe {
        match offset {
            0x30 => std::arch::asm!("mov {}, gs:[0x30]", out(reg) v, options(nostack, readonly, preserves_flags)),
            _ => std::arch::asm!("mov {}, gs:[0x58]", out(reg) v, options(nostack, readonly, preserves_flags)),
        }
    }
    v
}

/// Entry numbers at which the running totals are logged (about 10 s, 100 s, 17 min at 60 fps).
const SUMMARY_AT: [u64; 4] = [600, 6000, 60_000, 600_000];
/// Entries (besides each thread's first) at which this thread's state and backtrace are logged.
const PROBE_AT: [u64; 6] = [1, 2, 3, 50, 600, 6000];

fn backtrace() -> String {
    "n/a".into()
}

fn start_address() -> String {
    "n/a".into()
}

fn hex32(v: Option<u32>) -> String {
    v.map_or("unreadable".into(), |v| format!("{v:#x}"))
}

/// Read-only look at this thread's TLS the way the title's locks read it (findings/J): slot 0 and the
/// title's own block (`_tls_index` at RVA 0x6E08B2C), the cached thread-id words at +0x1438, +0x1440,
/// +0x1448 and +0x1454 of each, the script-context words of the title block, whether the slot 0 window
/// is mapped writable, and the first words of three lock objects. No title routine is called.
fn tls_probe(tid: u32) -> String {
    let base = BASE.load(Relaxed);
    let arr = teb(0x58) as usize;
    let slot0 = if arr != 0 { mem::u64(arr).unwrap_or(0) as usize } else { 0 };
    let index = mem::u32(base + TITLE_TLS_INDEX);
    let game = match index {
        Some(i) if arr != 0 && i < 4096 => mem::u64(arr + i as usize * 8).unwrap_or(0) as usize,
        _ => 0,
    };
    let words = |b: usize| -> String {
        if b == 0 {
            return "null".into();
        }
        [0x1438usize, 0x1440, 0x1448, 0x1454].iter().map(|o| format!("+{o:x}={}", hex32(mem::u32(b + o)))).collect::<Vec<_>>().join(" ")
    };
    let window: String = if slot0 != 0 {
        if mem::is_writable(slot0 + 0x1438, 4) { "rw".to_owned() } else { "ro".to_owned() }
    } else {
        "-".to_owned()
    };
    let game_extra = if game != 0 {
        format!(" +4={} +1478={}", hex32(mem::u32(game + 4)), mem::u64(game + 0x1478).map_or("unreadable".into(), |v| format!("{v:#x}")))
    } else {
        String::new()
    };
    let locks: Vec<String> = LOCKS
        .iter()
        .map(|(name, rva)| {
            let w: Vec<String> = (0..6).map(|k| mem::u64(base + rva + k * 8).map_or("?".into(), |v| format!("{v:x}"))).collect();
            format!("{name}[{}]", w.join(" "))
        })
        .collect();
    format!(
        "tid {tid} ({tid:#x}): TLS array {arr:#x}, slot0 {slot0:#x} [{}] window {window}; title index {}, game block {game:#x} [{}]{game_extra}; locks {}",
        words(slot0),
        hex32(index),
        words(game),
        locks.join(" ")
    )
}

fn dump_ring(upto: u64) {
    let mut rows: Vec<(u64, u32, u64)> = (0..RING)
        .map(|i| (RING_SEQ[i].load(Relaxed), RING_TID[i].load(Relaxed), RING_NS[i].load(Relaxed)))
        .filter(|(seq, _, _)| *seq != 0 && *seq <= upto)
        .collect();
    rows.sort();
    let Some(first) = rows.first().map(|r| r.2) else { return };
    let text: Vec<String> = rows.iter().map(|(seq, tid, ns)| format!("{seq}:{tid}@{:.1}ms", (ns - first) as f64 / 1e6)).collect();
    log(&format!("frame hook: last {} entries (seq:thread@ms from the first of them): {}", rows.len(), text.join(" ")));
}

fn diagnostics(e: &cac_core::FrameEntry, tid: u32, now: u64) {
    let slot = (e.seq as usize) % RING;
    RING_SEQ[slot].store(e.seq, Relaxed);
    RING_TID[slot].store(tid, Relaxed);
    RING_NS[slot].store(now, Relaxed);
    if e.seq == 1 {
        if let Ok(mut s) = STARTED.lock() {
            *s = Some(Instant::now());
        }
    }
    if e.first_on_thread {
        log(&format!(
            "frame hook: entry {} is the first on thread {tid}: TEB {:#x}, started at {}",
            e.seq,
            teb(0x30),
            start_address()
        ));
    }
    if e.first_on_thread || PROBE_AT.contains(&e.seq) {
        log(&format!("frame hook: entry {} probe: {}", e.seq, tls_probe(tid)));
        log(&format!("frame hook: entry {} on thread {tid} stack: {}", e.seq, backtrace()));
    }
    if let Some(from) = e.migrated_from {
        if CHANGES_LOGGED.fetch_add(1, Relaxed) < LOG_LIMIT {
            log(&format!("frame hook: entry {} on thread {tid} follows an entry on thread {from}", e.seq));
        }
    }
    if let Some(other) = e.overlapped_with {
        if OVERLAPS_LOGGED.fetch_add(1, Relaxed) < LOG_LIMIT {
            log(&format!("frame hook: OVERLAP entry {} on thread {tid} began while thread {other} was still inside", e.seq));
        }
    } else if e.recursive && OVERLAPS_LOGGED.fetch_add(1, Relaxed) < LOG_LIMIT {
        log(&format!("frame hook: RE-ENTRY entry {} on thread {tid} began inside its own earlier entry", e.seq));
    }
    if SUMMARY_AT.contains(&e.seq) {
        let secs = STARTED.lock().ok().and_then(|s| s.map(|t| t.elapsed().as_secs_f64())).unwrap_or(0.0);
        log(&format!("frame hook: after {secs:.1} s: {}", STATS.snapshot().line()));
        log(&format!("frame hook: gap between entries: {} | time inside an entry: {}", STATS.gap.line(), STATS.busy.line()));
        dump_ring(e.seq);
    }
}

/// Called from the thunk on the title's frame thread, with the title's registers saved. Nothing may
/// unwind out of it: a panic is caught and logged.
unsafe extern "win64" fn tick(_regs: *mut Regs) {
    let tid = mem::current_tid();
    let started = now_ns();
    let entry = STATS.enter_at(tid, started);
    /// Leaves the statistics and clears the exclusion flag on every way out, including an exception
    /// that unwinds through. `owns` is false for an entry that lost the race for `IN_TICK`.
    struct Leave {
        owns: bool,
        slot: Option<usize>,
        started: u64,
    }
    impl Drop for Leave {
        fn drop(&mut self) {
            if self.owns {
                IN_TICK.store(false, Release);
            }
            STATS.exit_at(self.slot, self.started, now_ns());
        }
    }
    let mut leave = Leave { owns: false, slot: entry.slot, started };
    // Logged by every entry, also one that is about to give way, so no thread goes unseen.
    let _ = std::panic::catch_unwind(|| diagnostics(&entry, tid, started));
    // Only one entry at a time does the work; an overlapping one counts itself and returns at once.
    if IN_TICK.swap(true, Acquire) {
        STATS.note_lost();
        return;
    }
    leave.owns = true;
    let outcome = std::panic::catch_unwind(|| {
        if let Err(fault) = guard::guarded(crate::pswap::wears::tick_now) {
            log(&format!("frame hook: FAULT {:#010x} at {:#x} (touching {:#x}) in pswap::wears::tick_now", fault.code, fault.address, fault.data));
        }
        // the self-test probes (probe_e0 / probe_hat; `active` is false unless one is switched on and armed)
        if crate::probe_live::active() {
            if let Err(fault) = guard::guarded(crate::probe_live::tick) {
                crate::probe_live::faulted(fault);
            }
        }
    });
    if outcome.is_err() {
        log("frame hook: the frame code PANICKED");
    }
}

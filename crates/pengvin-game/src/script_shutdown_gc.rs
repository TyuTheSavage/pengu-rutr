//! Drains pending async script callbacks and multi-pass GC finalizers during session shutdown
//! (`+0x29D_FAF0(8)`, retail `1.0.2.1`) before custom script-object pools are torn down at
//! `+0x3E0_8E30`.
//!
//! **What goes wrong.** During `CGame::ShutdownSession` (`+0x21B_6AB0`), the session shutdown
//! callback `+0x29D_FAF0(8)` runs with GC context 2 active. Between `+0x29D_FB46` and
//! `+0x29D_FB64`, it unregisters script globals/roots (`+0x3E2_1D30`), unloads script programs
//! (`+0x29D_FB90`), clears script tables (`+0x29D_FB50..+0x29D_FB5F`), and destroys every script
//! thread object (`+0x29D_5DE0`). It then calls `+0x404_6C20` (`ShutdownGC`) at `+0x29D_FB69`
//! before calling `+0x3E0_8E30` at `+0x29D_FB6E`, which tears down the five custom script-object
//! pools at `+0x98C_16F0` via `+0x3DE_0510` -> `+0x3DD_E870`. If any slot's allocation bitmap bit
//! is still set in `+0x3DD_E870`, the title zeroes the bitmap and traps with `int3` at
//! `+0x3DD_E8AD` (`STATUS_BREAKPOINT`).
//!
//! Two stock defects in `+0x29D_FAF0(8)` / `+0x3E0_8E30` leave live allocations in those pools:
//!
//! 1. **Single-pass `ShutdownGC` at `+0x29D_FB69`.** `+0x404_6C20` executes
//!    `StartGC(1, 0)` -> `WaitGC()` -> `return RunFinalizers()`. Inside full GC (`+0x508_4AC0`),
//!    `ProcessFinalizers` (`+0x1C_A7B0`, called at `+0x508_4DD8`) runs *before*
//!    `SweepCustomPools` (`+0x1C_A500`, called at `+0x508_4DF9`) and marks every unreachable
//!    finalizable object together with its entire transitive graph so it remains alive while its
//!    finalizer executes. Any custom-pool object reachable from an object finalized after
//!    `+0x29D_FB46..+0x29D_FB64` therefore survives Pass 1 and is skipped by `SweepCustomPools`.
//!    Every other shutdown drain in the binary (`+0x29D_FF17`, `+0x29E_7B76`, `+0x29E_7B9F`,
//!    `+0x29E_7BD1`, `+0x2BC_13A1`, `+0x2BC_13CE`, `+0x3DE_0E7E`, `+0x3EF_9B6A`, `+0x3EF_9D21`)
//!    loops `while (ShutdownGC()) {}` until `RunFinalizers()` returns `0`; `+0x29D_FB69` calls it
//!    only once and discards `al`.
//!
//! 2. **Undrained pending async script-callback queue (`+0xAAD_4540`) and late root
//!    unregistration.** `+0x3E0_8E30` does not unregister the `[+0x98C_1838]` GC root range until
//!    `+0x3E0_8E45` — *after* `+0x3DE_0510` has already checked the five custom pools — and
//!    session shutdown never calls `+0x67_1F60` to drain pending entries from `+0xAAD_4540`. Any
//!    entry queued after the last script frame holds both a strong GC handle at `[entry+0x18]`
//!    (in `GC+0x1588`) and GC pointers in `[+0x98C_1838]`, keeping its object graph rooted through
//!    `+0x29D_FB69`.
//!
//! **What this does.** Verifies the retail bytes of `+0x29D_FB5A..+0x29D_FB7D`, `+0x404_6C20`,
//! `+0x67_1F60`, and `+0x3E0_8E30`, then redirects the single `call +0x404_6C20` at `+0x29D_FB69`
//! to a hook that:
//! 1. Calls `+0x67_1F60` to drain any pending entries in `+0xAAD_4540`. Because `+0x29D_5DE0` at
//!    `+0x29D_FB64` has already destroyed all script threads and removed them from `+0x98C_1848`,
//!    `+0x67_1F60` dispatches nothing and simply calls `+0xD9_7560` on each entry (releasing its
//!    strong handle, freeing its payload, and zeroing its `[+0x98C_1838]` slot) before returning
//!    it to `+0xAAD_4520`.
//! 2. Loops `+0x404_6C20` until `RunFinalizers()` returns `0` (capped at [`MAX_GC_PASSES`]),
//!    sweeping all finalizer-rescued objects from the custom pools before `+0x3E0_8E30` runs.

use std::sync::atomic::{AtomicUsize, Ordering};

use pengvin_loader::detour;

use crate::frame_rate::Patched;
use crate::resolution::{Site, matches};

/// `ShutdownGC()`: `StartGC(1, 0); WaitGC(); return RunFinalizers();`.
const SHUTDOWN_GC_RVA: usize = 0x404_6C20;
/// Drains pending async script-callback entries from `+0xAAD_4540` back to `+0xAAD_4520`.
const DRAIN_ASYNC_QUEUE_RVA: usize = 0x67_1F60;

/// Tail of `+0x29D_FAF0(8)`:
/// `mov ecx, 8; call +0x223_8FE0; call +0x29D_5DE0; call +0x404_6C20; call +0x3E0_8E30;`
/// `call +0x404_6C40; call +0x3E2_1D60`.
const SHUTDOWN_CONTEXT: Site = Site {
    at: 0x29D_FB5A,
    what: "script session shutdown's single-pass ShutdownGC call before pool teardown",
    bytes: &[
        0xB9, 0x08, 0x00, 0x00, 0x00, 0xE8, 0x7C, 0x94, 0x85, 0xFF, 0xE8, 0x77, 0x62, 0xFF, 0xFF,
        0xE8, 0xB2, 0x70, 0x66, 0x01, 0xE8, 0xBD, 0x92, 0x42, 0x01, 0xE8, 0xC8, 0x70, 0x66, 0x01,
        0xE8, 0xE3, 0x21, 0x44, 0x01,
    ],
};
/// `call +0x404_6C20` inside [`SHUTDOWN_CONTEXT`].
const SHUTDOWN_GC_CALL_RVA: usize = 0x29D_FB69;
const SHUTDOWN_GC_CALL_BYTES: [u8; 5] = [0xE8, 0xB2, 0x70, 0x66, 0x01];

/// Full body of `+0x404_6C20` (`ShutdownGC`).
const SHUTDOWN_GC_FN: Site = Site {
    at: SHUTDOWN_GC_RVA,
    what: "script GC ShutdownGC helper",
    bytes: &[
        0x48, 0x83, 0xEC, 0x28, 0xB9, 0x01, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xE8, 0xC0, 0xEB, 0x9B,
        0xFC, 0xE8, 0xBB, 0x64, 0xC9, 0xFC, 0x90, 0x48, 0x83, 0xC4, 0x28, 0xE9, 0x71, 0x9C, 0xD1,
        0xFD,
    ],
};

/// Prologue and empty-queue fast path of `+0x67_1F60` (`DrainPendingAsyncScriptCallbacks`).
const DRAIN_ASYNC_QUEUE_FN: Site = Site {
    at: DRAIN_ASYNC_QUEUE_RVA,
    what: "pending async script-callback queue drainer",
    bytes: &[
        0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC,
        0x38, 0x8B, 0x05, 0xCE, 0x25, 0x46, 0x0A, 0x8B, 0x0D, 0xCC, 0x25, 0x46, 0x0A, 0x39, 0xC8,
        0x75, 0x11,
    ],
};

/// Full body of `+0x3E0_8E30` (tears down the five custom pools before unregistering `[+0x98C_1838]`).
const TEARDOWN_POOLS_FN: Site = Site {
    at: 0x3E0_8E30,
    what: "script custom-pool teardown helper",
    bytes: &[
        0x48, 0x83, 0xEC, 0x28, 0xE8, 0xD7, 0x76, 0xFD, 0xFF, 0xE8, 0x22, 0x00, 0x00, 0x00, 0x48,
        0x8B, 0x0D, 0xF3, 0x89, 0xAB, 0x05, 0xE8, 0x36, 0xD7, 0x81, 0xFD, 0x90, 0x48, 0x83, 0xC4,
        0x28, 0xE9, 0x1C, 0x00, 0x00, 0x00,
    ],
};

const ALL_SITES: [&Site; 4] = [
    &SHUTDOWN_CONTEXT,
    &SHUTDOWN_GC_FN,
    &DRAIN_ASYNC_QUEUE_FN,
    &TEARDOWN_POOLS_FN,
];

/// Upper bound on `ShutdownGC` finalizer-drain iterations so a pathological resurrecting finalizer
/// cannot hang session shutdown indefinitely.
const MAX_GC_PASSES: u32 = 64;

type DrainAsyncQueue = unsafe extern "win64" fn();
type ShutdownGc = unsafe extern "win64" fn() -> u8;

static DRAIN_ASYNC_QUEUE: AtomicUsize = AtomicUsize::new(0);
static SHUTDOWN_GC: AtomicUsize = AtomicUsize::new(0);

extern "win64" fn drain_session_gc() -> u8 {
    let drain_addr = DRAIN_ASYNC_QUEUE.load(Ordering::Acquire);
    if drain_addr != 0 {
        // SAFETY: verified retail `+0x67_1F60`, called on the session-shutdown thread in GC context
        // 2 immediately after `+0x29D_5DE0` destroyed all script threads.
        let drain: DrainAsyncQueue = unsafe { std::mem::transmute(drain_addr) };
        unsafe { drain() };
    }

    let gc_addr = SHUTDOWN_GC.load(Ordering::Acquire);
    if gc_addr == 0 {
        return 0;
    }
    // SAFETY: verified retail `+0x404_6C20`, called at the exact site `+0x29D_FB69` where the title
    // invokes it with GC context 2 active.
    let shutdown_gc: ShutdownGc = unsafe { std::mem::transmute(gc_addr) };

    let mut passes = 0u32;
    let mut last = 0u8;
    while passes < MAX_GC_PASSES {
        passes += 1;
        // SAFETY: as above.
        last = unsafe { shutdown_gc() };
        if last == 0 {
            break;
        }
    }

    if last != 0 {
        tracing::warn!(
            passes,
            "script session shutdown: GC finalizers remained active after pass limit"
        );
    } else if passes > 1 {
        tracing::info!(
            passes,
            "script session shutdown: drained finalizer-rescued GC objects before pool teardown"
        );
    }
    last
}

/// Verifies all retail anchor sites and hooks `+0x29D_FB69` so session shutdown drains pending
/// async script callbacks and loops `ShutdownGC()` until all finalizers finish before `+0x3E0_8E30`
/// tears down the custom script-object pools. Returns `true` when installed.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped for the process and no title thread executes
/// these bytes yet.
pub unsafe fn install(base: usize, size: usize) -> bool {
    for site in ALL_SITES {
        // SAFETY: forwarded from caller.
        if unsafe { matches(base, size, site) } != Patched::Done {
            tracing::warn!(
                what = site.what,
                at = %format_args!("+{:#x}", site.at),
                "script shutdown GC drain: title bytes were not recognized (another build?)"
            );
            return false;
        }
    }

    DRAIN_ASYNC_QUEUE.store(base + DRAIN_ASYNC_QUEUE_RVA, Ordering::Release);
    SHUTDOWN_GC.store(base + SHUTDOWN_GC_RVA, Ordering::Release);

    let hook = drain_session_gc as *const () as usize;
    // SAFETY: `+0x29D_FB69` was verified inside `SHUTDOWN_CONTEXT`, targets are published above,
    // and no title thread runs yet.
    if let Err(error) = unsafe { detour::call_site(base + SHUTDOWN_GC_CALL_RVA, &SHUTDOWN_GC_CALL_BYTES, hook) } {
        tracing::warn!(?error, "script shutdown GC drain: could not hook ShutdownGC call site");
        return false;
    }

    tracing::info!(
        "script shutdown GC drain: draining pending async callbacks and GC finalizers before custom-pool teardown"
    );
    true
}

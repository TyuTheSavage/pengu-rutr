//! Order fix for the title's render-side water disturbers against their per-frame
//! rotation (retail build `1.0.2.1`).
//!
//! **What goes wrong.** The title keeps its water disturbers in two managers
//! (A at `0xA4DC080`, B `0x220760` above it), each with two banks of records and
//! a selector (0/1 toggle) naming the bank writers append to; readers use the
//! other one. Writers append through `0xED0890`, reached from the router's tail
//! jump at `0xED06AA`. Once a frame a job worker rotates both managers
//! (`0x395990`, through the thunk at `0x395980`): it flips both selectors and
//! empties the new write banks, returning while still holding both managers'
//! locks. The render-side water pass (`0xA8DE37` inside `0xA8DDE0`, submitting
//! through `0x8E0B50` at `0xAA453B`, `0xAA49ED`, `0xAA4B0A`) runs on a
//! recording thread before or after that rotation with nothing ordering the two:
//!
//! 1. A pass that runs before its frame's rotation appends into the generation
//!    about to be published with the previous frame's records (doubled frame,
//!    then empty frame).
//! 2. Inside one water pass the title reads the published bank's record count
//!    (`0x62B420`) once under the manager's lock (`0x62AEF0`) and then again at
//!    seven sites without it. A rotation between the reads hands the later
//!    reads another bank's count.
//!
//! **What this does.**
//! 1. Records the water pass submits are copied (`0xB0` bytes read by
//!    `0xED0890`) into a per-thread set instead of being appended immediately.
//!    When the pass returns, the set is committed under both managers' locks
//!    (taken in the rotation's order: A, then B): appended at once if its
//!    frame's rotation has run and the current generation holds no other pass's
//!    set, else held (one set) and replayed when the next rotation returns
//!    while it still holds both locks. Every record still goes through the
//!    title's own `0xED0890`.
//! 2. Inside `0xA8DDE0`, the count read under each manager's lock is cached on
//!    the thread, and subsequent unlocked reads for that manager return the
//!    cached count.
//!
//! Every verified byte sequence and branch target is checked before anything is
//! patched; if anything differs, nothing is written and a warning is logged.
//! Any lock-protocol mismatch or hook panic latches the fix off for the rest of
//! the run so every call falls straight through to the title's own path.

use std::cell::Cell;
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize};
use std::sync::{Mutex, MutexGuard, TryLockError};

/// The two disturber managers, and field offsets inside each.
const MANAGERS: [usize; 2] = [0x0a4d_c080, 0x0a6f_c7e0];
/// The manager's guest lock: a 64-bit word whose high half is the owner's id.
const LOCK: usize = 0x40;
/// Which bank writers append to (0 or 1; readers use the other).
const SELECTOR: usize = 0x9d310;
/// Bank headers: capacity (u32) then count (u32), bank 0 and bank 1.
const BANKS: [usize; 2] = [0x2d2f0, 0x65300];
/// Bytes of a submitted record that `0xED0890` reads (highest read is qword at `0xA0`).
const RECORD: usize = 0xb0;
/// Records one water pass may buffer before committing the prefix and tail under both locks.
const SET_CAP: usize = 128;
/// In the title's TLS block: the owner id written by its lock routine.
const GUEST_ID: usize = 0x1454;
/// Rotations are treated as stopped once this many swaps pass without one.
const STALL_SWAPS: u64 = 2;

const _: () = {
    let mut i = 0;
    while i < MANAGERS.len() {
        assert!((MANAGERS[i] + LOCK).is_multiple_of(8));
        assert!((MANAGERS[i] + SELECTOR).is_multiple_of(4));
        assert!((MANAGERS[i] + BANKS[0] + 4).is_multiple_of(4));
        assert!((MANAGERS[i] + BANKS[1] + 4).is_multiple_of(4));
        i += 1;
    }
    assert!(GUEST_ID.is_multiple_of(4));
};

const PASS_FN: usize = 0x262_3bd0;
const SUBMIT_FN: usize = 0x8e_0b50;
const APPEND_FN: usize = 0xed_0890;
const ROTATE_FN: usize = 0x39_5990;
const SWAP_FN: usize = 0x8d_e430;
const LOCK_FN: usize = 0x4b40;
const UNLOCK_FN: usize = 0x4d9_dab0;
/// The water pass's caller, detoured whole (`push rbx; sub rsp, 0x20`, no RIP-relative bytes).
const WATER_PASS_OUTER_FN: usize = 0xa8_dde0;
const WATER_PASS_DISPLACED: [u8; 5] = [0x53, 0x48, 0x83, 0xec, 0x20];
/// The published bank's record count, `count(manager) -> i32`.
const COUNT_FN: usize = 0x62_b420;
const COUNT_PROLOGUE: [u8; 9] = [0x56, 0x53, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xce];

/// A 5-byte direct `call` (`E8`) or `jmp` (`E9`) site replaced by a hook.
#[derive(Clone, Copy, Debug)]
struct Site {
    at: usize,
    bytes: [u8; 5],
    to: usize,
}

impl Site {
    const fn decoded(&self) -> usize {
        let b = self.bytes;
        let rel = i32::from_le_bytes([b[1], b[2], b[3], b[4]]);
        (self.at as i64 + 5 + rel as i64) as usize
    }
}

const fn site(at: usize, bytes: [u8; 5], to: usize) -> Site {
    Site { at, bytes, to }
}

const PASS_SITE: Site = site(0x0a8_de37, [0xe8, 0x94, 0x5d, 0xb9, 0x01], PASS_FN);
const SUBMIT_SITES: [Site; 3] = [
    site(0x0aa_453b, [0xe8, 0x10, 0xc6, 0xe3, 0xff], SUBMIT_FN),
    site(0x0aa_49ed, [0xe8, 0x5e, 0xc1, 0xe3, 0xff], SUBMIT_FN),
    site(0x0aa_4b0a, [0xe8, 0x41, 0xc0, 0xe3, 0xff], SUBMIT_FN),
];
const SWAP_SITE: Site = site(0x08d_e424, [0xe8, 0x07, 0x00, 0x00, 0x00], SWAP_FN);
const ROUTE_TAIL: Site = site(0x0ed_06aa, [0xe9, 0xe1, 0x01, 0x00, 0x00], APPEND_FN);
const ROTATE_TAIL: Site = site(0x039_5984, [0xe9, 0x07, 0x00, 0x00, 0x00], ROTATE_FN);
const COUNT_LOCKED_SITE: Site = site(0x062_aef0, [0xe8, 0x2b, 0x05, 0x00, 0x00], COUNT_FN);
const COUNT_UNLOCKED_SITES: [Site; 7] = [
    site(0x062_ad32, [0xe8, 0xe9, 0x06, 0x00, 0x00], COUNT_FN),
    site(0x088_cf4a, [0xe8, 0xd1, 0xe4, 0xd9, 0xff], COUNT_FN),
    site(0x153_4db0, [0xe8, 0x6b, 0x66, 0x0f, 0xff], COUNT_FN),
    site(0x0aa_3aaa, [0xe8, 0x71, 0x79, 0xb8, 0xff], COUNT_FN),
    site(0x1fe_3b4e, [0xe8, 0xcd, 0x78, 0x64, 0xfe], COUNT_FN),
    site(0x0d3_0f0e, [0xe8, 0x0d, 0xa5, 0x8f, 0xff], COUNT_FN),
    site(0x0d3_0fcf, [0xe8, 0x4c, 0xa4, 0x8f, 0xff], COUNT_FN),
];

fn sites() -> impl Iterator<Item = Site> {
    [PASS_SITE, SWAP_SITE, ROUTE_TAIL, ROTATE_TAIL, COUNT_LOCKED_SITE]
        .into_iter()
        .chain(SUBMIT_SITES)
        .chain(COUNT_UNLOCKED_SITES)
}

/// The lock routine's `mov rax, gs:[0x58]` at `0x4B52`, rewritten by the loader
/// to `call thunk; nop4` whenever the title image gets a nonzero TLS index.
const LOCK_TLS_LOAD_AT: usize = 0x4b52;
const LOCK_TLS_LOAD_RAW: [u8; 9] = [0x65, 0x48, 0x8b, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00];
const LOCK_TLS_LOAD_NOP4: [u8; 4] = [0x0f, 0x1f, 0x40, 0x00];

fn tls_load_matches(got: &[u8], redirected: bool) -> bool {
    if redirected {
        got.len() == LOCK_TLS_LOAD_RAW.len() && got[0] == 0xe8 && got[5..9] == LOCK_TLS_LOAD_NOP4
    } else {
        got == LOCK_TLS_LOAD_RAW
    }
}

/// Verified retail 1.0.2.1 byte sequences checked before any hook is written.
const VERIFY: [(usize, &[u8], &str); 16] = [
    (0x39_5980, &[0x48, 0x8b, 0x49, 0x38], "the rotation thunk's manager A"),
    (
        ROTATE_FN,
        &[0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xce, 0x48, 0x83, 0xc1, 0x40],
        "the rotation's lock of A",
    ),
    (0x39_59b2, &[0x48, 0x8d, 0xbe, 0x60, 0x07, 0x22, 0x00], "the rotation's B = A + 0x220760"),
    (0x39_59e0, &[0x8b, 0x81, 0x10, 0xd3, 0x09, 0x00], "the selector flip"),
    (0x39_5a15, &[0x48, 0x69, 0xc0, 0x10, 0x80, 0x03, 0x00], "the bank stride"),
    (
        0x39_5a1c,
        &[0x48, 0xc7, 0x84, 0x06, 0xf0, 0xd2, 0x02, 0x00, 0x00, 0x04, 0x00, 0x00],
        "the new write bank's reset",
    ),
    (
        0x39_5a30,
        &[0x89, 0xc8, 0xc1, 0xe9, 0x1f, 0x01, 0xc1, 0x83, 0xe1, 0xfe, 0x29, 0xc8, 0xc3],
        "the bank of a selector",
    ),
    (0xed_08fb, &[0x48, 0x8d, 0x71, 0x40], "the append's lock at +0x40"),
    (0xed_0921, &[0x42, 0x8b, 0x84, 0x37, 0xf4, 0xd2, 0x02, 0x00], "the append's count at +4"),
    (
        0xed_0a40,
        &[0x8b, 0x48, 0x04, 0x8d, 0x51, 0x01, 0x48, 0x69, 0xc9, 0xe0, 0x00, 0x00, 0x00, 0x89, 0x50, 0x04],
        "the append's count increment",
    ),
    (LOCK_FN, &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53], "the lock routine"),
    (
        0x4b5b,
        &[0x48, 0x89, 0xce, 0x48, 0x8b, 0x00, 0x8b, 0xb8, 0x54, 0x14, 0x00, 0x00],
        "the lock's owner id at TLS +0x1454",
    ),
    (
        0x4b70,
        &[0x48, 0x89, 0xd8, 0x48, 0xc1, 0xe8, 0x20, 0x39, 0xc7],
        "the lock owner in the high half",
    ),
    (UNLOCK_FN, &[0x48, 0x8b, 0x01, 0xff, 0x49, 0x10, 0x75, 0x2a], "the unlock routine"),
    (COUNT_FN, &COUNT_PROLOGUE, "the count routine"),
    (WATER_PASS_OUTER_FN, &WATER_PASS_DISPLACED, "the water pass's caller"),
];

// ---------------------------------------------------------------------------
// Pure ordering logic (no guest memory).

/// What a closed pass's buffered set should do under both locks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum End {
    /// Append now: the current generation belongs to this pass.
    Now,
    /// Hold the set and replay it when the next rotation returns.
    Defer,
    /// Append now in the title's own order.
    Native(Why),
    /// Rotations have stopped: append now (after any waiting set).
    Stalled { flush_waiting: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Why {
    Unsynced,
    Overflow,
    Extra,
    Off,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rotated {
    Idle,
    Replay,
    ReplayStale,
    FlushForeign,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OverflowWrite {
    generation: u64,
    flush_waiting: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Waiting {
    pass: u64,
    began: u64,
}

/// One generation per rotation; at most one pass's set per generation; at most
/// one waiting set.
#[derive(Debug)]
struct Ledger {
    rotations: u64,
    rotated_at: u64,
    owner: u64,
    waiting: Option<Waiting>,
    selectors: [u32; 2],
}

impl Ledger {
    const fn new() -> Self {
        Self { rotations: 0, rotated_at: 0, owner: 0, waiting: None, selectors: [0; 2] }
    }

    fn overflow_write(&mut self, pass: u64, swaps: u64) -> OverflowWrite {
        if self.rotations == 0 {
            return OverflowWrite { generation: 0, flush_waiting: false };
        }
        if swaps >= self.rotated_at.saturating_add(STALL_SWAPS) {
            self.owner = 0;
            return OverflowWrite {
                generation: self.rotations,
                flush_waiting: self.waiting.take().is_some(),
            };
        }
        if self.owner == 0 {
            self.owner = pass;
        }
        OverflowWrite { generation: self.rotations, flush_waiting: false }
    }

    fn pass_end(&mut self, pass: u64, began: u64, swaps: u64, overflow_gen: Option<u64>) -> End {
        if self.rotations == 0 {
            return End::Native(Why::Unsynced);
        }
        if swaps >= self.rotated_at.saturating_add(STALL_SWAPS) {
            self.owner = 0;
            return End::Stalled { flush_waiting: self.waiting.take().is_some() };
        }
        if let Some(written) = overflow_gen {
            if written == self.rotations && self.owner == 0 {
                self.owner = pass;
            }
            return End::Native(Why::Overflow);
        }
        let early = self.rotated_at < began;
        if !early && (self.owner == 0 || self.owner == pass) {
            self.owner = pass;
            return End::Now;
        }
        if self.waiting.is_none() {
            self.waiting = Some(Waiting { pass, began });
            return End::Defer;
        }
        End::Native(Why::Extra)
    }

    fn rotated(&mut self, swaps: u64, selectors: [u32; 2]) -> Rotated {
        let first = self.rotations == 0;
        let flipped = selectors[0] == self.selectors[0] ^ 1 && selectors[1] == self.selectors[1] ^ 1;
        self.rotations = self.rotations.saturating_add(1);
        self.rotated_at = swaps;
        self.selectors = selectors;
        self.owner = 0;
        let Some(waiting) = self.waiting.take() else {
            return Rotated::Idle;
        };
        if !first && !flipped {
            return Rotated::FlushForeign;
        }
        self.owner = waiting.pass;
        if swaps > waiting.began.saturating_add(1) { Rotated::ReplayStale } else { Rotated::Replay }
    }
}

// ---------------------------------------------------------------------------
// Pure reader-count cache (no guest memory).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Manager {
    A = 0,
    B = 1,
}

impl Manager {
    const BOTH: [Manager; 2] = [Manager::A, Manager::B];

    fn index(self) -> usize {
        self as usize
    }
}

/// Published-bank record counts read under each manager's lock during one pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReaderCache {
    active: bool,
    staged: [Option<i32>; 2],
}

impl ReaderCache {
    const IDLE: Self = Self { active: false, staged: [None; 2] };
    const ENTERED: Self = Self { active: true, staged: [None; 2] };

    fn record(&mut self, manager: Manager, count: i32) {
        if self.active {
            self.staged[manager.index()] = Some(count);
        }
    }

    fn resolve(&self, manager: Manager, live: i32) -> i32 {
        match self.staged[manager.index()] {
            Some(staged) if self.active => staged,
            _ => live,
        }
    }
}

// ---------------------------------------------------------------------------
// Guest state & synchronization gate.

static BASE: AtomicUsize = AtomicUsize::new(0);
static WATER_PASS_ORIG: AtomicUsize = AtomicUsize::new(0);
static PASSES: AtomicU64 = AtomicU64::new(0);
static SWAPS: AtomicU64 = AtomicU64::new(0);

/// A copy of one submitted record. `0xED0890` uses aligned 16-byte loads.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Record([u8; RECORD]);

struct Entry {
    manager: Manager,
    record: Record,
}

const _: () = assert!(std::mem::align_of::<Record>() == 16);
const _: () = assert!(std::mem::offset_of!(Entry, record).is_multiple_of(16));

struct Set {
    pass: u64,
    began: u64,
    overflow: bool,
    written_gen: Option<u64>,
    entries: Vec<Entry>,
}

impl Set {
    fn new() -> Box<Self> {
        Box::new(Self {
            pass: 0,
            began: 0,
            overflow: false,
            written_gen: None,
            entries: Vec::with_capacity(SET_CAP),
        })
    }

    fn reset(&mut self, pass: u64, began: u64) {
        self.pass = pass;
        self.began = began;
        self.overflow = false;
        self.written_gen = None;
        self.entries.clear();
    }
}

thread_local! {
    static STAGE: Cell<Option<Box<Set>>> = const { Cell::new(None) };
    static OPEN: Cell<bool> = const { Cell::new(false) };
    static INPUT: Cell<usize> = const { Cell::new(0) };
    static READER_CACHE: Cell<ReaderCache> = const { Cell::new(ReaderCache::IDLE) };
}

struct State {
    ledger: Ledger,
    spare: Option<Box<Set>>,
}

const BIT_ACTIVE: u8 = 1 << 0;
const BIT_WAITING: u8 = 1 << 1;
const BIT_DROP_COUNTED: u8 = 1 << 2;

/// Non-blocking gate protecting [`State`]. Lock order is always guest manager
/// locks (A, then B) -> `state` (via `try_lock`), and callers drop the guard
/// before invoking any title append.
struct SharedGate {
    state: Mutex<State>,
    status: AtomicU8,
}

impl SharedGate {
    const fn new() -> Self {
        Self {
            state: Mutex::new(State { ledger: Ledger::new(), spare: None }),
            status: AtomicU8::new(0),
        }
    }

    fn is_active(&self) -> bool {
        (self.status.load(Acquire) & BIT_ACTIVE) != 0
    }

    fn activate(&self) {
        let _ = self.status.try_update(AcqRel, Acquire, |cur| Some(cur | BIT_ACTIVE));
    }

    fn enter(&self, owns_locks: bool) -> Option<SharedGuard<'_>> {
        if !owns_locks {
            self.latch_off("the title's manager locks are not held as verified");
            return None;
        }
        match self.state.try_lock() {
            Ok(guard) => Some(SharedGuard { gate: self, guard, _not_send: PhantomData }),
            Err(TryLockError::WouldBlock) => {
                self.latch_off("its shared state was entered twice");
                None
            }
            Err(TryLockError::Poisoned(_)) => {
                self.latch_off("its shared state was poisoned by a panicked hook");
                None
            }
        }
    }

    fn latch_off(&self, why: &str) {
        let mut latched_now = false;
        let mut dropped_now = false;
        let _ = self.status.try_update(AcqRel, Acquire, |cur| {
            latched_now = (cur & BIT_ACTIVE) != 0;
            let mut next = cur & !BIT_ACTIVE;
            dropped_now = (next & BIT_WAITING) != 0 && (next & BIT_DROP_COUNTED) == 0;
            if dropped_now {
                next |= BIT_DROP_COUNTED;
            }
            Some(next)
        });
        if latched_now {
            tracing::warn!(
                "water order: {why}; off for the rest of this run, every water disturber takes the title's own path"
            );
        }
        if dropped_now {
            tracing::warn!(
                "water order: one held set of water disturbers was dropped when the switch went off"
            );
        }
    }

    fn try_return_spare(&self, spare: Box<Set>) {
        if let Ok(mut guard) = self.state.try_lock()
            && guard.spare.is_none()
        {
            guard.spare = Some(spare);
        }
    }
}

struct SharedGuard<'a> {
    gate: &'a SharedGate,
    guard: MutexGuard<'a, State>,
    _not_send: PhantomData<*const ()>,
}

impl SharedGuard<'_> {
    fn state(&mut self) -> &mut State {
        &mut self.guard
    }
}

impl Drop for SharedGuard<'_> {
    fn drop(&mut self) {
        let waiting = self.guard.ledger.waiting.is_some();
        let mut dropped_now = false;
        let _ = self.gate.status.try_update(AcqRel, Acquire, |cur| {
            let mut next = if waiting { cur | BIT_WAITING } else { cur & !BIT_WAITING };
            dropped_now = waiting && (next & BIT_ACTIVE) == 0 && (next & BIT_DROP_COUNTED) == 0;
            if dropped_now {
                next |= BIT_DROP_COUNTED;
            }
            Some(next)
        });
        if dropped_now {
            tracing::warn!(
                "water order: one held set of water disturbers was dropped when the switch went off"
            );
        }
    }
}

static SHARED: SharedGate = SharedGate::new();

fn enter_shared(id: u32) -> Option<SharedGuard<'static>> {
    SHARED.enter(owns(Manager::A, id) && owns(Manager::B, id))
}

fn guarded<R>(f: impl FnOnce() -> R) -> Option<R> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(r) => Some(r),
        Err(_) => {
            SHARED.latch_off("a hook panicked");
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Guest calls (Win64 ABI).

type Title1 = unsafe extern "win64" fn(usize) -> usize;
type Title2 = unsafe extern "win64" fn(usize, usize) -> usize;
type Title4 = unsafe extern "win64" fn(usize, usize, usize, usize) -> usize;
type CountFn = unsafe extern "win64" fn(usize) -> i32;

fn base() -> usize {
    BASE.load(Acquire)
}

fn manager(m: Manager) -> usize {
    base() + MANAGERS[m.index()]
}

fn manager_at(addr: usize) -> Option<Manager> {
    Manager::BOTH.into_iter().find(|&m| manager(m) == addr)
}

fn lock_of(m: Manager) -> usize {
    manager(m) + LOCK
}

fn call1(rva: usize, a: usize) -> usize {
    // SAFETY: `rva` was verified before `BASE` was stored; Win64 ABI matches the title.
    unsafe { std::mem::transmute::<usize, Title1>(base() + rva)(a) }
}

fn call4(rva: usize, a: usize, b: usize, c: usize, d: usize) -> usize {
    // SAFETY: `rva` was verified before `BASE` was stored; Win64 ABI matches the title.
    unsafe { std::mem::transmute::<usize, Title4>(base() + rva)(a, b, c, d) }
}

fn append(m: usize, record: usize) -> usize {
    // SAFETY: `APPEND_FN` reads only `rcx` (manager) and `rdx` (16-byte aligned record).
    unsafe { std::mem::transmute::<usize, Title2>(base() + APPEND_FN)(m, record) }
}

fn count_of(m: usize) -> i32 {
    // SAFETY: `COUNT_FN` reads only `rcx` (manager) and returns `i32`.
    unsafe { std::mem::transmute::<usize, CountFn>(base() + COUNT_FN)(m) }
}

fn load_u32(addr: usize) -> u32 {
    // SAFETY: 4-aligned field inside the mapped title image or TLS block.
    unsafe { AtomicU32::from_ptr(addr as *mut u32) }.load(Relaxed)
}

fn load_u64(addr: usize) -> u64 {
    // SAFETY: 8-aligned field inside the mapped title image.
    unsafe { AtomicU64::from_ptr(addr as *mut u64) }.load(Relaxed)
}

fn selector(m: Manager) -> u32 {
    load_u32(manager(m) + SELECTOR)
}

fn guest_id() -> u32 {
    pengvin_loader::title_tls_block().map_or(0, |block| load_u32(block + GUEST_ID))
}

fn owns(m: Manager, id: u32) -> bool {
    id != 0 && id != u32::MAX && (load_u64(lock_of(m)) >> 32) as u32 == id
}

/// Both managers' guest locks taken A then B and released B then A.
struct TitleLocks(());

impl TitleLocks {
    fn take() -> Self {
        call1(LOCK_FN, lock_of(Manager::A));
        call1(LOCK_FN, lock_of(Manager::B));
        Self(())
    }
}

impl Drop for TitleLocks {
    fn drop(&mut self) {
        call1(UNLOCK_FN, lock_of(Manager::B));
        call1(UNLOCK_FN, lock_of(Manager::A));
    }
}

fn commit(set: &Set) {
    for entry in &set.entries {
        append(manager(entry.manager), entry.record.0.as_ptr() as usize);
    }
}

fn flush_waiting_set(mut waiting: Box<Set>) {
    commit(&waiting);
    waiting.entries.clear();
    SHARED.try_return_spare(waiting);
}

fn emptied(mut set: Box<Set>) -> Box<Set> {
    set.entries.clear();
    set.overflow = false;
    set.written_gen = None;
    set
}

// ---------------------------------------------------------------------------
// Pass lifecycle.

struct OpenPass(());

impl Drop for OpenPass {
    fn drop(&mut self) {
        OPEN.set(false);
    }
}

fn open_pass() -> Option<OpenPass> {
    if !SHARED.is_active() || OPEN.get() {
        return None;
    }
    let pass = PASSES.fetch_add(1, Relaxed) + 1;
    let began = SWAPS.load(Relaxed);
    let mut set = STAGE.try_with(Cell::take).ok()?.unwrap_or_else(Set::new);
    set.reset(pass, began);
    STAGE.try_with(|s| s.set(Some(set))).ok()?;
    OPEN.set(true);
    Some(OpenPass(()))
}

fn close_pass(open: OpenPass) {
    drop(open);
    let Ok(Some(set)) = STAGE.try_with(Cell::take) else {
        return;
    };
    let keep = if set.entries.is_empty() && !set.overflow { Some(set) } else { end(set) };
    let _ = STAGE.try_with(|s| s.set(keep));
}

fn end(set: Box<Set>) -> Option<Box<Set>> {
    let _locks = TitleLocks::take();
    let swaps = SWAPS.load(Relaxed);
    let Some(mut shared) = enter_shared(guest_id()) else {
        commit(&set);
        return Some(emptied(set));
    };
    let end = if SHARED.is_active() {
        shared.state().ledger.pass_end(set.pass, set.began, swaps, set.written_gen)
    } else {
        End::Native(Why::Off)
    };
    let (to_flush, to_commit, keep) = match end {
        End::Defer => (None, None, shared.state().spare.replace(set).map(emptied)),
        End::Stalled { flush_waiting } => {
            let waiting = flush_waiting.then(|| shared.state().spare.take()).flatten();
            (waiting, Some(set), None)
        }
        End::Now | End::Native(_) => (None, Some(set), None),
    };
    drop(shared);
    if let Some(waiting) = to_flush {
        flush_waiting_set(waiting);
    }
    if let Some(set) = to_commit {
        commit(&set);
        Some(emptied(set))
    } else {
        keep
    }
}

struct OverflowInput {
    manager: Manager,
    record: usize,
    swaps: u64,
}

fn flush_overflow<C>(
    ctx: &mut C,
    set: &mut Set,
    input: OverflowInput,
    enter_ledger: impl FnOnce(&mut C, u64, u64) -> OverflowWrite,
    flush_waiting: impl FnOnce(&mut C),
    flush_prefix: impl FnOnce(&mut C, &Set),
    flush_one: impl FnOnce(&mut C, Manager, usize),
) {
    let step = enter_ledger(ctx, set.pass, input.swaps);
    if step.flush_waiting {
        flush_waiting(ctx);
    }
    if !set.entries.is_empty() {
        flush_prefix(ctx, set);
        set.entries.clear();
    }
    flush_one(ctx, input.manager, input.record);
    set.overflow = true;
    set.written_gen = Some(step.generation);
}

fn keep(set: &mut Set, manager_id: Manager, record: usize) -> bool {
    if !set.overflow && set.entries.len() < SET_CAP {
        // SAFETY: `record` is the record currently being submitted on this thread.
        let bytes = unsafe { (record as *const [u8; RECORD]).read_unaligned() };
        set.entries.push(Entry { manager: manager_id, record: Record(bytes) });
        return true;
    }
    let _locks = TitleLocks::take();
    let swaps = SWAPS.load(Relaxed);
    let Some(mut shared) = enter_shared(guest_id()) else {
        if !set.entries.is_empty() {
            commit(set);
            set.entries.clear();
        }
        set.overflow = true;
        return false;
    };
    if !SHARED.is_active() {
        drop(shared);
        if !set.entries.is_empty() {
            commit(set);
            set.entries.clear();
        }
        set.overflow = true;
        return false;
    }
    let mut waiting: Option<Box<Set>> = None;
    flush_overflow(
        &mut waiting,
        set,
        OverflowInput { manager: manager_id, record, swaps },
        |w, pass, sw| {
            let step = shared.state().ledger.overflow_write(pass, sw);
            if step.flush_waiting {
                *w = shared.state().spare.take();
            }
            drop(shared);
            step
        },
        |w| {
            if let Some(waiting) = w.take() {
                flush_waiting_set(waiting);
            }
        },
        |_, prefix| commit(prefix),
        |_, m, r| {
            append(manager(m), r);
        },
    );
    true
}

fn stage(m: usize, record: usize) -> bool {
    if record == 0 || !OPEN.get() || INPUT.get() != record || !SHARED.is_active() {
        return false;
    }
    let Some(manager_id) = manager_at(m) else {
        return false;
    };
    let Ok(Some(mut set)) = STAGE.try_with(Cell::take) else {
        return false;
    };
    let kept = keep(&mut set, manager_id, record);
    let _ = STAGE.try_with(|s| s.set(Some(set)));
    kept
}

fn rotated(m: usize) {
    if !SHARED.is_active() || manager_at(m) != Some(Manager::A) {
        return;
    }
    let swaps = SWAPS.load(Relaxed);
    let selectors = [selector(Manager::A), selector(Manager::B)];
    let Some(mut shared) = enter_shared(guest_id()) else {
        return;
    };
    let action = shared.state().ledger.rotated(swaps, selectors);
    let waiting = (action != Rotated::Idle).then(|| shared.state().spare.take()).flatten();
    drop(shared);
    if let Some(waiting) = waiting {
        flush_waiting_set(waiting);
    }
}

struct ReaderScope(ReaderCache);

impl ReaderScope {
    fn enter() -> Self {
        Self(READER_CACHE.replace(ReaderCache::ENTERED))
    }
}

impl Drop for ReaderScope {
    fn drop(&mut self) {
        READER_CACHE.set(self.0);
    }
}

struct InputScope(usize);

impl InputScope {
    fn enter(record: usize) -> Self {
        Self(INPUT.replace(record))
    }
}

impl Drop for InputScope {
    fn drop(&mut self) {
        INPUT.set(self.0);
    }
}

// ---------------------------------------------------------------------------
// Hooks (Win64 ABI).

extern "win64" fn pass(a: usize, b: usize, c: usize, d: usize) -> usize {
    let open = guarded(open_pass).flatten();
    let r = call4(PASS_FN, a, b, c, d);
    if let Some(open) = open {
        guarded(move || close_pass(open));
    }
    r
}

extern "win64" fn submit(record: usize, b: usize, c: usize, d: usize) -> usize {
    let _input = InputScope::enter(record);
    call4(SUBMIT_FN, record, b, c, d)
}

extern "win64" fn route(m: usize, record: usize) -> usize {
    if guarded(|| stage(m, record)).unwrap_or(false) {
        return 0;
    }
    append(m, record)
}

extern "win64" fn rotate(a: usize, b: usize, c: usize, d: usize) -> usize {
    let r = call4(ROTATE_FN, a, b, c, d);
    guarded(|| rotated(a));
    r
}

extern "win64" fn swap(a: usize, b: usize, c: usize, d: usize) -> usize {
    let r = call4(SWAP_FN, a, b, c, d);
    SWAPS.fetch_add(1, Relaxed);
    r
}

extern "win64" fn water_pass_outer(a: usize) -> usize {
    let scope = SHARED.is_active().then(ReaderScope::enter);
    // SAFETY: `detour` stores the trampoline with Release before patching the entry.
    let r = unsafe { std::mem::transmute::<usize, Title1>(WATER_PASS_ORIG.load(Acquire))(a) };
    drop(scope);
    r
}

extern "win64" fn count_locked(m: usize) -> i32 {
    let count = count_of(m);
    if SHARED.is_active()
        && let Some(manager_id) = manager_at(m)
    {
        let mut cache = READER_CACHE.get();
        cache.record(manager_id, count);
        READER_CACHE.set(cache);
    }
    count
}

extern "win64" fn count_unlocked(m: usize) -> i32 {
    let live = count_of(m);
    if !SHARED.is_active() {
        return live;
    }
    let Some(manager_id) = manager_at(m) else {
        return live;
    };
    READER_CACHE.get().resolve(manager_id, live)
}

// ---------------------------------------------------------------------------
// Verification & installation.

/// Checks every verified retail 1.0.2.1 byte sequence before writing any hook.
///
/// # Safety
/// The retail 1.0.2.1 image must be mapped and readable at `base`.
unsafe fn checks(base: usize) -> Result<(), String> {
    let tls_redirected = pengvin_loader::title_tls_index().is_some_and(|i| i != 0);
    // SAFETY: caller guarantees the mapped image covers every verified offset.
    checks_with(tls_redirected, |at, len| {
        Some(unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) })
    })
}

fn checks_with<'a>(
    tls_redirected: bool,
    mut bytes: impl FnMut(usize, usize) -> Option<&'a [u8]>,
) -> Result<(), String> {
    for (at, want, what) in VERIFY {
        if bytes(at, want.len()) != Some(want) {
            return Err(format!("{what} at title+{at:#x} is not as verified"));
        }
    }
    if !bytes(LOCK_TLS_LOAD_AT, LOCK_TLS_LOAD_RAW.len())
        .is_some_and(|got| tls_load_matches(got, tls_redirected))
    {
        return Err(format!("the lock's TLS load at title+{LOCK_TLS_LOAD_AT:#x} is not as verified"));
    }
    for site in sites() {
        if bytes(site.at, 5) != Some(&site.bytes[..]) || site.decoded() != site.to {
            return Err(format!(
                "the branch at title+{:#x} is not the one to title+{:#x}",
                site.at, site.to
            ));
        }
    }
    Ok(())
}

/// Replaces a 5-byte `jmp` (`E9`) tail-jump site with a jump to `hook`.
///
/// # Safety
/// `target` holds `old` (a 5-byte `E9` jump) and no thread executes it yet.
unsafe fn jmp_site(target: usize, old: &[u8; 5], hook: usize) -> Result<(), pengvin_loader::detour::DetourError> {
    if old[0] != 0xe9 {
        return Err(pengvin_loader::detour::DetourError::OtherCode(target));
    }
    let new = if let Some(jump) = pengvin_loader::near::jump(target, hook) {
        jump
    } else {
        // SAFETY: stub lives in fresh near memory, unused until patched below.
        unsafe {
            pengvin_loader::near::emit_near_stub("a hooked tail jump", target, |_| {
                Some(pengvin_loader::near::absolute_jump(hook).to_vec())
            })
        }
        .ok_or(pengvin_loader::detour::DetourError::NoRoom(target, hook))?
    };
    // SAFETY: forwarded from caller.
    unsafe { pengvin_loader::detour::patch(target, old, &new) }
}

/// # Safety
/// As `call_site` / `jmp_site`; `hook` matches the callee signature of `site.to`.
unsafe fn take_over(base: usize, site: Site, hook: usize) -> Result<(), pengvin_loader::detour::DetourError> {
    // SAFETY: forwarded from caller.
    unsafe {
        if site.bytes[0] == 0xe9 {
            jmp_site(base + site.at, &site.bytes, hook)
        } else {
            pengvin_loader::detour::call_site(base + site.at, &site.bytes, hook)
        }
    }
}

/// # Safety
/// `base` passed `checks` and no title thread is executing yet.
unsafe fn place(base: usize) -> Result<(), pengvin_loader::detour::DetourError> {
    // SAFETY: verified sites with matching Win64 hook signatures; single-threaded init.
    unsafe {
        pengvin_loader::detour::detour(
            base + WATER_PASS_OUTER_FN,
            &WATER_PASS_DISPLACED,
            &[],
            water_pass_outer as *const () as usize,
            &WATER_PASS_ORIG,
        )?;
        take_over(base, COUNT_LOCKED_SITE, count_locked as *const () as usize)?;
        for site in COUNT_UNLOCKED_SITES {
            take_over(base, site, count_unlocked as *const () as usize)?;
        }
        take_over(base, PASS_SITE, pass as *const () as usize)?;
        for site in SUBMIT_SITES {
            take_over(base, site, submit as *const () as usize)?;
        }
        take_over(base, SWAP_SITE, swap as *const () as usize)?;
        take_over(base, ROUTE_TAIL, route as *const () as usize)?;
        take_over(base, ROTATE_TAIL, rotate as *const () as usize)
    }
}

/// Installs the water disturber ordering fix for retail build `1.0.2.1` mapped
/// at `base`. Should be called before title threads start executing.
///
/// If any verified byte sequence or branch target differs, nothing is written
/// and a warning is logged.
/// # Safety
/// `base` must point to the mapped retail `1.0.2.1` image and no title thread
/// may be executing yet.
pub unsafe fn install(base: usize) {
    // SAFETY: caller installs on the mapped retail 1.0.2.1 image before title threads run.
    if let Err(why) = unsafe { checks(base) } {
        tracing::warn!("water order: left out, nothing placed: {why}");
        return;
    }
    // Release: pairs with `base()` Acquire loads before any hook is patched in.
    BASE.store(base, Release);
    // SAFETY: `checks(base)` passed above; no title thread runs yet.
    match unsafe { place(base) } {
        Ok(()) => {
            SHARED.activate();
            tracing::info!(
                "water order: on for build 1.0.2.1: disturber writes ordered across rotation, unlocked count reads held steady"
            );
        }
        Err(e) => {
            tracing::warn!("water order: a hook could not be placed ({e}); installed hooks pass through");
        }
    }
}

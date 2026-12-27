//! Title pages in memory the CPU writes fast and reads far too slowly, such as a card's.
//!
//! Such a page waits in its spot. Where the title reads it, a small page of RAM is filled from it and shown to be read
//! only, so just what is read is copied. A write moves the page itself to the title's address, over those copies,
//! and it goes back once it has not been written for a while.

use std::cell::Cell;
use std::ffi::c_void;
use std::io;
use std::ops::Range;
use std::sync::{Once, OnceLock};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use libc::{SIGBUS, SIGSEGV, c_int, siginfo_t, ucontext_t};

use super::dirty::{is_open, kernel};
use super::{Access, Mapping, PAGE};
use crate::clock::{Deadline, monotonic};
use crate::fault::{self, Order};
use crate::futex;

pub const UNIT: usize = 64 << 10;

/// An entry is the unit's spot and these.
const LOCKED: u64 = 1;
const HERE: u64 = 1 << 1;
const AGE: u64 = 1 << 2;
const AGED: u64 = 3 * AGE;
/// How many ask that the title reads the unit itself, as the card may write it.
const DIRECT_ONE: u64 = 1 << 4;
const DIRECT: u64 = 0xfff0;
const SPOT: u64 = !(UNIT as u64 - 1);

const LOOK: Duration = Duration::from_millis(500);
/// The most units one step moves, all locked meanwhile.
const RUN: usize = 32;
const SWEEP: Duration = Duration::from_millis(16);
const MOST_WRITTEN: u32 = 8192;

struct Far {
    at: Range<usize>,
    /// Where the card has the same units.
    twin: usize,
    entries: &'static [AtomicU64],
    written: &'static [AtomicU32],
    units: &'static [AtomicU64],
    kept: usize,
}

struct Writers {
    on: fn() -> bool,
    code: Vec<Range<usize>>,
}

static FAR: OnceLock<Far> = OnceLock::new();
static FILLED: AtomicUsize = AtomicUsize::new(0);
static MOVED: AtomicUsize = AtomicUsize::new(0);
static WRITERS: OnceLock<Writers> = OnceLock::new();
static WRITTEN: AtomicU32 = AtomicU32::new(0);
static OPENED: AtomicU64 = AtomicU64::new(0);
static TOLD: AtomicU64 = AtomicU64::new(0);
static FOUND: AtomicU64 = AtomicU64::new(0);
static FAULT_NS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Work {
    pub filled_pages: u64,
    pub moved_units: u64,
    pub opened_pages: u64,
    pub told_bytes: u64,
    pub found_bytes: u64,
    pub fault_ns: u64,
}

impl Work {
    pub fn since(self, before: Self) -> Self {
        Self {
            filled_pages: self.filled_pages.saturating_sub(before.filled_pages),
            moved_units: self.moved_units.saturating_sub(before.moved_units),
            opened_pages: self.opened_pages.saturating_sub(before.opened_pages),
            told_bytes: self.told_bytes.saturating_sub(before.told_bytes),
            found_bytes: self.found_bytes.saturating_sub(before.found_bytes),
            fault_ns: self.fault_ns.saturating_sub(before.fault_ns),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Standing {
    pub written_units: u64,
    pub direct_units: u64,
    pub written_pages: u64,
}

pub fn work() -> Option<Work> {
    FAR.get()?;
    let [filled, moved] = counts();
    Some(Work {
        filled_pages: filled as u64,
        moved_units: moved as u64,
        opened_pages: OPENED.load(Ordering::Relaxed),
        told_bytes: TOLD.load(Ordering::Relaxed),
        found_bytes: FOUND.load(Ordering::Relaxed),
        fault_ns: FAULT_NS.load(Ordering::Relaxed),
    })
}

pub fn standing() -> Option<Standing> {
    let far = FAR.get()?;
    let mut out = Standing { written_pages: u64::from(WRITTEN.load(Ordering::Relaxed)), ..Standing::default() };
    for entry in far.entries {
        let now = entry.load(Ordering::Relaxed);
        if now & HERE != 0 {
            *if now & DIRECT != 0 { &mut out.direct_units } else { &mut out.written_units } += 1;
        }
    }
    Some(out)
}

pub fn keep_writes(on: fn() -> bool, code: Vec<Range<usize>>) {
    let _ = WRITERS.set(Writers { on, code });
}

/// Pages of RAM filled for a read, and units moved for a write, so far.
pub fn counts() -> [usize; 2] {
    [&FILLED, &MOVED].map(|n| n.load(Ordering::Relaxed))
}

/// Has units lent in `at`, which the card has at `twin`, read through RAM where [`read_through`] says so. Once.
pub fn cover(at: Range<usize>, twin: usize) -> Result<(), String> {
    let said = |why: io::Error| why.to_string();
    kernel::filled().map_err(said)?;
    let bytes = (at.len() / UNIT * size_of::<AtomicU64>()).next_multiple_of(PAGE);
    let entries = std::mem::ManuallyDrop::new(Mapping::anonymous(bytes, Access::ReadWrite).map_err(said)?);
    // SAFETY: a zeroed mapping of that many words, kept for the life of the process.
    let entries = unsafe { std::slice::from_raw_parts(entries.addr() as *const AtomicU64, at.len() / UNIT) };
    let held = |bytes: usize| {
        let made = Mapping::anonymous(bytes.next_multiple_of(PAGE), Access::ReadWrite).map_err(said)?;
        Ok::<_, String>(std::mem::ManuallyDrop::new(made).addr())
    };
    let count = at.len() / UNIT;
    let written = held(count * size_of::<AtomicU32>())?;
    let units = held(count.div_ceil(64) * size_of::<AtomicU64>())?;
    let written = unsafe { std::slice::from_raw_parts(written as *const AtomicU32, count) };
    let units = unsafe { std::slice::from_raw_parts(units as *const AtomicU64, count.div_ceil(64)) };
    let kept = if WRITERS.get().is_some() { held(2 * at.len()).unwrap_or(0) } else { 0 };
    fault::register(Order::Far, &[SIGSEGV, SIGBUS], on_fault)?;
    std::thread::Builder::new()
        .name("far-pages".into())
        .spawn(|| {
            let mut told = [0; 2];
            let mut kept = false;
            for looks in 1u32.. {
                rest();
                let keeps = WRITERS.get().is_some_and(|writers| (writers.on)());
                look(keeps && !kept);
                sweep(true, !keeps);
                kept = keeps;
                if looks.is_multiple_of(20) {
                    let now = counts();
                    let [filled, moved] = [0, 1].map(|k| now[k] - told[k]);
                    tracing::debug!(filled, moved, "title memory: far pages read through RAM and moved to be written, in 10 s");
                    told = now;
                }
            }
        })
        .map_err(said)?;
    FAR.set(Far { at, twin, entries, written, units, kept }).map_err(|_| "covered already".into())
}

fn entry(at: usize) -> Option<&'static AtomicU64> {
    let far = FAR.get()?;
    far.at.contains(&at).then(|| &far.entries[(at - far.at.start) / UNIT])
}

/// Holds the entry of a lent unit. `None` where none is.
fn lock(entry: &AtomicU64) -> Option<u64> {
    let mut tries = 0u32;
    loop {
        let now = entry.load(Ordering::Acquire);
        if now == 0 {
            return None;
        }
        if now & LOCKED == 0
            && entry.compare_exchange_weak(now, now | LOCKED, Ordering::Acquire, Ordering::Relaxed).is_ok()
        {
            return Some(now);
        }
        tries += 1;
        if tries.is_multiple_of(64) {
            // SAFETY: a plain system call.
            unsafe { libc::sched_yield() };
        }
        std::hint::spin_loop();
    }
}

fn remap(from: usize, to: usize, len: usize) -> bool {
    // SAFETY: both are ours: a run of spots, and the title addresses it is lent to.
    let got = unsafe {
        let flags = libc::MREMAP_MAYMOVE | libc::MREMAP_FIXED;
        libc::mremap(from as *mut c_void, len, len, flags, to as *mut c_void)
    };
    got != libc::MAP_FAILED
}

/// Moves lent units, some of them where the kernel refuses the rest: how many bytes.
pub fn move_units(from: usize, to: usize, len: usize) -> usize {
    super::move_mapping(from, to, len, UNIT)
}

/// Shows `[at, at + len)` as nothing read yet.
fn arm(at: usize, len: usize) -> bool {
    let to = at as *mut c_void;
    let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | libc::MAP_FIXED;
    // Readable only once its missing pages are filled here: a read before that would find zeros.
    // SAFETY: title addresses of a lent run, held by the caller.
    unsafe {
        libc::mmap(to, len, libc::PROT_NONE, flags, -1, 0) == to
            && kernel::fill_missing(at, len).is_ok()
            && libc::mprotect(to, len, libc::PROT_READ) == 0
    }
}

/// Notes that the units at `spot` were moved to `[at, at + len)`, where that is covered.
pub fn lent(spot: usize, at: usize, len: usize) {
    unlock(at, spot, len, HERE | DIRECT_ONE);
}

/// Has the lent units of `[at, at + len)` read through RAM, where the card does not write them or the title does not
/// read what it writes, or else read themselves, as they are when lent.
pub fn read_through(at: usize, len: usize, through: bool) {
    let end = at + len;
    if through {
        let mut at = at;
        while at < end {
            at += send_back(at, end, |_, now| now & DIRECT != 0).max(UNIT);
        }
    } else {
        (at..end).step_by(UNIT).filter_map(direct).for_each(std::mem::forget);
    }
}

/// Ends the loan of the unit at `at`: whether it has to be moved back. `None` where none is lent.
pub fn end(at: usize) -> Option<bool> {
    let entry = entry(at)?;
    let was = lock(entry)?;
    if was & HERE == 0 {
        leave(at & !(UNIT - 1), was, true);
    }
    entry.store(0, Ordering::Release);
    Some(was & HERE != 0)
}

/// Whether some of `[at, at + len)`, given in either window, may be read through RAM.
pub fn covers(at: usize, len: usize) -> bool {
    FAR.get().is_some_and(|far| [far.at.start, far.twin].iter().any(|&start| at < start + far.at.len() && start < at + len))
}

pub fn holds(at: usize, len: usize) -> bool {
    FAR.get().is_some() && (at & !(UNIT - 1)..at + len).step_by(UNIT).filter_map(entry).any(|entry| entry.load(Ordering::Relaxed) != 0)
}

/// Keeps a unit at its title address while the card may write it.
#[derive(Debug)]
pub struct Direct(usize);

/// Has the title read the unit at `at`, given in either window, itself until the value drops. `None` where it does.
pub fn direct(at: usize) -> Option<Direct> {
    let far = FAR.get()?;
    let at = if at >= far.twin && at - far.twin < far.at.len() { at - far.twin + far.at.start } else { at };
    let entry = entry(at)?;
    // A look may send it back in between, not again and again.
    (0..8).find_map(|_| {
        open(at, at + 1);
        let now = lock(entry)?;
        let here = now & HERE != 0 && now & DIRECT != DIRECT;
        entry.store(if here { now + DIRECT_ONE } else { now }, Ordering::Release);
        here.then_some(Direct(at))
    })
}

impl Drop for Direct {
    fn drop(&mut self) {
        if let Some((entry, now)) = entry(self.0).and_then(|entry| Some((entry, lock(entry)?))) {
            let less = if now & DIRECT != 0 { DIRECT_ONE } else { 0 };
            entry.store((now & !AGED) - less, Ordering::Release);
        }
    }
}

/// Locks the units from `at` on that `wanted` takes and whose spots follow each other, up to `end`: how many bytes.
fn run(at: usize, end: usize, wanted: impl Fn(usize, u64) -> bool) -> (usize, usize) {
    let (mut spot, mut len) = (0, 0);
    while at + len < end && len < RUN * UNIT {
        let Some(entry) = entry(at + len) else { break };
        let Some(now) = lock(entry) else { break };
        let here = (now & SPOT) as usize;
        if !wanted(at + len, now) || (len != 0 && here != spot + len) {
            entry.store(now, Ordering::Release);
            break;
        }
        if len == 0 {
            spot = here;
        }
        len += UNIT;
    }
    (spot, len)
}

fn unlock(at: usize, spot: usize, len: usize, state: u64) {
    for skip in (0..len).step_by(UNIT) {
        if let Some(entry) = entry(at + skip) {
            entry.store((spot + skip) as u64 | state, Ordering::Release);
        }
    }
}

/// Keeps what is lent of `[at, at + len)` at its title addresses until the value drops, for a system call about to
/// read there: the kernel fails on a page that waits to be filled.
pub fn kept(at: usize, len: usize) -> Vec<Direct> {
    if len == 0 || !covers(at, len) {
        return Vec::new();
    }
    (at & !(UNIT - 1)..at + len).step_by(UNIT).filter_map(direct).collect()
}

/// Moves the units under `[at, end)` to their title addresses, for a system call about to write there.
pub fn open(at: usize, end: usize) {
    let Some(far) = FAR.get() else { return };
    let (mut at, end) = (at.max(far.at.start) & !(UNIT - 1), end.min(far.at.end));
    while at < end {
        let (spot, len) = run(at, end, |_, now| now & HERE == 0);
        if len != 0 {
            (0..len).step_by(UNIT).for_each(|skip| leave(at + skip, (spot + skip) as u64, true));
            let moved = move_units(spot, at, len);
            // A refused move may have taken away what waited there to be filled.
            if moved != len && !arm(at + moved, len - moved) {
                tracing::error!("title memory: a page the kernel does not move cannot be shown either");
            }
            unlock(at, spot, moved, HERE);
            unlock(at + moved, spot + moved, len - moved, 0);
            MOVED.fetch_add(moved / UNIT, Ordering::Relaxed);
        }
        at += len.max(UNIT);
    }
}

fn slot(far: &Far, at: usize) -> usize {
    (at - far.at.start) / UNIT
}

fn copies(far: &Far, page: usize) -> [usize; 2] {
    let kept = far.kept + (page - far.at.start);
    [kept, kept + far.at.len()]
}

fn copied(from: usize, to: usize, len: usize) -> usize {
    let remote = libc::iovec { iov_base: from as *mut c_void, iov_len: len };
    let local = libc::iovec { iov_base: to as *mut c_void, iov_len: len };
    let read = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
    usize::try_from(read).unwrap_or(0)
}

fn protect(at: usize, len: usize, bits: c_int) -> bool {
    unsafe { libc::mprotect(at as *mut c_void, len, bits) == 0 }
}

fn runs(mask: u32) -> impl Iterator<Item = (usize, usize)> {
    let mut left = mask;
    std::iter::from_fn(move || {
        (left != 0).then(|| {
            let first = left.trailing_zeros();
            let count = (left >> first).trailing_ones();
            left &= !((((1u64 << count) - 1) as u32) << first);
            (first as usize * PAGE, count as usize * PAGE)
        })
    })
}

fn by_writer(uc: &ucontext_t) -> bool {
    let Some(writers) = WRITERS.get() else { return false };
    let pc = uc.uc_mcontext.gregs[libc::REG_RIP as usize] as usize;
    (writers.on)() && writers.code.iter().any(|code| code.contains(&pc))
}

fn unopened(far: &Far, slot: usize, bits: u32) {
    let was = far.written[slot].fetch_and(!bits, Ordering::SeqCst);
    if was & !bits == 0 {
        far.units[slot / 64].fetch_and(!(1 << (slot % 64)), Ordering::SeqCst);
    }
    WRITTEN.fetch_sub((was & bits).count_ones(), Ordering::SeqCst);
}

fn write_in_ram(far: &Far, now: u64, at: usize) -> bool {
    let (page, unit) = (at & !(PAGE - 1), at & !(UNIT - 1));
    let (slot, bit) = (slot(far, unit), 1u32 << ((page - unit) / PAGE));
    if far.written[slot].load(Ordering::Acquire) & bit != 0 {
        return protect(page, PAGE, libc::PROT_READ | libc::PROT_WRITE);
    }
    if far.kept == 0 || WRITTEN.load(Ordering::Relaxed) >= MOST_WRITTEN {
        return false;
    }
    let [kept, _] = copies(far, page);
    if copied(page, kept, PAGE) != PAGE {
        unsafe { stream((now & SPOT) as usize + (page - unit), &mut *(kept as *mut Page)) };
        if !kernel::fill(page, kept) || copied(page, kept, PAGE) != PAGE {
            return false;
        }
    }
    far.written[slot].fetch_or(bit, Ordering::SeqCst);
    far.units[slot / 64].fetch_or(1 << (slot % 64), Ordering::SeqCst);
    let first = WRITTEN.fetch_add(1, Ordering::SeqCst) == 0;
    if !protect(page, PAGE, libc::PROT_READ | libc::PROT_WRITE) {
        unopened(far, slot, bit);
        return false;
    }
    OPENED.fetch_add(1, Ordering::Relaxed);
    if first {
        futex::wake(&WRITTEN, 1);
    }
    true
}

unsafe fn carry(fresh: usize, kept: usize, card: usize) -> u64 {
    let mut found = 0;
    for skip in (0..PAGE).step_by(8) {
        unsafe {
            let (now, was) = (*((fresh + skip) as *const [u8; 8]), &mut *((kept + skip) as *mut [u8; 8]));
            if now == *was {
                continue;
            }
            for (k, byte) in now.into_iter().enumerate().filter(|&(k, byte)| was[k] != byte) {
                ((card + skip + k) as *mut u8).write_volatile(byte);
                found += 1;
            }
            *was = now;
        }
    }
    found
}

fn carry_pages(far: &Far, unit: usize, card: usize, mask: u32) -> u64 {
    let mut found = 0;
    for (skip, len) in runs(mask) {
        let [_, fresh] = copies(far, unit + skip);
        let read = copied(unit + skip, fresh, len) & !(PAGE - 1);
        for page in (skip..skip + read).step_by(PAGE) {
            let [kept, fresh] = copies(far, unit + page);
            found += unsafe { carry(fresh, kept, card + page) };
        }
    }
    unsafe { std::arch::x86_64::_mm_sfence() };
    found
}

fn leave(unit: usize, now: u64, replaced: bool) {
    let Some(far) = FAR.get() else { return };
    let slot = slot(far, unit);
    let mask = far.written[slot].load(Ordering::Acquire);
    if mask == 0 {
        return;
    }
    let mut stays = 0;
    for (skip, len) in runs(mask) {
        if !protect(unit + skip, len, libc::PROT_READ) && !replaced {
            stays |= ((1u64 << (len / PAGE)) - 1) as u32 * (1 << (skip / PAGE));
        }
    }
    let found = carry_pages(far, unit, (now & SPOT) as usize, mask);
    FOUND.fetch_add(found, Ordering::Relaxed);
    unopened(far, slot, mask & !stays);
    if stays == 0 {
        for kept in copies(far, unit) {
            unsafe { libc::madvise(kept as *mut c_void, UNIT, libc::MADV_DONTNEED) };
        }
    }
}

pub fn told(at: usize, len: usize) {
    if WRITTEN.load(Ordering::SeqCst) == 0 {
        return;
    }
    let Some(far) = FAR.get() else { return };
    let (mut at, end) = (at.max(far.at.start), at.saturating_add(len).min(far.at.end));
    while at < end {
        let unit = at & !(UNIT - 1);
        let to = (unit + UNIT).min(end);
        let slot = slot(far, unit);
        if far.written[slot].load(Ordering::SeqCst) != 0
            && let Some(now) = lock(&far.entries[slot])
        {
            let mask = far.written[slot].load(Ordering::SeqCst);
            let mut from = at;
            while from < to {
                let page = from & !(PAGE - 1);
                let part = (page + PAGE).min(to) - from;
                if mask & 1 << ((page - unit) / PAGE) != 0 {
                    let [kept, _] = copies(far, page);
                    let kept = (kept + (from - page)) as *mut u8;
                    let card = ((now & SPOT) as usize + (from - unit)) as *mut u8;
                    unsafe {
                        std::ptr::copy_nonoverlapping(from as *const u8, kept, part);
                        std::ptr::copy_nonoverlapping(kept, card, part);
                    }
                    TOLD.fetch_add(part as u64, Ordering::Relaxed);
                }
                from += part;
            }
            unsafe { std::arch::x86_64::_mm_sfence() };
            far.entries[slot].store(now & !AGED, Ordering::Release);
        }
        at = to;
    }
}

fn sweep(looked: bool, all: bool) {
    let Some(far) = FAR.get() else { return };
    if WRITTEN.load(Ordering::SeqCst) == 0 {
        return;
    }
    for (word, units) in far.units.iter().enumerate() {
        let mut left = units.load(Ordering::Acquire);
        while left != 0 {
            let slot = word * 64 + left.trailing_zeros() as usize;
            left &= left - 1;
            let unit = far.at.start + slot * UNIT;
            let entry = &far.entries[slot];
            let Some(now) = lock(entry) else { continue };
            let mask = far.written[slot].load(Ordering::Acquire);
            if mask == 0 || now & HERE != 0 {
                entry.store(now, Ordering::Release);
                continue;
            }
            let found = carry_pages(far, unit, (now & SPOT) as usize, mask);
            FOUND.fetch_add(found, Ordering::Relaxed);
            let now = if found != 0 { now & !AGED } else { now };
            if all || looked && now & AGED == AGED {
                leave(unit, now, false);
                entry.store(now & !AGED, Ordering::Release);
            } else {
                entry.store(if looked { now + AGE } else { now }, Ordering::Release);
            }
        }
    }
}

fn rest() {
    let until = monotonic() + LOOK;
    let mut pause = SWEEP;
    loop {
        let now = monotonic();
        if now >= until {
            return;
        }
        if WRITTEN.load(Ordering::SeqCst) == 0 {
            futex::wait(&WRITTEN, 0, Deadline::Monotonic(until));
        } else {
            std::thread::sleep(pause.min(until.saturating_sub(now)));
            let from = monotonic();
            sweep(false, false);
            pause = SWEEP.max(16 * monotonic().saturating_sub(from));
        }
    }
}

/// Sends back what has not been written since the last looks.
fn look(all: bool) {
    let Some(far) = FAR.get() else { return };
    let mut at = far.at.start;
    while at < far.at.end {
        let Some(entry) = entry(at) else { return };
        let now = entry.load(Ordering::Relaxed);
        if now & HERE == 0 || now & DIRECT != 0 {
            at += UNIT;
            continue;
        }
        if now & AGED != AGED && !all {
            let _ = entry.compare_exchange(now & !LOCKED, (now & !LOCKED) + AGE, Ordering::AcqRel, Ordering::Relaxed);
            at += UNIT;
            continue;
        }
        let age = if all { 0 } else { AGED };
        let aged = |at, now| now & (HERE | age | DIRECT) == HERE | age && !is_open(at, at + UNIT);
        at += send_back(at, far.at.end, aged).max(UNIT);
    }
}

/// Moves the units from `at` on that `wanted` takes back to their spots: how many bytes.
fn send_back(at: usize, end: usize, wanted: impl Fn(usize, u64) -> bool) -> usize {
    let (spot, len) = run(at, end, wanted);
    if len != 0 {
        let mut back = move_units(at, spot, len);
        if back != 0 && !arm(at, back) {
            let why = io::Error::last_os_error();
            // The title goes on with the units themselves, which it only reads slower.
            if move_units(spot, at, back) != back {
                tracing::error!(%why, "title memory: a page cannot be shown again, stopping");
                crate::sys::exit_now(1);
            }
            static TOLD: Once = Once::new();
            TOLD.call_once(|| tracing::warn!(%why, "title memory: a page cannot be read through RAM, it stays on the card"));
            back = 0;
        }
        unlock(at, spot, back, 0);
        unlock(at + back, spot + back, len - back, HERE);
    }
    len
}

#[repr(align(64))]
struct Page([u8; PAGE]);

/// Copies a page with loads that take a whole line at a time from write-combined memory.
#[target_feature(enable = "sse4.1")]
unsafe fn stream(from: usize, to: &mut Page) {
    use std::arch::x86_64::*;
    let to = to.0.as_mut_ptr().cast::<__m128i>();
    // SAFETY: a page at each side, both aligned to a line.
    unsafe {
        _mm_mfence();
        for k in 0..PAGE / 16 {
            _mm_store_si128(to.add(k), _mm_stream_load_si128((from as *const __m128i).add(k)));
        }
    }
}

thread_local! {
    /// The last address this thread faulted at while its unit was there, and how often in a row.
    static AGAIN: Cell<(usize, u32)> = const { Cell::new((0, 0)) };
}

unsafe fn on_fault(sig: c_int, info: &siginfo_t, uc: &mut ucontext_t) -> bool {
    // SAFETY: a memory fault's address.
    let at = unsafe { info.si_addr() } as usize;
    if entry(at).is_none() {
        return false;
    }
    let from = monotonic();
    let handled = unsafe { brought(sig, at, uc) };
    FAULT_NS.fetch_add(monotonic().saturating_sub(from).as_nanos() as u64, Ordering::Relaxed);
    handled
}

unsafe fn brought(sig: c_int, at: usize, uc: &ucontext_t) -> bool {
    let Some(entry) = entry(at) else { return false };
    let Some(now) = lock(entry) else { return false };
    if now & HERE != 0 {
        entry.store(now, Ordering::Release);
        // Another thread's write brought it, or the fault met the page on its way. One that goes on is a real one.
        let (last, times) = AGAIN.get();
        let times = if last == at { times + 1 } else { 0 };
        AGAIN.set((at, times));
        return times < 1000;
    }
    let spot = (now & SPOT) as usize;
    let write = sig == SIGSEGV && uc.uc_mcontext.gregs[libc::REG_ERR as usize] & 2 != 0;
    if write {
        if by_writer(uc) && FAR.get().is_some_and(|far| write_in_ram(far, now, at)) {
            entry.store(now & !AGED, Ordering::Release);
            return true;
        }
        leave(at & !(UNIT - 1), now, true);
        let now = now & !AGED;
        let moved = remap(spot, at & !(UNIT - 1), UNIT);
        entry.store(now | if moved { HERE } else { 0 }, Ordering::Release);
        MOVED.fetch_add(1, Ordering::Relaxed);
        return moved;
    }
    let mut page = Page([0; PAGE]);
    // SAFETY: the unit waits in its spot while its entry is held.
    unsafe { stream(spot + (at & (UNIT - 1) & !(PAGE - 1)), &mut page) };
    let filled = kernel::fill(at & !(PAGE - 1), page.0.as_ptr() as usize);
    entry.store(now, Ordering::Release);
    FILLED.fetch_add(1, Ordering::Relaxed);
    filled
}

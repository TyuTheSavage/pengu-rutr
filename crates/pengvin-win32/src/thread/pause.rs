//! Patches written while every other title thread is stopped. Each is sent `SIGUSR2` with a pause
//! tag and waits in the suspend handler until the patches are in; one parked there by
//! `SuspendThread` already waits, and counts as stopped where it was parked. A title thread that
//! starts meanwhile waits before it runs anything ([`pengvin_linux::thread::hold_title_starts`]).
//! While the threads are stopped the writer allocates nothing and takes no lock: a stopped thread
//! may hold any. Nothing here runs, and no signal is sent, until the first patch.

use std::ops::Range;
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use pengvin_linux::clock::{self, Deadline};
use pengvin_linux::futex;
use pengvin_linux::thread::Info;
use pengvin_probe::Mutex;

use super::{ensure_suspend_signal_handler, parked_in, parked_rip, queue_sigusr2, suspend_slot_of};

/// The high half of a pause signal's value; the low half is the pause's generation.
const TAG: usize = 0x5650_4155 << 32;
/// How long the threads have to stop.
const STOP_WAIT: Duration = Duration::from_millis(250);
/// How often a wait for them looks for threads that exited.
const LOOK: Duration = Duration::from_millis(1);

/// One patch, lent for the call.
#[derive(Clone, Copy, Debug)]
pub struct Patch<'a> {
    pub at: usize,
    /// What the site must hold, as long as `bytes`.
    pub expected: Option<&'a [u8]>,
    pub bytes: &'a [u8],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// No patches, an empty or wrapping one, an expected of another length, or a page not mapped.
    Invalid,
    /// An expected differs from what its site holds; nothing was written.
    Mismatch,
    /// A thread was inside a patch at every stop, or the threads did not stop in time.
    Busy,
    /// A page refused write access; nothing was written.
    Failed,
}

/// A thread a pause stops: its handler sets `generation` to the pause's once it waits.
struct Stop {
    tid: u32,
    generation: AtomicU32,
    rip: AtomicU64,
}

/// The generation of the pause in force, 0 when none; held threads wait on it.
static ACTIVE: AtomicU32 = AtomicU32::new(0);
/// Handlers between their look at `ACTIVE` and leaving: the stops stay until it is 0.
static INSIDE: AtomicU32 = AtomicU32::new(0);
/// Bumped, and woken, by every thread that stops.
static ARRIVED: AtomicU32 = AtomicU32::new(0);
static STOPS: AtomicPtr<Stop> = AtomicPtr::new(std::ptr::null_mut());
static STOPS_LEN: AtomicUsize = AtomicUsize::new(0);
static GENERATION: AtomicU32 = AtomicU32::new(0);
/// One pause at a time: a second caller waits here.
static ONE: Mutex<()> = Mutex::new(());

pub(super) fn is_pause(value: usize) -> bool {
    value & !0xffff_ffff == TAG
}

/// In the handler: a thread parked by `SuspendThread` while a pause waits for it.
pub(super) fn parked() {
    if ACTIVE.load(Ordering::SeqCst) != 0 {
        arrived();
    }
}

fn arrived() {
    ARRIVED.fetch_add(1, Ordering::Release);
    futex::wake(&ARRIVED, u32::MAX);
}

/// In the handler: waits while a pause that stops thread `tid` is in force, stopped at `rip`;
/// whether it waited. Atomics and futex calls only.
pub(super) fn hold(tid: u32, rip: u64) -> bool {
    INSIDE.fetch_add(1, Ordering::SeqCst);
    let generation = ACTIVE.load(Ordering::SeqCst);
    let mut held = false;
    if generation != 0 {
        let (at, len) = (STOPS.load(Ordering::Acquire), STOPS_LEN.load(Ordering::Acquire));
        let stops = if at.is_null() {
            &[][..]
        } else {
            // SAFETY: published before `ACTIVE` took `generation`, and kept until `ACTIVE` left it
            // and `INSIDE`, counting this thread, fell to 0.
            unsafe { std::slice::from_raw_parts(at, len) }
        };
        if let Some(stop) = stops.iter().find(|stop| stop.tid == tid) {
            stop.rip.store(rip, Ordering::Relaxed);
            stop.generation.store(generation, Ordering::Release);
            arrived();
            while ACTIVE.load(Ordering::Acquire) == generation {
                futex::wait(&ACTIVE, generation, Deadline::Never);
            }
            held = true;
        }
    }
    if INSIDE.fetch_sub(1, Ordering::SeqCst) == 1 {
        futex::wake(&INSIDE, u32::MAX);
    }
    held
}

/// No instruction fetched before this runs after it.
pub(super) fn serialize() {
    std::arch::x86_64::__cpuid(0);
}

/// Writes every patch, in order, with every other title thread stopped, and gives back what each
/// site held. While a stopped thread is inside a patch's bytes the threads go on, the caller
/// yields and stops them again: `attempts` stops in all, at least one. Pages keep their
/// protection.
///
/// # Safety
/// Every patch is code or data the caller may rewrite: what the title finds there afterwards is
/// what it runs.
pub unsafe fn patch_paused(patches: &[Patch<'_>], attempts: u32) -> Result<Vec<Vec<u8>>, Refused> {
    let me = pengvin_linux::thread::tid();
    // SAFETY: the caller's contract.
    unsafe { patch_stopping(patches, attempts, |info| info.tid != me && info.class.runs_title()) }
}

/// A patch, copied before the threads stop.
struct Site {
    window: Range<usize>,
    expected: Option<Vec<u8>>,
    bytes: Vec<u8>,
    previous: Vec<u8>,
}

enum Once {
    Written { left_writable: bool },
    Inside,
    Refused(Refused),
}

/// [`patch_paused`], stopping the registered threads `stops` picks.
unsafe fn patch_stopping(
    patches: &[Patch<'_>],
    attempts: u32,
    stops: impl Fn(&Info) -> bool,
) -> Result<Vec<Vec<u8>>, Refused> {
    let page = pengvin_linux::mem::page_size();
    let mut sites = Vec::with_capacity(patches.len());
    for patch in patches {
        let len = patch.bytes.len();
        let window = patch.at..patch.at.checked_add(len).ok_or(Refused::Invalid)?;
        // `pages_of` rounds the end up to a whole page, so that must not overflow either.
        if window.end.checked_next_multiple_of(page).is_none() || len == 0|| patch.at == 0 || patch.expected.is_some_and(|e| e.len() != len) {
            return Err(Refused::Invalid);
        }
        sites.push(Site {
            window,
            expected: patch.expected.map(<[u8]>::to_vec),
            bytes: patch.bytes.to_vec(),
            previous: vec![0; len],
        });
    }
    if sites.is_empty() {
        return Err(Refused::Invalid);
    }
    let pages = pages_of(&sites);
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    ensure_suspend_signal_handler();
    for attempt in 0..attempts.max(1) {
        if attempt > 0 {
            std::thread::yield_now();
        }
        // Held so no protection changes through the table between the look and the write.
        let once = pengvin_linux::mem::with_table_held(|| {
            // SAFETY: the caller's contract.
            unsafe { stopped_once(&mut sites, &pages, &stops) }
        });
        match once {
            Once::Inside => continue,
            Once::Written { left_writable } => {
                if left_writable {
                    tracing::warn!(?pages, "patch_paused: a page's protection could not be put back; it is left writable");
                }
                return Ok(sites.into_iter().map(|site| site.previous).collect());
            }
            Once::Refused(why) => return Err(why),
        }
    }
    Err(Refused::Busy)
}

/// The whole pages under the sites, overlapping ones merged.
fn pages_of(sites: &[Site]) -> Vec<Range<usize>> {
    let page = pengvin_linux::mem::page_size();
    let mut pages: Vec<Range<usize>> = sites
        .iter()
        .map(|site| site.window.start & !(page - 1)..site.window.end.next_multiple_of(page))
        .collect();
    pages.sort_by_key(|range| range.start);
    let mut merged: Vec<Range<usize>> = Vec::with_capacity(pages.len());
    for range in pages {
        match merged.last_mut() {
            Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
            _ => merged.push(range),
        }
    }
    merged
}

fn next_generation() -> u32 {
    loop {
        let generation = GENERATION.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        if generation != 0 {
            return generation;
        }
    }
}

/// How a thread of a pause is stopped.
#[derive(Clone, Copy, PartialEq, Eq)]
enum How {
    Running,
    Held,
    Parked,
    Gone,
}

/// One stop: the threads stopped, the patches written unless a thread is inside one.
unsafe fn stopped_once(sites: &mut [Site], pages: &[Range<usize>], stops: &impl Fn(&Info) -> bool) -> Once {
    let mut parts = Vec::new();
    for range in pages {
        match pengvin_linux::mem::kernel_protections(range) {
            Ok(found) => parts.extend(found),
            Err(_) => return Once::Refused(Refused::Invalid),
        }
    }
    pengvin_linux::thread::hold_title_starts();
    let generation = next_generation();
    let list: Vec<Stop> = pengvin_linux::thread::live()
        .filter(stops)
        .map(|info| Stop {
            tid: info.tid,
            generation: AtomicU32::new(0),
            rip: AtomicU64::new(0),
        })
        .collect();
    let slots: Vec<Option<usize>> = list.iter().map(|stop| suspend_slot_of(stop.tid)).collect();
    let mut how = vec![How::Running; list.len()];
    STOPS.store(list.as_ptr().cast_mut(), Ordering::Release);
    STOPS_LEN.store(list.len(), Ordering::Release);
    ACTIVE.store(generation, Ordering::SeqCst);
    for (stop, how) in list.iter().zip(how.iter_mut()) {
        if queue_sigusr2(stop.tid, TAG | generation as usize) == Err(libc::ESRCH) {
            *how = How::Gone;
        }
    }
    let once = if all_stopped(&list, &slots, &mut how, generation) {
        // SAFETY: every thread of the list is stopped; the caller's contract for the sites.
        unsafe { write_stopped(sites, &parts, &list, &slots, &how) }
    } else {
        Once::Refused(Refused::Busy)
    };
    release();
    drop(list);
    once
}

/// Waits until every thread of `list` is held, parked or gone; false after [`STOP_WAIT`].
fn all_stopped(list: &[Stop], slots: &[Option<usize>], how: &mut [How], generation: u32) -> bool {
    let deadline = clock::monotonic() + STOP_WAIT;
    loop {
        let seen = ARRIVED.load(Ordering::Acquire);
        let mut all = true;
        for ((stop, slot), how) in list.iter().zip(slots).zip(how.iter_mut()) {
            if *how != How::Running {
                continue;
            }
            if stop.generation.load(Ordering::Acquire) == generation {
                *how = How::Held;
            } else if slot.is_some_and(|slot| parked_in(slot, stop.tid)) {
                // From here it either stays parked or, resumed, holds in the pause: it runs
                // nothing of the title's before the pause ends.
                *how = How::Parked;
            } else if !alive(stop.tid) {
                *how = How::Gone;
            } else {
                all = false;
            }
        }
        if all {
            return true;
        }
        let now = clock::monotonic();
        if now >= deadline {
            return false;
        }
        futex::wait(&ARRIVED, seen, Deadline::Monotonic((now + LOOK).min(deadline)));
    }
}

fn alive(tid: u32) -> bool {
    // SAFETY: signal 0 to a thread of our own process only checks that it exists.
    let rc = unsafe { libc::syscall(libc::SYS_tgkill, std::process::id() as libc::pid_t, tid as libc::c_int, 0) };
    rc == 0 || std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
}

fn reprotect(range: &Range<usize>, prot: i32) -> bool {
    // SAFETY: a mapped range of whole pages; a protection change invalidates no reference.
    unsafe { libc::mprotect(range.start as *mut libc::c_void, range.len(), prot) == 0 }
}

/// With every thread stopped: allocates nothing and takes no lock.
///
/// # Safety
/// The sites are the caller's to rewrite; `parts` covers their pages.
unsafe fn write_stopped(
    sites: &mut [Site],
    parts: &[(Range<usize>, i32)],
    list: &[Stop],
    slots: &[Option<usize>],
    how: &[How],
) -> Once {
    for ((stop, slot), how) in list.iter().zip(slots).zip(how) {
        let rip = match how {
            How::Held => stop.rip.load(Ordering::Relaxed),
            How::Parked => slot.map_or(0, parked_rip),
            How::Running | How::Gone => continue,
        } as usize;
        if sites.iter().any(|site| site.window.contains(&rip)) {
            return Once::Inside;
        }
    }
    for (opened, (range, prot)) in parts.iter().enumerate() {
        if !reprotect(range, prot | libc::PROT_READ | libc::PROT_WRITE) {
            for (range, prot) in &parts[..opened] {
                reprotect(range, *prot);
            }
            return Once::Refused(Refused::Failed);
        }
    }
    // SAFETY: every site is mapped, readable and writable now, and nothing else runs over it.
    let matched = sites.iter().all(|site| {
        site.expected
            .as_deref()
            .is_none_or(|expected| unsafe { site_bytes(&site.window) } == expected)
    });
    if matched {
        for site in sites.iter_mut() {
            // SAFETY: as above.
            let bytes = unsafe { site_bytes(&site.window) };
            site.previous.copy_from_slice(bytes);
            bytes.copy_from_slice(&site.bytes);
        }
    }
    let mut left_writable = false;
    for (range, prot) in parts {
        left_writable |= !reprotect(range, *prot);
    }
    if matched {
        Once::Written { left_writable }
    } else {
        Once::Refused(Refused::Mismatch)
    }
}

/// # Safety
/// `window` is mapped, readable and writable, and nothing else uses it while the slice lives.
unsafe fn site_bytes<'a>(window: &Range<usize>) -> &'a mut [u8] {
    // SAFETY: the caller's contract.
    unsafe { std::slice::from_raw_parts_mut(window.start as *mut u8, window.len()) }
}

/// Lets the threads go and waits until no handler looks at the stops any more.
fn release() {
    ACTIVE.store(0, Ordering::SeqCst);
    futex::wake(&ACTIVE, u32::MAX);
    loop {
        let inside = INSIDE.load(Ordering::SeqCst);
        if inside == 0 {
            break;
        }
        futex::wait(&INSIDE, inside, Deadline::Never);
    }
    STOPS.store(std::ptr::null_mut(), Ordering::Release);
    STOPS_LEN.store(0, Ordering::Release);
    pengvin_linux::thread::release_title_starts();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sync::parked;
    use crate::thread::tests::{Start, joined, start};
    use pengvin_linux::mem::{Access, Mapping, kernel_protections, page_size};

    /// The tests count stops by generation.
    static SERIAL: Mutex<()> = Mutex::new(());

    const LOOP: usize = 7;
    const EXIT: usize = 0x40;
    const SLOT: usize = 0x80;

    /// A read-and-execute code page and a data page after it. A thread started at the code counts
    /// once in the data page's first word, then spins on `jmp [SLOT]`, whose slot holds the jump
    /// itself; `EXIT` returns 42.
    struct Spin {
        _pages: Mapping,
        code: usize,
    }

    impl Spin {
        fn new() -> Self {
            let page = page_size();
            let mut pages = Mapping::anonymous(2 * page, Access::ReadWrite).unwrap();
            let code = pages.addr();
            let bytes = pages.as_mut_slice().unwrap();
            // lock inc dword [rip + data]
            bytes[..3].copy_from_slice(&[0xF0, 0xFF, 0x05]);
            bytes[3..LOOP].copy_from_slice(&((page - LOOP) as u32).to_le_bytes());
            // jmp [rip + SLOT]
            bytes[LOOP..LOOP + 2].copy_from_slice(&[0xFF, 0x25]);
            bytes[LOOP + 2..LOOP + 6].copy_from_slice(&((SLOT - (LOOP + 6)) as u32).to_le_bytes());
            // mov eax, 42; ret
            bytes[EXIT..EXIT + 6].copy_from_slice(&[0xB8, 42, 0, 0, 0, 0xC3]);
            bytes[SLOT..SLOT + 8].copy_from_slice(&((code + LOOP) as u64).to_le_bytes());
            pages.protect(0..page, Access::ReadExecute).unwrap();
            Self { _pages: pages, code }
        }

        fn started(&self) -> u32 {
            // SAFETY: the data page's first word, written only through atomics.
            unsafe { AtomicU32::from_ptr((self.code + page_size()) as *mut u32) }.load(Ordering::SeqCst)
        }

        fn run(&self) -> (crate::sync::HANDLE, u32) {
            // SAFETY: the code page begins with a routine of that shape.
            let routine = unsafe { std::mem::transmute::<usize, Start>(self.code) };
            let started = start(routine, std::ptr::null::<u8>(), 0);
            parked::until("the thread spins", || self.started() == 1);
            started
        }

        fn at(&self, offset: usize, len: usize) -> Vec<u8> {
            // SAFETY: inside the code page, which stays readable.
            unsafe { std::slice::from_raw_parts((self.code + offset) as *const u8, len) }.to_vec()
        }

        fn slot(&self, target: usize) -> [u8; 8] {
            ((self.code + target) as u64).to_le_bytes()
        }
    }

    fn only(tid: u32) -> impl Fn(&Info) -> bool {
        move |info| info.tid == tid
    }

    fn stops_in(f: impl FnOnce() -> Result<Vec<Vec<u8>>, Refused>) -> (Result<Vec<Vec<u8>>, Refused>, u32) {
        let before = GENERATION.load(Ordering::SeqCst);
        let got = f();
        (got, GENERATION.load(Ordering::SeqCst).wrapping_sub(before))
    }

    #[test]
    fn a_patch_over_a_running_threads_loop_is_busy_at_every_stop_and_one_beside_it_ends_the_loop() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let spin = Spin::new();
        let (thread, tid) = spin.run();
        let looping = spin.at(LOOP, 6);

        let over = [Patch { at: spin.code + LOOP, expected: None, bytes: &[0x90; 6] }];
        for (attempts, stops) in [(3, 3), (0, 1)] {
            // SAFETY: the test's own code page.
            let (got, made) = stops_in(|| unsafe { patch_stopping(&over, attempts, only(tid)) });
            assert_eq!((got, made), (Err(Refused::Busy), stops), "{attempts} attempts");
        }
        assert_eq!(spin.at(LOOP, 6), looping, "nothing written over the loop");

        let wrong = spin.slot(EXIT);
        let mismatched = [Patch { at: spin.code + SLOT, expected: Some(&wrong), bytes: &wrong }];
        // SAFETY: as above.
        let got = unsafe { patch_stopping(&mismatched, 1, only(tid)) };
        assert_eq!(got, Err(Refused::Mismatch));
        assert_eq!(spin.at(SLOT, 8), spin.slot(LOOP), "nothing written on a mismatch");

        let (held, exit) = (spin.slot(LOOP), spin.slot(EXIT));
        let beside = [Patch { at: spin.code + SLOT, expected: Some(&held), bytes: &exit }];
        // SAFETY: as above.
        let got = unsafe { patch_stopping(&beside, 1, only(tid)) };
        assert_eq!(got, Ok(vec![held.to_vec()]), "what the slot held");
        assert_eq!(joined(thread), 42, "the loop's next jump left it");
        let page = spin.code..spin.code + page_size();
        assert_eq!(
            kernel_protections(&page).unwrap(),
            vec![(page, libc::PROT_READ | libc::PROT_EXEC)],
            "the code page's protection is back"
        );
    }
}

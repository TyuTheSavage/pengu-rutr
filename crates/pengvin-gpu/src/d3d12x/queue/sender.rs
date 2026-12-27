use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::Duration;

use pengvin_linux::clock::{self, Deadline};
use pengvin_linux::{futex, wait};
use pengvin_probe::Mutex;
use smallvec::SmallVec;

use super::{Order, Pending};
use crate::vk::sent::idle;

pengvin_core::switch!(PRESENT_BESIDE = "dev.gpu.present_beside", NvidiaAndNvk, Live, "Lets the title begin its next frame while the last one is being shown.");

const IDLE_TICKS: u32 = 200_000;
const SHORT_TICKS: u32 = 20_000;
const LONG_TICKS: u32 = 136_000;
const LOOK_EVERY: Duration = Duration::from_micros(200);

struct Given {
    key: usize,
    lane: usize,
    pending: SmallVec<[Pending; 1]>,
}

static INBOX: Mutex<Vec<Given>> = Mutex::new(Vec::new());
static WAITING: AtomicU32 = AtomicU32::new(0);
static CALLS: AtomicU32 = AtomicU32::new(0);
static PARKED: AtomicBool = AtomicBool::new(false);
static RUNNING: AtomicBool = AtomicBool::new(false);
static ASKED: AtomicU32 = AtomicU32::new(0);
static DONE: AtomicU32 = AtomicU32::new(0);
static PRESENTING_NS: AtomicU64 = AtomicU64::new(0);
static MOVED_ON: AtomicU32 = AtomicU32::new(0);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Linger {
    Next,
    Whole,
    Deep,
}

pub(super) fn start() {
    let spawned = crate::host_thread::spawn(pengvin_linux::thread::Class::Present, "pengvin-send", || {
        crate::topology::pin_background_worker();
        run()
    });
    match spawned {
        Ok(_) => RUNNING.store(true, Ordering::Release),
        Err(error) => tracing::warn!(%error, "the send thread did not start: the title's threads send their own work"),
    }
}

pub(super) fn on() -> bool {
    RUNNING.load(Ordering::Acquire)
}

pub(super) fn call() -> u32 {
    let called = CALLS.fetch_add(1, Ordering::SeqCst).wrapping_add(1);
    // Only the send thread clears `PARKED`: a caller held up between counting and checking can
    // arrive after the sender served that count and marked itself parked, before `futex::wait`.
    // Clearing `PARKED` here would hide the sleeping sender from later calls.
    if PARKED.load(Ordering::SeqCst) {
        futex::wake(&CALLS, 1);
    }
    called
}

/// Sleeps while `CALLS` stays at `seen`, until woken or `deadline`. Only the send thread writes
/// `PARKED`.
fn sleep(seen: u32, deadline: Deadline) {
    PARKED.store(true, Ordering::SeqCst);
    if CALLS.load(Ordering::SeqCst) == seen {
        futex::wait(&CALLS, seen, deadline);
    }
    PARKED.store(false, Ordering::SeqCst);
}

pub(super) fn rouse() {
    if PARKED.load(Ordering::Relaxed) && on() {
        call();
    }
}

pub(super) fn hand(key: usize, lane: usize, pending: SmallVec<[Pending; 1]>) -> u32 {
    {
        let mut inbox = INBOX.lock().unwrap_or_else(|e| e.into_inner());
        inbox.push(Given { key, lane, pending });
        WAITING.store(inbox.len() as u32, Ordering::Release);
    }
    call()
}

pub(super) fn presenting() {
    PRESENTING_NS.store(crate::frame::monotonic_ns(), Ordering::SeqCst);
    move_on();
}

fn move_on() {
    MOVED_ON.fetch_add(1, Ordering::SeqCst);
    if ASKED.load(Ordering::SeqCst) != 0 {
        futex::wake(&MOVED_ON, i32::MAX as u32);
    }
}

pub(super) fn hand_and_present(key: usize, lane: usize, pending: SmallVec<[Pending; 1]>) -> u64 {
    if !PRESENT_BESIDE.on() {
        return hand_and_wait(key, lane, pending);
    }
    let asked_ns = crate::frame::monotonic_ns();
    ASKED.fetch_add(1, Ordering::SeqCst);
    let called = hand(key, lane, pending);
    loop {
        let seen = MOVED_ON.load(Ordering::SeqCst);
        if PRESENTING_NS.load(Ordering::SeqCst) >= asked_ns || DONE.load(Ordering::SeqCst).wrapping_sub(called) as i32 >= 0 {
            break;
        }
        if !wait::watch(&MOVED_ON, seen, IDLE_TICKS) {
            futex::wait(&MOVED_ON, seen, Deadline::Never);
        }
    }
    ASKED.fetch_sub(1, Ordering::SeqCst);
    crate::frame::monotonic_ns() - asked_ns
}

pub(super) fn hand_and_wait(key: usize, lane: usize, pending: SmallVec<[Pending; 1]>) -> u64 {
    let asked_ns = crate::frame::monotonic_ns();
    ASKED.fetch_add(1, Ordering::SeqCst);
    let called = hand(key, lane, pending);
    loop {
        let done = DONE.load(Ordering::SeqCst);
        if done.wrapping_sub(called) as i32 >= 0 {
            break;
        }
        if !wait::watch(&DONE, done, IDLE_TICKS) {
            futex::wait(&DONE, done, Deadline::Never);
        }
    }
    ASKED.fetch_sub(1, Ordering::SeqCst);
    let presenting_ns = PRESENTING_NS.load(Ordering::Acquire);
    let until_ns = if presenting_ns >= asked_ns { presenting_ns } else { crate::frame::monotonic_ns() };
    until_ns - asked_ns
}

pub(super) fn take(order: &mut Order) {
    if WAITING.load(Ordering::Acquire) == 0 {
        return;
    }
    let given: SmallVec<[Given; 8]> = {
        let mut inbox = INBOX.lock().unwrap_or_else(|e| e.into_inner());
        WAITING.store(0, Ordering::Release);
        inbox.drain(..).collect()
    };
    for Given { key, lane, pending } in given {
        super::take_in(order, key, lane, pending);
    }
}

pub(super) fn unread(wanted: impl Fn(&Pending) -> bool) -> Option<(usize, bool)> {
    let inbox = INBOX.try_lock().ok()?;
    let held = inbox.iter().any(|given| given.pending.iter().any(&wanted));
    Some((inbox.len(), held))
}

fn ticks() -> u64 {
    unsafe { std::arch::x86_64::_rdtsc() }
}

pub(super) fn asked() -> bool {
    ASKED.load(Ordering::SeqCst) != 0
}

fn doze() {
    let seen = CALLS.load(Ordering::SeqCst);
    let given = || asked() || WAITING.load(Ordering::Acquire) != 0;
    if given() || wait::watch(&CALLS, seen, SHORT_TICKS) {
        return;
    }
    sleep(seen, Deadline::Monotonic(clock::monotonic() + LOOK_EVERY));
}

pub(super) fn linger(until: Linger) -> u64 {
    let _waiting = idle::doing(idle::What::Linger);
    if until == Linger::Deep {
        doze();
        return 0;
    }
    let ticks_left = |end: u64| u32::try_from(end.saturating_sub(ticks())).unwrap_or(0);
    let end = ticks()
        + u64::from(match until {
            Linger::Next => SHORT_TICKS,
            Linger::Whole | Linger::Deep => LONG_TICKS,
        });
    loop {
        let seen = CALLS.load(Ordering::SeqCst);
        if ASKED.load(Ordering::SeqCst) != 0 {
            return 0;
        }
        if until == Linger::Next && WAITING.load(Ordering::Acquire) != 0 {
            return 0;
        }
        let left = ticks_left(end);
        if left == 0 || !wait::watch(&CALLS, seen, left) {
            return 0;
        }
    }
}

fn run() {
    let mut seen = 0;
    loop {
        let now = CALLS.load(Ordering::SeqCst);
        if now != seen {
            seen = now;
            super::drain(super::order(), true);
            DONE.store(seen, Ordering::SeqCst);
            if ASKED.load(Ordering::SeqCst) != 0 {
                futex::wake(&DONE, i32::MAX as u32);
            }
            move_on();
            continue;
        }
        if wait::watch(&CALLS, seen, IDLE_TICKS) {
            continue;
        }
        sleep(seen, Deadline::Never);
    }
}


pub mod collect;
pub mod unwind;

use std::cell::RefCell;
use std::ffi::CString;
use std::io::Write;
use std::marker::PhantomData;
use std::sync::{Mutex, OnceLock, mpsc};
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering, fence,
};

use crate::priority::{self, Hint};
use crate::{clock, sys};

/// The longest name the registry keeps. The kernel's name for a thread stops at 15 bytes, so the
/// registry keeps those and a little more of what the caller asked for.
pub const NAME_MAX: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// Title code, with the Windows priority the title last set (0 is normal).
    Title { priority: i32 },
    TitleRecording,
    Present,
    Audio,
    Io,
    Compile,
    Background,
}

impl Class {
    /// The class as the registry keeps it: the title's priority rides beside its code.
    fn code(self) -> (u8, i32) {
        match self {
            Class::Title { priority } => (0, priority),
            Class::TitleRecording => (1, 0),
            Class::Present => (2, 0),
            Class::Audio => (3, 0),
            Class::Io => (4, 0),
            Class::Compile => (5, 0),
            Class::Background => (6, 0),
        }
    }

    fn slice(self) -> Slice {
        match self {
            Class::Title {
                priority: TIME_CRITICAL..,
            }
            | Class::Present
            | Class::Audio => Slice::Prompt,
            Class::Title {
                priority: ..=LOWEST,
            }
            | Class::Io
            | Class::Compile
            | Class::Background => Slice::Usual,
            Class::Title { .. } | Class::TitleRecording => Slice::Frame,
        }
    }

    /// Whether threads of the class run the title's own code.
    pub fn runs_title(self) -> bool {
        matches!(self, Class::Title { .. } | Class::TitleRecording)
    }

    pub fn name(self) -> &'static str {
        match self {
            Class::Title { .. } => "title",
            Class::TitleRecording => "title-recording",
            Class::Present => "present",
            Class::Audio => "audio",
            Class::Io => "io",
            Class::Compile => "compile",
            Class::Background => "background",
        }
    }

    fn from_code(code: u8, priority: i32) -> Option<Class> {
        Some(match code {
            0 => Class::Title { priority },
            1 => Class::TitleRecording,
            2 => Class::Present,
            3 => Class::Audio,
            4 => Class::Io,
            5 => Class::Compile,
            6 => Class::Background,
            _ => return None,
        })
    }
}

const TIME_CRITICAL: i32 = 15;
const LOWEST: i32 = -2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slice {
    Prompt,
    Frame,
    Usual,
}

impl Slice {
    fn give(self, tid: u32) {
        let ns = match self {
            Slice::Prompt => 200_000,
            Slice::Frame => 500_000,
            Slice::Usual => 0,
        };
        let _ = sys::set_fair_slice(tid, ns);
        priority::hint(tid, if self == Slice::Prompt { Hint::Prompt } else { Hint::Usual });
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Info {
    pub tid: u32,
    pub class: Class,
    name: [u8; NAME_MAX],
    name_len: u8,
    pub stack_low: usize,
    pub stack_high: usize,
    /// Monotonic nanoseconds when the thread registered.
    pub start_ns: u64,
}

impl Info {
    pub fn name(&self) -> &str {
        std::str::from_utf8(&self.name[..usize::from(self.name_len)]).unwrap_or("?")
    }
}

const SLOTS: usize = 16_384;
const PROBES: usize = 64;
/// How many times a reader retries a slot a writer was halfway through. A writer holds a slot for
/// a few stores, so a reader that loses this many times gets no answer rather than a stall.
const RETRIES: usize = 8;
pub const NO_REGISTRATION: u64 = u64::MAX;
/// How long a writer waits for a slot another writer holds. A write is a few stores, so one held
/// this long belongs to a thread that is stopped (`SuspendThread` inside it) or long off its CPU,
/// and the write is given up rather than wait until that thread runs again.
const WRITE_WAIT: std::time::Duration = std::time::Duration::from_millis(20);

/// One slot of the registry: a seqlock. The fields are plain atomics written under an odd
/// `generation` and published under an even one: a reader that sees the same even generation
/// before and after the copy has a consistent set. `tid` is the slot's owner, `0` when it is free:
/// a thread claims a free slot by its tid and gives it back, under a write, when it exits. `taken`
/// says a slot was ever claimed and only goes true, so a probe does not stop at a slot that is
/// free again.
struct Slot {
    taken: AtomicBool,
    live: AtomicBool,
    generation: AtomicU64,
    tid: AtomicU32,
    registration: AtomicU64,
    class: AtomicU8,
    priority: AtomicI32,
    name: [AtomicU8; NAME_MAX],
    name_len: AtomicU8,
    stack_low: AtomicUsize,
    stack_high: AtomicUsize,
    start_ns: AtomicU64,
}

impl Slot {
    const fn new() -> Slot {
        Slot {
            taken: AtomicBool::new(false),
            live: AtomicBool::new(false),
            generation: AtomicU64::new(0),
            tid: AtomicU32::new(0),
            registration: AtomicU64::new(NO_REGISTRATION),
            class: AtomicU8::new(0),
            priority: AtomicI32::new(0),
            name: [const { AtomicU8::new(0) }; NAME_MAX],
            name_len: AtomicU8::new(0),
            stack_low: AtomicUsize::new(0),
            stack_high: AtomicUsize::new(0),
            start_ns: AtomicU64::new(0),
        }
    }

    /// Starts a write: the generation goes odd (taken with acquire, so a writer after another
    /// sees its stores), then a release fence, so no store that follows is seen before the odd
    /// generation. Two writers on one slot (the thread registering or exiting, and
    /// `SetThreadPriority` from another) take turns here: a writer spins a little, then yields,
    /// and gets `None` once the other has held the slot for [`WRITE_WAIT`]. No writer runs in a
    /// signal handler, so it may yield.
    fn begin_write(&self) -> Option<u64> {
        let (mut spins, mut deadline) = (0, None);
        loop {
            let even = self.generation.load(Ordering::Relaxed);
            if even & 1 == 0
                && self
                    .generation
                    .compare_exchange_weak(even, even + 1, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
            {
                fence(Ordering::Release);
                return Some(even + 1);
            }
            if spins < 64 {
                spins += 1;
                std::hint::spin_loop();
                continue;
            }
            let now = clock::monotonic();
            if now >= *deadline.get_or_insert(now + WRITE_WAIT) {
                return None;
            }
            std::thread::yield_now();
        }
    }

    fn end_write(&self, odd: u64) {
        self.generation.store(odd + 1, Ordering::Release);
    }
}

static TABLE: [Slot; SLOTS] = [const { Slot::new() }; SLOTS];

static STARTED: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);
static LIVE: AtomicU64 = AtomicU64::new(0);
static FULL_SAID: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// The calling thread's registration (its number in the run, class and name), for the line
    /// its exit writes: taken by the first of its guard's drop and `ExitThread`'s
    /// [`forget_current`], so the thread leaves once.
    static CURRENT: RefCell<Option<(u64, Class, String)>> = const { RefCell::new(None) };
}

type Birth = Box<dyn FnOnce() + Send>;

struct Nursery {
    nice: i32,
    births: Mutex<mpsc::Sender<Birth>>,
}

static NURSERY: OnceLock<Nursery> = OnceLock::new();

pub fn open_nursery() -> std::io::Result<()> {
    let (births, asked) = mpsc::channel::<Birth>();
    // Keep the nursery at the caller's nice so `born_usual` never inherits a lowered
    // background priority onto newly spawned frame or title threads.
    spawn_inner(Class::Background, "pengvin-nursery", 0, false, move || {
        asked.into_iter().for_each(|birth| birth());
    })?;
    let _ = NURSERY.set(Nursery {
        nice: current_nice(),
        births: Mutex::new(births),
    });
    Ok(())
}

pub(crate) fn born_usual<T: Send + 'static>(birth: impl FnOnce() -> T + Send + 'static) -> T {
    let nursery = NURSERY.get();
    let Some(nursery) = nursery.filter(|nursery| current_nice() > nursery.nice) else {
        return birth();
    };
    let (send, born) = mpsc::sync_channel(1);
    let sent = nursery
        .births
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .send(Box::new(move || {
            let _ = send.send(birth());
        }));
    if let Err(mpsc::SendError(birth)) = sent {
        birth();
    }
    born.recv().unwrap()
}

fn home(tid: u32) -> usize {
    let hashed = u64::from(tid).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (hashed >> (64 - SLOTS.trailing_zeros())) as usize
}

pub use crate::sys::tid;

pub fn register_current(class: Class, name: &str) -> Result<Registration, String> {
    crate::fault::alternate_stack()?;
    Ok(enter(class, name))
}

fn enter(class: Class, name: &str) -> Registration {
    let tid = tid();
    set_name(name);
    let number = STARTED.fetch_add(1, Ordering::Relaxed);
    let live = LIVE.fetch_add(1, Ordering::Relaxed) + 1;
    PEAK.fetch_max(live, Ordering::Relaxed);
    if !register(tid, number, class, name, stack_bounds())
        && !FULL_SAID.swap(true, Ordering::Relaxed)
    {
        eprintln!(
            "error: the thread registry has no slot for tid {tid} ({name}): every slot near its \
             home is live or held by a stopped writer, so it and any later thread with no free \
             slot run unregistered and a fault on them names no class; {SLOTS} slots, {} threads \
             started, {} live at most",
            STARTED.load(Ordering::Relaxed),
            PEAK.load(Ordering::Relaxed),
        );
    }
    class.slice().give(tid);
    log('+', tid, class, name);
    pengvin_probe::enter(name);
    CURRENT.with_borrow_mut(|current| *current = Some((number, class, name.to_string())));
    if class.runs_title() {
        wait_while_title_starts_held();
    }
    Registration {
        number,
        _on_this_thread: PhantomData,
    }
}

/// 1 while title threads are stopped for a patch ([`hold_title_starts`]).
static TITLE_STARTS_HELD: AtomicU32 = AtomicU32::new(0);

/// A title thread that registers from here on waits, before it runs anything, until
/// [`release_title_starts`]; one already registered is in [`live`] for whoever called this. One
/// holder at a time.
pub fn hold_title_starts() {
    TITLE_STARTS_HELD.store(1, Ordering::SeqCst);
    // Pairs with the fence in `wait_while_title_starts_held`: either that thread sees the hold, or
    // the holder's next look at the registry sees that thread live.
    fence(Ordering::SeqCst);
}

pub fn release_title_starts() {
    TITLE_STARTS_HELD.store(0, Ordering::Release);
    crate::futex::wake(&TITLE_STARTS_HELD, u32::MAX);
}

fn wait_while_title_starts_held() {
    fence(Ordering::SeqCst);
    while TITLE_STARTS_HELD.load(Ordering::Acquire) != 0 {
        crate::futex::wait(&TITLE_STARTS_HELD, 1, clock::Deadline::Never);
    }
}

/// Forgets the calling thread's registration when it drops. Dropping it before the thread returns
/// is what keeps a tid from being read for the thread that comes after; [`spawn`] and
/// [`register_current`] do that for their threads, and a caller that registers by hand must too.
/// It stays on the thread that registered.
pub struct Registration {
    number: u64,
    _on_this_thread: PhantomData<*const ()>,
}

impl Drop for Registration {
    fn drop(&mut self) {
        leave(Some(self.number));
    }
}

/// Forgets the calling thread's registration now, for an exit that does not return through the
/// guard (`ExitThread` on a thread `CreateThread` did not start ends it with `pthread_exit`).
/// A thread that is not registered, or already left, is left alone.
pub fn forget_current() {
    leave(None);
}

pub fn current_registration() -> u64 {
    CURRENT
        .try_with(|current| current.borrow().as_ref().map(|(number, ..)| *number))
        .ok()
        .flatten()
        .unwrap_or(NO_REGISTRATION)
}

pub fn current_class() -> Option<Class> {
    CURRENT
        .try_with(|current| current.borrow().as_ref().map(|(_, class, _)| *class))
        .ok()
        .flatten()
}

/// Forgets the calling thread's registration, only if it is registration `number` when one is
/// given (a guard forgets its own, not one made after `ExitThread` forgot it).
fn leave(number: Option<u64>) {
    let taken = CURRENT.try_with(|current| {
        let mut current = current.borrow_mut();
        match &*current {
            Some((ours, ..)) if number.is_none_or(|number| number == *ours) => current.take(),
            _ => None,
        }
    });
    let Ok(Some((_, class, name))) = taken else {
        return;
    };
    let tid = tid();
    unregister(tid);
    priority::forget(tid);
    LIVE.fetch_sub(1, Ordering::Relaxed);
    pengvin_probe::leave();
    log('-', tid, class, &name);
}

/// The new thread's first call is [`crate::fault::alternate_stack`], and this waits for it: its
/// error is the spawn's, and the thread then ends without running `f`. It returns before the new
/// thread is in the registry: a caller that needs it there waits for the thread itself.
/// The thread starts on the process's CPUs, not on those its creator was confined to
/// ([`crate::cpu::unpin_current`]); one that belongs on fewer confines itself in `f`.
pub fn spawn<F, T>(
    class: Class,
    name: &str,
    stack: usize,
    f: F,
) -> std::io::Result<std::thread::JoinHandle<T>>
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    spawn_inner(class, name, stack, true, f)
}

fn spawn_inner<F, T>(
    class: Class,
    name: &str,
    stack: usize,
    lower_for_class: bool,
    f: F,
) -> std::io::Result<std::thread::JoinHandle<T>>
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    let mut builder = std::thread::Builder::new().name(name.to_string());
    if stack > 0 {
        builder = builder.stack_size(stack);
    }
    let registered = name.to_string();
    // Read here, in the parent: the new thread's own CPUs are its creator's.
    crate::cpu::host();
    let (ready, started) = std::sync::mpsc::sync_channel(1);
    let run = move || {
        if let Err(why) = crate::fault::alternate_stack() {
            let _ = ready.send(Err(why));
            // Nobody joins this thread: the spawn returns the error. `resume_unwind` ends it
            // without the panic hook and drops `f` on the way out.
            std::panic::resume_unwind(Box::new("no alternate signal stack"));
        }
        // Before `ready`, so what the caller sets on the thread afterwards stays. A refusal (a
        // cpuset that changed) leaves the creator's CPUs.
        let _ = crate::cpu::unpin_current();
        let _ = ready.send(Ok(()));
        let _registration = enter(class, &registered);
        if lower_for_class && matches!(class, Class::Background) {
            lower_current(10);
        }
        f()
    };
    let handle = born_usual(move || builder.spawn(run))?;
    match started.recv() {
        Ok(Ok(())) => Ok(handle),
        Ok(Err(why)) => Err(std::io::Error::other(why)),
        Err(_) => Err(std::io::Error::other(
            "the new thread ended before its first call",
        )),
    }
}

static LOG: OnceLock<std::fs::File> = OnceLock::new();

/// Appends a line to `path` for every start and exit of a thread the runtime starts from here on.
pub fn log_to(path: &std::path::Path) {
    if let Ok(file) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = LOG.set(file);
    }
}

/// One line of the thread log: `monotonic_ns  +|-  tid  class  name`, tab-separated, the clock
/// `CLOCK_MONOTONIC` as `threads.py` samples it. A tid's class at a time is the last `+` at or
/// before it with no `-` between, so a short-lived thread and a reused tid both come out right.
fn line(at_ns: u64, sign: char, tid: u32, class: Class, name: &str) -> String {
    format!("{at_ns}\t{sign}\t{tid}\t{}\t{name}\n", class.name())
}

fn log(sign: char, tid: u32, class: Class, name: &str) {
    if let Some(mut file) = LOG.get() {
        let at_ns = clock::monotonic().as_nanos() as u64;
        let _ = file.write_all(line(at_ns, sign, tid, class, name).as_bytes());
    }
}

fn get_tid_nice(tid: u32) -> i32 {
    sys::priority(tid).unwrap_or(0)
}

pub fn current_nice() -> i32 {
    get_tid_nice(tid())
}

/// On Linux `RLIMIT_NICE` is encoded as `ceiling = 20 - nice` for `rlim_cur >= 1`:
/// `1..=19` map to positive floors `19..=1`, `20` maps to `0`, and `21..=40` map to `-1..=-20`.
pub fn nice_floor() -> Option<i32> {
    let (cur, _) = sys::rlimit(libc::RLIMIT_NICE).ok().filter(|&(cur, _)| cur != 0)?;
    let cur = cur.min(40) as i32;
    Some((20 - cur).clamp(-20, 19))
}

/// Lowers the calling thread to `nice` (`setpriority` on its own tid): a higher nice value needs
/// no privilege, so the only refusal is a nice already above it, which keeps the lower one.
pub fn lower_current(nice: i32) -> i32 {
    let tid = tid();
    if get_tid_nice(tid) < nice {
        let _ = sys::set_priority(tid, nice);
    }
    get_tid_nice(tid)
}

pub fn fall_behind() -> std::io::Result<()> {
    BEHIND.set(true);
    lower_current(19);
    priority::hint(tid(), Hint::Behind);
    sys::set_idle_policy(tid())
}

/// Raises the calling thread toward `nice` (lower numeric nice value, e.g. `-5` for above-normal),
/// respecting the process's `RLIMIT_NICE` / `CAP_SYS_NICE`. If `target` is refused with `EACCES`
/// or `EPERM` and `nice_floor()` permits a partial raise below the current nice, retries at that
/// floor so partial `RLIMIT_NICE` grants are still used. Returns `(raised_or_met, nice_after)`:
/// `true` if the thread is already at or above `nice` or `setpriority` succeeded (fully or to the
/// `RLIMIT_NICE` floor), and `false` if the kernel refused any raise. Never lowers priority.
pub fn raise_current(nice: i32) -> (bool, i32) {
    let target = nice.clamp(-20, 19);
    let tid = tid();
    let now = get_tid_nice(tid);
    if now <= target {
        return (true, now);
    }
    let ok = match sys::set_priority(tid, target) {
        Ok(()) => true,
        Err(error)
            if matches!(error.raw_os_error(), Some(libc::EACCES | libc::EPERM))
                && let Some(floor) = nice_floor()
                && floor > target
                && floor < now =>
        {
            sys::set_priority(tid, floor).is_ok()
        }
        Err(_) => false,
    };
    (ok, get_tid_nice(tid))
}

/// Sets the calling thread's timer slack (`PR_SET_TIMERSLACK`, inherited by child threads) to `ns`
/// nanoseconds (must be non-zero; `0` would reset to default) and returns the resulting slack in
pub fn set_timer_slack_ns(ns: u64) -> Option<u64> {
    if ns == 0 {
        return None;
    }
    sys::set_timer_slack(ns).ok()?;
    sys::timer_slack().ok()
}

/// Sets the class of a registered thread that runs title code to the Windows `priority` the title
/// gave it (`SetThreadPriority`), under the slot's generation like any write, only while the slot
/// still holds `registration` ([`current_registration`] on the thread when its handle was made):
/// a handle to a thread that has exited never reaches a later thread the kernel gave its tid.
/// Another class has no priority, and a tid that is not registered is left alone.
pub fn set_title_priority(tid: u32, registration: u64, priority: i32) {
    let Some(slot) = find(tid) else {
        return;
    };
    // A slot held by a stopped writer keeps the priority it had.
    let Some(odd) = slot.begin_write() else {
        return;
    };
    if slot.registration.load(Ordering::Relaxed) == registration
        && slot.class.load(Ordering::Relaxed) == 0
    {
        let was = slot.priority.swap(priority, Ordering::Relaxed);
        let [had, slice] = [was, priority].map(|priority| Class::Title { priority }.slice());
        if had != slice {
            slice.give(tid);
            // Mirror `Slice::Usual` (`priority <= -2`) into Linux nice only when RLIMIT_NICE
            // allows restoring back to the nursery's nice, so a title thread that later raises
            // its priority never gets stuck at nice +5. Do not alter `priority == -1` or `+1/+2`
            // nice values, as title worker pools depend on even scheduling across normal/below-normal
            // workers to avoid priority-inversion stalls.
            if let Some(nursery) = NURSERY.get()
                && let Some(floor) = nice_floor()
                && floor < 5
            {
                let restore = nursery.nice.max(floor);
                if slice == Slice::Usual {
                    let _ = sys::set_priority(tid, 5);
                } else if had == Slice::Usual {
                    let _ = sys::set_priority(tid, restore);
                }
            }
        }
    }
    slot.end_write(odd);
}

pub fn prefer_latency() {
    prefer_latency_of(tid());
}

pub fn prefer_latency_of(tid: u32) {
    Slice::Prompt.give(tid);
}

fn find(tid: u32) -> Option<&'static Slot> {
    if tid == 0 {
        return None;
    }
    let home = home(tid);
    for probe in 0..PROBES {
        let slot = &TABLE[(home + probe) % SLOTS];
        if !slot.taken.load(Ordering::Acquire) {
            return None;
        }
        if slot.tid.load(Ordering::Acquire) == tid {
            return Some(slot);
        }
    }
    None
}

thread_local! {
    static BEHIND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub fn is_behind() -> bool {
    BEHIND.get()
}

/// The registry's entry for `tid`, copied out: `None` when the thread is not registered (or has
/// exited). Takes no lock and allocates nothing, so a signal handler can call it.
pub fn info(tid: u32) -> Option<Info> {
    let slot = find(tid)?;
    for _ in 0..RETRIES {
        let before = slot.generation.load(Ordering::Acquire);
        if before & 1 != 0 {
            std::hint::spin_loop();
            continue;
        }
        let owner = slot.tid.load(Ordering::Relaxed);
        let live = slot.live.load(Ordering::Relaxed);
        let code = slot.class.load(Ordering::Relaxed);
        let priority = slot.priority.load(Ordering::Relaxed);
        let mut name = [0u8; NAME_MAX];
        for (at, byte) in name.iter_mut().enumerate() {
            *byte = slot.name[at].load(Ordering::Relaxed);
        }
        let name_len = slot.name_len.load(Ordering::Relaxed);
        let stack_low = slot.stack_low.load(Ordering::Relaxed);
        let stack_high = slot.stack_high.load(Ordering::Relaxed);
        let start_ns = slot.start_ns.load(Ordering::Relaxed);
        // No copy above is seen after the generation that follows.
        fence(Ordering::Acquire);
        if slot.generation.load(Ordering::Relaxed) == before {
            // The slot was given back since `find`, and is free, claimed but not yet written, or
            // another thread's.
            if !live || owner != tid {
                return None;
            }
            return Some(Info {
                tid,
                class: Class::from_code(code, priority)?,
                name,
                name_len,
                stack_low,
                stack_high,
                start_ns,
            });
        }
    }
    None
}

pub fn live() -> impl Iterator<Item = Info> {
    (0..SLOTS).filter_map(|at| {
        let slot = &TABLE[at];
        if !slot.taken.load(Ordering::Acquire) || !slot.live.load(Ordering::Acquire) {
            return None;
        }
        info(slot.tid.load(Ordering::Acquire))
    })
}

fn register(
    tid: u32,
    number: u64,
    class: Class,
    name: &str,
    (stack_low, stack_high): (usize, usize),
) -> bool {
    let (code, priority) = class.code();
    let name = name.as_bytes();
    let name_len = name.len().min(NAME_MAX);
    let fill = |slot: &Slot| {
        let Some(odd) = slot.begin_write() else {
            return false;
        };
        slot.registration.store(number, Ordering::Relaxed);
        slot.class.store(code, Ordering::Relaxed);
        slot.priority.store(priority, Ordering::Relaxed);
        for (at, byte) in slot.name.iter().enumerate() {
            byte.store(name.get(at).copied().unwrap_or(0), Ordering::Relaxed);
        }
        slot.name_len.store(name_len as u8, Ordering::Relaxed);
        slot.stack_low.store(stack_low, Ordering::Relaxed);
        slot.stack_high.store(stack_high, Ordering::Relaxed);
        slot.start_ns
            .store(clock::monotonic().as_nanos() as u64, Ordering::Relaxed);
        slot.end_write(odd);
        slot.live.store(true, Ordering::Release);
        true
    };
    if let Some(slot) = find(tid) {
        return fill(slot);
    }
    let home = home(tid);
    for probe in 0..PROBES {
        let slot = &TABLE[(home + probe) % SLOTS];
        if slot.tid.load(Ordering::Acquire) != 0 {
            continue;
        }
        // Taken before it is claimed, so a probe for a thread further on never stops here.
        slot.taken.store(true, Ordering::Release);
        if slot
            .tid
            .compare_exchange(0, tid, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            continue;
        }
        if fill(slot) {
            return true;
        }
        // Held by a stopped writer: given back, and the next free slot is tried.
        slot.tid.store(0, Ordering::Release);
    }
    false
}

/// Marks `tid`'s entry gone and gives its slot back, under a write, so a reader halfway through
/// a copy of it sees the slot change. A slot held by a stopped writer stays the exited tid's, not
/// live, until that tid registers again.
fn unregister(tid: u32) {
    if let Some(slot) = find(tid) {
        slot.live.store(false, Ordering::Release);
        if let Some(odd) = slot.begin_write() {
            slot.registration.store(NO_REGISTRATION, Ordering::Relaxed);
            slot.tid.store(0, Ordering::Release);
            slot.end_write(odd);
        }
    }
}

fn set_name(name: &str) {
    let mut short = name.as_bytes()[..name.len().min(15)].to_vec();
    for byte in &mut short {
        if *byte == 0 {
            *byte = b'_';
        }
    }
    if let Ok(c) = CString::new(short) {
        let _ = sys::set_thread_name(&c);
    }
}

fn stack_bounds() -> (usize, usize) {
    match sys::stack() {
        Ok(stack) if stack.start != 0 => (stack.start, stack.end),
        _ => (0, 0),
    }
}

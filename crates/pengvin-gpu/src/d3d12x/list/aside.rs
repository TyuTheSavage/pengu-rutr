use std::cell::{Cell, UnsafeCell};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use pengvin_probe::Mutex;

use super::super::barriers::{
    BUFFER_BARRIER_BYTES, D3d12BarrierGroup, GLOBAL_BARRIER_BYTES, MOST_READ, TEXTURE_BARRIER_BYTES,
};
use super::{CommandList, S_OK, This};

const ROOM: u32 = 64;
const HEAPS: usize = 2;
const SPINS: u32 = 1000;

const EMPTY: u32 = 0;
const READY: u32 = 1;
const PLAYING: u32 = 2;

const SETTLED: u32 = 0;
const WAITED: u32 = 1 << 31;

enum Step {
    Heaps(u32, [This; HEAPS]),
    Barriers(usize, usize),
}

struct Job {
    list: This,
    allocator: This,
    steps: Vec<Step>,
    groups: Vec<D3d12BarrierGroup>,
    words: Vec<u64>,
    closes: bool,
}

#[repr(align(64))]
struct Slot {
    state: AtomicU32,
    job: UnsafeCell<Job>,
}

unsafe impl Sync for Slot {}

static LINE: [Slot; ROOM as usize] = [const {
    Slot {
        state: AtomicU32::new(EMPTY),
        job: UnsafeCell::new(Job {
            list: std::ptr::null(),
            allocator: std::ptr::null(),
            steps: Vec::new(),
            groups: Vec::new(),
            words: Vec::new(),
            closes: false,
        }),
    }
}; ROOM as usize];

#[repr(align(64))]
struct Count(AtomicU32);

impl std::ops::Deref for Count {
    type Target = AtomicU32;

    #[inline(always)]
    fn deref(&self) -> &AtomicU32 {
        &self.0
    }
}

static WRITTEN: Count = Count(AtomicU32::new(0));
static TAKEN: Count = Count(AtomicU32::new(0));
static PLAYED: Count = Count(AtomicU32::new(0));
static WRITER: AtomicBool = AtomicBool::new(false);
static ASLEEP: AtomicU32 = AtomicU32::new(0);
static STOPPING: AtomicBool = AtomicBool::new(false);
static HELPER: Mutex<Option<std::thread::JoinHandle<()>>> = Mutex::new(None);

thread_local! {
    static WRITING: Cell<bool> = const { Cell::new(false) };
    static BEGUN: Cell<This> = const { Cell::new(std::ptr::null()) };
    static INSIDE: Cell<This> = const { Cell::new(std::ptr::null()) };
}

fn slot(at: u32) -> &'static Slot {
    &LINE[(at % ROOM) as usize]
}

fn word<'a>(this: This) -> &'a AtomicU32 {
    unsafe { &*std::ptr::addr_of!((*this.cast::<CommandList>()).aside) }
}

pub fn run<R>(run: impl FnOnce() -> R) -> R {
    if !helped() || WRITER.swap(true, Ordering::Acquire) {
        return run();
    }
    WRITING.set(true);
    let out = run();
    WRITING.set(false);
    publish();
    WRITER.store(false, Ordering::Release);
    out
}

pub fn drain() {
    let written = WRITTEN.load(Ordering::Acquire);
    if PLAYED.load(Ordering::Acquire) == written {
        return;
    }
    let _waiting = pengvin_probe::span!("d3d12x: barrier lists set aside are waited for");
    while play_next() {}
    while written.wrapping_sub(PLAYED.load(Ordering::Acquire)) as i32 > 0 {
        std::hint::spin_loop();
    }
}

pub(super) fn reset(this: This, allocator: This, pipeline: This) -> bool {
    if !WRITING.get() || !pipeline.is_null() || allocator.is_null() {
        return false;
    }
    publish();
    settle(this);
    let at = WRITTEN.load(Ordering::Relaxed);
    if !unsafe { &*this.cast::<CommandList>() }.closed
        || slot(at).state.load(Ordering::Acquire) != EMPTY
    {
        return false;
    }
    let job = unsafe { &mut *slot(at).job.get() };
    job.list = this;
    job.allocator = allocator;
    job.steps.clear();
    job.groups.clear();
    job.words.clear();
    job.closes = false;
    word(this).store(at % ROOM + 1, Ordering::Release);
    BEGUN.set(this);
    true
}

fn begun<'a>(this: This) -> Option<&'a mut Job> {
    (BEGUN.get() == this && !this.is_null())
        .then(|| unsafe { &mut *slot(WRITTEN.load(Ordering::Relaxed)).job.get() })
}

pub(super) fn heaps(this: This, count: u32, heaps: *const This) -> bool {
    let Some(job) = begun(this) else { return false };
    if count as usize > HEAPS {
        return false;
    }
    let mut kept = [std::ptr::null(); HEAPS];
    for (at, kept) in kept.iter_mut().take(count as usize).enumerate() {
        *kept = unsafe { heaps.add(at).read_unaligned() };
    }
    job.steps.push(Step::Heaps(count, kept));
    true
}

pub(super) fn barriers(this: This, count: u32, groups: *const D3d12BarrierGroup) -> bool {
    let Some(job) = begun(this) else { return false };
    let given = unsafe { std::slice::from_raw_parts(groups, count as usize) };
    let bytes = |g: &D3d12BarrierGroup| match g.ty {
        _ if g.count > MOST_READ => None,
        0 => Some(g.count as usize * GLOBAL_BARRIER_BYTES),
        1 => Some(g.count as usize * TEXTURE_BARRIER_BYTES),
        2 => Some(g.count as usize * BUFFER_BARRIER_BYTES),
        _ => None,
    };
    if given.iter().any(|g| bytes(g).is_none()) {
        return false;
    }
    let first = job.groups.len();
    for g in given {
        let mut ptr = g.ptr;
        let words = bytes(g).unwrap_or(0) / 8;
        if words != 0 && !ptr.is_null() {
            let at = job.words.len();
            job.words.reserve(words);
            unsafe {
                ptr.copy_to_nonoverlapping(job.words.as_mut_ptr().add(at).cast(), words * 8);
                job.words.set_len(at + words);
            }
            ptr = std::ptr::without_provenance(at + 1);
        }
        job.groups.push(D3d12BarrierGroup {
            ty: g.ty,
            count: g.count,
            ptr,
        });
    }
    job.steps.push(Step::Barriers(first, given.len()));
    true
}

pub(super) fn close(this: This) -> bool {
    let Some(job) = begun(this) else { return false };
    job.closes = true;
    publish();
    true
}

fn publish() {
    if BEGUN.replace(std::ptr::null()).is_null() {
        return;
    }
    let at = WRITTEN.load(Ordering::Relaxed);
    slot(at).state.store(READY, Ordering::Release);
    WRITTEN.store(at.wrapping_add(1), Ordering::SeqCst);
    if ASLEEP.load(Ordering::SeqCst) != 0 && ASLEEP.swap(0, Ordering::SeqCst) != 0 {
        pengvin_linux::futex::wake(&ASLEEP, 1);
    }
}

#[inline(always)]
pub(super) fn settle(this: This) {
    if word(this).load(Ordering::Acquire) != SETTLED {
        settle_now(this);
    }
}

#[cold]
#[inline(never)]
fn settle_now(this: This) {
    if INSIDE.get() == this {
        return;
    }
    if BEGUN.get() == this {
        publish();
    }
    let _waiting = pengvin_probe::span!("d3d12x: a barrier list set aside is waited for");
    let mut spins = 0;
    loop {
        let now = word(this).load(Ordering::Acquire);
        if now == SETTLED {
            return;
        }
        play(slot((now & !WAITED) - 1));
        if spins < SPINS {
            spins += 1;
            std::hint::spin_loop();
        } else if now & WAITED != 0
            || word(this)
                .compare_exchange(now, now | WAITED, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            pengvin_linux::futex::wait(
                word(this),
                now | WAITED,
                pengvin_linux::clock::Deadline::Never,
            );
        }
    }
}

fn play_next() -> bool {
    let at = TAKEN.load(Ordering::Acquire);
    if WRITTEN.load(Ordering::SeqCst).wrapping_sub(at) as i32 <= 0 {
        return false;
    }
    if TAKEN
        .compare_exchange(at, at.wrapping_add(1), Ordering::AcqRel, Ordering::Relaxed)
        .is_ok()
    {
        play(slot(at));
    }
    true
}

fn play(slot: &Slot) {
    if slot
        .state
        .compare_exchange(READY, PLAYING, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    let job = unsafe { &mut *slot.job.get() };
    let this = job.list;
    let before = INSIDE.replace(this);
    job.record();
    INSIDE.set(before);
    let waited = word(this).swap(SETTLED, Ordering::AcqRel) & WAITED != 0;
    if waited {
        pengvin_linux::futex::wake(word(this), u32::MAX);
    }
    slot.state.store(EMPTY, Ordering::Release);
    PLAYED.fetch_add(1, Ordering::AcqRel);
}

impl Job {
    fn record(&mut self) {
        let began = super::reset_now(self.list, self.allocator, std::ptr::null());
        if began != S_OK {
            tracing::error!(began, "a barrier list set aside did not begin");
        }
        let words = self.words.as_ptr();
        for g in &mut self.groups {
            if g.count != 0 && !g.ptr.is_null() {
                g.ptr = unsafe { words.add(g.ptr.addr() - 1) }.cast();
            }
        }
        for step in &self.steps {
            match *step {
                Step::Heaps(count, ref heaps) => super::heaps_now(self.list, count, heaps.as_ptr()),
                Step::Barriers(first, count) => {
                    super::barriers_now(self.list, count as u32, self.groups[first..].as_ptr())
                }
            }
        }
        if self.closes {
            let closed = super::close_now(self.list);
            if closed != S_OK {
                tracing::error!(closed, "a barrier list set aside did not close");
            }
        }
    }
}

fn helped() -> bool {
    static HELPED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HELPED.get_or_init(|| {
        match pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Present, "pengvin-barriers", 0, playing) {
            Ok(helper) => {
                *HELPER.lock().unwrap_or_else(|e| e.into_inner()) = Some(helper);
                if unsafe { libc::atexit(stop) } != 0 {
                    tracing::warn!("the thread that records barrier lists is not stopped at exit");
                }
                tracing::info!("barrier lists are recorded by a thread of ours");
                true
            }
            Err(error) => {
                tracing::error!(%error, "could not start the thread that records barrier lists: the title's records them");
                false
            }
        }
    })
}

extern "C" fn stop() {
    STOPPING.store(true, Ordering::SeqCst);
    ASLEEP.store(0, Ordering::SeqCst);
    pengvin_linux::futex::wake(&ASLEEP, 1);
    let helper = HELPER.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(helper) = helper {
        let _ = helper.join();
    }
}

fn playing() {
    crate::topology::pin_background_worker();
    let mut spins = 0;
    while !STOPPING.load(Ordering::SeqCst) {
        if play_next() {
            spins = 0;
        } else if spins < SPINS {
            spins += 1;
            std::hint::spin_loop();
        } else {
            ASLEEP.store(1, Ordering::SeqCst);
            if TAKEN.load(Ordering::SeqCst) == WRITTEN.load(Ordering::SeqCst)
                && !STOPPING.load(Ordering::SeqCst)
            {
                pengvin_linux::futex::wait(&ASLEEP, 1, pengvin_linux::clock::Deadline::Never);
            }
            ASLEEP.store(0, Ordering::SeqCst);
            spins = 0;
        }
    }
}

use super::{Job, QUEUES, Queue, RENDER_WORKERS, SIGNALS, SIM_WORKERS, backlog};
use pengvin_linux::wait;
use pengvin_win32::sync::SetEvent;
use std::cell::Cell;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

const IDLE: u32 = 0;
const AWAKE: u32 = 1;
const CALLED: u32 = 2;
const WATCHING: u32 = 3;

const SEATS: usize = 16;

thread_local! {
    static ROAMS: Cell<bool> = const { Cell::new(false) };
    static BESIDE: Cell<bool> = const { Cell::new(false) };
}

#[repr(C)]
struct Worker {
    thread: usize,
    queue: *mut Queue,
    active: AtomicU32,
    _reserved: u32,
    event: *mut c_void,
    lane: u32,
    _spare: u32,
    rested: AtomicU64,
    _rest: [u8; 16],
}

const _: () = {
    assert!(size_of::<Worker>() == 64);
    assert!(std::mem::offset_of!(Worker, active) == 0x10);
    assert!(std::mem::offset_of!(Worker, event) == 0x18);
    assert!(std::mem::offset_of!(Worker, lane) == 0x20);
    assert!(std::mem::offset_of!(Worker, rested) == 0x28);
};

impl Worker {
    #[inline(always)]
    fn rests(&self) -> bool {
        matches!(self.active.load(Ordering::SeqCst), IDLE | WATCHING)
    }

    fn call(&self) -> bool {
        let mut seen = self.active.load(Ordering::Relaxed);
        while matches!(seen, IDLE | WATCHING) {
            match self
                .active
                .compare_exchange(seen, CALLED, Ordering::SeqCst, Ordering::Relaxed)
            {
                Ok(_) => {
                    if seen == IDLE {
                        SetEvent(self.event);
                    }
                    return true;
                }
                Err(now) => seen = now,
            }
        }
        false
    }
}

#[derive(Clone, Copy)]
pub(super) struct Member {
    queue: *mut Queue,
    records: bool,
    lane: u32,
}

impl Member {
    pub(super) const NONE: Self = Self {
        queue: ptr::null_mut(),
        records: false,
        lane: 0,
    };

    pub(super) unsafe fn of(queue: *mut Queue, lane: usize) -> Self {
        Self {
            queue,
            records: unsafe { (*queue).index } == 1,
            lane: lane as u32,
        }
    }

    #[inline(always)]
    pub(super) fn near(&self) -> bool {
        !self.records
    }

    unsafe fn worker(&self) -> &'static Worker {
        unsafe { &*((*self.queue).workers as *const Worker).add(self.lane as usize) }
    }

    pub(super) unsafe fn stand(
        &self,
        queue: *mut Queue,
        take: impl Fn(*mut Queue) -> *mut Job,
    ) -> *mut Job {
        if queue != self.queue || unsafe { (*queue).index } > 1 {
            return ptr::null_mut();
        }
        let active = &unsafe { self.worker() }.active;
        let window = wait::worker_window();
        if window == 0 {
            return ptr::null_mut();
        }
        loop {
            if active
                .compare_exchange(IDLE, WATCHING, Ordering::SeqCst, Ordering::Relaxed)
                .is_err()
            {
                return ptr::null_mut();
            }
            let called = wait::changed(active, WATCHING, window);
            if !called
                && active
                    .compare_exchange(WATCHING, IDLE, Ordering::SeqCst, Ordering::Relaxed)
                    .is_ok()
            {
                wait::skip_handoff();
                return ptr::null_mut();
            }
            let mut job = take(queue);
            if job.is_null() {
                let source = unsafe { (*queue).source.load(Ordering::Acquire) };
                if !source.is_null() {
                    job = take(source);
                }
            }
            if job.is_null() {
                active.swap(IDLE, Ordering::SeqCst);
                job = take(queue);
                if !job.is_null() {
                    active.swap(AWAKE, Ordering::SeqCst);
                }
            }
            if !job.is_null() {
                return job;
            }
        }
    }

    #[inline(always)]
    pub(super) fn rest(&self) {
        if self.queue.is_null() {
            return;
        }
        unsafe { self.worker() }
            .rested
            .store(unsafe { std::arch::x86_64::_rdtsc() }, Ordering::Relaxed);
        if self.records && !ROAMS.replace(true) {
            roam();
        }
    }
}

#[cold]
fn roam() {
    if let Some(cpus) = &pengvin_gpu::topology::plan().render
        && let Err(error) = pengvin_gpu::topology::pin_title_worker(cpus)
    {
        tracing::debug!(%cpus, %error, "job queue: keeping the render worker on the CPUs it had");
    }
}

unsafe fn workers<'a>(queue: *mut Queue, limit: u32) -> &'a [Worker] {
    unsafe {
        let first = (*queue).workers as *const Worker;
        if first.is_null() {
            return &[];
        }
        std::slice::from_raw_parts(first, (*queue).count.min(limit) as usize)
    }
}

#[inline(always)]
pub(super) fn seat_driver() {
    if !BESIDE.get() && wait::drives() {
        BESIDE.set(true);
        move_driver();
    }
}

#[cold]
fn move_driver() {
    if let Err(error) = pengvin_gpu::topology::pin_title_driver() {
        tracing::debug!(%error, "job queue: keeping the title's main thread on its side");
    }
}

#[inline(always)]
pub(super) unsafe fn arrived(worker: *const u8) {
    let active = unsafe { &(*worker.cast::<Worker>()).active };
    if active.load(Ordering::Relaxed) == CALLED {
        active.store(AWAKE, Ordering::Relaxed);
    }
}

fn raise_rested(crew: &[Worker], missing: u32) -> u32 {
    let usual = match crew.first() {
        Some(worker) if unsafe { (*worker.queue).index } == 1 => RENDER_WORKERS,
        Some(_) => SIM_WORKERS,
        None => return missing,
    };
    let mut idle = [(false, 0, 0); SEATS];
    let mut count = 0;
    for (seat, worker) in crew.iter().enumerate().take(SEATS) {
        if worker.rests() {
            let near = seat < usual as usize;
            idle[count] = (near, worker.rested.load(Ordering::Relaxed), seat);
            count += 1;
        }
    }
    let idle = &mut idle[..count];
    idle.sort_unstable_by(|a, b| b.cmp(a));
    let mut left = missing;
    for &(_, _, seat) in idle.iter() {
        if left == 0 {
            break;
        }
        left -= u32::from(crew[seat].call());
    }
    left
}

pub(super) unsafe fn full(queue: *mut Queue) -> bool {
    let crew = unsafe {
        match (*queue).index {
            1 => workers(queue, RENDER_WORKERS),
            _ => workers(queue, u32::MAX),
        }
    };
    !crew.is_empty()
        && crew
            .iter()
            .all(|worker| worker.active.load(Ordering::Relaxed) == AWAKE)
}

pub(super) unsafe fn call(
    queue: *mut Queue,
    limit: u32,
    ready: impl FnOnce(u32) -> u32,
    hands: u32,
) {
    let crew = unsafe { workers(queue, limit) };
    let mut idle = 0;
    let mut coming = hands;
    for worker in crew {
        match worker.active.load(Ordering::SeqCst) {
            IDLE | WATCHING => idle += 1,
            CALLED => coming += 1,
            _ => {}
        }
    }
    if idle != 0 {
        raise(crew, ready(idle + coming).saturating_sub(coming).min(idle));
    }
}

fn raise(crew: &[Worker], missing: u32) {
    if missing == 0 {
        return;
    }
    let mut left = raise_rested(crew, missing);
    for worker in crew {
        if left == 0 {
            break;
        }
        left -= u32::from(worker.call());
    }
}

pub(super) unsafe fn rouse(queue: *mut Queue, active: u32, limit: u32) {
    let crew = unsafe { workers(queue, limit) };
    let awake = crew.iter().filter(|worker| !worker.rests()).count() as u32;
    raise(crew, active.min(crew.len() as u32).saturating_sub(awake));
}

pub(super) unsafe fn rests(queue: *mut Queue, limit: u32) -> bool {
    unsafe { workers(queue, limit) }.iter().any(Worker::rests)
}

pub(super) unsafe fn beckon(queue: *mut Queue, count: u32) {
    if !SIGNALS.get().unwrap().split {
        return;
    }
    let limit = match unsafe { (*queue).index } {
        0 => SIM_WORKERS,
        1 => RENDER_WORKERS,
        _ => return,
    };
    raise(unsafe { workers(queue, limit) }, count.min(limit));
}

pub(super) unsafe fn summon(queue: *mut Queue, helpers: u32) {
    raise(unsafe { workers(queue, SIM_WORKERS) }, helpers);
}

impl Member {
    pub(super) fn crew(&self) -> Option<usize> {
        if self.queue.is_null() {
            return None;
        }
        let index = unsafe { (*self.queue).index } as usize;
        (index < 2).then_some(index)
    }

    pub(super) unsafe fn leaving(&self, queue: *mut Queue) -> bool {
        self.queue == queue
            && idle(unsafe { &*((*queue).workers as *const Worker).add(self.lane as usize) })
    }
}

fn idle(worker: &Worker) -> bool {
    !matches!(worker.active.load(Ordering::SeqCst), AWAKE | CALLED)
}

unsafe fn seated<'a>(queue: *mut Queue) -> &'a [Worker] {
    unsafe {
        let limit = match (*queue).index {
            0 => SIM_WORKERS,
            _ => RENDER_WORKERS,
        };
        workers(queue, limit)
    }
}

pub(super) unsafe fn resting(queue: *mut Queue) -> u32 {
    unsafe { seated(queue) }
        .iter()
        .filter(|&worker| idle(worker))
        .count() as u32
}

pub(super) unsafe fn invite(queue: *mut Queue, helpers: u32) {
    raise(unsafe { seated(queue) }, helpers);
}

pub(super) fn rescue() {
    let signals = SIGNALS.get().unwrap();
    let queues = (signals.base + QUEUES) as *mut Queue;
    let mut waiting = 0;
    unsafe {
        for queue in [queues, queues.cast::<u8>().add(64).cast::<Queue>()] {
            let ready = backlog(queue, 32);
            let crew = seated(queue);
            if ready == 0 || !crew.iter().any(Worker::rests) {
                continue;
            }
            waiting += ready;
            for worker in crew {
                if signals.split
                    || worker
                        .active
                        .compare_exchange(IDLE, AWAKE, Ordering::SeqCst, Ordering::Relaxed)
                        .is_ok()
                {
                    SetEvent(worker.event);
                }
            }
        }
    }
    if waiting != 0 {
        tracing::debug!(waiting, "job queue: woke every worker for a long wait");
    }
}

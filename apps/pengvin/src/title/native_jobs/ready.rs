mod calls;
mod crew;
mod worker;

pub(super) use worker::{
    Origin, adopt, batch, due, home_rests, identify, level, objects, origin, pressing, resting,
    resting_at_home, runs,
};

use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, AtomicU16, AtomicU32, Ordering};

use pengvin_gpu::topology::{RENDER_WORKERS, SIM_WORKERS};
use pengvin_loader::replace::{Entry, ReplaceError, replace_all};

const SLOTS: usize = 2048;
const GROUP: usize = 1024;
const BATCH: usize = 16;
const QUEUES: usize = 0x71b_fd00;
const DRIVER_TICKS: u32 = 13_600_000;
const WORKER_TICKS: u32 = 10_200_000;

#[repr(C)]
struct Ring {
    tail: AtomicU32,
    head: AtomicU32,
    turns: [AtomicU32; SLOTS],
    jobs: [*mut Job; SLOTS],
}

#[repr(C)]
pub(super) struct Job {
    run: usize,
    pending: AtomicU16,
    successors: u8,
    queue: u8,
    priority: u8,
    weight: u8,
}

#[repr(C)]
pub(super) struct Queue {
    workers: usize,
    rings: *mut Ring,
    index: u32,
    count: u32,
    highest: u32,
    weight: AtomicU32,
    running: AtomicU32,
    helpers: AtomicPtr<Queue>,
    source: AtomicPtr<Queue>,
}

const _: () = {
    assert!(size_of::<Job>() == 16);
    assert!(size_of::<Ring>() == 0x6008);
    assert!(std::mem::offset_of!(Ring, jobs) == 0x2008);
    assert!(std::mem::offset_of!(Queue, weight) == 0x1c);
    assert!(std::mem::offset_of!(Queue, helpers) == 0x28);
    assert!(std::mem::offset_of!(Queue, source) == 0x30);
    assert!(std::mem::offset_of!(Job, priority) == 0xc);
};

type Run = unsafe extern "win64" fn(*mut Job) -> u8;

impl Job {
    pub(super) fn ticket(run: Run, queue: u8, priority: u8, weight: u8) -> Self {
        Self {
            run: run as usize,
            pending: AtomicU16::new(0),
            successors: 0,
            queue,
            priority,
            weight,
        }
    }
}

impl Queue {
    pub(super) unsafe fn weigh(queue: *mut Self, weight: u8) {
        unsafe {
            (*queue)
                .weight
                .fetch_add(u32::from(weight), Ordering::SeqCst)
        };
    }
}

impl Ring {
    const fn empty() -> Self {
        let mut turns = [const { AtomicU32::new(0) }; SLOTS];
        let mut i = 0;
        while i < SLOTS {
            turns[i] = AtomicU32::new(i as u32);
            i += 1;
        }
        Self {
            tail: AtomicU32::new(0),
            head: AtomicU32::new(0),
            turns,
            jobs: [std::ptr::null_mut(); SLOTS],
        }
    }

    #[inline(always)]
    unsafe fn push(ring: *mut Self, mut jobs: *const *mut Job, mut count: usize) {
        unsafe {
            let tail = &(*ring).tail;
            while count != 0 {
                let pos = tail.load(Ordering::Relaxed);
                let slot = pos as usize & (SLOTS - 1);
                let mut n = 0;
                while n < count.min(SLOTS - slot)
                    && (*ring).turns[slot + n].load(Ordering::Acquire) == pos.wrapping_add(n as u32)
                {
                    n += 1;
                }
                if n == 0 {
                    std::hint::spin_loop();
                    continue;
                }
                if tail
                    .compare_exchange_weak(
                        pos,
                        pos.wrapping_add(n as u32),
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    )
                    .is_err()
                {
                    continue;
                }
                for i in 0..n {
                    (*ring).jobs[slot + i] = jobs.add(i).read();
                    (*ring).turns[slot + i]
                        .store(pos.wrapping_add(i as u32 + 1), Ordering::Release);
                }
                jobs = jobs.add(n);
                count -= n;
            }
        }
    }
}

type Wake = unsafe extern "win64" fn(*mut Queue, u32);

struct Signals {
    base: usize,
    split: bool,
    queue: Wake,
}

static SIGNALS: OnceLock<Signals> = OnceLock::new();

unsafe fn backlog(queue: *mut Queue, limit: u32) -> u32 {
    unsafe {
        let mut ready = if (*queue).index == 1 {
            worker::guests()
        } else {
            0
        };
        for priority in (0..=(*queue).highest as i32).rev() {
            let ring = (*queue).rings.add(priority as usize);
            let tail = (*ring).tail.load(Ordering::Relaxed);
            let head = (*ring).head.load(Ordering::Relaxed);
            let n = tail.wrapping_sub(head);
            if n <= SLOTS as u32 {
                ready += n;
            }
            ready += worker::waiting(queue, priority as usize);
            if ready >= limit {
                return limit;
            }
        }
        ready
    }
}

unsafe extern "win64" fn wake(queue: *mut Queue, weight: u32) {
    unsafe { wake_beside(queue, weight, 0) }
}

unsafe fn notify(queue: *mut Queue, weight: u32, hands: u32) {
    let signals = SIGNALS.get().unwrap();
    unsafe {
        if signals.split {
            wake_beside(queue, weight, hands);
        } else {
            (signals.queue)(queue, weight);
        }
    }
}

unsafe fn wake_beside(queue: *mut Queue, weight: u32, hands: u32) {
    unsafe {
        let signals = SIGNALS.get().unwrap();
        let wanted = weight.wrapping_add(15) >> 4;
        let sim = (*queue).index == 0 && (*queue).count == SIM_WORKERS;
        let count = (*queue).count;
        if (*queue).helpers.load(Ordering::Acquire).is_null()
            && !crew::rests(queue, count)
            && ((*queue).index != 1 || worker::guests() == 0)
        {
            return;
        }
        let queued = (sim && wanted < count).then(|| backlog(queue, count + RENDER_WORKERS));
        let active = wanted.max(queued.unwrap_or(0).min(count));
        crew::rouse(queue, active, count);
        crew::call(queue, count, |limit| backlog(queue, limit), hands);
        if (*queue).index == 1 && worker::guests() != 0 && crew::full(queue) {
            let sim = (signals.base + QUEUES) as *mut Queue;
            crew::call(sim, SIM_WORKERS, |limit| worker::guests().min(limit), 0);
        }
        if active < count {
            return;
        }
        let helpers = (*queue).helpers.load(Ordering::Acquire);
        if helpers.is_null() {
            return;
        }
        let mut overflow = active - count;
        if sim
            && overflow < RENDER_WORKERS
            && (*helpers).index == 1
            && (*helpers).count == RENDER_WORKERS
            && (*helpers).source.load(Ordering::Acquire) == queue
            && (*helpers).weight.load(Ordering::Acquire) == 0
        {
            let pending = queued.unwrap_or_else(|| backlog(queue, count + RENDER_WORKERS));
            let spare = pending.saturating_sub(count);
            let extra = if wanted >= count {
                pending.min(2).max(spare)
            } else {
                spare
            };
            overflow = overflow.max(extra);
        }
        if overflow != 0 {
            crew::rouse(helpers, overflow, RENDER_WORKERS);
        }
    }
}

pub(super) fn summon(helpers: u32) {
    let signals = SIGNALS.get().unwrap();
    let queue = (signals.base + QUEUES) as *mut Queue;
    unsafe {
        if signals.split {
            crew::summon(queue, helpers);
        } else {
            let weight = (*queue).weight.load(Ordering::Acquire);
            (signals.queue)(queue, weight.wrapping_add(helpers.min(SIM_WORKERS) * 16));
        }
    }
}

pub(super) fn invite(index: usize, helpers: u32) {
    if helpers != 0 {
        unsafe { crew::invite(crew_queue(index), helpers) };
    }
}

pub(super) fn crew_queue(index: usize) -> *mut Queue {
    let first = (SIGNALS.get().unwrap().base + QUEUES) as *mut Queue;
    first.cast::<u8>().wrapping_add(index * 64).cast()
}

unsafe extern "win64" fn publish(queue: *mut Queue, jobs: *const *mut Job, count: u32) {
    unsafe {
        if pengvin_probe::attached() && !pengvin_probe::bare() {
            for i in 0..count as usize {
                worker::ready(jobs.add(i).read());
            }
        }
        if count == 1 {
            let job = jobs.read();
            let weight = (*job).weight as u32;
            worker::single(queue, job);
            let old = (*queue).weight.fetch_add(weight, Ordering::SeqCst);
            (SIGNALS.get().unwrap().queue)(queue, old.wrapping_add(weight));
            return;
        }
        let mut first = 0;
        let mut known = None;
        let mut early = count as usize > BATCH;
        loop {
            let end = (first + GROUP).min(count as usize);
            let mut weight = 0;
            while first < end {
                let job = jobs.add(first).read();
                let place = known.take().unwrap_or_else(|| worker::place(queue, job));
                let ring = worker::ring(queue, place);
                weight += (*job).weight as u32;
                known = (first + 1 < end).then(|| worker::place(queue, jobs.add(first + 1).read()));
                if known != Some(place) {
                    Ring::push(ring, &raw const job, 1);
                    first += 1;
                    if std::mem::take(&mut early) {
                        crew::beckon(queue, count);
                    }
                    continue;
                }
                known = None;
                weight += (*jobs.add(first + 1).read()).weight as u32;
                let mut next = first + 2;
                while next < end.min(first + BATCH) {
                    let other = jobs.add(next).read();
                    let after = worker::place(queue, other);
                    if after != place {
                        known = Some(after);
                        break;
                    }
                    if next + 4 < end {
                        _mm_prefetch::<_MM_HINT_T0>(jobs.add(next + 4).read().cast());
                    }
                    weight += (*other).weight as u32;
                    next += 1;
                }
                Ring::push(ring, jobs.add(first), next - first);
                first = next;
                if std::mem::take(&mut early) {
                    crew::beckon(queue, count);
                }
            }
            let old = (*queue).weight.fetch_add(weight, Ordering::SeqCst);
            (SIGNALS.get().unwrap().queue)(queue, old.wrapping_add(weight));
            if first == count as usize {
                break;
            }
        }
    }
}

unsafe extern "win64" fn issue(rings: *mut Ring, job: *mut Job) {
    unsafe {
        if pengvin_probe::attached() && !pengvin_probe::bare() {
            worker::ready(job);
        }
        worker::issue(rings, job);
    }
}

unsafe extern "win64" fn publish_rows(queue: *mut Queue, rows: *mut u8, count: u32, stride: u32) {
    unsafe {
        if count == 1 {
            let job = rows.cast::<Job>();
            return publish(queue, &raw const job, 1);
        }
        let trace = pengvin_probe::attached() && !pengvin_probe::bare();
        let mut first = 0;
        let mut jobs = [std::ptr::null_mut::<Job>(); BATCH];
        let signals = SIGNALS.get().unwrap();
        let mut known = None;
        let mut early = count as usize > BATCH;
        loop {
            let end = (first + GROUP).min(count as usize);
            let mut weight = 0u32;
            while first < end {
                let mut n = 0;
                let mut place = 0;
                while n < BATCH && first < end {
                    let job = rows
                        .add((first as u32).wrapping_mul(stride) as usize)
                        .cast::<Job>();
                    let next = known.take().unwrap_or_else(|| worker::place(queue, job));
                    if n != 0 && place != next {
                        known = Some(next);
                        break;
                    }
                    if trace {
                        worker::ready(job);
                    }
                    place = next;
                    weight += (*job).weight as u32;
                    jobs[n] = job;
                    first += 1;
                    n += 1;
                }
                Ring::push(worker::ring(queue, place), jobs.as_ptr(), n);
                if std::mem::take(&mut early) {
                    crew::beckon(queue, count);
                }
            }
            let old = (*queue).weight.fetch_add(weight, Ordering::SeqCst);
            (signals.queue)(queue, old.wrapping_add(weight));
            if first == count as usize {
                break;
            }
        }
    }
}

unsafe fn queues(first: u32, second: u32) -> [*mut Queue; 2] {
    let base = (SIGNALS.get().unwrap().base + QUEUES) as *mut Queue;
    [first, second].map(|index| base.cast::<u8>().wrapping_add(index as usize * 64).cast())
}

unsafe extern "win64" fn lend(helper: u32, owner: u32) {
    unsafe {
        pengvin_linux::wait::watch_driver_stalls();
        if SIGNALS.get().unwrap().split {
            pengvin_linux::wait::enable_driver_handoffs();
            pengvin_linux::wait::set_handoff_windows(WORKER_TICKS, DRIVER_TICKS);
            crew::seat_driver();
        }
        let [helper, owner] = queues(helper, owner);
        (*helper).source.store(owner, Ordering::Release);
        (*owner).helpers.store(helper, Ordering::Release);
    }
}

unsafe fn install_lending(base: usize) -> Result<(), ReplaceError> {
    let code = |at: usize| unsafe { std::slice::from_raw_parts((base + at) as *const u8, 0x26) };
    let link = 0x221_c4c0;
    if blake3::hash(code(link)).to_hex().as_str()
        != "e01c949901a019589de74e2fea0a9c30b1d2864009f962f28284d53d66105a0c"
    {
        tracing::warn!("job queue: keeping the title's helper windows, instructions differ");
        return Ok(());
    }
    let entry = Entry {
        name: "lend_workers",
        at: base + link,
        expected: &code(link)[..11],
        with: lend as *const () as usize,
    };
    match unsafe { replace_all(&[entry], &[]) } {
        Ok(_) => {}
        Err(error @ ReplaceError::NotPutBack { .. }) => return Err(error),
        Err(error) => tracing::warn!(%error, "job queue: keeping the title's helper windows"),
    }
    Ok(())
}

unsafe fn extend(base: usize) -> Result<(), ReplaceError> {
    if !unsafe { super::identity::install(base) }? {
        return Ok(());
    }
    unsafe { calls::install(base) }
}

pub(super) unsafe fn install(base: usize) -> Result<(), ReplaceError> {
    let at = base + 0x4da_4110;
    let body = unsafe { std::slice::from_raw_parts(at as *const u8, 0x1c6) };
    let consumer = unsafe { std::slice::from_raw_parts((base + 0x4d9_da50) as *const u8, 0x51) };
    if blake3::hash(body).to_hex().as_str()
        != "c8f6cb71c4f70406d2ebc68e9949ac118da8b9ba85bebd9230dfc86826f9f1a9"
        || blake3::hash(consumer).to_hex().as_str()
            != "83d59f8f5f5ffb9f8c7ae69c79705e3590716ba79b005ed7d4efc6cabe88160a"
    {
        tracing::warn!("job queue: keeping the title's publisher, queue instructions differ");
        return Ok(());
    }
    let signal = base + 0x4da_4200;
    let split = pengvin_gpu::topology::plan().shares_render_workers();
    let publisher = body[..16].to_vec();
    let dispatcher = body[0xf0..0x101].to_vec();
    let rows = unsafe { std::slice::from_raw_parts((base + 0x527_18e0) as *const u8, 0x92) };
    if blake3::hash(rows).to_hex().as_str()
        != "86d190d9a2aa8cc76db3748494a1e5b9787a3a38c6fede6d0d6c298afa5cc6b8"
    {
        tracing::warn!("job queue: keeping the title's worker, row instructions differ");
        return Ok(());
    }
    let rows = rows[..16].to_vec();
    let entries = [
        Entry {
            name: "publish_job_rows",
            at: base + 0x527_18e0,
            expected: &rows,
            with: publish_rows as *const () as usize,
        },
        Entry {
            name: "issue_ready_job",
            at: base + 0x4da_41a0,
            expected: &body[0x90..0x9e],
            with: issue as *const () as usize,
        },
        Entry {
            name: "publish_jobs",
            at,
            expected: &publisher,
            with: publish as *const () as usize,
        },
        Entry {
            name: "wake_helpers",
            at: signal,
            expected: &dispatcher,
            with: wake as *const () as usize,
        },
    ];
    let signals = Signals {
        base,
        split,
        queue: if split {
            wake
        } else {
            unsafe { std::mem::transmute::<usize, Wake>(signal) }
        },
    };
    if SIGNALS.set(signals).is_err() {
        return Ok(());
    }
    match unsafe { replace_all(&entries[..3 + usize::from(split)], &[]) } {
        Ok(_) => {
            tracing::info!(split, "job queue: publishing ready jobs by priority");
            if unsafe { worker::install(base) }? {
                unsafe { install_lending(base) }?;
                pengvin_linux::wait::on_driver_stall(crew::rescue);
                if split {
                    unsafe { extend(base) }?;
                }
            }
        }
        Err(error @ ReplaceError::NotPutBack { .. }) => return Err(error),
        Err(error) => tracing::warn!(%error, "job queue: keeping the title's publisher"),
    }
    Ok(())
}

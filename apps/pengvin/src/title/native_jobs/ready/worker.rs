use super::crew::{self, Member};
use super::{Job, QUEUES, Queue, RENDER_WORKERS, Ring, SIGNALS, SIM_WORKERS, SLOTS, notify};
use crate::title::native_jobs::{fan, simulation};
use pengvin_loader::{
    near,
    replace::{ReplaceError, patch_group},
};
use std::cell::{Cell, UnsafeCell};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, Ordering, fence};

const LOCAL: usize = 16;
const PRIORITIES: usize = 7;
const SINGLE: u32 = 1 << LOCAL;
const FAMILIES: usize = 4096;
const LITTER: usize = 4;
const BATCH_RUN: usize = 0x489_6390;
const BATCH_LINK: usize = 0x50;

const RUNGS: [(u32, u8, u8); 32] = [
    (0x4200, 5, 1),
    (0x196c50, 5, 1),
    (0x22b2810, 5, 1),
    (0x26777b0, 5, 1),
    (0x29ecec0, 5, 6),
    (0x29ed500, 5, 6),
    (0x2db5b40, 4, 2),
    (0x2db5b40, 5, 1),
    (0x3929e60, 5, 1),
    (0x394b410, 5, 4),
    (0x3d671b0, 4, 3),
    (0x3d75410, 5, 3),
    (0x3d75ee0, 5, 1),
    (0x3d76090, 5, 3),
    (0x3d768c0, 5, 4),
    (0x3d76920, 5, 1),
    (0x3d76930, 5, 1),
    (0x3d76980, 5, 1),
    (0x3d77310, 5, 4),
    (0x3d7cfb0, 5, 4),
    (0x3d82cc0, 5, 2),
    (0x3d8a7d0, 5, 4),
    (0x3d961c0, 5, 4),
    (0x3d96580, 5, 1),
    (0x3e5fbb0, 5, 1),
    (0x3fb2750, 0, 6),
    (0x4029700, 4, 2),
    (0x4834480, 5, 3),
    (0x4834530, 5, 1),
    (0x48b4b20, 1, 6),
    (0x4a6f8f0, 2, 4),
    (0x50f85a0, 2, 6),
];

const CROSSES: [usize; 3] = [0x494c90, 0x23e00f0, 0x3d758a0];
const GUEST: u8 = u8::MAX;
const VISIT: i32 = 3;
const GUEST_ROOM: u32 = SLOTS as u32 / 2;

const MARKS: [u64; FAMILIES / 64] = {
    let mut marks = [0; FAMILIES / 64];
    let mut i = 0;
    while i < RUNGS.len() {
        let at = (RUNGS[i].0 as usize >> 4) % FAMILIES;
        marks[at / 64] |= 1 << (at % 64);
        i += 1;
    }
    marks
};

struct Guests(UnsafeCell<Ring>);

unsafe impl Sync for Guests {}

static GUESTS: Guests = Guests(UnsafeCell::new(Ring::empty()));

static CONSUMER: AtomicBool = AtomicBool::new(false);

#[repr(align(64))]
struct Lanes {
    ready: AtomicU32,
    last_single: AtomicU32,
    jobs: [AtomicPtr<Job>; LOCAL + 1],
}

static LANES: [[Lanes; PRIORITIES]; 2] = [const {
    [const {
        Lanes {
            ready: AtomicU32::new(0),
            last_single: AtomicU32::new(u32::MAX),
            jobs: [const { AtomicPtr::new(ptr::null_mut()) }; LOCAL + 1],
        }
    }; PRIORITIES]
}; 2];

#[derive(Default, Clone, Copy)]
struct Trace {
    task: usize,
    kind: usize,
    family: usize,
    objects: u32,
    reused: u32,
}

#[derive(Default, Clone, Copy)]
pub(in crate::title::native_jobs) struct Origin {
    task: usize,
    family: usize,
}

thread_local! {
    static ACTIVE: Cell<Trace> = const { Cell::new(Trace { task: 0, kind: 0, family: 0, objects: 0, reused: 0 }) };
    static LOCAL_ID: Cell<usize> = const { Cell::new(LOCAL) };
    static LEVEL: Cell<i32> = const { Cell::new(-1) };
    static MEMBER: Cell<Member> = const { Cell::new(Member::NONE) };
    static BATCH: Cell<usize> = const { Cell::new(0) };
}

pub(in crate::title::native_jobs) fn runs() -> bool {
    CONSUMER.load(Ordering::Acquire)
}

pub(in crate::title::native_jobs) fn batch() -> usize {
    BATCH.get()
}

#[inline(always)]
pub(in crate::title::native_jobs) fn identify(family: usize) {
    if pengvin_probe::attached() {
        let mut t = ACTIVE.get();
        t.family = family;
        ACTIVE.set(t);
    }
}

#[inline(always)]
pub(in crate::title::native_jobs) fn objects(count: u32, reused: u32) {
    if pengvin_probe::attached() {
        let mut t = ACTIVE.get();
        t.objects = t.objects.saturating_add(count);
        t.reused = t.reused.saturating_add(reused);
        ACTIVE.set(t);
    }
}

pub(in crate::title::native_jobs) fn level() -> Option<usize> {
    usize::try_from(LEVEL.get()).ok()
}

pub(in crate::title::native_jobs) fn origin() -> Origin {
    if !pengvin_probe::attached() {
        return Origin::default();
    }
    let t = ACTIVE.get();
    Origin {
        task: t.task,
        family: if t.family == 0 { t.kind } else { t.family },
    }
}

pub(in crate::title::native_jobs) fn adopt(origin: Origin) {
    if pengvin_probe::attached() && !pengvin_probe::bare() {
        identify(origin.family);
        pengvin_probe::emit!(TaskReady {
            task: ACTIVE.get().task,
            parent: origin.task
        });
    }
}

pub(in crate::title::native_jobs) fn pressing(level: usize) -> bool {
    let queue = (SIGNALS.get().unwrap().base + QUEUES) as *mut Queue;
    unsafe { higher(queue, level as u8) }
}

pub(in crate::title::native_jobs) fn due(crew: usize) -> bool {
    unsafe { super::backlog(super::crew_queue(crew), 1) != 0 }
}

pub(in crate::title::native_jobs) fn resting() -> Option<(usize, u32)> {
    let own = MEMBER.get().crew()?;
    let count = |crew: usize| unsafe { crew::resting(super::crew_queue(crew)) };
    Some(match count(own) {
        0 => match count(1 - own) {
            0 => (own, 0),
            there => (1 - own, there),
        },
        here => (own, here),
    })
}

pub(in crate::title::native_jobs) fn resting_at_home() -> Option<u32> {
    MEMBER.get().crew()?;
    Some(home_rests())
}

pub(in crate::title::native_jobs) fn home_rests() -> u32 {
    if SIGNALS.get().is_none() {
        return 0;
    }
    unsafe { crew::resting(super::crew_queue(0)) }
}

#[inline(always)]
pub(super) fn ready(job: *mut Job) {
    pengvin_probe::emit!(TaskReady {
        task: job.addr(),
        parent: ACTIVE.get().task
    });
}

impl Lanes {
    fn offer(&self, lane: usize, job: *mut Job) -> bool {
        let slot = &self.jobs[lane];
        if slot
            .compare_exchange(ptr::null_mut(), job, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
        {
            return false;
        }
        self.ready.fetch_or(1 << lane, Ordering::Release);
        true
    }

    fn claim(&self, mut mask: u32) -> *mut Job {
        while mask != 0 {
            let i = mask.trailing_zeros();
            let bit = 1 << i;
            let prior = self.ready.fetch_and(!bit, Ordering::AcqRel);
            if prior & bit != 0 {
                return self.jobs[i as usize].swap(ptr::null_mut(), Ordering::Acquire);
            }
            mask = prior;
        }
        ptr::null_mut()
    }
}

impl Ring {
    #[inline(always)]
    pub(super) unsafe fn pop(ring: *mut Ring) -> *mut Job {
        unsafe {
            let head = &(*ring).head;
            let mut pos = head.load(Ordering::Acquire);
            // `tail` and `head` sit on the same cache line; skip touching `turns[slot]`
            // (up to 8 KiB away) on empty priority rings.
            if (*ring).tail.load(Ordering::Acquire) == pos {
                return ptr::null_mut();
            }
            loop {
                let slot = pos as usize & (SLOTS - 1);
                let turn = &(*ring).turns[slot];
                let next = pos.wrapping_add(1);
                let diff = turn.load(Ordering::Acquire).wrapping_sub(next) as i32;
                if diff < 0 {
                    return ptr::null_mut();
                }
                if diff > 0 {
                    pos = head.load(Ordering::Relaxed);
                    continue;
                }
                match head.compare_exchange_weak(pos, next, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => {
                        let job = (*ring).jobs[slot];
                        turn.store(pos.wrapping_add(SLOTS as u32), Ordering::Release);
                        return job;
                    }
                    Err(new) => pos = new,
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn local_queue(queue: *mut Queue) -> Option<&'static [Lanes; PRIORITIES]> {
    let s = SIGNALS.get()?;
    if !s.split {
        return None;
    }
    let index = queue.addr().wrapping_sub(s.base + 0x71b_fd00);
    if index & 63 != 0 {
        return None;
    }
    LANES.get(index >> 6)
}

#[inline(always)]
unsafe fn local(queue: *mut Queue, priority: usize) -> Option<&'static Lanes> {
    unsafe { local_queue(queue) }?.get(priority)
}

pub(super) unsafe fn waiting(queue: *mut Queue, priority: usize) -> u32 {
    unsafe { local(queue, priority) }.map_or(0, |l| l.ready.load(Ordering::Relaxed).count_ones())
}

unsafe extern "win64" fn pop(queue: *mut Queue) -> *mut Job {
    let member = MEMBER.get();
    let take = |queue: *mut Queue| unsafe { take(queue, member.near() && (*queue).index == 0) };
    let job = take(queue);
    if !job.is_null() {
        return job;
    }
    member.rest();
    unsafe { member.stand(queue, take) }
}

#[inline(always)]
unsafe fn take(queue: *mut Queue, fans: bool) -> *mut Job {
    unsafe {
        let guest = if receives(queue) {
            guest_level(queue)
        } else {
            -1
        };
        let highest = (*queue).highest as i32;
        let index = (*queue).index;
        let rings = (*queue).rings;
        let all_lanes = local_queue(queue);
        let local_id = LOCAL_ID.get();
        let mine_mask = SINGLE | (1 << local_id);
        for priority in (0..=highest).rev() {
            if priority == guest && index == 1 {
                let job = Ring::pop(GUESTS.0.get());
                if !job.is_null() {
                    return job;
                }
            }
            if fans && fan::open(priority as usize) {
                let job = fan::join(priority as usize, local_id as u32);
                if !job.is_null() {
                    return job;
                }
            }
            let lanes = all_lanes.and_then(|l| l.get(priority as usize));
            let pending = lanes.map_or(0, |l| l.ready.load(Ordering::Acquire));
            if pending != 0 {
                let mine = pending & mine_mask;
                if mine != 0 {
                    let job = lanes.unwrap().claim(mine);
                    if !job.is_null() {
                        pengvin_probe::total!("worker local continuations", 1);
                        return job;
                    }
                }
            }
            let job = Ring::pop(rings.add(priority as usize));
            if !job.is_null() {
                return job;
            }
            if pending != 0 {
                let job = lanes.unwrap().claim(pending);
                if !job.is_null() {
                    pengvin_probe::total!("worker stolen continuations", 1);
                    return job;
                }
            }
            if priority == guest && index == 0 {
                let job = Ring::pop(GUESTS.0.get());
                if !job.is_null() {
                    pengvin_probe::total!("simulation workers took recording jobs", 1);
                    return job;
                }
            }
        }
        let crew = index as usize;
        if fan::offered(crew) && MEMBER.get().leaving(queue) {
            let job = fan::join_offer(crew, local_id as u32);
            if !job.is_null() && super::backlog(queue, 1) != 0 {
                notify(queue, (*queue).weight.load(Ordering::SeqCst), 0);
            }
            return job;
        }
        ptr::null_mut()
    }
}

unsafe fn higher(queue: *mut Queue, priority: u8) -> bool {
    unsafe {
        if (*queue).index == 1 && guests() != 0 && guest_level(queue) > i32::from(priority) {
            return true;
        }
        let highest = (*queue).highest as i32;
        let rings = (*queue).rings;
        let all_lanes = local_queue(queue);
        for i in (priority as i32 + 1..=highest).rev() {
            let ring = rings.add(i as usize);
            if (*ring).tail.load(Ordering::Relaxed) != (*ring).head.load(Ordering::Relaxed)
                || all_lanes
                    .and_then(|a| a.get(i as usize))
                    .is_some_and(|l| l.ready.load(Ordering::Relaxed) != 0)
            {
                return true;
            }
        }
        false
    }
}

pub(super) unsafe fn family(job: *mut Job, base: usize) -> usize {
    unsafe {
        let run = (*job).run;
        let target = match run.wrapping_sub(base) {
            0x256_fa70 => {
                let group = job.cast::<u8>().add(0x18).cast::<*const u8>().read();
                group.add(0xb0).cast::<usize>().read()
            }
            0x257_0310 => {
                let group = job.cast::<u8>().add(0x18).cast::<*const u8>().read();
                let invoke = group.add(0x30).cast::<usize>().read();
                if invoke == base + 0x512_9810 || invoke == simulation::ranges() {
                    group.add(group.align_offset(16) + 8).cast::<usize>().read()
                } else {
                    invoke
                }
            }
            0x257_05c0 => {
                let work = job.cast::<u8>().add(0x18).cast::<*const u8>().read();
                work.add(0x50).cast::<usize>().read()
            }
            0x48b_4670 if job.cast::<u8>().add(0x30).read() != 0 => {
                let callback = job
                    .cast::<u8>()
                    .add(0x20)
                    .cast::<*const *const usize>()
                    .read();
                callback.read().add(1).read()
            }
            0x4ea_a040 => job.cast::<u8>().sub(0x18).cast::<usize>().read(),
            _ => run,
        };
        target.wrapping_sub(base)
    }
}

#[inline(always)]
fn moved(family: usize, priority: u8) -> Option<u8> {
    let at = (family >> 4) % FAMILIES;
    if MARKS[at / 64] >> (at % 64) & 1 == 0 {
        return None;
    }
    let key = (family as u32, priority);
    let row = RUNGS.binary_search_by_key(&key, |&(family, priority, _)| (family, priority));
    row.ok().map(|row| RUNGS[row].2)
}

#[inline(always)]
pub(super) unsafe fn rung(queue: *mut Queue, job: *mut Job) -> u8 {
    unsafe {
        let priority = (*job).priority;
        if (*queue).index > 1 || u32::from(priority) >= (*queue).highest {
            return priority;
        }
        moved(family(job, SIGNALS.get().unwrap().base), priority).unwrap_or(priority)
    }
}

unsafe fn crosses(job: *mut Job) -> bool {
    CROSSES
        .binary_search(&unsafe { family(job, SIGNALS.get().unwrap().base) })
        .is_ok()
}

#[inline(always)]
pub(super) fn guests() -> u32 {
    let ring = GUESTS.0.get();
    unsafe {
        let head = (*ring).head.load(Ordering::Relaxed);
        (*ring).tail.load(Ordering::Relaxed).wrapping_sub(head)
    }
}

#[inline(always)]
unsafe fn guest_level(queue: *mut Queue) -> i32 {
    match unsafe { (*queue).index } {
        0 => VISIT,
        _ => unsafe { (*queue).highest as i32 },
    }
}

#[inline(always)]
unsafe fn receives(queue: *mut Queue) -> bool {
    if guests() == 0 {
        return false;
    }
    match unsafe { (*queue).index } {
        0 => unsafe { crew::full(queue.cast::<u8>().add(64).cast()) },
        1 => true,
        _ => false,
    }
}

#[inline(always)]
pub(super) unsafe fn place(queue: *mut Queue, job: *mut Job) -> u8 {
    unsafe {
        if (*queue).index == 1
            && CONSUMER.load(Ordering::Acquire)
            && SIGNALS.get().unwrap().split
            && crosses(job)
            && guests() < GUEST_ROOM
        {
            return GUEST;
        }
        rung(queue, job)
    }
}

#[inline(always)]
pub(super) unsafe fn ring(queue: *mut Queue, place: u8) -> *mut Ring {
    if place == GUEST {
        GUESTS.0.get()
    } else {
        unsafe { (*queue).rings.add(place as usize) }
    }
}

pub(super) unsafe fn issue(rings: *mut Ring, job: *mut Job) {
    unsafe {
        let queue =
            (SIGNALS.get().unwrap().base + QUEUES + (*job).queue as usize * 64) as *mut Queue;
        let ring = if (*queue).rings == rings {
            ring(queue, place(queue, job))
        } else {
            rings.add((*job).priority as usize)
        };
        Ring::push(ring, &raw const job, 1);
    }
}

pub(super) unsafe fn single(queue: *mut Queue, job: *mut Job) {
    unsafe {
        let place = place(queue, job);
        let ring = ring(queue, place);
        if place == GUEST {
            return Ring::push(ring, &raw const job, 1);
        }
        let priority = place as usize;
        if (*queue).index == 1 && CONSUMER.load(Ordering::Acquire) {
            let head = (*ring).head.load(Ordering::Relaxed);
            let depth = (*ring).tail.load(Ordering::Relaxed).wrapping_sub(head);
            if ((*queue).count..=SLOTS as u32).contains(&depth)
                && let Some(lanes) = local(queue, priority)
                && lanes.ready.load(Ordering::Relaxed) & SINGLE == 0
                && lanes.last_single.swap(head, Ordering::Relaxed) != head
                && lanes.offer(LOCAL, job)
            {
                pengvin_probe::total!("worker direct deliveries", 1);
                return;
            }
        }
        Ring::push(ring, &raw const job, 1);
    }
}

unsafe fn push(queue: *mut Queue, job: *mut Job, lane: usize) {
    unsafe {
        match place(queue, job) {
            GUEST => Ring::push(GUESTS.0.get(), &raw const job, 1),
            priority => push_at(queue, job, lane, priority as usize),
        }
    }
}

unsafe fn push_at(queue: *mut Queue, job: *mut Job, lane: usize, priority: usize) {
    unsafe {
        if lane < LOCAL && local(queue, priority).is_some_and(|l| l.offer(lane, job)) {
            return;
        }
        Ring::push((*queue).rings.add(priority), &raw const job, 1);
    }
}

#[cold]
unsafe fn settle(own: *mut Queue, queues: *mut u8, lane: usize, split: bool) {
    let plan = pengvin_gpu::topology::plan();
    let count = unsafe { (*own).count };
    let sim = own == queues.cast() && count == SIM_WORKERS;
    let core = if sim {
        plan.sim_workers.as_ref().and_then(|cores| cores.get(lane))
    } else if own == queues.wrapping_add(64).cast() && count == RENDER_WORKERS {
        plan.render_workers
            .as_ref()
            .and_then(|cores| cores.get(lane))
    } else {
        None
    };
    let Some(core) = core else {
        return;
    };
    if let Err(error) = pengvin_gpu::topology::pin_title_worker(core) {
        tracing::debug!(%core, %error, "job queue: keeping the worker on its side's CPUs");
    }
    if split {
        pengvin_linux::wait::enable_worker_handoffs(sim);
    }
}

unsafe extern "win64" fn execute(mut job: *mut Job, worker: *const u8, queues: *mut u8) {
    let signals = SIGNALS.get().unwrap();
    let trace = pengvin_probe::attached() && !pengvin_probe::bare();
    unsafe {
        let own = worker.add(8).cast::<*mut Queue>().read();
        let lane = (worker.add(0x20).cast::<u32>().read() as usize).min(LOCAL);
        if LOCAL_ID.replace(lane) == LOCAL && lane < LOCAL {
            if signals.split {
                MEMBER.set(Member::of(own, lane));
            }
            settle(own, queues, lane, signals.split);
        }
        crew::arrived(worker);
        loop {
            let queue = (*job).queue;
            let priority = (*job).priority;
            let weight = (*job).weight;
            let count = (*job).successors as usize;
            let mut children = std::mem::MaybeUninit::<[*mut Job; u8::MAX as usize]>::uninit();
            let dest = children.as_mut_ptr().cast::<*mut Job>();
            ptr::copy_nonoverlapping(job.add(1).cast::<*mut Job>(), dest, count);
            let children = std::slice::from_raw_parts(dest, count);
            for &child in children {
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(child.cast());
            }
            let owner = queues.add(queue as usize * 64).cast::<Queue>();
            let alone = (*owner).count == 1;
            let (kind, began) = if trace {
                let kind = family(job, signals.base);
                ACTIVE.set(Trace {
                    task: job.addr(),
                    kind,
                    ..Trace::default()
                });
                (kind, pengvin_probe::now())
            } else {
                (0, 0)
            };
            let run =
                std::mem::transmute::<usize, unsafe extern "win64" fn(*mut Job) -> u8>((*job).run);
            LEVEL.set(if queue == 0 {
                i32::from(rung(owner, job))
            } else {
                -1
            });
            let outer = BATCH.replace(if (*job).run == signals.base + BATCH_RUN {
                job.byte_add(BATCH_LINK).cast::<usize>().read()
            } else {
                0
            });
            let done = run(job) != 0;
            BATCH.set(outer);
            if trace {
                let t = ACTIVE.take();
                pengvin_probe::emit!(TaskRun {
                    task: job.addr(),
                    family: if t.family == 0 { kind } else { t.family },
                    began,
                    queue,
                    priority,
                    done,
                    objects: t.objects,
                    reused: t.reused
                });
            }
            if !done {
                (*job).priority = (*job).priority.saturating_sub(1);
                if trace {
                    ready(job);
                }
                push_at(owner, job, LOCAL, (*job).priority as usize);
                if own != owner {
                    fence(Ordering::SeqCst);
                    notify(owner, (*owner).weight.load(Ordering::Acquire), 0);
                }
                return;
            }
            let mut delta = -(weight as i32);
            let mut forked = false;
            let mut early = if count >= LITTER && queue == 0 {
                SIM_WORKERS
            } else {
                0
            };
            let mut best = ptr::null_mut::<Job>();
            let mut score = (0, 0, 0);
            for &child in children {
                if trace {
                    pengvin_probe::emit!(TaskEdge {
                        parent: job.addr(),
                        child: child.addr()
                    });
                }
                if (*child).pending.fetch_sub(1, Ordering::SeqCst) != 1 {
                    continue;
                }
                if trace {
                    pengvin_probe::emit!(TaskReady {
                        task: child.addr(),
                        parent: job.addr()
                    });
                }
                let cost = (*child).weight;
                if (*child).queue != queue {
                    let target = queues.add((*child).queue as usize * 64).cast::<Queue>();
                    single(target, child);
                    let old = (*target).weight.fetch_add(cost as u32, Ordering::SeqCst);
                    notify(target, old.wrapping_add(cost as u32), 0);
                    continue;
                }
                delta += cost as i32;
                let level = rung(owner, child);
                let rank = (level, (*child).successors, cost);
                let first = best.is_null() && !(alone && higher(owner, level));
                let spill = if first || !alone && rank > score {
                    score = rank;
                    std::mem::replace(&mut best, child)
                } else {
                    child
                };
                if !spill.is_null() {
                    forked = true;
                    push(owner, spill, if own == owner { lane } else { LOCAL });
                    if early != 0 {
                        early -= 1;
                        crew::beckon(owner, 1);
                    }
                }
            }
            if !best.is_null() && !alone && higher(owner, score.0) {
                push(owner, best, LOCAL);
                best = ptr::null_mut();
                forked |= own != owner;
            }
            if !best.is_null() && queue == 0 && fan::open(score.0 as usize) && MEMBER.get().near() {
                push(owner, best, LOCAL);
                best = ptr::null_mut();
                forked = true;
            }
            if !best.is_null()
                && signals.split
                && queue == 1
                && own == queues.cast()
                && (*owner).helpers.load(Ordering::Acquire) != own
                && !crosses(best)
            {
                push(owner, best, LOCAL);
                best = ptr::null_mut();
                forked = true;
            }
            let share = forked && (signals.split || own != owner);
            let hands = u32::from(best.is_null() && own == owner);
            if delta != 0 {
                let old = (*owner).weight.fetch_add(delta as u32, Ordering::SeqCst);
                if delta > 0 || share {
                    notify(owner, old.wrapping_add(delta as u32), hands);
                }
            } else if share {
                fence(Ordering::SeqCst);
                notify(owner, (*owner).weight.load(Ordering::Acquire), hands);
            }
            if best.is_null() {
                return;
            }
            job = best;
        }
    }
}

pub(super) unsafe fn install(base: usize) -> Result<bool, ReplaceError> {
    for (start, end, digest) in [
        (
            0x221_c246,
            0x221_c381,
            "b949eef701dd5c46aa65865496ac0c0dd6cbe79c9e7b7a0e7a563eae8def047d",
        ),
        (
            0x4d9_d9f0,
            0x4d9_daa1,
            "5fd5946abf7dbcfac8fa8852f32a30c7d95d1f8e935c24c7063a1118203da160",
        ),
    ] {
        let code = unsafe { std::slice::from_raw_parts((base + start) as *const u8, end - start) };
        if blake3::hash(code).to_hex().as_str() != digest {
            tracing::warn!("job queue: keeping the title's worker, instructions differ");
            return Ok(false);
        }
    }
    let at = base + 0x221_c26d;
    let mut body = vec![
        0x48, 0x89, 0xd9, 0x48, 0x89, 0xf2, 0x4d, 0x89, 0xf8, 0x48, 0xb8,
    ];
    body.extend((execute as *const () as usize).to_le_bytes());
    body.extend([0xff, 0xd0, 0x31, 0xdb]);
    body.extend(near::jump(at + body.len(), base + 0x221_c254).unwrap());
    let take = near::absolute_jump(pop as *const () as usize);
    match unsafe {
        patch_group(
            "job_worker",
            [(at, body.as_slice()), (base + 0x4d9_d9f0, &take)],
        )
    } {
        Ok(()) => {
            CONSUMER.store(true, Ordering::Release);
            tracing::info!("job queue: chaining ready successors on the worker");
            Ok(true)
        }
        Err(error @ ReplaceError::NotPutBack { .. }) => Err(error),
        Err(error) => {
            tracing::warn!(%error, "job queue: keeping the title's worker");
            Ok(false)
        }
    }
}

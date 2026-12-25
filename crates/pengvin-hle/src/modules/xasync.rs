#![allow(non_snake_case)]

use std::cmp::{Ordering as CmpOrdering, Reverse};
use std::collections::{BTreeMap, BinaryHeap, HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, OnceLock, Weak};
use pengvin_probe::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use super::xgameruntime::{Guid, HRESULT, Interface, Methods, Object, S_OK, add_ref, missing, put};

pub(crate) const PROVIDER: Guid = Guid {
    data1: 0x073b_7dcb,
    data2: 0x1fcf,
    data3: 0x4030,
    data4: [0x94, 0xbe, 0xe3, 0xc9, 0xeb, 0x62, 0x34, 0x28],
};

pub(crate) const E_PENDING: HRESULT = 0x8000_000A_u32 as i32;
pub(crate) const E_ABORT: HRESULT = 0x8000_4004_u32 as i32;
pub(crate) const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
pub(crate) const E_INVALIDARG: HRESULT = 0x8007_0057_u32 as i32;
pub(crate) const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
pub(crate) const E_NOT_SUFFICIENT_BUFFER: HRESULT = 0x8007_007A_u32 as i32;
pub(crate) const E_ILLEGAL_METHOD_CALL: HRESULT = 0x8000_000E_u32 as i32;

const WORK: u32 = 0;
const COMPLETION: u32 = 1;
const INFINITE: u32 = u32::MAX;

type Callback = extern "win64" fn(*mut c_void, bool);
type MonitorCallback = extern "win64" fn(*mut c_void, *const Queue, u32);
type TerminatedCallback = extern "win64" fn(*mut c_void);
type CompletionRoutine = extern "win64" fn(*mut AsyncBlock);
type Provider = extern "win64" fn(u32, *const ProviderData) -> HRESULT;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Manual,
    ThreadPool,
    Serialized,
    Immediate,
}

impl Mode {
    fn from_raw(mode: u32) -> Option<Mode> {
        [
            Mode::Manual,
            Mode::ThreadPool,
            Mode::Serialized,
            Mode::Immediate,
        ]
        .get(mode as usize)
        .copied()
    }
}

#[derive(Clone)]
enum TaskWork {
    Queue {
        context: usize,
        callback: Callback,
    },
    AsyncCompletion {
        block: usize,
        callback: CompletionRoutine,
    },
}

#[derive(Clone)]
struct Task {
    work: TaskWork,
    lifecycle: Option<Arc<QueueLifecycle>>,
}

impl Task {
    fn new(context: *mut c_void, callback: Callback) -> Task {
        Task {
            work: TaskWork::Queue {
                context: context as usize,
                callback,
            },
            lifecycle: None,
        }
    }

    fn completion(block: *mut AsyncBlock, callback: CompletionRoutine) -> Task {
        Task {
            work: TaskWork::AsyncCompletion {
                block: block as usize,
                callback,
            },
            lifecycle: None,
        }
    }

    fn run(self, canceled: bool) {
        if let Some(code) = self.run_catching_exit(canceled) {
            // Propagate guest `ExitThread` after lifecycle cleanup so manual/immediate
            // callers still exit their thread with the guest's exit code.
            pengvin_win32::thread::ExitThread(code);
        }
    }

    /// Runs the callback inside `run_catching_exit` with an RAII guard that always restores
    /// `CURRENT_QUEUE` and calls `QueueLifecycle::finished_one()`, even on panic or `ExitThread`.
    /// Returns `Some(exit_code)` when the callback terminated via `ExitThread`.
    fn run_catching_exit(self, mut canceled: bool) -> Option<u32> {
        let previous = self.lifecycle.as_ref().map(|state| {
            let inner = lock(&state.inner);
            if inner.terminating {
                canceled = true;
            }
            drop(inner);
            CURRENT_QUEUE.with(|current| current.replace(Arc::as_ptr(state) as usize))
        });
        struct Finish<'a> {
            lifecycle: &'a Option<Arc<QueueLifecycle>>,
            previous: Option<usize>,
        }
        impl Drop for Finish<'_> {
            fn drop(&mut self) {
                if let (Some(state), Some(previous)) = (self.lifecycle, self.previous) {
                    CURRENT_QUEUE.with(|current| current.set(previous));
                    state.finished_one();
                }
            }
        }
        let _finish = Finish {
            lifecycle: &self.lifecycle,
            previous,
        };
        let work = self.work;
        pengvin_win32::thread::run_catching_exit(move || match work {
            TaskWork::Queue { context, callback } => callback(context as *mut c_void, canceled),
            TaskWork::AsyncCompletion { block, callback } => callback(block as *mut AsyncBlock),
        })
        .err()
    }
}

thread_local! {
    static CURRENT_QUEUE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

struct LifecycleInner {
    outstanding: usize,
    terminating: bool,
    completion_started: bool,
    complete: bool,
    callback: Option<(usize, TerminatedCallback)>,
}

struct QueueLifecycle {
    inner: Mutex<LifecycleInner>,
    changed: Condvar,
}

impl QueueLifecycle {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(LifecycleInner {
                outstanding: 0,
                terminating: false,
                completion_started: false,
                complete: false,
                callback: None,
            }),
            changed: Condvar::new(),
        })
    }

    fn accept(self: &Arc<Self>, mut task: Task) -> Option<Task> {
        let mut inner = lock(&self.inner);
        if inner.terminating {
            return None;
        }
        inner.outstanding += 1;
        task.lifecycle = Some(self.clone());
        Some(task)
    }

    fn begin_termination(&self, context: *mut c_void, callback: Option<TerminatedCallback>) {
        let mut inner = lock(&self.inner);
        if inner.terminating {
            return;
        }
        inner.terminating = true;
        inner.callback = callback.map(|cb| (context as usize, cb));
    }

    fn maybe_complete(self: &Arc<Self>) {
        self.maybe_complete_when_at_most(0);
    }

    fn maybe_complete_when_at_most(self: &Arc<Self>, outstanding: usize) {
        let callback = {
            let mut inner = lock(&self.inner);
            if !inner.terminating || inner.outstanding > outstanding || inner.completion_started {
                return;
            }
            inner.completion_started = true;
            inner.callback.take()
        };
        let state = self.clone();
        let _ = crate::title_thread::spawn("pengvin-xtaskqueue-terminated", move || {
            if let Some((context, callback)) = callback {
                callback(context as *mut c_void);
            }
            let mut inner = lock(&state.inner);
            inner.complete = true;
            state.changed.notify_all();
        });
    }

    fn finished_one(self: &Arc<Self>) {
        {
            let mut inner = lock(&self.inner);
            inner.outstanding = inner.outstanding.saturating_sub(1);
            self.changed.notify_all();
        }
        self.maybe_complete();
    }

    fn wait(&self) {
        let inner = lock(&self.inner);
        drop(
            self.changed
                .wait_while(inner, |s| !s.complete)
                .unwrap_or_else(|e| e.into_inner()),
        );
    }

    /// A callback may terminate its own queue: wait for the other callbacks and the termination callback,
    /// then return while the caller's callback is in flight.
    fn wait_for_other_callbacks(self: &Arc<Self>) {
        loop {
            let inner = lock(&self.inner);
            if inner.complete {
                return;
            }
            if inner.outstanding <= 1 {
                drop(inner);
                self.maybe_complete_when_at_most(1);
                let inner = lock(&self.inner);
                drop(
                    self.changed
                        .wait_while(inner, |s| !s.complete)
                        .unwrap_or_else(|e| e.into_inner()),
                );
                return;
            }
            drop(
                self.changed
                    .wait_while(inner, |s| !s.complete && s.outstanding > 1)
                    .unwrap_or_else(|e| e.into_inner()),
            );
        }
    }

    fn self_callback_running(&self) -> bool {
        CURRENT_QUEUE.with(|current| current.get() == self as *const Self as usize)
    }
}

struct Port {
    mode: Mode,
    tasks: Mutex<VecDeque<Task>>,
    ready: Condvar,
}

impl Port {
    fn new(mode: Mode) -> Arc<Port> {
        let port = Arc::new(Port {
            mode,
            tasks: Mutex::default(),
            ready: Condvar::new(),
        });
        if mode == Mode::Serialized {
            let worker = port.clone();
            let _ = crate::title_thread::spawn("pengvin-xtaskqueue-serialized", move || {
                loop {
                    match worker.take(1000, || false) {
                        Some(task) => task.run(false),
                        None if Arc::strong_count(&worker) == 1 => break,
                        None => {}
                    }
                }
            });
        }
        port
    }

    fn submit(&self, task: Task) -> Result<(), Task> {
        match self.mode {
            Mode::Immediate => {
                task.run(false);
                Ok(())
            }
            Mode::ThreadPool => POOL.submit(task),
            Mode::Manual | Mode::Serialized => {
                lock(&self.tasks).push_back(task);
                self.ready.notify_one();
                Ok(())
            }
        }
    }

    fn take(&self, timeout_ms: u32, ended: impl Fn() -> bool) -> Option<Task> {
        let waiting = |t: &mut VecDeque<Task>| t.is_empty() && !ended();
        let tasks = lock(&self.tasks);
        let mut tasks = if timeout_ms == INFINITE {
            self.ready
                .wait_while(tasks, waiting)
                .unwrap_or_else(|e| e.into_inner())
        } else {
            let timeout = Duration::from_millis(timeout_ms.into());
            self.ready
                .wait_timeout_while(tasks, timeout, waiting)
                .unwrap_or_else(|e| e.into_inner())
                .0
        };
        tasks.pop_front()
    }
}

const POOL_MAX_IDLE_WORKERS: usize = 32;

struct QueuedTask {
    id: u64,
    task: Task,
}

struct PoolState {
    tasks: VecDeque<QueuedTask>,
    idle: usize,
    starting: usize,
    workers: usize,
    next_id: u64,
}

/// Warm idle workers are kept up to `max_idle_workers` and reused across submissions.
/// When all workers are busy, overflow workers spawn on demand so mutually-waiting callbacks
/// (or nested `XAsyncRun` + `XAsyncGetStatus(..., true)`) never starve, and retire once idle
/// capacity is full.
struct Pool {
    max_idle_workers: usize,
    state: Mutex<PoolState>,
    ready: Condvar,
}

impl Pool {
    const fn new(max_idle_workers: usize) -> Self {
        Pool {
            max_idle_workers,
            state: Mutex::new(PoolState {
                tasks: VecDeque::new(),
                idle: 0,
                starting: 0,
                workers: 0,
                next_id: 1,
            }),
            ready: Condvar::new(),
        }
    }
}

static POOL: Pool = Pool::new(POOL_MAX_IDLE_WORKERS);

impl Pool {
    fn submit(&'static self, task: Task) -> Result<(), Task> {
        self.submit_with(task, || {
            crate::title_thread::spawn("pengvin-xtaskqueue-pool", move || self.work()).map(|_| ())
        })
    }

    fn submit_with(
        &self,
        task: Task,
        spawn: impl FnOnce() -> std::io::Result<()>,
    ) -> Result<(), Task> {
        let (task_id, should_spawn) = {
            let mut state = lock(&self.state);
            let id = state.next_id;
            state.next_id = state.next_id.wrapping_add(1);
            state.tasks.push_back(QueuedTask { id, task });
            if state.idle > 0 {
                self.ready.notify_one();
            }
            if state.tasks.len() > state.idle + state.starting {
                state.workers += 1;
                state.starting += 1;
                (id, true)
            } else {
                (id, false)
            }
        };
        if should_spawn
            && let Err(e) = spawn()
        {
            tracing::error!("XTaskQueue: no pool thread for the work just queued: {e}");
            let (mine, stranded) = {
                let mut state = lock(&self.state);
                state.workers -= 1;
                state.starting -= 1;
                if state.idle > 0 {
                    self.ready.notify_one();
                }
                if state.workers == 0 {
                    // Zero live workers remain; do not leave accepted tasks stranded forever.
                    let mut mine = None;
                    let mut stranded = Vec::new();
                    while let Some(queued) = state.tasks.pop_front() {
                        if queued.id == task_id && mine.is_none() {
                            mine = Some(queued.task);
                        } else {
                            stranded.push(queued.task);
                        }
                    }
                    (mine, stranded)
                } else {
                    (None, Vec::new())
                }
            };
            for other in stranded {
                other.run(true);
            }
            if let Some(task) = mine {
                return Err(task);
            }
        }
        Ok(())
    }

    fn spawn_replacement(&'static self) {
        if let Err(e) =
            crate::title_thread::spawn("pengvin-xtaskqueue-pool", move || self.work())
        {
            tracing::error!("XTaskQueue: failed to spawn replacement pool worker: {e}");
            let stranded = {
                let mut state = lock(&self.state);
                state.workers -= 1;
                state.starting -= 1;
                if state.idle > 0 {
                    self.ready.notify_one();
                }
                if state.workers == 0 {
                    state.tasks.drain(..).map(|q| q.task).collect::<Vec<_>>()
                } else {
                    Vec::new()
                }
            };
            for task in stranded {
                task.run(true);
            }
        }
    }

    fn work(&'static self) {
        struct WorkerGuard {
            pool: &'static Pool,
            active: bool,
            starting: bool,
            in_idle: bool,
        }
        impl Drop for WorkerGuard {
            fn drop(&mut self) {
                if !self.active {
                    return;
                }
                let should_replace = {
                    let mut state = lock(&self.pool.state);
                    if self.starting {
                        state.starting -= 1;
                    }
                    if self.in_idle {
                        state.idle -= 1;
                    }
                    state.workers -= 1;
                    if state.tasks.len() > state.idle + state.starting {
                        state.workers += 1;
                        state.starting += 1;
                        true
                    } else {
                        false
                    }
                };
                if should_replace {
                    self.pool.spawn_replacement();
                }
            }
        }

        let mut guard = WorkerGuard {
            pool: self,
            active: true,
            starting: true,
            in_idle: false,
        };
        let mut state = lock(&self.state);
        state.starting -= 1;
        guard.starting = false;
        loop {
            while state.tasks.is_empty() {
                if state.idle >= self.max_idle_workers {
                    // Overflow worker retiring cleanly while holding `state`.
                    state.workers -= 1;
                    guard.active = false;
                    return;
                }
                state.idle += 1;
                guard.in_idle = true;
                state = self.ready.wait(state).unwrap_or_else(|e| e.into_inner());
                guard.in_idle = false;
                state.idle -= 1;
            }
            let queued = state.tasks.pop_front();
            drop(state);
            if let Some(queued) = queued
                && let Some(code) = queued.task.run_catching_exit(false)
            {
                // Release worker accounting (and spawn a replacement if work waits) before
                // exiting this pool thread via the outer `spawn_with_teb` trampoline.
                drop(guard);
                pengvin_win32::thread::ExitThread(code);
            }
            state = lock(&self.state);
        }
    }

    fn cancel_for(&self, lifecycle: &Arc<QueueLifecycle>) {
        let canceled = {
            let mut state = lock(&self.state);
            let mut canceled = Vec::new();
            let mut keep = VecDeque::new();
            while let Some(queued) = state.tasks.pop_front() {
                if queued
                    .task
                    .lifecycle
                    .as_ref()
                    .is_some_and(|state| Arc::ptr_eq(state, lifecycle))
                {
                    canceled.push(queued.task);
                } else {
                    keep.push_back(queued);
                }
            }
            state.tasks = keep;
            canceled
        };
        for task in canceled {
            task.run(true);
        }
    }
}

struct TimerEntry {
    due: Instant,
    seq: u64,
    id: u64,
    port: u32,
    queue: Arc<Queue>,
}

impl PartialEq for TimerEntry {
    fn eq(&self, other: &Self) -> bool {
        (self.due, self.seq) == (other.due, other.seq)
    }
}

impl Eq for TimerEntry {}

impl PartialOrd for TimerEntry {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for TimerEntry {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        (self.due, self.seq).cmp(&(other.due, other.seq))
    }
}

struct TimerWheel {
    entries: Mutex<BinaryHeap<Reverse<TimerEntry>>>,
    wake: Condvar,
}

static TIMERS: OnceLock<Arc<TimerWheel>> = OnceLock::new();
static NEXT_TIMER_SEQ: AtomicU64 = AtomicU64::new(0);

impl TimerWheel {
    fn get() -> &'static Arc<TimerWheel> {
        TIMERS.get_or_init(|| {
            let wheel = Arc::new(TimerWheel {
                entries: Mutex::new(BinaryHeap::new()),
                wake: Condvar::new(),
            });
            let worker = wheel.clone();
            let _ = crate::title_thread::spawn("pengvin-xtaskqueue-timer", move || {
                pengvin_gpu::topology::pin_background_worker();
                worker.run();
            });
            wheel
        })
    }

    fn schedule(&self, queue: Arc<Queue>, port: u32, id: u64, delay_ms: u32) {
        if queue.terminated.load(Ordering::Acquire) {
            return;
        }
        let entry = TimerEntry {
            due: Instant::now() + Duration::from_millis(delay_ms.into()),
            seq: NEXT_TIMER_SEQ.fetch_add(1, Ordering::Relaxed),
            id,
            port,
            queue,
        };
        let mut entries = lock(&self.entries);
        // Re-check under `entries`: either we see `terminated`, or `cancel_for` locks after us and purges `entry`.
        if entry.queue.terminated.load(Ordering::SeqCst) {
            drop(entries);
            return;
        }
        let earlier = entries
            .peek()
            .is_none_or(|Reverse(top)| entry.due < top.due);
        entries.push(Reverse(entry));
        if earlier {
            self.wake.notify_one();
        }
    }

    fn cancel_for(queue: &Arc<Queue>) {
        let Some(wheel) = TIMERS.get() else {
            return;
        };
        let mut removed = Vec::new();
        {
            let mut entries = lock(&wheel.entries);
            let old = std::mem::take(&mut *entries);
            for item in old.into_vec() {
                if Arc::ptr_eq(&item.0.queue, queue) {
                    removed.push(item.0);
                } else {
                    entries.push(item);
                }
            }
            if !removed.is_empty() {
                wheel.wake.notify_one();
            }
        }
        // Drop removed `Arc<Queue>` references outside the wheel lock.
        drop(removed);
    }

    fn run(self: Arc<Self>) {
        let mut entries = lock(&self.entries);
        loop {
            let Some(Reverse(top)) = entries.peek() else {
                entries = self.wake.wait(entries).unwrap_or_else(|e| e.into_inner());
                continue;
            };
            let now = Instant::now();
            if top.due > now {
                let wait = top.due.saturating_duration_since(now);
                entries = self
                    .wake
                    .wait_timeout(entries, wait)
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
                continue;
            }
            let mut ready = Vec::new();
            while entries.peek().is_some_and(|Reverse(e)| e.due <= now) {
                if let Some(Reverse(entry)) = entries.pop() {
                    ready.push(entry);
                }
            }
            // Drop the wheel lock before delivering: callbacks (e.g. Immediate
            // ports or monitors) may submit new delayed callbacks or terminate.
            drop(entries);
            for entry in ready {
                let task = lock(&entry.queue.delayed).remove(&entry.id);
                if let Some(task) = task
                    && let Err(task) = entry.queue.deliver(entry.port, task)
                {
                    task.run(true);
                }
            }
            entries = lock(&self.entries);
        }
    }
}

/// A queue handle is this queue's `id` as a pointer: opaque, resolved through [`LIVE`].
pub(crate) struct Queue {
    /// From [`NEXT_QUEUE`], never reused.
    id: usize,
    ports: [Arc<Port>; 2],
    monitors: Mutex<Vec<(u64, usize, MonitorCallback)>>,
    terminated: AtomicBool,
    delayed: Mutex<BTreeMap<u64, Task>>,
    lifecycle: Arc<QueueLifecycle>,
}

static NEXT_QUEUE: AtomicUsize = AtomicUsize::new(1);

/// Every queue alive, by id, whoever holds it: the title (see [`HANDLES`]) or the runtime itself
/// (a delayed callback, XAsync work, the process queue). A handle resolves through here, so it is
/// usable while the queue lives and refused after, its id never given again.
static LIVE: Mutex<BTreeMap<usize, Weak<Queue>>> = Mutex::new(BTreeMap::new());

impl Queue {
    fn new(ports: [Arc<Port>; 2]) -> Arc<Queue> {
        let queue = Arc::new(Queue {
            id: NEXT_QUEUE.fetch_add(1, Ordering::Relaxed),
            ports,
            monitors: Mutex::default(),
            terminated: AtomicBool::new(false),
            delayed: Mutex::default(),
            lifecycle: QueueLifecycle::new(),
        });
        lock(&LIVE).insert(queue.id, Arc::downgrade(&queue));
        queue
    }

    fn handle(&self) -> *const Queue {
        std::ptr::without_provenance(self.id)
    }

    fn submit(self: &Arc<Self>, port: u32, delay_ms: u32, task: Task) -> HRESULT {
        static NEXT_DELAYED: AtomicU64 = AtomicU64::new(0);
        if port > COMPLETION {
            return E_INVALIDARG;
        }
        if delay_ms == 0 {
            let Some(task) = self.lifecycle.accept(task) else {
                return E_ABORT;
            };
            if self.deliver(port, task).is_err() {
                self.lifecycle.finished_one();
                return E_OUTOFMEMORY;
            }
            return S_OK;
        }
        let id = NEXT_DELAYED.fetch_add(1, Ordering::Relaxed);
        {
            // Checked again under the lock termination drains.
            let mut delayed = lock(&self.delayed);
            let Some(task) = self.lifecycle.accept(task) else {
                return E_ABORT;
            };
            delayed.insert(id, task);
        }
        TimerWheel::get().schedule(self.clone(), port, id, delay_ms);
        S_OK
    }

    fn deliver(self: &Arc<Self>, port: u32, task: Task) -> Result<(), Task> {
        self.ports[port as usize].submit(task)?;
        // Copied out: a monitor may unregister itself.
        let monitors = lock(&self.monitors).clone();
        for (_, context, callback) in monitors {
            callback(context as *mut c_void, self.handle(), port);
        }
        Ok(())
    }
}

/// The last reference is gone. Never drop an `Arc<Queue>` while holding [`LIVE`]: this takes it.
impl Drop for Queue {
    fn drop(&mut self) {
        lock(&LIVE).remove(&self.id);
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The process queue: `None` until first used (then a thread-pool queue),
/// `Some(None)` once the title clears it.
static PROCESS_QUEUE: Mutex<Option<Option<Arc<Queue>>>> = Mutex::new(None);

fn process_queue() -> Option<Arc<Queue>> {
    lock(&PROCESS_QUEUE)
        .get_or_insert_with(|| {
            Some(Queue::new([
                Port::new(Mode::ThreadPool),
                Port::new(Mode::ThreadPool),
            ]))
        })
        .clone()
}

/// The queues the title holds handles to, by id, with a count; only these are closed (a handle of a queue only the runtime holds stays usable, see [`LIVE`]).
static HANDLES: Mutex<BTreeMap<usize, (Arc<Queue>, usize)>> = Mutex::new(BTreeMap::new());

fn hand_out(queue: Arc<Queue>) -> *const Queue {
    let handle = queue.handle();
    lock(&HANDLES).entry(queue.id).or_insert((queue, 0)).1 += 1;
    handle
}

fn queue(handle: *const Queue) -> Option<Arc<Queue>> {
    if handle.is_null() {
        return process_queue();
    }
    lock(&LIVE).get(&handle.addr()).and_then(Weak::upgrade)
}

/// The port behind a port handle from [`XTaskQueueGetPort`], of a live queue.
fn port(handle: *const c_void) -> Option<Arc<Port>> {
    let live = lock(&LIVE).values().filter_map(Weak::upgrade).collect::<Vec<_>>();
    live.into_iter()
        .flat_map(|queue| queue.ports.clone())
        .find(|port| Arc::as_ptr(port).cast() == handle)
}

pub(crate) fn XTaskQueueCreate(work: u32, completion: u32, out: *mut *const Queue) -> HRESULT {
    let (Some(work), Some(completion)) = (Mode::from_raw(work), Mode::from_raw(completion)) else {
        return E_INVALIDARG;
    };
    if out.is_null() {
        return E_INVALIDARG;
    }
    let queue = Queue::new([Port::new(work), Port::new(completion)]);
    put(out, hand_out(queue))
}

/// A port handle points at the port, which its queue keeps alive.
pub(crate) fn XTaskQueueGetPort(
    handle: *const Queue,
    port: u32,
    out: *mut *const c_void,
) -> HRESULT {
    let Some(queue) = queue(handle) else {
        return E_INVALIDARG;
    };
    if port > COMPLETION || out.is_null() {
        return E_INVALIDARG;
    }
    put(out, Arc::as_ptr(&queue.ports[port as usize]).cast())
}

pub(crate) fn XTaskQueueCreateComposite(
    work: *const c_void,
    completion: *const c_void,
    out: *mut *const Queue,
) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let (Some(work), Some(completion)) = (port(work), port(completion)) else {
        return E_INVALIDARG;
    };
    put(out, hand_out(Queue::new([work, completion])))
}

pub(crate) fn XTaskQueueDuplicateHandle(handle: *const Queue, out: *mut *const Queue) -> HRESULT {
    match queue(handle) {
        Some(queue) if !out.is_null() => put(out, hand_out(queue)),
        _ => E_INVALIDARG,
    }
}

pub(crate) fn XTaskQueueCloseHandle(handle: *const Queue) {
    let mut handles = lock(&HANDLES);
    let Some((_, held)) = handles.get_mut(&handle.addr()) else {
        return;
    };
    *held -= 1;
    if *held == 0 {
        // Dropped after the lock: the last reference may end the queue's threads.
        let closed = handles.remove(&handle.addr());
        drop(handles);
        drop(closed);
    }
}

/// False if nothing came in time, or the queue was terminated (which ends a wait under way).
pub(crate) fn XTaskQueueDispatch(handle: *const Queue, port: u32, timeout_ms: u32) -> bool {
    let Some(queue) = queue(handle) else {
        return false;
    };
    let Some(port) = queue.ports.get(port as usize) else {
        return false;
    };
    if port.mode != Mode::Manual {
        return false;
    }
    match port.take(timeout_ms, || queue.terminated.load(Ordering::Acquire)) {
        Some(task) => {
            task.run(false);
            true
        }
        None => false,
    }
}

pub(crate) fn XTaskQueueSubmitDelayedCallback(
    handle: *const Queue,
    port: u32,
    delay_ms: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    match (queue(handle), callback) {
        (Some(queue), Some(callback)) => queue.submit(port, delay_ms, Task::new(context, callback)),
        _ => E_INVALIDARG,
    }
}

pub(crate) fn XTaskQueueTerminate(
    handle: *const Queue,
    wait: bool,
    context: *mut c_void,
    callback: Option<TerminatedCallback>,
) -> HRESULT {
    let Some(queue) = queue(handle) else {
        return E_INVALIDARG;
    };
    queue.lifecycle.begin_termination(context, callback);
    queue.terminated.store(true, Ordering::SeqCst);
    for port in &queue.ports {
        let pending = {
            let mut tasks = lock(&port.tasks);
            let mut pending = Vec::new();
            let mut keep = VecDeque::new();
            while let Some(task) = tasks.pop_front() {
                if task
                    .lifecycle
                    .as_ref()
                    .is_some_and(|lifecycle| Arc::ptr_eq(lifecycle, &queue.lifecycle))
                {
                    pending.push(task);
                } else {
                    keep.push_back(task);
                }
            }
            *tasks = keep;
            pending
        };
        // Wakes dispatches waiting on this queue (other queues on the port see theirs open and wait on); after the lock above, so none misses both flag and wake.
        port.ready.notify_all();
        for task in pending {
            task.run(true);
        }
    }
    let delayed = std::mem::take(&mut *lock(&queue.delayed));
    TimerWheel::cancel_for(&queue);
    for task in delayed.into_values() {
        task.run(true);
    }
    POOL.cancel_for(&queue.lifecycle);
    queue.lifecycle.maybe_complete();
    if wait {
        if queue.lifecycle.self_callback_running() {
            queue.lifecycle.wait_for_other_callbacks();
        } else {
            queue.lifecycle.wait();
        }
    }
    S_OK
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

pub(crate) fn XTaskQueueRegisterMonitor(
    handle: *const Queue,
    context: *mut c_void,
    callback: Option<MonitorCallback>,
    token: *mut u64,
) -> HRESULT {
    let (Some(queue), Some(callback)) = (queue(handle), callback) else {
        return E_INVALIDARG;
    };
    if token.is_null() {
        return E_INVALIDARG;
    }
    let id = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    lock(&queue.monitors).push((id, context as usize, callback));
    put(token, id)
}

pub(crate) fn XTaskQueueUnregisterMonitor(handle: *const Queue, token: u64) {
    if let Some(queue) = queue(handle) {
        lock(&queue.monitors).retain(|m| m.0 != token);
    }
}

pub(crate) fn XTaskQueueGetCurrentProcessTaskQueue(out: *mut *const Queue) -> bool {
    let found = process_queue();
    if !out.is_null() {
        put(out, found.clone().map_or(std::ptr::null(), hand_out));
    }
    found.is_some()
}

pub(crate) fn XTaskQueueSetCurrentProcessTaskQueue(handle: *const Queue) {
    let new = if handle.is_null() {
        None
    } else {
        queue(handle)
    };
    *lock(&PROCESS_QUEUE) = Some(new);
}

#[repr(C)]
pub(crate) struct AsyncBlock {
    pub queue: *const Queue,
    pub context: *mut c_void,
    pub callback: Option<CompletionRoutine>,
    /// Inline runtime state inside GDKX `XAsyncBlock::internal[32]`:
    /// - `internal[0]`: unique non-zero `call_id` while a call owns this block (`0` when released)
    /// - `internal[1]`: atomic `HRESULT` status (`E_PENDING` in flight; retained after release)
    /// - `internal[2]`: atomic result byte length (retained after release)
    /// - `internal[3]`: validation cookie `block_cookie(block as usize, call_id)` (`0` when released)
    pub internal: [usize; 4],
}

#[repr(C)]
pub(crate) struct ProviderData {
    pub block: *mut AsyncBlock,
    pub buffer_size: usize,
    pub buffer: *mut c_void,
    pub context: *mut c_void,
}

const OP_BEGIN: u32 = 0;
const OP_DO_WORK: u32 = 1;
const OP_GET_RESULT: u32 = 2;
const OP_CANCEL: u32 = 3;
const OP_CLEANUP: u32 = 4;

const BLOCK_MAGIC: usize = if usize::BITS == 64 {
    0x5841_5359_4E43_5F31_u64 as usize
} else {
    0x5841_5359_u32 as usize
};

static NEXT_CALL_ID: AtomicUsize = AtomicUsize::new(1);

fn next_call_id() -> usize {
    loop {
        let id = NEXT_CALL_ID.fetch_add(1, Ordering::Relaxed);
        if id != 0 {
            return id;
        }
    }
}

fn block_cookie(block_addr: usize, call_id: usize) -> usize {
    let mix = block_addr.wrapping_mul(0x9E37_79B9_7F4A_7C15_u64 as usize)
        ^ call_id.rotate_left(17)
        ^ BLOCK_MAGIC;
    if mix == 0 { 1 } else { mix }
}

struct Call {
    id: usize,
    provider: Provider,
    context: usize,
    identity: usize,
    completing: AtomicBool,
    cleaned_up: AtomicBool,
    final_status: AtomicI32,
    done: Mutex<bool>,
    finished: Condvar,
    /// The block's queue, held from the begin until the completion is queued on it, as the
    /// GDK's duplicate handle is: the title may close its own handle meanwhile.
    queue: Mutex<Option<Arc<Queue>>>,
}

impl Call {
    fn provider(
        &self,
        op: u32,
        block: *mut AsyncBlock,
        size: usize,
        buffer: *mut c_void,
    ) -> HRESULT {
        let data = ProviderData {
            block,
            buffer_size: size,
            buffer,
            context: self.context as *mut c_void,
        };
        (self.provider)(op, &data)
    }

    fn cleanup_once(&self, block: *mut AsyncBlock) {
        if !self.cleaned_up.swap(true, Ordering::AcqRel) {
            self.provider(OP_CLEANUP, block, 0, std::ptr::null_mut());
        }
    }

    fn wait_done(&self) {
        let done = lock(&self.done);
        drop(self.finished.wait_while(done, |d| !*d));
    }
}

/// Live calls keyed by `block_addr`, cross-checked against `AsyncBlock::internal`; owning them here avoids a UAF when a title zeroes `internal`.
static ACTIVE: LazyLock<Mutex<HashMap<usize, Arc<Call>>>> = LazyLock::new(Default::default);

fn internal_words(
    block: *mut AsyncBlock,
) -> (
    &'static AtomicUsize,
    &'static AtomicUsize,
    &'static AtomicUsize,
    &'static AtomicUsize,
) {
    // SAFETY: the title's block outlives the call; its 32-byte system area is ours.
    unsafe {
        let base = std::ptr::addr_of_mut!((*block).internal).cast::<AtomicUsize>();
        (&*base, &*base.add(1), &*base.add(2), &*base.add(3))
    }
}

fn inline_call_id(block: *mut AsyncBlock) -> Option<usize> {
    let (id_word, _, _, cookie_word) = internal_words(block);
    let id = id_word.load(Ordering::Acquire);
    if id == 0 {
        return None;
    }
    let cookie = cookie_word.load(Ordering::Acquire);
    (cookie == block_cookie(block as usize, id)).then_some(id)
}

fn clear_inline_tag(block: *mut AsyncBlock, call_id: usize) {
    let (id_word, _, _, cookie_word) = internal_words(block);
    if id_word
        .compare_exchange(call_id, 0, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        cookie_word.store(0, Ordering::Release);
    }
}

/// Falls back to the in-flight entry at `block` if a title zeroed it, so complete/cancel can still end it.
fn active_call(block: *mut AsyncBlock) -> Option<Arc<Call>> {
    if block.is_null() {
        return None;
    }
    let inline = inline_call_id(block);
    let active = lock(&ACTIVE);
    let call = active.get(&(block as usize))?;
    match inline {
        Some(id) if call.id == id => Some(call.clone()),
        Some(_) => None,
        None if !call.completing.load(Ordering::Acquire) => Some(call.clone()),
        None => None,
    }
}

fn inline_active_call(block: *mut AsyncBlock) -> Option<Arc<Call>> {
    let id = inline_call_id(block)?;
    let active = lock(&ACTIVE);
    let call = active.get(&(block as usize))?;
    (call.id == id).then(|| call.clone())
}

fn is_current(call: &Arc<Call>, block: *mut AsyncBlock) -> bool {
    lock(&ACTIVE)
        .get(&(block as usize))
        .is_some_and(|current| current.id == call.id)
}

fn status(block: *mut AsyncBlock) -> HRESULT {
    internal_words(block).1.load(Ordering::Acquire) as u32 as i32
}

fn result_size(block: *mut AsyncBlock) -> usize {
    internal_words(block).2.load(Ordering::Acquire)
}

fn remove_active(block: *mut AsyncBlock, call_id: usize) -> Option<Arc<Call>> {
    let mut active = lock(&ACTIVE);
    if active
        .get(&(block as usize))
        .is_some_and(|c| c.id == call_id)
    {
        active.remove(&(block as usize))
    } else {
        None
    }
}

fn release_call(block: *mut AsyncBlock, call_id: usize) {
    let removed = {
        let mut active = lock(&ACTIVE);
        if active
            .get(&(block as usize))
            .is_some_and(|c| c.id == call_id)
        {
            clear_inline_tag(block, call_id);
            active.remove(&(block as usize))
        } else {
            None
        }
    };
    if let Some(call) = removed {
        call.cleanup_once(block);
    }
}

pub(crate) fn XAsyncBegin(
    block: *mut AsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    _identity_name: *const u8,
    provider: Option<Provider>,
) -> HRESULT {
    let Some(provider) = provider else {
        return E_INVALIDARG;
    };
    let call = match begin_call(block, context, identity, provider) {
        Ok(call) => call,
        Err(hr) => return hr,
    };
    let hr = call.provider(OP_BEGIN, block, 0, std::ptr::null_mut());
    if hr < 0 {
        complete_call(&call, block, hr, 0);
    }
    S_OK
}

fn begin_call(
    block: *mut AsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    provider: Provider,
) -> Result<Arc<Call>, HRESULT> {
    if block.is_null() {
        return Err(E_INVALIDARG);
    }
    // SAFETY: checked non-null; the title passes a valid block to begin.
    let owner = queue(unsafe { (*block).queue });
    let addr = block as usize;
    let call = loop {
        let pending_stale = {
            let mut active = lock(&ACTIVE);
            if let Some(left) = active.get(&addr) {
                if inline_call_id(block) == Some(left.id) {
                    return Err(E_INVALIDARG);
                }
                // Title reset or reallocated `block`: only a finished call can be superseded; one in flight still owns `addr`.
                if !left.completing.load(Ordering::Acquire) {
                    return Err(E_INVALIDARG);
                }
                // Leave `left` in `ACTIVE` until `wait_done()` confirms `status_word` and `done` are published, then remove and clean up outside the lock.
                left.clone()
            } else {
                let call_id = next_call_id();
                let (id_word, status_word, size_word, cookie_word) = internal_words(block);
                status_word.store(E_PENDING as u32 as usize, Ordering::Release);
                size_word.store(0, Ordering::Release);
                id_word.store(call_id, Ordering::Release);
                cookie_word.store(block_cookie(addr, call_id), Ordering::Release);
                let call = Arc::new(Call {
                    id: call_id,
                    provider,
                    context: context as usize,
                    identity: identity as usize,
                    completing: AtomicBool::new(false),
                    cleaned_up: AtomicBool::new(false),
                    final_status: AtomicI32::new(E_PENDING),
                    done: Mutex::new(false),
                    finished: Condvar::new(),
                    queue: Mutex::new(owner.clone()),
                });
                active.insert(addr, call.clone());
                break call;
            }
        };
        pending_stale.wait_done();
        if let Some(left) = remove_active(block, pending_stale.id) {
            left.cleanup_once(block);
        }
    };
    Ok(call)
}

/// The work belongs to the call that scheduled it: when it runs, the block may hold another.
pub(crate) fn XAsyncSchedule(block: *mut AsyncBlock, delay_ms: u32) -> HRESULT {
    /// The work owns its queue, so the block's handle resolves until the call completes on it,
    /// though the title may close it meanwhile.
    // ponytail: work queued on a Manual port that is never dispatched keeps its queue alive
    // (a cycle through the port); main leaked the `Work` box the same way. Terminate frees it.
    struct Work {
        call: Arc<Call>,
        block: *mut AsyncBlock,
        queue: Arc<Queue>,
    }
    extern "win64" fn work(context: *mut c_void, canceled: bool) {
        // SAFETY: boxed in `XAsyncSchedule`; a task runs once.
        let Work { call, block, queue: _owner } = *unsafe { Box::from_raw(context.cast::<Work>()) };
        if !is_current(&call, block) {
            return;
        }
        let hr = if canceled {
            E_ABORT
        } else {
            call.provider(OP_DO_WORK, block, 0, std::ptr::null_mut())
        };
        complete_call(&call, block, hr, 0);
    }
    let Some(call) = active_call(block) else {
        return E_INVALIDARG;
    };
    // The queue the call began on, as its completion uses: not the block's handle again, which
    // for a null queue would be the process queue current now. Cloned, the lock let go before the
    // submit (an Immediate port may complete the call inside it).
    let Some(queue) = lock(&call.queue).clone() else {
        return E_INVALIDARG;
    };
    let context = Box::into_raw(Box::new(Work {
        call,
        block,
        queue: Arc::clone(&queue),
    }));
    let hr = queue.submit(WORK, delay_ms, Task::new(context.cast(), work));
    if hr < 0 {
        // SAFETY: still ours.
        drop(unsafe { Box::from_raw(context) });
    }
    hr
}

pub(crate) fn XAsyncComplete(block: *mut AsyncBlock, result: HRESULT, required_size: usize) {
    if let Some(call) = active_call(block) {
        complete_call(&call, block, result, required_size);
    }
}

/// [`XAsyncComplete`] for `call`, named by call not block: the title may already have begun another call on the block.
fn complete_call(call: &Call, block: *mut AsyncBlock, result: HRESULT, required_size: usize) {
    if result != E_PENDING {
        complete_with(call, block, required_size, || result);
    }
}

fn complete_with(
    call: &Call,
    block: *mut AsyncBlock,
    required_size: usize,
    work: impl FnOnce() -> HRESULT,
) {
    if call.completing.swap(true, Ordering::AcqRel) {
        return;
    }
    let result = work();
    // Read before publishing: once the status is set, the title may free or overwrite
    // the block; pass the snapshotted routine in `Task` rather than re-reading `(*block).callback`.
    // SAFETY: a block in flight is valid.
    let routine = unsafe { (*block).callback };
    let owner = lock(&call.queue).take();
    let auto_release = result < 0 || required_size == 0;
    if auto_release {
        // Keep `call` in `ACTIVE` during `OP_CLEANUP` so `XAsyncGetStatus(wait=true)` sees completion, not `E_PENDING`; clear the inline tag before publishing `status_word`.
        call.cleanup_once(block);
        clear_inline_tag(block, call.id);
    }
    let (_, status_word, size_word, _) = internal_words(block);
    call.final_status.store(result, Ordering::Release);
    size_word.store(required_size, Ordering::Release);
    status_word.store(result as u32 as usize, Ordering::Release);
    {
        let mut done = lock(&call.done);
        *done = true;
        call.finished.notify_all();
    }
    if auto_release {
        // Remove from `ACTIVE` after `status_word` + `done` are published, and
        // before running `routine` so an Immediate callback can reuse `block`.
        remove_active(block, call.id);
    }
    if let Some(routine) = routine {
        let task = Task::completion(block, routine);
        match owner {
            Some(queue) if queue.submit(COMPLETION, 0, task.clone()) == S_OK => {}
            _ => task.run(true),
        }
    }
}

pub(crate) fn XAsyncGetStatus(block: *mut AsyncBlock, wait: bool) -> HRESULT {
    if block.is_null() {
        return E_INVALIDARG;
    }
    let hr = status(block);
    if !wait || hr != E_PENDING {
        return hr;
    }
    // Waits on any `ACTIVE` entry at `block`, even if auto-release already cleared the inline tag.
    let waiting = lock(&ACTIVE).get(&(block as usize)).cloned();
    if let Some(call) = waiting {
        call.wait_done();
        let final_hr = call.final_status.load(Ordering::Acquire);
        if final_hr != E_PENDING {
            return final_hr;
        }
    }
    status(block)
}

pub(crate) fn XAsyncGetResultSize(block: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    if block.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let hr = status(block);
    // Any nonnegative HRESULT (S_FALSE too) carries a result.
    if hr >= 0 {
        put(out, result_size(block));
    }
    hr
}

pub(crate) fn XAsyncCancel(block: *mut AsyncBlock) {
    if let Some(call) = active_call(block) {
        if call.completing.load(Ordering::Acquire) {
            return;
        }
        call.provider(OP_CANCEL, block, 0, std::ptr::null_mut());
        complete_call(&call, block, E_ABORT, 0);
    }
}

pub(crate) fn XAsyncGetResult(
    block: *mut AsyncBlock,
    identity: *const c_void,
    buffer_size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> HRESULT {
    if block.is_null() {
        return E_INVALIDARG;
    }
    let hr = status(block);
    let size = result_size(block);
    if hr < 0 || size == 0 {
        if hr >= 0 {
            // An optional out parameter: null is no error.
            put(used, 0);
        }
        return hr;
    }
    let Some(call) = inline_active_call(block) else {
        return E_ILLEGAL_METHOD_CALL;
    };
    if call.identity != identity as usize {
        return E_INVALIDARG;
    }
    if buffer_size < size || buffer.is_null() {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    let hr = call.provider(OP_GET_RESULT, block, buffer_size, buffer);
    // An optional out parameter: null is no error.
    put(used, size);
    release_call(block, call.id);
    hr
}

pub(crate) fn finished(block: *mut AsyncBlock, identity: *const c_void, hr: HRESULT) -> HRESULT {
    finished_with(
        block,
        identity,
        if hr < 0 { Err(hr) } else { Ok(Vec::new()) },
    )
}

pub(crate) fn finished_with(
    block: *mut AsyncBlock,
    identity: *const c_void,
    result: Result<Vec<u8>, HRESULT>,
) -> HRESULT {
    type Data = Result<Vec<u8>, HRESULT>;
    extern "win64" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data; the context is the
        // boxed result until cleanup frees it.
        let data = unsafe { &*data };
        let result = data.context.cast::<Data>();
        match op {
            // SAFETY: boxed in `finished_with`; nothing runs after cleanup.
            OP_CLEANUP => drop(unsafe { Box::from_raw(result) }),
            OP_BEGIN => {
                // SAFETY: as above. Copied out: completing may clean up.
                let (hr, len) = match unsafe { &*result } {
                    Ok(bytes) => (S_OK, bytes.len()),
                    Err(hr) => (*hr, 0),
                };
                XAsyncComplete(data.block, hr, len);
            }
            // SAFETY: as above; the runtime checked the buffer's size.
            OP_GET_RESULT => unsafe {
                if let Ok(bytes) = &*result {
                    data.buffer
                        .cast::<u8>()
                        .copy_from(bytes.as_ptr(), bytes.len());
                }
            },
            _ => {}
        }
        S_OK
    }
    let context = Box::into_raw(Box::new(result));
    let hr = XAsyncBegin(
        block,
        context.cast(),
        identity,
        std::ptr::null(),
        Some(provider),
    );
    if hr < 0 {
        // SAFETY: still ours.
        drop(unsafe { Box::from_raw(context) });
    }
    hr
}

pub(crate) struct PendingCommit {
    call: Arc<Call>,
    address: usize,
}

impl PendingCommit {
    pub(crate) fn begin(block: *mut AsyncBlock, identity: *const c_void) -> Result<Self, HRESULT> {
        extern "win64" fn provider(_: u32, _: *const ProviderData) -> HRESULT {
            S_OK
        }
        let call = begin_call(block, std::ptr::null_mut(), identity, provider)?;
        Ok(Self {
            call,
            address: block as usize,
        })
    }

    pub(crate) fn start(self, commit: impl FnOnce() -> HRESULT + Send + 'static) {
        let Self { call, address } = self;
        let worker = call.clone();
        if let Err(error) = crate::title_thread::spawn("pengvin-xasync-commit", move || {
            complete_with(&worker, address as *mut AsyncBlock, 0, commit);
        }) {
            tracing::error!(%error, "could not start the commit worker");
            complete_call(&call, address as *mut AsyncBlock, E_ABORT, 0);
        }
    }
}

pub(crate) fn pending_with(
    block: *mut AsyncBlock,
    identity: *const c_void,
    work: impl FnOnce() -> Result<Vec<u8>, HRESULT> + Send + 'static,
) -> HRESULT {
    // The result's bytes are shared with the thread: a canceled call is
    // cleaned up (its state freed) while the work may still run.
    type Data = Mutex<(
        Option<Box<dyn FnOnce() -> Result<Vec<u8>, HRESULT> + Send>>,
        Arc<Mutex<Vec<u8>>>,
    )>;
    extern "win64" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data; the context is the
        // boxed state until cleanup frees it.
        let data = unsafe { &*data };
        let state = data.context.cast::<Data>();
        match op {
            // SAFETY: boxed in `pending_with`; nothing runs after cleanup.
            OP_CLEANUP => drop(unsafe { Box::from_raw(state) }),
            OP_BEGIN => {
                // The call this work belongs to: once it is over (canceled),
                // the block may hold another, which the work must not end.
                let Some(call) = active_call(data.block) else {
                    return E_ABORT;
                };
                let (work, result) = {
                    // SAFETY: as above; cleanup comes after the begin.
                    let mut state = unsafe { &*state }.lock().unwrap_or_else(|e| e.into_inner());
                    (state.0.take(), state.1.clone())
                };
                let block = data.block as usize;
                if let Err(e) = crate::title_thread::spawn("pengvin-xasync-call", move || {
                    let outcome = work.map_or(Err(E_ABORT), |work| work());
                    if *lock(&call.done) {
                        return;
                    }
                    let (hr, len) = match &outcome {
                        Ok(bytes) => (S_OK, bytes.len()),
                        Err(hr) => (*hr, 0),
                    };
                    if let Ok(bytes) = outcome {
                        *lock(&result) = bytes;
                    }
                    complete_call(&call, block as *mut AsyncBlock, hr, len);
                }) {
                    tracing::error!("XAsync: failed to spawn worker for pending call: {e}");
                    return E_OUTOFMEMORY;
                }
            }
            // SAFETY: as above; the runtime checked the buffer's size.
            OP_GET_RESULT => unsafe {
                let state = (*state).lock().unwrap_or_else(|e| e.into_inner());
                let bytes = lock(&state.1);
                data.buffer
                    .cast::<u8>()
                    .copy_from(bytes.as_ptr(), bytes.len());
            },
            _ => {}
        }
        S_OK
    }
    let state: Box<Data> = Box::new(Mutex::new((Some(Box::new(work)), Arc::default())));
    let context = Box::into_raw(state);
    let hr = XAsyncBegin(
        block,
        context.cast(),
        identity,
        std::ptr::null(),
        Some(provider),
    );
    if hr < 0 {
        // SAFETY: refused before the call existed; still ours.
        drop(unsafe { Box::from_raw(context) });
    }
    hr
}

pub(crate) fn result<T>(block: *mut AsyncBlock, identity: *const c_void, out: *mut T) -> HRESULT {
    XAsyncGetResult(
        block,
        identity,
        size_of::<T>(),
        out.cast(),
        std::ptr::null_mut(),
    )
}

pub(crate) fn bytes<T: Copy>(value: T) -> Vec<u8> {
    // SAFETY: a `Copy` value is plain data; padding bytes are never read.
    unsafe { std::slice::from_raw_parts((&raw const value).cast::<u8>(), size_of::<T>()) }.to_vec()
}

type Work = extern "win64" fn(*mut AsyncBlock) -> HRESULT;

pub(crate) fn XAsyncRun(block: *mut AsyncBlock, work: Option<Work>) -> HRESULT {
    extern "win64" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data.
        let data = unsafe { &*data };
        match op {
            OP_BEGIN => XAsyncSchedule(data.block, 0),
            OP_DO_WORK => {
                // SAFETY: the context is the `Work` given to `XAsyncRun`.
                let work = unsafe { std::mem::transmute::<*mut c_void, Work>(data.context) };
                work(data.block)
            }
            _ => S_OK,
        }
    }
    let Some(work) = work else {
        return E_INVALIDARG;
    };
    let identity = XAsyncRun as *const c_void;
    XAsyncBegin(
        block,
        work as *mut c_void,
        identity,
        std::ptr::null(),
        Some(provider),
    )
}

// The object `QueryApiImpl` returns. Each method takes the object first,
// then the API's arguments; slot offsets as titles call them.

pub(crate) static OBJECT: Object = Object::new("task queue", &VTABLE);

pub(crate) const INTERFACES: &[Interface] = &[(PROVIDER, PROVIDER, &OBJECT)];

type This = *const Object;
extern "win64" fn m_get_status(_: This, b: *mut AsyncBlock, wait: u8) -> HRESULT {
    XAsyncGetStatus(b, wait != 0)
}
extern "win64" fn m_get_result_size(_: This, b: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    XAsyncGetResultSize(b, out)
}
extern "win64" fn m_cancel(_: This, b: *mut AsyncBlock) {
    XAsyncCancel(b)
}
extern "win64" fn m_run(_: This, b: *mut AsyncBlock, work: Option<Work>) -> HRESULT {
    XAsyncRun(b, work)
}
extern "win64" fn m_begin(
    _: This,
    b: *mut AsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    name: *const u8,
    provider: Option<Provider>,
) -> HRESULT {
    XAsyncBegin(b, context, identity, name, provider)
}
extern "win64" fn m_schedule(_: This, b: *mut AsyncBlock, delay: u32) -> HRESULT {
    XAsyncSchedule(b, delay)
}
extern "win64" fn m_complete(_: This, b: *mut AsyncBlock, hr: HRESULT, size: usize) {
    XAsyncComplete(b, hr, size)
}
extern "win64" fn m_get_result(
    _: This,
    b: *mut AsyncBlock,
    identity: *const c_void,
    size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> HRESULT {
    XAsyncGetResult(b, identity, size, buffer, used)
}
extern "win64" fn m_create(
    _: This,
    work: u32,
    completion: u32,
    out: *mut *const Queue,
) -> HRESULT {
    XTaskQueueCreate(work, completion, out)
}
extern "win64" fn m_create_composite(
    _: This,
    work: *const c_void,
    completion: *const c_void,
    out: *mut *const Queue,
) -> HRESULT {
    XTaskQueueCreateComposite(work, completion, out)
}
extern "win64" fn m_get_port(
    _: This,
    q: *const Queue,
    port: u32,
    out: *mut *const c_void,
) -> HRESULT {
    XTaskQueueGetPort(q, port, out)
}
extern "win64" fn m_duplicate(_: This, q: *const Queue, out: *mut *const Queue) -> HRESULT {
    XTaskQueueDuplicateHandle(q, out)
}
extern "win64" fn m_dispatch(_: This, q: *const Queue, port: u32, timeout: u32) -> bool {
    XTaskQueueDispatch(q, port, timeout)
}
extern "win64" fn m_close(_: This, q: *const Queue) {
    XTaskQueueCloseHandle(q)
}
extern "win64" fn m_submit(
    _: This,
    q: *const Queue,
    port: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    XTaskQueueSubmitDelayedCallback(q, port, 0, context, callback)
}
extern "win64" fn m_submit_delayed(
    _: This,
    q: *const Queue,
    port: u32,
    delay: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    XTaskQueueSubmitDelayedCallback(q, port, delay, context, callback)
}
extern "win64" fn m_terminate(
    _: This,
    q: *const Queue,
    wait: u8,
    context: *mut c_void,
    callback: Option<TerminatedCallback>,
) -> HRESULT {
    XTaskQueueTerminate(q, wait != 0, context, callback)
}
extern "win64" fn m_register_monitor(
    _: This,
    q: *const Queue,
    context: *mut c_void,
    callback: Option<MonitorCallback>,
    token: *mut u64,
) -> HRESULT {
    XTaskQueueRegisterMonitor(q, context, callback, token)
}
extern "win64" fn m_unregister_monitor(_: This, q: *const Queue, token: u64) {
    XTaskQueueUnregisterMonitor(q, token)
}
extern "win64" fn m_get_process_queue(_: This, out: *mut *const Queue) -> bool {
    XTaskQueueGetCurrentProcessTaskQueue(out)
}
extern "win64" fn m_set_process_queue(_: This, q: *const Queue) {
    XTaskQueueSetCurrentProcessTaskQueue(q)
}
extern "win64" fn m_check_thread(_: This) {}

static VTABLE: Methods<31> = Methods([
    missing::<0> as *const (),         // 0x00 QueryInterface
    add_ref as *const (),              // 0x08 AddRef
    add_ref as *const (),              // 0x10 Release: the object is static
    m_get_status as *const (),         // 0x18
    m_get_result_size as *const (),    // 0x20
    m_cancel as *const (),             // 0x28
    m_run as *const (),                // 0x30
    m_begin as *const (),              // 0x38
    missing::<8> as *const (),         // 0x40
    m_schedule as *const (),           // 0x48
    m_complete as *const (),           // 0x50
    m_get_result as *const (),         // 0x58
    m_create as *const (),             // 0x60
    m_create_composite as *const (),   // 0x68
    m_get_port as *const (),           // 0x70
    m_duplicate as *const (),          // 0x78
    m_dispatch as *const (),           // 0x80
    m_close as *const (),              // 0x88
    m_submit as *const (),             // 0x90
    m_submit_delayed as *const (),     // 0x98
    missing::<20> as *const (),        // 0xa0 register a wait handle
    missing::<21> as *const (),        // 0xa8 unregister it
    m_terminate as *const (),          // 0xb0
    m_register_monitor as *const (),   // 0xb8
    m_unregister_monitor as *const (), // 0xc0
    m_get_process_queue as *const (),  // 0xc8
    m_set_process_queue as *const (),  // 0xd0
    missing::<27> as *const (),        // 0xd8 thread time-sensitivity
    missing::<28> as *const (),        // 0xe0
    m_check_thread as *const (),       // 0xe8
    missing::<30> as *const (),        // 0xf0
]);

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    fn slot<F: Copy>(offset: usize) -> F {
        crate::modules::xgameruntime::method(&OBJECT, offset)
    }

    fn new_queue(work: u32, completion: u32) -> *const Queue {
        let mut queue = std::ptr::null();
        assert_eq!(XTaskQueueCreate(work, completion, &mut queue), S_OK);
        queue
    }

    fn new_block(queue: *const Queue, callback: Option<CompletionRoutine>) -> AsyncBlock {
        AsyncBlock {
            queue,
            context: std::ptr::null_mut(),
            callback,
            internal: [0; 4],
        }
    }

    fn begin(block: *mut AsyncBlock, context: *mut c_void, identity: *const c_void, provider: Provider) -> HRESULT {
        XAsyncBegin(block, context, identity, std::ptr::null(), Some(provider))
    }

    fn take_result<T>(block: *mut AsyncBlock, identity: *const c_void, out: &mut T) -> (HRESULT, usize) {
        let mut used = 0;
        let hr = XAsyncGetResult(block, identity, size_of::<T>(), (out as *mut T).cast(), &mut used);
        (hr, used)
    }

    static RAN: AtomicU32 = AtomicU32::new(0);
    extern "win64" fn count(context: *mut c_void, canceled: bool) {
        RAN.fetch_add(
            if canceled { 100 } else { context as u32 },
            Ordering::SeqCst,
        );
    }

    #[test]
    fn manual_ports_run_callbacks_when_dispatched() {
        type Create = extern "win64" fn(This, u32, u32, *mut *const Queue) -> HRESULT;
        type Submit = extern "win64" fn(This, *const Queue, u32, *mut c_void, Callback) -> HRESULT;
        type Dispatch = extern "win64" fn(This, *const Queue, u32, u32) -> bool;
        type Close = extern "win64" fn(This, *const Queue);
        let this: This = &OBJECT;
        let mut q = std::ptr::null();
        assert_eq!(slot::<Create>(0x60)(this, 0, 0, &mut q), S_OK);
        assert_eq!(
            slot::<Submit>(0x90)(this, q, COMPLETION, 5 as *mut c_void, count),
            S_OK
        );
        assert_eq!(RAN.load(Ordering::SeqCst), 0, "manual: nothing runs yet");
        assert!(
            !slot::<Dispatch>(0x80)(this, q, WORK, 0),
            "work port is empty"
        );
        assert!(slot::<Dispatch>(0x80)(this, q, COMPLETION, 0));
        assert_eq!(RAN.load(Ordering::SeqCst), 5);
        assert!(!slot::<Dispatch>(0x80)(this, q, COMPLETION, 0));
        slot::<Close>(0x88)(this, q);
    }

    extern "win64" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data.
        let data = unsafe { &*data };
        match op {
            OP_BEGIN => XAsyncSchedule(data.block, 0),
            OP_DO_WORK => {
                XAsyncComplete(data.block, S_OK, 8);
                S_OK
            }
            OP_GET_RESULT => {
                // SAFETY: at least 8 bytes, checked by the runtime.
                unsafe { data.buffer.cast::<u64>().write(data.context as u64) };
                S_OK
            }
            _ => S_OK,
        }
    }

    static COMPLETED: AtomicU32 = AtomicU32::new(0);
    extern "win64" fn completed(_: *mut AsyncBlock) {
        COMPLETED.fetch_add(1, Ordering::SeqCst);
    }

    #[test]
    fn async_calls_complete_and_return_results_once() {
        let q = new_queue(1, 0);
        let mut block = new_block(q, Some(completed));
        let identity = 0x1d as *const c_void;
        assert_eq!(begin(&mut block, 42 as *mut c_void, identity, provider), S_OK);
        assert_eq!(XAsyncGetStatus(&mut block, true), S_OK);
        let mut size = 0;
        assert_eq!(XAsyncGetResultSize(&mut block, &mut size), S_OK);
        assert_eq!(size, 8);
        assert_eq!(COMPLETED.load(Ordering::SeqCst), 0, "completion is manual");
        assert!(XTaskQueueDispatch(q, COMPLETION, INFINITE));
        assert_eq!(COMPLETED.load(Ordering::SeqCst), 1);

        let mut small = 0u32;
        assert_eq!(take_result(&mut block, identity, &mut small).0, E_NOT_SUFFICIENT_BUFFER);
        let mut value = 0u64;
        assert_eq!(take_result(&mut block, identity, &mut value), (S_OK, 8));
        assert_eq!(value, 42);
        assert!(active_call(&mut block).is_none(), "the call ends with its result");
        assert_eq!(take_result(&mut block, identity, &mut value).0, E_ILLEGAL_METHOD_CALL);
        assert_eq!(XAsyncGetStatus(&mut block, false), S_OK);
        assert_eq!(XAsyncGetResultSize(&mut block, &mut size), S_OK);
        assert_eq!(size, 8);
        XTaskQueueCloseHandle(q);
    }

    /// A one-way signal, waited for with a bound so a lost wake fails instead of hanging.
    struct Flag(Mutex<bool>, Condvar);

    impl Flag {
        const fn new() -> Self {
            Flag(Mutex::new(false), Condvar::new())
        }

        fn raise(&self) {
            *lock(&self.0) = true;
            self.1.notify_all();
        }

        fn within(&self, timeout: Duration) -> bool {
            *self.1.wait_timeout_while(lock(&self.0), timeout, |up| !*up).unwrap_or_else(|e| e.into_inner()).0
        }

        fn wait(&self) -> bool {
            self.within(Duration::from_secs(5))
        }
    }

    /// `XAsyncGetStatus(wait)` with a bound.
    fn status_when_done(block: *mut AsyncBlock) -> HRESULT {
        let (done, status) = std::sync::mpsc::channel();
        let block = block as usize;
        std::thread::spawn(move || {
            let _ = done.send(XAsyncGetStatus(block as *mut AsyncBlock, true));
        });
        status.recv_timeout(Duration::from_secs(5)).expect("the call never completed")
    }

    static POOL_BURST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn pool_does_not_deadlock_with_32_mutually_waiting_callbacks() {
        let _serial = lock(&POOL_BURST_LOCK);
        const WAITERS: usize = POOL_MAX_IDLE_WORKERS;
        static ENTERED: AtomicUsize = AtomicUsize::new(0);
        static FINISHED: AtomicUsize = AtomicUsize::new(0);
        static RELEASE: Flag = Flag::new();

        extern "win64" fn waiter(_: *mut c_void, canceled: bool) {
            assert!(!canceled);
            ENTERED.fetch_add(1, Ordering::AcqRel);
            assert!(RELEASE.wait(), "waiter timed out waiting for 33rd callback");
            FINISHED.fetch_add(1, Ordering::AcqRel);
        }
        extern "win64" fn releaser(_: *mut c_void, canceled: bool) {
            assert!(!canceled);
            RELEASE.raise();
        }

        ENTERED.store(0, Ordering::SeqCst);
        FINISHED.store(0, Ordering::SeqCst);

        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(1, 1, &mut q), S_OK);
        for _ in 0..WAITERS {
            assert_eq!(
                XTaskQueueSubmitDelayedCallback(q, WORK, 0, std::ptr::null_mut(), Some(waiter)),
                S_OK
            );
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while ENTERED.load(Ordering::Acquire) < WAITERS {
            assert!(Instant::now() < deadline, "all 32 waiters did not start");
            std::thread::yield_now();
        }
        // All 32 core workers are now blocked; the 33rd callback must spawn an overflow worker.
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, WORK, 0, std::ptr::null_mut(), Some(releaser)),
            S_OK
        );
        while FINISHED.load(Ordering::Acquire) < WAITERS {
            assert!(
                Instant::now() < deadline,
                "32 mutually-waiting callbacks deadlocked (finished={})",
                FINISHED.load(Ordering::Acquire)
            );
            std::thread::yield_now();
        }
        XTaskQueueCloseHandle(q);

        // Nested `XAsyncRun` + `XAsyncGetStatus(..., true)` across 32 concurrent pool workers
        // on the same ThreadPool queue must also complete without pool starvation.
        static NESTED_ENTERED: AtomicUsize = AtomicUsize::new(0);
        static NESTED_DONE: AtomicUsize = AtomicUsize::new(0);
        extern "win64" fn inner_work(_: *mut AsyncBlock) -> HRESULT {
            S_OK
        }
        extern "win64" fn outer_work(block: *mut AsyncBlock) -> HRESULT {
            NESTED_ENTERED.fetch_add(1, Ordering::AcqRel);
            // SAFETY: `block` is a live AsyncBlock for this outer XAsyncRun.
            let queue = unsafe { (*block).queue };
            let mut inner = AsyncBlock {
                queue,
                context: std::ptr::null_mut(),
                callback: None,
                internal: [0; 4],
            };
            let hr = XAsyncRun(&mut inner, Some(inner_work));
            assert_eq!(hr, S_OK);
            let status = XAsyncGetStatus(&mut inner, true);
            assert_eq!(status, S_OK);
            NESTED_DONE.fetch_add(1, Ordering::AcqRel);
            S_OK
        }

        NESTED_ENTERED.store(0, Ordering::SeqCst);
        NESTED_DONE.store(0, Ordering::SeqCst);
        let mut q2 = std::ptr::null();
        assert_eq!(XTaskQueueCreate(1, 1, &mut q2), S_OK);
        let mut blocks: Vec<Box<AsyncBlock>> = (0..WAITERS)
            .map(|_| {
                Box::new(AsyncBlock {
                    queue: q2,
                    context: std::ptr::null_mut(),
                    callback: None,
                    internal: [0; 4],
                })
            })
            .collect();
        for block in &mut blocks {
            assert_eq!(XAsyncRun(block.as_mut(), Some(outer_work)), S_OK);
        }
        for block in &mut blocks {
            assert_eq!(status_when_done(block.as_mut()), S_OK);
        }
        assert_eq!(NESTED_DONE.load(Ordering::Acquire), WAITERS);
        XTaskQueueCloseHandle(q2);

        // Overflow workers retire back to `POOL_MAX_IDLE_WORKERS`.
        let settle = Instant::now() + Duration::from_secs(5);
        while lock(&POOL.state).workers > POOL_MAX_IDLE_WORKERS {
            assert!(Instant::now() < settle, "overflow workers failed to retire");
            std::thread::yield_now();
        }
    }
}

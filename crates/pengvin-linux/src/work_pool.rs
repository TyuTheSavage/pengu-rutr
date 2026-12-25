use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::thread::JoinHandle;

use crate::{clock::Deadline, futex, thread};

/// Maximum number of threads (caller + background workers) participating in a shared feed/scan
/// parallel dispatch.
pub const MAX_THREADS: usize = 8;

struct Task {
    invoke: unsafe fn(*const (), usize),
    data: *const (),
    panics: Mutex<Vec<Box<dyn std::any::Any + Send>>>,
}

impl Task {
    fn run(&self, tid: usize) {
        // Even a panicking caller must keep the borrowed closure alive until every worker returns.
        // SAFETY: dispatch publishes a Sync closure and waits for every invocation.
        if let Err(payload) = catch_unwind(AssertUnwindSafe(|| unsafe {
            (self.invoke)(self.data, tid)
        })) {
            self.panics.lock().unwrap().push(payload);
        }
    }
}

const _: () = assert!(MAX_THREADS <= 32);

#[derive(Default)]
struct Shared {
    generations: AtomicU32,
    task: AtomicPtr<Task>,
    remaining: AtomicU32,
}

impl Shared {
    fn start(&self, workers: usize, task: Option<&Task>) {
        let ptr = task.map_or(std::ptr::null(), std::ptr::from_ref);
        self.task.store(ptr.cast_mut(), Ordering::Relaxed);
        // One generation bit per worker. Only the dispatcher flips it, and it waits for
        // every selected worker before it can flip that worker's bit again.
        let mask = (1 << workers) - 1;
        let next = self.generations.load(Ordering::Relaxed) ^ mask;
        self.generations.store(next, Ordering::Release);
        futex::wake_bitset_at(self.generations.as_ptr(), workers as u32, mask);
    }

    fn worker(&self, tid: usize) {
        let bit = 1 << (tid - 1);
        let mut seen = 0;
        loop {
            let current = self.generations.load(Ordering::Acquire);
            if (current ^ seen) & bit == 0 {
                futex::wait_bitset(&self.generations, current, Deadline::Never, bit);
                continue;
            }
            seen = current;
            // SAFETY: the generation publishes the stack task, which dispatch keeps live
            // until our decrement. Drop publishes null to stop the worker.
            let Some(task) = (unsafe { self.task.load(Ordering::Relaxed).as_ref() }) else {
                return;
            };
            task.run(tid);
            if self.remaining.fetch_sub(1, Ordering::Release) == 1 {
                futex::wake(&self.remaining, 1);
            }
        }
    }

    fn finish(&self) {
        // Count the caller while it spins so the last worker only wakes a caller that
        // may park. The acquire observes all workers through the counter's release sequence.
        for _ in 0..512 {
            if self.remaining.load(Ordering::Acquire) == 1 {
                return;
            }
            std::hint::spin_loop();
        }
        let mut left = self.remaining.fetch_sub(1, Ordering::Acquire) - 1;
        while left != 0 {
            futex::wait(&self.remaining, left, Deadline::Never);
            left = self.remaining.load(Ordering::Acquire);
        }
    }
}

struct WorkPool {
    dispatch_lock: Mutex<()>,
    workers: Vec<JoinHandle<()>>,
    shared: Arc<Shared>,
}

impl WorkPool {
    fn new(threads: usize) -> Self {
        debug_assert!((1..=32).contains(&threads));
        let shared = Arc::new(Shared::default());
        let mut workers = Vec::new();
        for wid in 0..threads - 1 {
            let tid = workers.len() + 1;
            let state = Arc::clone(&shared);
            let name = format!("pengvin-feed-{wid}");
            let builder = std::thread::Builder::new().name(name.clone());
            let work = move || {
                let _registration = thread::register_current(thread::Class::Present, &name);
                state.worker(tid);
            };
            match thread::born_usual(move || builder.spawn(work)) {
                Ok(worker) => workers.push(worker),
                Err(error) => {
                    tracing::warn!(wid, %error, "feed worker thread failed to spawn; continuing with fewer workers")
                }
            }
        }
        Self {
            dispatch_lock: Mutex::new(()),
            workers,
            shared,
        }
    }

    fn dispatch<F: Fn(usize) + Sync>(&self, active: usize, work: &F) {
        let active = active.clamp(1, self.workers.len() + 1);
        if active == 1 {
            work(0);
            return;
        }
        unsafe fn invoke<F: Fn(usize) + Sync>(data: *const (), tid: usize) {
            // SAFETY: `data` points to a live `&F` owned by `dispatch` until all workers return.
            let f = unsafe { &*data.cast::<F>() };
            f(tid);
        }
        let _guard = self.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());
        let task = Task {
            invoke: invoke::<F>,
            data: (work as *const F).cast(),
            panics: Mutex::default(),
        };
        self.shared
            .remaining
            .store(active as u32, Ordering::Relaxed);
        self.shared.start(active - 1, Some(&task));
        task.run(0);
        self.shared.finish();
        self.shared
            .task
            .store(std::ptr::null_mut(), Ordering::Relaxed);
        if let Some(payload) = task.panics.into_inner().unwrap().pop() {
            resume_unwind(payload);
        }
    }
}

impl Drop for WorkPool {
    fn drop(&mut self) {
        if self.workers.is_empty() {
            return;
        }
        self.shared.start(self.workers.len(), None);
        for worker in self.workers.drain(..) {
            worker.join().unwrap();
        }
    }
}

static POOL: LazyLock<WorkPool> = LazyLock::new(|| {
    // Use at most half the host's hardware threads (capped at MAX_THREADS) so feed diffing and
    // page-table scanning share one worker pool and leave headroom for the title and compile pool.
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        / 2;
    WorkPool::new(threads.clamp(1, MAX_THREADS))
});

/// Total threads available in the shared feed/scan pool (caller + spawned background workers).
pub fn threads() -> usize {
    POOL.workers.len() + 1
}

/// Runs `work(tid)` across `active.clamp(1, threads())` threads (`tid = 0` on the caller,
/// `1..active` on the shared background workers), blocking until every active thread finishes.
pub fn run<F: Fn(usize) + Sync>(active: usize, work: F) {
    POOL.dispatch(active, &work);
}

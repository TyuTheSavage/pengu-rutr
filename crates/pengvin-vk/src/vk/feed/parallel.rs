use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};

use pengvin_linux::work_pool::{self, MAX_THREADS};

use super::PAGE;

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(super) struct DiffJob {
    pub src: usize,
    pub was: usize,
    pub in_place: bool,
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Default)]
pub(super) struct DiffEntry {
    pub runs_off: u32,
    pub bytes_off: u32,
    pub runs_len: u16,
    worker_flags: u8,
}

#[cfg(target_arch = "x86_64")]
impl DiffEntry {
    #[inline]
    pub fn worker(self) -> usize {
        (self.worker_flags & 0x7f) as usize
    }

    #[inline]
    pub fn nonzero(self) -> bool {
        self.worker_flags & 0x80 != 0
    }

    #[inline]
    pub fn runs(self, out: &WorkerDiffOut) -> &[(u16, u16)] {
        let at = self.runs_off as usize;
        &out.runs[at..at + self.runs_len as usize]
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) struct WorkerDiffOut {
    page_buf: Box<[u8; PAGE as usize]>,
    tmp_runs: Vec<(u64, u64)>,
    pub runs: Vec<(u16, u16)>,
    pub bytes: Vec<u8>,
}

#[cfg(target_arch = "x86_64")]
impl WorkerDiffOut {
    fn new() -> Self {
        Self {
            page_buf: vec![0u8; PAGE as usize].into_boxed_slice().try_into().unwrap(),
            tmp_runs: Vec::with_capacity(super::MAX_PAGE_RUNS + 1),
            runs: Vec::with_capacity(512),
            bytes: Vec::with_capacity(256 << 10),
        }
    }

    fn clear(&mut self) {
        self.runs.clear();
        self.bytes.clear();
    }
}

#[derive(Clone, Copy)]
pub(super) struct PatchJob {
    pub dst: usize,
    pub src: usize,
    pub len: usize,
}

#[derive(Clone, Copy)]
enum Task {
    #[cfg(target_arch = "x86_64")]
    Diff {
        jobs: usize,
        entries: usize,
        len: usize,
        direct_dst: usize,
    },
    Patch {
        jobs: usize,
        len: usize,
        threads: usize,
    },
}

#[cfg(target_arch = "x86_64")]
struct SyncCell(UnsafeCell<WorkerDiffOut>);

// SAFETY: Each thread `t` exclusively writes `outs[t]` while `work_pool::run` is active; after
// `work_pool::run` returns, the caller reads all slices under `dispatch_lock`.
#[cfg(target_arch = "x86_64")]
unsafe impl Sync for SyncCell {}

struct Shared {
    #[cfg(target_arch = "x86_64")]
    next_diff: AtomicUsize,
    #[cfg(target_arch = "x86_64")]
    direct_cursor: AtomicUsize,
    next_patch: AtomicUsize,
    #[cfg(target_arch = "x86_64")]
    diff_outs: Box<[SyncCell]>,
    #[cfg(target_arch = "x86_64")]
    diff_entries: UnsafeCell<Vec<DiffEntry>>,
}

// SAFETY: `diff_entries` is resized only by the caller under `dispatch_lock` before dispatch,
// written at pairwise-disjoint indices via `next_diff.fetch_add`, and read only after
// `work_pool::run` returns under `dispatch_lock`.
unsafe impl Sync for Shared {}

struct FeedPool {
    dispatch_lock: Mutex<()>,
    threads: usize,
    shared: &'static Shared,
}

impl Shared {
    unsafe fn run_slice(&self, tid: usize, task: Task) {
        match task {
            #[cfg(target_arch = "x86_64")]
            Task::Diff {
                jobs,
                entries,
                len,
                direct_dst,
                ..
            } => {
                const STEAL_CHUNK: usize = 32;
                // SAFETY: `tid < threads <= self.diff_outs.len()`, exclusive to `tid` during dispatch.
                let out = unsafe { &mut *self.diff_outs[tid].0.get() };
                out.clear();
                // SAFETY: `jobs` points to a live `&[DiffJob]` of length `len` for the duration of dispatch.
                let slice = unsafe { std::slice::from_raw_parts(jobs as *const DiffJob, len) };
                let entries_ptr = entries as *mut DiffEntry;
                let worker = tid as u8;
                loop {
                    let lo = self.next_diff.fetch_add(STEAL_CHUNK, Ordering::Relaxed);
                    if lo >= len {
                        break;
                    }
                    let hi = (lo + STEAL_CHUNK).min(len);
                    if direct_dst != 0 {
                        out.bytes.clear();
                    }
                    for (offset, &job) in slice[lo..hi].iter().enumerate() {
                        if let Some(next_job) = slice.get(lo + offset + 1) {
                            // SAFETY: prefetching readable next-page addresses; hint-only.
                            unsafe {
                                use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                                let ns = next_job.src as *const u8;
                                let nw = next_job.was as *const u8;
                                _mm_prefetch(ns.cast(), _MM_HINT_T0);
                                _mm_prefetch(ns.add(64).cast(), _MM_HINT_T0);
                                _mm_prefetch(ns.add(128).cast(), _MM_HINT_T0);
                                _mm_prefetch(ns.add(192).cast(), _MM_HINT_T0);
                                _mm_prefetch(nw.cast(), _MM_HINT_T0);
                                _mm_prefetch(nw.add(64).cast(), _MM_HINT_T0);
                                _mm_prefetch(nw.add(128).cast(), _MM_HINT_T0);
                                _mm_prefetch(nw.add(192).cast(), _MM_HINT_T0);
                            }
                        }
                        // SAFETY: Caller verified AVX2 support and that `src` (32-byte aligned) and `was`
                        // remain valid across the dispatch; when `job.in_place` is true, `was` is an
                        // exclusively owned shadow slot pairwise disjoint from every other job.
                        let page_nonzero = if job.in_place {
                            unsafe {
                                super::diff_and_snapshot_page_avx2::<true>(
                                    job.src as *const u8,
                                    job.was as *mut u8,
                                    &mut *out.page_buf,
                                    Some(super::page_runs_cap()),
                                    &mut out.tmp_runs,
                                )
                            }
                        } else {
                            unsafe {
                                super::diff_and_snapshot_page_avx2::<false>(
                                    job.src as *const u8,
                                    job.was as *mut u8,
                                    &mut *out.page_buf,
                                    Some(super::page_runs_cap()),
                                    &mut out.tmp_runs,
                                )
                            }
                        };
                        let entry = if out.tmp_runs.is_empty() {
                            DiffEntry::default()
                        } else {
                            let runs_off = out.runs.len() as u32;
                            let runs_len = out.tmp_runs.len() as u16;
                            let bytes_off = out.bytes.len() as u32;
                            for &(s, e) in &out.tmp_runs {
                                out.runs.push((s as u16, e as u16));
                                out.bytes.extend_from_slice(&out.page_buf[s as usize..e as usize]);
                            }
                            DiffEntry {
                                runs_off,
                                bytes_off,
                                runs_len,
                                worker_flags: worker | if page_nonzero { 0x80 } else { 0 },
                            }
                        };
                        // SAFETY: `[lo..hi)` is exclusively claimed by this thread via `fetch_add`.
                        unsafe {
                            entries_ptr.add(lo + offset).write(entry);
                        }
                    }
                    if direct_dst != 0 && !out.bytes.is_empty() {
                        let chunk_len = out.bytes.len();
                        // Align each chunk to 64 bytes to prevent false sharing across workers.
                        // Since `chunk_len <= (hi - lo) * PAGE` and `PAGE` is a multiple of 64,
                        // `alloc_len <= (hi - lo) * PAGE`, so `direct_cursor <= direct_cap`.
                        let alloc_len = (chunk_len + 63) & !63;
                        let chunk_off = self.direct_cursor.fetch_add(alloc_len, Ordering::Relaxed);
                        // SAFETY: Caller bounded `jobs.len() * PAGE` within `direct_cap`, and
                        // `direct_cursor.fetch_add` hands out strictly disjoint 64B-aligned slices.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                out.bytes.as_ptr(),
                                (direct_dst + chunk_off) as *mut u8,
                                chunk_len,
                            );
                        }
                        let off_u32 = chunk_off as u32;
                        for idx in lo..hi {
                            // SAFETY: `[lo..hi)` is exclusively owned by this thread.
                            let entry = unsafe { &mut *entries_ptr.add(idx) };
                            if entry.runs_len != 0 {
                                entry.bytes_off += off_u32;
                            }
                        }
                    }
                }
            }
            Task::Patch { jobs, len, threads } => {
                let step = (len / (threads.max(1) * 4)).clamp(1, 32);
                // SAFETY: `jobs` points to a live `&[PatchJob]` of length `len`; caller guarantees all
                // destination ranges are disjoint and valid and all source ranges are readable.
                let slice = unsafe { std::slice::from_raw_parts(jobs as *const PatchJob, len) };
                loop {
                    let lo = self.next_patch.fetch_add(step, Ordering::Relaxed);
                    if lo >= len {
                        break;
                    }
                    let hi = (lo + step).min(len);
                    for &job in &slice[lo..hi] {
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                job.src as *const u8,
                                job.dst as *mut u8,
                                job.len,
                            );
                        }
                    }
                }
            }
        }
    }
}

static POOL: LazyLock<FeedPool> = LazyLock::new(|| {
    let threads = work_pool::threads();
    #[cfg(target_arch = "x86_64")]
    let diff_outs: Box<[SyncCell]> = (0..threads)
        .map(|_| SyncCell(UnsafeCell::new(WorkerDiffOut::new())))
        .collect();
    let shared: &'static Shared = Box::leak(Box::new(Shared {
        #[cfg(target_arch = "x86_64")]
        next_diff: AtomicUsize::new(0),
        #[cfg(target_arch = "x86_64")]
        direct_cursor: AtomicUsize::new(0),
        next_patch: AtomicUsize::new(0),
        #[cfg(target_arch = "x86_64")]
        diff_outs,
        #[cfg(target_arch = "x86_64")]
        diff_entries: UnsafeCell::new(Vec::with_capacity(4096)),
    }));
    FeedPool {
        dispatch_lock: Mutex::new(()),
        threads,
        shared,
    }
});

impl FeedPool {
    unsafe fn patch(&self, jobs: &[PatchJob], active: usize) {
        self.shared.next_patch.store(0, Ordering::Relaxed);
        let task = Task::Patch {
            jobs: jobs.as_ptr() as usize,
            len: jobs.len(),
            threads: active,
        };
        // SAFETY: `jobs` stays live across `dispatch`, and caller guarantees disjointness and validity.
        unsafe { self.dispatch(task, active) };
    }

    unsafe fn dispatch(&self, task: Task, active_threads: usize) {
        let shared = self.shared;
        work_pool::run(active_threads, move |tid| {
            // SAFETY: caller guarantees task pointers stay valid across `dispatch`.
            unsafe { shared.run_slice(tid, task) };
        });
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) struct PoolHeld<'a>(&'a FeedPool);

#[cfg(target_arch = "x86_64")]
impl PoolHeld<'_> {
    /// Copies disjoint `(src, dst, len)` segments while `dispatch_lock` is already held.
    ///
    /// # Safety
    /// - Every `PatchJob::dst` must be writable for `len` bytes and pairwise disjoint across `jobs`.
    /// - Every `PatchJob::src` must be readable for `len` bytes and non-overlapping with any `dst`.
    pub(super) unsafe fn run_patch(&self, jobs: &[PatchJob]) {
        if jobs.is_empty() {
            return;
        }
        let active = self.0.threads.min((jobs.len() / 8).max(1));
        unsafe { self.0.patch(jobs, active) };
    }
}

/// Runs `diff_and_snapshot_page_avx2` across the persistent feed worker pool and passes the
/// per-thread outputs (in original job order) to `f`.
///
/// # Safety
/// - CPU must support AVX2.
/// - Every `DiffJob::src` must be 32-byte aligned and readable for `PAGE` bytes.
/// - Every `DiffJob::was` must be readable for `PAGE` bytes and immutable during this call.
#[cfg(target_arch = "x86_64")]
pub(super) unsafe fn run_diff_batch<R>(
    jobs: &[DiffJob],
    direct: Option<(usize, usize)>,
    f: impl FnOnce(&[DiffEntry], &[&WorkerDiffOut], &PoolHeld<'_>, usize) -> R,
) -> R {
    let pool = &*POOL;
    let _guard = pool.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());
    let active = pool.threads.min((jobs.len() / 16).max(1));
    // SAFETY: `dispatch_lock` is held and no workers are running yet.
    let entries_vec = unsafe { &mut *pool.shared.diff_entries.get() };
    entries_vec.resize(jobs.len(), DiffEntry::default());
    pool.shared.next_diff.store(0, Ordering::Relaxed);
    let (direct_dst, initial_cursor) = direct.unwrap_or((0, 0));
    pool.shared.direct_cursor.store(initial_cursor, Ordering::Relaxed);
    let task = Task::Diff {
        jobs: jobs.as_ptr() as usize,
        entries: entries_vec.as_mut_ptr() as usize,
        len: jobs.len(),
        direct_dst,
    };
    // SAFETY: `jobs` and `entries_vec` stay live across `dispatch`, and caller guarantees all `src`/`was` pointers.
    unsafe { pool.dispatch(task, active) };
    let final_cursor = pool.shared.direct_cursor.load(Ordering::Relaxed);
    let mut refs: [&WorkerDiffOut; MAX_THREADS] = [
        // SAFETY: `dispatch` completed and synchronized all worker writes; `dispatch_lock` is held.
        unsafe { &*pool.shared.diff_outs[0].0.get() }; MAX_THREADS
    ];
    for (slot, cell) in refs[..active].iter_mut().zip(&pool.shared.diff_outs[..active]) {
        // SAFETY: `dispatch` completed and synchronized all worker writes; `dispatch_lock` is held.
        *slot = unsafe { &*cell.0.get() };
    }
    let held = PoolHeld(pool);
    f(&entries_vec[..jobs.len()], &refs[..active], &held, final_cursor)
}

/// Copies disjoint `(src, dst, len)` segments across the persistent feed worker pool.
///
/// # Safety
/// - Every `PatchJob::dst` must be writable for `len` bytes and pairwise disjoint across `jobs`.
/// - Every `PatchJob::src` must be readable for `len` bytes and non-overlapping with any `dst`.
pub(super) unsafe fn run_patch_batch(jobs: &[PatchJob]) {
    if jobs.is_empty() {
        return;
    }
    let pool = &*POOL;
    let _guard = pool.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());
    let active = pool.threads.min((jobs.len() / 32).max(1));
    unsafe { pool.patch(jobs, active) };
}

/// Copies a large contiguous slice into mapped staging memory across the persistent worker pool.
///
/// # Safety
/// - `dst` must be writable for `src.len()` bytes and non-overlapping with `src`.
pub(super) unsafe fn parallel_copy(src: &[u8], dst: *mut u8) {
    const MIN_PARALLEL_BYTES: usize = 512 << 10;
    let len = src.len();
    if len < MIN_PARALLEL_BYTES {
        // SAFETY: caller guarantees non-overlapping valid ranges.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, len) };
        return;
    }
    let pool = &*POOL;
    let chunks = pool.threads.min(len / (128 << 10)).max(1);
    if chunks <= 1 {
        // SAFETY: caller guarantees non-overlapping valid ranges.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, len) };
        return;
    }
    let mut jobs = [PatchJob { dst: 0, src: 0, len: 0 }; MAX_THREADS];
    let src_base = src.as_ptr() as usize;
    let dst_base = dst as usize;
    for (i, job) in jobs[..chunks].iter_mut().enumerate() {
        let lo = (i * len / chunks) & !63;
        let hi = if i + 1 == chunks {
            len
        } else {
            ((i + 1) * len / chunks) & !63
        };
        *job = PatchJob {
            dst: dst_base + lo,
            src: src_base + lo,
            len: hi - lo,
        };
    }
    let _guard = pool.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: chunks partition `[0, len)` into disjoint slices; `jobs` stays live across `dispatch`.
    unsafe { pool.patch(&jobs[..chunks], chunks) };
}

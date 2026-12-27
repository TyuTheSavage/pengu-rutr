//! Retail `1.0.2.1` X3D crash fixes ported from `mythical-larp` and `VIne-xmem`:
//!
//! 1. **Job context pool expansion (`3 -> 16` entries)**: replaces the leaf pool-size lookup at
//!    `+0x50C_EF40` so hash `0x2B86_8553` gets at least 16 entries (preventing the `+0x8f67e7`
//!    `int3` crash on high-core-count X3D CPUs when 4+ worker threads overlap).
//! 2. **`fwPool` 8-worker load race (`+0x524_7960`)**: detours the verified 16-byte prologue under a
//!    re-entrant `pthread_mutex_t` (`PTHREAD_MUTEX_RECURSIVE`) with a `trylock` fast path,
//!    serializing the load-time 8-worker archetype phase.
//! 3. **Null interior bounds scan (`+0x50E_7329`)**: retargets the verified 5-byte `call +0x50E_7610`
//!    to return a 16-byte-aligned inverted AABB (`min > max`) when `[rbx + r13 + 0x188]` is null,
//!    so the existing `vcmpleps` check at `+0x50E_7337` skips the slot cleanly.
//! 4. **Early global cbuf upload before ring pool 1 init (`+0x4E3_10F0`)**: detours the verified
//!    10-byte prologue of `global_cbuf_upload(ctx, table, buf)` and skips only the
//!    `table != 0 && buf == 0` path until ring pool 1 (`ring1_base +0x77A_E318`,
//!    `ring1_state +0x77A_E348`) is initialized, avoiding the boot `int3` at `+0x31f50`.

use std::cell::UnsafeCell;
use std::sync::Once;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Installs all verified retail `1.0.2.1` X3D crash fixes into the mapped title image at
/// `base..base + size`. Each site verifies its own exact bytes before writing and logs a warning
/// (leaving the site untouched) on mismatch or out-of-bounds.
///
/// # Safety
/// `base..base + size` must be the mapped title image, stay mapped for the rest of the process,
/// and no title thread may be executing yet.
pub unsafe fn install(base: usize, size: usize) {
    // SAFETY: forwarded from caller; each helper checks bounds and exact bytes before writing.
    unsafe {
        job_contexts::install(base, size);
        fw_pool_guard::install(base, size);
        interior_pool_aabb::install(base, size);
        global_cbuf_upload::install(base, size);
    }
}

/// Job context pool expansion (`3 -> 16` entries).
pub mod job_contexts {
    /// Hash that names the title's pool of job contexts in its pool-size lookup table.
    pub const JOB_CONTEXTS_HASH: u32 = 0x2B86_8553;

    /// Minimum entries for the job-context pool (retail data gives it 3; each entry is 38,496 bytes).
    pub const JOB_CONTEXTS_MIN: u32 = 16;

    pub const INTERIORS_HASH: u32 = 0xDA79_3F18;
    pub const INTERIORS_MIN: u32 = 256;

    /// Hash for the title's `0x130`-byte lock-free async job pool (`+0x764_A8F0`, retail 448).
    pub const ASYNC_JOBS_HASH: u32 = 0xD984_B168;
    pub const ASYNC_JOBS_MIN: u32 = 2048;

    /// `pool_size(table, buckets, hash, default) -> u32`: `test edx, edx; je +0x2A; mov r10d, edx`.
    pub const POOL_SIZE_RVA: usize = 0x50C_EF40;
    pub const POOL_SIZE_ENTRY: [u8; 7] = [0x85, 0xD2, 0x74, 0x2A, 0x41, 0x89, 0xD2];

    /// Global holding the pointer to the title's pool of job contexts.
    pub const JOB_CONTEXTS_GLOBAL_RVA: usize = 0x99A_AD38;

    /// Entry in the title's chained pool-size hash table.
    #[repr(C)]
    pub struct PoolSize {
        pub hash: u32,
        pub size: i32,
        pub next: *const PoolSize,
    }

    pub(super) extern "win64" fn pool_size_hook(
        table: *const *const PoolSize,
        buckets: u32,
        hash: u32,
        default: u32,
    ) -> u32 {
        let mut size = default;
        if buckets != 0 && !table.is_null() {
            // SAFETY: the title's table of `buckets` chains, walked as the original leaf does.
            unsafe {
                let mut entry = *table.add((hash % buckets) as usize);
                while !entry.is_null() {
                    if (*entry).hash == hash {
                        if (*entry).size != -1 {
                            size = (*entry).size as u32;
                        }
                        break;
                    }
                    entry = (*entry).next;
                }
            }
        }
        match hash {
            JOB_CONTEXTS_HASH => size.max(JOB_CONTEXTS_MIN),
            INTERIORS_HASH => size.max(INTERIORS_MIN),
            ASYNC_JOBS_HASH => size.max(ASYNC_JOBS_MIN),
            _ => size,
        }
    }

    /// # Safety
    /// As [`super::install`].
    pub(super) unsafe fn install(base: usize, size: usize) {
        if POOL_SIZE_RVA
            .checked_add(POOL_SIZE_ENTRY.len())
            .is_none_or(|end| end > size)
        {
            tracing::warn!(
                rva = format_args!("{POOL_SIZE_RVA:#x}"),
                image_size = format_args!("{size:#x}"),
                "job contexts: pool_size not replaced, RVA outside image"
            );
            return;
        }
        // SAFETY: bounds checked above, exact entry verified by `replace`, title not running yet.
        match unsafe {
            pengvin_loader::replace::replace(
                "pool_size",
                base + POOL_SIZE_RVA,
                &POOL_SIZE_ENTRY,
                pool_size_hook as *const () as usize,
            )
        } {
            Ok(_) => tracing::info!(
                rva = format_args!("{POOL_SIZE_RVA:#x}"),
                min_entries = JOB_CONTEXTS_MIN,
                "job contexts: pool_size replaced (3 -> {JOB_CONTEXTS_MIN} minimum)"
            ),
            Err(e) => tracing::warn!(
                rva = format_args!("{POOL_SIZE_RVA:#x}"),
                error = %e,
                "job contexts: pool_size not replaced, keeping retail size"
            ),
        }
    }
}

/// Re-entrant mutex detour on `title+0x524_7960` serializing the 8-worker `fwPool` load phase.
pub mod fw_pool_guard {
    use super::*;

    pub const FWPOOL_RVA: usize = 0x524_7960;
    /// `push r15; push r14; push r13; push r12; push rsi; push rdi; push rbp; push rbx; sub rsp, 0x48`
    pub const FWPOOL_PROLOGUE: [u8; 16] = [
        0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC,
        0x48,
    ];

    pub const EMPTY_TEST_RVA: usize = FWPOOL_RVA + 0x10;
    pub const EMPTY_TEST: [u8; 40] = [
        0x48, 0x8B, 0x05, 0x61, 0x53, 0x56, 0x02, 0x41, 0x89, 0xCC, 0x41, 0xC1, 0xEC, 0x05, 0x42,
        0x8B, 0x04, 0xA0, 0x0F, 0xA3, 0xC8, 0x72, 0x11, 0x48, 0x83, 0xC4, 0x48, 0x5B, 0x5D, 0x5F,
        0x5E, 0x41, 0x5C, 0x41, 0x5D, 0x41, 0x5E, 0x41, 0x5F, 0xC3,
    ];
    pub const PENDING_RVA: usize = 0x77A_CCD8;

    static PENDING: AtomicUsize = AtomicUsize::new(0);

    fn empty(slot_idx: u32) -> bool {
        let pending = PENDING.load(Ordering::Relaxed) as *const *const u32;
        if pending.is_null() {
            return false;
        }
        let word = unsafe { pending.read().add(slot_idx as usize >> 5).read() };
        word >> (slot_idx & 31) & 1 == 0
    }

    struct RecursiveMutex(UnsafeCell<std::mem::MaybeUninit<libc::pthread_mutex_t>>);

    // SAFETY: `pthread_mutex_t` is initialized exactly once in-place under `Once` before its
    // pointer is exposed, and `pthread_mutex_t` is designed for concurrent access at a fixed
    // static address.
    unsafe impl Send for RecursiveMutex {}
    unsafe impl Sync for RecursiveMutex {}

    static FWPOOL_MUTEX: RecursiveMutex = RecursiveMutex(UnsafeCell::new(std::mem::MaybeUninit::uninit()));
    static FWPOOL_MUTEX_INIT: Once = Once::new();
    static FWPOOL_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
    static FWPOOL_CALLS: AtomicU64 = AtomicU64::new(0);
    static FWPOOL_WAITS: AtomicU64 = AtomicU64::new(0);

    pub(super) fn mutex() -> *mut libc::pthread_mutex_t {
        FWPOOL_MUTEX_INIT.call_once(|| {
            // SAFETY: uninitialized static storage initialized exactly once before any pointer is
            // exposed; never moved or destroyed.
            unsafe {
                let mut attr = std::mem::MaybeUninit::<libc::pthread_mutexattr_t>::uninit();
                assert_eq!(libc::pthread_mutexattr_init(attr.as_mut_ptr()), 0);
                let mut attr = attr.assume_init();
                assert_eq!(
                    libc::pthread_mutexattr_settype(&mut attr, libc::PTHREAD_MUTEX_RECURSIVE),
                    0
                );
                let slot = (*FWPOOL_MUTEX.0.get()).as_mut_ptr();
                assert_eq!(libc::pthread_mutex_init(slot, &attr), 0);
                let _ = libc::pthread_mutexattr_destroy(&mut attr);
            }
        });
        // `call_once` above completed initialization before returning. No reference to the cell's
        // contents is formed here, so concurrent callers never hold overlapping exclusive borrows.
        FWPOOL_MUTEX.0.get().cast::<libc::pthread_mutex_t>()
    }

    struct MutexLeaveGuard(*mut libc::pthread_mutex_t);

    impl Drop for MutexLeaveGuard {
        fn drop(&mut self) {
            // SAFETY: acquired by the owning thread before constructing the guard.
            unsafe {
                let _ = libc::pthread_mutex_unlock(self.0);
            }
        }
    }

    /// `fwPool` load job: takes slots 32 at a time from a shared counter and runs the worker on each.
    /// The thread that starts the eight jobs runs the same loop, then waits for eight to have ended.
    pub const LOAD_JOB_RVA: usize = 0x267_7460;
    pub const LOAD_JOB: [u8; 81] = [
        0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x8B, 0x41, 0x10, 0x48, 0x89, 0xCE, 0xBF,
        0x20, 0x00, 0x00, 0x00, 0xF0, 0x0F, 0xC1, 0x38, 0x8B, 0x05, 0x57, 0xE8, 0x05, 0x05, 0x39,
        0xC7, 0x73, 0x1F, 0x8D, 0x5F, 0x20, 0x39, 0xD8, 0x0F, 0x42, 0xD8, 0x39, 0xDF, 0x73, 0x0D,
        0x89, 0xF9, 0xE8, 0xCC, 0x04, 0xBD, 0x02, 0xFF, 0xC7, 0x39, 0xFB, 0x75, 0xF3, 0x48, 0x8B,
        0x46, 0x10, 0xEB, 0xCE, 0x48, 0x8B, 0x46, 0x18, 0xF0, 0xFF, 0x00, 0xB0, 0x01, 0x48, 0x83,
        0xC4, 0x20, 0x5B, 0x5F, 0x5E, 0xC3,
    ];

    #[repr(C)]
    pub struct LoadJob {
        _head: [u64; 2],
        _next: *const std::sync::atomic::AtomicU32,
        ended: *const std::sync::atomic::AtomicU32,
    }

    /// Ends without taking a slot: under the lock only one of the eight ran at a time, and the other
    /// seven held the title's job threads asleep. The thread that started them runs every slot.
    pub(super) extern "win64" fn leave_to_the_starter(job: *const LoadJob) -> u8 {
        unsafe { &*(*job).ended }.fetch_add(1, Ordering::SeqCst);
        1
    }

    pub fn stats() -> (u64, u64) {
        (
            FWPOOL_CALLS.load(Ordering::Relaxed),
            FWPOOL_WAITS.load(Ordering::Relaxed),
        )
    }

    extern "win64" fn guarded_fw_pool_worker(slot_idx: u32) {
        if empty(slot_idx) {
            return;
        }
        let lock = mutex();
        // SAFETY: initialized before the detour is placed; recursive on the owning thread.
        unsafe {
            if libc::pthread_mutex_trylock(lock) != 0 {
                FWPOOL_WAITS.fetch_add(1, Ordering::Relaxed);
                let _ = libc::pthread_mutex_lock(lock);
            }
        }
        let _leave = MutexLeaveGuard(lock);
        FWPOOL_CALLS.fetch_add(1, Ordering::Relaxed);
        let orig_addr = FWPOOL_ORIGINAL.load(Ordering::Acquire);
        // SAFETY: `detour` stores the relocated trampoline with Release ordering before patching.
        let orig: extern "win64" fn(u32) = unsafe { std::mem::transmute(orig_addr) };
        orig(slot_idx);
    }

    /// # Safety
    /// As [`super::install`].
    pub(super) unsafe fn install(base: usize, size: usize) {
        if FWPOOL_RVA
            .checked_add(FWPOOL_PROLOGUE.len())
            .is_none_or(|end| end > size)
        {
            tracing::warn!(
                rva = format_args!("{FWPOOL_RVA:#x}"),
                image_size = format_args!("{size:#x}"),
                "fwPool guard: not placed, RVA outside image"
            );
            return;
        }
        let target = base + FWPOOL_RVA;
        // SAFETY: bounds checked above; caller guarantees mapped image.
        let found = unsafe { std::slice::from_raw_parts(target as *const u8, FWPOOL_PROLOGUE.len()) };
        if found != FWPOOL_PROLOGUE {
            tracing::warn!(
                rva = format_args!("{FWPOOL_RVA:#x}"),
                "fwPool guard: not placed, prologue bytes differ"
            );
            return;
        }
        if EMPTY_TEST_RVA + EMPTY_TEST.len() <= size && PENDING_RVA + 8 <= size {
            let test = unsafe {
                std::slice::from_raw_parts((base + EMPTY_TEST_RVA) as *const u8, EMPTY_TEST.len())
            };
            if test == EMPTY_TEST {
                PENDING.store(base + PENDING_RVA, Ordering::Relaxed);
            } else {
                tracing::warn!("fwPool guard: empty slots still take the lock, instructions differ");
            }
        }
        // Pre-initialize the recursive mutex before patching so workers never race on init.
        let _ = mutex();
        // SAFETY: exact 16-byte position-independent prologue verified above; title not running yet.
        match unsafe {
            pengvin_loader::detour::detour(
                target,
                &FWPOOL_PROLOGUE,
                &[],
                guarded_fw_pool_worker as *const () as usize,
                &FWPOOL_ORIGINAL,
            )
        } {
            Ok(()) => tracing::info!(
                rva = format_args!("{FWPOOL_RVA:#x}"),
                "fwPool guard: serialized 8-worker load phase"
            ),
            Err(e) => tracing::warn!(
                rva = format_args!("{FWPOOL_RVA:#x}"),
                error = %e,
                "fwPool guard: not placed"
            ),
        }
        if LOAD_JOB_RVA + LOAD_JOB.len() > size {
            return;
        }
        // SAFETY: bounds checked above, exact function verified by `replace`, title not running yet.
        match unsafe {
            pengvin_loader::replace::replace(
                "fwPool load job",
                base + LOAD_JOB_RVA,
                &LOAD_JOB,
                leave_to_the_starter as *const () as usize,
            )
        } {
            Ok(_) => tracing::info!(
                rva = format_args!("{LOAD_JOB_RVA:#x}"),
                "fwPool load: one thread runs every slot, the other seven stay free"
            ),
            Err(e) => tracing::warn!(
                rva = format_args!("{LOAD_JOB_RVA:#x}"),
                error = %e,
                "fwPool load: jobs still queue on the lock"
            ),
        }
    }
}

/// Null-pointer guard on the interior bounds pool scan call at `title+0x50E_7329`.
pub mod interior_pool_aabb {
    use super::*;

    pub const CALL_RVA: usize = 0x50E_7329;
    pub const CALL_BYTES: [u8; 5] = [0xE8, 0xE2, 0x02, 0x00, 0x00];

    /// Verified 41-byte sequence (`+0x50E_7321..+0x50E_734A`):
    ///   `+0x50e7321`: `mov rcx, [rbx+r13+0x188]`
    ///   `+0x50e7329`: `call 0x1450e7610` (`lea rax, [rcx+0x70]; ret`)
    ///   `+0x50e732e`: `vmovaps xmm1, [rax]; vmovaps xmm2, [rax+0x10]`
    ///   `+0x50e7337`: `vcmpleps xmm0, xmm1, xmm2; vmovmskps eax, xmm0; not al; test al, 7; jne +0x50e73e6`
    pub const CONTEXT_RVA: usize = 0x50E_7321;
    pub const CONTEXT_BYTES: [u8; 41] = [
        0x4A, 0x8B, 0x8C, 0x2B, 0x88, 0x01, 0x00, 0x00, 0xE8, 0xE2, 0x02, 0x00, 0x00, 0xC5, 0xF8,
        0x28, 0x08, 0xC5, 0xF8, 0x28, 0x50, 0x10, 0xC5, 0xF0, 0xC2, 0xC2, 0x02, 0xC5, 0xF8, 0x50,
        0xC0, 0xF6, 0xD0, 0xA8, 0x07, 0x0F, 0x85, 0x9C, 0x00, 0x00, 0x00,
    ];

    pub const CALLEE_RVA: usize = 0x50E_7610;
    pub const CALLEE_BYTES: [u8; 5] = [0x48, 0x8D, 0x41, 0x70, 0xC3];
    pub const AABB_OFFSET: usize = 0x70;

    /// 16-byte aligned inverted AABB (`min > max`) returned when an allocated pool slot has a null
    /// `+0x188` pointer; `vcmpleps(min, max)` at `+0x50E_7337` fails all axes and skips the slot.
    #[repr(C, align(16))]
    pub(super) struct EmptyAabb {
        pub(super) min: [f32; 4],
        pub(super) max: [f32; 4],
    }

    static EMPTY_AABB: EmptyAabb = EmptyAabb {
        min: [1.0, 1.0, 1.0, 0.0],
        max: [-1.0, -1.0, -1.0, 0.0],
    };

    pub(super) static NULL_SKIPPED: AtomicU64 = AtomicU64::new(0);

    #[cold]
    #[inline(never)]
    fn null_fallback() -> usize {
        let skipped = NULL_SKIPPED.fetch_add(1, Ordering::Relaxed) + 1;
        if skipped == 1 || skipped.is_power_of_two() {
            tracing::info!(
                skipped,
                "interior pool AABB: skipped null bounds pointer (title+0x50e7329)"
            );
        }
        (&raw const EMPTY_AABB) as usize
    }

    pub extern "win64" fn guarded(obj: usize) -> usize {
        if obj != 0 {
            return obj + AABB_OFFSET;
        }
        null_fallback()
    }

    /// # Safety
    /// As [`super::install`].
    pub(super) unsafe fn install(base: usize, size: usize) {
        let in_image = |rva: usize, len: usize| rva.checked_add(len).is_some_and(|end| end <= size);
        if !in_image(CONTEXT_RVA, CONTEXT_BYTES.len())
            || !in_image(CALLEE_RVA, CALLEE_BYTES.len())
            || !in_image(CALL_RVA, CALL_BYTES.len())
        {
            tracing::warn!(
                rva = format_args!("{CALL_RVA:#x}"),
                image_size = format_args!("{size:#x}"),
                "interior pool AABB guard: not placed, RVA outside image"
            );
            return;
        }
        // SAFETY: bounds checked above; caller guarantees mapped image.
        let (context_ok, callee_ok) = unsafe {
            (
                std::slice::from_raw_parts((base + CONTEXT_RVA) as *const u8, CONTEXT_BYTES.len())
                    == CONTEXT_BYTES,
                std::slice::from_raw_parts((base + CALLEE_RVA) as *const u8, CALLEE_BYTES.len())
                    == CALLEE_BYTES,
            )
        };
        if !context_ok || !callee_ok {
            tracing::warn!(
                rva = format_args!("{CALL_RVA:#x}"),
                context_ok,
                callee_ok,
                "interior pool AABB guard: bytes differ, skipped"
            );
            return;
        }
        // SAFETY: verified direct 5-byte `call rel32` site; title not running yet.
        match unsafe {
            pengvin_loader::detour::call_site(base + CALL_RVA, &CALL_BYTES, guarded as *const () as usize)
        } {
            Ok(()) => tracing::info!(
                site = format_args!("{CALL_RVA:#x}"),
                "interior pool AABB guard: placed"
            ),
            Err(e) => tracing::warn!(
                site = format_args!("{CALL_RVA:#x}"),
                error = %e,
                "interior pool AABB guard: not placed"
            ),
        }
    }
}

/// Boot-time guard on `global_cbuf_upload(ctx, table, buf)` (`title+0x4E3_10F0`).
///
/// During early boot, init task `0x36cc186c` publishes `[0x149aae570]` before task `0x3e459916`
/// (`0x140cc8170`) initializes constant/scratch ring buffer pool 1. The loading-screen render loop
/// (`0x144fd1c2b -> 0x140122190 -> desc_global_table_bind_gfx_q(0x10)`) can then call this
/// function with `table != 0 && buf == 0`; when dirty bit `0x8` is set it allocates `0x7fc` bytes
/// from the still-zeroed pool 1 and traps with `int3` at `+0x31f50`. Skipping matches the existing
/// no-op exit taken when dirty bit `0x8` is clear. Inline (`table == 0`) and dedicated-buffer
/// (`buf != 0`) uploads pass through untouched; once pool 1 is live, readiness latches.
pub mod global_cbuf_upload {
    use super::*;
    use std::sync::atomic::AtomicBool;

    /// `push r14; push rsi; push rdi; push rbp; push rbx; sub rsp, 0x70`.
    pub const UPLOAD_RVA: usize = 0x4E3_10F0;
    pub const UPLOAD_PROLOGUE: [u8; 10] = [0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x70];
    /// Ring pool 1 backing base pointer (`.data`/BSS, stored by `0x140cc8616`).
    pub const RING1_BASE_RVA: usize = 0x77A_E318;
    /// Ring pool 1 packed `(head, tail)` state (`.data`/BSS, stored by the `vmovdqa` at
    /// `0x140cc8570` covering `0x1477ae340..0x1477ae360`, before `ring1_base`).
    pub const RING1_STATE_RVA: usize = 0x77A_E348;

    static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
    static RING1_BASE: AtomicUsize = AtomicUsize::new(0);
    static RING1_STATE: AtomicUsize = AtomicUsize::new(0);
    static READY: AtomicBool = AtomicBool::new(false);
    pub(super) static SKIPPED: AtomicU64 = AtomicU64::new(0);

    /// `true` when the call would allocate from ring pool 1 before it is fully initialized.
    #[inline]
    pub fn should_skip(table: u64, buf: u64, ring1_base: u64, ring1_state: u64) -> bool {
        table != 0 && buf == 0 && (ring1_base == 0 || ring1_state == 0)
    }

    pub(super) extern "win64" fn guarded(ctx: u64, table: u64, buf: u64) -> u64 {
        // SAFETY: `detour` stores the relocated trampoline with Release ordering before patching.
        let original: extern "win64" fn(u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(ORIGINAL.load(Ordering::Acquire)) };
        if table == 0 || buf != 0 || READY.load(Ordering::Acquire) {
            return original(ctx, table, buf);
        }
        let base_addr = RING1_BASE.load(Ordering::Relaxed);
        let state_addr = RING1_STATE.load(Ordering::Relaxed);
        // SAFETY: 8-byte-aligned globals inside the mapped image (bounds checked at install).
        // `ring1_state` is written before `ring1_base`, so reading `ring1_base` first and then
        // fencing ensures pool 1 is fully initialized before latching `READY`.
        let ring1_base = unsafe { (base_addr as *const u64).read_volatile() };
        std::sync::atomic::fence(Ordering::Acquire);
        let ring1_state = unsafe { (state_addr as *const u64).read_volatile() };
        if should_skip(table, buf, ring1_base, ring1_state) {
            let skipped = SKIPPED.fetch_add(1, Ordering::Relaxed) + 1;
            if skipped.is_power_of_two() {
                tracing::info!(
                    skipped,
                    ring1_base = format_args!("{ring1_base:#x}"),
                    ring1_state = format_args!("{ring1_state:#x}"),
                    "global cbuf upload guard: skipped early upload before ring pool 1 init"
                );
            }
            return 0;
        }
        READY.store(true, Ordering::Release);
        original(ctx, table, buf)
    }

    /// # Safety
    /// As [`super::install`].
    pub(super) unsafe fn install(base: usize, size: usize) {
        let in_image = |rva: usize, len: usize| rva.checked_add(len).is_some_and(|end| end <= size);
        if !in_image(UPLOAD_RVA, UPLOAD_PROLOGUE.len())
            || !in_image(RING1_BASE_RVA, 8)
            || !in_image(RING1_STATE_RVA, 8)
        {
            tracing::warn!(
                rva = format_args!("{UPLOAD_RVA:#x}"),
                image_size = format_args!("{size:#x}"),
                "global cbuf upload guard: not placed, RVA outside image"
            );
            return;
        }
        let target = base + UPLOAD_RVA;
        // SAFETY: bounds checked above; caller guarantees mapped image.
        let found = unsafe { std::slice::from_raw_parts(target as *const u8, UPLOAD_PROLOGUE.len()) };
        if found != UPLOAD_PROLOGUE {
            tracing::warn!(
                rva = format_args!("{UPLOAD_RVA:#x}"),
                "global cbuf upload guard: not placed, prologue bytes differ"
            );
            return;
        }
        RING1_BASE.store(base + RING1_BASE_RVA, Ordering::Relaxed);
        RING1_STATE.store(base + RING1_STATE_RVA, Ordering::Relaxed);
        READY.store(false, Ordering::Relaxed);
        // SAFETY: exact 10-byte position-independent prologue verified above; title not running yet.
        match unsafe {
            pengvin_loader::detour::detour(
                target,
                &UPLOAD_PROLOGUE,
                &[],
                guarded as *const () as usize,
                &ORIGINAL,
            )
        } {
            Ok(()) => tracing::info!(
                rva = format_args!("{UPLOAD_RVA:#x}"),
                "global cbuf upload guard: placed"
            ),
            Err(e) => tracing::warn!(
                rva = format_args!("{UPLOAD_RVA:#x}"),
                error = %e,
                "global cbuf upload guard: not placed"
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn job_contexts_pool_size_lookup_raises_only_target_hash() {
        let leaf = job_contexts::PoolSize {
            hash: job_contexts::JOB_CONTEXTS_HASH,
            size: 3,
            next: std::ptr::null(),
        };
        let other = job_contexts::PoolSize {
            hash: 0x1234_5678,
            size: 3,
            next: &leaf,
        };
        let buckets = [&other as *const job_contexts::PoolSize];
        // Target hash is raised from 3 to 16.
        assert_eq!(
            unsafe {
                let f: extern "win64" fn(*const *const job_contexts::PoolSize, u32, u32, u32) -> u32 =
                    std::mem::transmute(job_contexts::pool_size_hook as *const () as usize);
                f(buckets.as_ptr(), 1, job_contexts::JOB_CONTEXTS_HASH, 1)
            },
            job_contexts::JOB_CONTEXTS_MIN
        );
        // Unrelated hash keeps its table value (3).
        assert_eq!(
            unsafe {
                let f: extern "win64" fn(*const *const job_contexts::PoolSize, u32, u32, u32) -> u32 =
                    std::mem::transmute(job_contexts::pool_size_hook as *const () as usize);
                f(buckets.as_ptr(), 1, 0x1234_5678, 1)
            },
            3
        );
        // Missing hash returns default; target hash missing returns at least 16.
        assert_eq!(
            unsafe {
                let f: extern "win64" fn(*const *const job_contexts::PoolSize, u32, u32, u32) -> u32 =
                    std::mem::transmute(job_contexts::pool_size_hook as *const () as usize);
                f(std::ptr::null(), 0, 0x9999_9999, 7)
            },
            7
        );
        assert_eq!(
            unsafe {
                let f: extern "win64" fn(*const *const job_contexts::PoolSize, u32, u32, u32) -> u32 =
                    std::mem::transmute(job_contexts::pool_size_hook as *const () as usize);
                f(std::ptr::null(), 0, job_contexts::JOB_CONTEXTS_HASH, 3)
            },
            job_contexts::JOB_CONTEXTS_MIN
        );
    }

    #[test]
    fn interior_pool_aabb_guard_preserves_nonzero_and_returns_aligned_inverted_aabb_on_null() {
        let before = interior_pool_aabb::NULL_SKIPPED.load(Ordering::Relaxed);
        assert_eq!(
            interior_pool_aabb::guarded(0x1234_5000),
            0x1234_5000 + interior_pool_aabb::AABB_OFFSET
        );
        assert_eq!(interior_pool_aabb::NULL_SKIPPED.load(Ordering::Relaxed), before);

        let ptr = interior_pool_aabb::guarded(0);
        assert_eq!(ptr % 16, 0, "vmovaps requires 16-byte alignment");
        assert_eq!(interior_pool_aabb::NULL_SKIPPED.load(Ordering::Relaxed), before + 1);
        // SAFETY: points to static 16-byte-aligned `EMPTY_AABB`.
        let aabb = unsafe { &*(ptr as *const interior_pool_aabb::EmptyAabb) };
        let mut mask = 0u8;
        for i in 0..3 {
            if aabb.min[i] <= aabb.max[i] {
                mask |= 1 << i;
            }
        }
        assert_eq!((!mask) & 0x7, 0x7);
    }

    #[test]
    fn global_cbuf_upload_skips_only_uninitialized_ring1_table_uploads() {
        use global_cbuf_upload::should_skip;
        // Inline upload (table == 0) never touches ring pool 1.
        assert!(!should_skip(0, 0, 0, 0));
        // Dedicated buffer upload (buf != 0) never touches ring pool 1.
        assert!(!should_skip(0x14f2_808a0, 0x15d6_00000, 0, 0));
        // Uninitialized pool 1 during early desc_global_table_bind_gfx_q(0x10).
        assert!(should_skip(0x14f2_808a0, 0, 0, 0));
        // Half-initialized: ring1_state stored, ring1_base not yet.
        assert!(should_skip(0x14f2_808a0, 0, 0, 0x0120_0000u64 << 32));
        // Degenerate zero state with non-zero base.
        assert!(should_skip(0x14f2_808a0, 0, 0x2000_0000, 0));
        // Fully initialized pool 1 passes through.
        assert!(!should_skip(0x14f2_808a0, 0, 0x2000_0000, 0x0120_0000u64 << 32));
    }

    #[test]
    fn fw_pool_recursive_mutex_allows_reentry_and_hands_off_after_both_releases() {
        let lock = fw_pool_guard::mutex();
        // SAFETY: `mutex()` initializes the recursive mutex once before returning its pointer.
        unsafe {
            assert_eq!(libc::pthread_mutex_lock(lock), 0);
            assert_eq!(libc::pthread_mutex_trylock(lock), 0, "owner must be able to re-enter");
        }
        let lock_addr = lock as usize;
        // Still held twice: another thread must fail `trylock`.
        let busy_while_double_held = std::thread::spawn(move || unsafe {
            libc::pthread_mutex_trylock(lock_addr as *mut libc::pthread_mutex_t)
        })
        .join()
        .unwrap();
        assert_eq!(busy_while_double_held, libc::EBUSY);

        // First unlock leaves depth 1: another thread must still see `EBUSY`.
        unsafe { assert_eq!(libc::pthread_mutex_unlock(lock), 0) };
        let busy_after_one_unlock = std::thread::spawn(move || unsafe {
            libc::pthread_mutex_trylock(lock_addr as *mut libc::pthread_mutex_t)
        })
        .join()
        .unwrap();
        assert_eq!(busy_after_one_unlock, libc::EBUSY);

        // Second unlock releases ownership: another thread can now acquire and release.
        unsafe { assert_eq!(libc::pthread_mutex_unlock(lock), 0) };
        let acquired = std::thread::spawn(move || unsafe {
            let ptr = lock_addr as *mut libc::pthread_mutex_t;
            let rc = libc::pthread_mutex_trylock(ptr);
            if rc == 0 {
                assert_eq!(libc::pthread_mutex_unlock(ptr), 0);
            }
            rc
        })
        .join()
        .unwrap();
        assert_eq!(acquired, 0);
    }
}


use std::cell::UnsafeCell;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

use crate::mem::PAGE;

const UFFD_USER_MODE_ONLY: libc::c_int = 1;
const UFFD_API: u64 = 0xAA;
const UFFD_FEATURE_SIGBUS: u64 = 1 << 7;
const UFFD_FEATURE_WP_UNPOPULATED: u64 = 1 << 13;
const UFFD_FEATURE_WP_ASYNC: u64 = 1 << 15;
const UFFDIO_REGISTER_MODE_MISSING: u64 = 1;
const UFFDIO_REGISTER_MODE_WP: u64 = 1 << 1;
const UFFDIO_WRITEPROTECT_MODE_WP: u64 = 1;
const IS_WPALLOWED: u64 = 1;
const IS_WRITTEN: u64 = 1 << 1;
const PM_SCAN_WP_MATCHING: u64 = 1;
const PM_SCAN_CHECK_WPASYNC: u64 = 1 << 1;

#[repr(C)]
struct UffdioApi {
    api: u64,
    features: u64,
    ioctls: u64,
}

#[repr(C)]
struct UffdioRegister {
    start: u64,
    len: u64,
    mode: u64,
    ioctls: u64,
}

#[repr(C)]
struct UffdioWriteprotect {
    start: u64,
    len: u64,
    mode: u64,
}

#[repr(C)]
struct UffdioCopy {
    dst: u64,
    src: u64,
    len: u64,
    mode: u64,
    copied: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PageRegion {
    start: u64,
    end: u64,
    categories: u64,
}

#[repr(C)]
struct PmScanArg {
    size: u64,
    flags: u64,
    start: u64,
    end: u64,
    walk_end: u64,
    vec: u64,
    vec_len: u64,
    max_pages: u64,
    category_inverted: u64,
    category_mask: u64,
    category_anyof_mask: u64,
    return_mask: u64,
}

const fn iowr<T>(kind: u8, nr: u8) -> libc::c_ulong {
    (3 << 30)
        | ((size_of::<T>() as libc::c_ulong) << 16)
        | ((kind as libc::c_ulong) << 8)
        | nr as libc::c_ulong
}

const UFFDIO_API: libc::c_ulong = iowr::<UffdioApi>(0xAA, 0x3F);
const UFFDIO_REGISTER: libc::c_ulong = iowr::<UffdioRegister>(0xAA, 0x00);
const UFFDIO_COPY: libc::c_ulong = iowr::<UffdioCopy>(0xAA, 0x03);
const UFFDIO_WRITEPROTECT: libc::c_ulong = iowr::<UffdioWriteprotect>(0xAA, 0x06);
const PAGEMAP_SCAN: libc::c_ulong = iowr::<PmScanArg>(b'f', 16);

struct Fds {
    uffd: OwnedFd,
    pagemap: OwnedFd,
}

fn errno() -> i32 {
    io::Error::last_os_error()
        .raw_os_error()
        .unwrap_or(libc::EIO)
}

fn userfaultfd(features: u64) -> Result<OwnedFd, i32> {
    let flags = libc::O_CLOEXEC | libc::O_NONBLOCK | UFFD_USER_MODE_ONLY;
    // SAFETY: a system call that only returns a descriptor.
    let raw = unsafe { libc::syscall(libc::SYS_userfaultfd, flags) };
    if raw < 0 {
        return Err(errno());
    }
    // SAFETY: a fresh descriptor, ours alone.
    let uffd = unsafe { OwnedFd::from_raw_fd(raw as i32) };
    let mut api = UffdioApi {
        api: UFFD_API,
        features,
        ioctls: 0,
    };
    // SAFETY: the argument is the struct the request names.
    if unsafe { libc::ioctl(uffd.as_raw_fd(), UFFDIO_API, &mut api) } < 0 {
        return Err(errno());
    }
    Ok(uffd)
}

fn open() -> Result<Fds, i32> {
    let uffd = userfaultfd(UFFD_FEATURE_WP_ASYNC | UFFD_FEATURE_WP_UNPOPULATED)?;
    let pagemap = std::fs::File::open("/proc/self/pagemap")
        .map_err(|error| error.raw_os_error().unwrap_or(libc::EIO))?
        .into();
    Ok(Fds { uffd, pagemap })
}

/// The userfaultfd (kept open for the life of the process: closing it would drop every
/// registration) and `/proc/self/pagemap`.
fn fds() -> io::Result<&'static Fds> {
    static FDS: OnceLock<Result<Fds, i32>> = OnceLock::new();
    FDS.get_or_init(open)
        .as_ref()
        .map_err(|&e| io::Error::from_raw_os_error(e))
}

pub fn available() -> io::Result<()> {
    fds().map(|_| ())
}

fn span(at: usize, len: usize) -> io::Result<(usize, usize)> {
    match at.checked_add(len) {
        Some(end) if len > 0 && at.is_multiple_of(PAGE) && len.is_multiple_of(PAGE) => {
            Ok((at, end))
        }
        _ => Err(io::Error::from_raw_os_error(libc::EINVAL)),
    }
}

pub fn register(at: usize, len: usize) -> io::Result<()> {
    let (at, end) = span(at, len)?;
    let mut arg = UffdioRegister {
        start: at as u64,
        len: (end - at) as u64,
        mode: UFFDIO_REGISTER_MODE_WP,
        ioctls: 0,
    };
    // SAFETY: the argument is the struct the request names.
    if unsafe { libc::ioctl(fds()?.uffd.as_raw_fd(), UFFDIO_REGISTER, &mut arg) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

static SIGNALLED: AtomicI32 = AtomicI32::new(-1);

/// The userfaultfd whose write protection the kernel does not resolve: the first write to a
/// protected page is a `SIGBUS` at the writing thread. Kept open for the life of the process.
pub fn signalled() -> io::Result<()> {
    static OPENED: OnceLock<Result<(), i32>> = OnceLock::new();
    OPENED
        .get_or_init(|| {
            let uffd = userfaultfd(UFFD_FEATURE_SIGBUS | UFFD_FEATURE_WP_UNPOPULATED)?;
            SIGNALLED.store(uffd.into_raw_fd(), Ordering::Release);
            Ok(())
        })
        .map_err(io::Error::from_raw_os_error)
}

pub fn register_signalled(at: usize, len: usize) -> io::Result<()> {
    signalled()?;
    let (at, end) = span(at, len)?;
    let mut arg = UffdioRegister {
        start: at as u64,
        len: (end - at) as u64,
        mode: UFFDIO_REGISTER_MODE_WP,
        ioctls: 0,
    };
    // SAFETY: the argument is the struct the request names.
    if unsafe { libc::ioctl(SIGNALLED.load(Ordering::Acquire), UFFDIO_REGISTER, &mut arg) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Takes (`away`) or gives back the write access of `[at, end)` through the signalled userfaultfd.
pub fn signalled_write(at: usize, end: usize, away: bool) -> bool {
    let mut arg = UffdioWriteprotect {
        start: at as u64,
        len: (end - at) as u64,
        mode: if away { UFFDIO_WRITEPROTECT_MODE_WP } else { 0 },
    };
    let uffd = SIGNALLED.load(Ordering::Acquire);
    // SAFETY: SIGNALLED keeps the descriptor open, and arg is writable with the layout this ioctl expects.
    uffd >= 0 && unsafe { libc::ioctl(uffd, UFFDIO_WRITEPROTECT, &mut arg) } == 0
}

static FILLED: AtomicI32 = AtomicI32::new(-1);

/// The userfaultfd whose missing pages the thread that touches them fills, on `SIGBUS`. Kept open for the life of the
/// process.
pub fn filled() -> io::Result<()> {
    static OPENED: OnceLock<Result<(), i32>> = OnceLock::new();
    OPENED
        .get_or_init(|| {
            FILLED.store(userfaultfd(UFFD_FEATURE_SIGBUS)?.into_raw_fd(), Ordering::Release);
            Ok(())
        })
        .map_err(io::Error::from_raw_os_error)
}

/// Has a touch of a missing page of `[at, at + len)` be a `SIGBUS`, for [`fill`].
pub fn fill_missing(at: usize, len: usize) -> io::Result<()> {
    let mut arg = UffdioRegister {
        start: at as u64,
        len: len as u64,
        mode: UFFDIO_REGISTER_MODE_MISSING,
        ioctls: 0,
    };
    // SAFETY: the argument is the struct the request names.
    if unsafe { libc::ioctl(FILLED.load(Ordering::Acquire), UFFDIO_REGISTER, &mut arg) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Puts a copy of the page at `from` at `at`, all at once. True as well where the touch is to be tried again: another
/// thread filled it, or its mapping is changing.
pub fn fill(at: usize, from: usize) -> bool {
    let mut arg = UffdioCopy {
        dst: at as u64,
        src: from as u64,
        len: PAGE as u64,
        mode: 0,
        copied: 0,
    };
    // SAFETY: the argument is the struct the request names, and `from` is a page the caller holds.
    let done = unsafe { libc::ioctl(FILLED.load(Ordering::Acquire), UFFDIO_COPY, &mut arg) };
    done == 0 || matches!(errno(), libc::EEXIST | libc::EAGAIN | libc::ENOENT)
}

fn scan(
    at: usize,
    end: usize,
    flags: u64,
    mask: u64,
    max_pages: usize,
    each: impl FnMut(usize, usize),
) -> io::Result<usize> {
    let mut regions = [PageRegion::default(); 256];
    scan_with(at, end, flags, mask, max_pages, &mut regions, each)
}

fn scan_with(
    at: usize,
    end: usize,
    flags: u64,
    mask: u64,
    max_pages: usize,
    regions: &mut [PageRegion],
    mut each: impl FnMut(usize, usize),
) -> io::Result<usize> {
    let pagemap = fds()?.pagemap.as_raw_fd();
    let (mut from, mut left) = (at, max_pages);
    while from < end {
        let mut arg = PmScanArg {
            size: size_of::<PmScanArg>() as u64,
            flags,
            start: from as u64,
            end: end as u64,
            walk_end: 0,
            vec: regions.as_mut_ptr() as u64,
            vec_len: regions.len() as u64,
            max_pages: left as u64,
            category_inverted: 0,
            category_mask: mask,
            category_anyof_mask: 0,
            return_mask: mask,
        };
        // SAFETY: the argument is the struct the request names, and `vec` has room for `vec_len`
        // regions.
        let n = unsafe { libc::ioctl(pagemap, PAGEMAP_SCAN, &mut arg) };
        if n < 0 {
            return Err(io::Error::last_os_error());
        }
        for region in &regions[..n as usize] {
            let (start, stop) = (region.start as usize, region.end as usize);
            each(start, stop);
            if max_pages != 0 {
                left -= (stop - start) / PAGE;
            }
        }
        let walked = arg.walk_end as usize;
        if max_pages != 0 && left == 0 {
            return Ok(walked);
        }
        if walked <= from {
            return Err(io::Error::from_raw_os_error(libc::EIO));
        }
        from = walked;
    }
    Ok(end)
}

// Before 6.8.10 (and in early 6.9 release candidates), the IS_WRITTEN-only scan could skip
// written, non-present pages (upstream 2c7ad9a590d1 / stable 754a1b3e6590).
pub(super) fn fast_drain_release(release: &str) -> bool {
    let end = release
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(release.len());
    let (version, rest) = release.split_at(end);
    let mut parts = version.split('.');
    let mut number = || parts.next()?.parse::<u32>().ok();
    match (number(), number(), number()) {
        (Some(6), Some(9), Some(0)) if rest.starts_with("-rc") => false,
        (Some(major), Some(minor), Some(patch)) => (major, minor, patch) >= (6, 8, 10),
        _ => false,
    }
}

pub(super) fn fast_drain_supported() -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        let mut name = std::mem::MaybeUninit::uninit();
        // SAFETY: uname fills the utsname on success, including a nul-terminated release.
        let release = unsafe {
            if libc::uname(name.as_mut_ptr()) != 0 {
                return false;
            }
            std::ffi::CStr::from_ptr((*name.as_ptr()).release.as_ptr())
        };
        release.to_str().is_ok_and(fast_drain_release)
    })
}

const MIN_PARALLEL_SCAN: usize = 16 << 20;
const MIN_CHUNK_BYTES: usize = 8 << 20;
const MAX_CHUNK_BYTES: usize = 32 << 20;
const PMD_ALIGN: usize = 2 << 20;
const WORKER_REGION_BUF: usize = 2048;

struct ScanWorkerOut {
    pages: Vec<usize>,
    regions: Vec<PageRegion>,
}

impl ScanWorkerOut {
    fn new() -> Self {
        Self {
            pages: Vec::new(),
            regions: vec![PageRegion::default(); WORKER_REGION_BUF],
        }
    }
}

struct ScanCell(UnsafeCell<ScanWorkerOut>);

// SAFETY: Worker `tid` exclusively mutates `outs[tid]` while `work_pool::run` is active; the
// caller reads `outs[..active]` only after `work_pool::run` returns while holding `lock`.
unsafe impl Sync for ScanCell {}

#[derive(Clone, Copy, Default)]
struct ScanChunkEntry {
    off: u32,
    len: u32,
    worker: u8,
    err: i32,
}

struct ScanScratch {
    lock: Mutex<()>,
    next_chunk: AtomicUsize,
    outs: Box<[ScanCell]>,
    chunks: UnsafeCell<Vec<(usize, usize)>>,
    entries: UnsafeCell<Vec<ScanChunkEntry>>,
}

// SAFETY: `chunks` and `entries` are resized/filled only by the caller under `lock` before
// `work_pool::run`; workers read `chunks` immutably and write pairwise-disjoint `entries[idx]`
// via `next_chunk.fetch_add`; caller reads `entries` after `work_pool::run` returns.
unsafe impl Sync for ScanScratch {}

static SCAN_SCRATCH: LazyLock<ScanScratch> = LazyLock::new(|| {
    let threads = crate::work_pool::threads();
    let outs: Box<[ScanCell]> = (0..threads)
        .map(|_| ScanCell(UnsafeCell::new(ScanWorkerOut::new())))
        .collect();
    ScanScratch {
        lock: Mutex::new(()),
        next_chunk: AtomicUsize::new(0),
        outs,
        chunks: UnsafeCell::new(Vec::with_capacity(64)),
        entries: UnsafeCell::new(Vec::with_capacity(64)),
    }
});

fn split_pmd_chunks(at: usize, end: usize, threads: usize, chunks: &mut Vec<(usize, usize)>) {
    chunks.clear();
    let total_bytes = end.saturating_sub(at);
    let target = (total_bytes / (threads.max(1) * 2)).clamp(MIN_CHUNK_BYTES, MAX_CHUNK_BYTES);
    let target = (target + PMD_ALIGN - 1) & !(PMD_ALIGN - 1);
    let mut cur = at;
    while cur < end {
        let rem = end - cur;
        let next = if rem <= target + PMD_ALIGN {
            end
        } else {
            let raw = cur + target;
            let aligned = (raw + PMD_ALIGN - 1) & !(PMD_ALIGN - 1);
            aligned.clamp(cur + PAGE, end)
        };
        chunks.push((cur, next));
        cur = next;
    }
}

fn drain_parallel(at: usize, end: usize, threads: usize, pages: &mut Vec<usize>) -> io::Result<usize> {
    let scratch = &*SCAN_SCRATCH;
    let _guard = scratch.lock.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: `lock` serializes all access to `chunks` and `entries`.
    let chunks = unsafe { &mut *scratch.chunks.get() };
    // SAFETY: `lock` serializes all access to `chunks` and `entries`.
    let entries = unsafe { &mut *scratch.entries.get() };
    split_pmd_chunks(at, end, threads, chunks);
    entries.resize(chunks.len(), ScanChunkEntry::default());
    let active = threads.min(chunks.len()).max(1);
    scratch.next_chunk.store(0, Ordering::Relaxed);
    let chunks_slice: &[(usize, usize)] = chunks;
    let entries_addr = entries.as_mut_ptr() as usize;
    let flags = PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC;

    crate::work_pool::run(active, |tid| {
        // SAFETY: `tid < active <= outs.len()`, exclusive to this thread during `work_pool::run`.
        let out = unsafe { &mut *scratch.outs[tid].0.get() };
        out.pages.clear();
        let entries_ptr = entries_addr as *mut ScanChunkEntry;
        loop {
            let idx = scratch.next_chunk.fetch_add(1, Ordering::Relaxed);
            if idx >= chunks_slice.len() {
                break;
            }
            let (lo, hi) = chunks_slice[idx];
            let off = out.pages.len() as u32;
            let err = match scan_with(
                lo,
                hi,
                flags,
                IS_WRITTEN,
                usize::MAX,
                &mut out.regions,
                |start, stop| {
                    out.pages.extend((start..stop).step_by(PAGE));
                },
            ) {
                Ok(_) => 0,
                Err(e) => e.raw_os_error().unwrap_or(libc::EIO),
            };
            let len = (out.pages.len() as u32).saturating_sub(off);
            // SAFETY: `idx` is uniquely claimed via `next_chunk.fetch_add`.
            unsafe {
                entries_ptr.add(idx).write(ScanChunkEntry {
                    off,
                    len,
                    worker: tid as u8,
                    err,
                });
            }
        }
    });

    for entry in entries.iter() {
        if entry.err != 0 {
            return Err(io::Error::from_raw_os_error(entry.err));
        }
    }
    for entry in entries.iter() {
        if entry.len == 0 {
            continue;
        }
        // SAFETY: `work_pool::run` completed and synchronized all worker writes; `lock` is held.
        let out = unsafe { &*scratch.outs[entry.worker as usize].0.get() };
        let start = entry.off as usize;
        pages.extend_from_slice(&out.pages[start..start + entry.len as usize]);
    }
    Ok(end)
}

// The kernel has a fast path for IS_WRITTEN alone. Reject a lost registration
// instead of silently omitting writes from a replacement mapping.
pub(super) fn drain(at: usize, end: usize, pages: &mut Vec<usize>) -> io::Result<usize> {
    let _draining = pengvin_probe::span!("dirty: kernel::drain");
    let threads = crate::work_pool::threads();
    if end.saturating_sub(at) >= MIN_PARALLEL_SCAN && threads > 1 {
        return drain_parallel(at, end, threads, pages);
    }
    let flags = PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC;
    scan(at, end, flags, IS_WRITTEN, usize::MAX, |start, stop| {
        pages.extend((start..stop).step_by(PAGE));
    })
}

const WATCHED_AND_WRITTEN: u64 = IS_WRITTEN | IS_WPALLOWED;

pub fn written(at: usize, len: usize, reset: bool, max: usize) -> io::Result<(Vec<usize>, usize)> {
    let (at, end) = span(at, len)?;
    let flags = if reset { PM_SCAN_WP_MATCHING } else { 0 };
    let mut pages = Vec::new();
    let stopped = scan(at, end, flags, WATCHED_AND_WRITTEN, max, |start, stop| {
        pages.extend((start..stop).step_by(PAGE))
    })?;
    Ok((pages, stopped))
}

pub fn unprotect(at: usize, len: usize) -> io::Result<()> {
    let mut arg = UffdioWriteprotect {
        start: at as u64,
        len: len as u64,
        mode: 0,
    };
    // SAFETY: the argument is the struct the request names.
    if unsafe { libc::ioctl(fds()?.uffd.as_raw_fd(), UFFDIO_WRITEPROTECT, &mut arg) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// The stretches of `[at, at + len)` not under a registration: never registered, replaced since
/// (`MAP_FIXED`, `mremap`), refused (the card driver's mappings), or not mapped at all.
pub fn unwatched(at: usize, len: usize) -> io::Result<Vec<(usize, usize)>> {
    let (at, end) = span(at, len)?;
    let mut gaps = Vec::new();
    let mut from = at;
    scan(at, end, 0, IS_WPALLOWED, 0, |start, stop| {
        if start > from {
            gaps.push((from, start));
        }
        from = from.max(stop);
    })?;
    if from < end {
        gaps.push((from, end));
    }
    Ok(gaps)
}

#[cfg(test)]
pub(crate) mod tests {
    pub(crate) fn serial() -> pengvin_probe::MutexGuard<'static, ()> {
        static SERIAL: pengvin_probe::Mutex<()> = pengvin_probe::Mutex::new(());
        SERIAL.lock().unwrap_or_else(|e| e.into_inner())
    }
}

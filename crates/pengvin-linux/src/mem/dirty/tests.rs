use std::ffi::c_void;
use std::os::fd::AsRawFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::kernel::tests::serial;
use super::*;
use crate::mem::{self, Owner, Place, Released};

const N: usize = 16;

struct Pages(usize);

impl Pages {
    fn new() -> Pages {
        let at = mem::reserve(Place::Anywhere, N * PAGE, 64 << 10, Owner::Title).unwrap();
        mem::commit(at, N * PAGE, Access::ReadWrite).unwrap();
        Pages(at)
    }

    fn watched(faults: Faults) -> Pages {
        let pages = Pages::new();
        watch(pages.0, faults).expect("userfaultfd with asynchronous write protection");
        pages
    }

    fn at(&self, page: usize) -> usize {
        self.0 + page * PAGE
    }

    fn write(&self, pages: &[usize], value: u8) {
        for &p in pages {
            // SAFETY: committed read-write pages of the test.
            unsafe { std::ptr::write_volatile((self.at(p) + 7) as *mut u8, value) };
        }
    }

    fn read(&self, page: usize) -> u8 {
        // SAFETY: committed readable pages of the test.
        unsafe { std::ptr::read_volatile((self.at(page) + 7) as *const u8) }
    }

    fn written(&self, reset: bool) -> Vec<usize> {
        let found = written(self.0, N * PAGE, reset, usize::MAX).unwrap();
        assert_eq!(found.stopped, self.0 + N * PAGE);
        found.pages.iter().map(|p| (p - self.0) / PAGE).collect()
    }

    fn driver_maps(&self, first: usize, n: usize) {
        let (at, len) = (self.at(first), n * PAGE);
        mem::commit(at, len, Access::ReadWrite).unwrap();
        self.driver_mapping(first, n);
        mem::transact(|table| {
            let Some((held, watch)) = table.watched(at) else {
                return;
            };
            for part in arm(at, at + len, watch, Access::ReadWrite) {
                table.watched_by(part, Method::Faults, &held);
            }
        });
    }

    fn driver_mapping(&self, first: usize, n: usize) {
        let flags = libc::MAP_DROPPABLE | libc::MAP_ANONYMOUS | libc::MAP_FIXED;
        let prot = libc::PROT_READ | libc::PROT_WRITE;
        // SAFETY: over our own committed pages, nothing refers into them.
        let got =
            unsafe { libc::mmap(self.at(first) as *mut c_void, n * PAGE, prot, flags, -1, 0) };
        assert_eq!(got as usize, self.at(first));
    }

    fn driver_drops(&self, first: usize, n: usize) {
        mem::decommit(self.at(first), n * PAGE).unwrap();
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        assert_eq!(mem::release(self.0), Ok(Released::Now));
    }
}

const EFAULT: Result<usize, Option<i32>> = Err(Some(libc::EFAULT));

fn kernel_write(at: usize, len: usize) -> Result<usize, Option<i32>> {
    let zero = std::fs::File::open("/dev/zero").unwrap();
    // SAFETY: `len` bytes into committed pages of the test, which nothing refers into.
    let n = unsafe { libc::read(zero.as_raw_fd(), at as *mut c_void, len) };
    usize::try_from(n).map_err(|_| std::io::Error::last_os_error().raw_os_error())
}

#[test]
#[ignore = "kernel: needs userfaultfd asynchronous write protection"]
fn anonymous_pages_are_the_kernel_s_and_are_watched_from_their_commit() {
    let _serial = serial();
    let pages = Pages::watched(Faults::NotAfforded);
    assert_eq!(method(pages.at(0)), Some(Method::Kernel));
    assert_eq!(
        pages.written(false),
        (0..N).collect::<Vec<_>>(),
        "committed pages read as written until a reset"
    );
    reset(pages.0, N * PAGE).unwrap();
    assert_eq!(pages.written(false), [0usize; 0]);
    pages.write(&[2, 9], 1);
    assert_eq!(pages.written(true), [2, 9]);
    assert_eq!(pages.written(false), [0usize; 0]);
    // A decommit and a commit put fresh pages there: registered in the commit's transaction, they
    // read as written, never as unwritten while unwatched.
    mem::decommit(pages.at(4), 2 * PAGE).unwrap();
    assert_eq!(
        pages.written(false),
        [0usize; 0],
        "decommitted pages listed"
    );
    mem::commit(pages.at(4), 2 * PAGE, Access::ReadWrite).unwrap();
    assert_eq!(pages.written(false), [4, 5]);
    reset(pages.0, N * PAGE).unwrap();
    pages.write(&[5], 2);
    assert_eq!(
        pages.written(false),
        [5],
        "a write to a page committed again"
    );
    reset(pages.0, N * PAGE).unwrap();
    mem::protect(pages.0, N * PAGE, Access::Read).unwrap();
    mem::protect(pages.0, N * PAGE, Access::ReadWrite).unwrap();
    assert_eq!(pages.written(false), [0usize; 0]);
    pages.write(&[0], 3);
    assert_eq!(pages.written(false), [0]);
    assert_eq!(
        written(pages.0, (N + 1) * PAGE, false, usize::MAX),
        Err(Refusal::NotWatched),
        "a range past the reservation's end"
    );
}

#[test]
#[ignore = "kernel: needs userfaultfd SIGBUS write protection"]
fn every_watch_reports_the_pages_written_since_the_reset() {
    let _serial = serial();
    let pages = Pages::watched(Faults::Every);
    assert_eq!(method(pages.at(0)), Some(Method::Kernel));
    assert_eq!(
        pages.written(false),
        (0..N).collect::<Vec<_>>(),
        "committed pages read as written until a reset"
    );
    reset(pages.0, N * PAGE).unwrap();
    assert!(
        !maybe_written(pages.0, N * PAGE),
        "pages read written after the reset"
    );

    pages.write(&[2, 5, 9], 1);
    assert_eq!(pages.written(true), [2, 5, 9]);
    assert!(
        !maybe_written(pages.0, N * PAGE),
        "pages read written after the listing reset"
    );

    pages.write(&[5], 2);
    assert!(maybe_written(pages.0, N * PAGE));
    assert_eq!(
        pages.written(true),
        [5],
        "a write after the reset was missed"
    );
    assert!(!maybe_written(pages.0, N * PAGE));

    reset(pages.0, N * PAGE).unwrap();
    assert_eq!(
        kernel_write(pages.at(3), 64),
        EFAULT,
        "the kernel wrote without write access"
    );
    let opened = open(pages.at(3), PAGE);
    assert_eq!((opened.given(), opened.refused()), (1, false));
    assert_eq!(kernel_write(pages.at(3), 64), Ok(64));
    drop(opened);
    assert_eq!(pages.written(true), [3], "an opened page is not listed");
}

#[test]
#[ignore = "kernel: needs userfaultfd asynchronous write protection and MAP_DROPPABLE"]
fn the_driver_s_pages_are_watched_through_the_fault_router() {
    let _serial = serial();
    let pages = Pages::watched(Faults::Afforded);
    pages.driver_maps(4, 4);
    assert_eq!(method(pages.at(3)), Some(Method::Kernel));
    assert_eq!(method(pages.at(4)), Some(Method::Faults));
    reset(pages.0, N * PAGE).unwrap();
    pages.driver_drops(6, 2);
    pages.driver_maps(6, 2);
    assert_eq!(pages.written(false), [6, 7], "the driver's fresh pages");
    reset(pages.0, N * PAGE).unwrap();
    assert_eq!(pages.written(false), [0usize; 0]);
    pages.write(&[1, 5], 4);
    assert_eq!(
        pages.read(5),
        4,
        "the write through the router did not land"
    );
    pages.write(&[5], 5);
    assert_eq!(pages.written(false), [1, 5]);
    assert_eq!(pages.written(true), [1, 5]);
    assert_eq!(pages.read(5), 5);
    pages.write(&[5], 6);
    assert_eq!(pages.written(false), [5], "a write after the second reset");
    pages.write(&[4, 6, 7], 7);
    let first = written(pages.0, N * PAGE, true, 2).unwrap();
    assert_eq!(first.pages, [pages.at(4), pages.at(5)]);
    assert_eq!(first.stopped, pages.at(6));
    assert_eq!(
        pages.written(false),
        [6, 7],
        "pages past the limit were lost or reset"
    );
    pages.driver_drops(4, 4);
    assert_eq!(pages.written(false), [0usize; 0]);
    assert_eq!(method(pages.at(4)), None);
}

fn word_at(base: usize, page: usize, k: usize) -> &'static AtomicU64 {
    // SAFETY: an aligned word of a committed page of the test, only ever used as an atomic.
    unsafe { AtomicU64::from_ptr((base + page * PAGE + 8 * k) as *mut u64) }
}

#[test]
#[ignore = "kernel: needs userfaultfd asynchronous write protection and MAP_DROPPABLE"]
fn writers_racing_resets_on_the_driver_s_pages_lose_no_write() {
    let _serial = serial();
    let pages = Pages::watched(Faults::Afforded);
    pages.driver_maps(0, N);
    let base = pages.0;
    let stop = Arc::new(AtomicBool::new(false));
    let next = Arc::new(AtomicU64::new(1));
    let writers: Vec<_> = (0..4u64)
        .map(|k| {
            let (stop, next) = (stop.clone(), next.clone());
            std::thread::spawn(move || {
                let mut x = k.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
                while !stop.load(Ordering::Relaxed) {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let page = (x % N as u64) as usize;
                    let value = next.fetch_add(1, Ordering::Relaxed);
                    word_at(base, page, k as usize).store(value, Ordering::Relaxed);
                }
            })
        })
        .collect();
    let snapshot = || -> Vec<[u64; 4]> {
        (0..N)
            .map(|p| std::array::from_fn(|k| word_at(base, p, k).load(Ordering::Relaxed)))
            .collect()
    };
    let mut listings: Vec<Vec<usize>> = Vec::new();
    let mut snapshots = vec![snapshot()];
    reset(base, N * PAGE).unwrap();
    let mut changed = 0;
    let until = std::time::Instant::now() + std::time::Duration::from_secs(4);
    let mut stored = next.load(Ordering::Relaxed);
    while (listings.len() < 200 || changed < 200) && std::time::Instant::now() < until {
        while next.load(Ordering::Relaxed) == stored && std::time::Instant::now() < until {
            std::thread::yield_now();
        }
        stored = next.load(Ordering::Relaxed);
        let found = written(base, N * PAGE, true, usize::MAX).unwrap();
        listings.push(found.pages.iter().map(|p| (p - base) / PAGE).collect());
        let now = snapshot();
        let last = snapshots.last().unwrap();
        changed += (0..N).filter(|&p| now[p] != last[p]).count();
        snapshots.push(now);
    }
    stop.store(true, Ordering::Relaxed);
    for w in writers {
        w.join().unwrap();
    }
    listings.push(pages.written(true));
    let mut changes = 0;
    for k in 1..snapshots.len() - 1 {
        for page in 0..N {
            if snapshots[k][page] == snapshots[k + 1][page] {
                continue;
            }
            changes += 1;
            let seen = listings[k].contains(&page) || listings[k + 1].contains(&page);
            assert!(
                seen,
                "page {page} changed between snapshots {k} and {} and no listing has it",
                k + 1
            );
        }
    }
    assert!(
        changes >= 100,
        "the writers hardly wrote: the race was not run"
    );
    pages.driver_drops(0, N);
}

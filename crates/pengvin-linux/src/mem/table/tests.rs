use super::*;
use crate::mem::write_probe::write_faults;
use std::os::fd::IntoRawFd;

const K: usize = 64 << 10;

pub(crate) fn serial() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn kernel_prot_if_mapped(at: usize) -> Option<String> {
    let text = std::fs::read_to_string("/proc/self/maps").unwrap();
    text.lines()
        .filter_map(crate::crash::parse_maps_line)
        .find(|m| (m.start..m.end).contains(&at))
        .map(|m| String::from_utf8(m.perms.into()).unwrap())
}

pub(in crate::mem) fn kernel_prot(at: usize) -> String {
    kernel_prot_if_mapped(at).unwrap_or_else(|| panic!("{at:#x} is not mapped"))
}

fn kernel_vma(at: usize) -> (usize, usize) {
    mapped()
        .unwrap()
        .into_iter()
        .find(|&(start, end)| (start..end).contains(&at))
        .unwrap_or_else(|| panic!("{at:#x} is not mapped"))
}

fn taken(at: usize) -> bool {
    let got = hold_at(at, PAGE, libc::MAP_FIXED_NOREPLACE);
    if got != 0 {
        munmap(got, PAGE);
        assert_eq!(got, at, "the kernel took MAP_FIXED_NOREPLACE as a hint");
        return false;
    }
    std::io::Error::last_os_error().raw_os_error() == Some(libc::EEXIST)
}

fn quiet_range(slot: usize, len: usize) -> usize {
    let at = (1usize << 44) + slot * (1 << 36);
    assert_eq!(
        hold_at(at, len, libc::MAP_FIXED_NOREPLACE),
        at,
        "{at:#x} is not free"
    );
    munmap(at, len);
    at
}

fn a_store(bytes: usize, grain: usize, whole: bool) -> Store {
    let fd = memfd(c"store-test", 0, bytes).unwrap().into_raw_fd();
    store(Pages {
        kind: Kind::Ram,
        fd,
        ours: true,
        bytes,
        grain,
        offsets: (0..bytes.div_ceil(grain))
            .map(|page| Some((page * grain) as u64))
            .collect(),
        whole,
        window: true,
        homed: false,
    })
    .unwrap()
}

fn anywhere(len: usize) -> usize {
    reserve(Place::Anywhere, len, K, Owner::Title).unwrap()
}

fn released(base: usize) {
    assert_eq!(release(base), Ok(Released::Now));
}

fn seen(at: usize) -> (usize, Range<usize>, State, Access) {
    let info = query(at).unwrap();
    (
        info.reservation.range.start,
        info.run,
        info.state,
        info.access,
    )
}

#[test]
fn a_reservation_is_aligned_reserved_and_inaccessible() {
    let _serial = serial();
    let base = anywhere(3 * K);
    assert!(base.is_multiple_of(K));
    let info = query(base + 5).unwrap();
    assert_eq!(
        info,
        Info {
            reservation: Reservation {
                range: base..base + 3 * K,
                owner: Owner::Title,
                shell: 0,
            },
            run: base..base + 3 * K,
            state: State::Reserved,
            access: Access::None,
            source: Source::Nothing,
            method: Method::Kernel,
        }
    );
    assert_eq!(kernel_prot(base), "---p");
    assert!(write_faults(base));
    assert!(query(base + 3 * K).is_none_or(|i| i.reservation.range.start != base));
    released(base);
    assert!(query(base).is_none());
    assert_eq!(
        reserve(Place::Anywhere, K - 5, K, Owner::Title),
        Err(Refused::Asked)
    );
    assert_eq!(
        reserve(Place::Anywhere, K, 3 * PAGE, Owner::Title),
        Err(Refused::Asked)
    );
}

#[test]
fn commit_anywhere_inside_needs_no_split_and_reports_runs() {
    let _serial = serial();
    let base = anywhere(4 * K);
    commit(base + 3 * PAGE, 5 * PAGE, Access::ReadWrite).unwrap();
    commit(base + 12 * PAGE, 2 * PAGE, Access::ReadWrite).unwrap();
    assert_eq!(query(base).unwrap().run, base..base + 3 * PAGE);
    let gap = query(base + 8 * PAGE).unwrap();
    assert_eq!(
        (gap.state, gap.run),
        (State::Reserved, base + 8 * PAGE..base + 12 * PAGE)
    );
    commit(base + 8 * PAGE, 4 * PAGE, Access::ReadWrite).unwrap();
    assert_eq!(
        seen(base + 3 * PAGE + 100),
        (
            base,
            base + 3 * PAGE..base + 14 * PAGE,
            State::Committed,
            Access::ReadWrite
        )
    );
    // SAFETY: `base + 3..14 * PAGE` was committed read-write just above; this is page 13.
    unsafe { std::ptr::write_volatile((base + 13 * PAGE + 9) as *mut u8, 7) };
    assert!(write_faults(base + 14 * PAGE));
    released(base);
}

#[test]
fn recommitted_pages_are_zero_and_committed_ones_keep_contents() {
    let _serial = serial();
    let base = anywhere(K);
    let byte = (base + PAGE + 1) as *mut u8;
    commit(base, 4 * PAGE, Access::ReadWrite).unwrap();
    // SAFETY: `byte` is in the four pages committed read-write just above.
    unsafe { byte.write_volatile(42) };
    commit(base, 4 * PAGE, Access::ReadWrite).unwrap();
    // SAFETY: `byte` is still committed read-write, recommitted just above.
    assert_eq!(unsafe { byte.read_volatile() }, 42);
    decommit(base, 4 * PAGE).unwrap();
    assert_eq!(query(base).unwrap().state, State::Reserved);
    assert!(write_faults(base + PAGE));
    commit(base, 4 * PAGE, Access::ReadWrite).unwrap();
    // SAFETY: `byte` is committed read-write again just above.
    assert_eq!(unsafe { byte.read_volatile() }, 0);
    released(base);
}

#[test]
fn protection_holds_and_protect_says_what_it_was() {
    let _serial = serial();
    let base = reserve(Place::Anywhere, K, K, Owner::Image).unwrap();
    commit(base, 2 * PAGE, Access::Read).unwrap();
    assert!(write_faults(base));
    assert_eq!(protect(base, 2 * PAGE, Access::ReadWrite), Ok(Access::Read));
    assert!(!write_faults(base));
    assert_eq!(query(base).unwrap().access, Access::ReadWrite);
    assert_eq!(
        protect(base, 3 * PAGE, Access::Read),
        Err(Refused::NotCommitted)
    );
    let after = query(base).unwrap();
    assert_eq!(
        (after.access, after.run),
        (Access::ReadWrite, base..base + 2 * PAGE)
    );
    assert_eq!(protect(base, PAGE, Access::ReadExecute), Ok(Access::ReadWrite));
    assert_eq!(kernel_prot(base), "r-xp");
    assert!(write_faults(base));
    assert!(!write_faults(base + PAGE));
    released(base);
}

#[test]
fn a_store_s_pages_take_protection_and_commit_reprotects() {
    let _serial = serial();
    for whole in [false, true] {
        let base = anywhere(K);
        let pages = a_store(32 * PAGE, 16 * PAGE, whole);
        let window = window(pages).unwrap();
        let from = 14 * PAGE;
        map(base, 4 * PAGE, pages, from as u64, Access::ReadWrite).unwrap();
        let byte = (base + PAGE + 1) as *mut u8;
        // SAFETY: `byte` is in the four pages just mapped read-write from the store.
        unsafe { byte.write_volatile(42) };
        let across = (base + 3 * PAGE + 7) as *mut u8;
        // SAFETY: `across` is in page 3 of the same four mapped read-write pages.
        unsafe { across.write_volatile(43) };
        // SAFETY: `offset` < 32 pages, all of which the store's window maps readable.
        let through = |offset: usize| unsafe { ((window + offset) as *const u8).read_volatile() };
        assert_eq!(
            (through(from + PAGE + 1), through(from + 3 * PAGE + 7)),
            (42, 43)
        );
        assert_eq!(protect(base, 4 * PAGE, Access::Read), Ok(Access::ReadWrite));
        assert_eq!(kernel_prot(base), "r--s");
        assert!(write_faults(base + PAGE));
        assert_eq!(query(base).unwrap().access, Access::Read);
        commit(base, 4 * PAGE, Access::ReadWrite).unwrap();
        assert_eq!(kernel_prot(base), "rw-s");
        assert!(!write_faults(base + PAGE));
        // SAFETY: `byte` is in pages committed read-write just above.
        assert_eq!(unsafe { byte.read_volatile() }, 42);
        let info = query(base).unwrap();
        let source = Source::Store {
            store: pages,
            offset: from as u64,
        };
        assert_eq!(
            (info.source, info.access, info.run),
            (source, Access::ReadWrite, base..base + 4 * PAGE)
        );
        assert_eq!(decommit(base, PAGE), Err(Refused::Stores));
        assert_eq!(kernel_prot(base), "rw-s");
        assert_eq!(protect(base, 4 * PAGE, Access::None), Ok(Access::ReadWrite));
        assert_eq!(kernel_prot(base), "---p");
        assert!(write_faults(base));
        assert_eq!(query(base).unwrap().source, source);
        assert_eq!(protect(base, 4 * PAGE, Access::ReadWrite), Ok(Access::None));
        assert!(!write_faults(base));
        assert_eq!(
            // SAFETY: both bytes are in pages made read-write again just above.
            unsafe { (byte.read_volatile(), across.read_volatile()) },
            (42, 43)
        );
        commit(base + 2 * PAGE, 4 * PAGE, Access::ReadWrite).unwrap();
        assert_eq!(kernel_prot(base + 3 * PAGE), "rw-s");
        assert_eq!(kernel_prot(base + 4 * PAGE), "rw-p");
        // SAFETY: `byte` is in page 1, still mapped read-write.
        assert_eq!(unsafe { byte.read_volatile() }, 42);
        assert_eq!(query(base).unwrap().run, base..base + 4 * PAGE);
        let ours = query(base + 4 * PAGE).unwrap();
        assert_eq!(
            (ours.source, ours.run),
            (Source::Anonymous, base + 4 * PAGE..base + 6 * PAGE)
        );
        assert_eq!(decommit(base + 3 * PAGE, 2 * PAGE), Err(Refused::Stores));
        decommit(base + 4 * PAGE, 2 * PAGE).unwrap();
        assert_eq!(
            protect(base + 3 * PAGE, 2 * PAGE, Access::Read),
            Err(Refused::NotCommitted)
        );
        assert_eq!(release(base), Err(Refused::Stores));
        assert_eq!(page_gone(pages, 0), Err(Refused::Stores));
        map(base, 2 * PAGE, pages, 0, Access::None).unwrap();
        assert_eq!(kernel_prot(base), "---p");
        assert_eq!(kernel_prot(base + 2 * PAGE), "rw-s");
        assert_eq!(query(base).unwrap().run, base..base + 2 * PAGE);
        unmap(base, 4 * PAGE).unwrap();
        assert_eq!(kernel_prot(base + 2 * PAGE), "---p");
        page_gone(pages, 0).unwrap();
        assert_eq!(
            map(base, PAGE, pages, 0, Access::ReadWrite),
            Err(Refused::Gone)
        );
        page_back(pages, 0, 0).unwrap();
        map(base, PAGE, pages, from as u64 + PAGE as u64, Access::Read).unwrap();
        // SAFETY: `base` was just mapped readable from the store.
        assert_eq!(unsafe { ((base + 1) as *const u8).read_volatile() }, 42);
        unmap(base, PAGE).unwrap();
        close(pages).unwrap();
        released(base);
        assert!(!taken(base));
    }
}

#[test]
fn a_hold_keeps_the_kernel_out() {
    let _serial = serial();
    let len = 64 * K;
    let lo = quiet_range(1, len);
    let hi = lo + len;
    assert_eq!(hold(lo..hi), Ok(()));
    let (start, end) = kernel_vma(lo);
    assert!(start <= lo && end >= hi, "{start:#x}-{end:#x}");
    let hint = lo + K;
    let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
    // SAFETY: an anonymous mapping without MAP_FIXED: `hint` is only a hint, nothing is replaced.
    let got = unsafe { libc::mmap(hint as *mut c_void, PAGE, libc::PROT_READ, flags, -1, 0) };
    assert_ne!(got, libc::MAP_FAILED);
    let got = got as usize;
    munmap(got, PAGE);
    assert!(!(lo..hi).contains(&got), "{got:#x}");
    let elsewhere = anywhere(K);
    assert!(elsewhere + K <= lo || elsewhere >= hi);
    released(elsewhere);
    assert!(query(lo).is_none());
    assert_eq!(hold(lo..hi), Ok(()));
    assert!(hold(lo..hi + K).is_err());
    assert!(hold(hi + K..hi + K + 5).is_err());
    assert_eq!(holds().iter().filter(|held| **held == (lo..hi)).count(), 1);
}

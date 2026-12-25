use super::*;
use std::cell::RefCell;
use std::collections::BTreeSet;

const BASE: usize = 0x10_0000_0000;

#[derive(Default)]
struct Log {
    committed: BTreeSet<usize>,
    /// The kind each committed page was committed for.
    kinds: std::collections::BTreeMap<usize, Kind>,
    refuse_commit: bool,
    /// Pages the host refuses for good ([`Host::refuses`]), and a commit over one.
    cannot: BTreeSet<usize>,
    /// Pages a commit over which is refused and leaves them refused for good.
    stick: BTreeSet<usize>,
    refuse_decommit: bool,
    written: Vec<(usize, usize)>,
    released: Vec<(usize, usize)>,
    unmapped: Vec<(usize, usize)>,
}

struct Fake(RefCell<Log>);

impl Fake {
    fn new() -> Fake {
        Fake(RefCell::new(Log::default()))
    }
}

impl Host for Fake {
    fn commit(&mut self, at: usize, len: usize, kind: Kind) -> bool {
        let mut log = self.0.borrow_mut();
        let stuck: Vec<usize> = log.stick.range(at..at + len).copied().collect();
        if !stuck.is_empty() {
            log.cannot.extend(stuck);
            return false;
        }
        if log.refuse_commit || log.cannot.range(at..at + len).next().is_some() {
            return false;
        }
        for p in (at..at + len).step_by(PAGE) {
            assert!(log.committed.insert(p), "page {p:#x} committed twice");
            log.kinds.insert(p, kind);
        }
        true
    }
    fn decommit(&mut self, at: usize, len: usize) -> bool {
        let mut log = self.0.borrow_mut();
        if log.refuse_decommit {
            return false;
        }
        for p in (at..at + len).step_by(PAGE) {
            assert!(
                log.committed.remove(&p),
                "page {p:#x} decommitted but not committed"
            );
            log.kinds.remove(&p);
        }
        true
    }
    fn written(&self, at: usize, len: usize) -> bool {
        self.0
            .borrow()
            .written
            .iter()
            .any(|&(a, l)| at < a + l && a < at + len)
    }
    fn refuses(&self, at: usize, len: usize) -> bool {
        self.0.borrow().cannot.range(at..at + len).next().is_some()
    }
    fn released(&mut self, at: usize, len: usize) {
        self.0.borrow_mut().released.push((at, len));
    }
    fn unmapped(&mut self, at: usize, len: usize) {
        self.0.borrow_mut().unmapped.push((at, len));
    }
}

#[derive(Default)]
struct Title {
    used: u64,
    budget: u64,
    starved: bool,
    peak: u64,
}

impl Counters for Title {
    fn used(&self) -> u64 {
        self.used
    }
    fn set_used(&mut self, used: u64) {
        self.used = used;
    }
    fn budget(&self) -> u64 {
        self.budget
    }
    fn starve(&mut self) {
        self.starved = true;
    }
    fn peak(&mut self) {
        self.peak = self.peak.max(self.used);
    }
}

fn pager(pages: usize) -> Pager<Fake> {
    Pager::new(Fake::new(), BASE, pages * PAGE)
}

fn title(budget_pages: u64) -> Title {
    Title {
        budget: budget_pages * PAGE as u64,
        ..Title::default()
    }
}

fn committed(p: &Pager<Fake>) -> usize {
    p.host().0.borrow().committed.len()
}

fn one(virtuals: &[u64], physicals: &[u64]) -> Vec<Chunk> {
    virtuals
        .iter()
        .map(|&size| Chunk::new(size, None))
        .chain(
            physicals
                .iter()
                .map(|&size| Chunk::new(size, Some(Kind::Gpu))),
        )
        .collect()
}

#[test]
fn a_block_is_a_power_of_two_of_pages_aligned_to_its_size_and_commits_its_chunks_pages() {
    let mut p = pager(64);
    let mut t = title(64);
    // 100,000 bytes round to two pages (128 KiB); 300,000 to five, in a block of eight.
    let at = p
        .alloc_map(&mut t, &one(&[100_000, 300_000], &[]))
        .expect("room");
    assert_eq!(at[0], BASE);
    assert_eq!(
        (at[1] - BASE) % (8 * PAGE),
        0,
        "a block of eight pages is aligned to eight"
    );
    assert_eq!(
        committed(&p),
        2 + 5,
        "only the chunk's own pages are committed"
    );
    assert_eq!(t.used, 7 * PAGE as u64);
    assert_eq!(t.peak, t.used);
    assert_eq!(p.counted(), t.used);
}

#[test]
fn a_blocks_tail_past_its_chunk_is_free_at_once_and_joins_again_when_it_goes() {
    let mut p = pager(16);
    let mut t = title(16);
    // Five pages in a block of eight at 0: pages 5 to 7 are free at once.
    let five = p.alloc_map(&mut t, &one(&[5 * PAGE as u64], &[])).unwrap()[0];
    assert_eq!(five, BASE);
    assert_eq!(p.free_bytes(), 11 * PAGE as u64);
    // Two pages take the tail's aligned pair, one page its first page.
    let two = p.alloc_map(&mut t, &one(&[2 * PAGE as u64], &[])).unwrap()[0];
    assert_eq!(two, BASE + 6 * PAGE);
    let one_page = p.alloc_map(&mut t, &one(&[PAGE as u64], &[])).unwrap()[0];
    assert_eq!(one_page, BASE + 5 * PAGE);
    for (at, pages) in [(five, 5), (two, 2), (one_page, 1)] {
        p.free_chunk(&mut t, at, Chunk::new((pages * PAGE) as u64, None), 0);
    }
    assert_eq!(p.free_bytes(), 16 * PAGE as u64);
    assert_eq!(committed(&p), 0);
    assert_eq!(p.breaches().0, 0);
    // Everything joined: the whole arena is one block again.
    assert!(
        p.alloc_map(&mut t, &one(&[16 * PAGE as u64], &[]))
            .is_some()
    );
}

#[test]
fn small_chunks_share_a_page_by_first_fit_and_the_cpu_and_the_gpu_never_share_one() {
    let mut p = pager(8);
    let mut t = title(8);
    // Three slots, then five: the same CPU page, back to back.
    let cpu = p
        .alloc_map(&mut t, &one(&[3 * SLOT as u64, 5 * SLOT as u64], &[]))
        .unwrap();
    assert_eq!(cpu, vec![BASE, BASE + 3 * SLOT]);
    // A GPU chunk takes a page of its own, though the CPU page has room: the arena's last.
    let gpu = p.alloc_map(&mut t, &one(&[], &[SLOT as u64])).unwrap();
    assert_eq!(gpu[0], BASE + 7 * PAGE);
    assert_eq!(t.used, 2 * PAGE as u64, "a small page counts 64 KiB");
    // A chunk of no bytes takes a slot, so its address is its own.
    let zero = p.alloc_map(&mut t, &one(&[0, 0], &[])).unwrap();
    assert_eq!(zero, vec![BASE + 8 * SLOT, BASE + 9 * SLOT]);
}

#[test]
fn a_small_page_emptied_goes_back_and_takes_its_64k_from_the_title() {
    let mut p = pager(4);
    let mut t = title(4);
    let at = p
        .alloc_map(&mut t, &one(&[], &[2 * SLOT as u64, 4 * SLOT as u64]))
        .unwrap();
    assert_eq!(committed(&p), 1);
    p.free_chunk(
        &mut t,
        at[0],
        Chunk::new(2 * SLOT as u64, Some(Kind::Gpu)),
        0,
    );
    assert_eq!(t.used, PAGE as u64, "the page still holds four slots");
    p.free_chunk(
        &mut t,
        at[1],
        Chunk::new(4 * SLOT as u64, Some(Kind::Gpu)),
        0,
    );
    assert_eq!(t.used, 0);
    assert_eq!(committed(&p), 0);
    // A GPU small page is the arena's last.
    assert_eq!(p.host().0.borrow().unmapped, vec![(BASE + 3 * PAGE, PAGE)]);
    assert_eq!(p.tally().small_emptied, 1);
}

#[test]
fn a_map_over_the_budget_is_refused_whole_and_the_title_is_told() {
    let mut p = pager(16);
    let mut t = title(3);
    assert!(
        p.alloc_map(&mut t, &one(&[PAGE as u64], &[3 * PAGE as u64]))
            .is_none()
    );
    assert!(t.starved);
    assert_eq!(t.used, 0);
    assert_eq!(committed(&p), 0);
    let tally = p.tally();
    assert_eq!(tally.refused_budget, 1);
    assert_eq!(tally.refused_budget_bytes, 4 * PAGE as u64);
    // One that fits is served.
    assert!(
        p.alloc_map(&mut t, &one(&[PAGE as u64], &[2 * PAGE as u64]))
            .is_some()
    );
}

#[test]
fn a_map_the_arena_cannot_hold_gives_back_what_it_took() {
    let mut p = pager(4);
    let mut t = title(100);
    // Two pages fit, a block of four after them does not.
    let r = p.alloc_map(
        &mut t,
        &one(&[PAGE as u64, SLOT as u64], &[4 * PAGE as u64]),
    );
    assert!(r.is_none());
    assert_eq!(committed(&p), 0);
    assert_eq!(
        t.used, 0,
        "the title's count keeps nothing of a refused map"
    );
    assert_eq!(p.counted(), 0);
    assert_eq!(p.free_bytes(), 4 * PAGE as u64);
    let tally = p.tally();
    assert_eq!((tally.refused_maps, tally.refused_room), (1, 1));
    assert_eq!(p.breaches().0, 0);
}

#[test]
fn a_block_a_read_still_writes_rests_until_the_read_is_done() {
    let mut p = pager(1);
    let mut t = title(1);
    let at = p.alloc_map(&mut t, &one(&[], &[PAGE as u64])).unwrap()[0];
    p.host().0.borrow_mut().written.push((at, 4096));
    p.free_chunk(&mut t, at, Chunk::new(PAGE as u64, Some(Kind::Gpu)), 0);
    // The title's count leaves at the release; the page stays committed and out of reach.
    assert_eq!(t.used, 0);
    assert_eq!(p.resting(), 1);
    assert_eq!(committed(&p), 1);
    assert!(p.alloc_map(&mut t, &one(&[], &[PAGE as u64])).is_none());
    assert_eq!(p.tally().refused_room, 1);
    // The read finishes: the next hand-out settles the block and takes the page.
    p.host().0.borrow_mut().written.clear();
    assert_eq!(
        p.alloc_map(&mut t, &one(&[], &[PAGE as u64])).unwrap()[0],
        at
    );
    assert_eq!(p.resting(), 0);
    assert_eq!(committed(&p), 1);
}

#[test]
fn a_map_with_a_page_count_keeps_its_first_slots_of_the_last_virtual_chunk() {
    let mut p = pager(8);
    let mut t = title(8);
    // A virtual chunk of one page, of which the title keeps three slots.
    let at = p.alloc_map(&mut t, &one(&[PAGE as u64], &[])).unwrap()[0];
    p.free_chunk(&mut t, at, Chunk::new(PAGE as u64, None), 3);
    assert_eq!(p.breaches().0, 0, "{:?}", p.breaches());
    // The page is a small page now with three slots handed out and 64 KiB counted.
    assert_eq!(t.used, PAGE as u64);
    assert_eq!(p.tally().made_small, 1);
    let next = p.alloc_map(&mut t, &one(&[13 * SLOT as u64], &[])).unwrap()[0];
    assert_eq!(
        next,
        at + 3 * SLOT,
        "the freed slots are the next CPU slots"
    );
    // The three kept slots go back later as the small chunk they now are.
    p.free_chunk(&mut t, at, Chunk::new(3 * SLOT as u64, None), 0);
    p.free_chunk(&mut t, next, Chunk::new(13 * SLOT as u64, None), 0);
    assert_eq!(t.used, 0);
    assert_eq!(committed(&p), 0);
    assert_eq!(p.breaches().0, 0);
}

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use super::card::Ring;
use super::*;

use pengvin_linux::mem::dirty::Faults;

const P: u64 = PAGE;
const T: u64 = 0x1000_0000;
const CLOCK: VkSemaphore = 0xfeed;
const BIND: (VkSemaphore, u64) = (0xb1d, 4);
const LANES: [(VkSemaphore, u64); 2] = [(0x1a0e, 7), (0x1a10, 3)];

fn quiet() -> Result<Vec<(VkSemaphore, u64)>, VkResult> {
    Ok(Vec::new())
}

#[derive(Default)]
struct Ram {
    pools: BTreeMap<u64, Vec<u8>>,
    cpu: Vec<View>,
    cpu_generation: Option<(u64, u64)>,
    scans: Cell<usize>,
    card: Vec<View>,
    card_generation: u64,
    unknown_generation: bool,
    card_scans: Cell<usize>,
    fail_read: bool,
    fail_write: Option<u64>,
    direct: bool,
    holes: Option<bool>,
    mapped_reads: Cell<usize>,
    read_bytes: Cell<usize>,
    racing: Rc<Cell<Option<u8>>>,
    stored: RefCell<Vec<(u64, u64, Vec<u8>)>>,
    pieces: Vec<(u64, u64, u64)>,
}

fn shown(at: u64, len: u64, pool: u64, offset: u64) -> View {
    View {
        at,
        end: at + len,
        pool,
        delta: offset.wrapping_sub(at),
    }
}

fn clip(views: &[View], at: u64, end: u64) -> Vec<View> {
    let mut over: Vec<View> = views
        .iter()
        .filter(|view| view.at < end && view.end > at)
        .map(|&view| View {
            at: view.at.max(at),
            end: view.end.min(end),
            ..view
        })
        .collect();
    over.sort_unstable_by_key(|view| view.at);
    over
}

impl Ram {
    fn one(pages: u64, step: u64) -> Self {
        let mut ram = Self::default();
        let len = pages * P;
        ram.pools.insert(1, bytes(len, step));
        ram.cpu.push(shown(T, len, 1, 0));
        ram.card.push(shown(T, len, 1, 0));
        ram
    }

    fn card_mut(&mut self) -> &mut Vec<View> {
        self.card_generation += 1;
        &mut self.card
    }

    fn write(&mut self, pool: u64, offset: u64, bytes: &[u8]) {
        let pool = self.pools.get_mut(&pool).expect("the pool");
        pool[offset as usize..offset as usize + bytes.len()].copy_from_slice(bytes);
    }

    fn bytes(&self, pool: u64, offset: u64, len: u64) -> Vec<u8> {
        self.pools[&pool][offset as usize..(offset + len) as usize].to_vec()
    }
}

impl Title for Ram {
    fn card_generation(&self) -> Option<u64> {
        (!self.unknown_generation).then_some(self.card_generation)
    }

    fn cpu_generation(&self) -> Option<(u64, u64)> {
        self.cpu_generation
    }

    fn cpu(&self) -> Vec<View> {
        self.scans.set(self.scans.get() + 1);
        clip(&self.cpu, 0, u64::MAX)
    }

    fn card(&self, at: u64, end: u64) -> Vec<View> {
        if (at, end) == (0, u64::MAX) {
            self.card_scans.set(self.card_scans.get() + 1);
        }
        clip(&self.card, at, end)
    }

    fn read_changed(&self, pool: u64, offset: u64, out: &mut [u8]) -> Result<bool, VkResult> {
        self.mapped_reads.set(self.mapped_reads.get() + 1);
        self.read(pool, offset, out)
    }

    fn read(&self, pool: u64, offset: u64, out: &mut [u8]) -> Result<bool, VkResult> {
        self.read_bytes.set(self.read_bytes.get() + out.len());
        if self.fail_read {
            return Err(VK_ERROR_MEMORY_MAP_FAILED);
        }
        let Some(pool) = self.pools.get(&pool) else {
            return Ok(false);
        };
        let Some(bytes) = pool.get(offset as usize..offset as usize + out.len()) else {
            return Ok(false);
        };
        out.copy_from_slice(bytes);
        if let Some(value) = self.racing.get().filter(|_| offset == 0) {
            out[0] = value;
            self.racing.set(Some(value + 1));
        }
        Ok(true)
    }

    fn write_pool(&self, pool: u64, offset: u64, bytes: &[u8]) -> Result<bool, VkResult> {
        if self.fail_write == Some(offset) {
            return Err(-2);
        }
        let fits = self.pools.get(&pool).is_some_and(|p| offset as usize + bytes.len() <= p.len());
        if fits {
            self.stored.borrow_mut().push((pool, offset, bytes.to_vec()));
        }
        Ok(fits)
    }

    fn changed_page_run(
        &self,
        pool: u64,
        offset: u64,
        max_pages: usize,
    ) -> Result<PageRun, VkResult> {
        if !self.direct {
            return Ok(PageRun::Fallback);
        }
        let Some(buf) = self.pools.get(&pool) else {
            return Ok(PageRun::Missing);
        };
        let bytes = buf.get(offset as usize..).ok_or(VK_ERROR_MEMORY_MAP_FAILED)?;
        let pages = (bytes.len() / P as usize).min(max_pages);
        if pages == 0 {
            return Err(VK_ERROR_MEMORY_MAP_FAILED);
        }
        Ok(PageRun::Direct {
            ptr: bytes.as_ptr(),
            pages,
        })
    }

    fn sparse_run(&self, pool: u64, offset: u64, end: u64) -> Option<(bool, u64)> {
        match self.holes {
            None => return Some((false, end)),
            Some(false) => return None,
            Some(true) => {}
        }
        let bytes = self.pools.get(&pool)?;
        let zero = |at: u64| bytes[at as usize..(at + P) as usize].iter().all(|&b| b == 0);
        let hole = zero(offset);
        let mut next = offset + P;
        while next < end && zero(next) == hole {
            next += P;
        }
        Some((hole, next.min(end)))
    }

    fn piece_of(&self, page: u64) -> Option<(u64, u64)> {
        let (_, memory, delta) = self.piece_run(page)?;
        Some((memory, page.wrapping_add(delta)))
    }

    fn piece_run(&self, page: u64) -> Option<(u64, u64, u64)> {
        let &(at, end, mem) = self.pieces.iter().find(|&&(at, end, _)| (at..end).contains(&page))?;
        Some((end, mem, 0u64.wrapping_sub(at)))
    }
}

fn bytes(len: u64, step: u64) -> Vec<u8> {
    (0..len).map(|k| (k * step + (k >> 9)) as u8).collect()
}

#[derive(Clone, Default)]
struct Marks {
    dirty: Rc<RefCell<BTreeSet<u64>>>,
    blind: Rc<Cell<bool>>,
    calls: Rc<RefCell<Vec<(u64, u64)>>>,
    after_scan: Rc<RefCell<Option<Box<dyn FnOnce()>>>>,
}

impl Marks {
    fn wrote(&self, at: u64, len: u64) {
        self.dirty.borrow_mut().extend(pages(at, at + len));
    }

    fn blind(&self) {
        self.blind.set(true);
    }
}

impl Watch for Marks {
    fn written(&mut self, run: &mut WatchRun) -> Written {
        let Range { start: at, end } = run.range();
        self.calls.borrow_mut().push((at, end));
        if self.blind.get() {
            return Written::All;
        }
        let mut marks = self.dirty.borrow_mut();
        let found: Vec<u64> = marks.range(at..end).copied().collect();
        for page in &found {
            marks.remove(page);
        }
        if let Some(then) = self.after_scan.borrow_mut().take() {
            then();
        }
        Written::Pages(found)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Sent {
    regions: Vec<(u64, u64)>,
    waits: Vec<(VkSemaphore, u64)>,
    signal: u64,
}

#[derive(Default)]
struct Card {
    sent: Vec<Sent>,
    ring: Vec<u8>,
    direct_sends: usize,
    refuse: Option<VkResult>,
    interrupt: Option<(u64, Result<SendResult, VkResult>)>,
    room: Option<usize>,
    budget: usize,
    pages: BTreeMap<u64, Vec<u8>>,
}

impl Card {
    fn write(&mut self, mut at: u64, mut bytes: &[u8]) {
        while !bytes.is_empty() {
            let offset = (at % P) as usize;
            let page = self.pages.entry(at - at % P).or_insert_with(|| vec![0; P as usize]);
            let n = bytes.len().min(page.len() - offset);
            page[offset..offset + n].copy_from_slice(&bytes[..n]);
            at += n as u64;
            bytes = &bytes[n..];
        }
    }

    fn bytes(&self, at: u64, len: u64) -> Vec<u8> {
        let mut bytes = vec![0; len as usize];
        for (&base, page) in self.pages.range(at - at % P..at + len) {
            let start = at.max(base);
            let end = (at + len).min(base + P);
            bytes[(start - at) as usize..(end - at) as usize]
                .copy_from_slice(&page[(start - base) as usize..(end - base) as usize]);
        }
        bytes
    }
}

#[derive(Clone)]
struct Stub(Rc<RefCell<Card>>);

impl Copies for Stub {
    fn budget(&self) -> usize {
        self.0.borrow().budget
    }

    fn reserve_direct(
        &mut self,
        want: usize,
        min_len: usize,
    ) -> Result<Option<(u64, *mut u8, usize)>, VkResult> {
        let mut card = self.0.borrow_mut();
        let cap = want.min(card.ring.len());
        Ok((cap > 0 && cap >= min_len).then(|| (0, card.ring.as_mut_ptr(), cap)))
    }

    fn send_direct(
        &mut self,
        at: u64,
        len: u64,
        regions: &[Region],
        zeros: &[(u64, u64)],
        waits: &[(VkSemaphore, u64)],
        signal: u64,
    ) -> Result<SendResult, VkResult> {
        let ring = std::mem::take(&mut self.0.borrow_mut().ring);
        let result = self.send(&ring[at as usize..(at + len) as usize], regions, zeros, waits, signal);
        let mut card = self.0.borrow_mut();
        card.direct_sends += 1;
        card.ring = ring;
        result
    }

    fn send(
        &mut self,
        staged: &[u8],
        regions: &[Region],
        zeros: &[(u64, u64)],
        waits: &[(VkSemaphore, u64)],
        signal: u64,
    ) -> Result<SendResult, VkResult> {
        let mut card = self.0.borrow_mut();
        if let Some((at, result)) = card.interrupt
            && signal == at
        {
            card.interrupt = None;
            return result;
        }
        if let Some(result) = card.refuse {
            return Err(result);
        }
        if let Some(room) = &mut card.room {
            if *room == 0 {
                *room = 1;
                return Ok(SendResult::Wait(CLOCK, signal - 1));
            }
            *room -= 1;
        }
        for &(at, len) in zeros {
            card.write(at, &vec![0u8; len as usize]);
        }
        for region in regions {
            let from = region.from as usize;
            card.write(region.at, &staged[from..from + region.len as usize]);
        }
        let mut sent_regions: Vec<(u64, u64)> = regions
            .iter()
            .map(|region| (region.at, region.len))
            .chain(zeros.iter().copied())
            .collect();
        sent_regions.sort_unstable_by_key(|&(at, _)| at);
        let waits = waits.to_vec();
        card.sent.push(Sent {
            regions: sent_regions,
            waits,
            signal,
        });
        Ok(SendResult::Ok)
    }
}

struct Setup {
    feed: Feed<Stub, Marks>,
    card: Rc<RefCell<Card>>,
    marks: Marks,
    ram: RefCell<Ram>,
    lanes: RefCell<Result<Vec<(VkSemaphore, u64)>, VkResult>>,
    asked: Cell<u32>,
}

impl Setup {
    fn new(ram: Ram) -> Self {
        Self::with_budget(ram, 1 << 20)
    }

    fn with_budget(ram: Ram, budget: usize) -> Self {
        let card = Rc::new(RefCell::new(Card {
            budget,
            ..Card::default()
        }));
        let marks = Marks::default();
        Self {
            feed: Feed::new(Stub(card.clone()), marks.clone(), CLOCK),
            card,
            marks,
            ram: RefCell::new(ram),
            lanes: RefCell::new(Ok(Vec::new())),
            asked: Cell::new(0),
        }
    }

    fn given(pages: u64, step: u64) -> Self {
        Self::given_whole(Ram::one(pages, step), pages)
    }

    fn zeros(pages: u64) -> Self {
        Self::given_whole(unwritten(pages), pages)
    }

    fn given_whole(ram: Ram, pages: u64) -> Self {
        let setup = Self::new(ram);
        setup.flush(&[Change::Given(T, pages * P)]).unwrap();
        setup.sent();
        setup
    }

    fn flushed(&self) -> Result<Flushed, VkResult> {
        let held = |then: &mut dyn FnMut(&dyn Title)| then(&*self.ram.borrow());
        self.feed.flush(&|| (vec![], None), &quiet, &held)
    }

    fn flush(&self, changes: &[Change]) -> Result<Option<(VkSemaphore, u64)>, VkResult> {
        let held = |then: &mut dyn FnMut(&dyn Title)| then(&*self.ram.borrow());
        let lanes = || {
            self.asked.set(self.asked.get() + 1);
            self.lanes.borrow().clone()
        };
        match self
            .feed
            .flush(&|| (changes.to_vec(), Some(BIND)), &lanes, &held)?
        {
            Flushed::Ready(point) => Ok(point),
            Flushed::Wait(_, _) => panic!("unexpected ring-full wait in Setup::flush"),
        }
    }

    fn cpu_writes(&self, at: u64, bytes: &[u8]) {
        self.ram.borrow_mut().write(1, at - T, bytes);
        self.marks.wrote(at, bytes.len() as u64);
    }

    fn card_wrote(&self, at: u64, bytes: &[u8]) -> Result<u64, VkResult> {
        let held = |then: &mut dyn FnMut(&dyn Title)| then(&*self.ram.borrow());
        let stored = self.feed.card_wrote(at, bytes, &held);
        self.store();
        stored
    }

    fn store(&self) {
        let mut ram = self.ram.borrow_mut();
        let writes = std::mem::take(&mut *ram.stored.borrow_mut());
        for (pool, offset, bytes) in writes {
            ram.write(pool, offset, &bytes);
        }
    }

    fn sent(&self) -> Vec<Sent> {
        std::mem::take(&mut self.card.borrow_mut().sent)
    }

    fn regions(&self) -> Vec<(u64, u64)> {
        self.sent().into_iter().flat_map(|s| s.regions).collect()
    }

    fn on_card(&self, at: u64, len: u64) -> Vec<u8> {
        self.card.borrow().bytes(at, len)
    }

    fn in_ram(&self, at: u64, len: u64) -> Vec<u8> {
        self.ram.borrow().bytes(1, at - T, len)
    }
}

#[test]
fn the_feed_reuses_merged_watch_runs_until_cpu_views_change() {
    let views = [
        shown(T, P, 1, 0),
        shown(T + P, 2 * P, 2, 0),
        shown(T + 5 * P, P, 1, P),
    ];
    let mut ram = Ram { cpu: views.to_vec(), cpu_generation: Some((1, 0)), ..Ram::default() };
    let mut pages = Pages::default();
    let mut marks = Marks::default();
    pages.written(&ram, &mut marks);
    marks.calls.borrow_mut().clear();
    pages.written(&ram, &mut marks);
    assert_eq!(ram.scans.get(), 1);
    assert_eq!(*marks.calls.borrow(), [(T, T + 3 * P), (T + 5 * P, T + 6 * P)]);

    ram.cpu.remove(1);
    ram.cpu_generation = Some((1, 1));
    marks.calls.borrow_mut().clear();
    pages.written(&ram, &mut marks);
    assert_eq!(*marks.calls.borrow(), [(T, T + P), (T + 5 * P, T + 6 * P)]);
}

#[test]
fn a_page_given_to_the_card_is_sent_whole_once_behind_the_bind() {
    let setup = Setup::new(Ram::one(4, 3));
    assert_eq!(
        setup.flush(&[Change::Given(T, 4 * P)]),
        Ok(Some((CLOCK, 1)))
    );
    assert_eq!(
        setup.sent(),
        [Sent {
            regions: vec![(T, 4 * P)],
            waits: vec![BIND],
            signal: 1
        }],
        "four pages, one region, behind the arena's last bind"
    );
    assert_eq!(setup.on_card(T, 4 * P), setup.in_ram(T, 4 * P));
    assert_eq!(setup.flush(&[]), Ok(Some((CLOCK, 1))));
    assert!(setup.sent().is_empty());
    let (shadows, owed, counts) = setup.feed.counts();
    assert_eq!((shadows, owed, counts.whole, counts.copies), (4, 0, 4, 1));
}

#[test]
fn the_cpu_s_writes_go_as_the_words_it_changed_and_the_card_matches_ram() {
    let setup = Setup::given(4, 3);
    setup.cpu_writes(T + P + 100, &[1, 2, 3]);
    setup.cpu_writes(T + 3 * P + 4000, &[9; 96]);
    assert_eq!(setup.flush(&[]), Ok(Some((CLOCK, 2))));
    assert_eq!(
        setup.sent(),
        [Sent {
            regions: vec![(T + P + 100, 4), (T + 3 * P + 4000, 96)],
            waits: vec![BIND, (CLOCK, 1)],
            signal: 2
        }]
    );
    assert_eq!(setup.on_card(T, 4 * P), setup.in_ram(T, 4 * P));
    assert_eq!(setup.feed.counts().2.compared, 2);
}

#[test]
fn where_the_card_and_the_cpu_write_one_page_each_keeps_its_own_bytes() {
    let setup = Setup::given(1, 3);
    setup.card.borrow_mut().write(T, &[0xcc; 64]);
    setup.cpu_writes(T + 32, &[0xee; 64]);
    setup.cpu_writes(T + 1000, &[0x22; 4]);
    setup.flush(&[]).unwrap();
    assert_eq!(setup.sent()[0].regions, [(T + 32, 64), (T + 1000, 4)]);
    assert_eq!(
        setup.on_card(T, 32),
        [0xcc; 32],
        "the card's bytes the CPU did not change"
    );
    assert_eq!(
        setup.on_card(T + 32, 64),
        [0xee; 64],
        "the CPU's bytes, written after"
    );
    assert_eq!(setup.on_card(T + 96, 904), setup.in_ram(T + 96, 904));
    assert_eq!(setup.on_card(T + 1000, 4), [0x22; 4]);
}

#[test]
fn a_write_matching_the_shadow_keeps_card_bytes_except_where_announced() {
    let setup = Setup::zeros(1);
    setup.card.borrow_mut().write(T + 8, &[0xcc; 4]);
    setup.cpu_writes(T + 8, &[0; 4]);
    setup.flush(&[]).unwrap();
    assert!(setup.sent().is_empty());
    assert_eq!(setup.on_card(T + 8, 4), [0xcc; 4]);

    setup.cpu_writes(T + 9, &[0; 2]);
    setup.flush(&[Change::Announced { at: T + 9, end: T + 11 }]).unwrap();
    assert_eq!(setup.on_card(T + 8, 4), [0xcc, 0, 0, 0xcc]);
    assert_eq!(setup.sent()[0].regions, [(T + 9, 2)]);

    for announced in [true, false] {
        setup.card.borrow_mut().write(T + 8, &[0xcc; 4]);
        setup.ram.borrow().mapped_reads.set(0);
        if announced {
            setup.flush(&[Change::Announced { at: T, end: T + P }]).unwrap();
        } else {
            setup.feed.wrote_pool(1, 0, P);
            setup.flush(&[]).unwrap();
        }
        assert_eq!(setup.ram.borrow().mapped_reads.get(), 1, "announced={announced}");
        assert_eq!(setup.on_card(T + 8, 4), [0; 4], "announced={announced}");
        assert_eq!(setup.sent()[0].regions, [(T, P)], "announced={announced}");
    }
}

#[test]
fn a_value_the_card_wrote_is_stored_in_ram_and_never_sent_back_over_a_newer_one() {
    let setup = Setup::new(Ram::one(1, 3));
    setup.card_wrote(T, &[1]).unwrap();
    assert_eq!(setup.ram.borrow().card_scans.get(), 0);
    setup.flush(&[Change::Given(T, P)]).unwrap();
    setup.sent();
    setup.card.borrow_mut().write(T + 8, &[0x11; 4]);
    setup.card.borrow_mut().write(T + 8, &[0x22; 4]);
    assert_eq!(setup.card_wrote(T + 8, &[0x11; 4]), Ok(4));
    assert_eq!(setup.in_ram(T + 8, 4), [0x11; 4], "the CPU reads the card's value");
    setup.marks.wrote(T + 8, 4);
    setup.cpu_writes(T + 1000, &[0x33; 4]);
    setup.flush(&[]).unwrap();
    assert_eq!(setup.sent()[0].regions, [(T + 1000, 4)]);
    assert_eq!(setup.ram.borrow().card_scans.get(), 1);
    assert_eq!(setup.on_card(T + 8, 4), [0x22; 4], "the card's newer value stays");
    assert_eq!(setup.card_wrote(T + 2 * P, &[0x44; 4]), Ok(0), "no pool page under it");
}

#[test]
fn a_page_given_again_is_sent_whole_only_over_a_new_piece() {
    let fresh = Change::Fresh(T + P, P);
    let given = Change::Given(T + P, P);
    let cases = [
        ("a new piece", 1, P, &[fresh, given][..], &[(T + P, P)][..]),
        ("another pool's piece", 2, 0, &[fresh, given], &[(T + P, P)]),
        ("the same piece", 1, P, &[given], &[]),
    ];
    for (name, pool, offset, changes, sent) in cases {
        let setup = Setup::given(2, 3);
        setup.card.borrow_mut().write(T + P + 10, &[0xcc; 4]);
        {
            let mut ram = setup.ram.borrow_mut();
            ram.pools.insert(2, bytes(P, 7));
            *ram.card_mut() = vec![shown(T, P, 1, 0), shown(T + P, P, pool, offset)];
            ram.cpu = ram.card.clone();
        }
        setup.flush(changes).unwrap();
        assert_eq!(setup.regions(), sent, "{name}");
        let mut page = setup.ram.borrow().bytes(pool, offset, P);
        if sent.is_empty() {
            page[10..14].fill(0xcc);
        }
        assert_eq!(setup.on_card(T + P, P), page, "{name}");
    }
}

#[test]
fn a_page_written_through_one_view_is_sent_where_the_card_reads_it_through_another() {
    const U: u64 = 0x2000_0000;
    let mut ram = Ram::default();
    ram.pools.insert(1, bytes(4 * P, 3));
    ram.cpu.push(shown(T, 4 * P, 1, 0));
    ram.card.push(shown(U - P, P, 1, P));
    ram.card.push(shown(U, P, 1, P));
    ram.card.push(shown(U + P, 2 * P, 1, P));
    ram.card.push(shown(U + 3 * P, P, 1, 0));
    let setup = Setup::new(ram);
    setup.flush(&[Change::Given(U - P, 5 * P)]).unwrap();
    assert_eq!(setup.sent()[0].regions, [(U - P, 5 * P)]);
    setup.cpu_writes(T, &[0x77]);
    setup.cpu_writes(T + 2 * P + 9, &[0x55; 3]);
    setup.cpu_writes(T + 3 * P, &[0x66]);
    setup.flush(&[]).unwrap();
    assert_eq!(
        setup.sent()[0].regions,
        [(U + 2 * P + 8, 4), (U + 3 * P, 4)]
    );
    assert_eq!(setup.on_card(U + 2 * P + 9, 3), [0x55; 3]);
}

#[test]
fn bytes_that_land_past_a_full_ring_all_reach_the_card_one_wait_at_a_time() {
    let setup = Setup::with_budget(Ram::one(3, 7), P as usize);
    setup.flush(&[Change::Given(T, 3 * P)]).unwrap();
    let copies = setup.sent().len() as u64;
    setup.ram.borrow_mut().write(1, 0, &[0xd5; 3 * P as usize]);
    setup.feed.wrote_pool(1, 0, 3 * P);
    setup.card.borrow_mut().room = Some(1);
    for page in 0..3 {
        let flushed = setup.flushed().unwrap();
        if page < 2 {
            assert_eq!(flushed, Flushed::Wait(CLOCK, copies + page + 1));
        } else {
            assert!(matches!(flushed, Flushed::Ready(_)));
        }
        let regions = setup.regions();
        assert_eq!(regions, [(T + page * P, P)]);
        assert_eq!(setup.on_card(T + page * P, P), [0xd5; P as usize]);
        if page == 0 {
            setup.card.borrow_mut().write(T + 10, &[0xcc; 8]);
        }
    }
    assert_eq!(setup.on_card(T + 10, 8), [0xcc; 8]);
    setup.flush(&[]).unwrap();
    assert_eq!(setup.sent(), []);
}

#[test]
fn bytes_that_land_over_what_the_card_wrote_replace_it_even_where_they_equal_the_copy() {
    const U: u64 = 0x5000_0000;
    let mut ram = Ram::one(4, 3);
    ram.card.push(shown(U, 2 * P, 1, P));
    let setup = Setup::new(ram);
    setup.flush(&[Change::Given(T, 4 * P), Change::Given(U, 2 * P)]).unwrap();
    setup.sent();
    let copy = setup.in_ram(T + P + 96, 16);
    for at in [T + P, U] {
        setup.card.borrow_mut().write(at + 100, &[0xcc; 8]);
        setup.card.borrow_mut().write(at + 200, &[0xee; 4]);
    }
    setup.ram.borrow_mut().write(1, P + 96, &[0xd5; 4]);
    setup.flush(&[]).unwrap();
    assert_eq!(setup.sent(), [], "no watch saw the write");
    setup.feed.wrote_pool(1, P + 96, 16);
    setup.flush(&[]).unwrap();
    let regions = setup.regions();
    assert_eq!(regions, [(T + P + 96, 16), (U + 96, 16)]);
    let landed = [&[0xd5; 4][..], &copy[4..]].concat();
    for at in [T + P, U] {
        assert_eq!(setup.on_card(at + 96, 16), landed);
        assert_eq!(setup.on_card(at + 200, 4), [0xee; 4], "bytes the landing did not write stay the card's");
    }
    setup.flush(&[]).unwrap();
    assert_eq!(setup.sent(), [], "told once, sent once");
}

#[test]
fn a_range_the_watch_cannot_see_is_compared_whole_at_every_flush() {
    let setup = Setup::given(4, 3);
    setup.marks.blind();
    setup.flush(&[]).unwrap();
    assert!(setup.sent().is_empty(), "compared, and nothing changed");
    setup.ram.borrow_mut().write(1, 2 * P + 7, &[0x77]);
    setup.flush(&[]).unwrap();
    assert_eq!(setup.sent()[0].regions, [(T + 2 * P + 4, 4)]);
    let counts = setup.feed.counts().2;
    assert_eq!((counts.unwatched, counts.compared), (2, 8));
}

#[test]
fn copies_are_cut_at_the_budget_and_each_waits_for_the_one_before() {
    let setup = Setup::with_budget(Ram::one(5, 3), 2 * P as usize);
    assert_eq!(
        setup.flush(&[Change::Given(T, 5 * P)]),
        Ok(Some((CLOCK, 3)))
    );
    let sent = setup.sent();
    let each: Vec<_> = sent
        .iter()
        .map(|s| (s.regions.clone(), s.waits.clone(), s.signal))
        .collect();
    assert_eq!(
        each,
        [
            (vec![(T, 2 * P)], vec![BIND], 1),
            (vec![(T + 2 * P, 2 * P)], vec![BIND, (CLOCK, 1)], 2),
            (vec![(T + 4 * P, P)], vec![BIND, (CLOCK, 2)], 3),
        ]
    );
    assert_eq!(setup.feed.wait(), Some((CLOCK, 3)));
}

#[test]
fn every_copy_waits_for_each_lanes_last_point_read_once_before_the_first() {
    let setup = Setup::with_budget(Ram::one(3, 3), P as usize);
    *setup.lanes.borrow_mut() = Ok(LANES.to_vec());
    setup.flush(&[Change::Given(T, 3 * P)]).unwrap();
    let waits: Vec<_> = setup.sent().into_iter().map(|s| s.waits).collect();
    let behind = |clock: &[(VkSemaphore, u64)]| [&[BIND][..], &LANES, clock].concat();
    assert_eq!(
        waits,
        [behind(&[]), behind(&[(CLOCK, 1)]), behind(&[(CLOCK, 2)])]
    );
    assert_eq!(setup.asked.get(), 1, "one reading for the flush");
    setup.flush(&[]).unwrap();
    assert_eq!(setup.asked.get(), 1);
}

#[test]
fn a_ring_stages_after_the_last_copy_and_wraps_once_the_start_is_free() {
    let mut ring = Ring::new(100);
    assert_eq!(ring.room(101), None, "more than the ring");
    assert_eq!(ring.room(40), Some(0));
    ring.taken(1, 0, 40);
    assert_eq!(ring.room(40), Some(40));
    ring.taken(2, 40, 40);
    assert_eq!(ring.room(30), None);
    assert_eq!(ring.oldest(), Some(1));
    ring.settle(1);
    assert_eq!(ring.room(30), Some(0), "wrapped to the start");
    ring.taken(3, 0, 30);
    assert_eq!(ring.room(10), Some(30));
    assert_eq!(ring.room(11), None);
    ring.settle(2);
    assert_eq!(ring.room(70), Some(30));
    ring.settle(3);
    assert_eq!(
        ring.room(100),
        Some(0),
        "all of it once every copy has finished"
    );
}

mod on_the_card {
    use super::super::super::arena::tests::SMALL;
    use super::super::super::arena::tests::{
        DESTINATION, copy, finish, for_the_cpu, host_buffer, no_lanes, on_the_card, read, send,
    };
    use super::super::super::arena::{Arena, IDLE};
    use super::*;
    use crate::vk::VkContext;

    fn card_waits(
        ctx: &VkContext,
        arena: &Arena,
        feed: &Feed<VkCopies, Marks>,
        ram: &RefCell<Ram>,
        lanes: &[(VkSemaphore, u64)],
    ) -> Vec<(VkSemaphore, u64)> {
        let bind = Cell::new(None);
        let changes = || {
            let changes = arena.changes();
            let wait = arena.wait();
            bind.set(wait);
            (changes, wait)
        };
        let held = |then: &mut dyn FnMut(&dyn Title)| then(&*ram.borrow());
        let lanes = || Ok(lanes.to_vec());
        loop {
            match feed
                .flush(&changes, &lanes, &held)
                .expect("the feed's copies")
            {
                Flushed::Ready(fed) => return bind.get().into_iter().chain(fed).collect(),
                Flushed::Wait(sem, val) => ctx.wait_card(sem, val).expect("wait for staging ring"),
            }
        }
    }

    fn lane_reads(
        ctx: &'static VkContext,
        arena: &Arena,
        waits: &[(VkSemaphore, u64)],
        at: u64,
        len: u64,
    ) -> Vec<u8> {
        let back = host_buffer(ctx, len, DESTINATION);
        let lane = send(ctx, ctx.graphics_queue(), waits, &[], |cmd| {
            copy(ctx, cmd, (arena.buffer(), at), (back.buffer, 0), len);
            for_the_cpu(ctx, cmd);
        });
        finish(lane);
        read(&back, len).to_vec()
    }

    fn fed(
        pages: u64,
    ) -> (
        &'static VkContext,
        Arena,
        Feed<VkCopies, Marks>,
        Marks,
        RefCell<Ram>,
        u64,
    ) {
        let (ctx, arena, page) = on_the_card(SMALL, IDLE);
        let len = pages * page;
        let at = 4 * page;
        assert_eq!(arena.flush(&[(at, len)], &no_lanes), Ok(1));
        let on = On {
            device: ctx.device,
            dev: &ctx.dev,
            queue: ctx.transfer_queue().clone(),
            memory: &ctx.memory_properties,
            arena: crate::vk::arena::Pieces::whole(arena.buffer()),
            origin: arena.origin(),
        };
        let (copies, clock) = VkCopies::new(on).expect("the feed's copies are made");
        let marks = Marks::default();
        let feed = Feed::new(copies, marks.clone(), clock);
        let mut ram = Ram::default();
        ram.pools.insert(1, bytes(len, 31));
        ram.cpu.push(shown(at, len, 1, 0));
        ram.card.push(shown(at, len, 1, 0));
        (ctx, arena, feed, marks, RefCell::new(ram), at)
    }

    fn done(ctx: &VkContext, arena: &Arena, feed: &Feed<VkCopies, Marks>) {
        for (clock, value) in [feed.wait(), arena.wait()].into_iter().flatten() {
            ctx.wait_card(clock, value)
                .expect("the card runs the last copy and bind");
        }
        unsafe { feed.destroy() };
        unsafe { arena.destroy() };
    }

    #[test]
    fn on_the_card_more_than_a_staging_ring_lands_without_losing_bytes() {
        let (_, probe, page) = on_the_card(SMALL, IDLE);
        unsafe { probe.destroy() };
        let count = super::super::card::STAGING / page + 1;
        let (ctx, arena, feed, _, ram, at) = fed(count);
        let len = count * page;
        let waits = card_waits(ctx, &arena, &feed, &ram, &[]);
        assert_eq!(feed.counts().2.bytes, len);
        assert_eq!(
            lane_reads(ctx, &arena, &waits, at, len),
            ram.borrow().pools[&1]
        );
        unsafe {
            feed.destroy();
            arena.destroy();
        }
    }

    #[test]
    fn on_the_card_the_titles_writes_reach_the_arena_before_a_lane_reads_them() {
        let (ctx, arena, feed, marks, ram, at) = fed(2);
        let len = ram.borrow().pools[&1].len() as u64;
        let waits = card_waits(ctx, &arena, &feed, &ram, &[]);
        assert_eq!(waits.len(), 2, "the bind and the copy: {waits:?}");
        let seen = lane_reads(ctx, &arena, &waits, at, len);
        assert!(
            seen == ram.borrow().pools[&1],
            "the lane reads what the title holds"
        );

        for (offset, written) in [(5000, &[1u8, 2, 3][..]), (len - 1, &[9][..])] {
            ram.borrow_mut().write(1, offset, written);
            marks.wrote(at + offset, written.len() as u64);
        }
        let before = feed.counts().2.bytes;
        let waits = card_waits(ctx, &arena, &feed, &ram, &[]);
        assert_eq!(
            feed.counts().2.bytes - before,
            8,
            "only the words the CPU changed are sent"
        );
        let seen = lane_reads(ctx, &arena, &waits, at, len);
        assert!(
            seen == ram.borrow().pools[&1],
            "the lane reads the CPU's new bytes"
        );

        done(ctx, &arena, &feed);
    }

    #[test]
    fn on_the_card_what_the_card_wrote_stays_when_the_cpu_writes_the_rest_of_the_page() {
        let (ctx, arena, feed, marks, ram, at) = fed(1);
        let len = P;
        let waits = card_waits(ctx, &arena, &feed, &ram, &[]);
        let (gate, lane) = (
            ctx.create_timeline_semaphore(0).expect("a gate"),
            ctx.create_timeline_semaphore(0).expect("a lane's clock"),
        );
        let card = [0xc0de_c0deu32; 64];
        let held_back = [&waits[..], &[(gate, 1)]].concat();
        let wrote = send(
            ctx,
            ctx.graphics_queue(),
            &held_back,
            &[(lane, 1)],
            |cmd| unsafe {
                let data = card.as_ptr().cast();
                (ctx.dev.cmd_update_buffer)(cmd, arena.buffer(), at + 256, 256, data)
            },
        );
        for (offset, bytes) in [(384, 16), (1024, 76)] {
            ram.borrow_mut().write(1, offset, &vec![0x5a; bytes]);
            marks.wrote(at + offset, bytes as u64);
        }
        let waits = card_waits(ctx, &arena, &feed, &ram, &[(lane, 1)]);
        ctx.signal_timeline(gate, 1).expect("the lane goes");
        finish(wrote);
        let seen = lane_reads(ctx, &arena, &waits, at, len);
        let mut expected = ram.borrow().bytes(1, 0, len);
        let card: Vec<u8> = card.iter().flat_map(|word| word.to_le_bytes()).collect();
        expected[256..384].copy_from_slice(&card[..128]);
        expected[400..512].copy_from_slice(&card[144..]);
        assert!(
            seen[256..384] == card[..128] && seen[400..512] == card[144..],
            "the card's bytes stay"
        );
        assert!(
            seen[384..400] == [0x5a; 16],
            "the CPU's bytes land after the lane's"
        );
        assert!(seen[1024..1100] == [0x5a; 76], "the CPU's bytes are there");
        assert!(seen == expected, "and the rest is the title's");

        done(ctx, &arena, &feed);
        ctx.destroy_semaphore(gate);
        ctx.destroy_semaphore(lane);
    }

    #[test]
    #[ignore = "hardware: requires a Vulkan sparse arena"]
    fn on_the_card_zero_fills_overwrite_stale_card_bytes_without_staging_bytes() {
        let (ctx, arena, feed, _, ram, at) = fed(2);
        let len = ram.borrow().pools[&1].len() as u64;
        // Pre-seed the card memory with non-zero bytes so the fill must actually zero VRAM.
        let pattern = [0xDEAD_BEEFu32; 64];
        let seed = send(
            ctx,
            ctx.graphics_queue(),
            &arena.wait().into_iter().collect::<Vec<_>>(),
            &[],
            |cmd| unsafe {
                (ctx.dev.cmd_update_buffer)(
                    cmd,
                    arena.buffer(),
                    at,
                    256,
                    pattern.as_ptr().cast(),
                );
                (ctx.dev.cmd_update_buffer)(
                    cmd,
                    arena.buffer(),
                    at + len - 256,
                    256,
                    pattern.as_ptr().cast(),
                );
            },
        );
        finish(seed);

        ram.borrow_mut().pools.insert(1, vec![0u8; len as usize]);
        let waits = card_waits(ctx, &arena, &feed, &ram, &[]);
        assert_eq!(
            feed.counts().2.bytes,
            0,
            "all-zero whole pages must use GPU fills with 0 staged bytes"
        );
        assert_eq!(feed.counts().2.copies, 1);
        let seen = lane_reads(ctx, &arena, &waits, at, len);
        assert!(seen.iter().all(|&b| b == 0), "card bytes must be zeroed");

        done(ctx, &arena, &feed);
    }
}

#[test]
fn unmap_remap_of_a_slice_uploads_it_whole_and_keeps_its_neighbours_gpu_bytes() {
    for another_pool in [false, true] {
        let setup = Setup::given(16, 11);
        setup.card.borrow_mut().write(T + P, &[221; 16]);
        setup.card.borrow_mut().write(T, &[222; 16]);
        *setup.ram.borrow_mut().card_mut() = vec![shown(T + P, 15 * P, 1, P)];
        setup.flush(&[Change::Taken(T, P)]).unwrap();
        let pool = if another_pool { 2 } else { 1 };
        {
            let mut ram = setup.ram.borrow_mut();
            if another_pool {
                ram.pools.insert(2, bytes(P, 5));
            }
            ram.card_mut().insert(0, shown(T, P, pool, 0));
        }
        setup.sent();
        setup.flush(&[Change::Given(T, P)]).unwrap();
        assert_eq!(setup.sent()[0].regions, [(T, P)]);
        assert_eq!(setup.on_card(T, P), setup.ram.borrow().bytes(pool, 0, P));
        assert_eq!(setup.on_card(T + P, 16), vec![221; 16]);
    }
}

#[test]
fn a_real_dirty_write_between_scan_and_read_is_caught_by_the_next_flush() {
    let _serial = crate::vk::feed::watch::serial_watch_tests();
    use pengvin_linux::mem::{self, Access, Owner, Place};
    struct Live(u64);
    impl Title for Live {
        fn cpu(&self) -> Vec<View> {
            vec![shown(self.0, 2 * P, 1, 0)]
        }
        fn card(&self, at: u64, end: u64) -> Vec<View> {
            clip(&[shown(T, 2 * P, 1, 0)], at, end)
        }
        fn read(&self, _: u64, offset: u64, out: &mut [u8]) -> Result<bool, VkResult> {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (self.0 + offset) as *const u8,
                    out.as_mut_ptr(),
                    out.len(),
                );
            }
            Ok(true)
        }
    }
    let at = mem::reserve(Place::Anywhere, (2 * P) as usize, P as usize, Owner::Title).unwrap();
    mem::commit(at, (2 * P) as usize, Access::ReadWrite).unwrap();
    let title = Live(at as u64);
    let card = Rc::new(RefCell::new(Card {
        budget: P as usize,
        ..Card::default()
    }));
    let feed = Feed::new(Stub(card.clone()), Dirty::new(Faults::Afforded), CLOCK);
    let held = |then: &mut dyn FnMut(&dyn Title)| then(&title);
    feed.flush(&|| (vec![Change::Given(T, 2 * P)], None), &quiet, &held)
        .unwrap();
    unsafe {
        std::ptr::write_volatile(at as *mut u8, 3);
    }
    let calls = Cell::new(0);
    let held = |then: &mut dyn FnMut(&dyn Title)| {
        if calls.get() == 1 {
            unsafe {
                std::ptr::write_volatile((at + P as usize) as *mut u8, 7);
            }
        }
        calls.set(calls.get() + 1);
        then(&title);
    };
    feed.flush(&|| (Vec::new(), None), &quiet, &held).unwrap();
    assert_eq!(card.borrow().bytes(T, 1), [3]);
    assert_eq!(card.borrow().bytes(T + P, 1), [0]);
    let held = |then: &mut dyn FnMut(&dyn Title)| then(&title);
    feed.flush(&|| (Vec::new(), None), &quiet, &held).unwrap();
    assert_eq!(card.borrow().bytes(T + P, 1), [7]);
    mem::release(at).unwrap();
}

const ALIAS: u64 = T + (1 << 24);

#[test]
fn what_the_card_wrote_through_one_address_of_a_piece_is_not_sent_back_through_another() {
    #[derive(Clone, Copy)]
    enum Case {
        Shadowed,
        ShadowedDirect,
        Claimed,
        PartlyShownAlias,
        SecondViewOnAlias,
        PartlyShownWriter,
    }
    let cases = [
        ("shadowed", Case::Shadowed, ALIAS, 64),
        ("shadowed direct", Case::ShadowedDirect, ALIAS, 64),
        ("claimed", Case::Claimed, ALIAS, 64),
        ("partly shown alias", Case::PartlyShownAlias, T, 64),
        ("second view on alias", Case::SecondViewOnAlias, T, P / 2 + 64),
        ("partly shown writer", Case::PartlyShownWriter, T, 64),
    ];
    for (name, case, writer, at) in cases {
        let mut ram = Ram::one(1, 5);
        ram.card.push(shown(ALIAS, P, 1, 0));
        ram.pieces = vec![(T, T + P, 1), (ALIAS, ALIAS + P, 1)];
        ram.direct = matches!(case, Case::ShadowedDirect);
        let setup = Setup::new(ram);
        if matches!(case, Case::Claimed) {
            setup.feed.claim(ALIAS, ALIAS + P);
        }
        setup
            .flush(&[Change::Given(T, P), Change::Given(ALIAS, P)])
            .unwrap();
        match case {
            Case::PartlyShownAlias => {
                setup.ram.borrow_mut().card_mut()[1].end = ALIAS + P / 2;
                setup.flush(&[Change::Taken(ALIAS + P / 2, P / 2)]).unwrap();
            }
            Case::SecondViewOnAlias => {
                let q = P / 4;
                {
                    let mut ram = setup.ram.borrow_mut();
                    let card = ram.card_mut();
                    card[1].end = ALIAS + q;
                    card.push(shown(ALIAS + P / 2, P / 2, 1, P / 2));
                }
                setup.flush(&[Change::Taken(ALIAS + q, q)]).unwrap();
            }
            Case::PartlyShownWriter => {
                setup.ram.borrow_mut().card_mut()[0].end = T + P / 2;
                setup.flush(&[Change::Taken(T + P / 2, P / 2)]).unwrap();
            }
            Case::Shadowed | Case::ShadowedDirect | Case::Claimed => {}
        }
        setup.card_wrote(writer + at, &[1, 2, 3, 4]).unwrap();

        setup.sent();
        setup.card.borrow_mut().write(T + at, &[9; 4]);
        setup.cpu_writes(T + 8, &[3]);
        setup.flush(&[]).unwrap();
        let regions = setup.regions();
        assert_eq!(regions, [(T + 8, 4)], "{name}: regions");
        assert_eq!(setup.on_card(T + at, 4), [9; 4], "{name}: card bytes");
        if matches!(case, Case::ShadowedDirect) {
            assert_eq!(setup.feed.shadow_held(), P, "{name}: first update");
            setup.card.borrow_mut().write(T + 8, &[10; 4]);
            setup.cpu_writes(T + 16, &[7]);
            setup.flush(&[]).unwrap();
            assert_eq!(setup.regions(), [(T + 16, 4)], "{name}: second upload");
            assert_eq!(setup.on_card(T + 8, 4), [10; 4], "{name}: later card write");
            assert_eq!(setup.feed.shadow_held(), P, "{name}: second update");
        }
    }
}

#[test]
fn addresses_on_one_piece_are_sent_once_and_addresses_on_their_own_pieces_each() {
    let alias = T + 16 * P;
    let cases = [
        ("one piece", [1, 1], &[T][..]),
        ("own pieces", [1, 2], &[T, alias]),
    ];
    for (case, pieces, to) in cases {
        let mut ram = Ram::one(1, 5);
        ram.card.push(shown(alias, P, 1, 0));
        ram.pieces = vec![(T, T + P, pieces[0]), (alias, alias + P, pieces[1])];
        let setup = Setup::new(ram);
        let sent = || -> Vec<_> { setup.sent().into_iter().flat_map(|s| s.regions).collect() };

        setup
            .flush(&[Change::Given(T, P), Change::Given(alias, P)])
            .unwrap();
        let whole: Vec<_> = to.iter().map(|&at| (at, P)).collect();
        assert_eq!(sent(), whole, "{case}: given");
        setup.flush(&[]).unwrap();
        assert_eq!(sent(), [], "{case}: nothing written");

        setup.cpu_writes(T + 5, &[3; 6]);
        setup.flush(&[]).unwrap();
        let written: Vec<_> = to.iter().map(|&at| (at + 4, 8)).collect();
        assert_eq!(sent(), written, "{case}: the cpu's write");
    }
}

fn unwritten(pages: u64) -> Ram {
    let mut ram = Ram::default();
    ram.pools.insert(1, vec![0; (pages * P) as usize]);
    ram.cpu.push(shown(T, pages * P, 1, 0));
    ram.card.push(shown(T, pages * P, 1, 0));
    ram
}

#[test]
fn pages_of_zeros_are_sent_whole_over_what_the_piece_held_and_hold_no_shadow_copy() {
    let setup = Setup::new(unwritten(4));
    setup.card.borrow_mut().write(T + P + 17, &[0xee; 40]);
    setup.flush(&[Change::Given(T, 4 * P)]).unwrap();
    assert_eq!(setup.sent()[0].regions, [(T, 4 * P)], "zeros go whole");
    assert_eq!(setup.on_card(T, 4 * P), vec![0; 4 * P as usize]);
    assert_eq!(setup.feed.counts().0, 4, "each page has a shadow");
    assert_eq!(setup.feed.shadow_held(), 0, "of zeros, which hold no copy");
}

#[test]
fn changed_capped_matches_naive_scan_across_edge_cases_and_run_cap() {
    fn naive(was: &[u8], now: &[u8], cap: Option<usize>) -> Vec<(u64, u64)> {
        let mut runs: Vec<(u64, u64)> = Vec::new();
        let mut k = 0;
        while k < now.len() {
            let end = (k + 4).min(now.len());
            if was[k..end] != now[k..end] {
                match runs.last_mut() {
                    Some(last) if last.1 == k as u64 => last.1 = end as u64,
                    _ => runs.push((k as u64, end as u64)),
                }
            }
            k = end;
        }
        if let Some(limit) = cap
            && runs.len() > limit
        {
            return vec![(runs[0].0, runs[runs.len() - 1].1)];
        }
        runs
    }

    let was = vec![0u8; P as usize];
    // Identical, single-byte boundary diffs, aligned/unaligned multi-word runs, full page, and >16 runs.
    let mut cases: Vec<Vec<u8>> = vec![vec![0xFFu8; P as usize], was.clone()];
    for pos in [0usize, 1, 7, 8, 9, 4088, 4095] {
        let mut buf = was.clone();
        buf[pos] = 1;
        cases.push(buf);
    }
    let mut many = was.clone();
    for i in 0..15 {
        many[i * 8] = 1;
    }
    many[124..133].fill(1);
    cases.push(many.clone());
    let mut tail = many.clone();
    tail[4000..4012].fill(1);
    cases.push(tail);
    for pos in [144, 156, 168] {
        many[pos] = 1;
    }
    cases.push(many.clone());
    many[4091] = 1;
    cases.push(many);
    let mut mixed = was.clone();
    mixed[5..45].fill(0xAA);
    mixed[100..108].fill(0xBB);
    mixed[4090..4096].fill(0xCC);
    cases.push(mixed);

    let mut runs = Vec::new();
    for (i, now) in cases.iter().enumerate() {
        for cap in [None, Some(MAX_PAGE_RUNS)] {
            for len in [P as usize, P as usize - 4] {
                changed_capped(&was[..len], &now[..len], cap, &mut runs);
                assert_eq!(runs, naive(&was[..len], &now[..len], cap), "case {i} len={len} cap={cap:?}");
            }
        }
    }
}

#[test]
fn parallel_direct_staging_matches_ram_across_multi_page_writes_and_aliases() {
    const DIRECT_PAGES: u64 = 512;
    const PAGES: u64 = DIRECT_PAGES + 8;
    let mut ram = Ram::one(PAGES, 5);
    // Add an aliased card view for the last 8 pages so both exclusive and aliased paths run.
    let alias_at = T + (PAGES + 16) * P;
    ram.card.push(shown(alias_at, 8 * P, 1, (PAGES - 8) * P));
    ram.direct = true;
    let budget = (PAGES as usize + 16) * P as usize;
    let setup = Setup::with_budget(ram, budget);
    setup.card.borrow_mut().ring = vec![0; budget];
    let matches_ram = || {
        assert_eq!(setup.on_card(T, PAGES * P), setup.in_ram(T, PAGES * P));
        assert_eq!(setup.on_card(alias_at, 8 * P), setup.in_ram(T + (PAGES - 8) * P, 8 * P));
    };
    setup.flush(&[Change::Given(T, PAGES * P), Change::Given(alias_at, 8 * P)]).unwrap();
    matches_ram();
    setup.card.borrow_mut().direct_sends = 0;

    for p in 0..PAGES {
        if p % 5 == 0 {
            continue;
        }
        let off = p * P;
        if p % 7 == 0 {
            setup.ram.borrow_mut().write(1, off, &[0u8; P as usize]);
        } else {
            let pat = [(p as u8).wrapping_mul(13) ^ 0x5A; 16];
            setup.ram.borrow_mut().write(1, off + 64, &pat);
            setup.ram.borrow_mut().write(1, off + 2048, &pat);
        }
        setup.marks.wrote(T + off, P);
    }
    assert!(matches!(setup.flushed(), Ok(Flushed::Ready(_))));
    assert!(
        setup.card.borrow().direct_sends > 0,
        "parallel direct-ring staging path should have run"
    );
    matches_ram();

    // Second round of mutations confirms in-place shadow updates stayed exact.
    for p in (0..PAGES).step_by(3) {
        let off = p * P;
        setup.ram.borrow_mut().write(1, off + 128, &[0xCC; 32]);
        setup.marks.wrote(T + off, P);
    }
    assert!(matches!(setup.flushed(), Ok(Flushed::Ready(_))));
    matches_ram();

    // Write across the page 0/1 boundary so the staged region merges across pages, and dirty
    // 512 pages so workers take the direct in-place shadow path.
    setup.ram.borrow_mut().write(1, P - 4, &[0xAB; 8]);
    for p in 0..DIRECT_PAGES {
        let off = p * P;
        setup.ram.borrow_mut().write(1, off + 256, &[0xDD; 24]);
        setup.marks.wrote(T + off, P);
    }
    setup.card.borrow_mut().refuse = Some(-2);
    assert_eq!(
        setup.flushed(),
        Err(-2),
        "failed send_direct must propagate error"
    );
    setup.card.borrow_mut().refuse = None;
    assert!(matches!(setup.flushed(), Ok(Flushed::Ready(_))));
    matches_ram();

    // Same invariant when send_direct returns SendResult::Wait (ring full).
    for p in 0..DIRECT_PAGES {
        let off = p * P;
        setup.ram.borrow_mut().write(1, off + 512, &[0xEE; 24]);
        setup.marks.wrote(T + off, P);
    }
    let next_signal = setup.feed.wait().map_or(1, |(_, v)| v + 1);
    setup.card.borrow_mut().interrupt = Some((next_signal, Ok(SendResult::Wait(CLOCK, 1))));
    assert!(matches!(
        setup.flushed(),
        Ok(Flushed::Wait(CLOCK, 1))
    ));
    setup.card.borrow_mut().write(T + 64, &[0x99; 4]);
    setup.ram.borrow_mut().write(1, 512, &[0xAA; 4]);
    assert!(matches!(setup.flushed(), Ok(Flushed::Ready(_))));
    let mut expected = setup.in_ram(T, PAGES * P);
    expected[64..68].fill(0x99);
    assert_eq!(setup.on_card(T, PAGES * P), expected);
}

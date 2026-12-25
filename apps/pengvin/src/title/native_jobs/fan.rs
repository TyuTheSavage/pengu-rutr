use super::ready::{self, Job, Queue};
use pengvin_linux::wait::Event;
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

const TEAMS: usize = 64;
const LEVELS: usize = 8;
const CREWS: usize = 2;
const FIELD: u32 = 20;
const MOST: u32 = 1 << (FIELD - 1);
const WEIGHT: u8 = 16;

type Body = dyn Fn(u32) + Sync;

#[repr(align(64))]
struct Claims(AtomicU64);

#[repr(align(64))]
struct Open([AtomicU64; LEVELS]);

#[repr(align(64))]
struct Offered([AtomicU64; CREWS]);

#[derive(Clone, Copy)]
enum Desk {
    Level(usize),
    Crew(usize),
}

impl Desk {
    fn open(self) -> &'static AtomicU64 {
        match self {
            Self::Level(level) => &OPEN.0[level],
            Self::Crew(crew) => &OFFERED.0[crew],
        }
    }

    fn pressing(self) -> bool {
        match self {
            Self::Level(level) => ready::pressing(level),
            Self::Crew(crew) => ready::due(crew),
        }
    }

    unsafe fn ticket(self) -> Job {
        let (crew, level) = match self {
            Self::Level(level) => (0, level),
            Self::Crew(crew) => (crew, 0),
        };
        unsafe { Queue::weigh(ready::crew_queue(crew), WEIGHT) };
        Job::ticket(assist, crew as u8, level as u8, WEIGHT)
    }
}

struct Team {
    claims: Claims,
    left: AtomicU32,
    done: Event,
    work: UnsafeCell<MaybeUninit<Work>>,
}

unsafe impl Sync for Team {}

#[derive(Clone, Copy)]
struct Work {
    body: *const Body,
    desk: Desk,
    view: View,
    origin: ready::Origin,
}

static FREE: AtomicU64 = AtomicU64::new(u64::MAX);
static OPEN: Open = Open([const { AtomicU64::new(0) }; LEVELS]);
static OFFERED: Offered = Offered([const { AtomicU64::new(0) }; CREWS]);
static POOL: [Team; TEAMS] = [const {
    Team {
        claims: Claims(AtomicU64::new(0)),
        left: AtomicU32::new(0),
        done: Event::new(false, false),
        work: UnsafeCell::new(MaybeUninit::uninit()),
    }
}; TEAMS];

fn split(claims: u64) -> (u32, u32) {
    let field = |at: u32| (claims >> at) as u32 & ((1 << FIELD) - 1);
    (field(0), field(FIELD))
}

struct Seat {
    slot: usize,
    team: &'static Team,
}

impl Seat {
    fn at(slot: usize) -> Self {
        Self {
            slot,
            team: &POOL[slot],
        }
    }

    fn reserve() -> Option<Self> {
        let mut free = FREE.load(Ordering::Relaxed);
        while free != 0 {
            let next = free & (free - 1);
            match FREE.compare_exchange_weak(free, next, Ordering::Acquire, Ordering::Relaxed) {
                Ok(_) => return Some(Self::at(free.trailing_zeros() as usize)),
                Err(now) => free = now,
            }
        }
        None
    }

    fn open(&self, pieces: u32, work: Work) {
        unsafe { self.team.work.get().write(MaybeUninit::new(work)) };
        self.team.left.store(pieces, Ordering::Relaxed);
        work.desk.open().fetch_or(1 << self.slot, Ordering::SeqCst);
        let claims = &self.team.claims.0;
        let round = (claims.load(Ordering::Relaxed) >> (2 * FIELD)) + 1;
        claims.swap(
            round << (2 * FIELD) | u64::from(pieces) << FIELD | 1,
            Ordering::SeqCst,
        );
    }

    fn took(&self, piece: u32, pieces: u32) -> Option<u32> {
        if piece + 1 == pieces {
            let desk = unsafe { (*self.team.work.get()).assume_init_ref() }.desk;
            desk.open().fetch_and(!(1 << self.slot), Ordering::Relaxed);
        }
        (piece < pieces).then_some(piece)
    }

    fn join(&self) -> Option<u32> {
        let claims = &self.team.claims.0;
        let mut seen = claims.load(Ordering::Acquire);
        loop {
            let (piece, pieces) = split(seen);
            if piece >= pieces {
                return None;
            }
            match claims.compare_exchange_weak(seen, seen + 1, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return self.took(piece, pieces),
                Err(now) => seen = now,
            }
        }
    }

    fn next(&self) -> Option<u32> {
        let (piece, pieces) = split(self.team.claims.0.fetch_add(1, Ordering::AcqRel));
        self.took(piece, pieces)
    }

    fn leave(&self, ran: u32) -> bool {
        self.team.left.fetch_sub(ran, Ordering::AcqRel) == ran
    }
}

struct Whole;

impl Drop for Whole {
    fn drop(&mut self) {
        std::process::abort();
    }
}

pub(in crate::title) fn fan(pieces: u32, body: &(dyn Fn(u32) + Sync)) {
    match ready::level() {
        Some(level) => run(pieces, body, Desk::Level(level), pieces.saturating_sub(1)),
        None => offer(pieces, body),
    }
}

pub(in crate::title) fn offer(pieces: u32, body: &(dyn Fn(u32) + Sync)) {
    match ready::resting() {
        Some((crew, resting)) => run(
            pieces,
            body,
            Desk::Crew(crew),
            pieces.saturating_sub(1).min(resting),
        ),
        None => (0..pieces).for_each(body),
    }
}

pub(in crate::title) fn lend(pieces: u32, body: &(dyn Fn(u32) + Sync)) {
    match ready::resting_at_home() {
        Some(resting) => run(
            pieces,
            body,
            Desk::Crew(0),
            pieces.saturating_sub(1).min(resting),
        ),
        None => (0..pieces).for_each(body),
    }
}

pub(in crate::title) fn hands() -> u32 {
    1 + ready::resting().map_or(0, |(_, resting)| resting)
}

fn run(pieces: u32, body: &(dyn Fn(u32) + Sync), desk: Desk, helpers: u32) {
    let seat = if (2..=MOST).contains(&pieces) {
        Seat::reserve()
    } else {
        None
    };
    let Some(seat) = seat else {
        return (0..pieces).for_each(body);
    };
    let whole = Whole;
    seat.open(
        pieces,
        Work {
            body: unsafe { std::mem::transmute::<_, *const Body>(ptr::from_ref(body)) },
            desk,
            view: View::here(),
            origin: ready::origin(),
        },
    );
    match desk {
        Desk::Level(_) => ready::summon(helpers),
        Desk::Crew(crew) => ready::invite(crew, helpers),
    }
    let mut piece = 0;
    let mut ran = 0;
    loop {
        body(piece);
        ran += 1;
        let Some(next) = seat.next() else {
            break;
        };
        piece = next;
    }
    if !seat.leave(ran) {
        seat.team.done.wait(None);
    }
    FREE.fetch_or(1 << seat.slot, Ordering::Release);
    std::mem::forget(whole);
}

#[repr(C)]
struct Ticket {
    job: Job,
    slot: usize,
    piece: u32,
}

thread_local! {
    static TICKET: UnsafeCell<MaybeUninit<Ticket>> =
        const { UnsafeCell::new(MaybeUninit::uninit()) };
}

#[inline(always)]
pub(super) fn open(level: usize) -> bool {
    OPEN.0[level].load(Ordering::Relaxed) != 0
}

#[inline(always)]
pub(super) fn offered(crew: usize) -> bool {
    OFFERED
        .0
        .get(crew)
        .is_some_and(|open| open.load(Ordering::SeqCst) != 0)
}

#[cold]
pub(super) unsafe fn join(level: usize, lane: u32) -> *mut Job {
    unsafe { enter(OPEN.0[level].load(Ordering::Acquire), lane) }
}

#[cold]
pub(super) unsafe fn join_offer(crew: usize, lane: u32) -> *mut Job {
    unsafe { enter(OFFERED.0[crew].load(Ordering::Acquire), lane) }
}

unsafe fn enter(open: u64, lane: u32) -> *mut Job {
    let mut open = open.rotate_right(lane);
    while open != 0 {
        let slot = (open.trailing_zeros() + lane) as usize % TEAMS;
        let seat = Seat::at(slot);
        if let Some(piece) = seat.join() {
            let desk = unsafe { (*seat.team.work.get()).assume_init_ref() }.desk;
            let ticket = Ticket {
                job: unsafe { desk.ticket() },
                slot,
                piece,
            };
            return TICKET.with(|own| unsafe {
                own.get().write(MaybeUninit::new(ticket));
                own.get().cast()
            });
        }
        open &= open - 1;
    }
    ptr::null_mut()
}

unsafe extern "win64" fn assist(job: *mut Job) -> u8 {
    let ticket = unsafe { &*job.cast::<Ticket>() };
    let seat = Seat::at(ticket.slot);
    let work = unsafe { (*seat.team.work.get()).assume_init() };
    ready::adopt(work.origin);
    let own = unsafe { work.view.put_on() };
    let body = unsafe { &*work.body };
    let mut piece = ticket.piece;
    let mut ran = 0;
    loop {
        body(piece);
        ran += 1;
        if work.desk.pressing() {
            break;
        }
        let Some(next) = seat.next() else {
            break;
        };
        piece = next;
    }
    unsafe { work.view.take_off(own) };
    if seat.leave(ran) {
        seat.team.done.set();
    }
    1
}

const READY: usize = 0x8;
const NODE: usize = 0xfe8;
const LIVE: usize = 0x10a9;
const FLAGS: usize = 0x12d8;
const SCOPE: usize = 0x1400;

type Enter = unsafe extern "win64" fn(*mut u8, *mut u8, u32);
type Exit = unsafe extern "win64" fn(*mut u8, *mut u8);

#[derive(Clone, Copy)]
struct View {
    node: *mut u8,
    scope: usize,
    flags: u32,
    live: u8,
}

fn block() -> *mut u8 {
    let blocks: *const *mut u8;
    unsafe {
        std::arch::asm!(
            "mov {}, gs:[0x58]",
            out(reg) blocks,
            options(nostack, readonly, preserves_flags)
        );
        blocks.read()
    }
}

impl View {
    fn here() -> Self {
        let block = block();
        unsafe {
            Self {
                node: block.add(NODE).cast::<*mut u8>().read(),
                scope: block.add(SCOPE).cast::<usize>().read(),
                flags: block.add(FLAGS).cast::<u32>().read(),
                live: block.add(LIVE).read(),
            }
        }
    }

    unsafe fn show(&self) {
        let block = block();
        unsafe {
            block.add(FLAGS).cast::<u32>().write(self.flags);
            if block.add(READY).read() != 0 {
                block.add(SCOPE).cast::<usize>().write(self.scope);
                block.add(LIVE).write(self.live);
            }
        }
    }

    unsafe fn owner(&self) -> (*mut u8, *const usize) {
        unsafe {
            let owner = self.node.add(0x80).cast::<*mut u8>().read();
            (owner, owner.cast::<*const usize>().read())
        }
    }

    unsafe fn put_on(&self) -> Self {
        unsafe {
            let previous = Self::here();
            if !self.node.is_null() {
                block().add(NODE).cast::<*mut u8>().write(self.node);
                let (owner, methods) = self.owner();
                let enter = std::mem::transmute::<usize, Enter>(methods.add(4).read());
                enter(owner, self.node, 0);
            }
            let own = Self {
                node: previous.node,
                ..Self::here()
            };
            self.show();
            own
        }
    }

    unsafe fn take_off(&self, own: Self) {
        unsafe {
            own.show();
            if !self.node.is_null() {
                let (owner, methods) = self.owner();
                let exit = std::mem::transmute::<usize, Exit>(methods.add(5).read());
                exit(owner, self.node);
                block().add(NODE).cast::<*mut u8>().write(own.node);
            }
        }
    }
}

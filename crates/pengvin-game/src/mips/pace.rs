use super::*;
use std::sync::atomic::{AtomicU32, AtomicU64};

const LIST_FULL: u32 = 2;
const CHANGES: usize = 0x70;
const NOT_BEFORE: usize = 0x88;

const FEWEST_CHANGES: u64 = 32;
const FIRST_COST_NS: u64 = 5_000;
const LEAST_COST_NS: u64 = 500;
const COST_WINDOW: u64 = 4096;
const PASS_TO_OURS: (u64, u64) = (3, 2);

#[derive(Default)]
pub(super) struct Pace {
    quota: AtomicU32,
    room: AtomicU64,
    tick: AtomicU32,
    in_tick: AtomicU64,
    cost: AtomicU64,
    changes: AtomicU64,
}

impl Pace {
    pub(super) fn spent(&self, tick: u32, took: Duration, changes: u32) {
        let took = took.as_nanos() as u64 * PASS_TO_OURS.0 / PASS_TO_OURS.1;
        if self.tick.swap(tick, Ordering::Relaxed) != tick {
            self.in_tick.store(0, Ordering::Relaxed);
        }
        self.in_tick.fetch_add(took, Ordering::Relaxed);
        let cost = self.cost.fetch_add(took, Ordering::Relaxed) + took;
        let counted = self.changes.fetch_add(u64::from(changes), Ordering::Relaxed) + u64::from(changes);
        if counted > COST_WINDOW {
            self.cost.store(cost / 2, Ordering::Relaxed);
            self.changes.store(counted / 2, Ordering::Relaxed);
        }
    }

    fn each(&self) -> u64 {
        match self.changes.load(Ordering::Relaxed) {
            0 => FIRST_COST_NS,
            changes => (self.cost.load(Ordering::Relaxed) / changes).max(LEAST_COST_NS),
        }
    }

    fn open(&self, tick: u32, room: fn(Duration) -> Option<Duration>) {
        let recent = tick.wrapping_sub(self.tick.load(Ordering::Relaxed)) <= 1;
        let last = if recent { self.in_tick.load(Ordering::Relaxed) } else { 0 };
        let (room, quota) = match room(Duration::from_nanos(last)) {
            Some(room) => {
                let room = room.as_nanos() as u64;
                (room, (room / self.each()).max(FEWEST_CHANGES) as u32)
            }
            None => (u64::MAX, u32::MAX),
        };
        self.room.store(room, Ordering::Relaxed);
        self.quota.store(quota, Ordering::Relaxed);
    }

    fn full(&self, changes: u32) -> bool {
        changes >= self.quota.load(Ordering::Relaxed)
    }

    fn fits(&self, changes: u32) -> bool {
        let more = u64::from(changes) * self.each();
        self.in_tick.load(Ordering::Relaxed).saturating_add(more) <= self.room.load(Ordering::Relaxed)
    }
}

impl At {
    pub(super) fn tick(&self) -> u32 {
        unsafe { get(self.addr(self.m.globals.tick)) }
    }
}

pub(super) fn changes(job: usize) -> u32 {
    unsafe { get(job + CHANGES) }
}

pub(super) fn hold_next(t: &At) {
    let tick = t.tick();
    unsafe {
        let next = get::<usize>(t.addr(t.m.globals.jobs_pending));
        if next != 0 && get::<u32>(next + NOT_BEFORE) <= tick && !t.state.pace.fits(changes(next)) {
            put::<u32>(next + NOT_BEFORE, tick.wrapping_add(1));
        }
    }
}

extern "win64" fn append_change(job: u64, texinfo: u64, wanted: u8, group: u8) -> u32 {
    let t = at();
    let changes = changes(job as usize);
    if changes == 0 {
        t.state.pace.open(t.tick(), t.render_room);
    }
    if t.state.pace.full(changes) {
        pengvin_probe::tally!("streaming: texture changes left for the next frame", 1);
        return LIST_FULL;
    }
    let append: extern "win64" fn(u64, u64, u8, u8) -> u32 =
        unsafe { std::mem::transmute(t.addr(t.m.append_change.target())) };
    append(job, texinfo, wanted, group)
}

pub(super) fn calls(m: &Mips) -> [(&'static str, &CallSite, usize); 1] {
    [("mips.append_change", &m.append_change, append_change as *const () as usize)]
}

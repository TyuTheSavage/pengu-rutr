use std::sync::atomic::{AtomicU64, Ordering};

use super::super::objects::warm;
use super::USER_DATA;

const SETS: usize = 1 << 11;
const WAYS: usize = 8;
const LAID: u64 = 1;
const LEFT_OUT: u64 = 1 << 1;
const FRAME_AT: u32 = 2;
const FRAME: u64 = 0xffff;
const HELD: u64 = FRAME << FRAME_AT | LAID | LEFT_OUT;
const RECENT: u64 = 3;

const MESH: usize = 11;
const INSTANCE: usize = 14;

#[repr(align(64))]
struct Set([AtomicU64; WAYS]);

static SEEN: [Set; SETS] = [const { Set([const { AtomicU64::new(0) }; WAYS]) }; SETS];

pub(super) struct Thing {
    set: &'static Set,
    tag: u64,
    frame: u64,
}

impl Thing {
    pub(super) fn of(user: &[u32; USER_DATA]) -> Option<Self> {
        let (mesh, instance) = (user[MESH], user[INSTANCE]);
        if mesh == 0 || instance == 0 {
            return None;
        }
        let mut hash = u64::from(mesh) << 32 | u64::from(instance);
        hash = (hash ^ hash >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        hash = (hash ^ hash >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        hash ^= hash >> 31;
        Some(Self { set: &SEEN[hash as usize % SETS], tag: hash & !HELD, frame: warm::moment().0 & FRAME })
    }

    fn recent(&self, slot: u64) -> bool {
        slot != 0 && self.frame.wrapping_sub(slot >> FRAME_AT) & FRAME <= RECENT
    }

    fn find(&self) -> Option<(&'static AtomicU64, u64)> {
        let mut free = None;
        for way in &self.set.0 {
            let slot = way.load(Ordering::Relaxed);
            if slot & !HELD == self.tag {
                return Some((way, slot));
            }
            if free.is_none() && !self.recent(slot) {
                free = Some((way, slot));
            }
        }
        free
    }

    fn update(&self, next: impl Fn(Option<u64>) -> u64) -> Option<u64> {
        loop {
            let (way, slot) = self.find()?;
            let state = next(self.recent(slot).then_some(slot));
            let seen = self.tag | self.frame << FRAME_AT | state;
            if way.compare_exchange_weak(slot, seen, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
                return Some(state);
            }
        }
    }

    pub(super) fn lays_depth(&self, colour_waits: bool) -> bool {
        self.update(|held| match held {
            _ if colour_waits => LAID,
            None => 0,
            Some(held) if held >> FRAME_AT & FRAME == self.frame => held & (LAID | LEFT_OUT),
            Some(held) if held & LEFT_OUT != 0 => 0,
            Some(_) => LAID,
        })
        .is_some_and(|state| state & LAID != 0)
    }

    pub(super) fn leaves_out_colour(&self) -> bool {
        self.update(|held| if held.is_some_and(|held| held & LAID != 0) { LAID } else { LEFT_OUT })
            .is_none_or(|state| state == LEFT_OUT)
    }
}

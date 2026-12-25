use super::{FIGHT_UNSEEN, Manager, SLOTS, read};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

const NEAR: f32 = 25.0;
const MIDDLE: f32 = 60.0;
const FAR: f32 = 120.0;
const NEAR_SECONDS: f32 = 0.2;
const MIDDLE_SECONDS: f32 = 0.4;
const FAR_SECONDS: f32 = 0.8;
const SLOWEST_HERTZ: f32 = 0.9 / FAR_SECONDS;
const LONGEST: u32 = 100;
const AHEAD: usize = 128;

static WAKE: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
static LOAD: [AtomicU32; AHEAD] = [const { AtomicU32::new(0) }; AHEAD];
static LAST: AtomicU32 = AtomicU32::new(0);

const _: () = assert!(LONGEST < AHEAD as u32);

fn load(frame: u32) -> &'static AtomicU32 {
    &LOAD[frame as usize % AHEAD]
}

pub(super) unsafe fn begin(manager: *mut Manager, frame: u32) -> bool {
    let last = LAST.swap(frame, Ordering::Relaxed);
    for past in 0..frame.wrapping_sub(last).min(AHEAD as u32) {
        load(last.wrapping_add(past)).store(0, Ordering::Relaxed);
    }
    unsafe {
        let hertz = (*manager).slowest;
        if !(hertz > 0.0 && hertz <= 60.0) {
            return false;
        }
        (*manager).slowest = hertz.min(SLOWEST_HERTZ);
    }
    true
}

fn next(frame: u32, frames: u32) -> u32 {
    let wait = (frames - frames / 4..=frames)
        .min_by_key(|&wait| {
            let load = load(frame.wrapping_add(wait)).load(Ordering::Relaxed);
            (load, frames - wait)
        })
        .unwrap();
    load(frame.wrapping_add(wait)).fetch_add(1, Ordering::Relaxed);
    wait
}

pub(super) fn rest(apart: f32, fights: bool) -> Option<f32> {
    let within = |metres: f32| apart <= metres * metres;
    match fights {
        true if within(FIGHT_UNSEEN) => None,
        true => Some(NEAR_SECONDS),
        false if within(NEAR) => None,
        false if within(MIDDLE) => Some(NEAR_SECONDS),
        false if within(FAR) => Some(MIDDLE_SECONDS),
        false => Some(FAR_SECONDS),
    }
}

pub(super) unsafe fn keep(rate: *mut u8, id: u32, frame: u32, seconds: f32, step: f32) {
    let frames = (seconds / step).clamp(1.0, LONGEST as f32) as u32;
    let slot = &WAKE[id as usize % SLOTS];
    let held = slot.load(Ordering::Relaxed);
    let waited: f32 = unsafe { read(rate, 0x10c) };
    let left = if waited + step > 1.0 / SLOWEST_HERTZ {
        0
    } else if (held >> 32) as u32 == id {
        (held as u32).wrapping_sub(frame) as i32
    } else {
        i32::from(unsafe { read::<u8>(rate, 0x116) })
    }
    .clamp(0, frames as i32) as u32;
    let wait = if left == 0 { next(frame, frames) } else { left };
    slot.store(
        u64::from(id) << 32 | u64::from(frame.wrapping_add(wait)),
        Ordering::Relaxed,
    );
    unsafe { rate.add(0x116).write(left as u8) };
}

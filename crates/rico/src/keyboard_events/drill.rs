use std::time::Instant;

use pengvin_probe::Mutex;

const RISE_PER_SECOND: f32 = 1.0 / 2.2;
const FALL_PER_SECOND: f32 = 1.0 / 6.0;
const LONGEST_STEP: f32 = 0.1;

pub(super) const TRIGGERS: [u32; 2] = [0x3009, 0x300c];

struct Pressure {
    levels: [f32; 2],
    at: Option<Instant>,
}

static PRESSURE: Mutex<Pressure> = Mutex::new(Pressure { levels: [0.0; 2], at: None });

fn eased(level: f32, held: bool, seconds: f32) -> f32 {
    if held { (level + seconds * RISE_PER_SECOND).min(1.0) } else { (level - seconds * FALL_PER_SECOND).max(0.0) }
}

pub(super) fn advance(on: bool, held: [bool; 2], now: Instant) {
    let mut pressure = PRESSURE.lock().unwrap_or_else(|p| p.into_inner());
    if !on {
        *pressure = Pressure { levels: [0.0; 2], at: None };
        return;
    }
    let seconds = pressure.at.map_or(0.0, |was| now.duration_since(was).as_secs_f32().min(LONGEST_STEP));
    pressure.at = Some(now);
    for (level, held) in pressure.levels.iter_mut().zip(held) {
        *level = eased(*level, held, seconds);
    }
}

pub(super) fn level(trigger: u32) -> f32 {
    let levels = PRESSURE.lock().unwrap_or_else(|p| p.into_inner()).levels;
    TRIGGERS.iter().position(|&t| t == trigger).map_or(0.0, |at| levels[at])
}

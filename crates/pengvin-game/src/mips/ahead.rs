use super::*;
use std::time::Instant;

const POSITION: usize = 0xBE0;
const ZOOM: usize = 0xC28;
const REACH: usize = 0xC2C;
const DETAIL: usize = 0xC30;

const FIRST_AIM: f32 = 2.0;
const MOST_AIM: f32 = 4.0;
const AIMED: f32 = 1.2;
const WEAKER_AIM: f32 = 0.1;
const REST_DOUBLES: f32 = 120.0;

const CUT: f32 = 30.0;
const TRAVEL: f32 = 200.0;
const TRAVEL_LOADS: Duration = Duration::from_secs(4);
const FASTEST: f32 = 60.0;
const ON_FOOT: f32 = 9.0;
const DRIVING: f32 = 18.0;
const SPEED_SETTLES: f32 = 0.5;

const LEVEL_DOUBLES: f32 = 2.0;
const LONGEST_STEP: f32 = 0.25;
const CALM_READS: u64 = 16 << 20;

static MOVING: AtomicU32 = AtomicU32::new(1.0f32.to_bits());

pub(super) fn moving() -> f32 {
    f32::from_bits(MOVING.load(Ordering::Relaxed))
}

pub(super) struct Ahead {
    last: Option<(Instant, [f32; 3])>,
    speed: f32,
    rest: f32,
    base: f32,
    peak: f32,
    aim: f32,
    level: f32,
    travelled: Option<Instant>,
}

impl Default for Ahead {
    fn default() -> Self {
        Self { last: None, speed: FASTEST, rest: 0.0, base: 0.0, peak: 0.0, aim: FIRST_AIM, level: 0.0, travelled: None }
    }
}

struct Seen {
    zoom: f32,
    at: [f32; 3],
    pressure: f32,
    reads: u64,
}

impl Ahead {
    fn step(&mut self, now: Instant, seen: &Seen) -> f32 {
        let zoom = seen.zoom;
        let (since, moved) = self.last.replace((now, seen.at)).map_or((0.0, f32::INFINITY), |(then, was)| {
            let moved = was.iter().zip(seen.at).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
            (now.duration_since(then).as_secs_f32().min(LONGEST_STEP), moved)
        });
        if !(moved <= CUT) {
            let travelled = if moved <= TRAVEL { self.travelled } else { Some(now) };
            *self = Self { last: self.last, rest: zoom, base: zoom, aim: self.aim, level: zoom, travelled, ..Self::default() };
            return zoom;
        }
        if since > 0.0 {
            let speed = (moved / since).min(FASTEST);
            self.speed += (speed - self.speed) * (1.0 - (-since / SPEED_SETTLES).exp());
        }
        self.learn(zoom, since);
        let roof = self.base * (1.0 + (self.aim - 1.0) * (1.0 - self.moving()) * (1.0 - seen.pressure));
        if seen.pressure == 0.0 && seen.reads < CALM_READS {
            self.level *= (since / LEVEL_DOUBLES).exp2();
        }
        self.level = self.level.min(roof).max(zoom);
        self.level
    }

    fn moving(&self) -> f32 {
        ((self.speed - ON_FOOT) / (DRIVING - ON_FOOT)).clamp(0.0, 1.0)
    }

    pub(super) fn travelling(&self) -> bool {
        self.travelled.is_some_and(|at| at.elapsed() < TRAVEL_LOADS)
    }

    fn learn(&mut self, zoom: f32, since: f32) {
        self.rest = (self.rest * (since / REST_DOUBLES).exp2()).min(zoom);
        let aim = zoom / self.rest;
        if aim >= AIMED {
            self.peak = self.peak.max(aim.min(MOST_AIM));
            return;
        }
        self.base = zoom;
        let peak = std::mem::take(&mut self.peak);
        if peak > 0.0 {
            let weight = if peak > self.aim { 1.0 } else { WEAKER_AIM };
            self.aim += (peak - self.aim) * weight;
        }
    }
}

fn look_with(t: &At) {
    let g = &t.m.globals;
    unsafe {
        let viewer = get::<usize>(t.addr(g.viewer));
        if viewer == 0 {
            return;
        }
        let zoom = get::<f32>(viewer + ZOOM);
        if !(zoom.is_finite() && zoom > 0.0) {
            return;
        }
        let pressure = hold::pressure(t);
        let seen = Seen { zoom, at: get(viewer + POSITION), pressure, reads: t.layer.reads_in_flight() };
        let (level, moving) = {
            let mut ahead = locked(&t.state.ahead);
            (ahead.step(Instant::now(), &seen), ahead.moving())
        };
        MOVING.store(moving.to_bits(), Ordering::Relaxed);
        pengvin_probe::tally!(
            "streaming: detail asked for ahead of an aim, percent",
            ((level / zoom - 1.0) * 100.0) as u64
        );
        if level > zoom {
            put(viewer + REACH, level / get::<f32>(t.addr(g.zoom_per_reach)));
            put(viewer + DETAIL, level * get::<f32>(t.addr(g.detail_per_zoom)));
        }
    }
}

extern "win64" fn look() {
    let t = at();
    let settle: extern "win64" fn() = unsafe { std::mem::transmute(t.addr(t.m.look.target())) };
    settle();
    look_with(t);
}

pub(super) fn calls(m: &Mips) -> [(&'static str, &CallSite, usize); 1] {
    [("mips.look", &m.look, look as *const () as usize)]
}

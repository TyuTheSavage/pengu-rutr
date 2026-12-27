use std::sync::atomic::{AtomicBool, Ordering::{Acquire, Release}};

use pengvin_probe::Mutex;

use super::{frame_start_running, policy};
use crate::settings::FrameStart;

pengvin_core::switch!(START_EARLY = "dev.gpu.start_early", NvidiaAndNvk, Live, "Starts the next frame as the card nears the end of the last one, so it is not left without work.");

const MOST: u64 = 64;
const CALM: u32 = 8;

type Point = (u64, u64);

struct Early {
    before: Point,
    last: Point,
    ahead: u64,
    calm: u32,
}

static WATCHING: AtomicBool = AtomicBool::new(false);
static EARLY: Mutex<Early> = Mutex::new(Early { before: (0, 0), last: (0, 0), ahead: 0, calm: 0 });

impl Early {
    fn room(&self) -> u64 {
        if self.before.0 == self.last.0 { self.last.1.saturating_sub(self.before.1) } else { 0 }
    }

    fn ask(&mut self, point: Point) -> Point {
        if point != self.last {
            self.before = self.last;
            self.last = point;
        }
        (point.0, point.1 - self.ahead.min(self.room()).min(point.1))
    }

    fn learn(&mut self, idle: bool) {
        if idle {
            self.calm = 0;
            self.ahead = (self.ahead + 1 + self.ahead / 4).min(MOST).min(self.room());
            return;
        }
        self.calm += 1;
        if self.calm == CALM {
            self.calm = 0;
            self.ahead = self.ahead.saturating_sub(1);
        }
    }
}

pub(crate) fn point(last: Point) -> Point {
    let mut early = EARLY.lock().unwrap_or_else(|e| e.into_inner());
    let asked = early.ask(last);
    let on = START_EARLY.on() && policy().frames_on_card() == 1
        && matches!(frame_start_running(), FrameStart::Off | FrameStart::PresentTimed);
    WATCHING.store(on, Release);
    if on { asked } else { last }
}

pub fn began(passed: impl FnOnce(Point) -> bool) {
    if !WATCHING.load(Acquire) || !WATCHING.swap(false, Acquire) {
        return;
    }
    let last = EARLY.lock().unwrap_or_else(|e| e.into_inner()).last;
    let idle = passed(last);
    EARLY.lock().unwrap_or_else(|e| e.into_inner()).learn(idle);
}

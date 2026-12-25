mod loading;
mod sound;

use super::{periods, step};
use pengvin_loader::replace::ReplaceError;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

const FRAME: usize = 0xabb_ef44;
const BLACKED: usize = 0x745_3ed0;

static BASE: OnceLock<usize> = OnceLock::new();

struct Turn {
    phase: u32,
    waited: AtomicU32,
    seen: AtomicU32,
}

impl Turn {
    const fn new(phase: u32) -> Self {
        Self {
            phase,
            waited: AtomicU32::new(0),
            seen: AtomicU32::new(0),
        }
    }

    unsafe fn due(&self) -> bool {
        let step = step();
        let blacked = unsafe { at::<u32>(BLACKED) } != 0;
        let waited = self.waited.load(Ordering::Relaxed) + 1;
        let frame = unsafe { at::<u32>(FRAME) };
        let moved = self.seen.swap(frame, Ordering::Relaxed) != frame;
        let due = blacked || step <= 0.0 || {
            let period = u32::from(periods(step)[0]);
            waited >= period || moved && frame.wrapping_add(self.phase) % period == 0
        };
        self.waited
            .store(if due { 0 } else { waited }, Ordering::Relaxed);
        due
    }
}

unsafe fn at<T: Copy>(rva: usize) -> T {
    unsafe { ((BASE.get().unwrap() + rva) as *const T).read_volatile() }
}

pub(super) unsafe fn install(base: usize) -> Result<(), ReplaceError> {
    if BASE.set(base).is_err() {
        return Ok(());
    }
    unsafe {
        loading::install(base)?;
        sound::install(base)
    }
}

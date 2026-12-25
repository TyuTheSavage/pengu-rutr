use std::sync::atomic::{AtomicU8, AtomicU32, AtomicUsize, Ordering};

use pengvin_core::cuts::Cut;

use super::{CallSite, call};

pub(super) const LATCH: CallSite = call(0x3D9_5E49, 0x262_9530);
const LIGHTING: usize = 0x7B_5740;
const PARTICLES: usize = 0x6B_6DA0;
const FLUID: usize = 0x15D_E0E0;
const RAYS: usize = 0x6C_7060;
pub(super) const MAKERS: [CallSite; 5] = [
    call(0x56F_EEEA, LIGHTING),
    call(0x577_9E44, PARTICLES),
    call(0x577_9E4F, FLUID),
    call(0x262_0A1C, RAYS),
    call(0x262_1DB8, RAYS),
];

const WANTED: usize = 0x76B_8FE0;
const LATCHED: usize = 0x76B_8FE4;
const QUEUES_MADE: usize = 0xA94_3959;

/// The pass that culls instances. On the async queue it leaves lit windows dark at night.
const CULLING: u32 = 1 << 15;

static TITLE: Cut = Cut::new(20);

static BASE: AtomicUsize = AtomicUsize::new(0);
static ASKED: AtomicU32 = AtomicU32::new(0);
static WRITTEN: AtomicU32 = AtomicU32::new(0);

pub(super) fn prepare(base: usize) {
    BASE.store(base, Ordering::Release);
    TITLE.register("async-title");
}

fn next(asked: u32, wanted: u32, written: u32, on: bool) -> (u32, u32) {
    let asked = asked | (wanted & !written);
    (asked, if on { asked & !CULLING } else { 0 })
}

pub(super) extern "win64" fn latch() {
    let base = BASE.load(Ordering::Acquire);
    let word = |rva: usize| unsafe { AtomicU32::from_ptr((base + rva) as *mut u32) };
    let (asked, passes) = next(
        ASKED.load(Ordering::Relaxed),
        word(WANTED).load(Ordering::Relaxed),
        WRITTEN.load(Ordering::Relaxed),
        TITLE.on(),
    );
    ASKED.store(asked, Ordering::Relaxed);
    if WRITTEN.swap(passes, Ordering::Relaxed) != passes {
        tracing::debug!(passes = format_args!("{passes:#x}"), "recording threads: passes on the async queue");
    }
    word(WANTED).store(passes, Ordering::Relaxed);
    let made = unsafe { AtomicU8::from_ptr((base + QUEUES_MADE) as *mut u8) }.load(Ordering::Relaxed) != 0;
    word(LATCHED).store(if made { passes } else { 0 }, Ordering::Relaxed);
}

pub(super) extern "win64" fn made_for_both() -> u8 {
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn culling_stays_off_the_async_queue_through_every_switch() {
        const TITLE_ASKS: u32 = 0xDE4F;
        const SENT: u32 = 0x5E4F;
        let (mut asked, mut written) = (0, 0);
        for (wanted, on, sent) in [
            (Some(TITLE_ASKS), true, SENT),
            (None, true, SENT),
            (None, false, 0),
            (None, true, SENT),
            (Some(TITLE_ASKS), true, SENT),
        ] {
            (asked, written) = next(asked, wanted.unwrap_or(written), written, on);
            assert_eq!((asked, written), (TITLE_ASKS, sent), "wanted {wanted:x?}, on {on}");
        }
    }
}

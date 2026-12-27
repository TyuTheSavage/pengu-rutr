//! What the bar of the home on its side says, as the title has it.

use std::sync::atomic::{AtomicU64, Ordering};

use super::now_ms;
use super::side::Status;
use super::state::Home;
use super::title::Title;
use crate::mods::natives;

const HOURS: u64 = 0x3D4E_6E66_37D3_0DF7;
const MINUTES: u64 = 0x47DC_2440_B1E9_DDCE;
/// Whether the player has the clock go to 24.
const BY_24: u64 = 0xCBA0_BB22_FE88_30DF;
/// How often it is looked at, in milliseconds: a minute of the title's takes two seconds.
const EVERY: u64 = 500;
/// When it is looked at next.
static NEXT: AtomicU64 = AtomicU64::new(0);

/// Looks again when it is time to; on the script thread.
pub(super) fn now(t: Title, home: Home) -> Option<Status> {
    let now = now_ms();
    if now < NEXT.load(Ordering::Relaxed) {
        return None;
    }
    NEXT.store(now + EVERY, Ordering::Relaxed);
    let ask = |native| natives::call(native, &[]).map(|r| r[0] as u32);
    let clock = natives::as_script_thread(|| {
        Some(clock(ask(HOURS)?, ask(MINUTES)?, ask(BY_24)? & 0xFF != 0))
    });
    Some(Status {
        weather: t
            .weather(home)
            .map(|(key, warm)| (key, format!("{warm}\u{b0}"))),
        clock: clock.unwrap_or_default(),
        reminders: t.reminders(home),
    })
}

fn clock(hours: u32, minutes: u32, by_24: bool) -> String {
    if by_24 {
        return format!("{hours:02}:{minutes:02}");
    }
    let half = if hours < 12 { "am" } else { "pm" };
    format!("{}:{minutes:02} {half}", (hours + 11) % 12 + 1)
}

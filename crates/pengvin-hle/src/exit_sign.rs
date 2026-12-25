use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

pub const HOLD: Duration = Duration::from_secs(2);

/// A hold shorter than this shows nothing, so a tap that opens the pause menu draws no sign.
const QUIET: Duration = Duration::from_millis(250);

static EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);
/// Nanoseconds from [`EPOCH`] to the start of the hold, plus one; zero while nothing is held.
static SINCE: AtomicU64 = AtomicU64::new(0);

pub(crate) fn held(since: Option<Instant>) {
    let epoch = *EPOCH;
    let value = since.map_or(0, |at| {
        at.saturating_duration_since(epoch).as_nanos() as u64 + 1
    });
    SINCE.store(value, Ordering::Relaxed);
}

pub fn shown() -> Option<(f32, u32)> {
    let since = SINCE.load(Ordering::Relaxed);
    if since == 0 {
        return None;
    }
    let start = *EPOCH + Duration::from_nanos(since - 1);
    let elapsed = start.elapsed();
    if elapsed < QUIET {
        return None;
    }
    let held = (elapsed.as_secs_f32() / HOLD.as_secs_f32()).min(1.0);
    let remaining = (HOLD.as_secs_f32() * (1.0 - held)).ceil() as u32;
    Some((held, remaining))
}

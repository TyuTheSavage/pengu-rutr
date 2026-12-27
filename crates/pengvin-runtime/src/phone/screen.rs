//! The open app's picture on the phone's screen, which the title draws as a picture of one size.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use super::lock;
use super::state::{SIDE_ID, is_window};
use pengvin_gpu::screens::{self, Memory, Paint, Rect, ScreenWatch, Style, Wanted};

/// The phone's screen, in pixels.
pub const SIZE: (u32, u32) = (512, 1024);
const ALL: Rect = Rect {
    x: 0,
    y: 0,
    width: SIZE.0,
    height: SIZE.1,
};
/// Read only to know that the title draws the screen.
const SPOT: Rect = Rect {
    x: 0,
    y: 0,
    width: 4,
    height: 4,
};
const EVERY: Duration = Duration::from_millis(33);
/// What shows until the app paints.
const DARK: [u8; 4] = [16, 16, 18, 255];

struct Shown {
    watcher: u64,
    /// The app's latest picture, until the phone's screen is known.
    waiting: Option<Box<dyn Memory>>,
}

/// Whether the open app painted.
static PAINTED: AtomicBool = AtomicBool::new(false);
static SHOWN: Mutex<Option<Shown>> = Mutex::new(None);

fn shown() -> MutexGuard<'static, Option<Shown>> {
    lock(&SHOWN)
}

pub(super) struct Watch;

impl ScreenWatch for Watch {
    fn read(&self, screen: u64, _: &[u8]) {
        if super::open_apps(|o| o.drawn(screen, Instant::now())) {
            tracing::info!(screen, "phone: the app is on the phone's screen");
        }
        put(screen);
    }
}

/// Paints the waiting picture on `screen`, if that is the phone's.
fn put(screen: u64) {
    let (app, on) = super::open_apps(|o| (o.app(), o.screen()));
    if on != Some(screen) {
        return;
    }
    if let Some(shown) = shown().as_mut()
        && let Some(picture) = shown.waiting.take()
    {
        screens::paint(shown.watcher, screen, ALL, Some((picture, style(app))));
    }
}

/// A window is laid over the home, an app in place of it, and so is the home on its side.
fn style(app: Option<u32>) -> Style {
    Style {
        blend: app.is_some_and(|id| is_window(id) && id != SIDE_ID),
        ..Style::default()
    }
}

/// Has `watch` told of each draw of a picture of the screen's size, now and then; 0 when it cannot.
pub(super) fn watch(watch: impl ScreenWatch + 'static) -> u64 {
    let wanted = Wanted {
        width: SIZE.0,
        height: SIZE.1,
        read: Some(SPOT),
        every: EVERY,
    };
    screens::watch(wanted, Arc::new(watch))
}

/// Shows what the app that just opened paints on the phone's screen until [`hide`].
pub(super) fn show() {
    clear();
    let watcher = watch(Watch);
    if watcher == 0 {
        tracing::warn!("phone: the phone's screen cannot be watched");
    }
    *shown() = Some(Shown {
        watcher,
        waiting: None,
    });
}

fn dark() -> Box<dyn Memory> {
    let mut picture = screens::memory(Paint::bytes(ALL, 0));
    for pixel in picture.bytes_mut().as_chunks_mut::<4>().0 {
        *pixel = DARK;
    }
    picture
}

/// Shows nothing of the app before app `id`, which is open.
pub(super) fn darken(id: u32) {
    lay(id, dark());
}

/// Shows nothing of an app any more: the phone turns upright.
pub(super) fn hide() {
    super::turn::want(false);
    clear();
}

fn clear() {
    // Outside the lock: it waits for a read being handed over, which takes the lock.
    let gone = shown().take();
    if let Some(gone) = gone {
        screens::unwatch(gone.watcher);
    }
}

/// Another app has the screen: [`painted`] is about it from now on.
pub(super) fn started() {
    PAINTED.store(false, Ordering::Release);
}

pub(super) fn painted() -> bool {
    PAINTED.load(Ordering::Acquire)
}

/// Whether what the open app painted is on the phone's screen.
pub(super) fn covers() -> bool {
    painted() && shown().as_ref().is_some_and(|s| s.waiting.is_none())
}

/// Lays `rgba`, a picture as wide as the screen is high, on the screen for the phone on its side:
/// its left is at the phone's top.
fn turned(rgba: &[u8], screen: &mut [u8]) {
    /// Rows of the screen at a time: each is a column of the picture, one cache line for all.
    const STRIP: usize = 16;
    let (width, height) = (SIZE.0 as usize, SIZE.1 as usize);
    let from = rgba.as_chunks::<4>().0;
    let rows = screen.as_chunks_mut::<4>().0.chunks_mut(width * STRIP);
    for (strip, rows) in rows.enumerate() {
        for line in (0..width).step_by(STRIP) {
            for (row, pixels) in rows.chunks_exact_mut(width).enumerate() {
                for (x, pixel) in pixels[line..][..STRIP].iter_mut().enumerate() {
                    *pixel = from[(width - 1 - line - x) * height + strip * STRIP + row];
                }
            }
        }
    }
}

/// Shows app `id`'s `rgba`, now or once the phone's screen is known; false when it is not open.
pub(super) fn paint(id: u32, rgba: &[u8]) -> bool {
    if rgba.len() != ALL.bytes() {
        return false;
    }
    let mut picture = screens::memory(Paint::bytes(ALL, 0));
    if super::apps::landscape(id) {
        turned(rgba, picture.bytes_mut());
    } else {
        picture.bytes_mut().copy_from_slice(rgba);
    }
    let laid = lay(id, picture);
    if laid {
        PAINTED.store(true, Ordering::Release);
    }
    laid
}

fn lay(id: u32, picture: Box<dyn Memory>) -> bool {
    let mut shown = shown();
    // Asked under the lock: a late picture of the app before never covers this one's.
    let (app, screen) = super::open_apps(|o| (o.app(), o.screen()));
    let Some(shown) = shown.as_mut().filter(|_| app == Some(id)) else {
        return false;
    };
    match screen {
        Some(screen) => {
            shown.waiting = None;
            screens::paint(shown.watcher, screen, ALL, Some((picture, style(app))))
        }
        None => {
            shown.waiting = Some(picture);
            true
        }
    }
}

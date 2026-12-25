//! The open app's picture on the phone's screen, which the title draws as a picture of one size.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use super::lock;
use super::state::is_window;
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

/// A window is laid over the home, an app in place of it.
fn style(app: Option<u32>) -> Style {
    Style {
        blend: app.is_some_and(is_window),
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
    hide();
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

pub(super) fn hide() {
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

/// Shows app `id`'s `rgba`, now or once the phone's screen is known; false when it is not open.
pub(super) fn paint(id: u32, rgba: &[u8]) -> bool {
    if rgba.len() != ALL.bytes() {
        return false;
    }
    let mut picture = screens::memory(Paint::bytes(ALL, 0));
    picture.bytes_mut().copy_from_slice(rgba);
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

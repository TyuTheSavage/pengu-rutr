//! The screens table (ABI v1.4): one mod's watchers and paints, served by [`pengvin_gpu::screens`].

use std::sync::Arc;
use super::callbacks::{Callbacks, HookKind};
use std::time::Duration;

use pengvin_mod::screens::{ScreenPaint, ScreenPoint, ScreenReadFn, ScreenWatcher, ScreensApi};

use pengvin_gpu::screens::{self, Paint, Point, Rect, ScreenWatch, Style, Wanted};

/// A mod's read callback, copied out of its watcher at `watch`.
struct Ffi {
    calls: Arc<Callbacks>,
    on_read: Option<ScreenReadFn>,
    user: usize,
}

// The callback's thread safety and its not unwinding are the mod's side of the table's contract.
impl ScreenWatch for Ffi {
    fn read(&self, screen: u64, rgba: &[u8]) {
        if let (Some(on_read), Some(_call)) = (self.on_read, self.calls.enter()) {
            // SAFETY: the pixels are lent for this call only.
            unsafe { on_read(self.user, screen, rgba.as_ptr(), rgba.len()) }
        }
    }
}

// A grown struct needs a read of only the fields a mod's `size` covers.
const _: () = assert!(size_of::<ScreenWatcher>() == ScreenWatcher::SIZE_V1_4 as usize);
const _: () = assert!(size_of::<ScreenPaint>() == ScreenPaint::SIZE_V1_4 as usize);

/// One mod's watchers: the only handles it may use, all removed when it closes.
#[derive(Default)]
pub(super) struct Watchers(pub(super) Arc<Callbacks>);

impl Watchers {
    /// The table, its `ctx` this owner, which must stay where it is while the table is in use.
    pub(super) fn api(&self) -> ScreensApi {
        ScreensApi {
            ctx: std::ptr::from_ref(self) as usize,
            watch,
            unwatch,
            paint,
        }
    }

    /// Removes every watcher the mod has, and refuses it new ones.
    pub(super) fn close(&self) {
        for handle in self.0.close(HookKind::Screen) {
            screens::unwatch(handle);
        }
    }
}

/// The owner a table's `ctx` names.
///
/// # Safety
/// `ctx` is 0 or a `Watchers` that [`Watchers::api`] made the table from, still in place.
unsafe fn owner<'a>(ctx: usize) -> Option<&'a Watchers> {
    // SAFETY: as the caller promises.
    (ctx != 0).then(|| unsafe { &*(ctx as *const Watchers) })
}

/// Registers a copy of the mod's watcher. 0 if it is null, its `size` is below v1.4's, the mod has
/// closed, or the registry refuses it; a larger `size` from a newer mod is accepted and only the
/// v1.4 fields read.
unsafe extern "C" fn watch(ctx: usize, watcher: *const ScreenWatcher, user: usize) -> u64 {
    // SAFETY: the table's `ctx`.
    let Some(owner) = (unsafe { owner(ctx) }) else {
        return 0;
    };
    if watcher.is_null() {
        return 0;
    }
    // SAFETY: the mod lends a table that starts with its `size`, for this call only.
    let size = unsafe { watcher.cast::<u32>().read_unaligned() };
    if size < ScreenWatcher::SIZE_V1_4 {
        return 0;
    }
    // SAFETY: `size` says the v1.4 fields are there; they are copied before returning.
    let w = unsafe { watcher.read_unaligned() };
    let read = Rect {
        x: w.read_x,
        y: w.read_y,
        width: w.read_width,
        height: w.read_height,
    };
    let wanted = Wanted {
        width: w.width,
        height: w.height,
        read: (w.read_width != 0).then_some(read),
        every: Duration::from_millis(u64::from(w.read_every_ms)),
    };
    owner.0.register(HookKind::Screen, || {
        screens::watch(wanted, Arc::new(Ffi { calls: owner.0.clone(), on_read: w.on_read, user }))
    })
}

/// Removes one of the mod's own watchers. The mod's list is let go before the registry waits for
/// the watcher's reads in flight, so a read callback can still use the mod's other watchers.
unsafe extern "C" fn unwatch(ctx: usize, handle: u64) -> bool {
    // SAFETY: the table's `ctx`.
    let Some(owner) = (unsafe { owner(ctx) }) else {
        return false;
    };
    owner.0.remove(HookKind::Screen, handle) && screens::unwatch(handle)
}

/// Copies the mod's pixels into memory the card reads and hands them to the registry. False if
/// the handle is not the mod's, `paint` is null, its `size` is below v1.4's or its `stride` short
/// of a row, or the registry refuses it, which it is asked before anything is copied.
unsafe extern "C" fn paint(ctx: usize, handle: u64, paint: *const ScreenPaint) -> bool {
    // SAFETY: the table's `ctx`.
    if paint.is_null() || !unsafe { owner(ctx) }.is_some_and(|o| o.0.owns(HookKind::Screen, handle)) {
        return false;
    }
    // SAFETY: the mod lends a table that starts with its `size`, for this call only.
    let size = unsafe { paint.cast::<u32>().read_unaligned() };
    if size < ScreenPaint::SIZE_V1_4 {
        return false;
    }
    // SAFETY: `size` says the v1.4 fields are there.
    let p = unsafe { paint.read_unaligned() };
    let rect = Rect {
        x: p.x,
        y: p.y,
        width: p.width,
        height: p.height,
    };
    if p.width == 0 || p.pixels.is_null() {
        return screens::paint(handle, p.screen, rect, None);
    }
    let row = p.width as usize * 4;
    if (p.stride as usize) < row {
        return false;
    }
    let count = p.when_count as usize;
    if count > screens::MOST_POINTS || (count > 0 && p.when.is_null()) {
        return false;
    }
    let when: Box<[Point]> = if count == 0 {
        Box::new([])
    } else {
        // SAFETY: the mod lends `when_count` points, checked against the cap above.
        unsafe { std::slice::from_raw_parts(p.when, count) }
            .iter()
            .map(
                |&ScreenPoint {
                     x,
                     y,
                     colour,
                     tolerance,
                 }| Point {
                    x,
                    y,
                    colour,
                    tolerance,
                },
            )
            .collect()
    };
    let style = Style {
        blend: p.flags & ScreenPaint::BLEND != 0,
        when,
        needed: p.when_needed,
    };
    if !screens::may_paint(handle, rect, &style) {
        return false;
    }
    let mut memory = screens::memory(Paint::bytes(rect, style.when.len()));
    let (pixels, points) = memory.bytes_mut().split_at_mut(rect.bytes());
    for (y, line) in pixels.chunks_exact_mut(row).enumerate() {
        // SAFETY: the mod lends `height` rows of `width` pixels, `stride` bytes apart, and the
        // registry has checked that `height` rows of `row` bytes fit within its limits.
        let from = unsafe { std::slice::from_raw_parts(p.pixels.add(y * p.stride as usize), row) };
        line.copy_from_slice(from);
    }
    screens::write_points(points, &style.when);
    screens::paint(handle, p.screen, rect, Some((memory, style)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A watcher of `width` x 9. The registry is process-wide, so each test watches a width no
    /// other test uses.
    fn watcher(size: u32, width: u32) -> ScreenWatcher {
        ScreenWatcher {
            size,
            width,
            height: 9,
            read_x: 0,
            read_y: 0,
            read_width: 0,
            read_height: 0,
            read_every_ms: 0,
            on_read: None,
        }
    }

    /// What a read callback of the test below needs: the mod's table, its other watcher, and
    /// where to say how its paint went.
    struct Reading {
        ctx: usize,
        other: std::sync::atomic::AtomicU64,
        first: std::sync::atomic::AtomicU64,
        started: std::sync::mpsc::SyncSender<()>,
        painted: std::sync::mpsc::SyncSender<bool>,
    }

    /// Once its watcher is being removed, paints with the mod's other watcher.
    unsafe extern "C" fn paint_while_removed(user: usize, _: u64, _: *const u8, _: usize) {
        // SAFETY: the test lends its `Reading` for as long as reads can come.
        let reading = unsafe { &*(user as *const Reading) };
        let _ = reading.started.send(());
        let first = reading.first.load(std::sync::atomic::Ordering::Acquire);
        let whole = Rect {
            x: 0,
            y: 0,
            width: 1,
            height: 1,
        };
        while screens::may_paint(first, whole, &Style::default()) {
            std::thread::yield_now();
        }
        let stop = ScreenPaint {
            size: ScreenPaint::SIZE_V1_4,
            x: 0,
            y: 0,
            width: 0,
            height: 0,
            stride: 0,
            screen: 0,
            pixels: std::ptr::null(),
            flags: 0,
            when_needed: 0,
            when_count: 0,
            when: std::ptr::null(),
        };
        let other = reading.other.load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: the mod's live table and a live paint.
        let _ = reading
            .painted
            .send(unsafe { super::paint(reading.ctx, other, &stop) });
    }

    #[test]
    fn a_read_callback_paints_while_its_watcher_is_removed() {
        // Leaked: should the two wait on each other, the threads still hold them as the test
        // fails.
        let mine: &'static Watchers = Box::leak(Box::new(Watchers::default()));
        let ctx = mine.api().ctx;
        let (started, on_start) = std::sync::mpsc::sync_channel(1);
        let (painted, on_paint) = std::sync::mpsc::sync_channel(1);
        let reading: &'static Reading = Box::leak(Box::new(Reading {
            ctx,
            other: 0.into(),
            first: 0.into(),
            started,
            painted,
        }));
        let mut wanted = watcher(ScreenWatcher::SIZE_V1_4, 203);
        wanted.on_read = Some(paint_while_removed);
        let user = std::ptr::from_ref(reading) as usize;
        // SAFETY: a live watcher and owner; `reading` outlives every read.
        let (first, other) = unsafe { (watch(ctx, &wanted, user), watch(ctx, &wanted, 0)) };
        assert!(first != 0 && other != 0);
        reading
            .first
            .store(first, std::sync::atomic::Ordering::Release);
        reading
            .other
            .store(other, std::sync::atomic::Ordering::Release);
        screens::deliver(first, 1, screens::memory(4));
        on_start.recv().expect("the read reaches the mod");
        // SAFETY: a live owner. It returns once the read callback has.
        let removing = std::thread::spawn(move || unsafe { unwatch(ctx, first) });
        let got = on_paint.recv_timeout(std::time::Duration::from_secs(10));
        assert_eq!(
            got,
            Ok(true),
            "the callback painted with the mod's other watcher"
        );
        assert!(removing.join().expect("unwatch returns"));
        mine.close();
    }
}

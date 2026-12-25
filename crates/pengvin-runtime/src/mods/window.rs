//! ABI v1.6 `window`: the pointer over the title window and the picture it shows. `ctx` is the
//! mod's pinned [`input::Client`].

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use pengvin_gpu::frame::Samples;
use pengvin_mod::window::{SAMPLE_SHOWN_MAX, WindowApi, WindowPoint};

use super::input::Client;

/// How long a sample waits for a present to read before giving up.
const PATIENCE: Duration = Duration::from_secs(1);

/// # Safety
/// `client` must stay pinned and outlive every copy of the returned table.
pub(super) unsafe fn api(client: &Client) -> WindowApi {
    WindowApi {
        ctx: std::ptr::from_ref(client) as usize,
        set_cursor_hidden: set_cursor_hidden_ffi,
        sample_shown: sample_shown_ffi,
    }
}

// SAFETY: `ctx` is a live pinned `Client` address when non-zero.
unsafe fn client<'a>(ctx: usize) -> Option<&'a Client> {
    (ctx != 0).then(|| unsafe { &*(ctx as *const Client) })
}

unsafe extern "C" fn set_cursor_hidden_ffi(ctx: usize, hidden: bool) {
    // SAFETY: the host passes the mod's pinned `Client` as `ctx`.
    if let Some(client) = unsafe { client(ctx) } {
        client.set_cursor_hidden(hidden);
    }
}

/// One caller's points in window pixels and the window size they were checked against, waiting
/// for the next present to read them.
struct Ask {
    points: Vec<[u32; 2]>,
    window: (u32, u32),
    reply: Arc<Reply>,
}

#[derive(Default)]
struct Reply {
    /// `Some` once answered: the RGBA bytes, or `None` when nothing was read.
    rgba: Mutex<Option<Option<Vec<u8>>>>,
    ready: Condvar,
}

impl Reply {
    fn send(&self, rgba: Option<Vec<u8>>) {
        *self.rgba.lock().unwrap_or_else(|e| e.into_inner()) = Some(rgba);
        self.ready.notify_all();
    }

    fn wait(&self, patience: Duration) -> Option<Vec<u8>> {
        let rgba = self.rgba.lock().unwrap_or_else(|e| e.into_inner());
        let (mut rgba, _) = self
            .ready
            .wait_timeout_while(rgba, patience, |rgba| rgba.is_none())
            .unwrap_or_else(|e| e.into_inner());
        rgba.take().flatten()
    }
}

static ASKS: Mutex<Vec<Ask>> = Mutex::new(Vec::new());
/// Set while `ASKS` holds anything, so a present with no ask pays one load.
static ASKED: AtomicBool = AtomicBool::new(false);

/// Hands every waiting ask to the present being prepared, whose title frame is `extent`.
pub(super) fn prepare(samples: &mut Vec<Samples>, extent: Option<(u32, u32)>) {
    if !ASKED.load(Ordering::Acquire) {
        return;
    }
    let asks = {
        let mut asks = ASKS.lock().unwrap_or_else(|e| e.into_inner());
        ASKED.store(false, Ordering::Release);
        std::mem::take(&mut *asks)
    };
    let picture = pengvin_core::picture::shown();
    let window = pengvin_core::picture::window();
    for ask in asks {
        let at = match (extent, picture, window) {
            (Some(frame), Some(picture), Some(window)) if window == ask.window => ask
                .points
                .iter()
                .map(|&point| texel_at(point, window, picture, frame))
                .collect::<Vec<_>>(),
            // The window changed size since the points were checked, or nothing to read.
            _ => {
                ask.reply.send(None);
                continue;
            }
        };
        let texels: Vec<[u32; 2]> = at.iter().flatten().copied().collect();
        if texels.is_empty() {
            ask.reply.send(Some(answer(&at, &[])));
            continue;
        }
        let reply = ask.reply;
        samples.push(Samples::new(
            texels,
            Box::new(move |rgba| reply.send(rgba.map(|rgba| answer(&at, rgba)))),
        ));
    }
}

/// Where window pixel `point` of a `window`-sized window falls in the title's `frame`, the picture
/// covering `picture` (left, top, right, bottom as fractions) of the window; `None` in the bars
/// around it. A pixel goes by its centre.
fn texel_at(point: [u32; 2], window: (u32, u32), picture: [f32; 4], frame: (u32, u32)) -> Option<[u32; 2]> {
    let axis = |at: u32, size: u32, lo: f32, hi: f32, texels: u32| {
        let f = (f64::from(at) + 0.5) / f64::from(size);
        let (lo, hi) = (f64::from(lo), f64::from(hi));
        if f < lo || f >= hi || texels == 0 {
            return None;
        }
        let texel = ((f - lo) / (hi - lo) * f64::from(texels)).floor() as u32;
        Some(texel.min(texels - 1))
    };
    Some([
        axis(point[0], window.0, picture[0], picture[2], frame.0)?,
        axis(point[1], window.1, picture[1], picture[3], frame.1)?,
    ])
}

/// The caller's bytes: each texel read, opaque, in order, and black with alpha 0 for points in
/// the bars. `rgba` holds 4 bytes per `Some` in `at`.
fn answer(at: &[Option<[u32; 2]>], rgba: &[u8]) -> Vec<u8> {
    let mut read = rgba.as_chunks::<4>().0.iter();
    at.iter()
        .flat_map(|texel| match texel.and_then(|_| read.next()) {
            Some(px) => [px[0], px[1], px[2], 0xff],
            None => [0; 4],
        })
        .collect()
}

/// Asks the next present for `points` of a window checked to be `window` in size, waiting at
/// most `patience`.
fn sample(points: Vec<[u32; 2]>, window: (u32, u32), patience: Duration) -> Option<Vec<u8>> {
    let reply = Arc::new(Reply::default());
    {
        let mut asks = ASKS.lock().unwrap_or_else(|e| e.into_inner());
        asks.push(Ask { points, window, reply: reply.clone() });
        ASKED.store(true, Ordering::Release);
    }
    let rgba = reply.wait(patience);
    if rgba.is_none() {
        // Gave up: take the ask back if no present took it.
        let mut asks = ASKS.lock().unwrap_or_else(|e| e.into_inner());
        asks.retain(|ask| !Arc::ptr_eq(&ask.reply, &reply));
        if asks.is_empty() {
            ASKED.store(false, Ordering::Release);
        }
    }
    rgba
}

/// Why a caller may not wait for a present here: it runs on one of the title's threads, or hands
/// the title's work or a present to the GPU, which would then wait for itself.
fn may_wait() -> bool {
    pengvin_loader::title_read::win32_tid() == 0 && !pengvin_gpu::frame::frame_work_here()
}

unsafe extern "C" fn sample_shown_ffi(
    ctx: usize,
    points: *const WindowPoint,
    count: u32,
    out_rgba: *mut u8,
    out_width: *mut u32,
    out_height: *mut u32,
) -> bool {
    // SAFETY: the host passes the mod's pinned `Client` as `ctx`.
    let Some(client) = (unsafe { client(ctx) }) else {
        return false;
    };
    if client.is_closed() || count > SAMPLE_SHOWN_MAX {
        return false;
    }
    if count > 0 && (points.is_null() || !points.is_aligned() || out_rgba.is_null()) {
        return false;
    }
    if (!out_width.is_null() && !out_width.is_aligned()) || (!out_height.is_null() && !out_height.is_aligned()) {
        return false;
    }
    let Some(window) = pengvin_core::picture::window() else {
        return false;
    };
    let rgba = if count == 0 {
        Vec::new()
    } else {
        // SAFETY: checked non-null and aligned; the caller lends `count` points.
        let given = unsafe { std::slice::from_raw_parts(points, count as usize) };
        let Some(points) = in_window(given, window) else {
            return false;
        };
        if !may_wait() {
            return false;
        }
        let Some(rgba) = sample(points, window, PATIENCE) else {
            return false;
        };
        rgba
    };
    // SAFETY: the caller lends `count * 4` writable bytes at `out_rgba` when `count > 0`, and
    // optional aligned `u32`s at `out_width` and `out_height`.
    unsafe {
        if !rgba.is_empty() {
            std::ptr::copy_nonoverlapping(rgba.as_ptr(), out_rgba, rgba.len());
        }
        if !out_width.is_null() {
            out_width.write(window.0);
        }
        if !out_height.is_null() {
            out_height.write(window.1);
        }
    }
    true
}

/// The points as unsigned pixels when all lie inside a `window`-sized window.
fn in_window(points: &[WindowPoint], window: (u32, u32)) -> Option<Vec<[u32; 2]>> {
    points
        .iter()
        .map(|p| {
            let x = u32::try_from(p.x).ok().filter(|&x| x < window.0)?;
            let y = u32::try_from(p.y).ok().filter(|&y| y < window.1)?;
            Some([x, y])
        })
        .collect()
}

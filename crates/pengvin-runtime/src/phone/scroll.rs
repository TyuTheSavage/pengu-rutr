//! The home screen's rows past those on the grid: the arrows that scroll to them, and the bar under
//! the apps that shows there are more.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard};

use pengvin_canvas::ModCanvas;
use pengvin_gpu::screens::{self, Memory, Paint, Rect, ScreenWatch, Style};
use pengvin_mod::overlay::Overlay;

use super::desk::Rows;
use super::lock;
use super::open::{DOWN, LEFT, RIGHT, UP};
use super::{COLUMNS, HOME_GONE, SCREEN, now_ms, screen};

/// The bar's place on the phone's screen: under the ring of the last row's apps and over the name.
const BAR: Rect = Rect {
    x: 208,
    y: 796,
    width: 96,
    height: 40,
};

const MIDDLE: (f32, f32) = (256.0, 816.0);
/// From the bar's middle to an arrow's, and half of an arrow's size.
const ASIDE: f32 = 16.0;
const ARROW: (f32, f32) = (8.0, 6.0);
const FIELD: (f32, f32) = (76.0, 30.0);
const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
const FAINT: [f32; 4] = [1.0, 1.0, 1.0, 0.25];
const DARK: [f32; 4] = [0.06, 0.07, 0.09, 0.62];

/// The arrows the title must not have while the tile at `slot` has the focus: the home goes on that
/// way, or the tile is on the last row and the title would go sideways to the last one. From the row
/// before a short one that is where down goes.
pub(super) fn past(slot: usize, rows: Rows) -> u8 {
    if !rows.above && !rows.below {
        return 0;
    }
    let last_row = slot / COLUMNS == rows.tiles.saturating_sub(1) / COLUMNS;
    let down = if last_row || slot + COLUMNS >= rows.tiles && rows.below {
        DOWN
    } else {
        0
    };
    let up = if slot < COLUMNS && rows.above { UP } else { 0 };
    let left = if slot == 0 && rows.above { LEFT } else { 0 };
    let right = if slot + 1 == rows.tiles && rows.below {
        RIGHT
    } else {
        0
    };
    down | up | left | right
}

/// Whether the home goes on above what shows, and below.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Bar {
    above: bool,
    below: bool,
}

#[derive(Default)]
struct State {
    bar: Bar,
    /// 0 while the bar does not show.
    watcher: u64,
    /// The phone's screen: the first drawn since the bar shows; and what is painted on it.
    screen: Option<u64>,
    painted: Option<Bar>,
}

static STATE: LazyLock<Mutex<State>> = LazyLock::new(Mutex::default);
/// When the home last had the bar on it, as [`now_ms`] says.
static SEEN: AtomicU64 = AtomicU64::new(0);

fn state() -> MutexGuard<'static, State> {
    lock(&STATE)
}

pub(super) struct Watch;

impl ScreenWatch for Watch {
    /// The phone's screen was drawn: paints the bar when it is another than it was.
    fn read(&self, screen: u64, _: &[u8]) {
        let mut state = state();
        // The last one can come while it is being hidden.
        if state.watcher == 0 || *state.screen.get_or_insert(screen) != screen {
            return;
        }
        // The script can stop with the home still up, as when the title is paused.
        let gone = now_ms().saturating_sub(SEEN.load(Ordering::Acquire)) >= HOME_GONE;
        let wanted = (!gone).then_some(state.bar);
        if state.painted == wanted {
            return;
        }
        let style = Style {
            blend: true,
            ..Style::default()
        };
        let paint = wanted.map(|bar| (picture(bar), style));
        screens::paint(state.watcher, screen, BAR, paint);
        state.painted = wanted;
    }
}

/// The home shows `rows`, each frame; it needs no bar when those are all.
pub(super) fn show(rows: Rows) {
    if !rows.above && !rows.below {
        return hide();
    }
    SEEN.store(now_ms(), Ordering::Release);
    let mut state = state();
    state.bar = Bar {
        above: rows.above,
        below: rows.below,
    };
    if state.watcher == 0 {
        state.watcher = screen::watch(Watch);
    }
}

/// The home is not on the screen, or all of it shows.
pub(super) fn hide() {
    let gone = {
        let mut state = state();
        (state.screen, state.painted) = (None, None);
        std::mem::take(&mut state.watcher)
    };
    // Outside the lock: it waits for a read being handed over, which takes the lock.
    if gone != 0 {
        screens::unwatch(gone);
    }
}

/// The bar's pixels.
fn picture(bar: Bar) -> Box<dyn Memory> {
    let mut memory = screens::memory(Paint::bytes(BAR, 0));
    memory.bytes_mut().copy_from_slice(&pixels(bar));
    memory
}

fn pixels(bar: Bar) -> Vec<u8> {
    let mut rgba = vec![0; BAR.bytes()];
    let mut canvas = ModCanvas::default();
    let Some(frame) = canvas.render(SCREEN, |o| draw(o, bar)) else {
        return rgba;
    };
    let across = frame.size.0.max(1) as usize;
    for (y, row) in (frame.origin.1..).zip(frame.pixels.chunks_exact(across)) {
        for (x, &[r, g, b, a]) in (frame.origin.0..).zip(row) {
            let (left, top) = (x.wrapping_sub(BAR.x), y.wrapping_sub(BAR.y));
            if a == 0 || left >= BAR.width || top >= BAR.height {
                continue;
            }
            // The canvas has its alpha in its colours already; the screen's paints do not.
            let whole = |c: u8| (u32::from(c) * 255 / u32::from(a)).min(255) as u8;
            let at = (top * BAR.width + left) as usize * 4;
            rgba[at..at + 4].copy_from_slice(&[whole(r), whole(g), whole(b), a]);
        }
    }
    rgba
}

fn draw(o: &Overlay, bar: Bar) {
    let (x, y) = MIDDLE;
    let (width, height) = FIELD;
    let (left, top) = (x - width / 2.0, y - height / 2.0);
    o.rect(left, top, width, height, DARK, height / 2.0);
    let (half, tall) = ARROW;
    for (there, x, way) in [(bar.above, x - ASIDE, -1.0), (bar.below, x + ASIDE, 1.0)] {
        let (foot, tip) = (y - way * tall, y + way * tall);
        let colour = if there { WHITE } else { FAINT };
        o.triangle(x - half, foot, x + half, foot, x, tip, colour);
    }
}

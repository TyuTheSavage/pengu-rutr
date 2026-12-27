//! The home screen's rows past those on the grid: the arrows that scroll to them. And what is painted
//! on the title's own home: the bar under the apps that shows there are more, and the hints at the
//! foot.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard};

use pengvin_canvas::ModCanvas;
use pengvin_gpu::screens::{self, Memory, Paint, Rect, ScreenWatch, Style};
use pengvin_mod::overlay::Overlay;

use super::desk::Rows;
use super::hint::{self, Hints};
use super::lock;
use super::open::{DOWN, LEFT, RIGHT, UP};
use super::shape::{Pen, UPRIGHT};
use super::{COLUMNS, HOME_GONE, SCREEN, now_ms, screen};

/// The place of the hints on the phone's screen, at the foot; and from where to where they go, and
/// their middle.
pub(super) const FOOT: Rect = Rect {
    x: 24,
    y: 948,
    width: 464,
    height: 48,
};
const HINTS: [f32; 3] = [38.0, 474.0, 972.0];
/// With the bar, which is under the ring of the last row's apps and over the name: there is one paint
/// to a screen.
const TOP: u32 = 796;
pub(super) const BOTH: Rect = Rect {
    y: TOP,
    height: FOOT.y + FOOT.height - TOP,
    ..FOOT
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

/// What is painted on the home.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Marks {
    bar: Option<Bar>,
    hints: Hints,
}

impl Marks {
    /// The part of the screen they take.
    fn place(self) -> Rect {
        if self.bar.is_some() { BOTH } else { FOOT }
    }
}

#[derive(Default)]
struct State {
    marks: Marks,
    /// 0 while there are none.
    watcher: u64,
    /// The phone's screen: the first drawn since there are any; and what is painted on it.
    screen: Option<u64>,
    painted: Option<Marks>,
}

static STATE: LazyLock<Mutex<State>> = LazyLock::new(Mutex::default);
/// When the home last had them on it, as [`now_ms`] says.
static SEEN: AtomicU64 = AtomicU64::new(0);

fn state() -> MutexGuard<'static, State> {
    lock(&STATE)
}

pub(super) struct Watch;

impl ScreenWatch for Watch {
    /// The phone's screen was drawn: paints the marks when they are others than they were.
    fn read(&self, screen: u64, _: &[u8]) {
        let mut state = state();
        // The last one can come while it is being hidden.
        if state.watcher == 0 || *state.screen.get_or_insert(screen) != screen {
            return;
        }
        // The script can stop with the home still up, as when the title is paused.
        let gone = now_ms().saturating_sub(SEEN.load(Ordering::Acquire)) >= HOME_GONE;
        let wanted = (!gone).then_some(state.marks);
        if state.painted == wanted {
            return;
        }
        let style = Style {
            blend: true,
            ..Style::default()
        };
        let place = wanted.unwrap_or_default().place();
        let paint = wanted.map(|marks| (picture(marks), style));
        screens::paint(state.watcher, screen, place, paint);
        state.painted = wanted;
    }
}

/// The home shows `rows`, each frame, and has the `hints`. It needs no bar when those rows are all.
pub(super) fn show(rows: Rows, hints: Hints) {
    let bar = Bar {
        above: rows.above,
        below: rows.below,
    };
    let marks = Marks {
        bar: (bar != Bar::default()).then_some(bar),
        hints,
    };
    SEEN.store(now_ms(), Ordering::Release);
    let mut state = state();
    state.marks = marks;
    if state.watcher == 0 {
        state.watcher = screen::watch(Watch);
    }
}

/// The home is not on the screen, or has no use for them.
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

/// The pixels of their place.
fn picture(marks: Marks) -> Box<dyn Memory> {
    let mut memory = screens::memory(Paint::bytes(marks.place(), 0));
    memory.bytes_mut().copy_from_slice(&pixels(marks));
    memory
}

fn pixels(marks: Marks) -> Vec<u8> {
    let place = marks.place();
    let mut rgba = vec![0; place.bytes()];
    let mut canvas = ModCanvas::default();
    let Some(frame) = canvas.render(SCREEN, |o| {
        if let Some(bar) = marks.bar {
            draw(o, bar);
        }
        hint::draw(&Pen::new(&UPRIGHT, o), marks.hints, &hint::LEFT, HINTS);
    }) else {
        return rgba;
    };
    let across = frame.size.0.max(1) as usize;
    for (y, row) in (frame.origin.1..).zip(frame.pixels.chunks_exact(across)) {
        for (x, &[r, g, b, a]) in (frame.origin.0..).zip(row) {
            let (left, top) = (x.wrapping_sub(place.x), y.wrapping_sub(place.y));
            if a == 0 || left >= place.width || top >= place.height {
                continue;
            }
            // The canvas has its alpha in its colours already; the screen's paints do not.
            let whole = |c: u8| (u32::from(c) * 255 / u32::from(a)).min(255) as u8;
            let at = (top * place.width + left) as usize * 4;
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

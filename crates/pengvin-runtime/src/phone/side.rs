//! The home screen of the phone on its side: every tile on wide rows, the name of the one selected
//! under them, and over them the weather, the clock and how many reminders there are.

use std::sync::LazyLock;

use super::draw::{WHITE, fitted, icon, text};
use super::folder::{Entry, Inside, Page, Spot};
use super::hint::{self, Hints};
use super::layout::Tile;
use super::shape::Pen;
use super::{DOWN, Icon, UP};

pub(super) const COLUMNS: usize = 7;
pub(super) const ROWS: usize = 3;

/// Units to the millimeter on the phone.
const MM: f32 = 896.0 / 137.4;
/// The bar's middle, from the top.
const BAR: f32 = 5.6 * MM;
/// The rows are between these.
const TOP: f32 = 11.2 * MM;
const FOOT: f32 = 512.0 - 10.6 * MM;
const MARGIN: f32 = 4.0 * MM;
const ICON: f32 = 12.8 * MM;
/// The name's middle.
const NAMED: f32 = 512.0 - 5.6 * MM;

const PILL: [f32; 4] = [0.055, 0.066, 0.095, 0.8];
const DIM: [f32; 4] = [0.0, 0.0, 0.0, 0.43];
const MARK: [f32; 4] = [0.9, 0.12, 0.16, 1.0];

/// A tile of the home.
#[derive(Clone)]
pub(super) struct Item {
    pub entry: Entry,
    /// What the pill says of it in place of its name.
    pub says: Option<String>,
    /// The mark of something new.
    pub mark: bool,
}

/// What the bar at the top says; what is not known is left out.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Status {
    /// The key of the title's picture of it, and how warm it is.
    pub weather: Option<(u64, String)>,
    pub clock: String,
    /// How many there are.
    pub reminders: usize,
}

#[derive(Clone, Default)]
pub(super) struct Home {
    pub items: Vec<Item>,
    pub spot: Spot,
    /// The reminders are selected rather than a tile.
    pub bar: bool,
    pub status: Status,
    pub hints: Hints,
}

impl Home {
    pub(super) fn selected(&self) -> Option<&Item> {
        self.items.get(self.spot.at).filter(|_| !self.bar)
    }

    pub(super) fn moved(&mut self, press: u8) {
        match press {
            DOWN if self.bar => self.bar = false,
            _ if self.bar => {}
            UP if self.spot.at < COLUMNS && self.status.reminders != 0 => self.bar = true,
            _ => self.spot = self.spot.moved(press, self.items.len(), COLUMNS, ROWS),
        }
    }

    /// Selects `tile`, if it is there.
    pub(super) fn select(&mut self, tile: Tile) {
        if let Some(at) = self.items.iter().position(|i| i.entry.app == tile) {
            self.spot.at = at;
        }
        self.bar = false;
        self.fit();
    }

    /// The tiles are `items` now; the one selected stays so, or the one now in its place.
    pub(super) fn set(&mut self, items: Vec<Item>) {
        let was = self.items.get(self.spot.at).map(|i| i.entry.app);
        self.items = items;
        let at = |i: &Item| Some(i.entry.app) == was;
        self.spot.at = self.items.iter().position(at).unwrap_or(self.spot.at);
        self.fit();
    }

    fn fit(&mut self) {
        self.spot = self.spot.moved(0, self.items.len(), COLUMNS, ROWS);
    }
}

/// The home itself; under a window it is dimmed, and nothing on it is selected.
pub(super) fn draw(o: &Pen, now: &Inside) {
    let home = &now.home;
    let under = !matches!(now.page(), Some(Page::Side));
    o.fall(13.0 * MM, [0.0, 0.0, 0.0, 0.47]);
    draw_bar(o, home, home.bar && !under);
    let step = (
        (o.shape.size.0 - 2.0 * MARGIN) / COLUMNS as f32,
        (FOOT - TOP) / ROWS as f32,
    );
    let shown = home.items.iter().enumerate();
    let shown = shown.skip(home.spot.top * COLUMNS).take(ROWS * COLUMNS);
    for (i, item) in shown {
        let (column, row) = (i % COLUMNS, i / COLUMNS - home.spot.top);
        let x = MARGIN + (column as f32 + 0.5) * step.0;
        let y = TOP + (row as f32 + 0.5) * step.1;
        icon(o, &item.entry, (x, y), ICON);
        if item.mark {
            let by = ICON * 0.36;
            o.circle(x - by, y - by, 1.6 * MM, WHITE, 0.0);
            o.circle(x - by, y - by, 1.3 * MM, MARK, 0.0);
        }
        if i == home.spot.at && !home.bar && !under {
            o.circle(x, y, ICON / 2.0 + 1.3 * MM, WHITE, 0.6 * MM);
        }
    }
    draw_scroll(o, home);
    let aside = MARGIN + 1.0 * MM;
    let at = [aside, o.shape.size.0 - aside, NAMED];
    hint::draw(o, home.hints, &hint::RIGHT, at);
    if under {
        o.rect(0.0, 0.0, o.shape.size.0, o.shape.size.1, DIM, 0.0);
        return;
    }
    let name = match home.bar {
        true => Some("Reminders"),
        false => home
            .selected()
            .map(|i| i.says.as_deref().unwrap_or(&i.entry.name)),
    };
    if let Some(name) = name {
        let scale = o.text_scale(0.0225);
        let name = fitted(o, name, scale, 60.0 * MM);
        let (middle, wide) = (o.shape.size.0 / 2.0, o.measure(&name, scale).0 + 7.0 * MM);
        let tall = 6.6 * MM;
        let (left, top) = (middle - wide / 2.0, NAMED - tall / 2.0);
        o.rect(left, top, wide, tall, PILL, tall / 2.0);
        text(o, middle, NAMED, &name, scale, WHITE, 1);
    }
}

/// Where the rows that show are among all, at the right edge.
fn draw_scroll(o: &Pen, home: &Home) {
    let rows = home.items.len().div_ceil(COLUMNS);
    if rows <= ROWS {
        return;
    }
    let (x, wide) = (o.shape.size.0 - 1.9 * MM, 0.9 * MM);
    let (top, tall) = (TOP + 2.0 * MM, FOOT - TOP - 4.0 * MM);
    o.rect(x, top, wide, tall, [1.0, 1.0, 1.0, 0.25], wide / 2.0);
    let part = tall / rows as f32;
    let (y, shown) = (top + home.spot.top as f32 * part, ROWS as f32 * part);
    o.rect(x, y, wide, shown, [1.0, 1.0, 1.0, 0.9], wide / 2.0);
}

fn draw_bar(o: &Pen, home: &Home, chosen: bool) {
    let status = &home.status;
    let (large, wide) = (o.text_scale(0.0265), o.shape.size.0);
    if let Some((key, warm)) = &status.weather {
        let side = 6.0 * MM;
        let mut x = MARGIN + 1.0 * MM;
        if let Some(picture) = super::draw::title_icon(*key, (side * o.shape.scale) as u32)
            && o.image(&picture, (x + side / 2.0, BAR), (side, side))
        {
            x += side + 1.0 * MM;
        }
        text(o, x, BAR, warm, large, WHITE, 0);
    }
    text(o, wide / 2.0, BAR, &status.clock, large, WHITE, 1);
    if status.reminders == 0 {
        return;
    }
    // A bell and how many there are.
    let count = status.reminders.min(99).to_string();
    let tall = 6.8 * MM;
    let long = o.measure(&count, large).0 + 11.4 * MM;
    let (left, top) = (wide - MARGIN - long, BAR - tall / 2.0);
    o.rect(left, top, long, tall, PILL, tall / 2.0);
    if chosen {
        o.outline([left, top, long, tall], WHITE, tall / 2.0, 0.6 * MM);
    }
    let side = 4.4 * MM;
    o.image(&BELL, (left + 5.0 * MM, BAR), (side, side));
    text(o, left + long - 3.2 * MM, BAR, &count, large, WHITE, 2);
}

/// A white bell.
static BELL: LazyLock<Icon> = LazyLock::new(|| {
    super::draw::square(64, |x, y| {
        // From the middle, in 32 parts to each side.
        let edge = |far: f32| (0.5 - far).clamp(0.0, 1.0);
        let wide = match y {
            y if y < -8.0 => (14f32.powi(2) - (y + 8.0).powi(2)).max(0.0).sqrt(),
            y if y < 8.0 => 14.0 + (y + 8.0) * 0.12,
            _ => 16.0 + (y - 8.0) * 0.9,
        };
        let body = edge((x.abs() - wide).max(y - 15.0).max(-23.0 - y));
        let clapper = edge(x.hypot(y - 18.0) - 6.0) * edge(18.0 - y);
        let knob = edge(x.hypot(y + 23.0) - 3.5);
        [255.0, 255.0, 255.0, body.max(clapper).max(knob) * 255.0]
    })
});

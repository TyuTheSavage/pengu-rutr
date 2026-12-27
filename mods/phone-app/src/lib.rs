//! An app on the phone with a list of things to do: each adds, changes or removes another app, or
//! turns the phone.

use std::sync::{Arc, Mutex, MutexGuard, Weak};

use pengvin_mod::phone::{
    App, Listing, PRESS_ACCEPT, PRESS_BACK, PRESS_DOWN, PRESS_UP, PhoneApp, PhoneTile, SCREEN_HEIGHT, SCREEN_WIDTH,
};
use pengvin_mod::{Host, LogLevel, NativeMod, declare_mod};

const WIDTH: usize = SCREEN_WIDTH as usize;
const HEIGHT: usize = SCREEN_HEIGHT as usize;
const ICON: usize = 128;

type Colour = [u8; 3];
const GROUND: Colour = [20, 22, 32];
const ROW: Colour = [46, 52, 74];
const CHOSEN: Colour = [32, 128, 196];
const TEXT: Colour = [240, 242, 248];
const COLOURS: [Colour; 3] = [[28, 120, 84], [150, 60, 90], [110, 84, 170]];

struct PhoneExample;

impl NativeMod for PhoneExample {
    fn init(host: Host) -> Result<Self, String> {
        let app = Arc::new_cyclic(|me| List { host, me: me.clone(), state: Mutex::default() });
        let id = app.add(PhoneApp::ROTATES).ok_or("the phone takes no apps")?;
        app.state().id = id;
        Ok(Self)
    }
}

#[derive(Default)]
struct State {
    id: u32,
    at: usize,
    second: Option<u32>,
    locked: bool,
    marked: bool,
    shortcut: Option<u32>,
    landscape: bool,
}

struct List {
    host: Host,
    me: Weak<List>,
    state: Mutex<State>,
}

impl List {
    /// Adds this app, or changes it once it is there.
    fn add(&self, flags: u32) -> Option<u32> {
        let icon = icon(CHOSEN);
        let listing = Listing {
            key: "list",
            name: "Example",
            icon: Some((ICON as u32, ICON as u32, &icon)),
            flags,
            ..Listing::default()
        };
        self.host.phone().add(&listing, self.me.upgrade()?)
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn paint(&self) {
        let state = self.state();
        let there = state.second.is_some();
        let rows = [
            if there { "REMOVE SECOND APP" } else { "ADD SECOND APP" },
            if state.locked { "UNLOCK IT" } else { "LOCK IT" },
            if state.marked { "UNMARK IT" } else { "MARK IT" },
            if state.shortcut.is_some() { "REMOVE SHORTCUT" } else { "ADD SHORTCUT" },
            "TURN THE PHONE",
        ];
        let (mut picture, title, top, step) = match state.landscape {
            true => (Picture::new(GROUND, HEIGHT), 30, 100, 80),
            false => (Picture::new(GROUND, WIDTH), 130, 280, 120),
        };
        picture.text("EXAMPLE", 60, title, 7);
        for (row, text) in rows.into_iter().enumerate() {
            let (y, high) = (top + row * step, step * 4 / 5);
            picture.fill([32, y, picture.width - 64, high], if row == state.at { CHOSEN } else { ROW });
            picture.text(text, 60, y + high / 2 - 14, 4);
        }
        self.host.phone().paint(state.id, &picture.rgba);
    }

    /// Chooses the row `by` rows down.
    fn go(&self, by: i32) {
        let mut state = self.state();
        state.at = state.at.saturating_add_signed(by as isize).min(4);
    }

    fn act(&self) {
        let phone = self.host.phone();
        let mut state = self.state();
        match (state.at, state.second) {
            (4, _) => {
                state.landscape ^= true;
                // The phone is as the app says until the player can turn it again.
                self.add(if state.landscape { PhoneApp::LANDSCAPE } else { 0 });
                self.add(PhoneApp::ROTATES);
            }
            (0, None) => {
                let icon = icon(COLOURS[0]);
                let listing = Listing {
                    key: "second",
                    name: "Second",
                    icon: Some((ICON as u32, ICON as u32, &icon)),
                    ..Listing::default()
                };
                let app = Arc::new(Second { host: self.host, state: Mutex::default() });
                state.second = phone.add(&listing, app.clone());
                app.state.lock().unwrap_or_else(|e| e.into_inner()).0 = state.second.unwrap_or(0);
                (state.locked, state.marked) = (false, false);
            }
            (0, Some(id)) => {
                phone.remove(id);
                (state.second, state.locked, state.marked) = (None, false, false);
            }
            (1 | 2, Some(id)) => {
                match state.at {
                    1 => state.locked ^= true,
                    _ => state.marked ^= true,
                }
                let locked = if state.locked { PhoneApp::LOCKED } else { 0 };
                phone.mark(id, locked | if state.marked { PhoneApp::MARK } else { 0 });
            }
            (3, _) => {
                if let Some(id) = state.shortcut.take() {
                    phone.remove(id);
                    return;
                }
                let tiles = phone.tiles();
                let Some(first) = tiles.iter().find(|t| t.flags & (PhoneTile::MOD | PhoneTile::LOCKED) == 0) else {
                    self.host.log(LogLevel::Warn, "the phone has no app to make a shortcut to");
                    return;
                };
                let name = format!("{} Too", first.name());
                let icon = icon(COLOURS[2]);
                let listing = Listing {
                    key: "shortcut",
                    name: &name,
                    icon: Some((ICON as u32, ICON as u32, &icon)),
                    title_app: first.id,
                    ..Listing::default()
                };
                state.shortcut = phone.add(&listing, Arc::new(Shortcut(self.host)));
            }
            _ => {}
        }
    }
}

impl App for List {
    fn opened(&self) {
        self.paint();
    }

    fn press(&self, press: u32, _: bool) -> bool {
        match press {
            PRESS_BACK => return false,
            PRESS_ACCEPT => self.act(),
            PRESS_UP => self.go(-1),
            PRESS_DOWN => self.go(1),
            _ => {}
        }
        self.paint();
        true
    }

    fn wheel(&self, notches: i32) {
        self.go(notches.saturating_neg());
        self.paint();
    }

    fn rotated(&self, landscape: bool) {
        self.state().landscape = landscape;
        self.paint();
    }

    fn closed(&self, why: u32) {
        self.host.log(LogLevel::Info, &format!("the list closed: {why}"));
    }
}

/// An app of one colour, another at each press.
struct Second {
    host: Host,
    /// Its id and its colour.
    state: Mutex<(u32, usize)>,
}

impl Second {
    fn paint(&self, next: usize) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.1 = (state.1 + next) % COLOURS.len();
        let mut picture = Picture::new(COLOURS[state.1], WIDTH);
        picture.text("SECOND APP", 60, 460, 6);
        self.host.phone().paint(state.0, &picture.rgba);
    }
}

impl App for Second {
    fn chosen(&self) {
        self.host.log(LogLevel::Info, "the second app was chosen");
    }

    fn opened(&self) {
        self.paint(0);
    }

    fn press(&self, press: u32, _: bool) -> bool {
        self.paint(1);
        press != PRESS_BACK
    }
}

struct Shortcut(Host);
impl App for Shortcut {
    fn chosen(&self) {
        self.0.log(LogLevel::Info, "the shortcut was chosen");
    }
}

/// A picture for the phone's screen, upright or on its side.
struct Picture {
    width: usize,
    rgba: Vec<u8>,
}

impl Picture {
    fn new([r, g, b]: Colour, width: usize) -> Self {
        Self { width, rgba: [r, g, b, 255].repeat(WIDTH * HEIGHT) }
    }

    fn fill(&mut self, [x, y, w, h]: [usize; 4], colour: Colour) {
        for row in y..y + h {
            for pixel in self.rgba[(row * self.width + x) * 4..][..w * 4].chunks_exact_mut(4) {
                pixel[..3].copy_from_slice(&colour);
            }
        }
    }

    /// Writes `text` with dots of `size` pixels, its first letter's corner at `x`, `y`.
    fn text(&mut self, text: &str, x: usize, y: usize, size: usize) {
        for (at, letter) in text.chars().enumerate() {
            let Some(&(_, rows)) = LETTERS.iter().find(|(l, _)| *l == letter) else { continue };
            for (row, bits) in rows.into_iter().enumerate() {
                for dot in (0..5).filter(|dot| bits & (16 >> dot) != 0) {
                    let left = x + (at * 6 + dot) * size;
                    if left + size <= self.width {
                        self.fill([left, y + row * size, size, size], TEXT);
                    }
                }
            }
        }
    }
}

/// A square of `colour` with round corners and a ring in it.
fn icon([r, g, b]: Colour) -> Vec<u8> {
    let mut rgba = Vec::with_capacity(ICON * ICON * 4);
    let (half, corner) = (ICON as f32 / 2.0, 28.0);
    for i in 0..ICON * ICON {
        let (x, y) = ((i % ICON) as f32 + 0.5 - half, (i / ICON) as f32 + 0.5 - half);
        let past = |v: f32| (v.abs() - (half - corner)).max(0.0);
        let inside = (corner - past(x).hypot(past(y)) + 0.5).clamp(0.0, 1.0);
        let ring = (6.0 - (x.hypot(y) - 30.0).abs()).clamp(0.0, 1.0);
        let mix = |c: u8| (f32::from(c) * (1.0 - ring) + 255.0 * ring) as u8;
        rgba.extend([mix(r), mix(g), mix(b), (inside * 255.0) as u8]);
    }
    rgba
}

/// The letters the example writes, five dots by seven.
const LETTERS: [(char, [u8; 7]); 19] = [
    ('A', [14, 17, 17, 31, 17, 17, 17]),
    ('C', [14, 17, 16, 16, 16, 17, 14]),
    ('D', [30, 17, 17, 17, 17, 17, 30]),
    ('E', [31, 16, 16, 30, 16, 16, 31]),
    ('H', [17, 17, 17, 31, 17, 17, 17]),
    ('I', [14, 4, 4, 4, 4, 4, 14]),
    ('K', [17, 18, 20, 24, 20, 18, 17]),
    ('L', [16, 16, 16, 16, 16, 16, 31]),
    ('M', [17, 27, 21, 21, 17, 17, 17]),
    ('N', [17, 25, 21, 19, 17, 17, 17]),
    ('O', [14, 17, 17, 17, 17, 17, 14]),
    ('P', [30, 17, 17, 30, 16, 16, 16]),
    ('R', [30, 17, 17, 30, 20, 18, 17]),
    ('S', [15, 16, 16, 14, 1, 1, 30]),
    ('T', [31, 4, 4, 4, 4, 4, 4]),
    ('U', [17, 17, 17, 17, 17, 17, 14]),
    ('V', [17, 17, 17, 17, 17, 10, 4]),
    ('X', [17, 17, 10, 4, 10, 17, 17]),
    ('Y', [17, 17, 10, 4, 4, 4, 4]),
];

declare_mod!(PhoneExample);

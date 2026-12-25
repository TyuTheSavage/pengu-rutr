//! The app open on the phone: when it opens and closes, the presses that are its own, and what it
//! is told, in order. Plain state: the input threads feed it, the script thread takes the news.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// Presses an app gets, whatever they were made on.
pub const UP: u8 = 1;
pub const DOWN: u8 = 2;
pub const LEFT: u8 = 4;
pub const RIGHT: u8 = 8;
pub const ACCEPT: u8 = 16;
pub const BACK: u8 = 32;
/// The pad's X and Y, for the app's own use.
pub const FIRST: u8 = 64;
pub const SECOND: u8 = 128;
const ARROWS: u8 = UP | DOWN | LEFT | RIGHT;
const SIDEWAYS: u8 = LEFT | RIGHT;

/// A held arrow presses again after the first wait, then at every second one.
const AGAIN_AFTER: Duration = Duration::from_millis(400);
const AGAIN_EVERY: Duration = Duration::from_millis(90);
/// The phone's screen is gone once it was not drawn for this long and this many script frames: a
/// hitch passes no frames.
const UNDRAWN: Duration = Duration::from_millis(250);
const UNDRAWN_FRAMES: u32 = 15;
/// And for this long whatever the script does: it can stop with the screen.
const GONE: Duration = Duration::from_secs(2);
/// Presses that wait for the script thread; it takes them every frame.
const MOST_WAITING: usize = 64;

/// Where presses come from; each holds its own.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Source {
    #[default]
    Pad,
    Keys,
    Mouse,
}

/// Why an app closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// Back, which the app had no use for.
    Back,
    /// The home screen under it went: the phone was put away.
    Away,
    /// The phone's screen is no longer drawn.
    Undrawn,
    /// The pause menu or another menu came up.
    Menu,
    Call,
}

/// What an app is told.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum News {
    /// The player chose it, whatever comes of that.
    Chosen,
    Opened,
    /// One press; `again` when a held arrow repeats.
    Press {
        press: u8,
        again: bool,
    },
    /// Wheel notches, up is positive.
    Wheel(i32),
    Closed(Why),
}

#[derive(Clone, Copy, Debug, Default)]
struct Held {
    down: u8,
    hidden: u8,
    /// Not polled since the app opened: what is down was pressed before.
    stale: bool,
    again: Option<Instant>,
    /// When an arrow was last pressed.
    since: Option<Instant>,
    /// The arrows to the side the home took, for the title to have back.
    turned: u8,
}

#[derive(Clone, Copy, Debug)]
struct Open {
    app: u32,
    /// The phone's screen: the first read after the app opened.
    screen: Option<u64>,
    seen: Instant,
    frames: u32,
    /// The app it was opened from, which Back goes to.
    under: Option<u32>,
    /// Whether a menu was up at the last look; the first look only notes it.
    menu: Option<bool>,
}

#[derive(Debug, Default)]
pub(super) struct Apps {
    open: Option<Open>,
    held: [Held; 3],
    /// What the last press was made on.
    source: Source,
    /// The press the home screen took and nobody asked for yet, 0 for none.
    asked: u8,
    /// Whether the home's focus is still on its way to a tile.
    lands: bool,
    news: VecDeque<(u32, News)>,
}

impl Apps {
    pub(super) fn source(&self) -> Source {
        self.source
    }

    /// The home screen or an app takes presses from now on: one that is down already is not its.
    pub(super) fn anew(&mut self) {
        for held in &mut self.held {
            held.stale = true;
            held.again = None;
        }
    }

    pub(super) fn lands(&mut self, lands: bool) {
        self.lands = lands;
    }

    /// The press the home screen took since the last time, 0 for none.
    pub(super) fn asked(&mut self) -> u8 {
        std::mem::take(&mut self.asked)
    }

    pub(super) fn app(&self) -> Option<u32> {
        self.open.map(|o| o.app)
    }

    /// The screen the open app is painted on, once known.
    pub(super) fn screen(&self) -> Option<u64> {
        self.open.and_then(|o| o.screen)
    }

    /// Whether presses are kept from the title, or still are until they are let go.
    pub(super) fn holds(&self) -> bool {
        self.open.is_some() || self.held.iter().any(|h| h.hidden != 0)
    }

    /// Whether [`Apps::next`] has something to tell.
    pub(super) fn waiting(&self) -> bool {
        !self.news.is_empty()
    }

    /// The player chose `app`.
    pub(super) fn chosen(&mut self, app: u32) {
        self.asked = 0;
        self.news.push_back((app, News::Chosen));
    }

    /// The player opened `app`; false while one is open.
    pub(super) fn open(&mut self, app: u32, now: Instant) -> bool {
        self.asked = 0;
        if self.open.is_some() {
            return false;
        }
        self.open = Some(Open {
            app,
            screen: None,
            seen: now,
            frames: 0,
            under: None,
            menu: None,
        });
        self.start(app);
        true
    }

    /// The open app gives its place on the screen to `app`, and has it back when that closes by
    /// Back; false when none is open.
    pub(super) fn enter(&mut self, app: u32) -> bool {
        let Some(open) = &mut self.open else {
            return false;
        };
        open.under = Some(std::mem::replace(&mut open.app, app));
        self.start(app);
        true
    }

    /// `app` has the screen: what was pressed before is not its.
    fn start(&mut self, app: u32) {
        self.drop_presses();
        self.anew();
        self.news.push_back((app, News::Opened));
    }

    fn drop_presses(&mut self) {
        self.news
            .retain(|(_, n)| !matches!(n, News::Press { .. } | News::Wheel(_)));
    }

    /// Closes the open app; true when none has the screen after it. Presses it has not heard go
    /// with it.
    pub(super) fn close(&mut self, why: Why) -> bool {
        let Some(mut open) = self.open.take() else {
            return false;
        };
        self.drop_presses();
        self.news.push_back((open.app, News::Closed(why)));
        let Some(under) = open.under.take().filter(|_| why == Why::Back) else {
            return true;
        };
        open.app = under;
        self.open = Some(open);
        self.start(under);
        false
    }

    /// One poll of `source` with `down` held: the presses to keep from the title, every one while an
    /// app is open. One it had stays kept until it is let go, though the app closed. With none open
    /// only those of `home` are kept, which the home screen takes; an arrow too that was held before it
    /// did, which the title would go on with. A held arrow is asked for again and again;
    /// one to the side goes back to the title once the home has no more use for it, for the title to
    /// go on along the row.
    pub(super) fn poll(&mut self, source: Source, down: u8, now: Instant, home: u8) -> u8 {
        let open = self.open.map(|o| o.app);
        let held = &mut self.held[source as usize];
        let before = std::mem::replace(&mut held.down, down);
        let stale = std::mem::take(&mut held.stale);
        held.hidden &= down;
        let pressed = down & !before;
        if pressed != 0 {
            self.source = source;
        }
        if pressed & ARROWS != 0 {
            held.since = Some(now);
        }
        held.turned &= down;
        let Some(app) = open else {
            let taken = pressed & home;
            let arrow = down & home & ARROWS;
            if stale {
                return held.hidden;
            }
            held.hidden |= taken | arrow;
            held.turned |= arrow & SIDEWAYS;
            if taken != 0 {
                self.asked = taken;
            }
            let again = held.again.filter(|_| pressed == 0);
            held.again = match again {
                Some(at) if arrow == 0 && held.turned != 0 => {
                    if now < at || self.lands {
                        again
                    } else {
                        held.hidden &= !std::mem::take(&mut held.turned);
                        None
                    }
                }
                _ if arrow == 0 => None,
                None => {
                    let tapped = held.since.map_or(now, |since| since + AGAIN_AFTER);
                    Some(tapped.max(now + AGAIN_EVERY))
                }
                Some(at) if now < at => again,
                Some(_) => {
                    self.asked = arrow;
                    Some(now + AGAIN_EVERY)
                }
            };
            return held.hidden;
        };
        held.hidden = down;
        if stale {
            return u8::MAX;
        }
        let mut told = Vec::new();
        for bit in 0..u8::BITS {
            let press = 1 << bit;
            if pressed & press != 0 {
                told.push(News::Press {
                    press,
                    again: false,
                });
            }
        }
        let arrow = down & ARROWS;
        if !arrow.is_power_of_two() || arrow != before & ARROWS {
            held.again = (pressed & ARROWS != 0).then(|| now + AGAIN_AFTER);
        } else if held.again.is_some_and(|at| now >= at) {
            held.again = Some(now + AGAIN_EVERY);
            told.push(News::Press {
                press: arrow,
                again: true,
            });
        }
        for news in told {
            self.tell(app, news);
        }
        u8::MAX
    }

    /// The wheel turned; whether the title must not see it.
    pub(super) fn wheel(&mut self, notches: i32) -> bool {
        let Some(app) = self.app() else { return false };
        if notches != 0 {
            self.tell(app, News::Wheel(notches));
        }
        true
    }

    /// A press the title made of an input that is not polled here.
    pub(super) fn press(&mut self, press: u8) {
        if let Some(app) = self.app() {
            let again = false;
            self.tell(app, News::Press { press, again });
        }
    }

    /// The title drew `screen`, one of the phone's size; true when it is now known to be the
    /// phone's.
    pub(super) fn drawn(&mut self, screen: u64, now: Instant) -> bool {
        let Some(open) = &mut self.open else {
            return false;
        };
        let found = open.screen.is_none();
        if *open.screen.get_or_insert(screen) == screen {
            open.seen = now;
            open.frames = 0;
        }
        found
    }

    /// A frame of the home's script.
    pub(super) fn frame(&mut self, now: Instant) -> bool {
        if let Some(open) = &mut self.open {
            open.frames = open.frames.saturating_add(1);
        }
        self.check(now)
    }

    /// Closes the app when the phone's screen is no longer drawn; whether it did.
    pub(super) fn check(&mut self, now: Instant) -> bool {
        self.open.is_some_and(|open| {
            let since = now.saturating_duration_since(open.seen);
            // Its first read can take a while: only the long wait counts before it.
            let undrawn =
                open.screen.is_some() && open.frames >= UNDRAWN_FRAMES && since >= UNDRAWN;
            undrawn || since >= GONE
        }) && self.close(Why::Undrawn)
    }

    /// Closes the app when a menu that was not up comes `up`; whether it did.
    pub(super) fn menu(&mut self, up: bool) -> bool {
        self.open
            .as_mut()
            .is_some_and(|o| o.menu.replace(up) == Some(false) && up)
            && self.close(Why::Menu)
    }

    /// The next thing to tell an app.
    pub(super) fn next(&mut self) -> Option<(u32, News)> {
        self.news.pop_front()
    }

    fn tell(&mut self, app: u32, news: News) {
        if self.news.len() < MOST_WAITING {
            self.news.push_back((app, news));
        }
    }
}

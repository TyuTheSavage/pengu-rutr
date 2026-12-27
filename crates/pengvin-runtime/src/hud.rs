use pengvin_core::hud::Level;
pub use crate::route::flight::{benchmark_layer, benchmark_results_visible, set_landing_hint};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

const F3: u8 = 0x72;
const F9: u8 = 0x78;

static LEVEL: AtomicU8 = AtomicU8::new(Level::Off as u8);
static WAS_DOWN: AtomicBool = AtomicBool::new(false);
static MARK_WAS_DOWN: AtomicBool = AtomicBool::new(false);
static FG_CAPTURE_WAS_DOWN: AtomicBool = AtomicBool::new(false);
static FG_CAPTURE_TOGGLES: AtomicU8 = AtomicU8::new(0);
static FLIGHT: Mutex<Option<Flight>> = Mutex::new(None);

struct Flight {
    previous: Level,
    now: fn() -> u64,
    changes: Vec<(u64, Level)>,
}

pub fn start(at: Level, keep: fn(Level)) {
    let _ = ON_PRESS.set(keep);
    set(at);
}

pub fn set(at: Level) -> bool {
    change(|_| at).1
}

fn change(next: impl FnOnce(Level) -> Level) -> (Level, bool) {
    let mut flight = FLIGHT.lock().unwrap_or_else(|error| error.into_inner());
    let prior = level();
    let at = next(prior);
    if at != prior {
        LEVEL.store(at as u8, Ordering::Relaxed);
        if let Some(flight) = flight.as_mut() {
            flight.changes.push(((flight.now)(), at));
        }
    }
    (at, flight.is_none())
}

pub fn start_flight(now: fn() -> u64, initial: Level) {
    let mut flight = FLIGHT.lock().unwrap_or_else(|error| error.into_inner());
    let previous = level();
    LEVEL.store(initial as u8, Ordering::Relaxed);
    *flight = Some(Flight {
        previous,
        now,
        changes: vec![(now(), initial)],
    });
}

pub fn finish_flight() -> Vec<(u64, Level)> {
    let mut flight = FLIGHT.lock().unwrap_or_else(|error| error.into_inner());
    let Some(flight) = flight.take() else { return Vec::new() };
    LEVEL.store(flight.previous as u8, Ordering::Relaxed);
    flight.changes
}

pub fn level() -> Level {
    Level::ALL[usize::from(LEVEL.load(Ordering::Relaxed)) % Level::ALL.len()]
}

static ON_PRESS: OnceLock<fn(Level)> = OnceLock::new();
static ON_CAPTURE: OnceLock<fn()> = OnceLock::new();

pub fn on_capture(capture: fn()) {
    let _ = ON_CAPTURE.set(capture);
}

pub fn status() -> pengvin_gpu::hud::Status {
    pengvin_gpu::hud::Status {
        level: level(),
        capture_toggles: FG_CAPTURE_TOGGLES.load(Ordering::Relaxed),
    }
}

static ON_MARK: OnceLock<fn()> = OnceLock::new();
static MARK_KEY: AtomicU32 = AtomicU32::new(Hotkey::OFF.packed());

const NAMED_KEYS: [(&str, u8); 6] =
    [("Insert", 0x2d), ("Delete", 0x2e), ("Home", 0x24), ("End", 0x23), ("PageUp", 0x21), ("PageDown", 0x22)];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hotkey {
    ctrl: bool,
    shift: bool,
    alt: bool,
    key: u8,
}

impl Hotkey {
    const OFF: Self = Self { ctrl: false, shift: false, alt: false, key: 0 };

    pub fn parse(text: &str) -> Result<Self, String> {
        let expected = || format!("`{text}` is not a key like Shift+F4 or Ctrl+M, or off");
        if text.trim().eq_ignore_ascii_case("off") {
            return Ok(Self::OFF);
        }
        let mut parts: Vec<&str> = text.split('+').map(str::trim).collect();
        let key = parts.pop().and_then(key_code).ok_or_else(expected)?;
        if key == F3 {
            return Err("F3 steps the performance overlay".to_owned());
        }
        let mut mark = Self { key, ..Self::OFF };
        for part in parts {
            let held = match part.to_ascii_lowercase().as_str() {
                "ctrl" => &mut mark.ctrl,
                "shift" => &mut mark.shift,
                "alt" => &mut mark.alt,
                _ => return Err(expected()),
            };
            if std::mem::replace(held, true) {
                return Err(expected());
            }
        }
        Ok(mark)
    }

    pub const fn letter(key: u8) -> Self {
        Self { key, ..Self::OFF }
    }

    pub fn key(self) -> u8 {
        self.key
    }

    pub fn bound(self) -> bool {
        self.key != 0
    }

    /// Ctrl, Shift and Alt, as `down` has them.
    fn modifiers(down: &[u8]) -> [bool; 3] {
        [[0x11, 0xa2, 0xa3], [0x10, 0xa0, 0xa1], [0x12, 0xa4, 0xa5]]
            .map(|keys| down.iter().any(|key| keys.contains(key)))
    }

    /// Whether it is among the keys `down`, whatever else is held with it.
    pub fn among(self, down: &[u8]) -> bool {
        let wanted = [self.ctrl, self.shift, self.alt];
        self.bound()
            && down.contains(&self.key)
            && wanted.into_iter().zip(Self::modifiers(down)).all(|(wanted, held)| held || !wanted)
    }

    pub(crate) const fn packed(self) -> u32 {
        self.key as u32 | (self.ctrl as u32) << 8 | (self.shift as u32) << 9 | (self.alt as u32) << 10
    }

    pub(crate) const fn unpacked(bits: u32) -> Self {
        Self { ctrl: bits & (1 << 8) != 0, shift: bits & (1 << 9) != 0, alt: bits & (1 << 10) != 0, key: bits as u8 }
    }
}

impl Default for Hotkey {
    fn default() -> Self {
        Self::OFF
    }
}

impl std::fmt::Display for Hotkey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if !self.bound() {
            return f.write_str("off");
        }
        for (held, name) in [(self.ctrl, "Ctrl+"), (self.shift, "Shift+"), (self.alt, "Alt+")] {
            if held {
                f.write_str(name)?;
            }
        }
        match self.key {
            b'A'..=b'Z' | b'0'..=b'9' => write!(f, "{}", char::from(self.key)),
            0x70..=0x7b => write!(f, "F{}", self.key - 0x6f),
            key => f.write_str(NAMED_KEYS.iter().find(|named| named.1 == key).map_or("", |named| named.0)),
        }
    }
}

impl serde::Serialize for Hotkey {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> serde::Deserialize<'de> for Hotkey {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = <String as serde::Deserialize>::deserialize(deserializer)?;
        Self::parse(&text).map_err(serde::de::Error::custom)
    }
}

pengvin_core::text!(Hotkey);

fn key_code(name: &str) -> Option<u8> {
    match name.to_ascii_uppercase().as_bytes() {
        [key @ (b'A'..=b'Z' | b'0'..=b'9')] => Some(*key),
        [b'F', number @ ..] => {
            let number: u8 = std::str::from_utf8(number).ok()?.parse().ok()?;
            (1..=12).contains(&number).then(|| 0x6f + number)
        }
        _ => NAMED_KEYS.iter().find(|named| named.0.eq_ignore_ascii_case(name)).map(|named| named.1),
    }
}

pub fn on_mark(mark: fn()) {
    let _ = ON_MARK.set(mark);
}

pub fn set_mark_key(key: Hotkey) {
    MARK_KEY.store(key.packed(), Ordering::Relaxed);
}

pub fn mark_key() -> Hotkey {
    Hotkey::unpacked(MARK_KEY.load(Ordering::Relaxed))
}

pub fn poll_keys(down: &[u8]) {
    poll(down, ON_PRESS.get().copied());
}

pub fn step(delta: i32) -> Level {
    step_with(delta, ON_PRESS.get().copied())
}

fn step_with(delta: i32, keep: Option<fn(Level)>) -> Level {
    let (now, players) = change(|level| {
        let next = (level as i64 + i64::from(delta)).rem_euclid(Level::ALL.len() as i64) as usize;
        Level::ALL[next]
    });
    tracing::info!(level = ?now, "performance HUD");
    if players && let Some(keep) = keep {
        keep(now);
    }
    now
}

fn poll(down: &[u8], keep: Option<fn(Level)>) {
    let shift = down.iter().any(|key| matches!(key, 0x10 | 0xa0 | 0xa1));
    let fg_down = shift && down.contains(&F9);
    if !FG_CAPTURE_WAS_DOWN.swap(fg_down, Ordering::Relaxed) && fg_down {
        let n = FG_CAPTURE_TOGGLES.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        tracing::info!(toggles = n, "Frame generation capture hotkey (Shift+F9)");
    }
    let mark = mark_key();
    let mark_down = mark.among(down) && [mark.ctrl, mark.shift, mark.alt] == Hotkey::modifiers(down);
    if !MARK_WAS_DOWN.swap(mark_down, Ordering::Relaxed)
        && mark_down
        && let Some(mark) = ON_MARK.get()
    {
        mark();
    }
    let is_down = down.contains(&F3);
    if !WAS_DOWN.swap(is_down, Ordering::Relaxed) && is_down {
        if shift && let Some(capture) = ON_CAPTURE.get() {
            capture();
            return;
        }
        step_with(1, keep);
    }
}

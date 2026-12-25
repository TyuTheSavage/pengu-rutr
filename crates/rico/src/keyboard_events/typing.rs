//! The gym screens (leg press and its like) read both triggers as analog values on
//! INPUT_SCRIPT_LT / INPUT_SCRIPT_RT: a rep counts once they have stayed at full for a second or
//! so, and the next begins once they are back at rest. A mouse button is all or nothing, and a
//! controller's reps let go slowly, so on the keyboard a typing test drives them: one word typed
//! raises both triggers a letter at a time, the next lowers them, each once the screen's trigger
//! prompt asks that way; a wrong letter takes one step back. The level follows the typed target no faster than [`RISE_S`] up and [`FALL_S`] down.

use pengvin_probe::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Upper-case letters only (a key each); the HUD's panel shows the word.
pub(super) const WORDS: [&str; 24] = [
    "QUADS", "SWOLE", "GAINS", "LEGDAY", "SQUAT", "PUMP", "GLUTES", "FLEX", "SHRED", "WHEY",
    "BEAST", "GRIND", "CALVES", "TRAPS", "BURN", "SWEAT", "THIGHS", "KNEES", "POWER", "HEAVY",
    "BULK", "REPS", "CARDIO", "SPOT",
];

/// The next word is this many places on: coprime with the list's length, so every word comes
/// up before one repeats.
const STRIDE: usize = 7;

/// Seconds the triggers take from rest to full.
const RISE_S: f32 = 0.3;
/// Seconds the triggers take from full to rest: inside the releases that counted.
const FALL_S: f32 = 1.5;

/// Where the test is: the `word`-th word of this screen, `at` letters of it typed, raising the
/// triggers or lowering them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Test {
    word: usize,
    at: usize,
    lowering: bool,
}

impl Test {
    pub(super) const fn new(word: usize) -> Self {
        Self { word, at: 0, lowering: false }
    }

    fn letters(self) -> &'static str {
        WORDS[self.word.wrapping_mul(STRIDE) % WORDS.len()]
    }

    /// The letters still to type.
    pub(super) fn left(self) -> &'static str {
        &self.letters()[self.at..]
    }

    /// The trigger level the typed letters ask for.
    pub(super) fn target(self) -> f32 {
        let done = self.at as f32 / self.letters().len() as f32;
        if self.lowering { 1.0 - done } else { done }
    }

    /// The test after `letter` (upper case) is typed.
    pub(super) fn typed(self, letter: u8) -> Self {
        let letters = self.letters().as_bytes();
        if letters[self.at] != letter {
            return Self { at: self.at.saturating_sub(1), ..self };
        }
        if self.at + 1 == letters.len() {
            return Self { word: self.word.wrapping_add(1), at: 0, lowering: !self.lowering };
        }
        Self { at: self.at + 1, ..self }
    }
}

/// `level` moved toward `target` for `dt` seconds.
pub(super) fn eased(level: f32, target: f32, dt: f32) -> f32 {
    if target > level {
        (level + dt / RISE_S).min(target)
    } else {
        (level - dt / FALL_S).max(target)
    }
}

/// The title's prompts (Series 1.0.2.1): the prompt manager's pointer in the image, in it the
/// active prompts' pointer array and its u16 count, and in a prompt the hash of its main label.
/// A gym screen's trigger prompt says which way the triggers go next, and each machine flips it
/// at its own moment: the leg press reads "Pull" until the triggers have stayed at full long
/// enough for the rep to count, then "Return"; the bench reads "Lower" as soon as the bar is
/// up; the squat shows no trigger prompt while the bar is walked out of the rack, then "Lower",
/// then "Lift" at the bottom. The other prompts change too (the bench's and the squat's "Get
/// Up" or "Release" become "Rerack" once the bar is off the rack). So a done word takes no
/// letter until the trigger prompt asks the way the next word goes.
const PROMPT_MANAGER: usize = 0x9e2_5800;
const ACTIVE_PROMPTS: (usize, usize) = (0x118, 0x120);
const PROMPT_LABEL_HASH: usize = 0xb50 + 0x10;

/// The trigger prompts' labels, by hash: "Pull" (leg press), "Lift" (bench and squat), "Push"
/// (chest fly). Only machines that fail a quick release: the dip station's and the pull-up bar's
/// "Lift" / "Lower" (0x0031_645f / 0xd21a_514c, the same on both) are left out, as their reps
/// count with the mouse's all-or-nothing clicks and a typed word only slows them.
const RAISE_LABELS: [u32; 3] = [0x9d78_f1a8, 0x6335_312a, 0x8d6b_6e6e];
/// "Return" (leg press, chest fly), "Lower" (bench and squat).
const LOWER_LABELS: [u32; 2] = [0x8b54_8ac6, 0x82d7_ad42];
/// "Put Down": the dumbbells (curls, shoulder press). They count each arm on its own, with a
/// trigger prompt per arm, so one arm gets a rep ahead and the two ask different ways; and the
/// mouse's clicks count there. No test with it on screen.
const PUT_DOWN: u32 = 0x10d3_78cc;

/// Which way a screen's trigger prompt asks the triggers to go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Ask {
    Raise,
    Lower,
}

/// The way the trigger prompt among `labels` asks, or `None` with no trigger prompt known to
/// this test, one asking both ways, or the dumbbells' "Put Down".
pub(super) fn ask(labels: &[u32]) -> Option<Ask> {
    if labels.contains(&PUT_DOWN) {
        return None;
    }
    let raise = labels.iter().any(|l| RAISE_LABELS.contains(l));
    let lower = labels.iter().any(|l| LOWER_LABELS.contains(l));
    match (raise, lower) {
        (true, false) => Some(Ask::Raise),
        (false, true) => Some(Ask::Lower),
        _ => None,
    }
}


/// The label hashes of the title's active prompts, or `None` while they cannot be read.
pub(super) fn read_labels(base: usize) -> Option<Vec<u32>> {
    fn word<const N: usize>(at: usize) -> Option<[u8; N]> {
        let mut bytes = [0u8; N];
        (at > 0x1_0000 && pengvin_linux::fault::read(at, &mut bytes)).then_some(bytes)
    }
    let pointer = |at: usize| word::<8>(at).map(usize::from_le_bytes).filter(|&p| p != 0);
    let manager = pointer(base + PROMPT_MANAGER)?;
    let prompts = pointer(manager + ACTIVE_PROMPTS.0)?;
    let count = usize::from(u16::from_le_bytes(word::<2>(manager + ACTIVE_PROMPTS.1)?)).min(64);
    (0..count)
        .map(|i| word::<4>(pointer(prompts + 8 * i)? + PROMPT_LABEL_HASH).map(u32::from_le_bytes))
        .collect()
}

struct Live {
    test: Test,
    level: f32,
    eased_at: Option<Instant>,
    /// Physical virtual keys held down: layout changes must not strand a letter.
    down: [u64; 4],
    /// A word is done and no letter is taken: until the trigger prompt asks the other way.
    waiting: bool,
}

impl Live {
    const fn new(word: usize) -> Self {
        Self { test: Test::new(word), level: 0.0, eased_at: None, down: [0; 4], waiting: false }
    }

    /// The way the current word goes.
    fn way(&self) -> Ask {
        if self.test.lowering { Ask::Lower } else { Ask::Raise }
    }
}

/// The screen's prompt labels at this look: a done word's wait is over once the trigger prompt
/// asks the way the next word goes (the other way from the done word's).
pub(super) fn labels(seen: &[u32]) {
    let mut live = LIVE.lock().unwrap_or_else(|p| p.into_inner());
    if live.waiting && ask(seen) == Some(live.way()) {
        live.waiting = false;
        tracing::info!(target: "keyboard_events", lowering = live.test.lowering, "typing test: the title's prompt says the next word can be typed");
    }
}

/// Whether the test is on, given whether it was on and the prompts' labels this look (`None`:
/// not read, or no trigger screen): it comes on only with a trigger prompt it knows, and stays
/// on while the labels can be read.
pub(super) fn stays_on(was_on: bool, seen: Option<&[u32]>) -> bool {
    seen.is_some_and(|seen| was_on || ask(seen).is_some())
}

static ON: AtomicBool = AtomicBool::new(false);
static LIVE: Mutex<Live> = Mutex::new(Live::new(0));

/// A screen that reads both script triggers is up, by its actions. They are on before the
/// workout begins, so the test comes on with the screen's trigger prompt drawn; from then it
/// stays on while the actions do, about 5 s past the workout's end.
static SCREEN: AtomicBool = AtomicBool::new(false);
/// When the title last asked for a trigger's prompt picture on such a screen, in the caller's
/// milliseconds (0: never). It asks when the picture changes, not every frame: a hold at full
/// goes without an ask, so the asks turn the test on and never off.
static PROMPT_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// A prompt asked for within this long counts as drawn.
const PROMPT_HOLD_MS: u64 = 500;

pub(crate) fn screen() -> bool {
    SCREEN.load(Ordering::Relaxed)
}

pub(super) fn set_screen(up: bool) {
    SCREEN.store(up, Ordering::Relaxed);
}

/// The title asked for a trigger's prompt picture, at `now_ms`.
pub(super) fn note_prompt(now_ms: u64) {
    PROMPT_MS.store(now_ms, Ordering::Relaxed);
}

/// Whether the trigger prompt last asked at `asked_ms` is still drawn at `now_ms`.
pub(super) fn prompt_drawn(now_ms: u64, asked_ms: u64) -> bool {
    asked_ms != 0 && now_ms.saturating_sub(asked_ms) <= PROMPT_HOLD_MS
}

/// Whether the screen's trigger prompt is drawn now.
pub(super) fn prompt_up(now_ms: u64) -> bool {
    prompt_drawn(now_ms, PROMPT_MS.load(Ordering::Relaxed))
}

pub(crate) fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// A gym screen came up or went: the test starts from rest at a word picked by `seed`.
pub(super) fn set_on(on: bool, seed: usize) {
    if ON.swap(on, Ordering::Relaxed) == on {
        return;
    }
    let mut live = LIVE.lock().unwrap_or_else(|p| p.into_inner());
    *live = Live::new(seed);
    tracing::info!(target: "keyboard_events", on, word = live.test.left(), "typing test: a screen that reads both script triggers");
}

/// A key event while the test may be on. Whether the test took it: a letter's press is typed,
/// and neither RICO's bindings nor the title's own keys see it.
pub(super) fn key(kind: u32, key: u32) -> bool {
    key_with(kind, key, pengvin_win32::window::key_letter)
}

fn key_with(kind: u32, key: u32, letter: impl FnOnce(u8) -> Option<u8>) -> bool {
    let Ok(key) = u8::try_from(key) else { return false; };
    LIVE.lock().unwrap_or_else(|p| p.into_inner()).key(kind, key, on(), letter)
}

impl Live {
    fn key(&mut self, kind: u32, key: u8, on: bool, letter: impl FnOnce(u8) -> Option<u8>) -> bool {
        let slot = usize::from(key / 64);
        let bit = 1u64 << (key % 64);
        match kind {
            7 if on => {
                if self.down[slot] & bit != 0 {
                    return true;
                }
                let Some(letter) = letter(key) else { return false; };
                self.down[slot] |= bit;
                if !self.waiting {
                    let before = self.test;
                    self.test = before.typed(letter);
                    self.waiting = self.test.word != before.word;
                    tracing::info!(target: "keyboard_events", letter = %(letter as char), right = self.test.at > before.at || self.test.word != before.word, left = self.test.left(), target = self.test.target(), level = self.level, "typing test: a letter typed");
                }
                true
            }
            11 => {
                self.down[slot] &= !bit;
                false
            }
            _ => false,
        }
    }
}

/// The level both triggers are at now.
pub(super) fn level() -> f32 {
    level_at(Instant::now())
}

fn level_at(now: Instant) -> f32 {
    if !on() {
        return 0.0;
    }
    let mut live = LIVE.lock().unwrap_or_else(|p| p.into_inner());
    let dt = live.eased_at.map_or(0.0, |was| now.duration_since(was).as_secs_f32().min(0.1));
    live.level = eased(live.level, live.test.target(), dt);
    live.eased_at = Some(now);
    live.level
}

/// The level the triggers were last given at, for a log.
pub(super) fn last_level() -> f32 {
    LIVE.lock().unwrap_or_else(|p| p.into_inner()).level
}

pub use pengvin_core::hud::TypingView as View;

/// The test as a panel shows it, while it is on.
pub fn view() -> Option<View> {
    on().then(|| {
        let live = LIVE.lock().unwrap_or_else(|p| p.into_inner());
        View {
            word: live.test.letters(),
            typed: live.test.at,
            lowering: live.test.lowering,
            waiting: live.waiting,
        }
    })
}

/// The letters still to type, while the test is on.
pub(crate) fn left() -> Option<&'static str> {
    on().then(|| LIVE.lock().unwrap_or_else(|p| p.into_inner()).test.left())
}

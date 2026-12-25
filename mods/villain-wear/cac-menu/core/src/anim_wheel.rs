//! The animation wheel (owner 12-11: "adding an animations wheel like the weapons/items wheels"): the pure part. A
//! radial overlay opened by holding a chord while the studio menu is closed; its slices are the favourites (up to 8 a
//! page) and then the Dances group, a centre slice stops. What is picked plays on the PLAYER (the only place an
//! animation may run on the player; the Animations tab plays on the preview copy or an NPC target).
//!
//! Here: the config (`anim_wheel`, `anim_wheel_key`, `anim_wheel_pad`), the chords, the pages, the selection geometry,
//! the open / hold / latch / commit machine, the refusal rules (never in a vehicle, cutscene, ragdoll, falling, water
//! or combat) and the move watch (moving stops it). The DLL (dll/src/anim_wheel.rs) reads the input and the title and
//! draws through cac_ui. Nothing here touches the title; std only, host-tested.


use crate::anims::{self, Entry, FavKey};

// ---- config (villain-wear-render.txt)

/// XInput button masks (the same bits as `cac_input_pure` and XINPUT_GAMEPAD_*).
pub mod pad {
    pub const UP: u16 = 0x0001;
    pub const DOWN: u16 = 0x0002;
    pub const LEFT: u16 = 0x0004;
    pub const RIGHT: u16 = 0x0008;
    pub const START: u16 = 0x0010;
    pub const BACK: u16 = 0x0020;
    pub const L3: u16 = 0x0040;
    pub const R3: u16 = 0x0080;
    pub const LB: u16 = 0x0100;
    pub const RB: u16 = 0x0200;
    pub const A: u16 = 0x1000;
    pub const B: u16 = 0x2000;
    pub const X: u16 = 0x4000;
    pub const Y: u16 = 0x8000;
    pub const DPAD: u16 = UP | DOWN | LEFT | RIGHT;
}

/// Default keyboard key: 6 (0x36). Not used by RICO (`KEYBINDS.txt` binds N to Emote wheel), not one of the larp
/// host's stand-in pad keys, not a key of ours, Menyoo, Kerosene, Vicky, ViceHook or larp.
pub const DEFAULT_KEY: u16 = 0x36;
/// Default pad chord: hold LB, press D-pad Up (our menu's chord was LB + D-pad Down until 12-12, now RB + D-pad Left). LB held first opens the title's
/// own weapon wheel, which closes as soon as the wheel takes input; the D-pad press is the only tap that reaches the
/// game before that, and with the title's weapon wheel up it is expected to do nothing (UNVERIFIED in the title).
pub const DEFAULT_PAD: u16 = pad::LB | pad::UP;
pub const DEFAULT_PAD_CHORD: PadChord = PadChord { first: pad::LB, mask: DEFAULT_PAD };

/// A parsed pad chord: `first` is the first button listed (must be held before the rest),
/// `mask` is the full bitmask of all buttons in the chord (including `first`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PadChord {
    pub first: u16,
    pub mask: u16,
}

impl PadChord {
}

/// Chords other tools use: ours (RB + D-pad Left, the studio menu, from 12-12), Menyoo (4.x pad open combo RB + D-pad
/// Down; older LB + RB), the Vicky mod /
/// Protagonist Swap (RB + D-pad Right). A wheel chord may not contain any of them.
pub const RESERVED_PAD: [u16; 5] = [pad::LB | pad::LEFT, pad::RB | pad::LEFT, pad::RB | pad::DOWN, pad::LB | pad::RB, pad::RB | pad::RIGHT];

/// Keys the wheel may not use: F1 to F12 (ours F3 / F1, larp, Menyoo, Kerosene, Vicky), Kerosene's fallbacks (Home, End,
/// PgUp, PgDn, Delete, Pause, Scroll Lock), ViceHook (Insert, backtick), the larp host's stand-in pad keys and sticks
/// (Esc, Tab, Enter, Backspace, arrows, Q E F H X Y Z C, W A S D, I J K L), Space (stops in the wheel) and the modifiers.
pub fn key_reserved(vk: u16) -> bool {
    matches!(vk, 0x70..=0x7B | 0x24 | 0x23 | 0x21 | 0x22 | 0x2E | 0x13 | 0x91 | 0x2D | 0xC0 | 0x1B | 0x09 | 0x0D | 0x08 | 0x20 | 0x25..=0x28 | 0x10..=0x12 | 0xA0..=0xA5 | 0x5B | 0x5C)
        || b"QEFHXYZCWASDIJKL".contains(&(vk as u8)) && vk < 0x80
}

/// `anim_wheel_mode`: which wheel runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// No wheel (the default).
    #[default]
    Off,
    /// Our own wheel, opened by `anim_wheel_key` or `anim_wheel_pad` (the first wheel, 12-11).
    Standalone,
    /// A third page in the title's own wheel: hold LB (items), RB (weapons), RB again (animations). The keyboard key
    /// still opens the standalone wheel; the pad chord is not used (LB + D-pad is the title wheel's quick use).
    GameWheel,
}

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Mode::Off => "off",
            Mode::Standalone => "standalone",
            Mode::GameWheel => "game_wheel",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// `anim_wheel_mode = standalone|game_wheel|off` (default off); the older `anim_wheel = on` means standalone.
    pub mode: Mode,
    /// The held key (Windows virtual key); None = keyboard off.
    pub key: Option<u16>,
    /// The pad chord (first button + full XInput bitmask); None = pad off.
    pub pad: Option<PadChord>,
}

impl Default for Config {
    fn default() -> Config {
        Config { mode: Mode::Off, key: Some(DEFAULT_KEY), pad: Some(DEFAULT_PAD_CHORD) }
    }
}

fn value<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let mut out = None;
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        let Some((k, v)) = line.split_once('=') else { continue };
        if k.trim().eq_ignore_ascii_case(key) {
            out = Some(v.trim());
        }
    }
    out
}

fn off_word(v: &str) -> bool {
    matches!(v.to_ascii_lowercase().as_str(), "off" | "none" | "0" | "no" | "false")
}

/// A key name: a letter, a digit, `F1`..`F24` or a hex virtual key (`0x4E`).
pub fn parse_key(v: &str) -> Option<u16> {
    let v = v.trim();
    if let Some(h) = v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
        return u16::from_str_radix(h, 16).ok().filter(|k| (1..=0xFE).contains(k));
    }
    let up = v.to_ascii_uppercase();
    if up.len() == 1 {
        let c = up.as_bytes()[0];
        return c.is_ascii_alphanumeric().then_some(u16::from(c));
    }
    let n: u16 = up.strip_prefix('F')?.parse().ok()?;
    (1..=24).contains(&n).then(|| 0x6F + n)
}

/// A pad chord: button names joined by `+` (a b x y lb rb l3 r3 back view start menu up down left right), two at least.
/// Preserves the first listed button so callers can require it to be held before the rest.
pub fn parse_pad_chord(v: &str) -> Option<PadChord> {
    let mut first = 0u16;
    let mut bits = 0u16;
    let mut n = 0;
    for t in v.split('+') {
        let b = match t.trim().to_ascii_lowercase().as_str() {
            "a" => pad::A,
            "b" => pad::B,
            "x" => pad::X,
            "y" => pad::Y,
            "lb" => pad::LB,
            "rb" => pad::RB,
            "l3" => pad::L3,
            "r3" => pad::R3,
            "back" | "view" | "select" => pad::BACK,
            "start" | "menu" => pad::START,
            "up" => pad::UP,
            "down" => pad::DOWN,
            "left" => pad::LEFT,
            "right" => pad::RIGHT,
            _ => return None,
        };
        if first == 0 {
            first = b;
        }
        bits |= b;
        n += 1;
    }
    (n >= 2 && bits.count_ones() >= 2).then_some(PadChord { first, mask: bits })
}

/// The chord contains one of the reserved chords (pressing it would also fire that tool).
pub fn pad_reserved(bits: u16) -> bool {
    RESERVED_PAD.iter().any(|&r| bits & r == r)
}

impl Config {
    /// A wheel runs (`mode` is not off).
    pub fn on(&self) -> bool {
        self.mode != Mode::Off
    }

    /// Reads the keys from villain-wear-render.txt. Returns warnings (a refused value keeps the default).
    pub fn parse(text: &str) -> (Config, Vec<String>) {
        let mut c = Config::default();
        let mut w = vec![];
        if let Some(v) = value(text, "anim_wheel") {
            match v.to_ascii_lowercase().as_str() {
                "on" | "1" | "yes" | "true" => c.mode = Mode::Standalone,
                "off" | "0" | "no" | "false" => c.mode = Mode::Off,
                _ => w.push(format!("anim_wheel = {v:?}: on or off; off used")),
            }
        }
        // the mode wins over `anim_wheel`
        if let Some(v) = value(text, "anim_wheel_mode") {
            match v.to_ascii_lowercase().replace('-', "_").as_str() {
                "standalone" | "own" => c.mode = Mode::Standalone,
                "game_wheel" | "game" => c.mode = Mode::GameWheel,
                "off" | "none" | "0" | "no" | "false" => c.mode = Mode::Off,
                _ => {
                    c.mode = Mode::Off;
                    w.push(format!("anim_wheel_mode = {v:?}: standalone, game_wheel or off; off used"));
                }
            }
        }
        if let Some(v) = value(text, "anim_wheel_key") {
            if off_word(v) {
                c.key = None;
            } else {
                match parse_key(v) {
                    Some(k) if key_reserved(k) => w.push(format!("anim_wheel_key = {v:?}: used by the title, another tool or the wheel itself; 6 used")),
                    Some(k) => c.key = Some(k),
                    None => w.push(format!("anim_wheel_key = {v:?}: a letter, digit, F-key or 0x code; 6 used")),
                }
            }
        }
        if let Some(v) = value(text, "anim_wheel_pad") {
            if off_word(v) {
                c.pad = None;
            } else {
                match parse_pad_chord(v) {
                    Some(p) if pad_reserved(p.mask) => w.push(format!("anim_wheel_pad = {v:?}: contains LB+Down (menu), LB+RB or RB+Left (Menyoo) or RB+Right (Vicky); lb+up used")),
                    Some(p) => c.pad = Some(p),
                    None => w.push(format!("anim_wheel_pad = {v:?}: two or more of a b x y lb rb l3 r3 back start up down left right joined by +; lb+up used")),
                }
            }
        }
        (c, w)
    }
}

const GATE_IDLE: u8 = 0;
const GATE_ARMED: u8 = 1;
const GATE_ACTIVE: u8 = 2;

fn step_chord_state(state: u8, chord: PadChord, buttons: u16) -> (u8, bool) {
    if chord.first == 0 || chord.mask == 0 || chord.mask & chord.first != chord.first {
        return (GATE_IDLE, false);
    }
    let rest = chord.mask & !chord.first;
    let first_down = buttons & chord.first == chord.first;
    let rest_any = buttons & rest != 0;
    let all_down = buttons & chord.mask == chord.mask;
    match state {
        GATE_IDLE => {
            if first_down && !rest_any {
                (GATE_ARMED, false)
            } else {
                (GATE_IDLE, false)
            }
        }
        GATE_ARMED => {
            if !first_down {
                (GATE_IDLE, false)
            } else if all_down {
                (GATE_ACTIVE, true)
            } else {
                (GATE_ARMED, false)
            }
        }
        _ => {
            if !first_down {
                (GATE_IDLE, false)
            } else if !rest_any {
                (GATE_ARMED, false)
            } else {
                (GATE_ACTIVE, false)
            }
        }
    }
}

/// Order-sensitive gate for a configurable pad chord: only activates when `chord.first` was
/// already held without any other button of `chord.mask`, and the remaining buttons are then
/// pressed while `chord.first` stays held.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChordGate(u8);

impl ChordGate {
    pub const fn new() -> ChordGate {
        ChordGate(GATE_IDLE)
    }

    pub fn reset(&mut self) {
        self.0 = GATE_IDLE;
    }

    /// Advance one sample. Returns `(edge, active)`: `edge` is true on the sample the chord
    /// activates; `active` is true while the chord remains held after activating.
    pub fn step(&mut self, chord: PadChord, buttons: u16) -> (bool, bool) {
        let (next, edge) = step_chord_state(self.0, chord, buttons);
        self.0 = next;
        (edge, next == GATE_ACTIVE)
    }
}

/// What must stay held to keep the wheel open: the chord without its D-pad buttons (the D-pad is the tap that opens),
/// or the whole chord when it is all D-pad.
pub fn hold_mask(chord: u16) -> u16 {
    let m = chord & !pad::DPAD;
    if m == 0 { chord } else { m }
}

pub fn chord_holding(chord: u16, buttons: u16) -> bool {
    let m = hold_mask(chord);
    m != 0 && buttons & m == m
}

/// A readable chord ("LB + D-pad Up") for the hint line and the log.
pub fn pad_name(bits: u16) -> String {
    const N: [(u16, &str); 14] = [
        (pad::LB, "LB"),
        (pad::RB, "RB"),
        (pad::L3, "L3"),
        (pad::R3, "R3"),
        (pad::BACK, "View"),
        (pad::START, "Menu"),
        (pad::A, "A"),
        (pad::B, "B"),
        (pad::X, "X"),
        (pad::Y, "Y"),
        (pad::UP, "D-pad Up"),
        (pad::DOWN, "D-pad Down"),
        (pad::LEFT, "D-pad Left"),
        (pad::RIGHT, "D-pad Right"),
    ];
    N.iter().filter(|(b, _)| bits & b != 0).map(|(_, n)| *n).collect::<Vec<_>>().join(" + ")
}

/// A readable chord with the required first button listed first.
pub fn pad_name_chord(chord: PadChord) -> String {
    let rest = chord.mask & !chord.first;
    if rest == 0 {
        return pad_name(chord.mask);
    }
    format!("{} + {}", pad_name(chord.first), pad_name(rest))
}

pub fn key_name(vk: u16) -> String {
    match vk {
        0x30..=0x39 | 0x41..=0x5A => char::from(vk as u8).to_string(),
        0x70..=0x87 => format!("F{}", vk - 0x6F),
        _ => format!("key {vk:#04x}"),
    }
}

// ---- pages

/// Slices per page.
pub const PER_PAGE: usize = 8;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Page {
    /// `anims::FAVOURITES` or `anims::FIRST_CATEGORY`.
    pub group: &'static str,
    /// Indices into the entries, at most `PER_PAGE`.
    pub items: Vec<usize>,
    /// This page within its group (0-based) and the group's page count.
    pub nth: usize,
    pub of: usize,
}

/// Favourites first (extra ones only with `extra`), then the Dances group without the entries already shown as
/// favourites (extra dances stay in the extra category), `PER_PAGE` a page.
pub fn pages(entries: &[Entry], favs: &[FavKey], extra: bool) -> Vec<Page> {
    let f = anims::entries_in(entries, anims::FAVOURITES, extra, favs);
    let d: Vec<usize> = anims::entries_in(entries, anims::FIRST_CATEGORY, extra, favs).into_iter().filter(|i| !f.contains(i)).collect();
    let mut out = vec![];
    for (group, list) in [(anims::FAVOURITES, f), (anims::FIRST_CATEGORY, d)] {
        let of = list.len().div_ceil(PER_PAGE);
        for (nth, chunk) in list.chunks(PER_PAGE).enumerate() {
            out.push(Page { group, items: chunk.to_vec(), nth, of });
        }
    }
    out
}

// ---- geometry

/// The slice under direction (x right, y up) on a wheel of `n` slices; slice 0 is centred straight up and they go
/// clockwise. None when `n` is 0 or the direction is zero / not finite.
pub fn slice_at(x: f32, y: f32, n: usize) -> Option<usize> {
    if n == 0 || !(x.is_finite() && y.is_finite()) || (x == 0.0 && y == 0.0) {
        return None;
    }
    let tau = std::f32::consts::TAU;
    let step = tau / n as f32;
    let a = x.atan2(y).rem_euclid(tau);
    Some((((a + step / 2.0) / step).floor() as usize) % n)
}

/// The centre direction of slice `i` of `n` as (x right, y up), unit length.
pub fn slice_dir(i: usize, n: usize) -> (f32, f32) {
    let a = std::f32::consts::TAU * i as f32 / n.max(1) as f32;
    (a.sin(), a.cos())
}

/// A stick (already dead-zoned, -1..1) must lean this far to pick a slice; below, the last pick stays (as the title's
/// own wheels do: letting go of the stick keeps the highlight).
pub const STICK_PICK: f32 = 0.5;
/// The mouse moves a virtual pointer of this many raw counts at most from the centre ...
pub const MOUSE_RADIUS: f32 = 240.0;
/// ... and inside this many it points at the centre (Stop).
pub const MOUSE_CENTRE: f32 = 70.0;
/// Released this soon after opening without picking anything: the wheel stays open (latched) for A / click / Enter.
pub const TAP_MS: u64 = 300;

// ---- the wheel machine

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sel {
    Stop,
    Slice(usize),
}

/// One UI tick of input while the wheel is open (edges, except `hold`, `stick` and `mouse`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct In {
    /// The opening chord / key is still held.
    pub hold: bool,
    /// The stick leaning furthest, dead-zoned, x right y up.
    pub stick: (f32, f32),
    /// Raw mouse counts since the last tick (x right, y DOWN, as raw input gives them).
    pub mouse: (i32, i32),
    pub accept: bool,
    pub cancel: bool,
    pub stop: bool,
    pub next: bool,
    pub prev: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Play entry `i` on the player.
    Play(usize),
    Stop,
    Cancel,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Wheel {
    pub opened_at: u64,
    pub page: usize,
    pub sel: Sel,
    /// Released early without a pick: open until A / click / Enter / B.
    pub latched: bool,
    /// A pick was made with the stick or the mouse.
    pub moved: bool,
    /// The mouse's virtual pointer (raw counts, x right y up), clamped to `MOUSE_RADIUS`.
    pub pointer: (f32, f32),
    /// The page inside the title's wheel: letting go of LB closes the title's wheel too, so a quick release never
    /// latches, and a release on the centre changes nothing (Y stops instead).
    pub game: bool,
}

impl Wheel {
    pub fn open(now: u64) -> Wheel {
        Wheel { opened_at: now, page: 0, sel: Sel::Stop, latched: false, moved: false, pointer: (0.0, 0.0), game: false }
    }

    /// The animations page of the title's wheel (`anim_wheel_mode = game_wheel`).
    pub fn open_game(now: u64) -> Wheel {
        Wheel { game: true, ..Wheel::open(now) }
    }

    fn commit(&self, pages: &[Page]) -> Outcome {
        match self.sel {
            Sel::Stop => Outcome::Stop,
            Sel::Slice(i) => pages.get(self.page).and_then(|p| p.items.get(i)).map_or(Outcome::Cancel, |&e| Outcome::Play(e)),
        }
    }

    /// One tick. `Some(outcome)`: the wheel closes with it.
    pub fn step(&mut self, now: u64, i: &In, pages: &[Page]) -> Option<Outcome> {
        if i.cancel {
            return Some(Outcome::Cancel);
        }
        if i.stop {
            return Some(Outcome::Stop);
        }
        if !pages.is_empty() && (i.next || i.prev) {
            let n = pages.len();
            self.page = if i.next { (self.page + 1) % n } else { (self.page + n - 1) % n };
            self.sel = Sel::Stop;
        }
        let slices = pages.get(self.page).map_or(0, |p| p.items.len());
        let (sx, sy) = i.stick;
        if (sx * sx + sy * sy).sqrt() >= STICK_PICK {
            if let Some(s) = slice_at(sx, sy, slices) {
                self.sel = Sel::Slice(s);
                self.moved = true;
            }
        }
        if i.mouse != (0, 0) {
            let (mut px, mut py) = (self.pointer.0 + i.mouse.0 as f32, self.pointer.1 - i.mouse.1 as f32);
            let m = (px * px + py * py).sqrt();
            if m > MOUSE_RADIUS {
                (px, py) = (px / m * MOUSE_RADIUS, py / m * MOUSE_RADIUS);
            }
            self.pointer = (px, py);
            self.sel = if (px * px + py * py).sqrt() < MOUSE_CENTRE { Sel::Stop } else { slice_at(px, py, slices).map_or(Sel::Stop, Sel::Slice) };
            self.moved = true;
        }
        if i.accept {
            return Some(self.commit(pages));
        }
        if !i.hold && !self.latched {
            if self.game {
                return Some(if self.sel == Sel::Stop { Outcome::Cancel } else { self.commit(pages) });
            }
            if !self.moved && now.saturating_sub(self.opened_at) < TAP_MS {
                self.latched = true;
                return None;
            }
            return Some(self.commit(pages));
        }
        None
    }
}

// ---- the title's wheel (anim_wheel_mode = game_wheel)
//
// Research 12-11 (title data, read-only): the title's wheel is the HUD scene HUD_QUICK_SELECT, data source
// `WeaponWheelRoot` with the tabs `_isCurrentTabItem`, `_isCurrentTabWeapon`, `_isCurrentTabVehicle` (shown only when
// `_isTabVehicleVisible`) and one tab input, INPUT_HUD_QUICK_SELECT_NEXT_WHEEL (no "previous wheel"). Its open state
// can be read (the HUD screen table, the DLL side); the active tab could not be (no handle to WeaponWheelRoot). So the
// tab is tracked from the pad: LB pressed opens it on Items, each RB press while it shows goes to the next tab. On foot
// (no vehicle tab) the RB press on Weapons is taken from the title and shows our Animations page over its wheel; RB
// there goes on to Items (that press reaches the title, whose wheel goes Weapons -> Items, INFERRED: NEXT_WHEEL cycles).
// Letting go of LB on our page plays the pick. While our page shows, RB, A, B, X, Y, the D-pad, the sticks and the
// triggers are hidden from the title (its wheel must not move or quick-use under ours); LB passes, so its wheel stays
// open behind our page. Nothing here touches the title.

/// Buttons hidden from the title while our page shows (XInput bits). LB passes: it holds the title's wheel open.
pub const GAME_HIDE: u16 = pad::RB | pad::A | pad::B | pad::X | pad::Y | pad::DPAD | pad::L3 | pad::R3;

/// After our page goes (LB let go, RB on, the title closed its wheel) the sticks and triggers stay hidden from the title
/// this long, so a stick still leaning at the release does not pick in the title's wheel.
pub const GAME_QUIET_MS: u64 = 300;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tab {
    Items,
    Weapons,
    Anims,
}

/// What the tracker sees. `lb` / `rb`: held (every pad OR-ed). `shown`: the title's wheel shows (HUD_QUICK_SELECT
/// visible); None = it could not be read, then the pad alone decides. `allowed`: on foot (no vehicle tab), as last read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GameIn {
    pub now: u64,
    pub lb: bool,
    pub rb: bool,
    pub shown: Option<bool>,
    pub allowed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameEv {
    /// RB on Weapons: our page shows.
    Enter,
    /// RB on our page: on to Items, our page goes (nothing plays).
    Leave,
    /// LB let go on our page: play the pick.
    Release,
    /// The title's wheel closed while our page showed (hit, cutscene, phone): nothing plays.
    Lost,
}

/// The title wheel's tab as the pad says. Stepped on every LB / RB change (from the input hooks, so the RB press that
/// shows our page is hidden in the same read) and on every change of `shown`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tracker {
    lb: bool,
    rb: bool,
    pub tab: Tab,
    /// The title's wheel was seen showing during this LB hold.
    seen: bool,
    /// This hold is no longer tracked (the title closed its wheel, or a vehicle tab follows Weapons).
    gone: bool,
    /// An RB press was taken from the title: it stays hidden until RB is let go.
    rb_taken: bool,
    quiet_until: u64,
}

impl Default for Tracker {
    fn default() -> Tracker {
        Tracker { lb: false, rb: false, tab: Tab::Items, seen: false, gone: false, rb_taken: false, quiet_until: 0 }
    }
}

impl Tracker {
    pub fn step(&mut self, i: GameIn) -> Option<GameEv> {
        let (lb_down, lb_up, rb_down) = (i.lb && !self.lb, !i.lb && self.lb, i.rb && !self.rb);
        (self.lb, self.rb) = (i.lb, i.rb);
        if !i.rb {
            self.rb_taken = false;
        }
        let was_ours = self.tab == Tab::Anims;
        if lb_up || (!i.lb && self.tab != Tab::Items) {
            (self.tab, self.seen, self.gone) = (Tab::Items, false, false);
            return was_ours.then(|| self.left(i.now, GameEv::Release));
        }
        if !i.lb {
            return None;
        }
        if lb_down {
            (self.tab, self.seen, self.gone) = (Tab::Items, false, false);
        }
        match i.shown {
            Some(true) => self.seen = true,
            Some(false) if self.seen && !self.gone => {
                (self.tab, self.gone) = (Tab::Items, true);
                return was_ours.then(|| self.left(i.now, GameEv::Lost));
            }
            _ => {}
        }
        if !rb_down || self.gone || i.shown == Some(false) {
            return None;
        }
        match self.tab {
            Tab::Items => {
                self.tab = Tab::Weapons;
                None
            }
            Tab::Weapons if i.allowed => {
                (self.tab, self.rb_taken) = (Tab::Anims, true);
                Some(GameEv::Enter)
            }
            Tab::Weapons => {
                // a vehicle tab comes next: the title's own business
                self.gone = true;
                None
            }
            Tab::Anims => {
                self.tab = Tab::Items;
                Some(self.left(i.now, GameEv::Leave))
            }
        }
    }

    fn left(&mut self, now: u64, ev: GameEv) -> GameEv {
        self.quiet_until = now + GAME_QUIET_MS;
        ev
    }

    /// Our page shows.
    pub fn ours(&self) -> bool {
        self.lb && self.tab == Tab::Anims
    }

    /// XInput buttons the title must not see now.
    pub fn hide_buttons(&self) -> u16 {
        (if self.ours() { GAME_HIDE } else { 0 }) | (if self.rb_taken { pad::RB } else { 0 })
    }

    /// Until when the sticks and triggers are hidden (`u64::MAX` while our page shows), for a lock-free read.
    pub fn axes_until(&self) -> u64 {
        if self.ours() { u64::MAX } else { self.quiet_until }
    }
}

/// LB and RB from several sources (each SDL pad the title polls, and XInput), OR-ed. The title reads every pad button
/// by button; one shared bit set flickered between pads (12-10), so each source keeps its own. A source not read for
/// `PAD_STALE_MS` no longer counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PadMerge {
    /// (source, buttons, last read ms); source 0 = a free slot.
    src: [(usize, u16, u64); 4],
}

pub const PAD_STALE_MS: u64 = 1000;

impl PadMerge {
    /// Source `src` (non-zero) read the buttons in `mask` as `bits`. Returns every fresh source's buttons OR-ed.
    pub fn set(&mut self, src: usize, mask: u16, bits: u16, now: u64) -> u16 {
        let slot = self.src.iter().position(|s| s.0 == src).unwrap_or_else(|| {
            // a free slot, else the oldest
            self.src.iter().enumerate().min_by_key(|(_, s)| if s.0 == 0 { 0 } else { s.2.max(1) }).map_or(0, |(i, _)| i)
        });
        let s = &mut self.src[slot];
        if s.0 != src {
            *s = (src, 0, now);
        }
        s.1 = (s.1 & !mask) | (bits & mask);
        s.2 = now;
        self.get(now)
    }

    pub fn get(&self, now: u64) -> u16 {
        self.src.iter().filter(|s| s.0 != 0 && now.saturating_sub(s.2) < PAD_STALE_MS).fold(0, |w, s| w | s.1)
    }
}

/// Held this long, Y on our page adds or removes the slice's animation from the favourites; a shorter press stops.
pub const HOLD_MS: u64 = 600;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Press {
    Tap,
    Hold,
}

/// A button's tap (let go before `HOLD_MS`) or hold (once, at `HOLD_MS`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HoldTap {
    at: Option<u64>,
    fired: bool,
}

impl HoldTap {
    pub fn step(&mut self, now: u64, down: bool) -> Option<Press> {
        match (self.at, down) {
            (None, true) => {
                (self.at, self.fired) = (Some(now), false);
                None
            }
            (Some(t), true) if !self.fired && now.saturating_sub(t) >= HOLD_MS => {
                self.fired = true;
                Some(Press::Hold)
            }
            (Some(_), false) => {
                self.at = None;
                (!self.fired).then_some(Press::Tap)
            }
            _ => None,
        }
    }

    /// Forget a press (the page went): its release is not a tap.
    pub fn clear(&mut self) {
        *self = HoldTap::default();
    }
}

// ---- refusal (where an animation may not start, or must stop, on the player)

/// What the script thread read about the player this tick. `None` = the read was refused or faulted (refuses).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Checks {
    pub in_vehicle: Option<bool>,
    pub on_foot: Option<bool>,
    pub cutscene: Option<bool>,
    pub faded_out: Option<bool>,
    pub switching: Option<bool>,
    pub dead: Option<bool>,
    pub ragdoll: Option<bool>,
    pub falling: Option<bool>,
    pub in_air: Option<bool>,
    pub in_water: Option<bool>,
    pub swimming: Option<bool>,
    pub climbing: Option<bool>,
    pub jumping: Option<bool>,
    /// IS_PED_IN_COMBAT (target: none), IS_PED_IN_MELEE_COMBAT, IS_PED_SHOOTING, _IS_PED_AIMING, IS_PLAYER_FREE_AIMING.
    pub in_combat: Option<bool>,
    pub melee: Option<bool>,
    pub shooting: Option<bool>,
    pub aiming: Option<bool>,
    pub free_aiming: Option<bool>,
    /// Our own model change is under way.
    pub model_busy: bool,
}

/// Why an animation may not play on the player now; None = it may. The photo session's order (vehicle, foot,
/// cutscene, fade, switch, dead, ragdoll, falling, air, water), then swimming / climbing / jumping and combat.
/// IS_PLAYER_CONTROL_ON is deliberately NOT read: it reads off while our menu is open (run 15, 12-10). The wanted
/// level is not a refusal (dancing while wanted is allowed; fighting is not).
pub fn refusal(c: &Checks) -> Option<&'static str> {
    let yes = |v: Option<bool>, unread: &'static str, why: &'static str| match v {
        None => Some(unread),
        Some(true) => Some(why),
        Some(false) => None,
    };
    if c.model_busy {
        return Some("model_change_busy");
    }
    yes(c.in_vehicle, "vehicle_unread", "in_vehicle")
        .or_else(|| yes(c.on_foot.map(|b| !b), "on_foot_unread", "not_on_foot"))
        .or_else(|| yes(c.cutscene, "cutscene_unread", "cutscene"))
        .or_else(|| yes(c.faded_out, "fade_unread", "screen_faded_out"))
        .or_else(|| yes(c.switching, "switch_unread", "player_switch"))
        .or_else(|| yes(c.dead, "dead_unread", "dead"))
        .or_else(|| yes(c.ragdoll, "ragdoll_unread", "ragdoll"))
        .or_else(|| yes(c.falling, "falling_unread", "falling"))
        .or_else(|| yes(c.in_air, "in_air_unread", "in_air"))
        .or_else(|| yes(c.in_water, "in_water_unread", "in_water"))
        .or_else(|| yes(c.swimming, "swimming_unread", "swimming"))
        .or_else(|| yes(c.climbing, "climbing_unread", "climbing"))
        .or_else(|| yes(c.jumping, "jumping_unread", "jumping"))
        .or_else(|| yes(c.in_combat, "combat_unread", "in_combat"))
        .or_else(|| yes(c.melee, "combat_unread", "in_combat"))
        .or_else(|| yes(c.shooting, "combat_unread", "in_combat"))
        .or_else(|| yes(c.aiming, "combat_unread", "in_combat"))
        .or_else(|| yes(c.free_aiming, "combat_unread", "in_combat"))
}

/// The line the wheel shows for a refusal.
pub fn refusal_text(why: &str) -> &'static str {
    match why {
        "in_vehicle" => "Not in a vehicle",
        "not_on_foot" => "Only on foot",
        "cutscene" => "Not during a cutscene",
        "screen_faded_out" | "player_switch" => "Not while the screen is switching",
        "dead" => "Not now",
        "ragdoll" | "falling" | "in_air" | "jumping" | "climbing" => "Not while falling or climbing",
        "in_water" | "swimming" => "Not in water",
        "in_combat" => "Not in combat",
        "model_change_busy" => "Wait for the character change",
        "no_player" => "No player",
        _ => "Not now: the title state could not be read",
    }
}

/// Faster than this (m/s, GET_ENTITY_SPEED) while an animation plays: the player moved (pushed, or walked out of it);
/// it stops. A backup to the input watch below; UNVERIFIED whether a scripted animation moves the root this fast.
pub const MOVE_SPEED: f32 = 2.0;

/// While an animation plays on the player: why it must stop now (a refusal, or moving).
pub fn stop_reason(c: &Checks, speed: Option<f32>) -> Option<&'static str> {
    refusal(c).or_else(|| speed.filter(|s| s.is_finite() && *s > MOVE_SPEED).map(|_| "moving"))
}

// ---- moving stops it

/// The left stick (dead-zoned, -1..1) leaning this far is a move.
pub const MOVE_STICK: f32 = 0.35;

/// A move input: the left stick off rest, or a movement key (W A S D, Space) held.
pub fn move_input(left: (f32, f32), keys: bool) -> bool {
    keys || (left.0 * left.0 + left.1 * left.1).sqrt() >= MOVE_STICK
}

/// Moving stops the animation, but only once the controls were at rest after it started (the stick that picked the
/// slice, or a key still held, must not stop it at once).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoveWatch {
    armed: bool,
}

impl MoveWatch {
    /// A new animation started: wait for rest first.
    pub fn reset(&mut self) {
        self.armed = false;
    }
    /// True: stop now.
    pub fn step(&mut self, moving: bool) -> bool {
        if !self.armed {
            self.armed = !moving;
            return false;
        }
        moving
    }
}

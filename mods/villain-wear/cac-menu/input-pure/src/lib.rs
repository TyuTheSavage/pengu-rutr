//! Pure input logic for the studio's input hooks. No Windows types, no dependencies, nothing here blocks or
//! allocates, so the hooks can call it from any title thread.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering::*};

pub const VK_SHIFT: u32 = 0x10;
pub const VK_LSHIFT: u32 = 0xA0;
pub const VK_RSHIFT: u32 = 0xA1;
pub const VK_F3: u32 = 0x72;

// ---------------------------------------------------------------- vkey -> char

/// US-layout character for a virtual key: letters, digits, space, a few punctuation marks, the numpad.
/// Caps lock is ignored (only `shift` counts). Layout-aware typing (ToUnicode) is a later step and must
/// never be called inside a hook.
const VK_BACK: u32 = 0x08;

pub fn vk_to_char(vk: u32, shift: bool) -> Option<char> {
    let c = match vk {
        0x41..=0x5A => {
            let c = (b'a' + (vk - 0x41) as u8) as char;
            if shift { c.to_ascii_uppercase() } else { c }
        }
        0x30..=0x39 => {
            if shift { b")!@#$%^&*("[(vk - 0x30) as usize] as char } else { (b'0' + (vk - 0x30) as u8) as char }
        }
        0x20 => ' ',
        0x60..=0x69 => (b'0' + (vk - 0x60) as u8) as char,
        0x6A => '*',
        0x6B => '+',
        0x6D => '-',
        0x6E => '.',
        0x6F => '/',
        0xBA => if shift { ':' } else { ';' },
        0xBB => if shift { '+' } else { '=' },
        0xBC => if shift { '<' } else { ',' },
        0xBD => if shift { '_' } else { '-' },
        0xBE => if shift { '>' } else { '.' },
        0xBF => if shift { '?' } else { '/' },
        0xC0 => if shift { '~' } else { '`' },
        0xDB => if shift { '{' } else { '[' },
        0xDC => if shift { '|' } else { '\\' },
        0xDD => if shift { '}' } else { ']' },
        0xDE => if shift { '"' } else { '\'' },
        _ => return None,
    };
    Some(c)
}

// ---------------------------------------------------------------- edge detectors

/// Rising-edge detector over a level signal (a key state, a chord).
pub struct Edge(AtomicBool);
impl Edge {
    pub const fn new() -> Edge {
        Edge(AtomicBool::new(false))
    }
    /// True exactly when `down` went from false to true since the last call.
    pub fn update(&self, down: bool) -> bool {
        let prev = self.0.swap(down, AcqRel);
        down && !prev
    }
}
impl Default for Edge {
    fn default() -> Edge {
        Edge::new()
    }
}

/// XInput button masks.
pub const PAD_DPAD_DOWN: u16 = 0x0002;
pub const PAD_DPAD_LEFT: u16 = 0x0004;
pub const PAD_LB: u16 = 0x0100;
pub const PAD_RB: u16 = 0x0200;
/// SDL3 gamepad button indices (SDL_GamepadButton): left and right shoulder, d-pad down and left.
pub const SDL_BTN_LB: u32 = 9;
pub const SDL_BTN_RB: u32 = 10;
pub const SDL_BTN_DPAD_LEFT: u32 = 13;
pub const SDL_BTN_DPAD_DOWN: u32 = 12;

/// SDL3 gamepad axis indices (SDL_GamepadAxis).
pub const SDL_AXIS_LX: usize = 0;
pub const SDL_AXIS_LY: usize = 1;
pub const SDL_AXIS_RX: usize = 2;
pub const SDL_AXIS_RY: usize = 3;
pub const SDL_AXIS_LT: usize = 4;
pub const SDL_AXIS_RT: usize = 5;

/// SDL_GamepadButton index to XInput button mask, as the larp host maps them (larp-hle gameinput/sdl.rs
/// `BUTTONS`: south A, east B, west X, north Y, back and touchpad View, start Menu).
const SDL_TO_XINPUT: [(u32, u16); 15] = [
    (0, 0x1000),
    (1, 0x2000),
    (2, 0x4000),
    (3, 0x8000),
    (4, 0x0020),
    (6, 0x0010),
    (7, 0x0040),
    (8, 0x0080),
    (SDL_BTN_LB, PAD_LB),
    (SDL_BTN_RB, PAD_RB),
    (11, 0x0001),
    (SDL_BTN_DPAD_DOWN, PAD_DPAD_DOWN),
    (SDL_BTN_DPAD_LEFT, PAD_DPAD_LEFT),
    (14, 0x0008),
    (20, 0x0020),
];

/// An SDL button bit mask (bit = SDL_GamepadButton index) as an XInput button word.
pub fn sdl_to_xinput(bits: u32) -> u16 {
    SDL_TO_XINPUT.iter().filter(|&&(i, _)| bits & (1 << i) != 0).fold(0, |w, &(_, m)| w | m)
}

// ---------------------------------------------------------------- what the hooks do with a buffer

// ---------------------------------------------------------------- RAWINPUT layout (x64)

pub mod raw {

    pub const BTN_L_DOWN: u16 = 0x0001;
    pub const BTN_L_UP: u16 = 0x0002;
    pub const BTN_R_DOWN: u16 = 0x0004;
    pub const BTN_R_UP: u16 = 0x0008;
    pub const BTN_M_DOWN: u16 = 0x0010;
    pub const BTN_M_UP: u16 = 0x0020;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum RawEvent {
        /// `buttons` is usButtonFlags; `wheel` is the signed usButtonData (120 per notch) when the wheel flag
        /// is set, else 0. `absolute` motion (pen, remote desktop) carries no usable delta.
        Mouse { dx: i32, dy: i32, buttons: u16, wheel: i16, absolute: bool },
        Key { vkey: u16, make: u16, down: bool },
    }
}

// ---------------------------------------------------------------- XINPUT layout

pub mod xinput {
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct PadState {
        pub buttons: u16,
        pub lt: u8,
        pub rt: u8,
        pub lx: i16,
        pub ly: i16,
        pub rx: i16,
        pub ry: i16,
    }
}

// ---------------------------------------------------------------- lock-free pieces of the sink

const VALID: u32 = 1 << 31;

/// Fixed-capacity ring, many producers (CAS-reserved), ONE consumer. Never blocks, never allocates. A full
/// ring drops the new item and counts it; items are never overwritten. `N` must be a power of two so the u32
/// indices wrap cleanly. Values must be below 2^31.
pub struct Ring<const N: usize> {
    slots: [AtomicU32; N],
    head: AtomicU32,
    tail: AtomicU32,
    dropped: AtomicU32,
}

impl<const N: usize> Ring<N> {
    pub const fn new() -> Ring<N> {
        Ring::starting_at(0)
    }
    /// Test hook: start the indices near the u32 wrap point.
    pub const fn starting_at(start: u32) -> Ring<N> {
        assert!(N.is_power_of_two());
        Ring { slots: [const { AtomicU32::new(0) }; N], head: AtomicU32::new(start), tail: AtomicU32::new(start), dropped: AtomicU32::new(0) }
    }
    pub fn push(&self, v: u32) -> bool {
        debug_assert!(v & VALID == 0);
        loop {
            let h = self.head.load(Acquire);
            let t = self.tail.load(Acquire);
            if h.wrapping_sub(t) as usize >= N {
                self.dropped.fetch_add(1, Relaxed);
                return false;
            }
            if self.head.compare_exchange(h, h.wrapping_add(1), AcqRel, Acquire).is_ok() {
                self.slots[h as usize & (N - 1)].store(v | VALID, Release);
                return true;
            }
        }
    }
    /// Single consumer only. `None` when empty or when the next slot is reserved but not yet written.
    pub fn pop(&self) -> Option<u32> {
        let t = self.tail.load(Acquire);
        if t == self.head.load(Acquire) {
            return None;
        }
        let v = self.slots[t as usize & (N - 1)].swap(0, AcqRel);
        if v == 0 {
            return None;
        }
        self.tail.store(t.wrapping_add(1), Release);
        Some(v & !VALID)
    }
}
impl<const N: usize> Default for Ring<N> {
    fn default() -> Ring<N> {
        Ring::new()
    }
}

fn sat_add(a: &AtomicI32, v: i32) {
    let mut cur = a.load(Relaxed);
    while let Err(next) = a.compare_exchange_weak(cur, cur.saturating_add(v), Relaxed, Relaxed) {
        cur = next;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyEvent {
    pub vk: u16,
    pub down: bool,
}

/// Mouse bits used by the button accumulators.
pub const BTN_LEFT: u32 = 1;
pub const BTN_RIGHT: u32 = 2;
pub const BTN_MIDDLE: u32 = 4;

/// What the UI gets per frame from the accumulators.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Drain {
    pub dx: i32,
    pub dy: i32,
    /// Wheel in raw units (120 per notch).
    pub wheel: i32,
    /// Button edges since the last drain (bit masks of BTN_*).
    pub down: u32,
    pub up: u32,
}

pub const TOGGLE_DEBOUNCE_MS: u64 = 250;

/// Everything the hooks hand to the UI thread. All atomics: hooks never block. Fields of the pad state are
/// stored separately, so a reader can see a mix of two consecutive samples (harmless for a UI).
pub struct InputSink {
    dx: AtomicI32,
    dy: AtomicI32,
    wheel: AtomicI32,
    btn_down: AtomicU32,
    btn_up: AtomicU32,
    btn_held: AtomicU32,
    keys: Ring<64>,
    chars: Ring<64>,
    shift: AtomicBool,
    /// The window delivered WM_CHAR: typed text comes from it from then on (exact for any layout), not from key codes.
    wm_chars: AtomicBool,
    /// Backspace has come as a window key press: from then on it is taken only from there (the host's raw input
    /// and the rate-limited key scan can miss a quick tap; owner 2026-12-10: backspace did nothing in search).
    wm_back: AtomicBool,
    toggle: AtomicBool,
    last_toggle_ms: AtomicU64,
    f3: Edge,
    /// The key that opens and closes the menu: F3 by default; a host whose F3 is taken sets its own (`set_open_key`).
    open_vk: AtomicU32,
    raw_kbd_ms: AtomicU64,
    /// When raw input last carried a wheel turn (u64::MAX: never): window wheel messages are then not counted twice.
    raw_wheel_ms: AtomicU64,
    /// Raw input has carried a mouse button: window button messages are not counted from then on (never twice).
    raw_buttons: AtomicBool,
    pad_buttons: AtomicU32,
    pad_triggers: AtomicU32,
    pad_left: AtomicU32,
    pad_right: AtomicU32,
    sdl_buttons: AtomicU32,
    /// SDL buttons that went down since the studio last took them: a tap shorter than one studio tick still counts.
    sdl_pressed: AtomicU32,
    sdl_axes: [AtomicI32; 6],
}

impl InputSink {
    pub const fn new() -> InputSink {
        InputSink {
            dx: AtomicI32::new(0),
            dy: AtomicI32::new(0),
            wheel: AtomicI32::new(0),
            btn_down: AtomicU32::new(0),
            btn_up: AtomicU32::new(0),
            btn_held: AtomicU32::new(0),
            keys: Ring::new(),
            chars: Ring::new(),
            shift: AtomicBool::new(false),
            wm_chars: AtomicBool::new(false),
            wm_back: AtomicBool::new(false),
            toggle: AtomicBool::new(false),
            last_toggle_ms: AtomicU64::new(u64::MAX),
            f3: Edge::new(),
            open_vk: AtomicU32::new(VK_F3),
            raw_kbd_ms: AtomicU64::new(u64::MAX),
            raw_wheel_ms: AtomicU64::new(u64::MAX),
            raw_buttons: AtomicBool::new(false),
            pad_buttons: AtomicU32::new(0),
            pad_triggers: AtomicU32::new(0),
            pad_left: AtomicU32::new(0),
            pad_right: AtomicU32::new(0),
            sdl_buttons: AtomicU32::new(0),
            sdl_pressed: AtomicU32::new(0),
            sdl_axes: [const { AtomicI32::new(0) }; 6],
        }
    }

    // ---- producers (hook side)

    pub fn add_motion(&self, dx: i32, dy: i32) {
        if dx != 0 {
            sat_add(&self.dx, dx);
        }
        if dy != 0 {
            sat_add(&self.dy, dy);
        }
    }

    fn button(&self, bit: u32, down: bool) {
        if down {
            self.btn_down.fetch_or(bit, AcqRel);
            self.btn_held.fetch_or(bit, AcqRel);
        } else {
            self.btn_up.fetch_or(bit, AcqRel);
            self.btn_held.fetch_and(!bit, AcqRel);
        }
    }

    /// A key transition from raw input or the fallback scan. Tracks shift, queues the key event and, for a
    /// press, the typed character; the open key raises the toggle request.
    pub fn feed_key(&self, vk: u32, down: bool, now_ms: u64) {
        if matches!(vk, VK_SHIFT | VK_LSHIFT | VK_RSHIFT) {
            self.shift.store(down, Release);
        }
        if vk == self.open_vk.load(Acquire) {
            self.observe_open_key(down, now_ms);
        }
        if vk == VK_BACK && self.wm_back.load(Acquire) {
            return;
        }
        self.keys.push(vk & 0xFFFF | (down as u32) << 16);
        if down && !self.wm_chars.load(Acquire) {
            if let Some(c) = vk_to_char(vk, self.shift.load(Acquire)) {
                self.chars.push(c as u32);
            }
        }
    }

    /// One parsed raw event (read BEFORE the buffer is neutralised).
    pub fn feed_raw(&self, ev: raw::RawEvent, now_ms: u64) {
        match ev {
            raw::RawEvent::Mouse { dx, dy, buttons, wheel, absolute } => {
                if !absolute {
                    self.add_motion(dx, dy);
                }
                for (flag, bit, down) in [
                    (raw::BTN_L_DOWN, BTN_LEFT, true),
                    (raw::BTN_L_UP, BTN_LEFT, false),
                    (raw::BTN_R_DOWN, BTN_RIGHT, true),
                    (raw::BTN_R_UP, BTN_RIGHT, false),
                    (raw::BTN_M_DOWN, BTN_MIDDLE, true),
                    (raw::BTN_M_UP, BTN_MIDDLE, false),
                ] {
                    if buttons & flag != 0 {
                        self.raw_buttons.store(true, Release);
                        self.button(bit, down);
                    }
                }
                if wheel != 0 {
                    self.raw_wheel_ms.store(now_ms, Release);
                    sat_add(&self.wheel, wheel as i32);
                }
            }
            raw::RawEvent::Key { vkey, down, .. } => {
                self.raw_kbd_ms.store(now_ms, Release);
                self.feed_key(vkey as u32, down, now_ms);
            }
        }
    }

    /// The open key's level from the REAL key state: raises the toggle request on a press.
    /// The menu's open key for this host (PengVIn: F5, its F3 is the performance HUD; owner 12-12: Shift+F3 closed
    /// the menu because F3 still raised the toggle here).
    pub fn set_open_key(&self, vk: u32) {
        self.open_vk.store(vk, Release);
    }

    pub fn observe_open_key(&self, down: bool, now_ms: u64) {
        if self.f3.update(down) {
            self.request_toggle(now_ms);
        }
    }

    /// Debounced toggle request (the worker/UI thread calls focus.open/close on `take_toggle`).
    pub fn request_toggle(&self, now_ms: u64) {
        let last = self.last_toggle_ms.load(Acquire);
        if last == u64::MAX || now_ms.wrapping_sub(last) >= TOGGLE_DEBOUNCE_MS {
            self.last_toggle_ms.store(now_ms, Release);
            self.toggle.store(true, Release);
        }
    }

    pub fn set_pad(&self, s: xinput::PadState) {
        self.pad_buttons.store(s.buttons as u32, Relaxed);
        self.pad_triggers.store(s.lt as u32 | (s.rt as u32) << 8, Relaxed);
        self.pad_left.store(s.lx as u16 as u32 | (s.ly as u16 as u32) << 16, Relaxed);
        self.pad_right.store(s.rx as u16 as u32 | (s.ry as u16 as u32) << 16, Relaxed);
    }

    /// The SDL presses since the last call, as XInput button bits.
    pub fn take_sdl_presses(&self) -> u16 {
        sdl_to_xinput(self.sdl_pressed.swap(0, AcqRel))
    }

    // ---- consumer (UI thread)

    pub fn drain(&self) -> Drain {
        Drain {
            dx: self.dx.swap(0, AcqRel),
            dy: self.dy.swap(0, AcqRel),
            wheel: self.wheel.swap(0, AcqRel),
            down: self.btn_down.swap(0, AcqRel),
            up: self.btn_up.swap(0, AcqRel),
        }
    }
    pub fn pop_key(&self) -> Option<KeyEvent> {
        self.keys.pop().map(|v| KeyEvent { vk: (v & 0xFFFF) as u16, down: v >> 16 & 1 != 0 })
    }
    pub fn pop_char(&self) -> Option<char> {
        self.chars.pop().and_then(char::from_u32)
    }
    pub fn shift(&self) -> bool {
        self.shift.load(Acquire)
    }
    /// True once per request.
    pub fn take_toggle(&self) -> bool {
        self.toggle.swap(false, AcqRel)
    }
    /// The pad as the studio reads it: the XInput state merged with the SDL3 gamepad state (the larp host reads
    /// the pad through SDL3, so XInputGetState may never be called). Buttons are OR-ed; each stick and trigger
    /// takes whichever source is further from rest.
    pub fn pad(&self) -> xinput::PadState {
        let (t, l, r) = (self.pad_triggers.load(Relaxed), self.pad_left.load(Relaxed), self.pad_right.load(Relaxed));
        let x = xinput::PadState {
            buttons: self.pad_buttons.load(Relaxed) as u16,
            lt: t as u8,
            rt: (t >> 8) as u8,
            lx: l as u16 as i16,
            ly: (l >> 16) as u16 as i16,
            rx: r as u16 as i16,
            ry: (r >> 16) as u16 as i16,
        };
        let a = |i: usize| self.sdl_axis(i);
        let far = |p: i16, q: i16| if q.unsigned_abs() > p.unsigned_abs() { q } else { p };
        // SDL: y is positive down, triggers 0..=32767; XInput: y is positive up, triggers 0..=255
        let up = |v: i16| v.saturating_neg();
        let trig = |v: i16| (v.max(0) as u32 * 255 / 32767) as u8;
        xinput::PadState {
            buttons: x.buttons | sdl_to_xinput(self.sdl_buttons()),
            lt: x.lt.max(trig(a(SDL_AXIS_LT))),
            rt: x.rt.max(trig(a(SDL_AXIS_RT))),
            lx: far(x.lx, a(SDL_AXIS_LX)),
            ly: far(x.ly, up(a(SDL_AXIS_LY))),
            rx: far(x.rx, a(SDL_AXIS_RX)),
            ry: far(x.ry, up(a(SDL_AXIS_RY))),
        }
    }
    pub fn sdl_buttons(&self) -> u32 {
        self.sdl_buttons.load(Relaxed)
    }
    pub fn sdl_axis(&self, index: usize) -> i16 {
        self.sdl_axes.get(index).map_or(0, |a| a.load(Relaxed) as i16)
    }
}
impl Default for InputSink {
    fn default() -> InputSink {
        InputSink::new()
    }
}

// ---------------------------------------------------------------- import-slot chain repair (owner run 38)

pub mod shape;

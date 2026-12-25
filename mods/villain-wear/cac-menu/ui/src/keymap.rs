//! The keyboard and controller map, as pure functions the DLL calls (so it is host-tested here, not only on
//! Windows). Virtual-key codes are Windows VK values; pad bits are XInput `wButtons` masks.
//!
//! Keys that already mean something and must stay free of anything new: the open key F3, the compare key C
//! (held), the pad chord RB + D-pad Left (opens and closes; LB + D-pad Down until 12-12), and everything `key_of` and `pad_keys` map below.
//!
//! `Key::StudioFocus` (moves the focus between the studio panel, the camera buttons and the browser) is mapped to
//! V on the keyboard and to a tap of L3 (left stick click) on the pad (on release: see `TapHold`). V is unused by every other mapping and is the first
//! letter of "view"; it is ignored while the search box has the focus (the search box types it). L3 (left stick
//! click) is a pad button nothing else uses; R3 is left alone on purpose because the right stick orbits and a
//! stick click is easy to hit by accident while orbiting.
//!
//! Section camera on / off (owner 12-10 run 12: hair partly missing while our camera draws; the switch shows the
//! title's own camera for comparison, live, menu open): Numpad * (`VK_MULTIPLY`) and a hold of L3 past
//! `A_HOLD_MS`. Numpad * is the same with NumLock on or off and nothing else of ours, ViceHook (Insert, backtick),
//! Kerosene (F4 F5 F8 F11 F12, Pause, Scroll Lock), larp (F10) or Menyoo (F7) uses it. On the pad every button
//! already has a meaning, so L3 became a tap / hold pair like Start: a tap is StudioFocus, a hold the camera switch.
//! L3 is in no chord of ours or of the tools beside us (RB + D-pad Left opens and closes, LB + RB is Menyoo, LB the
//! Manual 6 clutch, Start Save / Wear). Neither raises a `Key`: the DLL handles them (`section_cam` lives there).


use crate::app::Key;

pub const VK_F3: u16 = 0x72;
pub const VK_C: u16 = 0x43;
pub const VK_V: u16 = 0x56;
pub const VK_NUMPAD4: u16 = 0x64;
pub const VK_NUMPAD6: u16 = 0x66;
pub const VK_NUMPAD8: u16 = 0x68;
pub const VK_NUMPAD2: u16 = 0x62;
pub const VK_ADD: u16 = 0x6B;
pub const VK_SUBTRACT: u16 = 0x6D;
/// Numpad *: the section camera on / off.
pub const VK_MULTIPLY: u16 = 0x6A;

pub const PAD_L3: u16 = 0x40;
/// Pad buttons that are not a `Key`: X is the compare hold (see `RawFrame::compare_held`).
pub const PAD_X: u16 = 0x4000;
/// A: not in `PAD_MAP` (the DLL tells a tap, Keep, from a hold, Combine). R3: the compare hold.
pub const PAD_A: u16 = 0x1000;
pub const PAD_R3: u16 = 0x80;
/// Start (Menu / Options): not in `PAD_MAP` either. A tap saves the look (on release), a hold past `A_HOLD_MS` asks to
/// Wear it on the player (`StartTapHold`). Chosen because every other button already has a meaning (D-pad, A, B, X, Y,
/// LB, RB, View, L3, R3, triggers) and Start is in no chord of ours or of the tools beside us: RB + D-pad Left opens and
/// closes, Menyoo opens on LB + RB, Manual 6 holds LB as the clutch. A hold (not a tap) for Wear, and a confirm card
/// after it, because Wear changes the player.
pub const PAD_START: u16 = 0x10;
/// How long A is held before it combines instead of keeping.
pub const A_HOLD_MS: u64 = 500;

/// A key press (down edge) as the interface's `Key`. `None` = not a studio key.
pub fn key_of(vk: u16, shift: bool) -> Option<Key> {
    Some(match vk {
        0x26 => Key::Up,
        0x28 => Key::Down,
        0x25 => Key::Left,
        0x27 => Key::Right,
        0x0D => Key::Accept,
        0x1B => Key::Back,
        0xBF => Key::Search,
        0x09 if shift => Key::TabPrev,
        0x09 => Key::TabNext,
        0x21 => Key::CatPrev,
        0x22 => Key::CatNext,
        0xBC => Key::VarPrev,
        0xBE => Key::VarNext,
        0x08 => Key::Backspace,
        0xDB => Key::Undo,
        0xDD => Key::Redo,
        0xDC if shift => Key::Wear,
        0xDC => Key::Save,
        0x24 => Key::Reset,
        0x2E => Key::ClearKind,
        VK_V => Key::StudioFocus,
        _ => return None,
    })
}

/// Pad button edges (and the trigger edges) as keys. `lt` / `rt` are (previous, current) trigger values.
pub fn pad_keys(prev: u16, cur: u16, lt: (u8, u8), rt: (u8, u8)) -> Vec<Key> {
    let edge = |bit: u16| cur & bit != 0 && prev & bit == 0;
    let mut k = Vec::new();
    for (bit, key) in PAD_MAP {
        if edge(bit) {
            k.push(key);
        }
    }
    // the triggers zoom the camera (owner, 2026-12-10); categories stay on the chip row and PgUp / PgDn
    let _ = (lt, rt);
    k
}

/// Held navigation repeats like a list in a console menu: the press itself moves once (an edge, from `pad_keys` or
/// the key event), then after `REPEAT_DELAY_MS` the held direction repeats, faster the longer it is held
/// (owner, 2026-12-10: "when I hold dpad down or up it should start to speed up").
pub const REPEAT_DELAY_MS: u64 = 350;
pub const NAV_DIRS: [Key; 4] = [Key::Up, Key::Down, Key::Left, Key::Right];

/// The gap between repeats after `held_ms` of holding.
pub fn repeat_gap_ms(held_ms: u64) -> u64 {
    match held_ms {
        0..=1200 => 110,
        1201..=2400 => 60,
        _ => 30,
    }
}

#[derive(Default)]
pub struct HoldRepeat {
    /// Per direction (Up, Down, Left, Right): when the hold began and when the next repeat is due.
    state: [Option<(u64, u64)>; 4],
}

impl HoldRepeat {
    /// `held` = which of `NAV_DIRS` is held now; returns the repeats due (at most one per direction per call).
    pub fn step(&mut self, now: u64, held: [bool; 4]) -> Vec<Key> {
        let mut out = Vec::new();
        for i in 0..4 {
            if !held[i] {
                self.state[i] = None;
                continue;
            }
            match self.state[i] {
                None => self.state[i] = Some((now, now + REPEAT_DELAY_MS)),
                Some((start, next)) if now >= next => {
                    out.push(NAV_DIRS[i]);
                    self.state[i] = Some((start, now + repeat_gap_ms(now - start)));
                }
                Some(_) => {}
            }
        }
        out
    }
}

/// Pad button mask to key. Public so a test can check the whole table for collisions. L3 is not here: its tap is
/// StudioFocus and its hold the section camera switch (`TapHold`, `l3_key`).
pub const PAD_MAP: [(u16, Key); 10] = [
    (0x1, Key::Up),
    (0x2, Key::Down),
    (0x4, Key::Left),
    (0x8, Key::Right),
    (0x2000, Key::Back),
    (0x100, Key::TabPrev),
    (0x200, Key::TabNext),
    (PAD_X, Key::Undo),
    (0x8000, Key::Redo),
    (0x20, Key::Categories),
];

/// What a tap / hold button did this tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TapHoldEv {
    /// Released before `A_HOLD_MS`.
    Tap,
    /// Held past `A_HOLD_MS` (once per hold; its release does nothing).
    Hold,
}

/// A button whose tap and hold mean two things (L3: StudioFocus / section camera switch).
#[derive(Clone, Copy, Debug, Default)]
pub struct TapHold {
    down_at: Option<u64>,
    fired: bool,
}

impl TapHold {
    pub fn step(&mut self, now: u64, held: bool) -> Option<TapHoldEv> {
        if held {
            let since = *self.down_at.get_or_insert(now);
            if !self.fired && now.saturating_sub(since) >= A_HOLD_MS {
                self.fired = true;
                return Some(TapHoldEv::Hold);
            }
            None
        } else if self.down_at.take().is_some() {
            let tap = !self.fired;
            self.fired = false;
            tap.then_some(TapHoldEv::Tap)
        } else {
            None
        }
    }

    pub fn clear(&mut self) {
        *self = TapHold::default();
    }
}

/// L3's tap as a key (StudioFocus); its hold is the DLL's section camera switch, not a key.
pub fn l3_key(ev: Option<TapHoldEv>) -> Option<Key> {
    (ev == Some(TapHoldEv::Tap)).then_some(Key::StudioFocus)
}

/// Start: a tap is Save (on release, so a hold never saves first), a hold past `A_HOLD_MS` is Wear (once, while held).
#[derive(Clone, Copy, Debug, Default)]
pub struct StartTapHold(TapHold);

impl StartTapHold {
    /// `held` = Start is down this tick. Returns the key due now, if any.
    pub fn step(&mut self, now: u64, held: bool) -> Option<Key> {
        self.0.step(now, held).map(|e| if e == TapHoldEv::Tap { Key::Save } else { Key::Wear })
    }

    /// The studio closed: a hold in progress is forgotten (never fires on the next open).
    pub fn clear(&mut self) {
        self.0.clear();
    }
}

/// Outcome of one tick of [`ClickHold`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClickHoldEv<T> {
    /// Normal left-click: pass `click = true` to the UI.
    Click,
    /// Left button was held on `T` for at least `A_HOLD_MS`: combine `T`.
    Combine(T),
}

/// Left-click tap / hold separator for combinable clothing/item cards.
///
/// Only presses that start over a combinable target (`target.is_some()`) are deferred to release
/// or `A_HOLD_MS`; presses anywhere else (tabs, buttons, sliders, colour wheels, scrollbars,
/// stage drag, modals) pass through as `ClickHoldEv::Click` immediately on press.
#[derive(Clone, Copy, Debug)]
pub struct ClickHold<T> {
    pending: Option<(u64, T)>,
    fired: bool,
}

impl<T> Default for ClickHold<T> {
    fn default() -> Self {
        Self { pending: None, fired: false }
    }
}

impl<T: Copy + PartialEq> ClickHold<T> {
    /// Advance by one tick.
    /// - `click`: fresh left-button down edge this tick.
    /// - `down`: left button is currently held.
    /// - `target`: combinable UI target currently under the pointer, if any.
    pub fn step(&mut self, now: u64, click: bool, down: bool, target: Option<T>) -> Option<ClickHoldEv<T>> {
        if click {
            self.pending = None;
            self.fired = false;
            if down {
                if let Some(t) = target {
                    self.pending = Some((now, t));
                    return None;
                }
            }
            // Non-combinable target, or press+release completed within one tick: instant click.
            return Some(ClickHoldEv::Click);
        }
        if down {
            if let Some((since, orig)) = self.pending {
                if target != Some(orig) {
                    self.pending = None;
                    self.fired = false;
                    return None;
                }
                if !self.fired && now.saturating_sub(since) >= A_HOLD_MS {
                    self.fired = true;
                    return Some(ClickHoldEv::Combine(orig));
                }
            }
            None
        } else if let Some((_, orig)) = self.pending.take() {
            let tap = !self.fired && target == Some(orig);
            self.fired = false;
            tap.then_some(ClickHoldEv::Click)
        } else {
            self.fired = false;
            None
        }
    }

    pub fn clear(&mut self) {
        self.pending = None;
        self.fired = false;
    }
}

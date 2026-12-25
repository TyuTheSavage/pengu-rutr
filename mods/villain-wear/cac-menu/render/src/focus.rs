//! Who owns the player's input. The title owns it by default and every intercepted call passes through
//! untouched; the studio owns it only after an explicit `open`, and gives it back on `close`, on a fault, at
//! shutdown, when the title window is not in front, and when the UI stops answering (a watchdog), so a hung
//! or crashed studio can never leave the title without input.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};

/// If the studio's UI has not stamped a heartbeat for this long while it owns input, the title takes it back.
pub const WATCHDOG_MS: u64 = 750;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Owner {
    Game,
    Studio,
}

/// An input-related call the DLL intercepts in the title's imports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Call {
    AsyncKeyState,
    KeyState,
    KeyboardState,
    RawInputMouse,
    RawInputKeyboard,
    XInputState,
    SdlGamepadButton,
    SdlGamepadAxis,
    /// `ClipCursor`; `clear` is true when the title asks to remove the clip.
    ClipCursor { clear: bool },
    SetCursorPos,
    ShowCursor,
    GetCursorPos,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Call the real function.
    Pass,
    /// Do not call it; return the neutral answer (key up, no raw motion, pad at rest).
    Neutral,
    /// Do not call it; report success without doing anything (the title's cursor recentring).
    Swallow,
    /// Call the real `ClipCursor(NULL)` instead: the studio's cursor must be free to move.
    Unclip,
}

pub struct Focus {
    /// 0 = the title owns input; otherwise the studio owns it and the value is `heartbeat_ms + 1`. One word, so the
    /// watchdog's compare_exchange names the heartbeat it judged stale and cannot undo a newer `open`.
    state: AtomicU64,
    window_active: AtomicBool,
    dead: AtomicBool,
    watchdog_trips: AtomicU64,
}

impl Default for Focus {
    fn default() -> Focus {
        Focus::new()
    }
}

impl Focus {
    pub fn new() -> Focus {
        Focus { state: AtomicU64::new(0), window_active: AtomicBool::new(true), dead: AtomicBool::new(false), watchdog_trips: AtomicU64::new(0) }
    }

    /// The studio asks for input (the player pressed the open key). Refused after a fault or at shutdown.
    pub fn open(&self, now_ms: u64) -> bool {
        if self.dead.load(Acquire) {
            return false;
        }
        self.state.store(now_ms.saturating_add(1), Release);
        // a kill that raced in between must win
        if self.dead.load(Acquire) {
            self.state.store(0, Release);
            return false;
        }
        true
    }

    /// The UI is alive: call once per UI frame while the studio is open. Never reopens a closed or tripped state.
    pub fn heartbeat(&self, now_ms: u64) {
        let mut cur = self.state.load(Acquire);
        while cur != 0 {
            match self.state.compare_exchange_weak(cur, now_ms.saturating_add(1), AcqRel, Acquire) {
                Ok(_) => return,
                Err(c) => cur = c,
            }
        }
    }

    pub fn close(&self) {
        self.state.store(0, Release);
    }

    /// A fault or shutdown: the title owns input for good.
    pub fn kill(&self) {
        self.dead.store(true, Release);
        self.state.store(0, Release);
    }

    pub fn set_window_active(&self, active: bool) {
        self.window_active.store(active, Release);
    }

    pub fn watchdog_trips(&self) -> u64 {
        self.watchdog_trips.load(Relaxed)
    }

    /// Who owns input right now (applies the watchdog and the window rule).
    pub fn owner(&self, now_ms: u64) -> Owner {
        let cur = self.state.load(Acquire);
        if cur == 0 || self.dead.load(Acquire) || !self.window_active.load(Acquire) {
            return Owner::Game;
        }
        // abs_diff: a stamp far ahead of this thread's clock (other time base, wrap) also counts as silence
        if now_ms.abs_diff(cur - 1) > WATCHDOG_MS {
            // the UI went quiet: hand input back (once) and remember it. Only if nobody stamped since we looked.
            if self.state.compare_exchange(cur, 0, AcqRel, Acquire).is_ok() {
                self.watchdog_trips.fetch_add(1, Relaxed);
            }
            return Owner::Game;
        }
        Owner::Studio
    }

    /// What the hook for `call` should do. Total: with the title owning input this is always `Pass`.
    pub fn verdict(&self, call: Call, now_ms: u64) -> Verdict {
        if self.owner(now_ms) == Owner::Game {
            return Verdict::Pass;
        }
        match call {
            Call::AsyncKeyState | Call::KeyState | Call::KeyboardState | Call::RawInputMouse | Call::RawInputKeyboard | Call::XInputState | Call::SdlGamepadButton | Call::SdlGamepadAxis => Verdict::Neutral,
            Call::ClipCursor { clear: true } => Verdict::Pass,
            Call::ClipCursor { clear: false } => Verdict::Unclip,
            Call::SetCursorPos => Verdict::Swallow,
            // our own cursor is drawn in the canvas; reading the position or toggling visibility is harmless
            Call::ShowCursor | Call::GetCursorPos => Verdict::Pass,
        }
    }
}

//! Pure decision of `card_capture::owner_input`: which part of one menu frame's input means the owner is at the
//! controls. Std only. Unattended capture runs (12-12 05:31:07, 05:45:17) ended photo sessions with
//! `why=owner_input` with nobody present; a pointer that appears or disappears (menu canvas republish, focus change)
//! counted as a move, and so did sub-pixel float noise from the window-to-canvas mapping. Neither is the owner.
//! Real input (keys, pad, buttons, wheel, typing, a move of a whole pixel or more) still fires at once.

/// A pointer step below this many canvas pixels (both axes) is rescaling noise, not a hand on the mouse.
pub const MOVE_PX: f32 = 1.0;
/// One diagnostic line per this many ms at most.
pub const LOG_EVERY_MS: u64 = 1_000;

/// What one frame carried, reduced to what the decision reads.
#[derive(Clone, Debug, Default)]
pub struct Frame {
    pub pos: Option<(f32, f32)>,
    pub keys: usize,
    pub pad: bool,
    pub compare_held: bool,
    pub click: bool,
    pub button_down: bool,
    pub wheel: bool,
    pub typed: bool,
}

#[derive(Default)]
pub struct Tracker {
    /// The last pointer place the owner could have put it at (updated by real steps and the first sighting).
    last: Option<(f32, f32)>,
    fired_before: bool,
    last_log: Option<u64>,
}

impl Tracker {
    pub const fn new_const() -> Tracker {
        Tracker { last: None, fired_before: false, last_log: None }
    }

    /// The menu is closed: forget the pointer place. The menu or game may warp the cursor (window centre) as it opens,
    /// so the first sample after the next open is a new baseline, not a move. Keys, pad, clicks etc are unaffected.
    pub fn menu_closed(&mut self) {
        self.last = None;
    }

    /// The field that says the owner is there, None = nobody.
    pub fn fired(&mut self, f: &Frame) -> Option<&'static str> {
        let mut moved = false;
        if let Some((x, y)) = f.pos {
            match self.last {
                Some((lx, ly)) if (x - lx).abs() >= MOVE_PX || (y - ly).abs() >= MOVE_PX => {
                    moved = true;
                    self.last = Some((x, y));
                }
                Some(_) => {}
                // first sighting (or back after the pointer was away): where it is, not a move
                None => self.last = Some((x, y)),
            }
        }
        // a pointer that is gone keeps its last place: coming back to the same spot is no move
        if moved {
            Some("pointer_moved")
        } else if f.keys > 0 {
            Some("keys")
        } else if f.pad {
            Some("pad")
        } else if f.compare_held {
            Some("compare_held")
        } else if f.click {
            Some("click")
        } else if f.button_down {
            Some("button_down")
        } else if f.wheel {
            Some("wheel")
        } else if f.typed {
            Some("typed")
        } else {
            None
        }
    }

    /// Whether a diagnostic line is due for this result: on the transition to firing, at most once per `LOG_EVERY_MS`.
    pub fn log_due(&mut self, fired: bool, now: u64) -> bool {
        let rising = fired && !self.fired_before;
        self.fired_before = fired;
        if rising && self.last_log.map_or(true, |t| now.saturating_sub(t) >= LOG_EVERY_MS) {
            self.last_log = Some(now);
            return true;
        }
        false
    }
}

//! Pure parts of the nail cards retaken on the player in the nail salon (`card_capture_target = player`, owner 12-17):
//! the nail category test, the player's look with one nail item, the salon camera check and the dress state the
//! capture driver reads instead of the takeover's. No title access here; the title side is `card_player`.

use std::collections::BTreeSet;

/// The categories whose cards are retaken in the salon.
pub fn is_nail_category(cat: &str) -> bool {
    matches!(cat, "Nails" | "Fingernails")
}

/// `original` without any nail item, plus `item` (None: the original nails stay).
pub fn nail_look(original: &[u32], is_nail: &dyn Fn(u32) -> bool, item: Option<u32>) -> Vec<u32> {
    match item {
        None => original.to_vec(),
        Some(i) => original.iter().copied().filter(|x| !is_nail(*x)).chain(std::iter::once(i)).collect(),
    }
}

/// The salon nail camera's fov band (12-11 session: fov 14; other shop cameras and gameplay are far from it).
pub const CAM_FOV_MIN: f32 = 12.0;
pub const CAM_FOV_MAX: f32 = 20.0;
/// How near the camera stands to the player's left hand (the session's focus was about 0.43 m).
pub const CAM_HAND_MAX_M: f32 = 1.0;
/// The camera must stay off this long before the salon camera counts as gone (one bad read must not restore the nails).
pub const CAM_OFF_MS: u64 = 1_500;

/// This one reading looks like the salon nail camera: a narrow lens within `CAM_HAND_MAX_M` of the left hand.
pub fn nail_cam_matches(fov: f32, cam_pos: [f32; 3], hand: Option<[f32; 3]>) -> bool {
    let Some(h) = hand else { return false };
    let d = (0..3).map(|i| (cam_pos[i] - h[i]).powi(2)).sum::<f32>().sqrt();
    fov.is_finite() && (CAM_FOV_MIN..=CAM_FOV_MAX).contains(&fov) && d.is_finite() && d <= CAM_HAND_MAX_M
}

/// The salon camera as the capture sees it: on at the first match, off after `CAM_OFF_MS` without one.
pub struct CamGate {
    on: bool,
    last_match: u64,
}

impl CamGate {
    pub const fn new() -> CamGate {
        CamGate { on: false, last_match: 0 }
    }

    pub fn step(&mut self, now: u64, matched: bool) -> bool {
        if matched {
            self.on = true;
            self.last_match = now;
        } else if self.on && now.saturating_sub(self.last_match) > CAM_OFF_MS {
            self.on = false;
        }
        self.on
    }
}

/// How long the player's worn list may lack the asked look before the card is given up.
pub const DRESS_TIMEOUT_MS: u64 = 5_000;

/// What the driver reads of the dress each tick (the takeover's `Tk` in the player's case).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct DressView {
    /// 0 original look worn, 1 a change is under way, 2 the asked item is worn.
    pub kind: u8,
    pub item: u32,
    /// When `(kind, item)` last changed.
    pub since: u64,
}

pub struct DressOut {
    pub view: DressView,
    /// A look to put on the player now (one request per change).
    pub request: Option<Vec<u32>>,
    /// An item the player never wore within `DRESS_TIMEOUT_MS`.
    pub failed: Option<u32>,
}

/// Which nail the player is asked to wear and what they wear, step by step (UI thread, once per tick).
#[derive(Default)]
pub struct PlayerDress {
    original: Option<Vec<u32>>,
    target: Option<u32>,
    requested: bool,
    asked_at: u64,
    view: DressView,
}

impl PlayerDress {
    /// Wear this nail item.
    pub fn pick(&mut self, item: u32) {
        if self.target != Some(item) {
            self.target = Some(item);
            self.requested = false;
        }
    }

    /// Wear the original nails again.
    pub fn restore(&mut self) {
        if self.target.take().is_some() {
            self.requested = false;
        }
    }

    pub fn step(&mut self, now: u64, busy: bool, worn: Option<&[u32]>, is_nail: &dyn Fn(u32) -> bool) -> DressOut {
        let mut out = DressOut { view: self.view, request: None, failed: None };
        let Some(w) = worn.filter(|_| !busy) else {
            // nothing known yet: idle until a first look was read; a busy dress or an unread list holds the picture back
            let kind = if self.original.is_some() || busy { 1 } else { 0 };
            out.view = self.set_view(now, kind, if kind == 1 { self.target.unwrap_or(0) } else { 0 });
            return out;
        };
        let nails = |l: &[u32]| l.iter().copied().filter(|x| is_nail(*x)).collect::<BTreeSet<u32>>();
        if self.original.is_none() {
            self.original = Some(w.to_vec());
        }
        let original = self.original.as_deref().unwrap_or(&[]);
        let done = match self.target {
            Some(i) => w.contains(&i),
            None => nails(w) == nails(original),
        };
        if done {
            out.view = match self.target {
                Some(i) => self.set_view(now, 2, i),
                None => self.set_view(now, 0, 0),
            };
        } else if !self.requested {
            self.requested = true;
            self.asked_at = now;
            out.request = Some(nail_look(original, is_nail, self.target));
            out.view = self.set_view(now, 1, self.target.unwrap_or(0));
        } else if now.saturating_sub(self.asked_at) > DRESS_TIMEOUT_MS {
            // given up: the original nails are put back at once (a late arrival must not stay in the next picture)
            out.failed = self.target.take();
            self.requested = false;
            out.view = self.set_view(now, 1, 0);
        } else {
            out.view = self.set_view(now, 1, self.target.unwrap_or(0));
        }
        out
    }

    fn set_view(&mut self, now: u64, kind: u8, item: u32) -> DressView {
        if (self.view.kind, self.view.item) != (kind, item) {
            self.view = DressView { kind, item, since: now };
        }
        self.view
    }
}

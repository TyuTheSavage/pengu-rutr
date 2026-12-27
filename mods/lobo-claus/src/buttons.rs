//! The basketball's buttons, for him. A press goes to him only while it means him, and to the title otherwise.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use crate::animal::joaat;
use pengvin_mod::Host;
use pengvin_mod::input::{MOUSE_LEFT, MOUSE_RIGHT, PAD_A, PAD_LEFT_SHOULDER, PAD_X, Pad};

/// What the player can do with him now: pick him up, pat him, or shoot him because he is in their hands.
pub const REACH: u8 = 1;
pub const HEAD: u8 = 2;
pub const HELD: u8 = 4;
/// Or give the snowman a cookie.
pub const GIFT: u8 = 8;

const LIFT: u8 = 1;
const PAT: u8 = 2;
const SHARE: u8 = 4;
/// The key that shares a cookie, the one the title draws beside the word.
const SHARE_KEY: u8 = b'F';
/// A shoulder button held longer than this is meant for the title's weapon wheel.
const TAP: Duration = Duration::from_millis(250);
/// Without news from `tick` for this long the title is in a menu or loading, and its buttons are its own.
const STALE: Duration = Duration::from_millis(250);
const PRESSED: f32 = 0.3;

/// What the player asks for in this moment.
#[derive(Clone, Copy, Default)]
pub struct Wish {
    pub pat: bool,
    pub lift: bool,
    pub share: bool,
    /// The throw is wound up for so many seconds now.
    pub winds: Option<f32>,
    /// It was let go after this many seconds.
    pub shot: Option<f32>,
}

impl Wish {
    pub fn add(&mut self, more: Self) {
        self.pat |= more.pat;
        self.lift |= more.lift;
        self.share |= more.share;
        self.winds = more.winds;
        self.shot = more.shot.or(self.shot);
    }
}

/// One controller's buttons that are his until they are let go.
#[derive(Clone, Copy, Default)]
struct Taken {
    before: u32,
    lift: Option<Instant>,
    pat: bool,
    share: bool,
    aim: bool,
    shot: Option<Instant>,
}

#[derive(Default)]
pub struct Buttons {
    can: Mutex<Option<(u8, Instant)>>,
    asks: AtomicU8,
    shot: AtomicU32,
    mouse_aim: AtomicBool,
    pads: Mutex<[Taken; 8]>,
    mouse: Mutex<Option<Instant>>,
    /// The last thing the title heard of came from a controller: then it shows its buttons.
    on_pad: AtomicBool,
}

impl Buttons {
    fn can(&self, what: u8) -> bool {
        self.can
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some_and(|(can, when)| can & what != 0 && when.elapsed() < STALE)
    }

    pub fn allow(&self, can: u8) {
        *self.can.lock().unwrap_or_else(PoisonError::into_inner) = Some((can, Instant::now()));
    }

    pub fn wish(&self) -> Wish {
        let asks = self.asks.swap(0, Relaxed);
        let shot = f32::from_bits(self.shot.swap(0, Relaxed));
        Wish {
            pat: asks & PAT != 0,
            lift: asks & LIFT != 0,
            share: asks & SHARE != 0,
            winds: self.winds(),
            shot: (shot > 0.0).then_some(shot),
        }
    }

    fn winds(&self) -> Option<f32> {
        let mouse = *self.mouse.lock().unwrap_or_else(PoisonError::into_inner);
        let pads = self.pads.lock().unwrap_or_else(PoisonError::into_inner);
        mouse
            .or_else(|| pads.iter().find_map(|pad| pad.shot))
            .map(|since| since.elapsed().as_secs_f32())
    }

    fn shoot(&self, since: Instant) {
        self.shot
            .store(since.elapsed().as_secs_f32().max(0.01).to_bits(), Relaxed);
    }

    pub fn key(&self, key: u8, down: bool, repeats: u16) -> bool {
        if !down || repeats > 0 {
            return false;
        }
        let kept = self.takes(key);
        if !kept {
            self.on_pad.store(false, Relaxed);
        }
        kept
    }

    /// Whether the title last heard of a controller. It never hears of the presses that are his.
    pub fn on_pad(&self) -> bool {
        self.on_pad.load(Relaxed)
    }

    fn takes(&self, key: u8) -> bool {
        let ask = match key {
            b'R' if self.can(HELD) || self.can(REACH) && !self.mouse_aim.load(Relaxed) => LIFT,
            b'E' if self.can(HEAD) => PAT,
            SHARE_KEY if self.can(HEAD | GIFT) => SHARE,
            _ => return false,
        };
        self.asks.fetch_or(ask, Relaxed);
        true
    }

    /// Never keeps the mouse from the title, or the camera would stand still: `tick` switches the title's punch off.
    pub fn mouse(&self, buttons: u8, moved: i32) {
        let buttons = u32::from(buttons);
        if buttons != 0 || moved > 2 {
            self.on_pad.store(false, Relaxed);
        }
        self.mouse_aim.store(buttons & MOUSE_RIGHT != 0, Relaxed);
        let mut since = self.mouse.lock().unwrap_or_else(PoisonError::into_inner);
        if buttons & MOUSE_LEFT == 0 {
            if let Some(since) = since.take() {
                self.shoot(since);
            }
        } else if since.is_none() && self.can(HELD) {
            *since = Some(Instant::now());
        }
    }

    pub fn pad(&self, slot: u32, connected: bool, pad: &mut Pad) -> u32 {
        let mut pads = self.pads.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(his) = pads.get_mut(slot as usize).filter(|_| connected) else {
            return 0;
        };
        let new = pad.buttons & !his.before;
        his.before = pad.buttons;
        let mut taken = 0;

        let held = self.can(HELD);
        if new & PAD_LEFT_SHOULDER != 0 && (held || self.can(REACH) && pad.left_trigger < PRESSED) {
            his.lift = Some(Instant::now());
        }
        if let Some(since) = his.lift {
            if since.elapsed() > TAP {
                his.lift = None;
            } else if pad.buttons & PAD_LEFT_SHOULDER == 0 {
                his.lift = None;
                self.asks.fetch_or(LIFT, Relaxed);
            } else {
                taken |= PAD_LEFT_SHOULDER;
            }
        }

        if new & PAD_A != 0 && self.can(HEAD) {
            his.pat = true;
            self.asks.fetch_or(PAT, Relaxed);
        }
        his.pat &= pad.buttons & PAD_A != 0;
        if his.pat {
            taken |= PAD_A;
        }
        if new & PAD_X != 0 && self.can(HEAD | GIFT) {
            his.share = true;
            self.asks.fetch_or(SHARE, Relaxed);
        }
        his.share &= pad.buttons & PAD_X != 0;
        if his.share {
            taken |= PAD_X;
        }

        // nothing to aim with while he is in the player's hands
        his.aim = pad.left_trigger > PRESSED && (his.aim || held);
        if pad.right_trigger > PRESSED {
            if held && his.shot.is_none() {
                his.shot = Some(Instant::now());
            }
        } else if let Some(since) = his.shot.take() {
            self.shoot(since);
        }
        if held || his.aim {
            pad.left_trigger = 0.0;
        }
        if held || his.shot.is_some() {
            pad.right_trigger = 0.0;
        }
        let tips = |x: f32, y: f32| x.hypot(y) > 0.2;
        if new & !taken != 0
            || pad.left_trigger.max(pad.right_trigger) > PRESSED
            || tips(pad.left_x, pad.left_y)
            || tips(pad.right_x, pad.right_y)
        {
            self.on_pad.store(true, Relaxed);
        }
        taken
    }
}

/// While he is in the player's hands: no punch and no fighting stance from the mouse, for this frame.
pub fn quiet_fists(host: Host) {
    off(
        host,
        &[
            "INPUT_ATTACK",
            "INPUT_AIM",
            "INPUT_MELEE_ATTACK",
            "INPUT_MELEE_GRAPPLE",
            "INPUT_MELEE_STRAFE",
            "INPUT_INTERACT_LOCKON",
        ],
    );
}

/// While the player bends down to him: no step away, for this frame.
pub fn quiet_feet(host: Host) {
    off(
        host,
        &[
            "INPUT_MOVE_LR",
            "INPUT_MOVE_UD",
            "INPUT_SPRINT",
            "INPUT_JUMP",
        ],
    );
}

fn off(host: Host, controls: &[&str]) {
    for control in controls {
        // SAFETY: on the script thread; group 0, the control's hash, on. It lasts for one frame.
        unsafe {
            host.natives()
                .call_void(0xF863_0943_0166_4992, &[0, joaat(control).into(), 1]);
        }
    }
}

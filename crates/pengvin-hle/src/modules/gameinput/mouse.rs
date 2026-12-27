use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use super::{
    DOWN, KeyState, LEFT, LEFT_SHOULDER, PadState, RIGHT, RIGHT_SHOULDER, RIGHT_STICK, UP, lock,
    merged, pc_keyboard,
};

mod native;
pub(super) use native::{
    minigame_stick, next_snapshot_seq, read, read_native, read_native_with, read_with,
    release_preview, sample_for_frame, wheel_pointer_stick,
};

/// Only once the runtime has started RICO on the title: the title subscribes nothing to its keyboard, so without RICO's relay no key reaches it.
pub(super) fn native_input() -> bool {
    rico::keyboard_events::started()
}

const UNSET: u32 = 0;
static MOUSE_SENSITIVITY: AtomicU32 = AtomicU32::new(UNSET);
static AIM_SENSITIVITY: AtomicU32 = AtomicU32::new(UNSET);

pub fn set_mouse_sensitivity(sensitivity: crate::settings::Sensitivity) {
    MOUSE_SENSITIVITY.store(sensitivity.get().to_bits(), Ordering::Relaxed);
}

pub fn set_aim_sensitivity(sensitivity: crate::settings::Sensitivity) {
    AIM_SENSITIVITY.store(sensitivity.get().to_bits(), Ordering::Relaxed);
}

fn live(sensitivity: &AtomicU32) -> Option<f32> {
    match sensitivity.load(Ordering::Relaxed) {
        UNSET => None,
        bits => Some(f32::from_bits(bits)),
    }
}

pub(super) fn sensitivity() -> f32 {
    live(&MOUSE_SENSITIVITY).unwrap_or_else(|| crate::settings::settings().mouse_sensitivity.get())
}

fn aim_sensitivity() -> f32 {
    live(&AIM_SENSITIVITY).unwrap_or_else(|| crate::settings::settings().mouse_aim_sensitivity.get())
}

fn aiming() -> bool {
    if rico::enabled() {
        return rico::turn::aiming_now();
    }
    right_button_down()
}

fn right_button_down() -> bool {
    pengvin_win32::window::pointer().is_some_and(|p| p.buttons[1])
}

#[derive(Default)]
struct Motion {
    preview: Option<Preview>,
    pending: [f32; 2],
    velocity: [f32; 2],
    last_stick: [f32; 2],
    sampled: Option<Instant>,
    last_raw: Option<Instant>,
    idle_frames: u8,
}

impl Motion {
    fn add(&mut self, dx: f32, dy: f32, now: Instant, from_raw: bool) {
        if dx != 0.0 || dy != 0.0 {
            self.pending[0] += dx;
            self.pending[1] -= dy;
            if from_raw {
                self.last_raw = Some(now);
            }
        }
    }

    fn take_counts(&mut self) -> [f32; 2] {
        let [x, y] = std::mem::take(&mut self.pending);
        [x, -y]
    }

    fn sample_frame(&mut self, now: Instant, sens: f32) -> [f32; 2] {
        if let Some(prev) = self.sampled
            && now.duration_since(prev) < Duration::from_millis(4)
        {
            return self.last_stick;
        }
        let dt = self
            .sampled
            .replace(now)
            .map_or(0.033, |t| now.duration_since(t).as_secs_f32())
            .clamp(0.008, 0.150);

        let mut deltas = std::mem::take(&mut self.pending);
        let t = rico::mouse_tune::current();
        let sens = t.sens.unwrap_or(sens);
        let aim_sens = t.aim_sens.unwrap_or_else(aim_sensitivity);
        let sens = if aiming() { sens * aim_sens } else { sens };
        deltas[0] *= sens;
        deltas[1] *= sens * t.y_ratio;

        let smooth = t.smoothing;
        let moved = deltas[0] != 0.0 || deltas[1] != 0.0;
        if !moved {
            self.idle_frames = self.idle_frames.saturating_add(1);
            if smooth == 0.0 || self.idle_frames >= 2 {
                self.velocity = [0.0; 2];
                self.last_stick = [0.0; 2];
                return [0.0; 2];
            }
            self.velocity[0] *= smooth;
            self.velocity[1] *= smooth;
        } else {
            self.idle_frames = 0;
            let target_x = deltas[0] / (dt * t.full_speed);
            let target_y = deltas[1] / (dt * t.full_speed);
            let blend = 1.0 - smooth;
            self.velocity[0] += blend * (target_x - self.velocity[0]);
            self.velocity[1] += blend * (target_y - self.velocity[1]);
        }

        let [x, y] = self.velocity;
        let len = x.hypot(y);
        if len < 0.004 {
            self.last_stick = [0.0; 2];
            return [0.0; 2];
        }
        let shaped = len.min(1.0).powf(1.0 / t.curve);
        let gain = (t.deadzone + (1.0 - t.deadzone) * shaped) / len;
        self.last_stick = [(x * gain).clamp(-1.0, 1.0), (y * gain).clamp(-1.0, 1.0)];
        self.last_stick
    }
}

pub(super) fn menu_mouse_step() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !rico::enabled() || rico::settings::settings().rico.menu_mouse_step
    })
}

#[derive(Default)]
pub(super) struct MenuStepper {
    acc_x: i32,
    acc_y: i32,
    last_motion: u64,
}

impl MenuStepper {
    const STEP_X: i32 = 56;
    const STEP_Y: i32 = 42;
    const IDLE_US: u64 = 250_000;

    pub(super) fn clear(&mut self) {
        self.acc_x = 0;
        self.acc_y = 0;
        self.last_motion = 0;
    }

    pub(super) fn step(&mut self, now_us: u64, (dx, dy): (i32, i32)) -> u32 {
        if now_us.saturating_sub(self.last_motion) > Self::IDLE_US {
            self.acc_x = 0;
            self.acc_y = 0;
        }
        if dx != 0 || dy != 0 {
            self.acc_x = self.acc_x.saturating_add(dx);
            self.acc_y = self.acc_y.saturating_add(dy);
            self.last_motion = now_us;
        }
        let mut bits = 0u32;
        if self.acc_y <= -Self::STEP_Y {
            bits |= UP;
            self.acc_y += Self::STEP_Y;
            self.acc_x = 0;
        } else if self.acc_y >= Self::STEP_Y {
            bits |= DOWN;
            self.acc_y -= Self::STEP_Y;
            self.acc_x = 0;
        } else if self.acc_x <= -Self::STEP_X {
            bits |= LEFT;
            self.acc_x += Self::STEP_X;
            self.acc_y = 0;
        } else if self.acc_x >= Self::STEP_X {
            bits |= RIGHT;
            self.acc_x -= Self::STEP_X;
            self.acc_y = 0;
        }
        bits
    }
}

/// A shop preview springs back to the front on a neutral stick. Hold the
/// deflection between mouse events. Reversing passes through centre before
/// turning the other way, independent of how far the previous sweep went.
#[derive(Default)]
struct Preview {
    travel: f32,
    reverse: f32,
    vertical: f32,
}

impl Preview {
    const CENTRE: f32 = MenuStepper::STEP_X as f32;
    const SIDE: f32 = 4.0 * Self::CENTRE;

    fn move_by(&mut self, dx: i32, dy: i32, sensitivity: f32) {
        // A held horizontal stick prevents the title from recentring pitch
        // in the tattoo preview. Give a vertical sweep the whole stick.
        if dy.unsigned_abs() > dx.unsigned_abs() {
            self.vertical += dy as f32 * sensitivity;
            if self.vertical.abs() >= Self::CENTRE {
                *self = Self::default();
            }
            return;
        }
        if dx != 0 {
            self.vertical = 0.0;
        }
        self.step(dx, sensitivity);
    }

    fn step(&mut self, dx: i32, sensitivity: f32) {
        if dx == 0 {
            return;
        }
        // Measure the net retreat from the end of the sweep. A few counts of
        // jitter in either direction neither recenter nor restart the gesture.
        let delta = dx as f32 * sensitivity;
        let advance = self.reverse + delta;
        if self.travel * advance < 0.0 {
            self.reverse = advance;
            if advance.abs() < 12.0 {
                return;
            }
            self.travel = 0.0;
        }
        self.reverse = 0.0;
        self.travel = (self.travel + advance).clamp(-Self::SIDE, Self::SIDE);
    }

    fn stick(&self) -> f32 {
        // The title ignores small GameInput deflections. Start above its
        // dead zone and limit the speed so a sweep settles at the side.
        let distance = self.travel.abs() - Self::CENTRE;
        if distance <= 0.0 {
            return 0.0;
        }
        self.travel.signum() * (0.28 + 0.10 * distance / (Self::SIDE - Self::CENTRE))
    }
}

#[derive(Default)]
pub(super) struct WheelStick {
    x: f32,
    y: f32,
}

impl WheelStick {
    const RADIUS: f32 = 95.0;
    const DEAD_ZONE: f32 = 0.14;

    pub(super) fn clear(&mut self) {
        self.x = 0.0;
        self.y = 0.0;
    }

    pub(super) fn is_clear(&self) -> bool {
        self.x == 0.0 && self.y == 0.0
    }

    pub(super) fn mark_open(&mut self) {
        self.x = 1.0;
    }

    pub(super) fn step(&mut self, (dx, dy): (i32, i32), sensitivity: f32) -> (f32, f32) {
        let scale = sensitivity.max(0.2) / Self::RADIUS;
        self.x += (dx as f32) * scale;
        self.y -= (dy as f32) * scale;
        let len = self.x.hypot(self.y);
        if len > 1.0 {
            self.x /= len;
            self.y /= len;
        }
        if len < Self::DEAD_ZONE {
            (0.0, 0.0)
        } else {
            (self.x, self.y)
        }
    }
}

#[derive(Default)]
pub(super) struct NativeMouse {
    pub(super) buttons: u8,
    pub(super) wheel: i32,
    pub(super) raw: (i32, i32),
    pub(super) stick: [f32; 2],
}

static DRIVING: AtomicBool = AtomicBool::new(false);
static WANTED: AtomicBool = AtomicBool::new(true);

fn in_wheel() -> bool {
    rico::keyboard_events::capture().wheel
}

fn in_minigame() -> bool {
    rico::keyboard_events::capture().minigame()
}

const MINIGAME_COUNTS: f32 = 400.0;

fn minigame_edge(point: Option<(f32, f32)>) -> (f32, f32) {
    let (x, y) = point.unwrap_or_default();
    let r = x.hypot(y);
    if r < 0.2 { (0.0, 0.0) } else { (x / r, y / r) }
}

fn within_circle(x: f32, y: f32) -> (f32, f32) {
    let r = x.hypot(y);
    if r > 1.0 { (x / r, y / r) } else { (x, y) }
}

fn wheel_slot_stick(pointer: (f32, f32)) -> (f32, f32) {
    match wheel_slot_at(pointer) {
        Some(k) => {
            // Slot k at k·45° counter-clockwise from the right (stick: up is +y).
            let a = k as f32 * std::f32::consts::FRAC_PI_4;
            (a.cos(), a.sin())
        }
        None => (0.0, 0.0),
    }
}

fn wheel_units(width: f32, height: f32) -> (f32, f32, f32) {
    wheel_layout(width, height, pengvin_game::ultrawide::live_output_aspect())
}

fn wheel_layout(width: f32, height: f32, aspect: Option<f32>) -> (f32, f32, f32) {
    let (width, height) = (width.max(1.0), height.max(1.0));
    // The compositor fits the picture inside the window. The wheel then fits
    // inside a centred 16:9 area of that picture. The pointer spans the window.
    let aspect = aspect.unwrap_or(width / height);
    let picture_h = height.min(width / aspect);
    let unit = picture_h.min(picture_h * aspect * 9.0 / 16.0);
    (unit, width / unit / 2.0, height / unit / 2.0)
}

fn route_motion(minigame: &mut Option<(f32, f32)>, dx: f32, dy: f32) {
    let route = rico::keyboard_events::capture();
    if route.minigame() {
        let (x, y) = minigame.unwrap_or_default();
        *minigame = Some(within_circle(
            x + dx / MINIGAME_COUNTS,
            y - dy / MINIGAME_COUNTS,
        ));
    } else if !route.wheel && (!route.menu || route.free_move) {
        rico::turn::feed(
            if route.cue { 0.0 } else { dx },
            dy,
            sensitivity(),
            aim_sensitivity(),
        );
    }
}

/// The weapon wheel's eight slot boxes measured from the title's wheel (1999 x 1126): centres in window heights from the wheel's
/// middle, y down, k·45° counter-clockwise from the right; every box 0.175 x 0.112.
const WHEEL_SLOTS: [(f32, f32); 8] = [
    (0.269, 0.0),
    (0.214, -0.149),
    (0.0, -0.250),
    (-0.214, -0.149),
    (-0.269, 0.0),
    (-0.214, 0.150),
    (0.0, 0.252),
    (0.214, 0.150),
];
const WHEEL_BOX_HALF: (f32, f32) = (0.0875, 0.056);
const WHEEL_MIDDLE: (f32, f32) = (-0.0013, -0.0124);
const WHEEL_MARGIN: f32 = 0.015;
const WHEEL_COUNTS_PER_HEIGHT: f32 = 1000.0;

fn wheel_slot_at((x, y): (f32, f32)) -> Option<usize> {
    slot_at((x - WHEEL_MIDDLE.0, y - WHEEL_MIDDLE.1))
}

/// Inside this many window heights of the wheel's middle the pointer picks no slot (the boxes start
/// at about 0.16).
const WHEEL_INNER: f32 = 0.12;

/// The slot under a pointer `(x, y)` from the wheel's middle: the box it is in (with [`WHEEL_MARGIN`] around
/// each), else, past [`WHEEL_INNER`], the slot whose direction is nearest the pointer's: the boxes
/// leave gaps beside the diagonal slots and end at about 0.36, and a pointer in a gap or flung past
/// the wheel still picks the slot it points at.
fn slot_at((x, y): (f32, f32)) -> Option<usize> {
    let distance = |&(cx, cy): &(f32, f32)| (x - cx).hypot(y - cy);
    let boxed = WHEEL_SLOTS
        .iter()
        .enumerate()
        .filter(|&(_, &(cx, cy))| (x - cx).abs() <= WHEEL_BOX_HALF.0 + WHEEL_MARGIN && (y - cy).abs() <= WHEEL_BOX_HALF.1 + WHEEL_MARGIN)
        .min_by(|a, b| distance(a.1).total_cmp(&distance(b.1)))
        .map(|(k, _)| k);
    if boxed.is_some() || x.hypot(y) < WHEEL_INNER {
        return boxed;
    }
    let angle = y.atan2(x);
    let off = |&(cx, cy): &(f32, f32)| {
        let d = (cy.atan2(cx) - angle).abs();
        d.min(std::f32::consts::TAU - d)
    };
    WHEEL_SLOTS
        .iter()
        .enumerate()
        .min_by(|a, b| off(a.1).total_cmp(&off(b.1)))
        .map(|(k, _)| k)
}

fn mouse_pad(pressed: u8, right_x: f32, right_y: f32, driving: bool) -> PadState {
    let mut pad = PadState {
        right_x,
        right_y,
        ..PadState::default()
    };
    if pressed & 4 != 0 {
        pad.buttons |= RIGHT_STICK;
    }
    if driving {
        if pressed & 1 != 0 {
            pad.buttons |= LEFT_SHOULDER;
        }
        if pressed & 2 != 0 {
            pad.buttons |= RIGHT_SHOULDER;
        }
    } else if !in_wheel() {
        pad.left_trigger = f32::from((pressed >> 1) & 1);
        pad.right_trigger = f32::from(pressed & 1);
    }
    pad
}

fn pc_pad(keys: &[KeyState], pressed: u8, [right_x, right_y]: [f32; 2], driving: bool) -> PadState {
    merged(pc_keyboard(keys, driving), mouse_pad(pressed, right_x, right_y, driving))
}

/// The mouse buttons the title gets: those held, less those already held when the capture began
/// (`blocked`, let go of one by one).
fn unblocked(blocked: &mut u8, held: u8) -> u8 {
    *blocked &= held;
    held & !*blocked
}

/// Both the input poll and the frame sample must offer the same axes. Explicit
/// menu stepping keeps the mouse outside the map, including in a preview.
pub(super) fn menu_stick(map: bool, preview: bool, step: bool, [x, y]: [f32; 2]) -> Option<PadState> {
    if map {
        Some(PadState { left_x: x, left_y: y, ..Default::default() })
    } else if preview && !step {
        Some(PadState { right_x: x, right_y: y, ..Default::default() })
    } else {
        None
    }
}

fn frame_pad(motion: &mut Motion, base: PadState) -> PadState {
    let route = rico::keyboard_events::capture();
    if rico::turn::owns_mouse() && !route.menu && !route.wheel {
        if route.cue {
            // Only horizontal motion belongs to the cue. Vertical motion still goes to look.
            motion.pending[1] = 0.0;
            motion.velocity[1] = 0.0;
            let [x, _] = motion.sample_frame(Instant::now(), sensitivity());
            let mut pad = base;
            if x.abs() > pad.right_x.abs() {
                pad.right_x = x;
            }
            return pad;
        }
        let _ = motion.take_counts();
        motion.last_stick = [0.0; 2];
        motion.velocity = [0.0; 2];
        return base;
    }
    let [right_x, right_y] = motion.sample_frame(Instant::now(), sensitivity());
    if native_input() {
        let mut pad = base;
        if route.wheel {
            return pad;
        }
        if route.menu {
            let x = motion.preview.as_ref().map_or(right_x, Preview::stick);
            return menu_stick(route.map, route.preview, menu_mouse_step(), [x, right_y])
                .map_or(base, |stick| merged(base, stick));
        }
        // Never clobber an active physical gamepad's right stick with zero mouse delta.
        if right_x.abs() > pad.right_x.abs() {
            pad.right_x = right_x;
        }
        if right_y.abs() > pad.right_y.abs() {
            pad.right_y = right_y;
        }
        return pad;
    }
    let mut pad = base;
    if right_x.abs() >= pad.right_x.abs() {
        pad.right_x = right_x;
    }
    if right_y.abs() >= pad.right_y.abs() {
        pad.right_y = right_y;
    }
    pad
}

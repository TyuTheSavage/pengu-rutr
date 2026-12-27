//! Sign (title): stick right -> yaw delta negative, stick up -> pitch delta positive; mouse raw counts are +x right, +y down (`yaw += -dx * k`, `pitch += -dy * k`).

use pengvin_probe::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

// Title RVAs (Series 1.0.2.1): S's update 0x14420a0e0 calls aggregator 0x140e4e3d0(S+0xa70, ...) at +0x420a142;
// normal look component update at +0x98a67c yields S = [component + 0x58] + 0x1250 (S+0x10 yaw, S+0x14 pitch; agg+0x90 last-input clock, agg+0x94 moving flag).
const AGG_CALL: usize = 0x420_a142;
const AGG: usize = 0x0e4_e3d0;
const LOOK_CALL: usize = 0x098_a67c;
const LOOK_UPDATE: usize = 0x098_a6d0;
// S = owner + 0x1250; aggregator = S + 0xa70 (turn delta yaw/pitch in radians at +0/+4).
const S_IN_OWNER: usize = 0x1250;
const AGG_IN_S: usize = 0xa70;

static BASE: AtomicUsize = AtomicUsize::new(0);
static PLAYER_OWNER: AtomicUsize = AtomicUsize::new(0);
static PLAYER_AGG: AtomicUsize = AtomicUsize::new(0);

static LAST_OTHER: Mutex<Option<(usize, std::time::Instant)>> = Mutex::new(None);

/// In a look state, in radians, yaw before pitch: the least and the most the title lets the player
/// look this frame, from the body's heading, which it sets before the aggregator runs; where they look
/// in the world; and how far the title turns that by itself.
const RANGES: [usize; 2] = [0x1c10, 0x1c20];
const LOOKS: usize = 0x10;
const TILTS: usize = 0x1ca0;
/// Where the title puts together where the player looks: (the look state, the look without this
/// frame's delta). All that goes into it is known by then.
const PUT_TOGETHER_CALL: usize = 0x420_a32c;
const PUT_TOGETHER: usize = 0x08f_36c0;
type PutTogether = unsafe extern "win64" fn(usize, *const [f32; 4]);

/// How far down and up the player looks in first person with the phone up: as far as the title's
/// camera goes then.
const PITCHES: [f32; 2] = [-1.2, 1.2];
/// How long looking freely lasts without being asked for again, and how long a look waits for the
/// view that it is kept for.
const ASKED_LASTS: std::time::Duration = std::time::Duration::from_millis(250);
const KEPT_LASTS: std::time::Duration = std::time::Duration::from_millis(500);

/// The look of a player whose view changes to another one, or who holds something for which the title
/// lets them look down and up a little only.
struct Freed {
    asked: Option<std::time::Instant>,
    /// The look state the player turned last, where they looked with it, and when.
    last: Option<(usize, [f32; 2], std::time::Instant)>,
    /// The look state they had, where they looked with it, and when.
    kept: Option<(usize, [f32; 2], std::time::Instant)>,
}

/// What a look state has this frame.
#[derive(Clone, Copy)]
struct Seen {
    state: usize,
    pitches: [f32; 2],
    /// Where they look without the delta, then the delta.
    looks: [f32; 2],
    delta: [f32; 2],
    /// How far the title turns that by itself.
    tilts: [f32; 2],
}

static FREED: Mutex<Freed> = Mutex::new(Freed::NONE);
/// The look state the player turns.
static TURNED: AtomicUsize = AtomicUsize::new(0);

fn freed() -> pengvin_probe::MutexGuard<'static, Freed> {
    FREED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Lets the player look down and up as ever, for a moment, where the title lets them a little only.
pub fn free_pitch() {
    freed().asked = Some(std::time::Instant::now());
}

/// The view is about to change to another one: that is to look where this one does.
pub fn keep_look() {
    let now = std::time::Instant::now();
    let mut freed = freed();
    let last = freed.last.filter(|&(_, _, at)| now.duration_since(at) <= KEPT_LASTS);
    freed.kept = last.map(|(s, looks, _)| (s, looks, now));
}

/// `angle` as one within half a turn.
fn wrapped(angle: f32) -> f32 {
    let turn = std::f32::consts::TAU;
    (angle + turn / 2.0).rem_euclid(turn) - turn / 2.0
}

impl Freed {
    const NONE: Self = Self { asked: None, last: None, kept: None };

    /// The pitches and the delta that a frame with `seen` is to have.
    fn step(&mut self, seen: Seen, now: std::time::Instant) -> ([f32; 2], [f32; 2]) {
        let Seen { mut pitches, mut delta, .. } = seen;
        self.asked = self.asked.filter(|&at| now.duration_since(at) <= ASKED_LASTS);
        // A view that is held still is not one to look around with.
        if self.asked.is_some() && pitches[1] - pitches[0] > 0.01 {
            pitches = [pitches[0].min(PITCHES[0]), pitches[1].max(PITCHES[1])];
        }
        match self.kept {
            Some((_, _, at)) if now.duration_since(at) > KEPT_LASTS => self.kept = None,
            Some((from, to, _)) if from != seen.state => {
                for i in 0..2 {
                    delta[i] += wrapped(to[i] - seen.looks[i] - seen.tilts[i]);
                }
                self.kept = None;
            }
            _ => {}
        }
        (pitches, delta)
    }
}

unsafe extern "win64" fn put_together(s: usize, own: *const [f32; 4]) {
    let mut was = None;
    let turned = s == TURNED.load(Ordering::Relaxed);
    if turned {
        let mut freed = freed();
        if freed.asked.is_some() || freed.kept.is_some() {
            // SAFETY: the look state the title updates now, on its thread, and what it gave with it.
            was = unsafe { free_look(&mut freed, s, own) };
        }
    }
    // SAFETY: the title's own function, called as the title called it.
    unsafe { std::mem::transmute::<usize, PutTogether>(BASE.load(Ordering::Relaxed) + PUT_TOGETHER)(s, own) };
    if let Some(was) = was {
        // SAFETY: as above. The title makes the next delta from this one, which is only the player's.
        unsafe { ((s + AGG_IN_S) as *mut [f32; 2]).write_volatile(was) };
    }
    if turned {
        // SAFETY: as above. It is where they look from now on, noted while the state is there.
        let looks = unsafe { ((s + LOOKS) as *const [f32; 2]).read_volatile() };
        freed().last = Some((s, looks, std::time::Instant::now()));
    }
}

/// Has the look go where `freed` has it; the delta there was.
///
/// # Safety
/// `s` is the look state the title updates now, on its thread, and `own` what it gave with it.
unsafe fn free_look(freed: &mut Freed, s: usize, own: *const [f32; 4]) -> Option<[f32; 2]> {
    // SAFETY: the caller's.
    let pair = |at: usize| unsafe { ((s + at) as *const [f32; 2]).read_volatile() };
    // SAFETY: the caller's.
    let [yaw, pitch, ..] = unsafe { own.read_unaligned() };
    let seen = Seen {
        state: s,
        pitches: pair(RANGES[1]),
        looks: [yaw, pitch],
        delta: pair(AGG_IN_S),
        tilts: pair(TILTS),
    };
    let all = [seen.pitches, seen.looks, seen.delta, seen.tilts];
    if !all.as_flattened().iter().all(|v| v.is_finite()) {
        return None;
    }
    let (pitches, delta) = freed.step(seen, std::time::Instant::now());
    // SAFETY: the caller's.
    unsafe {
        ((s + RANGES[1]) as *mut [f32; 2]).write_volatile(pitches);
        ((s + AGG_IN_S) as *mut [f32; 2]).write_volatile(delta);
    }
    Some(seen.delta)
}

pub(crate) fn watch_targets() -> Option<(&'static str, [usize; 2])> {
    if let Some(view) = recent_view()
        && view.at.elapsed() < std::time::Duration::from_millis(200)
        && view.camera != 0
    {
        return Some((
            "the Alt view's camera forward",
            [view.camera + 0x20, view.camera + 0x24],
        ));
    }
    if let Some((agg, at)) = *LAST_OTHER.lock().unwrap_or_else(|e| e.into_inner())
        && at.elapsed() < std::time::Duration::from_millis(100)
    {
        let s = agg - AGG_IN_S;
        return Some(("another look state's yaw / pitch", [s + 0x10, s + 0x14]));
    }
    player_look_state().map(|s| ("the player's yaw / pitch", [s + 0x10, s + 0x14]))
}

pub(crate) fn player_look_state() -> Option<usize> {
    let agg = PLAYER_AGG.load(Ordering::Relaxed);
    (agg != 0).then(|| agg - AGG_IN_S)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum MouseRoute {
    #[default]
    Direct,
    Framed,
    LockOn,
    Radar,
}

impl MouseRoute {
    fn turns_camera(self) -> bool {
        matches!(self, Self::Direct | Self::Radar)
    }
}

#[derive(Default)]
struct Motion {
    route: MouseRoute,
    turn: (f64, f64),
    stick: (f64, f64),
}

impl Motion {
    fn select(&mut self, route: MouseRoute) {
        if self.route != route {
            tracing::info!(target: "turn", ?route, "mouse turn: camera control changed");
            *self = Self { route, ..Self::default() };
            pengvin_win32::look::changed_route();
        }
    }
}

static MOTION: Mutex<Motion> = Mutex::new(Motion {
    route: MouseRoute::Direct,
    turn: (0.0, 0.0),
    stick: (0.0, 0.0),
});

struct Last {
    agg: usize,
    left: [f32; 2],
    added: [f32; 2],
}
static LAST: Mutex<Last> = Mutex::new(Last {
    agg: 0,
    left: [0.0; 2],
    added: [0.0; 2],
});

pub fn active() -> bool {
    crate::enabled()
}

pub fn owns_mouse() -> bool {
    active() && BASE.load(Ordering::Relaxed) != 0
        && !crate::keyboard_events::capture().lure
}

/// `sens` is the run's mouse sensitivity (`input.mouse_sensitivity`): it scales the counts the camera turns by,
/// while the Alt view's stick and the lock-on flick keep the raw counts their tuning is measured in.
/// `aim_sens` (`input.mouse_aim_sensitivity`) further scales camera counts while aiming;
/// the tuning file's `turn_aim_mult` still applies when the camera consumes them.
pub fn feed(dx: f32, dy: f32, sens: f32, aim_sens: f32) {
    if !owns_mouse() || (dx == 0.0 && dy == 0.0) {
        return;
    }
    *MOVED_AT.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::time::Instant::now());
    let route = mouse_route();
    let sens = if sens.is_finite() && sens > 0.0 { f64::from(sens) } else { 1.0 };
    let aim = if route.turns_camera() && aiming_now() && aim_sens.is_finite() && aim_sens > 0.0 {
        f64::from(aim_sens)
    } else {
        1.0
    };
    let (dx, dy) = (f64::from(dx), f64::from(dy));
    let mut motion = MOTION.lock().unwrap_or_else(|e| e.into_inner());
    motion.select(route);
    if route != MouseRoute::Direct {
        let scale = if route == MouseRoute::Framed { sens } else { 1.0 };
        motion.stick.0 += dx * scale;
        motion.stick.1 += dy * scale;
    }
    if route.turns_camera() {
        motion.turn.0 += dx * sens * aim;
        motion.turn.1 += dy * sens * aim;
        pengvin_win32::look::pending(motion.turn);
    }
}

pub fn aiming_now() -> bool {
    let base = BASE.load(Ordering::Relaxed);
    active() && base != 0 && aiming(base)
}

/// Whether INPUT_AIM is held (its value > 0.5), read as the title reads it: context [0x14a02cf08],
/// handle ctx+0x2a50+4·52, action = [ctx+0x308] + index·0x160, value entry 0 at +4.
fn aiming(base: usize) -> bool {
    // SAFETY: reads of the game's own input objects, on the game's thread, each pointer checked
    // non-null; these objects live for the whole session (seen in the title).
    unsafe {
        let ctx = std::ptr::read_volatile((base + 0xa02_cf08) as *const usize);
        if ctx == 0 {
            return false;
        }
        let index = std::ptr::read_volatile((ctx + 0x2a50 + 4 * 52) as *const u16);
        let array = std::ptr::read_volatile((ctx + 0x308) as *const usize);
        if index == 0 || array == 0 {
            return false;
        }
        action_held(array + usize::from(index) * 0x160)
    }
}

/// # Safety
/// `action` is one of the title's own input actions, which live for the whole session.
unsafe fn action_held(action: usize) -> bool {
    // SAFETY: the action's own fields, per the caller; its values are checked non-null.
    unsafe {
        if std::ptr::read_volatile((action + 0x158) as *const u8) & 2 == 0 {
            return false;
        }
        let count = std::ptr::read_volatile((action + 0xd0 + 4) as *const u32);
        let entries = std::ptr::read_volatile((action + 0xd0 + 8) as *const usize);
        count > 0 && entries != 0 && std::ptr::read_volatile((entries + 4) as *const f32) > 0.5
    }
}

/// `agg` = S + 0xa70 (the delta: yaw at +0, pitch at +4).
extern "win64" fn after_aggregate(agg: usize) {
    let owner = PLAYER_OWNER.load(Ordering::Relaxed);
    let player_agg = if owner != 0 { owner + S_IN_OWNER + AGG_IN_S } else { 0 };
    // First person has a look state of its own, the view's.
    let target = view_look_state().map_or(player_agg, |s| s + AGG_IN_S);
    if !active() {
        if agg == target {
            TURNED.store(agg - AGG_IN_S, Ordering::Relaxed);
        }
        return;
    }
    crate::keyboard_events::flush_pending_reorder_if_owner();
    let base = BASE.load(Ordering::Relaxed);
    if agg == player_agg {
        PLAYER_AGG.store(agg, Ordering::Relaxed);
    }
    if agg != target {
        if agg != player_agg && crate::settings::settings().rico.listen {
            *LAST_OTHER.lock().unwrap_or_else(|e| e.into_inner()) =
                Some((agg, std::time::Instant::now()));
        }
        return;
    }
    {
        static TARGET: AtomicUsize = AtomicUsize::new(0);
        TURNED.store(agg - AGG_IN_S, Ordering::Relaxed);
        if TARGET.load(Ordering::Relaxed) != agg && TARGET.swap(agg, Ordering::Relaxed) != agg {
            tracing::info!(target: "turn", agg = format_args!("{agg:#x}"), player = agg == player_agg, "mouse turn: turns this look state now");
        }
    }
    let t = crate::mouse_tune::current();
    let aim = aiming(base);
    let k = f64::from(t.turn_deg_per_count).to_radians() * if aim { f64::from(t.turn_aim_mult) } else { 1.0 };
    let vertical = f64::from(t.turn_y_ratio) * if t.turn_invert_y { -1.0 } else { 1.0 };
    let ((dx, dy), yaw, pitch) = {
        let route = mouse_route();
        let mut motion = MOTION.lock().unwrap_or_else(|e| e.into_inner());
        motion.select(route);
        let (dx, dy) = std::mem::take(&mut motion.turn);
        let yaw = (-dx * k) as f32;
        let pitch = (-dy * k * vertical) as f32;
        if pengvin_win32::look::enabled() {
            let direct = agg == player_agg && route == MouseRoute::Direct && owns_mouse() && !alt_feeding();
            pengvin_win32::look::turn(direct, aim, [yaw, pitch], [-k, -k * vertical]);
        }
        ((dx, dy), yaw, pitch)
    };
    let delta = agg as *mut f32;
    // The aggregator's factors (agg+0x20, +0x30: it multiplies the delta by them in place).
    // SAFETY: the game's aggregator object, on the game's thread, inside the update using it.
    unsafe {
        let f = [
            std::ptr::read_volatile((agg + 0x20) as *const f32)
                * std::ptr::read_volatile((agg + 0x30) as *const f32),
            std::ptr::read_volatile((agg + 0x24) as *const f32)
                * std::ptr::read_volatile((agg + 0x34) as *const f32),
        ];
        let mut cur = [
            std::ptr::read_volatile(delta),
            std::ptr::read_volatile(delta.add(1)),
        ];
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.agg != agg {
            *last = Last {
                agg,
                left: [0.0; 2],
                added: [0.0; 2],
            };
        }
        if (last.added[0] != 0.0 || last.added[1] != 0.0)
            && cur[0] == last.left[0] * f[0]
            && cur[1] == last.left[1] * f[1]
        {
            cur[0] -= last.added[0] * f[0];
            cur[1] -= last.added[1] * f[1];
        }
        if alt_feeding() && agg == PLAYER_AGG.load(Ordering::Relaxed) {
            cur = [0.0, 0.0];
        }
        let out = [cur[0] + yaw, cur[1] + pitch];
        if out[0].is_finite() && out[1].is_finite() {
            std::ptr::write_volatile(delta, out[0]);
            std::ptr::write_volatile(delta.add(1), out[1]);
            *last = Last {
                agg,
                left: out,
                added: [yaw, pitch],
            };
        }
    }
    static LAST_MOVE: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let moved = dx != 0.0 || dy != 0.0;
    let now = std::time::Instant::now();
    let mut last_move = LAST_MOVE.lock().unwrap_or_else(|e| e.into_inner());
    if moved {
        *last_move = Some(now);
    }
    let hold = t.turn_recentre_hold.max(0.0);
    let holding = last_move.is_some_and(|at| now.duration_since(at).as_secs_f32() < hold);
    let vehicle_hold = t.turn_vehicle_hold.max(0.0);
    VEHICLE_HOLDING.store(
        moved || last_move.is_some_and(|at| now.duration_since(at).as_secs_f32() < vehicle_hold),
        Ordering::Relaxed,
    );
    if moved || holding {
        // SAFETY: the game clock (image .data) and the aggregator's own two fields, on the
        // game's thread, right after the aggregator wrote them.
        unsafe {
            let clock = std::ptr::read_volatile((base + 0xabb_ef40) as *const u32);
            std::ptr::write_volatile((agg + 0x90) as *mut u32, clock);
            if moved {
                std::ptr::write_volatile((agg + 0x94) as *mut u8, 1);
            }
        }
    }
    drop(last_move);
    if cfg!(feature = "diagnostics") {
        log_second(aim, dx, dy, yaw, pitch);
    }
}

fn log_second(aim: bool, dx: f64, dy: f64, yaw: f32, pitch: f32) {
    struct Acc {
        at: Option<std::time::Instant>,
        counts: (f64, f64),
        turned: (f64, f64),
        aim_frames: u32,
        frames: u32,
    }
    static ACC: Mutex<Acc> = Mutex::new(Acc {
        at: None,
        counts: (0.0, 0.0),
        turned: (0.0, 0.0),
        aim_frames: 0,
        frames: 0,
    });
    let mut a = ACC.lock().unwrap_or_else(|e| e.into_inner());
    a.counts.0 += dx;
    a.counts.1 += dy;
    a.turned.0 += f64::from(yaw);
    a.turned.1 += f64::from(pitch);
    a.frames += 1;
    a.aim_frames += u32::from(aim);
    let now = std::time::Instant::now();
    let at = *a.at.get_or_insert(now);
    if now.duration_since(at).as_secs_f64() >= 1.0 {
        if a.counts != (0.0, 0.0) {
            tracing::info!(
                target: "turn",
                frames = a.frames,
                aim_frames = a.aim_frames,
                scaled_counts = format_args!("{:.0},{:.0}", a.counts.0, a.counts.1),
                turned_deg = format_args!("{:.2},{:.2}", a.turned.0.to_degrees(), a.turned.1.to_degrees()),
                "mouse turn"
            );
        }
        *a = Acc {
            at: Some(now),
            counts: (0.0, 0.0),
            turned: (0.0, 0.0),
            aim_frames: 0,
            frames: 0,
        };
    }
}

/// In a vehicle the look update 0x14420a0e0 writes the camera orientation S+0x1b90 over the base yaw node's source S+0x1c88
/// (+0x420a189) before it evaluates the base block S+0x40 (`call 0x1420b7a00` at +0x420a191), undoing the mouse's turn;
/// while the mouse moved, the view saved at S+0x1ba8 (+0x420a147) is put back first.
const BASE_EVAL_CALL: usize = 0x420_a191;
const BASE_EVAL: usize = 0x20b_7a00;
type BaseEval = unsafe extern "win64" fn(usize, u8);
static VEHICLE_HOLDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static BENCHMARK_CAMERA_BOUND: AtomicBool = AtomicBool::new(false);
static BENCHMARK_CAMERA_PENDING: AtomicBool = AtomicBool::new(false);
static BENCHMARK_CAMERA: Mutex<CameraExchange> = Mutex::new(CameraExchange::Idle);

#[derive(Debug)]
pub struct SavedPlayerLook {
    component: usize,
    bits: [u64; 2],
}

enum CameraExchange {
    Idle,
    Capture,
    Captured(SavedPlayerLook),
    Restore(SavedPlayerLook),
    Restored(bool),
}

pub fn request_player_look_snapshot() -> bool {
    if !BENCHMARK_CAMERA_BOUND.load(Ordering::Acquire)
        || crate::keyboard_events::capture().vehicle
    {
        return false;
    }
    queue_camera_exchange(CameraExchange::Capture);
    true
}

pub fn take_player_look_snapshot() -> Option<SavedPlayerLook> {
    let mut exchange = BENCHMARK_CAMERA.lock().unwrap_or_else(|e| e.into_inner());
    if !matches!(*exchange, CameraExchange::Captured(_)) {
        return None;
    }
    let CameraExchange::Captured(saved) = std::mem::replace(&mut *exchange, CameraExchange::Idle) else {
        unreachable!("checked above");
    };
    Some(saved)
}

pub fn restore_player_look(saved: SavedPlayerLook) {
    queue_camera_exchange(CameraExchange::Restore(saved));
}

pub fn player_look_restored() -> Option<bool> {
    let exchange = BENCHMARK_CAMERA.lock().unwrap_or_else(|e| e.into_inner());
    match *exchange {
        CameraExchange::Restored(applied) => Some(applied),
        _ => None,
    }
}

pub fn cancel_player_look_exchange() {
    queue_camera_exchange(CameraExchange::Idle);
}

fn queue_camera_exchange(exchange: CameraExchange) {
    let mut slot = BENCHMARK_CAMERA.lock().unwrap_or_else(|e| e.into_inner());
    let pending = !matches!(exchange, CameraExchange::Idle);
    *slot = exchange;
    BENCHMARK_CAMERA_PENDING.store(pending, Ordering::Release);
}

const LOOK_PAIR_OFFSETS: [usize; 2] = [0x10, 0x1c88];

impl SavedPlayerLook {
    fn capture(component: usize, mut read: impl FnMut(usize) -> u64) -> Self {
        Self { component, bits: LOOK_PAIR_OFFSETS.map(|offset| read(component + offset)) }
    }

    fn apply(&self, component: usize, in_vehicle: bool, mut write: impl FnMut(usize, u64)) -> bool {
        if self.component != component || in_vehicle {
            return false;
        }
        for (offset, bits) in LOOK_PAIR_OFFSETS.into_iter().zip(self.bits) {
            write(component + offset, bits);
        }
        true
    }
}

fn exchange_player_look(s: usize) {
    if !BENCHMARK_CAMERA_PENDING.load(Ordering::Acquire) || player_look_state() != Some(s) {
        return;
    }
    let mut exchange = BENCHMARK_CAMERA.lock().unwrap_or_else(|e| e.into_inner());
    let in_vehicle = crate::keyboard_events::capture().vehicle;
    match &*exchange {
        CameraExchange::Capture if !in_vehicle => {
            // SAFETY: base_eval is reading the same live component before the title consumes it.
            let saved = SavedPlayerLook::capture(s, |at| unsafe { (at as *const u64).read_volatile() });
            tracing::info!(camera_bits = ?saved.bits, "benchmark: saved player camera");
            *exchange = CameraExchange::Captured(saved);
        }
        CameraExchange::Restore(saved) => {
            // SAFETY: apply checks the component against the snapshot before writing the two pairs.
            let applied = saved.apply(s, in_vehicle, |at, bits| unsafe { (at as *mut u64).write_volatile(bits) });
            tracing::info!(applied, camera_bits = ?saved.bits, "benchmark: reapplied player camera when component matched");
            *exchange = CameraExchange::Restored(applied);
        }
        _ => return,
    }
    BENCHMARK_CAMERA_PENDING.store(false, Ordering::Release);
}

unsafe extern "win64" fn base_eval(block: usize, flag: u8) {
    crate::keyboard_events::flush_pending_reorder_if_owner();
    let s = block.wrapping_sub(0x40);
    if VEHICLE_HOLDING.load(Ordering::Relaxed)
        && crate::keyboard_events::capture().vehicle
        && !crate::keyboard_events::radar_held()
        && player_look_state() == Some(s)
        && mouse_route().turns_camera()
    {
        // SAFETY: the player's look state, inside its own update on the game's thread: its own
        // saved view (8 bytes: yaw, pitch) over its own source, as the title copies them.
        unsafe {
            let saved = std::ptr::read_volatile((s + 0x1ba8) as *const u64);
            std::ptr::write_volatile((s + 0x1c88) as *mut u64, saved);
        }
    }
    exchange_player_look(s);
    // SAFETY: the title's own function, called as the title called it.
    let original: BaseEval =
        unsafe { std::mem::transmute(BASE.load(Ordering::Relaxed) + BASE_EVAL) };
    // SAFETY: as above.
    unsafe { original(block, flag) };
}

/// Without keyboard and mouse only what [`free_pitch`] and [`keep_look`] need goes in.
///
/// # Safety
/// `base` is the title's image; nothing of the title runs yet.
pub unsafe fn install(base: usize) {
    use crate::hooks::{patch, rel32, seal_stubs, stub_pages};
    let page = stub_pages(base) as usize;
    if page == 0 {
        tracing::warn!(target: "turn", "mouse turn: no page near the image; not installed");
        return;
    }
    let cap = page;
    let mut capture_owner = vec![0x48, 0x8b, 0x41, 0x58, 0x48, 0xa3];
    capture_owner.extend_from_slice(&(PLAYER_OWNER.as_ptr() as usize).to_le_bytes());
    capture_owner.push(0xe9);
    let Some(jump) = rel32(cap + capture_owner.len() + 4, base + LOOK_UPDATE) else {
        return;
    };
    capture_owner.extend_from_slice(&jump);
    // 2. Aggregator call stub:
    //   push rbx; mov rbx, rcx; sub rsp, 0x20; mov rax, AGG; call rax;
    //   mov rcx, rbx; mov rax, after_aggregate; call rax; add rsp, 0x20; pop rbx; ret
    let agg = page + 0x40;
    let mut s = vec![0x53, 0x48, 0x89, 0xcb, 0x48, 0x83, 0xec, 0x20, 0x48, 0xb8];
    s.extend_from_slice(&((base + AGG) as u64).to_le_bytes());
    s.extend_from_slice(&[0xff, 0xd0, 0x48, 0x89, 0xd9, 0x48, 0xb8]);
    s.extend_from_slice(&(after_aggregate as *const () as usize as u64).to_le_bytes());
    s.extend_from_slice(&[0xff, 0xd0, 0x48, 0x83, 0xc4, 0x20, 0x5b, 0xc3]);
    // 3. One thunk per caller of the set: mov r8d, caller; mov rax, look_at_set; jmp rax.
    let thunk = |i: usize| page + 0x180 + 0x20 * i;
    let thunks: Vec<Vec<u8>> = (0..SET_CALLS.len())
        .map(|i| {
            let mut j = vec![0x41, 0xb8];
            j.extend_from_slice(&(i as u32).to_le_bytes());
            j.extend_from_slice(&[0x48, 0xb8]);
            j.extend_from_slice(&(look_at_set as SetFrom as usize as u64).to_le_bytes());
            j.extend_from_slice(&[0xff, 0xe0]);
            j
        })
        .collect();
    let eval = page + 0x140;
    let mut e = vec![0x48, 0xb8];
    e.extend_from_slice(&(base_eval as BaseEval as usize as u64).to_le_bytes());
    e.extend_from_slice(&[0xff, 0xe0]);
    let together = page + 0x100;
    let mut p = vec![0x48, 0xb8];
    p.extend_from_slice(&(put_together as PutTogether as usize as u64).to_le_bytes());
    p.extend_from_slice(&[0xff, 0xe0]);
    // SAFETY: our own page, still writable: the stubs go in before it is sealed.
    unsafe {
        std::ptr::copy_nonoverlapping(e.as_ptr(), eval as *mut u8, e.len());
        std::ptr::copy_nonoverlapping(p.as_ptr(), together as *mut u8, p.len());
        std::ptr::copy_nonoverlapping(capture_owner.as_ptr(), cap as *mut u8, capture_owner.len());
        std::ptr::copy_nonoverlapping(s.as_ptr(), agg as *mut u8, s.len());
        for (i, j) in thunks.iter().enumerate() {
            std::ptr::copy_nonoverlapping(j.as_ptr(), thunk(i) as *mut u8, j.len());
        }
    }
    if !seal_stubs(page) {
        tracing::warn!(target: "turn", "mouse turn: the stubs' page could not be sealed; not installed");
        return;
    }
    let mut ok = Vec::new();
    // SAFETY: the title's two 5-byte calls, each checked before it changes.
    unsafe {
        for (site, target, stub, name) in [
            (LOOK_CALL, LOOK_UPDATE, cap, "look capture"),
            (AGG_CALL, AGG, agg, "aggregator"),
        ] {
            let at = base + site;
            let done = match (rel32(at + 5, base + target), rel32(at + 5, stub)) {
                (Some(old), Some(new)) => patch(
                    at,
                    &[&[0xe8][..], &old[..]].concat(),
                    &[&[0xe8][..], &new[..]].concat(),
                ),
                _ => false,
            };
            ok.push(format!(
                "{name}={}",
                if done { "ok" } else { "SKIPPED (bytes differ)" }
            ));
            if !done {
                tracing::warn!(target: "turn", stubs = %ok.join(" "), "mouse turn: a call site did not match; not active");
                return;
            }
        }
    }
    BASE.store(base, Ordering::Relaxed);
    let at = base + PUT_TOGETHER_CALL;
    // SAFETY: the title's 5-byte call, checked before it changes.
    let carries = unsafe {
        match (rel32(at + 5, base + PUT_TOGETHER), rel32(at + 5, together)) {
            (Some(old), Some(new)) => patch(
                at,
                &[&[0xe8][..], &old[..]].concat(),
                &[&[0xe8][..], &new[..]].concat(),
            ),
            _ => false,
        }
    };
    if !carries {
        tracing::warn!(target: "turn", "mouse turn: where the look is put together is not known; the title's limits to looking around stay");
    }
    {
        // SAFETY: before the title runs.
        if let Some(original) = unsafe {
            crate::hooks::trampoline(
                base + LOOK_AT_UPDATE,
                &LOOK_AT_UPDATE_HEAD,
                look_at_update as LookAtUpdate as usize,
            )
        } {
            LOOK_AT_ORIGINAL.store(original, Ordering::Relaxed);
        }
    }
    if !active() {
        tracing::info!(target: "turn", stubs = %ok.join(" "), carries, "the look is kept and freed for the phone; no mouse turn");
        return;
    }
    let sets: Vec<String> = SET_CALLS
        .iter()
        .enumerate()
        .map(|(i, &(site, name))| {
            let at = base + site;
            // SAFETY: the title's 5-byte call, checked before it changes.
            let done = unsafe {
                match (rel32(at + 5, base + LOOK_AT_SET), rel32(at + 5, thunk(i))) {
                    (Some(old), Some(new)) => patch(
                        at,
                        &[&[0xe8][..], &old[..]].concat(),
                        &[&[0xe8][..], &new[..]].concat(),
                    ),
                    _ => false,
                }
            };
            format!("{name}={}", if done { "ok" } else { "SKIPPED (bytes differ)" })
        })
        .collect();
    let look_at = sets.join(" ");
    let at = base + BASE_EVAL_CALL;
    // SAFETY: the title's 5-byte call, checked before it changes.
    let base_eval_installed = unsafe {
        match (rel32(at + 5, base + BASE_EVAL), rel32(at + 5, eval)) {
            (Some(old), Some(new)) => patch(
                at,
                &[&[0xe8][..], &old[..]].concat(),
                &[&[0xe8][..], &new[..]].concat(),
            ),
            _ => false,
        }
    };
    BENCHMARK_CAMERA_BOUND.store(base_eval_installed, Ordering::Release);
    tracing::info!(target: "turn", stubs = %ok.join(" "), set_calls = %look_at, base_eval_installed, tune = ?crate::mouse_tune::current(), "mouse turn installed: mouse motion is added to the title's turn delta");
}

/// The binoculars' look state is [look-at + 0x20]; `0x140ed5040` builds the camera's matrix from it ([camera + 0x58]).
fn view_look_state() -> Option<usize> {
    recent_view().map(|view| view.state).filter(|&state| state != 0)
}

pub(crate) fn in_alt_view() -> bool {
    radar_view(recent_view())
}

fn radar_view(view: Option<LookAt>) -> bool {
    let player = PLAYER_AGG.load(Ordering::Relaxed);
    let on = player != 0 && view.is_some_and(|v| v.state == player - AGG_IN_S)
        && crate::keyboard_events::radar_held();
    static WAS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if WAS.load(Ordering::Relaxed) != on && WAS.swap(on, Ordering::Relaxed) != on {
        tracing::info!(target: "turn", on, "mouse turn: the Alt view (its icon picker gets the mouse)");
    }
    on
}

/// A weapon's aim: the mouse is the aim there, and the title's aim help is skipped while it moves.
/// Unarmed, the aim key locks on to a person (the greet and emote wheel actions are on then).
fn weapon_aim() -> bool {
    vehicle_aim() || (aiming_now() && crate::keyboard_events::unarmed_parts() != (true, true))
}

fn vehicle_aim() -> bool {
    const AIMS: [u32; 5] = [
        crate::keyboard_events::joaat("INPUT_VEH_AIM"),
        crate::keyboard_events::joaat("INPUT_VEH_CAR_AIM"),
        crate::keyboard_events::joaat("INPUT_VEH_PASSENGER_AIM"),
        crate::keyboard_events::joaat("INPUT_VEH_BOAT_AIM"),
        crate::keyboard_events::joaat("INPUT_VEH_PLANE_AIM"),
    ];
    crate::keyboard_events::capture().vehicle
        && AIMS.into_iter().any(|id| {
            let action = crate::keyboard_events::find_action(id);
            // SAFETY: the title's action table gives the action, checked found.
            action != 0 && unsafe { action_held(action) }
        })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Focus {
    #[default]
    Free,
    Tracking,
    Weapon,
}

impl Focus {
    /// A weapon's focus stays one until the title releases it, unless the title says the player focuses on a person
    /// (`person`): the unarmed actions [`weapon_aim`] reads come on a frame after such a focus begins, so its first
    /// frame looks like a weapon's.
    fn update(self, active: bool, weapon: bool, person: bool) -> Self {
        if !active {
            Self::Free
        } else if weapon || (self == Self::Weapon && !person) {
            Self::Weapon
        } else {
            Self::Tracking
        }
    }

    fn route(self, control: CameraControl, key_held: bool) -> MouseRoute {
        if control == CameraControl::Scripted {
            MouseRoute::Framed
        } else if self != Self::Tracking {
            MouseRoute::Direct
        } else if control == CameraControl::Interactive && key_held {
            MouseRoute::LockOn
        } else {
            MouseRoute::Framed
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CameraControl {
    Player,
    Scripted,
    Interactive,
}

pub fn set_camera_control(frame: u32, control: CameraControl) {
    let mut camera = CAMERA.lock().unwrap_or_else(|e| e.into_inner());
    camera.control = control;
    camera.frame = Some(frame);
}

fn mouse_route() -> MouseRoute {
    let camera = *CAMERA.lock().unwrap_or_else(|e| e.into_inner());
    let view = camera.view();
    if radar_view(view) {
        return MouseRoute::Radar;
    }
    let route = crate::keyboard_events::capture();
    if route.cue || route.free_move || route.phone || route.lure {
        return MouseRoute::Direct;
    }
    let focus = view.map(|v| v.focus).unwrap_or_default();
    let held = camera.control == CameraControl::Interactive && crate::keyboard_events::aim_key_held();
    focus.route(camera.control, held)
}

pub fn lock_on_now() -> bool {
    active() && mouse_route() == MouseRoute::LockOn
}

const OTHER_CAMERA_WINDOW: std::time::Duration = std::time::Duration::from_millis(100);
const OTHER_CAMERA_FULL: f64 = 150.0;
const OTHER_CAMERA_DEAD_ZONE: f64 = 0.25;

fn window_stick(motion: &mut Vec<(std::time::Instant, f64, f64)>, dx: f64, dy: f64, now: std::time::Instant) -> (f32, f32) {
    motion.retain(|&(at, ..)| now.duration_since(at) < OTHER_CAMERA_WINDOW);
    if dx != 0.0 || dy != 0.0 {
        motion.push((now, dx, dy));
    }
    let (sx, sy) = motion.iter().fold((0.0, 0.0), |(x, y), &(_, dx, dy)| (x + dx, y + dy));
    stick_of(sx, sy)
}

fn stick_of(sx: f64, sy: f64) -> (f32, f32) {
    let r = sx.hypot(sy);
    if r == 0.0 {
        return (0.0, 0.0);
    }
    let push = OTHER_CAMERA_DEAD_ZONE + (1.0 - OTHER_CAMERA_DEAD_ZONE) * (r / OTHER_CAMERA_FULL).min(1.0);
    ((sx / r * push) as f32, (-sy / r * push) as f32)
}

static ALT_FED_AT: Mutex<Option<std::time::Instant>> = Mutex::new(None);
const ALT_FEED_COUNTS: f64 = 40.0;

pub fn alt_view_stick(flick: &mut Flick, enabled: bool) -> Option<(f32, f32)> {
    let route = if enabled { mouse_route() } else { MouseRoute::Direct };
    let (dx, dy) = {
        let mut motion = MOTION.lock().unwrap_or_else(|e| e.into_inner());
        motion.select(route);
        std::mem::take(&mut motion.stick)
    };
    view_stick(flick, route, dx, dy)
}

fn view_stick(flick: &mut Flick, route: MouseRoute, dx: f64, dy: f64) -> Option<(f32, f32)> {
    if flick.route != route {
        *flick = Flick { route, ..Flick::default() };
    }
    match route {
        MouseRoute::Direct => return None,
        MouseRoute::Framed => {
            let dy = if dy != 0.0 {
                let tune = crate::mouse_tune::current();
                let scale = f64::from(tune.turn_y_ratio);
                dy * if tune.turn_invert_y { -scale } else { scale }
            } else {
                dy
            };
            let stick = window_stick(&mut flick.camera, dx, dy, std::time::Instant::now());
            return (stick != (0.0, 0.0)).then_some(stick);
        }
        MouseRoute::LockOn => {
            let t = crate::mouse_tune::current();
            let hold = std::time::Duration::from_secs_f32(t.lockon_flick_ms.max(16.0) / 1000.0);
            return lock_on_flick(flick, dx, dy, std::time::Instant::now(), hold, f64::from(t.lockon_flick_counts));
        }
        MouseRoute::Radar if dx == 0.0 && dy == 0.0 => return None,
        MouseRoute::Radar => {}
    }
    let (x, y) = (dx / ALT_FEED_COUNTS, -dy / ALT_FEED_COUNTS);
    let r = x.hypot(y).max(1.0);
    *ALT_FED_AT.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::time::Instant::now());
    Some(((x / r) as f32, (y / r) as f32))
}

#[derive(Default)]
pub struct Flick {
    route: MouseRoute,
    camera: Vec<(std::time::Instant, f64, f64)>,
    sum: (f64, f64),
    last_motion: Option<std::time::Instant>,
    push: Option<((f32, f32), std::time::Instant)>,
}

fn lock_on_flick(
    f: &mut Flick,
    dx: f64,
    dy: f64,
    now: std::time::Instant,
    hold: std::time::Duration,
    threshold: f64,
) -> Option<(f32, f32)> {
    if let Some((dir, at)) = f.push {
        let since = now.duration_since(at);
        if since < hold {
            // Extend the push in proportion to travel along its direction. Even a fast
            // sweep must release within one hold interval of the last movement.
            let along = dx * f64::from(dir.0) - dy * f64::from(dir.1);
            if along > 0.0 {
                let extra = hold.mul_f64((along / threshold).min(1.0));
                f.push = Some((dir, at + extra.min(since)));
            }
            return Some(dir);
        }
        if since < 2 * hold {
            return None;
        }
        f.push = None;
    }
    // The first poll after a gap can already carry motion.
    if f.last_motion.is_some_and(|at| now.duration_since(at) >= hold) {
        f.sum = (0.0, 0.0);
        f.last_motion = None;
    }
    if dx != 0.0 || dy != 0.0 {
        f.sum.0 += dx;
        f.sum.1 += dy;
        f.last_motion = Some(now);
    }
    let (sx, sy) = f.sum;
    let dist = sx.hypot(sy);
    if dist < threshold {
        return None;
    }
    let dir = ((sx / dist) as f32, (-sy / dist) as f32);
    f.push = Some((dir, now));
    f.sum = (0.0, 0.0);
    if cfg!(feature = "diagnostics") {
        tracing::info!(
            target: "turn",
            x = dir.0,
            y = dir.1,
            counts = format_args!("{sx:.0},{sy:.0}"),
            "lock-on: a mouse flick pushes the right stick (the next target)"
        );
    }
    Some(dir)
}

fn alt_feeding() -> bool {
    ALT_FED_AT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_some_and(|at| at.elapsed() < std::time::Duration::from_millis(150))
}

#[derive(Clone, Copy)]
struct LookAt {
    focus: Focus,
    state: usize,
    camera: usize,
    frame: Option<u32>,
    at: std::time::Instant,
}

#[derive(Clone, Copy)]
struct Camera {
    control: CameraControl,
    frame: Option<u32>,
    view: Option<LookAt>,
}

impl Camera {
    /// The look-at last updated, while it is still being updated. The scripts, which set `frame`, and the look-at do
    /// not run in step: two script ticks can come between two updates.
    fn view(self) -> Option<LookAt> {
        self.view.filter(|v| v.state != 0 && match (self.frame, v.frame) {
            (Some(frame), Some(at)) => frame.wrapping_sub(at) <= 2,
            _ => v.at.elapsed() < std::time::Duration::from_millis(200),
        })
    }

    /// The look-at `camera` of `state` updates, with a target (`active`) or none.
    fn looked(&mut self, state: usize, camera: usize, active: bool, weapon: bool) {
        let prior = self
            .view()
            .filter(|v| v.state == state && v.camera == camera)
            .map(|v| v.focus)
            .unwrap_or_default();
        let focus = if self.control == CameraControl::Scripted {
            Focus::Free
        } else {
            prior.update(active, weapon, self.control == CameraControl::Interactive)
        };
        self.view = Some(LookAt { state, camera, focus, frame: self.frame, at: std::time::Instant::now() });
    }
}

static CAMERA: Mutex<Camera> = Mutex::new(Camera {
    control: CameraControl::Player,
    frame: None,
    view: None,
});

fn recent_view() -> Option<LookAt> {
    CAMERA.lock().unwrap_or_else(|e| e.into_inner()).view()
}

const LOOK_AT_TARGET_COUNT: usize = 0x204;
static LOOK_AT_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
/// The look-at's update and its first 19 bytes (three pushes, `sub rsp, 0x50`, two `vmovaps` to
/// the stack: position independent).
const LOOK_AT_UPDATE: usize = 0x097_5e60;
const LOOK_AT_UPDATE_HEAD: [u8; 19] = [
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x50, 0xc5, 0xf8, 0x29, 0x7c, 0x24, 0x40, 0xc5, 0xf8, 0x29,
    0x74, 0x24, 0x30,
];
type LookAtUpdate = unsafe extern "win64" fn(usize);

unsafe extern "win64" fn look_at_update(this: usize) {
    // SAFETY: the trampoline runs the displaced head and goes on in the title's update.
    unsafe {
        let state = std::ptr::read_volatile((this + 0x20) as *const usize);
        let camera = std::ptr::read_volatile((this + 0x28) as *const usize);
        let active = std::ptr::read_volatile((this + LOOK_AT_TARGET_COUNT) as *const u32) != 0;
        let weapon = active && self::active() && weapon_aim();
        CAMERA.lock().unwrap_or_else(|e| e.into_inner()).looked(state, camera, active, weapon);
        std::mem::transmute::<usize, LookAtUpdate>(LOOK_AT_ORIGINAL.load(Ordering::Relaxed))(this)
    };
}

static MOVED_AT: Mutex<Option<std::time::Instant>> = Mutex::new(None);

const SET_CALLS: [(usize, &str); 4] = [
    (0x097_5fd6, "look-at"),
    (0x073_cb00, "0x14073ca90"),
    (0x0ed_4d7f, "aim look-at"),
    (0x322_354f, "0x143222d50"),
];
/// The aim's look-at in [`SET_CALLS`].
const AIM_LOOK_AT: usize = 2;
const LOOK_AT_SET: usize = 0x572_0c90;
const LOOK_AT_HOLD: std::time::Duration = std::time::Duration::from_millis(250);

type LookAtSet = unsafe extern "win64" fn(usize, usize);
type SetFrom = unsafe extern "win64" fn(usize, usize, u32);

/// `site` is the caller's index in [`SET_CALLS`], put in r8 by its thunk.
unsafe extern "win64" fn look_at_set(look_state: usize, angles: usize, site: u32) {
    let site = site as usize % SET_CALLS.len();
    let camera = *CAMERA.lock().unwrap_or_else(|e| e.into_inner());
    let view = camera.view();
    let ours = view.map(|v| v.state).or_else(player_look_state) == Some(look_state);
    let weapon_run = view.is_some_and(|v| v.focus == Focus::Weapon);
    let moved = MOVED_AT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_some_and(|at| at.elapsed() < LOOK_AT_HOLD);
    let skip = ours
        && moved
        && (radar_view(view)
            || (camera.control != CameraControl::Scripted
                && (site == AIM_LOOK_AT || weapon_run || weapon_aim())));
    if cfg!(feature = "diagnostics") {
        count_set(site, ours, skip);
    }
    if skip {
        return;
    }
    let base = BASE.load(Ordering::Relaxed);
    // SAFETY: the title's set, with the arguments its caller passed, on its thread.
    unsafe { std::mem::transmute::<usize, LookAtSet>(base + LOOK_AT_SET)(look_state, angles) };
}

/// Once a second while the title sets look states: per caller, its sets, those of the look state
/// the mouse turns, and those skipped.
fn count_set(site: usize, ours: bool, skipped: bool) {
    struct Counts {
        at: Option<std::time::Instant>,
        sets: [[u32; 3]; SET_CALLS.len()],
    }
    static COUNTS: Mutex<Counts> = Mutex::new(Counts { at: None, sets: [[0; 3]; SET_CALLS.len()] });
    let mut c = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    let row = &mut c.sets[site];
    row[0] += 1;
    row[1] += u32::from(ours);
    row[2] += u32::from(skipped);
    let now = std::time::Instant::now();
    let at = *c.at.get_or_insert(now);
    if now.duration_since(at) >= std::time::Duration::from_secs(1) {
        let rows: Vec<String> = SET_CALLS
            .iter()
            .zip(c.sets)
            .filter(|(_, n)| n[0] > 0)
            .map(|(&(_, name), n)| format!("{name}:{}/{}/{}", n[0], n[1], n[2]))
            .collect();
        tracing::info!(
            target: "turn",
            sets = %rows.join(" "),
            veh = crate::keyboard_events::capture().vehicle,
            aim = aiming_now(),
            "mouse turn: the title's look state sets in the last second (caller:all/the mouse's look state/skipped)"
        );
        *c = Counts { at: Some(now), sets: [[0; 3]; SET_CALLS.len()] };
    }
}

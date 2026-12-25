//! On X11 the wheel's pointer stays locked and hidden (Xwayland lets a client warp only a hidden pointer), so it is ours alone.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::LazyLock;
use pengvin_probe::Mutex;
use std::time::{Duration, Instant};

use pengvin_win32::{look, window};
use pengvin_win32::x11::Pointer;

use super::{
    DRIVING, KeyState, Motion, NativeMouse, PadState, WANTED, frame_pad, in_minigame,
    in_wheel, lock, minigame_edge, native_input, pc_keyboard, pc_pad, route_motion, unblocked,
    WHEEL_COUNTS_PER_HEIGHT, wheel_slot_stick, wheel_units,
};

#[derive(Default)]
struct Capture {
    captured: bool,
    active: bool,
    anchor: Option<(i32, i32)>,
    motion: Motion,
    raw_delta: (i32, i32),
    wheel: i32,
    wheel_ptr: (f32, f32),
    wheel_hint: Option<Instant>,
    wheel_free: bool,
    wheel_stale: Option<(i32, i32)>,
    minigame: Option<(f32, f32)>,
    blocked: u8,
    keys: u8,
    held: u8,
    snap_seq: u64,
    keys_seq: u64,
    /// The buttons mods last heard as held (`input_more.mouse_buttons`).
    mod_buttons: u8,
}

static CAPTURE: LazyLock<Mutex<Capture>> = LazyLock::new(|| Mutex::new(Capture::default()));
static CAPTURED: AtomicBool = AtomicBool::new(false);
static SNAPSHOT_SEQ: AtomicU64 = AtomicU64::new(1);

pub(in crate::modules::gameinput) fn next_snapshot_seq() -> u64 {
    SNAPSHOT_SEQ.fetch_add(1, Relaxed)
}

const KEYS: [u8; 5] = [0x70, 0x71, 0xC0, b'F', 0x1B];
const F1: u8 = 1 << 0;
const TOGGLE: u8 = (1 << 1) | (1 << 2);
const F: u8 = 1 << 3;
const ESC: u8 = 1 << 4;

fn buttons(pointer: &Pointer) -> u8 {
    [
        pointer.buttons[0],
        pointer.buttons[1],
        pointer.buttons[2],
        pointer.side[0],
        pointer.side[1],
    ]
    .iter()
    .enumerate()
    .fold(0, |bits, (i, &down)| bits | (u8::from(down) << i))
}

fn layout_keys(state: &mut Capture, keyboard_mouse: bool, mut down: Vec<u8>) {
    if pengvin_runtime::mods::is_active() {
        down.retain(|&vk| !pengvin_runtime::mods::captures(vk));
    }
    let now = KEYS
        .iter()
        .enumerate()
        .fold(0u8, |bits, (i, vk)| bits | (u8::from(down.contains(vk)) << i));
    let pressed = now & !state.keys;
    state.keys = now;
    if pressed & TOGGLE != 0 {
        let captured = !WANTED.fetch_xor(true, Relaxed);
        tracing::info!(captured, "mouse look capture toggled");
    }
    if native_input() || !keyboard_mouse {
        return;
    }
    if pressed & ESC != 0 && WANTED.swap(false, Relaxed) {
        tracing::info!(captured = false, "mouse look capture released on Esc");
    }
    if pressed & F != 0 {
        let driving = !DRIVING.fetch_xor(true, Relaxed);
        tracing::info!(driving, "PC controls layout switched by F (enter/exit vehicle)");
    }
    if pressed & F1 != 0 {
        let driving = !DRIVING.fetch_xor(true, Relaxed);
        tracing::info!(driving, "PC controls layout switched");
    }
}

fn acquire(state: &mut Capture, held: u8) {
    window::set_pointer_locked(true);
    let (keys, last, snap_seq, keys_seq) = (state.keys, state.held, state.snap_seq, state.keys_seq);
    *state = Capture {
        captured: true,
        active: true,
        blocked: held,
        keys,
        held: last,
        snap_seq,
        keys_seq,
        mod_buttons: state.mod_buttons,
        ..Capture::default()
    };
    CAPTURED.store(true, Relaxed);
}

fn release(state: &mut Capture, reason: &'static str) {
    if state.wheel_free {
        window::set_pointer_confined(false);
    }
    if state.captured {
        window::set_pointer_locked(false);
        // Letting go shows the pointer: hide it again while something still asks.
        if HIDDEN.load(Relaxed) != 0 {
            window::hide_cursor(true);
        }
        tracing::info!(reason, "mouse look capture let go");
    }
    let (keys, held, snap_seq, keys_seq) = (state.keys, state.held, state.snap_seq, state.keys_seq);
    *state = Capture {
        keys,
        held,
        snap_seq,
        keys_seq,
        mod_buttons: state.mod_buttons,
        ..Capture::default()
    };
    look::capture(None);
    CAPTURED.store(false, Relaxed);
}

/// Tells mods which mouse buttons are held: those over the window while it has focus and the
/// mouse is on, else none.
fn publish_buttons(state: &mut Capture, buttons: u8) {
    state.mod_buttons = buttons;
    if pengvin_runtime::mods::is_active() {
        pengvin_runtime::mods::set_mouse_buttons(buttons);
    }
}

fn publish_pointer(pointer: &Pointer) {
    if pengvin_runtime::mods::is_active() {
        pengvin_runtime::mods::set_pointer_window(
            pointer.x as f32,
            pointer.y as f32,
            pointer.width as f32,
            pointer.height as f32,
            pointer.same_screen,
        );
    }
}

fn motion(
    state: &mut Capture,
    pointer: &Pointer,
    delta: Option<(i32, i32)>,
) -> ((i32, i32), Option<(i32, i32)>) {
    if let Some(delta) = delta {
        return (delta, None);
    }
    let (mx, my) = (pointer.width / 2, pointer.height / 2);
    match state.anchor {
        Some((ax, ay)) if pointer.same_screen => {
            let delta = (pointer.x - ax, pointer.y - ay);
            let warp = (delta != (0, 0)).then_some((mx, my));
            (delta, warp)
        }
        Some(_) => ((0, 0), None),
        None => ((0, 0), Some((mx, my))),
    }
}

/// Why the pointer is hidden over the title window, apart from mouse look's lock: keyboard and
/// mouse are off, or mods ask it hidden.
const HIDE_FOR_PAD: u8 = 1 << 0;
const HIDE_FOR_MODS: u8 = 1 << 1;
static HIDDEN: AtomicU8 = AtomicU8::new(0);

/// Sets or clears `reason` in `hidden`; answers the window's new state when it changes, that is
/// when the first reason comes or the last one goes.
fn hide_change(hidden: &AtomicU8, reason: u8, on: bool) -> Option<bool> {
    let before = if on {
        hidden.fetch_or(reason, Relaxed)
    } else {
        hidden.fetch_and(!reason, Relaxed)
    };
    let after = if on { before | reason } else { before & !reason };
    ((before != 0) != (after != 0)).then_some(after != 0)
}

fn hide_for(reason: u8, on: bool) -> bool {
    let change = hide_change(&HIDDEN, reason, on);
    if let Some(hidden) = change {
        window::hide_cursor(hidden);
    }
    change == Some(true)
}

fn allow_look(state: &mut Capture, capture: bool, mod_cursor: bool) -> bool {
    if mod_cursor {
        if state.captured {
            release(state, "mod cursor visible");
        }
        hide_for(HIDE_FOR_PAD, false);
        return true;
    }
    if !capture {
        release(state, "keyboard_mouse off");
        // With keyboard and mouse off nothing locks the pointer, so nothing hid it: hide it here,
        // once, so it does not sit over the picture while a pad plays.
        if hide_for(HIDE_FOR_PAD, true) {
            tracing::info!("mouse: the pointer is hidden over the window, keyboard and mouse are off");
        }
        return false;
    }
    hide_for(HIDE_FOR_PAD, false);
    true
}

struct KeySnapshot {
    seq: u64,
    down: Vec<u8>,
}

struct HostSnapshot {
    seq: u64,
    kind: HostState,
    /// Mods ask the pointer hidden over the window (and none asks it visible).
    mod_hidden: bool,
}

enum HostState {
    Unfocused,
    Disabled,
    ModCursor {
        pointer: Pointer,
        wheel: i32,
    },
    Active {
        pointer: Pointer,
        wheel: i32,
        keyboard_mouse: bool,
        keys: Option<KeySnapshot>,
        delta: Option<(i32, i32)>,
    },
}

/// Fetches display-server state with no `CAPTURE` or `Hub` lock held so blocking X11 round-trips
/// never stall concurrent simulation reads.
fn gather_host(
    focused_hint: Option<(u64, bool)>,
    keys_hint: Option<(u64, &[u8])>,
    read_keys: bool,
) -> HostSnapshot {
    // Read whatever the focus: a hidden pointer stays hidden over the window when it loses focus.
    let mod_hidden = pengvin_runtime::mods::is_active() && pengvin_runtime::mods::cursor_hidden();
    let (seq, kind) = gather_state(focused_hint, keys_hint, read_keys);
    HostSnapshot { seq, kind, mod_hidden }
}

fn gather_state(
    focused_hint: Option<(u64, bool)>,
    keys_hint: Option<(u64, &[u8])>,
    read_keys: bool,
) -> (u64, HostState) {
    let (focus_seq, focused) = focused_hint.unwrap_or_else(|| {
        let seq = next_snapshot_seq();
        (seq, window::focused())
    });
    if !focused {
        return (focus_seq, HostState::Unfocused);
    }
    let wheel = window::take_wheel();
    let mod_cursor = pengvin_runtime::mods::is_active() && pengvin_runtime::mods::cursor_visible();
    let settings = crate::settings::settings();
    if !mod_cursor && !(settings.keyboard_mouse || settings.mouse_capture) {
        return (next_snapshot_seq(), HostState::Disabled);
    }
    let seq = next_snapshot_seq();
    let Some(pointer) = window::pointer().filter(|p| p.width >= 64 && p.height >= 64) else {
        return (seq, HostState::Unfocused);
    };
    if mod_cursor {
        return (seq, HostState::ModCursor { pointer, wheel });
    }
    let keys = if !read_keys {
        None
    } else if let Some((keys_seq, down)) = keys_hint {
        Some(KeySnapshot {
            seq: keys_seq,
            down: down.to_vec(),
        })
    } else {
        let keys_seq = next_snapshot_seq();
        Some(KeySnapshot {
            seq: keys_seq,
            down: window::keys_down(),
        })
    };
    let delta = (!look::enabled()).then(window::take_pointer_delta).flatten();
    (
        seq,
        HostState::Active {
            pointer,
            wheel,
            keyboard_mouse: settings.keyboard_mouse,
            keys,
            delta,
        },
    )
}

fn finish_warp(warp: Option<(i32, i32)>) {
    let Some((mx, my)) = warp else {
        return;
    };
    let anchor = window::warp_pointer(mx, my);
    let mut state = lock(&CAPTURE);
    if state.captured {
        state.anchor = anchor;
    }
}

fn record_motion_delta(
    state: &mut Capture,
    pointer: &Pointer,
    (dx, dy): (i32, i32),
    keyboard_mouse: bool,
    now: Instant,
) {
    let suppressed = !keyboard_mouse
        || (pengvin_runtime::mods::is_active() && pengvin_runtime::mods::mouse_suppressed());
    let preview = state.motion.preview.is_some();
    if let Some(view) = &mut state.motion.preview {
        view.move_by(dx, dy, super::sensitivity());
    }
    if (dx, dy) != (0, 0) && !state.wheel_free {
        if !suppressed {
            let (dx, dy) = (dx as f32, dy as f32);
            state.motion.add(if preview { 0.0 } else { dx }, dy, now, true);
            if rico::keyboard_events::capture().wheel && rico::enabled() {
                let (_, half_w, half_h) = wheel_units(pointer.width as f32, pointer.height as f32);
                let per = 1.0 / WHEEL_COUNTS_PER_HEIGHT;
                state.wheel_ptr = (
                    (state.wheel_ptr.0 + dx * per).clamp(-half_w, half_w),
                    (state.wheel_ptr.1 + dy * per).clamp(-half_h, half_h),
                );
            }
            route_motion(&mut state.minigame, dx, dy);
        }
        state.raw_delta.0 = state.raw_delta.0.saturating_add(dx);
        state.raw_delta.1 = state.raw_delta.1.saturating_add(dy);
    }
}

fn apply_look(
    state: &mut Capture,
    snap: HostSnapshot,
    now: Instant,
) -> (Option<u8>, Option<(i32, i32)>) {
    let stale_snap = snap.seq <= state.snap_seq;
    if !stale_snap {
        state.snap_seq = snap.seq;
        hide_for(HIDE_FOR_MODS, snap.mod_hidden);
    }
    let (pointer, wheel, keyboard_mouse, keys, delta) = match snap.kind {
        HostState::Unfocused => {
            if stale_snap {
                return (state.active.then_some(state.held), None);
            }
            release(state, "focus lost");
            publish_buttons(state, 0);
            return (None, None);
        }
        HostState::Disabled => {
            if stale_snap {
                return (state.active.then_some(state.held), None);
            }
            allow_look(state, false, false);
            publish_buttons(state, 0);
            return (None, None);
        }
        HostState::ModCursor { pointer, wheel } => {
            state.wheel = state.wheel.saturating_add(wheel);
            if stale_snap {
                return (state.active.then_some(state.held), None);
            }
            allow_look(state, true, true);
            publish_pointer(&pointer);
            let held = buttons(&pointer);
            publish_buttons(state, held);
            if state.captured {
                release(state, "mod cursor visible");
            }
            state.held = held;
            state.active = true;
            return (Some(held), None);
        }
        HostState::Active {
            pointer,
            wheel,
            keyboard_mouse,
            keys,
            delta,
        } => (pointer, wheel, keyboard_mouse, keys, delta),
    };
    if let Some(keys) = keys
        && keys.seq > state.keys_seq
    {
        state.keys_seq = keys.seq;
        layout_keys(state, keyboard_mouse, keys.down);
    }
    if stale_snap {
        state.wheel = state.wheel.saturating_add(wheel);
        if !WANTED.load(Relaxed) {
            release(state, "let go");
            return (None, None);
        }
        if state.captured && state.active {
            look::deliver(delta, |delta| {
                if let Some(delta) = delta {
                    record_motion_delta(state, &pointer, delta, keyboard_mouse, now);
                }
            });
        }
        return (state.active.then_some(state.held), None);
    }
    allow_look(state, true, false);
    publish_pointer(&pointer);
    let held = buttons(&pointer);
    publish_buttons(state, held);
    let inside = pointer.same_screen
        && (0..pointer.width).contains(&pointer.x)
        && (0..pointer.height).contains(&pointer.y);
    if held & !state.held & 0b11 != 0 && inside {
        WANTED.store(true, Relaxed);
    }
    state.held = held;
    if !WANTED.load(Relaxed) {
        release(state, "let go");
        return (None, None);
    }
    if !state.captured {
        acquire(state, held);
        tracing::info!(captured = true, "mouse look capture taken");
    }
    state.active = true;
    if keyboard_mouse {
        wheel_arrow(state, &pointer, now);
    }
    let suppressed = !keyboard_mouse
        || (pengvin_runtime::mods::is_active() && pengvin_runtime::mods::mouse_suppressed());
    let route = rico::keyboard_events::capture();
    if look::enabled() {
        let direct = !suppressed && !state.wheel_free && !route.menu && !route.wheel && !route.cue
            && !route.phone && !route.lure && !route.script_stick && !route.minigame();
        look::capture(direct.then(|| [super::sensitivity(), crate::settings::settings().mouse_aim_sensitivity.get()]));
    }
    let preview = route.preview && route.menu && !route.map && !route.wheel
        && !state.wheel_free && !suppressed && !super::menu_mouse_step();
    if preview != state.motion.preview.is_some() {
        state.motion = Motion { preview: preview.then(super::Preview::default), ..Motion::default() };
    }
    let warp = look::deliver(delta, |delta| {
        let (counts, warp) = motion(state, &pointer, delta);
        record_motion_delta(state, &pointer, counts, keyboard_mouse, now);
        warp
    });
    state.wheel = state.wheel.saturating_add(wheel);
    (Some(held), warp)
}

/// How long after the first release hint the lock gives way: the hint takes effect at the window's
/// next present, and the lock's end must come after it (a frame or two in play).
const WHEEL_HINT_LEAD: Duration = Duration::from_millis(50);

// Start the compositor's lead time on the first hint, even before the
// title confirms the picker. A hold then pays no second delay.
fn wheel_hint_ready(first: &mut Option<Instant>, now: Instant, confirmed: bool) -> bool {
    let at = *first.get_or_insert(now);
    confirmed && now.duration_since(at) >= WHEEL_HINT_LEAD
}

fn wheel_arrow(state: &mut Capture, pointer: &Pointer, now: Instant) {
    // Not over the radio menu: the mouse picks nothing there.
    let on = in_wheel() && rico::enabled() && !rico::keyboard_events::radio_wheel_open();
    if !on {
        if state.wheel_hint.take().is_some() || state.wheel_free {
            if state.wheel_free {
                window::set_pointer_confined(false);
            }
            state.wheel_free = false;
            state.wheel_stale = None;
            window::set_pointer_locked(true);
        }
        return;
    }
    let (width, height) = (pointer.width as f32, pointer.height as f32);
    let (unit, half_w, half_h) = wheel_units(width, height);
    if !state.wheel_free {
        let hint = (
            f64::from(width / 2.0 + state.wheel_ptr.0 * unit),
            f64::from(height / 2.0 + state.wheel_ptr.1 * unit),
        );
        if !window::set_cursor_position_hint(hint.0, hint.1) {
            return;
        }
        let confirmed = rico::keyboard_events::wheel_cursor_ready();
        if wheel_hint_ready(&mut state.wheel_hint, now, confirmed)
            && window::set_pointer_confined(true)
        {
            state.wheel_free = true;
            state.wheel_stale = Some((pointer.x, pointer.y));
            tracing::info!(
                x = hint.0,
                y = hint.1,
                "mouse: the pointer shows over the weapon wheel, confined to the window"
            );
        }
        return;
    }
    if !pointer.same_screen || state.wheel_stale == Some((pointer.x, pointer.y)) {
        return;
    }
    state.wheel_stale = None;
    state.wheel_ptr = (
        ((pointer.x as f32 - width / 2.0) / unit).clamp(-half_w, half_w),
        ((pointer.y as f32 - height / 2.0) / unit).clamp(-half_h, half_h),
    );
}

pub(in crate::modules::gameinput) fn read(keys: &[KeyState]) -> PadState {
    read_with(keys, None, None)
}

pub(in crate::modules::gameinput) fn read_with(
    keys: &[KeyState],
    focused_hint: Option<(u64, bool)>,
    keys_hint: Option<(u64, &[u8])>,
) -> PadState {
    let snap = gather_host(focused_hint, keys_hint, true);
    let (pad, warp) = {
        let mut state = lock(&CAPTURE);
        let (held, warp) = apply_look(&mut state, snap, Instant::now());
        let driving = DRIVING.load(Relaxed);
        let pad = match held {
            None => pc_keyboard(keys, driving),
            Some(held) => {
                let wheel = state.wheel;
                let suppressed = if pengvin_runtime::mods::is_active() {
                    let raw = std::mem::take(&mut state.raw_delta);
                    state.wheel = 0;
                    pengvin_runtime::mods::mouse(held, raw, wheel)
                        || pengvin_runtime::mods::mouse_suppressed()
                } else {
                    false
                };
                if suppressed || !crate::settings::settings().keyboard_mouse {
                    pc_keyboard(keys, driving)
                } else {
                    let held = if pengvin_runtime::phone::holds() {
                        let (held, left) = pengvin_runtime::phone::mouse(held, wheel);
                        if left == 0 {
                            state.wheel = 0;
                        }
                        held
                    } else {
                        held
                    };
                    let pressed = unblocked(&mut state.blocked, held);
                    pc_pad(keys, pressed, state.motion.last_stick, driving)
                }
            }
        };
        (pad, warp)
    };
    finish_warp(warp);
    pad
}

pub(in crate::modules::gameinput) fn read_native() -> NativeMouse {
    read_native_with(None, None)
}

pub(in crate::modules::gameinput) fn read_native_with(
    focused_hint: Option<(u64, bool)>,
    keys_hint: Option<(u64, &[u8])>,
) -> NativeMouse {
    let snap = gather_host(focused_hint, keys_hint, true);
    let (out, warp) = {
        let mut state = lock(&CAPTURE);
        let (held, warp) = apply_look(&mut state, snap, Instant::now());
        let out = match held {
            None => NativeMouse::default(),
            Some(held) => {
                let buttons = unblocked(&mut state.blocked, held);
                if !in_minigame() {
                    state.minigame = None;
                }
                NativeMouse {
                    buttons,
                    wheel: std::mem::take(&mut state.wheel),
                    raw: std::mem::take(&mut state.raw_delta),
                    stick: [
                        state
                            .motion
                            .preview
                            .as_ref()
                            .map_or(state.motion.last_stick[0], super::Preview::stick),
                        state.motion.last_stick[1],
                    ],
                }
            }
        };
        (out, warp)
    };
    finish_warp(warp);
    out
}

pub(in crate::modules::gameinput) fn sample_for_frame(base: PadState) -> PadState {
    if !CAPTURED.load(Relaxed) {
        return base;
    }
    if !window::queries_block() {
        // Key-edge processing (`layout_keys`) stays owned by the input poller; frame-time reads
        // only refresh pointer motion.
        let snap = gather_host(None, None, false);
        let (pad, warp) = {
            let mut state = lock(&CAPTURE);
            if !state.captured {
                return base;
            }
            let (held, warp) = apply_look(&mut state, snap, Instant::now());
            let pad = if held.is_some()
                && crate::settings::settings().keyboard_mouse
                && !(pengvin_runtime::mods::is_active()
                    && pengvin_runtime::mods::mouse_suppressed())
            {
                frame_pad(&mut state.motion, base)
            } else {
                base
            };
            (pad, warp)
        };
        finish_warp(warp);
        return pad;
    }
    // On X11/Xwayland, display queries block on synchronous round-trips; `pengvin-input-poll`
    // refreshes `CAPTURE` every 8 ms off the simulation thread.
    let mut state = lock(&CAPTURE);
    if !state.captured || !state.active {
        return base;
    }
    if !crate::settings::settings().keyboard_mouse
        || (pengvin_runtime::mods::is_active() && pengvin_runtime::mods::mouse_suppressed())
    {
        return base;
    }
    frame_pad(&mut state.motion, base)
}

pub(in crate::modules::gameinput) fn wheel_pointer_stick(entering: bool) -> (f32, f32) {
    let mut state = lock(&CAPTURE);
    if entering {
        state.wheel_ptr = rico::keyboard_events::wheel_start_slot()
            .and_then(|k| super::WHEEL_SLOTS.get(k))
            .map(|(x, y)| (x + super::WHEEL_MIDDLE.0, y + super::WHEEL_MIDDLE.1))
            .unwrap_or_default();
    }
    wheel_slot_stick(state.wheel_ptr)
}

// A physical claim ends the held sweep. Mouse motion alone does not
// change the binding order, so pad_first cannot tell us when to resume.
pub(in crate::modules::gameinput) fn release_preview(stand_in: &mut PadState) {
    if let Some(view) = &mut lock(&CAPTURE).motion.preview {
        *view = super::Preview::default();
        stand_in.right_x = 0.0;
    }
}

pub(in crate::modules::gameinput) fn minigame_stick() -> (f32, f32) {
    minigame_edge(lock(&CAPTURE).minigame)
}

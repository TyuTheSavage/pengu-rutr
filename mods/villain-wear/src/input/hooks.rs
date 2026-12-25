//! PengVIn ABI v1.1 native input bridge for Villain Wear.

#![allow(dead_code)]

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU64, Ordering::*};
use std::sync::OnceLock;

pub use cac_input_pure::InputSink;
use cac_input_pure::{raw, xinput::PadState as XPad};
use cac_render::{Focus, Owner};
use pengvin_mod::input::{
    BLOCK_ALL_PAD, BLOCK_KEYBOARD, BLOCK_MOUSE, MOD_SHIFT, PAD_A, PAD_B, PAD_DPAD_DOWN,
    PAD_DPAD_LEFT, PAD_DPAD_RIGHT, PAD_DPAD_UP, PAD_LEFT_SHOULDER, PAD_LEFT_THUMB, PAD_MENU,
    PAD_RIGHT_SHOULDER, PAD_RIGHT_THUMB, PAD_VIEW, PAD_X, PAD_Y, Pad, PadVendor,
};

pub static WHEEL_STICKS: AtomicBool = AtomicBool::new(false);
static PLAYSTATION: AtomicBool = AtomicBool::new(false);
static CANCEL_UNTIL: AtomicU64 = AtomicU64::new(0);
static PENDING_OPEN_UNTIL: AtomicU64 = AtomicU64::new(0);
static POST_CLOSE_PAD_UNTIL: AtomicU64 = AtomicU64::new(0);
static POST_CLOSE_KEY_UNTIL: AtomicU64 = AtomicU64::new(0);
static FOCUS: OnceLock<&'static Focus> = OnceLock::new();
static SINK: OnceLock<&'static InputSink> = OnceLock::new();

static MOUSE_BUTTONS: AtomicU8 = AtomicU8::new(0);
static PREV_RAW_BUTTONS: AtomicU8 = AtomicU8::new(0);
static MOUSE_WHEEL: AtomicI32 = AtomicI32::new(0);
static LAST_MODIFIERS: AtomicU8 = AtomicU8::new(0);

pub fn studio_open() -> bool {
    FOCUS.get().is_some_and(|f| f.owner(now_ms()) == Owner::Studio)
}

pub fn wheel_open() -> bool {
    WHEEL_STICKS.load(Relaxed)
}

pub fn mouse_buttons() -> u8 {
    MOUSE_BUTTONS.load(Acquire)
}

pub fn pointer_pos() -> Option<(f32, f32)> {
    crate::host().and_then(|h| h.input().pointer_pos())
}

/// Pure helper behind `poll_wheel_mouse`: computes relative deltas, rising click edges, and wheel
/// notches from host pointer coordinates, button mask, and scroll delta, with raw `sink` fallback.
fn sample_wheel_mouse(
    prev_pos: &mut Option<(f32, f32)>,
    prev_buttons: &mut u8,
    pos: Option<(f32, f32)>,
    cur_buttons: u8,
    host_wheel: i32,
    raw: &cac_input_pure::Drain,
) -> (i32, i32, bool, bool, i32) {
    let (dx, dy) = if let Some((px, py)) = pos {
        let delta = match *prev_pos {
            Some((ox, oy)) => ((px - ox).round() as i32, (py - oy).round() as i32),
            None => (0, 0),
        };
        *prev_pos = Some((px, py));
        if delta != (0, 0) {
            delta
        } else {
            (raw.dx, raw.dy)
        }
    } else {
        (raw.dx, raw.dy)
    };
    let pressed = cur_buttons & !*prev_buttons;
    *prev_buttons = cur_buttons;
    let lmb = (pressed & 1 != 0) || (raw.down & cac_input_pure::BTN_LEFT != 0);
    let rmb = (pressed & 2 != 0) || (raw.down & cac_input_pure::BTN_RIGHT != 0);
    let wheel = if host_wheel != 0 { host_wheel } else { raw.wheel };
    (dx, dy, lmb, rmb, wheel)
}

/// Polls pointer motion, button press edges, and scroll wheel for the standalone animation wheel.
/// Reads host absolute pointer coordinates + `MOUSE_BUTTONS` + `MOUSE_WHEEL` (with raw `sink` fallback).
pub fn poll_wheel_mouse(
    prev_pos: &mut Option<(f32, f32)>,
    prev_buttons: &mut u8,
    sink: &InputSink,
) -> (i32, i32, bool, bool, i32) {
    let d = sink.drain();
    let cur = MOUSE_BUTTONS.load(Acquire);
    let wheel = MOUSE_WHEEL.swap(0, AcqRel);
    sample_wheel_mouse(prev_pos, prev_buttons, pointer_pos(), cur, wheel, &d)
}

pub fn now_ms() -> u64 {
    crate::mem::tick_ms()
}

pub fn inject_cancel(ms: u64) {
    let until = now_ms().saturating_add(ms);
    CANCEL_UNTIL.store(until, Relaxed);
}

pub fn real_key_down(vk: u16) -> bool {
    if vk == 0 || vk > 255 {
        return false;
    }
    crate::host().is_some_and(|h| h.input().is_key_down(vk as u8))
}

pub fn shift_held(sink: &InputSink) -> bool {
    sink.shift()
        || (LAST_MODIFIERS.load(Acquire) & MOD_SHIFT != 0)
        || real_key_down(0x10)
        || real_key_down(0xA0)
        || real_key_down(0xA1)
}

pub fn pad_is_playstation() -> bool {
    PLAYSTATION.load(Relaxed)
}

/// Called from `hotkeys.rs` when the `"toggle_studio"` action fires.
pub fn request_toggle_from_action() {
    let Some(sink) = SINK.get() else { return };
    let now = now_ms();
    if !studio_open() {
        PENDING_OPEN_UNTIL.store(now.saturating_add(500), Relaxed);
    }
    sink.request_toggle(now);
}

/// Kept as a no-op: studio toggling is handled by the Hotkey Editor `"toggle_studio"` action.
pub fn poll_toggle() {}

pub fn poll_sdl_pad() {}

/// Renews title input blocking for the current frame while the studio or wheel owns focus.
pub fn block_title_if_open() {
    if studio_open() || wheel_open() {
        if let Some(host) = crate::host() {
            host.input()
                .block_title(BLOCK_KEYBOARD | BLOCK_ALL_PAD | BLOCK_MOUSE);
        }
    }
}

pub fn on_open() {
    PENDING_OPEN_UNTIL.store(0, Relaxed);
    POST_CLOSE_PAD_UNTIL.store(0, Relaxed);
    POST_CLOSE_KEY_UNTIL.store(0, Relaxed);
    MOUSE_WHEEL.store(0, Release);
    crate::body_shape::reload_on_open();
    crate::face_sculpt::reload_on_open();
    crate::fitness::reload_on_open();
    if let Some(host) = crate::host() {
        let input = host.input();
        let _ = input.focus(true);
        input.set_cursor_visible(true);
        input.block_title(BLOCK_KEYBOARD | BLOCK_ALL_PAD | BLOCK_MOUSE);
    }
}

pub fn on_close() {
    let until = now_ms().saturating_add(400);
    POST_CLOSE_PAD_UNTIL.store(until, Relaxed);
    POST_CLOSE_KEY_UNTIL.store(until, Relaxed);
    crate::hotkeys::clear_pending_actions();
    MOUSE_WHEEL.store(0, Release);
    if let Some(host) = crate::host() {
        let input = host.input();
        input.set_cursor_visible(false);
        let _ = input.focus(false);
    }
}

pub(crate) fn gameinput_to_xinput(b: u32) -> u16 {
    let mut x = 0u16;
    if b & PAD_MENU != 0 { x |= 0x0010; } // Menu -> Start
    if b & PAD_VIEW != 0 { x |= 0x0020; } // View -> Back
    if b & PAD_A != 0 { x |= 0x1000; } // A
    if b & PAD_B != 0 { x |= 0x2000; } // B
    if b & PAD_X != 0 { x |= 0x4000; } // X
    if b & PAD_Y != 0 { x |= 0x8000; } // Y
    if b & PAD_DPAD_UP != 0 { x |= 0x0001; } // DPadUp
    if b & PAD_DPAD_DOWN != 0 { x |= 0x0002; } // DPadDown
    if b & PAD_DPAD_LEFT != 0 { x |= 0x0004; } // DPadLeft
    if b & PAD_DPAD_RIGHT != 0 { x |= 0x0008; } // DPadRight
    if b & PAD_LEFT_SHOULDER != 0 { x |= 0x0100; } // LB
    if b & PAD_RIGHT_SHOULDER != 0 { x |= 0x0200; } // RB
    if b & PAD_LEFT_THUMB != 0 { x |= 0x0040; } // LS
    if b & PAD_RIGHT_THUMB != 0 { x |= 0x0080; } // RS
    x
}

pub(crate) fn xinput_to_gameinput(x: u16) -> u32 {
    let mut b = 0u32;
    if x & 0x0010 != 0 { b |= PAD_MENU; }
    if x & 0x0020 != 0 { b |= PAD_VIEW; }
    if x & 0x1000 != 0 { b |= PAD_A; }
    if x & 0x2000 != 0 { b |= PAD_B; }
    if x & 0x4000 != 0 { b |= PAD_X; }
    if x & 0x8000 != 0 { b |= PAD_Y; }
    if x & 0x0001 != 0 { b |= PAD_DPAD_UP; }
    if x & 0x0002 != 0 { b |= PAD_DPAD_DOWN; }
    if x & 0x0004 != 0 { b |= PAD_DPAD_LEFT; }
    if x & 0x0008 != 0 { b |= PAD_DPAD_RIGHT; }
    if x & 0x0100 != 0 { b |= PAD_LEFT_SHOULDER; }
    if x & 0x0200 != 0 { b |= PAD_RIGHT_SHOULDER; }
    if x & 0x0040 != 0 { b |= PAD_LEFT_THUMB; }
    if x & 0x0080 != 0 { b |= PAD_RIGHT_THUMB; }
    b
}

/// Low-level key edge listener called from `NativeMod::on_key`.
pub(crate) fn handle_key(vk: u8, down: bool, repeats: u16, modifiers: u8) -> bool {
    LAST_MODIFIERS.store(modifiers, Release);
    let now = now_ms();
    let Some(sink) = SINK.get() else { return false };
    if !studio_open() && !wheel_open() {
        if now < PENDING_OPEN_UNTIL.load(Relaxed) {
            return true;
        }
        if now < POST_CLOSE_KEY_UNTIL.load(Relaxed) {
            if !down || repeats > 0 {
                return true;
            }
            POST_CLOSE_KEY_UNTIL.store(0, Relaxed);
        }
        return false;
    }
    sink.feed_key(u32::from(vk), down, now);
    true
}

/// Low-level mouse listener called from `NativeMod::on_mouse`.
pub(crate) fn handle_mouse(buttons: u8, dx: i32, dy: i32, wheel: i32) -> bool {
    MOUSE_BUTTONS.store(buttons, Release);
    let wheel_active = WHEEL_STICKS.load(Relaxed);
    let capturing = studio_open() || wheel_active;
    if !capturing {
        PREV_RAW_BUTTONS.store(buttons, Relaxed);
        return false;
    }
    let prev = PREV_RAW_BUTTONS.swap(buttons, AcqRel);
    if wheel != 0 {
        MOUSE_WHEEL.fetch_add(wheel, AcqRel);
    }
    if wheel_active {
        if let Some(sink) = SINK.get() {
            let diff = buttons ^ prev;
            let mut raw_flags = 0u16;
            if diff & 1 != 0 {
                raw_flags |= if buttons & 1 != 0 { raw::BTN_L_DOWN } else { raw::BTN_L_UP };
            }
            if diff & 2 != 0 {
                raw_flags |= if buttons & 2 != 0 { raw::BTN_R_DOWN } else { raw::BTN_R_UP };
            }
            if diff & 4 != 0 {
                raw_flags |= if buttons & 4 != 0 { raw::BTN_M_DOWN } else { raw::BTN_M_UP };
            }
            sink.feed_raw(
                raw::RawEvent::Mouse {
                    dx,
                    dy,
                    buttons: raw_flags,
                    wheel: 0,
                    absolute: false,
                },
                now_ms(),
            );
        }
    } else if let Some(sink) = SINK.get() {
        if dx != 0 || dy != 0 {
            sink.add_motion(dx, dy);
        }
    }
    true
}

/// Mutable gamepad listener called from `NativeMod::on_gamepad`.
pub(crate) fn handle_gamepad(slot: u32, connected: bool, pad: &mut Pad) -> u32 {
    let now = now_ms();
    let studio_owns = studio_open() || wheel_open();
    if slot != 0 {
        return if studio_owns { u32::MAX } else { 0 };
    }
    if let Some(host) = crate::host() {
        let is_sony = host.input().pad_vendor(slot) == PadVendor::PlayStation;
        PLAYSTATION.store(is_sony, Relaxed);
    }
    let Some(sink) = SINK.get() else {
        return if studio_owns { u32::MAX } else { 0 };
    };
    if !connected {
        sink.set_pad(XPad::default());
        return if studio_owns { u32::MAX } else { 0 };
    }
    let xb = gameinput_to_xinput(pad.buttons);
    crate::anim_wheel::game_pad_read(1, 0xFFFF, xb);
    let state = XPad {
        buttons: xb,
        lt: (pad.left_trigger.clamp(0.0, 1.0) * 255.0).round() as u8,
        rt: (pad.right_trigger.clamp(0.0, 1.0) * 255.0).round() as u8,
        lx: (pad.left_x.clamp(-1.0, 1.0) * 32767.0).round() as i16,
        ly: (pad.left_y.clamp(-1.0, 1.0) * 32767.0).round() as i16,
        rx: (pad.right_x.clamp(-1.0, 1.0) * 32767.0).round() as i16,
        ry: (pad.right_y.clamp(-1.0, 1.0) * 32767.0).round() as i16,
    };
    sink.set_pad(state);
    if studio_owns || now < PENDING_OPEN_UNTIL.load(Relaxed) {
        return u32::MAX;
    }
    if now < POST_CLOSE_PAD_UNTIL.load(Relaxed) {
        if xb == 0 {
            POST_CLOSE_PAD_UNTIL.store(0, Relaxed);
        } else {
            return u32::MAX;
        }
    }
    if crate::anim_wheel::game_axes_hidden() {
        pad.left_x = 0.0;
        pad.left_y = 0.0;
        pad.right_x = 0.0;
        pad.right_y = 0.0;
        pad.left_trigger = 0.0;
        pad.right_trigger = 0.0;
    }
    let hide_x = crate::anim_wheel::game_hidden_buttons();
    if hide_x != 0 {
        return xinput_to_gameinput(hide_x);
    }
    0
}

pub fn install(focus: &'static Focus, sink: &'static InputSink) -> Result<String, String> {
    let _ = FOCUS.set(focus);
    // Disable legacy hardcoded open-key detection inside `InputSink::feed_key`;
    // toggling is routed through PengVIn's Hotkey Editor `"toggle_studio"` action.
    sink.set_open_key(0);
    let _ = SINK.set(sink);
    let binding = crate::hotkeys::format_toggle_studio_binding()
        .unwrap_or_else(|| "F5 / RB+DPadLeft".to_owned());
    Ok(format!("pengvin ABI v1.1 input bridge installed ({binding})"))
}

pub fn stats_line() -> String {
    "pengvin-abi-input".to_owned()
}

pub fn pointer_debug() -> String {
    let Some(host) = crate::host() else {
        return String::new();
    };
    let Some((x, y)) = host.input().pointer_pos() else {
        return String::new();
    };
    let (w, h) = host.memory_ext().output_size();
    format!(" raw {x:.0},{y:.0} of {w}x{h}")
}

pub fn drain_into_pointer(sink: &InputSink, p: &mut cac_render::cursor::Pointer) {
    static PREV_BTN: AtomicU8 = AtomicU8::new(0);

    let d = sink.drain();
    if let Some(host) = crate::host() {
        if let Some((px, py)) = host.input().pointer_pos() {
            let (ow, oh) = host.memory_ext().output_size();
            let (cw, ch) = if ow > 0 && oh > 0 {
                (ow as f32, oh as f32)
            } else {
                p.size()
            };
            if cw > 0.0 && ch > 0.0 {
                let fx = (px / cw).clamp(0.0, 1.0);
                let fy = (py / ch).clamp(0.0, 1.0);
                p.place(fx, fy);
            }
        } else if d.dx != 0 || d.dy != 0 {
            p.motion(d.dx, d.dy);
        }
    } else if d.dx != 0 || d.dy != 0 {
        p.motion(d.dx, d.dy);
    }
    let cur = MOUSE_BUTTONS.load(Acquire);
    let prev = PREV_BTN.swap(cur, AcqRel);
    let diff = cur ^ prev;
    if diff & 1 != 0 {
        p.button(cac_render::cursor::Button::Left, cur & 1 != 0);
    }
    if diff & 2 != 0 {
        p.button(cac_render::cursor::Button::Right, cur & 2 != 0);
    }
    if diff & 4 != 0 {
        p.button(cac_render::cursor::Button::Middle, cur & 4 != 0);
    }
    let wheel = MOUSE_WHEEL.swap(0, AcqRel);
    if wheel != 0 {
        // Host wheel is whole notches, up positive; the menu takes notches, down positive.
        p.wheel(-(wheel as f32));
    } else if d.wheel != 0 {
        p.wheel(d.wheel as f32 / 120.0);
    }
    while let Some(c) = sink.pop_char() {
        p.typed(c);
    }
}

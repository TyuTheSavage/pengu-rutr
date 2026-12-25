//! ABI v1.2 `input_ext` table: per-key title blocking, synthetic key edges, typed text and pad
//! buttons as `on_key` edges.

use std::time::Instant;

use pengvin_mod::input::{
    MOD_ALT, MOD_CTRL, MOD_SHIFT, PAD_A, PAD_B, PAD_DPAD_DOWN, PAD_DPAD_LEFT, PAD_DPAD_RIGHT,
    PAD_DPAD_UP, PAD_LEFT_SHOULDER, PAD_LEFT_THUMB, PAD_MENU, PAD_RIGHT_SHOULDER, PAD_RIGHT_THUMB,
    PAD_VIEW, PAD_X, PAD_Y, VK_GAMEPAD_A, VK_GAMEPAD_B, VK_GAMEPAD_DPAD_DOWN, VK_GAMEPAD_DPAD_LEFT,
    VK_GAMEPAD_DPAD_RIGHT, VK_GAMEPAD_DPAD_UP, VK_GAMEPAD_LEFT_SHOULDER,
    VK_GAMEPAD_LEFT_THUMBSTICK_BUTTON, VK_GAMEPAD_LEFT_TRIGGER, VK_GAMEPAD_MENU,
    VK_GAMEPAD_RIGHT_SHOULDER, VK_GAMEPAD_RIGHT_THUMBSTICK_BUTTON, VK_GAMEPAD_RIGHT_TRIGGER,
    VK_GAMEPAD_VIEW, VK_GAMEPAD_X, VK_GAMEPAD_Y,
};

use super::{ModRuntime, Repeats, input};

/// Pad mask bit asking the host to zero the left trigger (buttons use bits 0-13).
pub const PAD_MASK_LEFT_TRIGGER: u32 = 1 << 14;
/// Pad mask bit asking the host to zero the right trigger.
pub const PAD_MASK_RIGHT_TRIGGER: u32 = 1 << 15;
const TRIGGER_THRESHOLD: f32 = 0.5;

const PAD_KEYS: [(u32, u8); 16] = [
    (PAD_MENU, VK_GAMEPAD_MENU),
    (PAD_VIEW, VK_GAMEPAD_VIEW),
    (PAD_A, VK_GAMEPAD_A),
    (PAD_B, VK_GAMEPAD_B),
    (PAD_X, VK_GAMEPAD_X),
    (PAD_Y, VK_GAMEPAD_Y),
    (PAD_DPAD_UP, VK_GAMEPAD_DPAD_UP),
    (PAD_DPAD_DOWN, VK_GAMEPAD_DPAD_DOWN),
    (PAD_DPAD_LEFT, VK_GAMEPAD_DPAD_LEFT),
    (PAD_DPAD_RIGHT, VK_GAMEPAD_DPAD_RIGHT),
    (PAD_LEFT_SHOULDER, VK_GAMEPAD_LEFT_SHOULDER),
    (PAD_RIGHT_SHOULDER, VK_GAMEPAD_RIGHT_SHOULDER),
    (PAD_LEFT_THUMB, VK_GAMEPAD_LEFT_THUMBSTICK_BUTTON),
    (PAD_RIGHT_THUMB, VK_GAMEPAD_RIGHT_THUMBSTICK_BUTTON),
    (PAD_MASK_LEFT_TRIGGER, VK_GAMEPAD_LEFT_TRIGGER),
    (PAD_MASK_RIGHT_TRIGGER, VK_GAMEPAD_RIGHT_TRIGGER),
];

/// Buttons plus the trigger bits for triggers past the threshold.
fn pad_mask(buttons: u32, left: f32, right: f32) -> u32 {
    let mut mask = buttons & PAD_KEYS.iter().fold(0, |all, &(bit, _)| all | bit);
    if left >= TRIGGER_THRESHOLD {
        mask |= PAD_MASK_LEFT_TRIGGER;
    }
    if right >= TRIGGER_THRESHOLD {
        mask |= PAD_MASK_RIGHT_TRIGGER;
    }
    mask
}

/// One mod's pad-key edge state.
#[derive(Default)]
pub(crate) struct PadKeys {
    repeats: Repeats<16>,
    consumed: u32,
}

/// A pad-key edge: `(mask bit, vk, down, repeats)`.
type PadEdge = (u32, u8, bool, u16);

impl PadKeys {
    /// Releases, then presses and due repeats, for the pad now showing `mask`.
    fn edges(&mut self, mask: u32, now: Instant) -> Vec<PadEdge> {
        self.repeats.edges(
            now,
            |i| mask & PAD_KEYS[i].0 != 0,
            |i, down, repeats| (PAD_KEYS[i].0, PAD_KEYS[i].1, down, repeats),
        )
    }

    /// A consumed press keeps its button from the title until release.
    fn settle(&mut self, bit: u32, down: bool, taken: bool) {
        if !down {
            self.consumed &= !bit;
        } else if taken {
            self.consumed |= bit;
        }
    }
}

impl ModRuntime {
    /// Feeds the merged pad to mods that took pad keys; returns the bits their `on_key` consumed.
    pub(super) fn dispatch_pad_keys(
        &self,
        buttons: u32,
        left: f32,
        right: f32,
        now: Instant,
    ) -> u32 {
        let mask = pad_mask(buttons, left, right);
        let mut consumed = 0;
        for m in &self.loaded {
            let Some(on_key) = m.callbacks.on_key else {
                continue;
            };
            let edges = match m.ctx.input.pad_keys().as_mut() {
                Some(keys) => keys.edges(if self.owns_input(m) { mask } else { 0 }, now),
                None => continue,
            };
            for (bit, vk, down, repeats) in edges {
                // SAFETY: `user` is mod-owned and valid until `shutdown`.
                let taken = unsafe { on_key(m.callbacks.user, vk, down, repeats, 0) };
                if let Some(keys) = m.ctx.input.pad_keys().as_mut() {
                    keys.settle(bit, down, taken);
                }
            }
            consumed |= m
                .ctx
                .input
                .pad_keys()
                .as_ref()
                .map_or(0, |keys| keys.consumed);
        }
        consumed
    }

    /// Queues the character a pressed key types for mods that want text.
    pub(super) fn type_key(&self, vk: u8, modifiers: u8) {
        if !self.session.input_state.wants_text() || modifiers & (MOD_CTRL | MOD_ALT) == MOD_CTRL {
            return;
        }
        if let Some(c) =
            pengvin_win32::window::key_text(vk, modifiers & MOD_SHIFT != 0).filter(|&c| typeable(c))
        {
            self.session.input_state.push_char(c);
        }
    }
}

/// Printable characters plus the editing controls WM_CHAR carries.
fn typeable(c: char) -> bool {
    !c.is_control() || matches!(c, '\u{8}' | '\t' | '\r')
}

/// # Safety
/// `ctx` is 0 or a live pinned `ModContext`.
unsafe fn client<'a>(ctx: usize) -> Option<&'a input::Client> {
    unsafe { super::mod_ctx(ctx) }.map(|c| &c.input).filter(|c| !c.is_closed())
}

pub(super) unsafe extern "C" fn block_key_ffi(ctx: usize, vk: u8) {
    // SAFETY: the host passes the pinned `ModContext` as `ctx`.
    if let Some(c) = unsafe { client(ctx) } {
        c.state().block_key(vk);
    }
}

pub(super) unsafe extern "C" fn inject_key_ffi(ctx: usize, vk: u8, down: bool) -> bool {
    // SAFETY: as in `block_key_ffi`.
    unsafe { client(ctx) }.is_some_and(|c| c.state().inject_key(vk, down))
}

pub(super) unsafe extern "C" fn set_want_text_ffi(ctx: usize, want: bool) {
    // SAFETY: as in `block_key_ffi`.
    if let Some(c) = unsafe { client(ctx) } {
        c.state().set_want_text(c.owner_id(), want);
    }
}

pub(super) unsafe extern "C" fn drain_typed_ffi(ctx: usize, out: *mut u32, cap: usize) -> usize {
    if out.is_null() || !out.is_aligned() || cap == 0 {
        return 0;
    }
    // SAFETY: as in `block_key_ffi`.
    let Some(c) = (unsafe { client(ctx) }) else {
        return 0;
    };
    // SAFETY: the caller lends `cap` writable `u32`s at `out`, checked non-null and aligned.
    let out = unsafe { std::slice::from_raw_parts_mut(out, cap) };
    c.state().drain_typed(c.owner_id(), out)
}

pub(super) unsafe extern "C" fn focus_held_ffi(ctx: usize) -> bool {
    // SAFETY: as in `block_key_ffi`.
    unsafe { client(ctx) }.is_some_and(|c| c.state().focus_owner() != 0)
}

pub(super) unsafe extern "C" fn set_pad_keys_ffi(ctx: usize, on: bool) {
    // SAFETY: as in `block_key_ffi`.
    if let Some(c) = unsafe { client(ctx) } {
        let mut keys = c.pad_keys();
        if on {
            keys.get_or_insert_with(PadKeys::default);
        } else {
            *keys = None;
        }
    }
}

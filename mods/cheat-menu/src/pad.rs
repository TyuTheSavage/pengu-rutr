//! Gamepad chord filter (`D-pad Down + Y`) with 80ms stagger suppression, 50ms quick-tap replay,
//! post-close button latching, and trigger/button zeroing while preserving analog sticks; with
//! noclip on, the left stick, triggers and RB fly instead of reaching the title. With
//! passthrough (driving with the menu open), only the menu's own buttons are taken.

use std::time::{Duration, Instant};

use pengvin_mod::input::{
    PAD_A, PAD_ALL_BUTTONS, PAD_B, PAD_DPAD_DOWN, PAD_DPAD_LEFT, PAD_DPAD_RIGHT, PAD_DPAD_UP,
    PAD_RIGHT_SHOULDER, PAD_Y, Pad,
};

use crate::state::NoclipInput;

pub const PADS: usize = 4;
const MOD_MENU_CHORD: u32 = PAD_DPAD_DOWN | PAD_Y;
/// The buttons the open mod menu reads (D-pad, A, B) and Y of its open/close chord.
const MOD_MENU_BUTTONS: u32 =
    PAD_DPAD_UP | PAD_DPAD_DOWN | PAD_DPAD_LEFT | PAD_DPAD_RIGHT | PAD_A | PAD_B | PAD_Y;
/// Hold back a lone D-pad down or Y briefly so a staggered D-pad down + Y chord never leaks
/// either button to the title; quick taps released earlier are replayed cleanly.
const MOD_MENU_CHORD_WINDOW: Duration = Duration::from_millis(80);
const MOD_MENU_TAP_REPLAY: Duration = Duration::from_millis(50);

/// The menu's answer to one pad poll.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MenuPoll {
    pub open: bool,
    pub passthrough: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct PadSlot {
    latched: u32,
    pending: Option<(u32, Instant)>,
    replay: Option<(u32, Instant)>,
    prev_phys: u32,
    was_open: bool,
}

#[derive(Default)]
pub struct ModMenuPadFilter {
    slots: [PadSlot; PADS],
    slot_phys: [u32; PADS],
    slot_chord: [bool; PADS],
    slot_motion: [NoclipInput; PADS],
}

/// Noclip movement from one pad: left stick forward/right, right minus left trigger up, RB boost.
fn pad_motion(pad: &Pad) -> NoclipInput {
    let deadzone = |v: f32, dz: f32| {
        if v.abs() <= dz {
            0.0
        } else {
            ((v.abs() - dz) / (1.0 - dz)).copysign(v)
        }
    };
    NoclipInput {
        forward: deadzone(pad.left_y, 0.15),
        right: deadzone(pad.left_x, 0.15),
        up: deadzone(pad.right_trigger, 0.05) - deadzone(pad.left_trigger, 0.05),
        fast: pad.buttons & PAD_RIGHT_SHOULDER != 0,
    }
}

impl ModMenuPadFilter {
    /// Filters one gamepad slot during `NativeMod::on_gamepad`.
    ///
    /// Mutates `pad` in place (zeroing buttons & triggers while open, keeping analog sticks live,
    /// suppressing pending/latched bits, or injecting quick-tap replays) and returns the consumed
    /// button mask for the host (never `u32::MAX`, so the host does not zero analog sticks).
    /// With `noclip` on, the slot's movement is kept for [`Self::noclip_input`] and the left
    /// stick, triggers and RB are taken from the title whether the menu is open or not.
    pub fn apply_slot<R>(
        &mut self,
        slot_index: usize,
        connected: bool,
        noclip: bool,
        pad: &mut Pad,
        now: Instant,
        poll_menu: impl FnOnce(u32, bool) -> (MenuPoll, R),
    ) -> (u32, R) {
        if slot_index >= PADS {
            let (_open, extra) = poll_menu(self.any_buttons(), self.any_chord());
            return (0, extra);
        }

        if !connected {
            self.slots[slot_index] = PadSlot::default();
            self.slot_phys[slot_index] = 0;
            self.slot_chord[slot_index] = false;
            self.slot_motion[slot_index] = NoclipInput::default();
            let (_open, extra) = poll_menu(self.any_buttons(), self.any_chord());
            return (0, extra);
        }

        // Read movement before the open menu masks buttons and triggers.
        self.slot_motion[slot_index] = if noclip {
            pad_motion(pad)
        } else {
            NoclipInput::default()
        };
        let (mask, extra) = self.filter_buttons(slot_index, noclip, pad, now, poll_menu);
        if !noclip {
            return (mask, extra);
        }
        pad.left_x = 0.0;
        pad.left_y = 0.0;
        pad.left_trigger = 0.0;
        pad.right_trigger = 0.0;
        pad.buttons &= !PAD_RIGHT_SHOULDER;
        (mask | PAD_RIGHT_SHOULDER, extra)
    }

    /// Noclip movement across every connected pad: the strongest push on each axis.
    pub fn noclip_input(&self) -> NoclipInput {
        let strongest = |a: f32, b: f32| if b.abs() > a.abs() { b } else { a };
        self.slot_motion
            .iter()
            .fold(NoclipInput::default(), |acc, m| NoclipInput {
                forward: strongest(acc.forward, m.forward),
                right: strongest(acc.right, m.right),
                up: strongest(acc.up, m.up),
                fast: acc.fast || m.fast,
            })
    }

    fn filter_buttons<R>(
        &mut self,
        slot_index: usize,
        noclip: bool,
        pad: &mut Pad,
        now: Instant,
        poll_menu: impl FnOnce(u32, bool) -> (MenuPoll, R),
    ) -> (u32, R) {
        let phys = pad.buttons;
        self.slot_phys[slot_index] = phys;
        self.slot_chord[slot_index] = phys & MOD_MENU_CHORD == MOD_MENU_CHORD;

        let (menu, extra) = poll_menu(self.any_buttons(), self.any_chord());

        let slot = &mut self.slots[slot_index];
        let closed_this_poll = slot.was_open && !menu.open;
        slot.was_open = menu.open;
        let prev_phys = std::mem::replace(&mut slot.prev_phys, phys);

        if menu.open || closed_this_poll {
            slot.pending = None;
            slot.replay = None;
            if menu.passthrough && !noclip {
                slot.latched = phys & MOD_MENU_BUTTONS;
                pad.buttons &= !MOD_MENU_BUTTONS;
                return (MOD_MENU_BUTTONS, extra);
            }
            slot.latched = phys;
            pad.buttons = 0;
            pad.left_trigger = 0.0;
            pad.right_trigger = 0.0;
            return (PAD_ALL_BUTTONS, extra);
        }

        slot.latched &= phys;

        if let Some((rbtn, until)) = slot.replay
            && (now >= until || phys & rbtn != 0)
        {
            slot.replay = None;
        }

        let unlatched = phys & !slot.latched;
        if let Some((pbtn, since)) = slot.pending {
            if unlatched & pbtn == 0 {
                slot.pending = None;
                slot.replay = Some((pbtn, now + MOD_MENU_TAP_REPLAY));
            } else if now.saturating_duration_since(since) >= MOD_MENU_CHORD_WINDOW {
                slot.pending = None;
            }
        }
        if slot.pending.is_none() {
            let rising_chord = (unlatched & !prev_phys) & MOD_MENU_CHORD;
            if rising_chord == PAD_DPAD_DOWN || rising_chord == PAD_Y {
                slot.pending = Some((rising_chord, now));
            }
        }

        let mask = slot.latched | slot.pending.map_or(0, |(b, _)| b);
        if mask != 0 {
            pad.buttons &= !mask;
        }
        let replay_btn = slot.replay.map_or(0, |(b, _)| b);
        if replay_btn != 0 {
            pad.buttons |= replay_btn;
        }
        // Never include a replayed button bit in the consumed mask, or the host will strip it.
        (mask & !replay_btn, extra)
    }

    fn any_buttons(&self) -> u32 {
        self.slot_phys.iter().fold(0u32, |acc, &b| acc | b)
    }

    fn any_chord(&self) -> bool {
        self.slot_chord.iter().any(|&c| c)
    }
}

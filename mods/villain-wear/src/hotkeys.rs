//! PengVIn Hotkey Editor integration for Villain Wear (`host.actions()` + `host.actions_ext()`).
//!
//! All user-facing hotkeys are registered during `NativeMod::register()` so they appear in
//! Pause -> Settings -> PengVIn -> Mods -> Villain Wear and can be rebound live.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::*};

use cac_ui::app::PadButton;
use pengvin_mod::Host;
use pengvin_mod::actions::{ActionId, KeyChord, PadChord};
use pengvin_mod::input::{
    MOD_ALT, MOD_CTRL, MOD_SHIFT, PAD_A, PAD_B, PAD_DPAD_DOWN, PAD_DPAD_LEFT, PAD_DPAD_RIGHT,
    PAD_DPAD_UP, PAD_LEFT_SHOULDER, PAD_LEFT_THUMB, PAD_MENU, PAD_RIGHT_SHOULDER, PAD_RIGHT_THUMB,
    PAD_VIEW, PAD_X, PAD_Y, VK_6, VK_C, VK_CONTROL, VK_F5, VK_LCONTROL, VK_LMENU, VK_LSHIFT,
    VK_MENU, VK_MULTIPLY, VK_OEM_5, VK_RCONTROL, VK_RMENU, VK_RSHIFT, VK_SHIFT, VK_V,
};

pub const ID_TOGGLE_STUDIO: &str = "toggle_studio";
pub const ID_ANIM_WHEEL: &str = "anim_wheel";
pub const ID_SECTION_CAM: &str = "section_cam";
pub const ID_COMPARE_LOOK: &str = "compare_look";
pub const ID_CYCLE_FOCUS: &str = "cycle_focus";
pub const ID_SAVE_LOOK: &str = "save_look";
pub const ID_WEAR_LOOK: &str = "wear_look";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActionSpec {
    pub id: &'static str,
    pub label: &'static str,
    pub description: &'static str,
    pub default_key: KeyChord,
    pub default_pad: PadChord,
    pub consume: bool,
}

/// Complete list of Villain Wear hotkeys surfaced in PengVIn's Hotkey Editor.
pub const ACTION_SPECS: [ActionSpec; 7] = [
    ActionSpec {
        id: ID_TOGGLE_STUDIO,
        label: "Toggle Wardrobe Studio",
        description: "Open or close the Wardrobe Studio.",
        default_key: KeyChord::key(VK_F5),
        default_pad: PadChord::new(PAD_RIGHT_SHOULDER | PAD_DPAD_LEFT),
        consume: true,
    },
    ActionSpec {
        id: ID_ANIM_WHEEL,
        label: "Animation Wheel",
        description: "Hold to open the player animation wheel.",
        default_key: KeyChord::key(VK_6),
        default_pad: PadChord::new(PAD_LEFT_SHOULDER | PAD_DPAD_UP),
        consume: true,
    },
    ActionSpec {
        id: ID_SECTION_CAM,
        label: "Toggle Section Camera",
        description: "Switch between the studio section camera and the title camera.",
        default_key: KeyChord::key(VK_MULTIPLY),
        default_pad: PadChord::UNBOUND,
        consume: false,
    },
    ActionSpec {
        id: ID_COMPARE_LOOK,
        label: "Compare Original Look",
        description: "Hold in the studio to preview the original look.",
        default_key: KeyChord::key(VK_C),
        default_pad: PadChord::UNBOUND,
        consume: false,
    },
    ActionSpec {
        id: ID_CYCLE_FOCUS,
        label: "Cycle Studio Focus",
        description: "Move focus between the browser, camera controls, and studio panel.",
        default_key: KeyChord::key(VK_V),
        default_pad: PadChord::UNBOUND,
        consume: false,
    },
    ActionSpec {
        id: ID_SAVE_LOOK,
        label: "Quick Save Look",
        description: "Save the current look to saved looks.",
        default_key: KeyChord::key(VK_OEM_5),
        default_pad: PadChord::UNBOUND,
        consume: false,
    },
    ActionSpec {
        id: ID_WEAR_LOOK,
        label: "Wear Look on Player",
        description: "Apply the current studio look to the player.",
        default_key: KeyChord::new(VK_OEM_5, MOD_SHIFT),
        default_pad: PadChord::UNBOUND,
        consume: false,
    },
];

pub const ACT_SECTION_CAM: u32 = 1 << 0;
pub const ACT_CYCLE_FOCUS: u32 = 1 << 1;
pub const ACT_SAVE_LOOK: u32 = 1 << 2;
pub const ACT_WEAR_LOOK: u32 = 1 << 3;

static TOGGLE_STUDIO_ID: AtomicU32 = AtomicU32::new(0);
static ANIM_WHEEL_ID: AtomicU32 = AtomicU32::new(0);
static SECTION_CAM_ID: AtomicU32 = AtomicU32::new(0);
static COMPARE_LOOK_ID: AtomicU32 = AtomicU32::new(0);
static CYCLE_FOCUS_ID: AtomicU32 = AtomicU32::new(0);
static SAVE_LOOK_ID: AtomicU32 = AtomicU32::new(0);
static WEAR_LOOK_ID: AtomicU32 = AtomicU32::new(0);

static PENDING_ACTIONS: AtomicU32 = AtomicU32::new(0);
static ANIM_WHEEL_PRESSED: AtomicBool = AtomicBool::new(false);

unsafe extern "C" fn on_action(_user: usize, id: ActionId) {
    let _ = std::panic::catch_unwind(|| {
        if id == 0 {
            return;
        }
        if id == TOGGLE_STUDIO_ID.load(Acquire) {
            crate::input::hooks::request_toggle_from_action();
            return;
        }
        if id == ANIM_WHEEL_ID.load(Acquire) {
            if !crate::input::hooks::studio_open() && !crate::input::hooks::wheel_open() {
                ANIM_WHEEL_PRESSED.store(true, Release);
            }
            return;
        }
        // Studio-only actions only take effect while the studio is open.
        if !crate::input::hooks::studio_open() {
            return;
        }
        if id == SECTION_CAM_ID.load(Acquire) {
            PENDING_ACTIONS.fetch_or(ACT_SECTION_CAM, AcqRel);
        } else if id == CYCLE_FOCUS_ID.load(Acquire) {
            PENDING_ACTIONS.fetch_or(ACT_CYCLE_FOCUS, AcqRel);
        } else if id == SAVE_LOOK_ID.load(Acquire) {
            PENDING_ACTIONS.fetch_or(ACT_SAVE_LOOK, AcqRel);
        } else if id == WEAR_LOOK_ID.load(Acquire) {
            PENDING_ACTIONS.fetch_or(ACT_WEAR_LOOK, AcqRel);
        }
    });
}

pub fn register(host: Host, wheel: Option<cac_core::anim_wheel::Config>) {
    let actions = host.actions();
    let slots = [
        &TOGGLE_STUDIO_ID,
        &ANIM_WHEEL_ID,
        &SECTION_CAM_ID,
        &COMPARE_LOOK_ID,
        &CYCLE_FOCUS_ID,
        &SAVE_LOOK_ID,
        &WEAR_LOOK_ID,
    ];
    for (mut spec, slot) in ACTION_SPECS.into_iter().zip(slots) {
        if spec.id == ID_ANIM_WHEEL {
            let Some(cfg) = wheel else { continue };
            spec.default_key = cfg.key.map_or(KeyChord::UNBOUND, |key| KeyChord::key(key as u8));
            spec.default_pad = cfg.pad.map_or(PadChord::UNBOUND, |chord| {
                PadChord::new(crate::input::hooks::xinput_to_gameinput(chord.mask))
            });
        }
        let id = actions
            .action(spec.id, spec.label)
            .description(spec.description)
            .default_key(spec.default_key)
            .default_pad(spec.default_pad)
            .consume(spec.consume)
            .on_trigger(on_action, 0)
            .unwrap_or(0);
        slot.store(id, Release);
    }
}

/// Drains studio action bits queued by `ActionFn` callbacks since the last UI tick.
pub fn take_pending_actions() -> u32 {
    PENDING_ACTIONS.swap(0, AcqRel)
}

/// Clears any pending studio action bits (called when the studio closes).
pub fn clear_pending_actions() {
    PENDING_ACTIONS.store(0, Release);
}

/// Consumes a rising-edge trigger for the animation wheel action.
pub fn take_anim_wheel_pressed() -> bool {
    ANIM_WHEEL_PRESSED.swap(false, AcqRel)
}

/// Live held state of the `"compare_look"` action from the host.
pub fn is_compare_down() -> bool {
    let id = COMPARE_LOOK_ID.load(Acquire);
    id != 0 && crate::host().is_some_and(|h| h.actions_ext().is_down(id))
}

/// Live `(KeyChord, PadChord)` currently bound to `"anim_wheel"`.
pub fn anim_wheel_binding() -> Option<(KeyChord, PadChord)> {
    let id = ANIM_WHEEL_ID.load(Acquire);
    if id == 0 {
        return None;
    }
    crate::host()?.actions_ext().get_binding(id)
}

/// Human-readable live binding label for `"anim_wheel"` (e.g. `"N / LB+DPadUp"`).
pub fn format_anim_wheel_binding() -> Option<String> {
    let id = ANIM_WHEEL_ID.load(Acquire);
    if id == 0 {
        return None;
    }
    crate::host()?.actions_ext().format_binding(id)
}

/// Human-readable live binding label for `"toggle_studio"`.
pub fn format_toggle_studio_binding() -> Option<String> {
    let id = TOGGLE_STUDIO_ID.load(Acquire);
    if id == 0 {
        return None;
    }
    crate::host()?.actions_ext().format_binding(id)
}

const PAD_HINT_ORDER: [(u32, PadButton); 14] = [
    (PAD_MENU, PadButton::Menu),
    (PAD_VIEW, PadButton::View),
    (PAD_LEFT_THUMB, PadButton::Ls),
    (PAD_RIGHT_THUMB, PadButton::Rs),
    (PAD_LEFT_SHOULDER, PadButton::Lb),
    (PAD_RIGHT_SHOULDER, PadButton::Rb),
    (PAD_A, PadButton::A),
    (PAD_B, PadButton::B),
    (PAD_X, PadButton::X),
    (PAD_Y, PadButton::Y),
    (PAD_DPAD_UP, PadButton::Up),
    (PAD_DPAD_DOWN, PadButton::Down),
    (PAD_DPAD_LEFT, PadButton::Left),
    (PAD_DPAD_RIGHT, PadButton::Right),
];

pub fn toggle_studio_binding() -> Option<(KeyChord, PadChord)> {
    let id = TOGGLE_STUDIO_ID.load(Acquire);
    if id == 0 {
        return None;
    }
    crate::host()?.actions_ext().get_binding(id)
}

pub fn toggle_studio_hint((key, pad): (KeyChord, PadChord)) -> (Option<String>, Vec<PadButton>) {
    let key_label = format_toggle_studio_binding()
        .filter(|_| key.is_bound())
        .map(|label| match label.split_once(" / ") {
            Some((key_only, _)) if pad.is_bound() => key_only.to_owned(),
            _ => label,
        });
    let buttons = PAD_HINT_ORDER
        .iter()
        .filter(|(bit, _)| pad.buttons & bit != 0)
        .map(|&(_, button)| button)
        .collect();
    (key_label, buttons)
}

/// Live held check for a keyboard chord using the host's live held-key state.
pub fn is_key_chord_down(chord: KeyChord) -> bool {
    if !chord.is_bound() {
        return false;
    }
    let Some(h) = crate::host() else {
        return false;
    };
    let input = h.input();
    if !input.is_key_down(chord.vk) {
        return false;
    }
    let ctrl = input.is_key_down(VK_CONTROL)
        || input.is_key_down(VK_LCONTROL)
        || input.is_key_down(VK_RCONTROL);
    let shift = input.is_key_down(VK_SHIFT)
        || input.is_key_down(VK_LSHIFT)
        || input.is_key_down(VK_RSHIFT);
    let alt = input.is_key_down(VK_MENU)
        || input.is_key_down(VK_LMENU)
        || input.is_key_down(VK_RMENU);
    let mods = (u8::from(ctrl) * MOD_CTRL)
        | (u8::from(shift) * MOD_SHIFT)
        | (u8::from(alt) * MOD_ALT);
    mods == chord.modifiers
}

use std::sync::atomic::{AtomicU8, Ordering};

use pengvin_linux::input::{self as host, ControllerState};
use serde::{Deserialize, Serialize};

use super::PadControl;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Button {
    A,
    B,
    X,
    Y,
    Lb,
    Rb,
    Lt,
    Rt,
    Ls,
    Rs,
    View,
    Menu,
    Up,
    Down,
    Left,
    Right,
    #[serde(rename = "none")]
    Nothing,
}

pengvin_core::choices!(Button {
    Button::A => "A",
    Button::B => "B",
    Button::X => "X",
    Button::Y => "Y",
    Button::Lb => "LB",
    Button::Rb => "RB",
    Button::Lt => "LT",
    Button::Rt => "RT",
    Button::Ls => "LS",
    Button::Rs => "RS",
    Button::View => "View",
    Button::Menu => "Menu",
    Button::Up => "D-pad up",
    Button::Down => "D-pad down",
    Button::Left => "D-pad left",
    Button::Right => "D-pad right",
    Button::Nothing => "None",
});

const TRIGGER_PRESS: f32 = 30.0 / 255.0;

impl Button {
    pub const PHYSICAL: [Self; 16] = [
        Self::A,
        Self::B,
        Self::X,
        Self::Y,
        Self::Lb,
        Self::Rb,
        Self::Lt,
        Self::Rt,
        Self::Ls,
        Self::Rs,
        Self::View,
        Self::Menu,
        Self::Up,
        Self::Down,
        Self::Left,
        Self::Right,
    ];

    fn of(index: u8) -> Self {
        Self::PHYSICAL.get(usize::from(index)).copied().unwrap_or(Self::Nothing)
    }

    fn bit(self) -> u32 {
        match self {
            Self::A => host::A,
            Self::B => host::B,
            Self::X => host::X,
            Self::Y => host::Y,
            Self::Lb => host::LEFT_SHOULDER,
            Self::Rb => host::RIGHT_SHOULDER,
            Self::Ls => host::LEFT_STICK,
            Self::Rs => host::RIGHT_STICK,
            Self::View => host::VIEW,
            Self::Menu => host::MENU,
            Self::Up => host::UP,
            Self::Down => host::DOWN,
            Self::Left => host::LEFT,
            Self::Right => host::RIGHT,
            Self::Lt | Self::Rt | Self::Nothing => 0,
        }
    }

    fn level(self, state: &ControllerState) -> f32 {
        match self {
            Self::Lt => state.left_trigger,
            Self::Rt => state.right_trigger,
            button if state.buttons & button.bit() != 0 => 1.0,
            _ => 0.0,
        }
    }

    pub fn control(self) -> Option<PadControl> {
        Some(match self {
            Self::A => PadControl::A,
            Self::B => PadControl::B,
            Self::X => PadControl::X,
            Self::Y => PadControl::Y,
            Self::Lb => PadControl::LeftShoulder,
            Self::Rb => PadControl::RightShoulder,
            Self::Lt => PadControl::LeftTrigger,
            Self::Rt => PadControl::RightTrigger,
            Self::Ls => PadControl::LeftStick,
            Self::Rs => PadControl::RightStick,
            Self::View => PadControl::View,
            Self::Menu => PadControl::Menu,
            Self::Up => PadControl::Up,
            Self::Down => PadControl::Down,
            Self::Left => PadControl::Left,
            Self::Right => PadControl::Right,
            Self::Nothing => return None,
        })
    }

    pub fn of_control(control: PadControl) -> Option<Self> {
        Self::PHYSICAL.into_iter().find(|button| button.control() == Some(control))
    }
}

static SENDS: [AtomicU8; 16] = {
    let mut sends = [const { AtomicU8::new(0) }; 16];
    let mut at = 0;
    while at < sends.len() {
        sends[at] = AtomicU8::new(at as u8);
        at += 1;
    }
    sends
};

pub fn set(from: Button, to: Button) {
    if let Some(slot) = SENDS.get(from as usize)
        && slot.swap(to as u8, Ordering::Relaxed) != to as u8
    {
        tracing::info!(target: "pad_layout", ?from, ?to, "controller buttons: a button was rebound");
    }
}

pub fn sends(from: Button) -> Button {
    SENDS.get(from as usize).map_or(Button::Nothing, |slot| Button::of(slot.load(Ordering::Relaxed)))
}

pub fn pressed_by(to: Button) -> Option<Button> {
    if sends(to) == to {
        return Some(to);
    }
    Button::PHYSICAL.into_iter().find(|&from| sends(from) == to)
}

pub fn remap(state: ControllerState) -> ControllerState {
    let physical = Button::PHYSICAL.iter().fold(0, |bits, button| bits | button.bit());
    let start = ControllerState { buttons: state.buttons & !physical, left_trigger: 0.0, right_trigger: 0.0, ..state };
    Button::PHYSICAL.into_iter().fold(start, |mut out, from| {
        let level = from.level(&state);
        match sends(from) {
            Button::Lt => out.left_trigger = out.left_trigger.max(level),
            Button::Rt => out.right_trigger = out.right_trigger.max(level),
            to if level >= TRIGGER_PRESS => out.buttons |= to.bit(),
            _ => {}
        }
        out
    })
}

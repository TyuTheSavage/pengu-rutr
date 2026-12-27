
pub mod audio;
pub mod icons;
pub mod pad;
pub mod report;
pub mod steam;
pub mod steam_virtual;

mod evdev;
mod hid;
mod sdl_map;
pub use evdev::Controllers;

/// A normalized host snapshot, independent of the title's ABI. Y is up-positive.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ControllerState {
    pub buttons: u32,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub left_x: f32,
    pub left_y: f32,
    pub right_x: f32,
    pub right_y: f32,
    /// Buttons the title never sees (`GUIDE`, `TOUCHPAD`, `CREATE`), for mods.
    pub extras: u32,
}

static SWITCH_LABELS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_switch_labels(on: bool) {
    SWITCH_LABELS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn switch_labels() -> bool {
    SWITCH_LABELS.load(std::sync::atomic::Ordering::Relaxed)
}

// Extra buttons, as `PENGVIN_PAD_EXTRA_*`.
/// Guide, PS or Home.
pub const GUIDE: u32 = 1 << 0;
/// The touchpad's click.
pub const TOUCHPAD: u32 = 1 << 1;
/// The pad's own Back, View, Create or Share button, before the touchpad is made View.
pub const CREATE: u32 = 1 << 2;

// Face buttons are positions: A bottom, B right, X left, Y top.
pub const MENU: u32 = 0x1;
pub const VIEW: u32 = 0x2;
pub const A: u32 = 0x4;
pub const B: u32 = 0x8;
pub const X: u32 = 0x10;
pub const Y: u32 = 0x20;
pub const UP: u32 = 0x40;
pub const DOWN: u32 = 0x80;
pub const LEFT: u32 = 0x100;
pub const RIGHT: u32 = 0x200;
pub const LEFT_SHOULDER: u32 = 0x400;
pub const RIGHT_SHOULDER: u32 = 0x800;
pub const LEFT_STICK: u32 = 0x1000;
pub const RIGHT_STICK: u32 = 0x2000;

//! State is polled (`EVIOCGKEY`, `EVIOCGABS`; from the pad's events while a rumble upload holds the pad), so a
//! press shorter than one poll is missed, as with XInput.
//! Face buttons depend on the bound driver: xpad and xone report X as `BTN_X`, hid-playstation reports Square as `BTN_WEST`.
//! The drivers that name them by position are listed, as are Nintendo's uinput pads and Sony's pads on any driver;
//! every other pad is read as xpad reports it.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::input::pad::{
    self, ABS_BYTES, AbsInfo, Found, Kind, Pad as LinuxPad,
};
use crate::input::icons;
use crate::input::{steam, steam_virtual};

use super::sdl_map;
use super::hid::{Generic, Sony, generic, normalise, pedal};
use super::{
    A, B, CREATE, DOWN, GUIDE, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, ControllerState, RIGHT,
    RIGHT_SHOULDER, RIGHT_STICK, TOUCHPAD, UP, VIEW, X, Y,
};

const EV_KEY: u16 = 0x01;
const EV_ABS: u16 = 0x03;

const BTN_JOYSTICK: u16 = 0x120;
const BTN_THUMB2: u16 = 0x122;
const BTN_GAMEPAD: u16 = 0x130;
const BTN_SOUTH: u16 = 0x130;
const BTN_EAST: u16 = 0x131;
const BTN_C: u16 = 0x132;
const BTN_NORTH: u16 = 0x133;
const BTN_WEST: u16 = 0x134;
const BTN_Z: u16 = 0x135;
const BTN_TL: u16 = 0x136;
const BTN_TR: u16 = 0x137;
const BTN_TL2: u16 = 0x138;
const BTN_TR2: u16 = 0x139;
const BTN_SELECT: u16 = 0x13a;
const BTN_START: u16 = 0x13b;
const BTN_MODE: u16 = 0x13c;
const BTN_THUMBL: u16 = 0x13d;
const BTN_THUMBR: u16 = 0x13e;
const BTN_DPAD_UP: u16 = 0x220;
const BTN_DPAD_DOWN: u16 = 0x221;
const BTN_DPAD_LEFT: u16 = 0x222;
const BTN_DPAD_RIGHT: u16 = 0x223;
const KEY_UP: u16 = 103;
const KEY_LEFT: u16 = 105;
const KEY_RIGHT: u16 = 106;
const KEY_DOWN: u16 = 108;
const KEY_BACK: u16 = 158;
const KEY_HOMEPAGE: u16 = 172;
const KEY_NEXT: u16 = 0x197;
const KEY_PREVIOUS: u16 = 0x19c;

const ABS_X: u16 = 0x00;
const ABS_Y: u16 = 0x01;
const ABS_Z: u16 = 0x02;
const ABS_RX: u16 = 0x03;
const ABS_RY: u16 = 0x04;
const ABS_RZ: u16 = 0x05;
const ABS_GAS: u16 = 0x09;
const ABS_BRAKE: u16 = 0x0a;
const ABS_HAT0X: u16 = 0x10;
const ABS_HAT0Y: u16 = 0x11;
const ABS_HAT1X: u16 = 0x12;
const ABS_HAT1Y: u16 = 0x13;
const ABS_HAT2X: u16 = 0x14;
const ABS_HAT2Y: u16 = 0x15;

const RESCAN: Duration = Duration::from_secs(1);

fn bit(bits: &[u8], n: u16) -> bool {
    bits.get(usize::from(n / 8))
        .is_some_and(|b| b & (1 << (n % 8)) != 0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    /// Gamepad codes, X and Y as the Xbox drivers report them: X is `BTN_X` (`BTN_NORTH`), Y is `BTN_Y` (`BTN_WEST`).
    Xbox,
    /// Gamepad codes by position, as the kernel's `gamepad.rst` has them: the left face button is `BTN_WEST`, the top
    /// one `BTN_NORTH`.
    Gamepad,
    /// Gamepad codes in HID button order with no gaps, as DirectInput numbers an Xbox pad's buttons (A, B, X, Y, LB,
    /// RB, Back, Start, L3, R3 from `BTN_SOUTH` on): Xbox-style Bluetooth pads on hid-generic whose report has no
    /// unused buttons. Their X comes as `BTN_C`, Y as `BTN_NORTH`, LB as `BTN_WEST` and Back as `BTN_TL`.
    Gapless,
    /// hid-wiimote's Classic Controller, and the pads that plug into a Wii Remote as one (GameCube-style fight pads).
    /// The driver names the face buttons by their letters, as a SNES pad has them: a (right) is `BTN_A` (`BTN_SOUTH`),
    /// b (bottom) `BTN_B` (`BTN_EAST`), x (top) `BTN_X` (`BTN_NORTH`), y (left) `BTN_Y` (`BTN_WEST`); they are read
    /// by place, as on [`Layout::Gamepad`]. The sticks are on Hat1 and Hat2 (-30..30, up positive), the D-pad is
    /// `KEY_UP` .. `KEY_RIGHT`, + and − are `KEY_NEXT` and `KEY_PREVIOUS`. The pad has no stick clicks: Home is L3.
    Classic,
    Keychron,
    Joystick,
}

/// Drivers whose pads have the left face button on `BTN_WEST` and the top one on `BTN_NORTH`, where `gamepad.rst` puts
/// them: hid-playstation and hid-sony (Square and Triangle), and Nintendo's pads on hid-nintendo and hid-wiimote (Y and
/// X: the Switch pads, the Wii U Pro Controller and the Classic Controller).
const POSITIONAL_DRIVERS: [&str; 4] = ["playstation", "sony", "nintendo", "wiimote"];

/// Nintendo's vendor id. A uinput pad (no driver) with it relays hid-nintendo's codes, as joycond's combined Joy-Cons
/// and its virtual Pro Controller (both 057E:2008) do.
const NINTENDO: u16 = 0x057E;

/// Every pad but those on [`POSITIONAL_DRIVERS`], Nintendo's uinput pads and Sony's pads takes the Xbox layout. The
/// title's prompts are an Xbox pad's, a pad that speaks XInput binds xpad, and other drivers and virtual pads follow
/// xpad's naming: xone, hid-microsoft over Bluetooth (045E:0B13: A, B, X, Y are 0x130, 0x131, 0x133, 0x134), hid-steam
/// (the Steam Controllers and the Steam Deck's controls: the kernel's button tables give X `BTN_X` on every model), and
/// Steam Input's virtual pad.
///
/// A pad [`Sony::of`] knows takes the positional layout whatever its driver (a uinput bridge, hid-generic), as it
/// takes the PlayStation prompts.
/// Pads that number their buttons straight through (A, B, X, Y, LB, RB, View, Menu, L3, R3, Guide from BTN_SOUTH)
/// although their buttons reach BTN_THUMBL: (vendor, product, version). The Xbox One S controller over Bluetooth on
/// its first firmware (045E:02E0, version 0x0903) is one; SDL's mapping for that firmware is the same order
/// (`a:b0,b:b1,x:b2,y:b3,leftshoulder:b4,rightshoulder:b5,back:b6,start:b7,leftstick:b8,rightstick:b9,guide:b10`).
const GAPLESS_PADS: [(u16, u16, u16); 1] = [(0x045E, 0x02E0, 0x0903)];

/// Drivers that pass a pad's HID buttons and axes through as hid-generic numbers them, so the community database's
/// mappings read them as SDL does. hid-pl ("pantherlord") only adds force feedback to the PantherLord / GreenAsia
/// PlayStation adapters (0810:0001 "Twin USB Joystick", 0810:0002, 0E8F:0003), which the kernel binds to it for
/// rumble, and which SDL's database maps.
fn hid_numbered(driver: &str) -> bool {
    matches!(driver, "hid-generic" | "pantherlord")
}

fn layout(keys: &[u8], driver: &str, vendor: u16, product: u16, version: u16) -> Option<Layout> {
    if bit(keys, BTN_GAMEPAD) {
        let positional = POSITIONAL_DRIVERS.contains(&driver)
            || (driver.is_empty() && vendor == NINTENDO)
            || Sony::of(vendor, product).is_some();
        // An Xbox pad's report over Bluetooth leaves buttons 3 and 6 unused (BTN_C, BTN_Z) and puts L3 / R3 on its
        // 14th and 15th (BTN_THUMBL, BTN_THUMBR); a gapless one declares BTN_C and ends before BTN_THUMBL.
        let gapless = (bit(keys, BTN_C) && !bit(keys, BTN_THUMBL)) || GAPLESS_PADS.contains(&(vendor, product, version));
        // The Wii Remote itself names + `KEY_NEXT` too, but has no axes and is never seated.
        let classic = driver == "wiimote" && bit(keys, KEY_NEXT);
        Some(if classic {
            Layout::Classic
        } else if positional {
            Layout::Gamepad
        } else if gapless {
            Layout::Gapless
        } else {
            Layout::Xbox
        })
    } else if bit(keys, BTN_JOYSTICK) && vendor == pad::KEYCHRON {
        Some(Layout::Keychron)
    } else if bit(keys, BTN_JOYSTICK) {
        Some(Layout::Joystick)
    } else {
        None
    }
}

fn steam_state(report: steam::Report) -> ControllerState {
    let [left_x, left_y, right_x, right_y] =
        report.sticks.map(|v| (f32::from(v) / 32767.0).max(-1.0));
    let [left_trigger, right_trigger] = report.triggers.map(|v| f32::from(v.max(0)) / 32767.0);
    let buttons = [
        (0, A),
        (1, B),
        (2, X),
        (3, Y),
        (5, RIGHT_STICK),
        (6, MENU),
        (9, RIGHT_SHOULDER),
        (10, DOWN),
        (11, RIGHT),
        (12, LEFT),
        (13, UP),
        (14, VIEW),
        (15, LEFT_STICK),
        (19, LEFT_SHOULDER),
    ]
    .into_iter()
    .filter(|(bit, _)| report.buttons & (1 << bit) != 0)
    .fold(0, |all, (_, button)| all | button);
    ControllerState {
        buttons,
        left_trigger,
        right_trigger,
        left_x,
        left_y,
        right_x,
        right_y,
        extras: if buttons & VIEW != 0 { CREATE } else { 0 },
    }
}

struct Snapshot<'a> {
    keys: &'a [u8],
    abs: &'a dyn Fn(u16) -> Option<AbsInfo>,
}

impl Snapshot<'_> {
    fn held(&self, code: u16) -> bool {
        bit(self.keys, code)
    }

    fn axis(&self, code: u16) -> Option<f32> {
        (self.abs)(code).map(|a| normalise(a.value.into(), a.minimum.into(), a.maximum.into()))
    }

    fn pedal(&self, code: u16) -> Option<f32> {
        (self.abs)(code).map(|a| pedal(a.value.into(), a.minimum.into(), a.maximum.into()))
    }

    /// Whether the axis's range starts at 0, as an analog trigger's does in `gamepad.rst`.
    fn starts_at_zero(&self, code: u16) -> bool {
        (self.abs)(code).is_some_and(|a| a.minimum == 0 && a.maximum > 0)
    }

    fn hat(&self) -> (i32, i32) {
        let dir = |code| (self.abs)(code).map_or(0, |a| a.value.signum());
        (dir(ABS_HAT0X), dir(ABS_HAT0Y))
    }
}

fn read(layout: Layout, rx_ry_triggers: bool, s: &Snapshot) -> ControllerState {
    if layout == Layout::Joystick {
        return joystick(s, rx_ry_triggers);
    }
    if layout == Layout::Keychron {
        return keychron(s);
    }
    let (x_code, y_code) = match layout {
        Layout::Xbox => (BTN_NORTH, BTN_WEST),
        _ => (BTN_WEST, BTN_NORTH),
    };
    let (a_code, b_code) = match layout {
        Layout::Classic => (BTN_EAST, BTN_SOUTH),
        _ => (BTN_SOUTH, BTN_EAST),
    };
    let (hx, hy) = s.hat();
    let named = [
        (a_code, A),
        (b_code, B),
        (x_code, X),
        (y_code, Y),
        (BTN_TL, LEFT_SHOULDER),
        (BTN_TR, RIGHT_SHOULDER),
        (BTN_SELECT, VIEW),
        (BTN_START, MENU),
        (BTN_THUMBL, LEFT_STICK),
        (BTN_THUMBR, RIGHT_STICK),
        (BTN_DPAD_UP, UP),
        (BTN_DPAD_DOWN, DOWN),
        (BTN_DPAD_LEFT, LEFT),
        (BTN_DPAD_RIGHT, RIGHT),
    ];
    let gapless = [
        (BTN_SOUTH, A),
        (BTN_EAST, B),
        (BTN_C, X),
        (BTN_NORTH, Y),
        (BTN_WEST, LEFT_SHOULDER),
        (BTN_Z, RIGHT_SHOULDER),
        (BTN_TL, VIEW),
        (BTN_TR, MENU),
        (BTN_TL2, LEFT_STICK),
        (BTN_TR2, RIGHT_STICK),
        (BTN_DPAD_UP, UP),
        (BTN_DPAD_DOWN, DOWN),
        (BTN_DPAD_LEFT, LEFT),
        (BTN_DPAD_RIGHT, RIGHT),
    ];
    let classic = [
        (KEY_PREVIOUS, VIEW),
        (KEY_NEXT, MENU),
        (KEY_UP, UP),
        (KEY_DOWN, DOWN),
        (KEY_LEFT, LEFT),
        (KEY_RIGHT, RIGHT),
        (BTN_MODE, LEFT_STICK),
    ];
    let table: &[(u16, u32)] = if layout == Layout::Gapless { &gapless } else { &named };
    let consumer = layout == Layout::Xbox;
    let keys: &[(u16, u32)] = match layout {
        Layout::Classic => &classic,
        Layout::Xbox => &[(KEY_BACK, VIEW)],
        _ => &[],
    };
    // The Classic Controller's Home is its left stick click for the title, so it is no Guide.
    let guide = layout != Layout::Classic && s.held(BTN_MODE) || consumer && s.held(KEY_HOMEPAGE);
    let back = if layout == Layout::Gapless { BTN_TL } else { BTN_SELECT };
    let create = s.held(back) || (layout == Layout::Classic && s.held(KEY_PREVIOUS)) || (consumer && s.held(KEY_BACK));
    let extras = if guide { GUIDE } else { 0 } | if create { CREATE } else { 0 };
    let buttons = table
        .iter()
        .chain(keys)
        .filter(|(code, _)| s.held(*code))
        .fold(0, |all, (_, b)| all | b)
        | match hx {
            -1 => LEFT,
            1 => RIGHT,
            _ => 0,
        }
        | match hy {
            -1 => UP,
            1 => DOWN,
            _ => 0,
        };
    let (right, triggers) = gamepad_axes(s);
    // evdev's Y axes are down positive; the Classic Controller's are up positive.
    let ((left, right), up) = if layout == Layout::Classic {
        (((ABS_HAT1X, ABS_HAT1Y), (ABS_HAT2X, ABS_HAT2Y)), 1.0)
    } else {
        (((ABS_X, ABS_Y), right), -1.0)
    };
    // The analog trigger where there is one (hid-playstation also sets
    // BTN_TL2 / BTN_TR2 with it); the button only on pads without it.
    let trigger = |axis, button| {
        s.pedal(axis)
            .unwrap_or(if s.held(button) { 1.0 } else { 0.0 })
    };
    ControllerState {
        buttons,
        left_trigger: trigger(triggers.0, BTN_TL2),
        right_trigger: trigger(triggers.1, BTN_TR2),
        left_x: s.axis(left.0).unwrap_or(0.0),
        left_y: up * s.axis(left.1).unwrap_or(0.0),
        right_x: s.axis(right.0).unwrap_or(0.0),
        right_y: up * s.axis(right.1).unwrap_or(0.0),
        extras,
    }
}

/// Right-stick and trigger evdev axes for non-joystick layouts: Rx/Ry is the right stick
/// (xpad, xone, hid-playstation, hid-steam); a HID pad without Rx has it on Z/Rz with
/// Brake/Gas triggers (Xbox over Bluetooth); without Z, triggers are Hat2Y/Hat2X if they
/// start at 0 (hid-steam), while a signed Hat2 (the Classic Controller's right stick) leaves
/// triggers to BTN_TL2/BTN_TR2 (its ZL and ZR).
fn gamepad_axes(s: &Snapshot) -> ((u16, u16), (u16, u16)) {
    if s.axis(ABS_RX).is_none() && s.axis(ABS_RZ).is_some() {
        ((ABS_Z, ABS_RZ), (ABS_BRAKE, ABS_GAS))
    } else if s.axis(ABS_Z).is_none() && s.starts_at_zero(ABS_HAT2Y) && s.starts_at_zero(ABS_HAT2X) {
        ((ABS_RX, ABS_RY), (ABS_HAT2Y, ABS_HAT2X))
    } else {
        ((ABS_RX, ABS_RY), (ABS_Z, ABS_RZ))
    }
}

const KEYCHRON_BUTTONS: [u32; 14] =
    [A, B, X, Y, LEFT_SHOULDER, RIGHT_SHOULDER, VIEW, MENU, LEFT_STICK, RIGHT_STICK, UP, DOWN, LEFT, RIGHT];
const KEYCHRON_GUIDE: u16 = 14;

fn keychron(s: &Snapshot) -> ControllerState {
    let held = |n: u16| s.held(BTN_JOYSTICK + n);
    let axis = |code| s.axis(code).unwrap_or(0.0);
    let buttons = (0u16..).zip(KEYCHRON_BUTTONS).filter(|&(n, _)| held(n)).fold(0, |all, (_, button)| all | button);
    ControllerState {
        buttons,
        left_trigger: (-axis(ABS_Z)).max(0.0),
        right_trigger: axis(ABS_Z).max(0.0),
        left_x: axis(ABS_X),
        left_y: -axis(ABS_Y),
        right_x: axis(ABS_RX),
        right_y: -axis(ABS_RY),
        extras: if buttons & VIEW != 0 { CREATE } else { 0 } | if held(KEYCHRON_GUIDE) { GUIDE } else { 0 },
    }
}

/// `BTN_JOYSTICK` + n is HID button n + 1 (hid-input's numbering).
const JOYSTICK_BUTTONS: u16 = 16;

fn joystick(s: &Snapshot, rx_ry_triggers: bool) -> ControllerState {
    let hat = match s.hat() {
        (0, -1) => Some(0),
        (1, -1) => Some(1),
        (1, 0) => Some(2),
        (1, 1) => Some(3),
        (0, 1) => Some(4),
        (-1, 1) => Some(5),
        (-1, 0) => Some(6),
        (-1, -1) => Some(7),
        _ => None,
    };
    let g = Generic {
        axes: [ABS_X, ABS_Y, ABS_Z, ABS_RX, ABS_RY, ABS_RZ].map(|code| s.axis(code)),
        hat,
        pedals: [s.pedal(ABS_BRAKE), s.pedal(ABS_GAS)],
        buttons: (0..JOYSTICK_BUTTONS)
            .filter(|n| s.held(BTN_JOYSTICK + n))
            .map(|n| n + 1)
            .collect(),
        rx_ry_triggers,
    };
    generic(&g)
}

/// How far from centre a stick axis may rest: a pad's stick drifts a little, a pedal or throttle rests at an end.
const RESTING_MOST: f32 = 0.75;
const LET_GO: f32 = 0.25;

fn uninitialised_sticks(axes: impl Iterator<Item = u16>, s: &Snapshot) -> Option<u16> {
    let mut first = None;
    let mut pair = false;
    for code in axes {
        let Some(axis) = (s.abs)(code) else { continue };
        if axis.minimum != 0 || axis.maximum <= 0 || axis.value != 0 {
            return None;
        }
        pair |= *first.get_or_insert(code) != code;
    }
    first.filter(|_| pair)
}

fn resting_stick(
    layout: Layout,
    sdl: Option<(&sdl_map::Mapping, &sdl_map::Numbering)>,
    s: &Snapshot,
    most: f32,
) -> Option<u16> {
    if let Some((mapping, numbering)) = sdl {
        return uninitialised_sticks(sdl_map::stick_axes(mapping, numbering), s);
    }
    if layout != Layout::Joystick {
        let (rx, ry) = gamepad_axes(s).0;
        return uninitialised_sticks([ABS_X, ABS_Y, rx, ry].into_iter(), s);
    }
    let right = if s.axis(ABS_Z).is_some() && s.axis(ABS_RZ).is_some() {
        [ABS_Z, ABS_RZ]
    } else {
        [ABS_RX, ABS_RY]
    };
    [ABS_X, ABS_Y, right[0], right[1]]
        .into_iter()
        .find(|&code| s.axis(code).is_some_and(|v| v.abs() >= most))
}

/// Why a device that has pad buttons is not seated.
enum NotSeated {
    Unreadable,
    Io(std::io::Error),
    /// A device with this stick axis resting at an end.
    Resting(Option<u16>),
}

impl NotSeated {
    fn unreadable(error: std::io::Error) -> NotSeated {
        NotSeated::Io(error)
    }
}

enum Activity {
    Unread,
    Rest(ControllerState),
    Used,
}

impl Activity {
    fn observe(&mut self, before: u32, state: ControllerState, create: bool) {
        let axes = |s: ControllerState| [s.left_x, s.left_y, s.right_x, s.right_y, s.left_trigger, s.right_trigger];
        match *self {
            Self::Unread => *self = Self::Rest(state),
            Self::Rest(rest) if create || state.buttons & !before != 0
                || axes(state).into_iter().zip(axes(rest)).any(|(at, start)| (at - start).abs() > 0.3) =>
            {
                *self = Self::Used;
            }
            _ => {}
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum StickRange {
    #[default]
    Unknown,
    Settling { sticks: [f32; 4], since: Instant },
    Full,
    Half([f32; 4]),
}

const HALF_REST: std::ops::RangeInclusive<f32> = 0.35..=0.65;
const STEADY: f32 = 0.02;
const SETTLED_AFTER: Duration = Duration::from_millis(250);

impl StickRange {
    fn observe(&mut self, sticks: [f32; 4], now: Instant) -> bool {
        let since = match *self {
            Self::Full | Self::Half(_) => return false,
            _ if sticks == [0.0; 4] => return false,
            Self::Settling { sticks: from, since } if sticks.iter().zip(from).all(|(at, from)| (at - from).abs() <= STEADY) => since,
            _ => {
                *self = Self::Settling { sticks, since: now };
                return false;
            }
        };
        if now.duration_since(since) < SETTLED_AFTER {
            return false;
        }
        if sticks.iter().all(|v| HALF_REST.contains(&v.abs())) {
            tracing::info!(?sticks, "evdev pad's sticks rest halfway: read from there");
            *self = Self::Half(sticks);
            return true;
        }
        if sticks.iter().all(|v| v.abs() < *HALF_REST.start()) {
            *self = Self::Full;
        }
        false
    }

    fn apply(self, sticks: [f32; 4]) -> [f32; 4] {
        let Self::Half(rest) = self else { return sticks };
        std::array::from_fn(|i| {
            let (moved, rest) = (sticks[i] - rest[i], rest[i]);
            let reach = if moved * rest < 0.0 { rest.abs() } else { 1.0 - rest.abs() };
            (moved / reach).clamp(-1.0, 1.0)
        })
    }
}

struct LeftOut {
    pad: LinuxPad,
    centred: bool,
}

struct Pad {
    id: u64,
    activity: Activity,
    stick_range: StickRange,
    pad: LinuxPad,
    layout: Layout,
    abs: [u8; ABS_BYTES],
    rx_ry_triggers: bool,
    /// The family of button pictures the pad's ids (or, behind Steam Input, Steam's word) name.
    prompts: icons::Family,
    /// An SDL mapping for the pad, with its buttons and axes in SDL's numbering: read through it, not `layout`.
    sdl: Option<(&'static sdl_map::Mapping, sdl_map::Numbering)>,
    last: ControllerState,
    create_down: bool,
    create_pressed: bool,
    latched: Option<u16>,
    read_failure: Option<std::io::ErrorKind>,
    taken: bool,
}

impl Pad {
    fn open(found: Found, id: u64, out: &mut Vec<LeftOut>) -> Result<Pad, NotSeated> {
        let held = out.iter().position(|o| o.pad.found.same_device(&found)).map(|at| out.swap_remove(at));
        let (mut pad, centred) = match held {
            Some(held) => (held.pad, Some(held.centred)),
            None => (LinuxPad::open_input(found).map_err(NotSeated::unreadable)?, None),
        };
        let events = pad.event_bits().map_err(NotSeated::unreadable)?;
        if !bit(&events, EV_KEY) || !bit(&events, EV_ABS) {
            return Err(NotSeated::Unreadable);
        }
        let keys = pad.key_bits().map_err(NotSeated::unreadable)?;
        let layout = layout(&keys, &pad.found.driver, pad.found.vendor, pad.found.product, pad.found.version)
            .ok_or(NotSeated::Unreadable)?;
        let abs = pad.abs_bits().map_err(NotSeated::unreadable)?;
        pad.refresh().map_err(NotSeated::unreadable)?;
        let read_abs = |code: u16| bit(&abs, code).then(|| pad.abs(code)).flatten();
        let sony_driver = Sony::of(pad.found.vendor, pad.found.product).is_some();
        // PlayStation prompts for Sony's pads and for the pads SDL's controller list labels as PlayStation ones
        // (third-party PS3 / PS4 / PS5 pads, and PS4-style pads on the Xbox 360 protocol).
        let sony = sony_driver || sdl_map::playstation(pad.found.vendor, pad.found.product);
        // Nintendo prompts for Switch-labelled pads: hid-nintendo's, Nintendo's, and those SDL's list types so.
        let nintendo =
            !sony && (matches!(pad.found.driver.as_str(), "nintendo" | "hid-nintendo") || sdl_map::nintendo(pad.found.vendor, pad.found.product));
        // Steam Input's virtual pad stands for the controller Steam says is behind it.
        let behind_steam = steam_virtual::is_virtual(pad.found.vendor, pad.found.product)
            .then(|| steam_virtual::family(&pad.found.name))
            .flatten();
        let prompts = behind_steam.unwrap_or(match pad.found.kind {
            _ if sony => icons::Family::PlayStation,
            _ if nintendo => icons::Family::Nintendo,
            Kind::SteamController2015 | Kind::SteamController2026 => icons::Family::Steam,
            _ if pad.found.vendor == steam_virtual::VENDOR && pad.found.product == 0x1205 => {
                icons::Family::Steam
            }
            _ => icons::Family::Xbox,
        });
        // `SDL_GAMECONTROLLERCONFIG` maps any pad. The community database maps a pad only on a driver that leaves
        // its buttons as HID button numbers with no names: a pad a driver names keeps the layout above.
        let database = hid_numbered(&pad.found.driver) && !sony_driver;
        let guid = sdl_map::guid(pad.found.bus, pad.found.vendor, pad.found.product, pad.found.version);
        let sdl_entry = sdl_map::lookup(guid, database).and_then(|(mapping, source)| {
            let numbering = sdl_map::numbering(|c| bit(&keys, c), read_abs);
            if source == sdl_map::Source::Database && !sdl_map::axes_consistent(mapping, &numbering, read_abs) {
                tracing::info!(
                    path = %pad.found.event.display(),
                    name = %mapping.name,
                    "ignoring SDL database mapping whose paired stick/trigger axes disagree with device ranges"
                );
                return None;
            }
            Some((mapping, source, numbering))
        });
        // Steam Controller 2015's right trackpad (ABS_RX/ABS_RY) holds its last touch point and is ignored in
        // `state()` while untouched, so it does not count as a resting stick here.
        let sc2015_right_pad =
            pad.found.driver == "hid-steam" && pad.found.kind == Kind::SteamController2015;
        let rest_abs = |code: u16| {
            if sc2015_right_pad && matches!(code, ABS_RX | ABS_RY) {
                return None;
            }
            read_abs(code)
        };
        let rest_snapshot = Snapshot { keys: &keys, abs: &rest_abs };
        let most = if centred.is_some() { LET_GO } else { RESTING_MOST };
        let resting = resting_stick(layout, sdl_entry.as_ref().map(|(m, _, n)| (*m, n)), &rest_snapshot, most);
        let joystick = layout == Layout::Joystick && sdl_entry.is_none();
        if resting.is_some() || (joystick && centred == Some(false)) {
            out.push(LeftOut { pad, centred: resting.is_none() });
            return Err(NotSeated::Resting(resting));
        }
        let rx_ry_triggers = if layout == Layout::Joystick {
            let snapshot = Snapshot { keys: &keys, abs: &read_abs };
            [ABS_RX, ABS_RY]
                .into_iter()
                .all(|code| snapshot.axis(code).is_some_and(|v| v <= -0.75))
        } else {
            false
        };
        let sdl = sdl_entry.map(|(mapping, source, numbering)| {
            tracing::info!(
                path = %pad.found.event.display(),
                name = %mapping.name,
                ?source,
                "evdev pad read through an SDL mapping"
            );
            (mapping, numbering)
        });
        tracing::info!(
            path = %pad.found.event.display(),
            driver = %pad.found.driver,
            ?layout,
            vendor = format_args!("{:04x}", pad.found.vendor),
            product = format_args!("{:04x}", pad.found.product),
            version = format_args!("{:04x}", pad.found.version),
            ?prompts,
            behind_steam_input = behind_steam.is_some(),
            can_rumble = pad.can_rumble(),
            touchpad = ?pad.found.touchpad.as_ref().map(|t| t.display().to_string()),
            rx_ry_triggers,
            "evdev pad connected"
        );
        if let Some(node) = pad.found.touchpad.as_ref().filter(|_| !pad.has_touchpad()) {
            tracing::warn!(
                node = %node.display(),
                "evdev: neither the pad's touchpad node nor its hidraw node can be read, so only Create opens the map"
            );
        }
        if let Some(node) = pad
            .found
            .hidraw
            .as_ref()
            .filter(|_| pad.found.kind.has_hid_rumble() && !pad.can_rumble())
        {
            tracing::warn!(
                node = %node.display(),
                "evdev: the pad's hidraw node cannot be written, so rumble is unavailable"
            );
        }
        Ok(Pad {
            id,
            activity: Activity::Unread,
            stick_range: StickRange::default(),
            pad,
            layout,
            abs,
            rx_ry_triggers,
            prompts,
            sdl,
            last: ControllerState::default(),
            create_down: false,
            create_pressed: false,
            latched: None,
            read_failure: None,
            taken: false,
        })
    }

    fn path(&self) -> &Path {
        &self.pad.found.event
    }

    /// The pad's state now; `None` once the device is gone (`ENODEV`). Any other failure keeps the last state, so the title sees no disconnect.
    fn let_go_of_latched(&mut self, keys: &mut [u8]) {
        if self.layout != Layout::Joystick || self.sdl.is_some() {
            return;
        }
        let codes = || (0..JOYSTICK_BUTTONS).map(|n| (n, BTN_JOYSTICK + n));
        let down = codes().filter(|&(_, code)| bit(keys, code)).fold(0u16, |all, (n, _)| all | 1 << n);
        let latched = self.latched.map_or(down, |latched| latched & down);
        self.latched = Some(latched);
        for (_, code) in codes().filter(|&(n, _)| latched & 1 << n != 0) {
            keys[usize::from(code / 8)] &= !(1 << (code % 8));
        }
    }

    fn state(&mut self) -> Option<ControllerState> {
        self.create_pressed = false;
        if let Err(err) = self.pad.refresh() {
            let gone = err.raw_os_error() == Some(libc::ENODEV);
            if !gone && self.read_failure != Some(err.kind()) {
                tracing::warn!(path = %self.path().display(), %err, "evdev pad could not be read");
            }
            self.read_failure = Some(err.kind());
            return (!gone).then_some(self.last);
        }
        self.read_failure = None;
        if self.pad.taken() != self.taken {
            self.taken = !self.taken;
            self.activity = Activity::Unread;
            self.latched = None;
            tracing::info!(path = %self.path().display(), taken = self.taken, "evdev pad held by another program");
        }
        if self.taken {
            self.last = ControllerState::default();
            self.create_down = false;
            return Some(self.last);
        }
        let mut keys = *self.pad.keys();
        self.let_go_of_latched(&mut keys);
        let steam = self.pad.found.driver == "hid-steam";
        let right_pad_up = steam
            && self.pad.found.kind == Kind::SteamController2015
            && !bit(&keys, BTN_THUMB2)
            && !bit(&keys, BTN_THUMBR);
        let abs = |code: u16| {
            if !bit(&self.abs, code)
                || (steam && matches!(code, ABS_HAT0X | ABS_HAT0Y))
                || (right_pad_up && matches!(code, ABS_RX | ABS_RY))
            {
                return None;
            }
            self.pad.abs(code)
        };
        let snapshot = Snapshot {
            keys: &keys,
            abs: &abs,
        };
        let before = self.last.buttons;
        self.last = match &self.sdl {
            Some((mapping, numbering)) => {
                sdl_map::apply(mapping, numbering, |c| snapshot.held(c), |c| snapshot.axis(c))
            }
            None => read(self.layout, self.rx_ry_triggers, &snapshot),
        };
        if self.pad.found.driver == "nintendo" {
            let sticks = [self.last.left_x, self.last.left_y, self.last.right_x, self.last.right_y];
            if self.stick_range.observe(sticks, Instant::now()) {
                self.activity = Activity::Unread;
            }
            [self.last.left_x, self.last.left_y, self.last.right_x, self.last.right_y] = self.stick_range.apply(sticks);
        }
        let touchpad = self.pad.has_touchpad().then(|| self.pad.touchpad_state());
        let (buttons, extras, pressed) =
            create_and_touchpad((self.last.buttons, self.last.extras), &mut self.create_down, touchpad);
        self.last.buttons = buttons;
        self.last.extras = extras;
        self.create_pressed = pressed;
        self.activity.observe(before, self.last, pressed);
        Some(self.last)
    }

    fn rumble(&mut self, low: u16, high: u16) {
        if self.pad.can_rumble()
            && let Err(error) = self.pad.rumble(low, high)
            && error.kind() != std::io::ErrorKind::WouldBlock
        {
            tracing::warn!(path = %self.path().display(), %error, "evdev pad refused rumble");
        }
    }
}

/// A DualSense's Create (read as View) and its touchpad click: with the touchpad read, only the click is
/// View and Create's press asks a camera change; without a touchpad, or when this read of it failed,
/// Create stays View (the map stays reachable) and asks nothing. `touchpad`: `None` without one,
/// `Some(None)` for a failed read. Create's edge is tracked on every read, so a press held across a
/// failed read or a block is not taken again when the touchpad reads again. The click also shows
/// in `extras` as `TOUCHPAD`; Create's own `CREATE` there stays as read.
fn create_and_touchpad(
    (buttons, extras): (u32, u32),
    create_down: &mut bool,
    touchpad: Option<Option<bool>>,
) -> (u32, u32, bool) {
    let down = buttons & VIEW != 0;
    let pressed = down && !*create_down;
    *create_down = down;
    match touchpad {
        Some(Some(clicked)) => {
            let buttons = buttons & !VIEW | if clicked { VIEW } else { 0 };
            (buttons, extras | if clicked { TOUCHPAD } else { 0 }, pressed)
        }
        _ => (buttons, extras, false),
    }
}

/// `SDL_GAMECONTROLLER_IGNORE_DEVICES` (`0xVVVV/0xPPPP,...`): Steam sets it to the physical pads it remaps, so a title sees only Steam's virtual pad.
fn steam_list() -> &'static [(u16, u16)] {
    static LIST: std::sync::LazyLock<Vec<(u16, u16)>> = std::sync::LazyLock::new(|| {
        parse_ignored(&std::env::var("SDL_GAMECONTROLLER_IGNORE_DEVICES").unwrap_or_default())
    });
    &LIST
}

fn parse_ignored(list: &str) -> Vec<(u16, u16)> {
    let hex = |v: &str| {
        let v = v.trim();
        let v = v
            .strip_prefix("0x")
            .or_else(|| v.strip_prefix("0X"))
            .unwrap_or(v);
        u16::from_str_radix(v, 16).ok()
    };
    list.split(',')
        .filter_map(|entry| {
            let (vendor, product) = entry.split_once('/')?;
            Some((hex(vendor)?, hex(product)?))
        })
        .collect()
}

fn steam_desktop() -> bool {
    std::env::var_os("SteamGameId").is_none_or(|id| id.is_empty())
        && std::fs::read_dir("/proc").into_iter().flatten().flatten().any(|entry| {
            entry.file_name().as_encoded_bytes().first().is_some_and(u8::is_ascii_digit)
                && std::fs::read(entry.path().join("comm")).is_ok_and(|comm| comm == b"steam\n")
        })
}

#[derive(Default)]
pub struct Controllers {
    pads: Vec<Pad>,
    resting: Vec<LeftOut>,
    unfit: Vec<Found>,
    steam: Vec<(u64, steam::Controller)>,
    has_steam_grips: bool,
    manual: Vec<PathBuf>,
    focused: bool,
    scanned: Option<Instant>,
    next_id: u64,
    left_out: Vec<PathBuf>,
    failures: std::collections::HashMap<PathBuf, std::io::ErrorKind>,
    steam_desktop: Option<bool>,
}

impl Controllers {
    pub fn connected(&mut self, focused: bool) -> Vec<(u64, ControllerState)> {
        self.poll(focused, false)
    }

    pub fn in_use(&mut self, focused: bool) -> Vec<(u64, ControllerState)> {
        self.poll(focused, true)
    }

    fn poll(&mut self, focused: bool, used_only: bool) -> Vec<(u64, ControllerState)> {
        if self.focused != focused {
            self.focused = focused;
            self.steam.clear();
            self.steam_desktop = None;
            self.scanned = None;
        }
        if self.scanned.is_none_or(|t| t.elapsed() >= RESCAN) {
            self.scanned = Some(Instant::now());
            self.scan(Path::new("/dev"), Path::new("/sys"), steam_list());
        }
        let mut out = Vec::new();
        self.pads.retain_mut(|pad| match pad.state() {
            Some(state) => {
                if !used_only || matches!(pad.activity, Activity::Used) {
                    out.push((pad.id, state));
                }
                true
            }
            None => {
                // A replacement can already have the same event path. The scan
                // above skipped it while the old descriptor was still seated.
                self.scanned = None;
                tracing::info!(path = %pad.path().display(), "evdev pad disconnected");
                false
            }
        });
        self.steam.retain_mut(|(id, controller)| match controller.state() {
            Ok(Some(report)) => {
                out.push((*id, steam_state(report)));
                true
            }
            Ok(None) => true,
            Err(error) => {
                let manual = match error.kind() {
                    std::io::ErrorKind::Unsupported => true,
                    std::io::ErrorKind::TimedOut => controller.has_input_node(),
                    _ => false,
                };
                if manual {
                    self.manual.push(controller.node.clone());
                    tracing::warn!(path = %controller.node.display(), %error, "using evdev; hold Menu for half a second to switch modes");
                } else if controller.reported() {
                    tracing::info!(path = %controller.node.display(), %error, "Steam Controller disconnected");
                }
                false
            }
        });
        out
    }

    fn scan(&mut self, dev: &Path, sys: &Path, ignored: &[(u16, u16)]) {
        let found = pad::scan(dev, sys);
        let (clients, has_grips) = pad::steam_interfaces(dev, sys, false);
        self.has_steam_grips = has_grips;
        self.manual.retain(|node| node.exists());
        self.failures.retain(|node, _| found.iter().any(|f| f.event == *node) || clients.iter().any(|c| c.node == *node));
        self.left_out
            .retain(|p| found.iter().any(|f| f.event == *p));
        self.resting
            .retain(|out| found.iter().any(|f| out.pad.found.same_device(f)));
        self.unfit
            .retain(|unfit| found.iter().any(|f| unfit.same_device(f)));
        // A receiver's joystick interface can show up a scan before its keyboard one: let it go once it is known.
        self.pads.retain(|pad| {
            !found
                .iter()
                .any(|f| f.idle_joystick() && f.event == pad.path())
        });
        self.refresh_steam_virtual_prompts();
        if self.focused {
            self.open_steam(&clients, &found, ignored);
        }
        for entry in found {
            if entry.idle_joystick() {
                if !self.left_out.contains(&entry.event) {
                    // Its axes rest in the middle, which reads as both triggers half pulled (#2118).
                    tracing::info!(
                        path = %entry.event.display(),
                        vendor = format_args!("{:04x}", entry.vendor),
                        product = format_args!("{:04x}", entry.product),
                        "evdev pad left out: the joystick of a device that is also a keyboard"
                    );
                    self.left_out.push(entry.event);
                }
                continue;
            }
            if ignored.contains(&(entry.vendor, entry.product)) {
                if !self.left_out.contains(&entry.event) {
                    tracing::info!(
                        path = %entry.event.display(),
                        vendor = format_args!("{:04x}", entry.vendor),
                        product = format_args!("{:04x}", entry.product),
                        "evdev pad left out: SDL_GAMECONTROLLER_IGNORE_DEVICES lists it"
                    );
                    self.left_out.push(entry.event);
                }
                continue;
            }
            let seated = self.pads.iter().position(|p| p.path() == entry.event);
            if let Some(node) = entry.steam_client()
                && !self.manual.iter().any(|path| path == node)
                && (!self.focused || self.steam.iter().any(|(_, pad)| pad.node == node))
            {
                continue;
            }
            if seated.is_some() || self.unfit.iter().any(|unfit| unfit.same_device(&entry)) {
                continue;
            }
            let device = entry.clone();
            let (event, vendor, product) = (entry.event.clone(), entry.vendor, entry.product);
            match Pad::open(entry, self.next_id, &mut self.resting) {
                Ok(pad) => {
                    self.next_id += 1;
                    self.failures.remove(&event);
                    self.pads.push(pad);
                    self.left_out.retain(|p| *p != event);
                }
                // Tried again at each scan, so a pad whose stick was only held at plug-in is seated once it is let go.
                Err(NotSeated::Resting(Some(axis))) if !self.left_out.contains(&event) => {
                    tracing::info!(
                        path = %event.display(),
                        vendor = format_args!("{vendor:04x}"),
                        product = format_args!("{product:04x}"),
                        axis = format_args!("{axis:#x}"),
                        "evdev pad left out: a stick axis rests at an end (a pedal, throttle, or idle keyboard gamepad)"
                    );
                    self.left_out.push(event);
                }
                Err(NotSeated::Io(error)) => {
                    if self.failures.insert(event.clone(), error.kind()) != Some(error.kind()) {
                        tracing::warn!(path = %event.display(), %error, "evdev pad could not be opened");
                    }
                }
                Err(NotSeated::Unreadable) => self.unfit.push(device),
                Err(NotSeated::Resting(_)) => {}
            }
        }
    }

    fn refresh_steam_virtual_prompts(&mut self) {
        if !self
            .pads
            .iter()
            .any(|p| steam_virtual::is_virtual(p.pad.found.vendor, p.pad.found.product))
        {
            return;
        }
        let Some(text) = steam_virtual::read() else {
            return;
        };
        for pad in &mut self.pads {
            if !steam_virtual::is_virtual(pad.pad.found.vendor, pad.pad.found.product) {
                continue;
            }
            if let Some(prompts) = steam_virtual::refresh(&text, &pad.pad.found.name)
                && prompts != pad.prompts
            {
                tracing::info!(
                    path = %pad.path().display(),
                    previous = ?pad.prompts,
                    ?prompts,
                    "evdev pad behind Steam Input changed controller family"
                );
                pad.prompts = prompts;
            }
        }
    }

    fn open_steam(&mut self, clients: &[pad::SteamClient], found: &[Found], ignored: &[(u16, u16)]) {
        for client in clients {
            let node = client.node.as_path();
            if ignored.contains(&(client.vendor, client.product))
                || self.manual.iter().any(|path| path == node)
                || self.steam.iter().any(|(_, pad)| pad.node == node)
            {
                continue;
            }
            let present = found.iter().any(|f| f.steam_client() == Some(node));
            if !present && *self.steam_desktop.get_or_insert_with(steam_desktop) {
                continue;
            }
            match steam::Controller::open(client, present) {
                Ok(controller) => {
                    self.failures.remove(node);
                    let seated = self.pads.iter().position(|p| p.pad.found.steam_client() == Some(node));
                    let id = if let Some(index) = seated {
                        self.pads.remove(index).id
                    } else {
                        let id = self.next_id;
                        self.next_id += 1;
                        id
                    };
                    self.steam.push((id, controller));
                }
                Err(error) if self.failures.insert(node.to_path_buf(), error.kind()) != Some(error.kind()) => {
                    if present {
                        tracing::warn!(path = %node.display(), %error, "using evdev; hold Menu for half a second to switch modes");
                    } else {
                        tracing::warn!(path = %node.display(), %error, "Steam Controller held by another program could not be opened");
                    }
                }
                Err(_) => {}
            }
        }
    }

    /// The title retains its last snapshot on a transient read failure. UI consumers
    /// can instead release navigation ownership until the device is readable again.
    pub fn is_readable(&self, id: u64) -> bool {
        self.pads.iter().find(|pad| pad.id == id).is_none_or(|pad| pad.read_failure.is_none())
    }

    /// The physical HID worker validates Steam's slot metadata. Never route
    /// grip output to a second controller or take the virtual pad's inputs.
    pub fn steam_grips(&self, seats: &[Option<u64>], strength: f32) -> Option<u64> {
        // All Steam Input pads look alike. Only consider taking over rumble
        // if a physical Steam Controller or receiver was also present.
        if !self.has_steam_grips {
            steam::grips::route(None, strength);
            return None;
        }
        let mut candidates = self.pads.iter().filter_map(|pad| {
            let found = &pad.pad.found;
            if (found.vendor, found.product) != (0x28de, 0x11ff) {
                return None;
            }
            let slot = found.name.strip_prefix("Microsoft X-Box 360 pad ")?.parse::<u8>().ok()?;
            Some((pad.id, slot))
        });
        let pair = candidates.next().filter(|(id, _)| {
            self.focused && self.steam.is_empty() && candidates.next().is_none() && seats.contains(&Some(*id))
        });
        let playing = steam::grips::route(pair.map(|(_, slot)| slot), strength);
        pair.filter(|_| playing).map(|(id, _)| id)
    }

    /// Per seat: whether the pad seated there pressed Create (a camera change) on this read.
    pub fn create_pressed<const N: usize>(&self, seats: &[Option<u64>; N]) -> [bool; N] {
        seats.map(|seat| seat.is_some_and(|id| self.pads.iter().any(|p| p.id == id && p.create_pressed)))
    }

    /// Whether the pad's prompts show PlayStation buttons: its ids name a PlayStation pad, or the player chose them.
    pub fn is_sony(&self, id: u64) -> bool {
        self.icons(id) == icons::Family::PlayStation
    }

    /// Whether the pad's prompts show Nintendo Switch buttons: its ids name a Switch pad, or the player chose them.
    pub fn is_nintendo(&self, id: u64) -> bool {
        self.icons(id) == icons::Family::Nintendo
    }

    /// Whether the pad's prompts show Steam Controller buttons: it is one, Steam Input says one is behind it, or
    /// the player chose them.
    pub fn is_steam(&self, id: u64) -> bool {
        self.icons(id) == icons::Family::Steam
    }

    pub fn has_switch_labels(&self, id: u64) -> bool {
        self.pads.iter().any(|pad| {
            pad.id == id
                && pad.prompts == icons::Family::Nintendo
                && pad.pad.found.vendor == NINTENDO
        })
    }

    pub fn by_label(&self, id: u64, state: ControllerState) -> ControllerState {
        if !super::switch_labels() || !self.has_switch_labels(id) {
            return state;
        }
        let swapped = [(super::A, super::B), (super::B, super::A), (super::X, super::Y), (super::Y, super::X)];
        let faces = swapped.iter().fold(0, |bits, &(from, to)| if state.buttons & from != 0 { bits | to } else { bits });
        ControllerState { buttons: state.buttons & !(super::A | super::B | super::X | super::Y) | faces, ..state }
    }

    fn icons(&self, id: u64) -> icons::Family {
        let named = if let Some(pad) = self.pads.iter().find(|p| p.id == id) {
            pad.prompts
        } else if self.steam.iter().any(|(i, _)| *i == id) {
            icons::Family::Steam
        } else {
            icons::Family::Xbox
        };
        icons::shown(named)
    }

    pub fn rumble(&mut self, id: u64, low: u16, high: u16) {
        if let Some(pad) = self.pads.iter_mut().find(|p| p.id == id) {
            pad.rumble(low, high);
        } else if let Some((_, controller)) = self.steam.iter().find(|(i, _)| *i == id) {
            controller.rumble(low, high);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::pad::KEY_BYTES;

    fn keys(codes: &[u16]) -> [u8; KEY_BYTES] {
        let mut k = [0u8; KEY_BYTES];
        for &c in codes {
            k[usize::from(c / 8)] |= 1 << (c % 8);
        }
        k
    }

    fn snapshot_read(layout: Layout, held: &[u16], axes: &[(u16, i32, i32, i32)]) -> ControllerState {
        let k = keys(held);
        let abs = |code: u16| {
            axes.iter()
                .find(|a| a.0 == code)
                .map(|&(_, value, minimum, maximum)| AbsInfo {
                    value,
                    minimum,
                    maximum,
                    ..Default::default()
                })
        };
        read(
            layout,
            false,
            &Snapshot {
                keys: &k,
                abs: &abs,
            },
        )
    }

    #[test]
    fn xpad_and_playstation_name_x_and_y_apart() {
        assert_eq!(snapshot_read(Layout::Xbox, &[BTN_NORTH], &[]).buttons, X);
        assert_eq!(snapshot_read(Layout::Xbox, &[BTN_WEST], &[]).buttons, Y);
        // hid-playstation: Square (left) BTN_WEST, Triangle (top) BTN_NORTH.
        assert_eq!(snapshot_read(Layout::Gamepad, &[BTN_WEST], &[]).buttons, X);
        assert_eq!(snapshot_read(Layout::Gamepad, &[BTN_NORTH], &[]).buttons, Y);
        let all = snapshot_read(
            Layout::Gamepad,
            &[
                BTN_SOUTH, BTN_EAST, BTN_TL, BTN_TR, BTN_SELECT, BTN_START, BTN_THUMBL, BTN_THUMBR,
            ],
            &[],
        );
        assert_eq!(
            all.buttons,
            A | B | LEFT_SHOULDER | RIGHT_SHOULDER | VIEW | MENU | LEFT_STICK | RIGHT_STICK
        );
    }

    #[test]
    fn sticks_are_up_positive_and_triggers_zero_to_one() {
        // xpad ranges: sticks -32768..32767 with Y already inverted (up negative),
        // triggers 0..255 (1023 on the One pads).
        let pad = snapshot_read(
            Layout::Xbox,
            &[],
            &[
                (ABS_X, 32767, -32768, 32767),
                (ABS_Y, -32768, -32768, 32767),
                (ABS_RX, -32768, -32768, 32767),
                (ABS_RY, 32767, -32768, 32767),
                (ABS_Z, 255, 0, 255),
                (ABS_RZ, 0, 0, 1023),
            ],
        );
        assert_eq!((pad.left_x, pad.left_y), (1.0, 1.0), "right and up");
        assert_eq!((pad.right_x, pad.right_y), (-1.0, -1.0), "left and down");
        assert_eq!((pad.left_trigger, pad.right_trigger), (1.0, 0.0));
        // hid-playstation: sticks 0..255 resting at 128.
        let rest = snapshot_read(Layout::Gamepad, &[], &[(ABS_X, 128, 0, 255)]);
        assert!(rest.left_x.abs() < 0.01);
    }

    #[test]
    fn layouts_come_from_buttons_and_driver() {
        let pad = keys(&[BTN_SOUTH]);
        // A pad on a driver takes the driver's layout; a uinput pad (no
        // driver) its vendor's; a Sony pad the positional one on any driver.
        let cases = [
            ("xpad", 0, 0, &pad, Some(Layout::Xbox)),
            ("xone-gip-gamepad", 0, 0, &pad, Some(Layout::Xbox)),
            // hid-microsoft: an Xbox Wireless Controller over Bluetooth (045E:0B13).
            ("microsoft", 0, 0, &pad, Some(Layout::Xbox)),
            // A Steam Controller (28DE:1304 through its receiver) on hid-steam: X is BTN_X.
            ("hid-steam", 0, 0, &pad, Some(Layout::Xbox)),
            // uinput pads: Steam Input's virtual pad (28DE:11FF) and other remappers.
            ("", 0x28DE, 0, &pad, Some(Layout::Xbox)),
            ("", 0, 0, &pad, Some(Layout::Xbox)),
            ("xpadneo", 0, 0, &pad, Some(Layout::Xbox)),
            ("hid-generic", 0, 0, &pad, Some(Layout::Xbox)),
            ("playstation", 0, 0, &pad, Some(Layout::Gamepad)),
            ("sony", 0, 0, &pad, Some(Layout::Gamepad)),
            ("nintendo", 0, 0, &pad, Some(Layout::Gamepad)),
            // hid-wiimote: the Wii U Pro Controller's Y is BTN_WEST, X BTN_NORTH.
            ("wiimote", 0, 0, &pad, Some(Layout::Gamepad)),
            // hid-wiimote's Classic Controller: + is KEY_NEXT.
            ("wiimote", 0, 0, &keys(&[BTN_SOUTH, KEY_NEXT]), Some(Layout::Classic)),
            // joycond's combined Joy-Cons (057E:2008, uinput) relay hid-nintendo's codes.
            ("", 0x057E, 0, &pad, Some(Layout::Gamepad)),
            // A DualSense behind a uinput bridge and a DualShock 4 on hid-generic: Sony's, as their prompts are.
            ("", 0x054C, 0x0CE6, &pad, Some(Layout::Gamepad)),
            ("hid-generic", 0x054C, 0x09CC, &pad, Some(Layout::Gamepad)),
            // Xbox-style Bluetooth pads on hid-generic: the Xbox report (15 buttons, gaps at 3 and 6) and a clone's
            // gapless one (10 buttons, BTN_SOUTH..=BTN_TR2).
            ("hid-generic", 0, 0, &keys(&(0x130..=0x13e).collect::<Vec<_>>()), Some(Layout::Xbox)),
            ("hid-generic", 0, 0, &keys(&(0x130..=0x139).collect::<Vec<_>>()), Some(Layout::Gapless)),
            ("", 0, 0, &keys(&[BTN_JOYSTICK]), Some(Layout::Joystick)),
            ("", 0, 0, &keys(&[0x110, 30]), None),
        ];
        for (driver, vendor, product, keys, want) in cases {
            assert_eq!(
                layout(keys, driver, vendor, product, 0),
                want,
                "driver {driver:?}, vendor {vendor:04x}, product {product:04x}"
            );
        }
        // The Xbox One S controller over Bluetooth declares 16 buttons on every firmware; only its first one (0x0903)
        // numbers them straight through.
        let sixteen = keys(&(0x130..=0x13f).collect::<Vec<_>>());
        assert_eq!(layout(&sixteen, "hid-generic", 0x045E, 0x02E0, 0x0903), Some(Layout::Gapless));
        assert_eq!(layout(&sixteen, "hid-generic", 0x045E, 0x02E0, 0x0517), Some(Layout::Xbox));
    }
}

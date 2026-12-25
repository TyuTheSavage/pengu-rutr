//! SDL game controller mappings for evdev pads.
//!
//! A mapping line is `GUID,name,output:input,...,platform:Linux,`. The GUID is the pad's bus, vendor, product and
//! version (little endian, 16 bits each, every other one followed by two zero bytes); an input is `bN` (the pad's
//! Nth button), `aN` (its Nth axis, `+aN` / `-aN` one half of it, `aN~` inverted) or `hN.M` (hat N, direction bits M:
//! 1 up, 2 right, 4 down, 8 left); an output is a gamepad button or axis (`+leftx` / `-leftx` one half of an axis).
//!
//! The numbering is SDL's Linux joystick's (`src/joystick/linux/SDL_sysjoystick.c`): buttons are the key codes the
//! device declares from `BTN_JOYSTICK` up, then those below it, in code order; hat N is the Nth of `ABS_HAT0X`..
//! `ABS_HAT3Y`'s pairs that reads as a digital hat (both axes -1..1, or neither with fuzz, flat or resolution); axes
//! are the absolute axes it declares in code order, less those digital hats' (an analog hat axis, as some pads'
//! triggers on `ABS_HAT2X` / `ABS_HAT2Y`, is an axis).
//!
//! Mappings come from `SDL_GAMECONTROLLERCONFIG` (one per line, as Steam and players set it) and then from the
//! community database's Linux lines (`config/gamecontrollerdb.txt`, zlib licence, as SDL).

use std::sync::LazyLock;

use crate::input::pad::AbsInfo;

use super::{
    A, B, CREATE, DOWN, GUIDE, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, ControllerState, RIGHT, RIGHT_SHOULDER,
    RIGHT_STICK, TOUCHPAD, UP, VIEW, X, Y,
};

const DATABASE: &str = include_str!("../../../../config/gamecontrollerdb.txt");

const BTN_JOYSTICK: u16 = 0x120;
const KEY_MAX: u16 = 0x2ff;
const ABS_HAT0X: u16 = 0x10;
const ABS_HAT3Y: u16 = 0x17;
const ABS_MAX: u16 = 0x3f;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Half {
    Full,
    Positive,
    Negative,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Input {
    Button(usize),
    Axis { index: usize, half: Half, invert: bool },
    Hat { index: usize, mask: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Stick {
    LeftX,
    LeftY,
    RightX,
    RightY,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Output {
    /// Title buttons and the extras (`GUIDE`, `TOUCHPAD`, `CREATE`) the input holds.
    Button(u32, u32),
    Trigger { right: bool },
    Axis { stick: Stick, half: Half },
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Mapping {
    pub name: String,
    binds: Vec<(Output, Input)>,
}

/// Where a pad's mapping came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Source {
    Environment,
    Database,
}

/// The GUID SDL gives an evdev device (its CRC field left 0, as the database's lines have it).
pub(super) fn guid(bus: u16, vendor: u16, product: u16, version: u16) -> [u8; 16] {
    let mut g = [0u8; 16];
    for (at, v) in [(0, bus), (4, vendor), (8, product), (12, version)] {
        g[at..at + 2].copy_from_slice(&v.to_le_bytes());
    }
    g
}

fn parse_guid(text: &str) -> Option<[u8; 16]> {
    if text.len() != 32 {
        return None;
    }
    let mut g = [0u8; 16];
    for (i, byte) in g.iter_mut().enumerate() {
        *byte = u8::from_str_radix(text.get(i * 2..i * 2 + 2)?, 16).ok()?;
    }
    Some(g)
}

fn parse_input(text: &str) -> Option<Input> {
    let (half, rest) = match text.as_bytes().first()? {
        b'+' => (Half::Positive, &text[1..]),
        b'-' => (Half::Negative, &text[1..]),
        _ => (Half::Full, text),
    };
    let (rest, invert) = match rest.strip_suffix('~') {
        Some(r) => (r, true),
        None => (rest, false),
    };
    if let Some(n) = rest.strip_prefix('b') {
        return Some(Input::Button(n.parse().ok()?));
    }
    if let Some(n) = rest.strip_prefix('a') {
        return Some(Input::Axis { index: n.parse().ok()?, half, invert });
    }
    let (hat, mask) = rest.strip_prefix('h')?.split_once('.')?;
    Some(Input::Hat { index: hat.parse().ok()?, mask: mask.parse().ok()? })
}

fn parse_output(text: &str) -> Option<Output> {
    let (half, name) = match text.as_bytes().first()? {
        b'+' => (Half::Positive, &text[1..]),
        b'-' => (Half::Negative, &text[1..]),
        _ => (Half::Full, text),
    };
    let button = |bit| Some(Output::Button(bit, 0));
    let axis = |stick| Some(Output::Axis { stick, half });
    match name {
        "a" => button(A),
        "b" => button(B),
        "x" => button(X),
        "y" => button(Y),
        "back" => Some(Output::Button(VIEW, CREATE)),
        "start" => button(MENU),
        "guide" => Some(Output::Button(0, GUIDE)),
        // A PlayStation pad's touchpad press is its map, as View is on an Xbox pad.
        "touchpad" => Some(Output::Button(VIEW, TOUCHPAD)),
        "leftshoulder" => button(LEFT_SHOULDER),
        "rightshoulder" => button(RIGHT_SHOULDER),
        "leftstick" => button(LEFT_STICK),
        "rightstick" => button(RIGHT_STICK),
        "dpup" => button(UP),
        "dpdown" => button(DOWN),
        "dpleft" => button(LEFT),
        "dpright" => button(RIGHT),
        "lefttrigger" => Some(Output::Trigger { right: false }),
        "righttrigger" => Some(Output::Trigger { right: true }),
        "leftx" => axis(Stick::LeftX),
        "lefty" => axis(Stick::LeftY),
        "rightx" => axis(Stick::RightX),
        "righty" => axis(Stick::RightY),
        _ => None,
    }
}

/// A mapping line for Linux (or for no platform): its GUID and mapping.
pub(super) fn parse_line(line: &str) -> Option<([u8; 16], Mapping)> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') {
        return None;
    }
    let mut fields = line.split(',');
    let guid = parse_guid(fields.next()?)?;
    let name = fields.next()?.to_owned();
    let mut binds = Vec::new();
    for field in fields.filter(|f| !f.is_empty()) {
        let (key, value) = field.split_once(':')?;
        if key == "platform" {
            if value != "Linux" {
                return None;
            }
            continue;
        }
        if let (Some(output), Some(input)) = (parse_output(key), parse_input(value)) {
            binds.push((output, input));
        }
    }
    Some((guid, Mapping { name, binds }))
}

fn parse_all(text: &str) -> Vec<([u8; 16], Mapping)> {
    text.lines().filter_map(parse_line).collect()
}

/// The mapping for `wanted` in `lines`: the same GUID, else the same one without its version (SDL's order), the
/// CRC field never compared.
fn find(lines: &[([u8; 16], Mapping)], wanted: [u8; 16]) -> Option<&Mapping> {
    let key = |g: &[u8; 16], version: bool| {
        let mut k = *g;
        k[2] = 0;
        k[3] = 0;
        if !version {
            k[12] = 0;
            k[13] = 0;
        }
        k
    };
    lines
        .iter()
        .find(|(g, _)| key(g, true) == key(&wanted, true))
        .or_else(|| lines.iter().find(|(g, _)| key(g, true) == key(&wanted, false)))
        .map(|(_, m)| m)
}

static ENVIRONMENT: LazyLock<Vec<([u8; 16], Mapping)>> = LazyLock::new(|| {
    let mut text = std::env::var("SDL_GAMECONTROLLERCONFIG").unwrap_or_default();
    if let Ok(file) = std::env::var("SDL_GAMECONTROLLERCONFIG_FILE")
        && let Ok(more) = std::fs::read_to_string(file)
    {
        text.push('\n');
        text.push_str(&more);
    }
    parse_all(&text)
});
static BUILT_IN: LazyLock<Vec<([u8; 16], Mapping)>> = LazyLock::new(|| parse_all(DATABASE));

/// The mapping for a pad: `SDL_GAMECONTROLLERCONFIG`'s, else (when `database` allows it) the database's.
pub(super) fn lookup(guid: [u8; 16], database: bool) -> Option<(&'static Mapping, Source)> {
    find(&ENVIRONMENT, guid)
        .map(|m| (m, Source::Environment))
        .or_else(|| database.then(|| find(&BUILT_IN, guid)).flatten().map(|m| (m, Source::Database)))
}

/// A device's buttons, hats and axes in SDL's numbering: evdev codes by index (a hat by its X axis's code).
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Numbering {
    buttons: Vec<u16>,
    hats: Vec<u16>,
    axes: Vec<u16>,
}

/// SDL's guess that a pair of hat axes is a digital hat (`GuessIfAxesAreDigitalHat`).
fn digital_hat(x: Option<&AbsInfo>, y: Option<&AbsInfo>) -> bool {
    if x.is_none() && y.is_none() {
        return false;
    }
    let unit = |a: Option<&AbsInfo>| a.is_none_or(|a| a.minimum == -1 && a.maximum == 1);
    let bare = |a: Option<&AbsInfo>| a.is_none_or(|a| a.fuzz == 0 && a.flat == 0 && a.resolution == 0);
    (unit(x) && unit(y)) || (bare(x) && bare(y))
}

/// `key`: whether the device declares a key code; `abs`: an absolute axis's range, if it declares it.
pub(super) fn numbering(key: impl Fn(u16) -> bool, abs: impl Fn(u16) -> Option<AbsInfo>) -> Numbering {
    let buttons = (BTN_JOYSTICK..KEY_MAX).chain(0..BTN_JOYSTICK).filter(|&c| key(c)).collect();
    let hats: Vec<u16> = (ABS_HAT0X..=ABS_HAT3Y)
        .step_by(2)
        .filter(|&c| digital_hat(abs(c).as_ref(), abs(c + 1).as_ref()))
        .collect();
    let axes = (0..ABS_MAX)
        .filter(|&c| !hats.iter().any(|&h| c == h || c == h + 1))
        .filter(|&c| abs(c).is_some())
        .collect();
    Numbering { buttons, hats, axes }
}

/// Evdev axis codes that `mapping` binds as whole stick axes (not triggers, hats, buttons, or split halves).
pub(super) fn stick_axes<'a>(
    mapping: &'a Mapping,
    numbering: &'a Numbering,
) -> impl Iterator<Item = u16> + 'a {
    mapping.binds.iter().filter_map(|&(output, input)| match (output, input) {
        (
            Output::Axis { half: Half::Full, .. },
            Input::Axis { index, half: Half::Full, .. },
        ) => numbering.axes.get(index).copied(),
        _ => None,
    })
}

/// Whether `mapping`'s full-axis stick pairs (`leftx`/`lefty`, `rightx`/`righty`) and trigger pair
/// (`lefttrigger`/`righttrigger`) each bind two evdev axes with the same declared `(minimum, maximum)` range.
///
/// Virtual HID pads that spoof a physical pad's `(bus, vendor, product, version)` GUID with a different HID
/// report descriptor (such as Sunshine's `libvirtualhid` Xbox One pad `045e:0b20`, which exposes `0..1023`
/// triggers on `ABS_Z`/`ABS_RZ` and `0..65535` right stick on `ABS_RX`/`ABS_RY`, unlike the Bluetooth pad's
/// `Z`/`Rz` right stick + `Gas`/`Brake` triggers) collide with the physical pad's `gamecontrollerdb.txt` line
/// and end up pairing a trigger axis with a stick axis.
pub(super) fn axes_consistent(
    mapping: &Mapping,
    numbering: &Numbering,
    abs: impl Fn(u16) -> Option<AbsInfo>,
) -> bool {
    let range_of = |wanted: Output| -> Option<(i32, i32)> {
        let index = mapping.binds.iter().find_map(|&(output, input)| match input {
            Input::Axis { index, half: Half::Full, .. } if output == wanted => Some(index),
            _ => None,
        })?;
        let code = *numbering.axes.get(index)?;
        let info = abs(code)?;
        Some((info.minimum, info.maximum))
    };
    let same = |a: Output, b: Output| match (range_of(a), range_of(b)) {
        (Some(ra), Some(rb)) => ra == rb,
        _ => true,
    };
    same(
        Output::Axis { stick: Stick::LeftX, half: Half::Full },
        Output::Axis { stick: Stick::LeftY, half: Half::Full },
    ) && same(
        Output::Axis { stick: Stick::RightX, half: Half::Full },
        Output::Axis { stick: Stick::RightY, half: Half::Full },
    ) && same(
        Output::Trigger { right: false },
        Output::Trigger { right: true },
    )
}

/// The pad's state through `mapping`: `held` reads a key code, `axis` an absolute axis from -1 to 1.
pub(super) fn apply(
    mapping: &Mapping,
    numbering: &Numbering,
    held: impl Fn(u16) -> bool,
    axis: impl Fn(u16) -> Option<f32>,
) -> ControllerState {
    let mut pad = ControllerState::default();
    let mut sticks = [0.0f32; 4];
    for &(output, input) in &mapping.binds {
        // The input as 0..1 (a button, a hat direction, an axis's half) or -1..1 (a whole axis).
        let (value, whole) = match input {
            Input::Button(i) => (f32::from(u8::from(numbering.buttons.get(i).is_some_and(|&c| held(c)))), false),
            Input::Hat { index, mask } => {
                let code = numbering.hats.get(index).copied().unwrap_or(ABS_HAT0X + 2 * index as u16);
                let (x, y) = (axis(code).unwrap_or(0.0), axis(code + 1).unwrap_or(0.0));
                let on = (mask & 1 != 0 && y < -0.5)
                    || (mask & 2 != 0 && x > 0.5)
                    || (mask & 4 != 0 && y > 0.5)
                    || (mask & 8 != 0 && x < -0.5);
                (f32::from(u8::from(on)), false)
            }
            Input::Axis { index, half, invert } => {
                let raw = numbering.axes.get(index).and_then(|&c| axis(c)).unwrap_or(0.0);
                let raw = if invert { -raw } else { raw };
                match half {
                    Half::Full => (raw, true),
                    Half::Positive => (raw.max(0.0), false),
                    Half::Negative => ((-raw).max(0.0), false),
                }
            }
        };
        // A whole axis read as 0..1 where the output takes a press (a button or a trigger).
        let level = if whole { (value + 1.0) / 2.0 } else { value };
        match output {
            Output::Button(bit, extra) => {
                if level > 0.5 {
                    pad.buttons |= bit;
                    pad.extras |= extra;
                }
            }
            Output::Trigger { right } => {
                let t = if right { &mut pad.right_trigger } else { &mut pad.left_trigger };
                *t = t.max(level);
            }
            // As SDL scales an input's range onto the output's: a half output takes the input's 0..1, a whole one
            // its -1..1 (a button or a half input stretched from 0..1).
            Output::Axis { stick, half } => {
                let s = &mut sticks[stick as usize];
                *s += match half {
                    Half::Full if whole => value,
                    Half::Full => 2.0 * value - 1.0,
                    Half::Positive => level,
                    Half::Negative => -level,
                };
            }
        }
    }
    let [lx, ly, rx, ry] = sticks.map(|v| v.clamp(-1.0, 1.0));
    // SDL's Y axes grow downward; the pad state's grow upward.
    pad.left_x = lx;
    pad.left_y = -ly;
    pad.right_x = rx;
    pad.right_y = -ry;
    pad
}

/// The pads SDL's controller list (`src/joystick/controller_list.h`, Valve, zlib) types as PlayStation controllers
/// (PS3, PS4, PS5, PS5 Edge, and PS4-style pads that speak the Xbox 360 protocol): `vendor << 16 | product`, sorted.
/// Their buttons are labelled as a PlayStation pad's, so their prompts are too.
const PLAYSTATION_PADS: [u32; 163] = [
    0x0079181A, 0x0079181B, 0x044FB315, 0x044FD007, 0x044FD00E, 0x046DCAD1,
    0x054C0268, 0x054C05C4, 0x054C05C5, 0x054C09CC, 0x054C0BA0, 0x054C0CE6,
    0x054C0DF2, 0x054C0E5F, 0x056E200F, 0x056E2013, 0x05B81004, 0x05B81006,
    0x06A3F622, 0x07383180, 0x07383250, 0x07383481, 0x07388180, 0x07388250,
    0x07388384, 0x07388480, 0x07388481, 0x07388838, 0x08100001, 0x08100003,
    0x09250005, 0x09258866, 0x09258888, 0x0C120E10, 0x0C120E13, 0x0C120E15,
    0x0C120E20, 0x0C120EF6, 0x0C121CF6, 0x0C121E10, 0x0C122E18, 0x0E6F0109,
    0x0E6F011E, 0x0E6F0128, 0x0E6F0203, 0x0E6F0207, 0x0E6F0209, 0x0E6F020A,
    0x0E6F0214, 0x0E6F1314, 0x0E6F6302, 0x0E8F0008, 0x0E8F3075, 0x0E8F310D,
    0x0F0D0009, 0x0F0D004D, 0x0F0D0055, 0x0F0D005E, 0x0F0D005F, 0x0F0D0066,
    0x0F0D006A, 0x0F0D006E, 0x0F0D0084, 0x0F0D0085, 0x0F0D0086, 0x0F0D0087,
    0x0F0D0088, 0x0F0D008A, 0x0F0D008B, 0x0F0D009C, 0x0F0D00A0, 0x0F0D00C9,
    0x0F0D00ED, 0x0F0D00EE, 0x0F0D011C, 0x0F0D0123, 0x0F0D0162, 0x0F0D0163,
    0x0F0D0164, 0x0F0D0184, 0x0F0D01B0, 0x0F301100, 0x11C04001, 0x11FF3331,
    0x12BA0100, 0x12BA0120, 0x12BA0140, 0x12BA0200, 0x12BA0210, 0x12BA0218,
    0x12BA074B, 0x12BA2330, 0x12BA2338, 0x12BA2430, 0x12BA2438, 0x12BA2530,
    0x12BA2538, 0x13451000, 0x13456005, 0x146B0603, 0x146B0604, 0x146B0605,
    0x146B0606, 0x146B0609, 0x146B0D01, 0x146B0D02, 0x146B0D06, 0x146B0D08,
    0x146B0D09, 0x146B0D10, 0x146B0D13, 0x146B1103, 0x146B5500, 0x15321000,
    0x15321004, 0x15321007, 0x15321008, 0x15321009, 0x1532100A, 0x1532100B,
    0x1532100C, 0x15321012, 0x15321024, 0x15321026, 0x15321100, 0x1A340836,
    0x1BAD0004, 0x1BAD0005, 0x1BAD3010, 0x1BAD3110, 0x1BAD3138, 0x1BAD3330,
    0x1BAD3338, 0x1BAD3430, 0x1BAD3438, 0x1BAD3530, 0x1BAD3538, 0x20BC5500,
    0x20D6576D, 0x20D6792A, 0x20D6CA6D, 0x25630523, 0x25630575, 0x25F083C3,
    0x25F0C121, 0x2C222000, 0x2C222003, 0x2C222300, 0x2C222302, 0x2C222303,
    0x2C222500, 0x2C222502, 0x2C222503, 0x32850D16, 0x32850D17, 0x32850D18,
    0x32850D19, 0x358A0104, 0x358A0304, 0x75450104, 0x83800003, 0x88880308,
    0x98860025,
];

/// The pads SDL's controller list types as Nintendo Switch controllers (Pro Controller, Joy-Cons, the input-only and
/// Xbox-360-protocol Switch pads): `vendor << 16 | product`, sorted. Their buttons are labelled as a Switch pad's.
const NINTENDO_PADS: [u32; 34] = [
    0x057E2006, 0x057E2007, 0x057E2008, 0x057E2009, 0x057E2066, 0x057E2067,
    0x057E2068, 0x057E2069, 0x0E6F0180, 0x0E6F0181, 0x0E6F0184, 0x0E6F0185,
    0x0E6F0186, 0x0E6F0187, 0x0E6F0188, 0x0E6F018B, 0x0E6F018C, 0x0F0D0092,
    0x0F0D00AA, 0x0F0D00C1, 0x0F0D00DC, 0x0F0D00F0, 0x0F0D00F6, 0x20D6A711,
    0x20D6A712, 0x20D6A713, 0x20D6A714, 0x20D6A715, 0x20D6A716, 0x20D6A718,
    0x33DD0001, 0x33DD0002, 0x33DD0003, 0x33DD0018,
];

/// Nintendo's vendor id: every pad of theirs is labelled as a Switch pad is.
const NINTENDO: u16 = 0x057E;

/// Whether (vendor, product) is a Nintendo-labelled pad: Nintendo's own, or one SDL's controller list types as a
/// Switch controller.
pub(super) fn nintendo(vendor: u16, product: u16) -> bool {
    vendor == NINTENDO || NINTENDO_PADS.binary_search(&(u32::from(vendor) << 16 | u32::from(product))).is_ok()
}

/// Whether SDL's controller list has (vendor, product) as a PlayStation-labelled pad.
pub(super) fn playstation(vendor: u16, product: u16) -> bool {
    PLAYSTATION_PADS.binary_search(&(u32::from(vendor) << 16 | u32::from(product))).is_ok()
}

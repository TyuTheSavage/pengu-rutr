use std::collections::{HashMap, HashSet};
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use crate::gfx::{self, Change, Contour, Movie, Sprite};
use crate::keyboard_events as events;
use crate::pad::PadControl;

pub(crate) mod art;
mod art_data;
pub(crate) mod action;
mod classes;
mod playstation;
mod font_native;
use font_native as font;
pub(crate) mod gamefont;
pub mod hook;

#[derive(Debug, Clone, Copy)]
pub struct PointerOffset(pub u32);

#[derive(Debug, Clone, Copy)]
pub struct CodeOffset(pub u32);

#[derive(Debug, Clone, Copy)]
pub struct HookOffsets {
    pub movie_address_builder: PointerOffset,
    pub string_assign: CodeOffset,
}

const PRESSABLE: [(u32, PadControl); 24] = {
    use PadControl as C;
    [
        (4, C::Up),
        (5, C::Down),
        (6, C::Left),
        (7, C::Right),
        (12, C::LeftStickUp),
        (13, C::LeftStickDown),
        (14, C::LeftStickLeft),
        (15, C::LeftStickRight),
        (16, C::LeftStick),
        (21, C::RightStickUp),
        (22, C::RightStickDown),
        (23, C::RightStickLeft),
        (24, C::RightStickRight),
        (25, C::RightStick),
        (30, C::A),
        (31, C::B),
        (32, C::X),
        (33, C::Y),
        (34, C::LeftShoulder),
        (35, C::LeftTrigger),
        (36, C::RightShoulder),
        (37, C::RightTrigger),
        (38, C::Menu),
        (39, C::View),
    ]
};

const FEWEST_ICONS: usize = 20;

pub(crate) type EmPoint = [f64; 2];

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Glyph {
    pub(crate) contours: Vec<Contour<EmPoint>>,
    pub(crate) advance_ems: f64,
}

const KEY_CAP_BASE: u32 = 100;
const KEY_ART_BASE: u32 = 300;
const PLAYSTATION_BASE: u32 = 400;
/// The Nintendo Switch pictures of the title's pad pictures: their letters at the buttons' places.
const NINTENDO_BASE: u32 = 500;
const CONTROLLER_BASE: u32 = 600;
const CAP_ART_BASE: u32 = 700;
/// The Steam Controller pictures of the title's pad pictures. Cap art starts at `CAP_ART_BASE + KEY_CAP_BASE`,
/// so the hundred numbers under it are free.
const STEAM_BASE: u32 = CAP_ART_BASE;
pub(crate) const LIVE_BASE: u32 = 1000;
const _: () = assert!(CAP_ART_BASE + KEY_CAP_BASE + KEY_CAPS.len() as u32 <= LIVE_BASE);
const _: () = assert!(KEY_CAP_BASE + KEY_CAPS.len() as u32 <= KEY_ART_BASE);
const _: () = assert!(
    CONTROLLER_BASE + KEY_CAP_BASE <= STEAM_BASE
        && STEAM_BASE + KEY_CAP_BASE <= CAP_ART_BASE + KEY_CAP_BASE
);

#[derive(Default)]
struct Drawn {
    keys: Vec<u32>,
    live: Vec<u32>,
    redrawn: Vec<u32>,
    sony: Vec<u32>,
    switch: Vec<u32>,
    steam: Vec<u32>,
}

static DRAWN: RwLock<Option<Drawn>> = RwLock::new(None);

fn drawn<R>(read: impl FnOnce(&Drawn) -> R) -> Option<R> {
    DRAWN.read().ok()?.as_ref().map(read)
}

fn art_active() -> bool {
    drawn(|_| ()).is_some()
}

/// A live icon must build the drawing, since placing its own class would
/// create another live icon inside it.
fn drawing(number: i32, redrawn: &[u32]) -> i32 {
    match u32::try_from(number) {
        Ok(n) if is_key_cap(n) => (CAP_ART_BASE + n) as i32,
        Ok(n) if redrawn.binary_search(&n).is_ok() => (KEY_ART_BASE + n) as i32,
        _ => number,
    }
}

pub(crate) fn built_as(number: i32) -> i32 {
    drawn(|d| drawing(number, &d.redrawn)).unwrap_or_else(|| drawing(number, &[]))
}

/// What a trigger's prompt shows while the typing test is on: the key to press next, as any key
/// prompt does (the word itself is on the HUD's panel).
pub(crate) fn typing_picture() -> Option<i32> {
    cap(events::typing_left()?.get(..1)?)
}

pub(crate) fn is_live(number: u32) -> bool {
    drawn(|d| d.live.binary_search(&number).is_ok()).unwrap_or(false)
}

static CAP_KEYS: pengvin_probe::Mutex<Vec<(u32, u32)>> = pengvin_probe::Mutex::new(Vec::new());

fn remember_cap_key(cap: u32, vk: u32) {
    let mut held = CAP_KEYS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    match held.iter_mut().find(|(c, _)| *c == cap) {
        Some(entry) => entry.1 = vk,
        None => held.push((cap, vk)),
    }
}

// Whole-axis caps have no single key in CAP_KEYS. Recover the original
// stick picture on a device switch or the controller diagram.
fn axis_pad_picture(cap: u32) -> Option<i32> {
    match *KEY_CAPS.get(cap.checked_sub(KEY_CAP_BASE)? as usize)? {
        "<WHEELUD>" | "<SCROLL>" => title_icon(0x3013, 0, 0),
        "<LIFT>" => title_icon(0x3011, 0, 0),
        _ => None,
    }
}

pub(crate) fn controller_picture_for_cap(cap: u32) -> Option<i32> {
    if !events::pad_first() {
        return None;
    }
    let vk = CAP_KEYS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .find(|(c, _)| *c == cap)
        .map(|&(_, vk)| vk)?;
    let source = events::cap_source(cap, vk)?;
    title_icon(source, 0, 0).and_then(pressed_art)
}

fn pressed_art(number: i32) -> Option<i32> {
    match pressed_picture(number) {
        Some(cap) if u32::try_from(cap).is_ok_and(is_key_cap) => Some(cap),
        picture => controller_picture(picture.unwrap_or(number)),
    }
}

pub(crate) fn pressed_picture(number: i32) -> Option<i32> {
    use crate::pad::layout::{self, Button};
    if !events::pad_first() {
        return None;
    }
    let asked = u32::try_from(number).ok()?;
    let to = PRESSABLE.iter().find(|p| p.0 == asked).and_then(|p| Button::of_control(p.1))?;
    match layout::pressed_by(to).map(|from| from.position(events::switch_labels())) {
        Some(from) if from == to => None,
        Some(from) => {
            let control = from.control()?;
            PRESSABLE.iter().find(|p| p.1 == control).map(|p| p.0 as i32)
        }
        None => unbound_cap(),
    }
}

pub(crate) fn is_key_cap(number: u32) -> bool {
    (KEY_CAP_BASE..KEY_CAP_BASE + KEY_CAPS.len() as u32).contains(&number)
}

/// The title's icon number for each pad source `0x3000..=0x3013` (its table at title
/// +0x619d170, read by its icon function +0x1b4e7c0, Series 1.0.2.1), and for a stick's
/// directions (+0x619d150).
const TITLE_PAD_ICONS: [i32; 20] = [
    4, 7, 5, 6, 33, 31, 30, 32, 34, 35, 16, 36, 37, 25, 39, 38, 19, 18, 28, 27,
];
const STICK_HALVES: [i32; 8] = [14, 15, 12, 13, 23, 24, 21, 22];

fn title_icon(code: u32, a: u8, b: u8) -> Option<i32> {
    match code {
        0x3010..=0x3013 if (a | b) & 1 != 0 => Some(STICK_HALVES[(code - 0x3010) as usize * 2 + usize::from(a & 1)]),
        0x3000..=0x3013 => Some(TITLE_PAD_ICONS[(code - 0x3000) as usize]),
        _ => None,
    }
}

/// The pad source the title's picture `number` stands for, as its icon function takes them: the
/// inverse of its tables.
pub(crate) fn pad_source_of_picture(number: i32) -> Option<(u32, u8, u8)> {
    if let Some(i) = TITLE_PAD_ICONS[..16].iter().position(|&n| n == number) {
        return Some((0x3000 + i as u32, 0, 0));
    }
    let i = STICK_HALVES.iter().position(|&n| n == number)?;
    Some((0x3010 + (i / 2) as u32, (i % 2) as u8, 1))
}

pub(crate) fn live_key_cap(code: u32, a: u8, b: u8) -> Option<i32> {
    let negative = match code {
        0x3000..=0x300f => None,
        0x3010..=0x3013 if (a | b) & 1 != 0 => Some(a & 1 == 0),
        _ => return None,
    };
    // In a vehicle the left stick's axes are the keys whose stick lines hold them (the forklift's
    // MOVE FORKS showed W/S, which drive: the forks are Shift / Ctrl).
    if let Some(cap) = vehicle_stick_cap(code, negative, events::vehicle_stick_keys(code)) {
        return Some(cap);
    }
    // The prompt's own action's key, when its maker named an action with one; else the key of
    // the source's first active action that has one, which may drive another action.
    let vk = action::source_action(code, a, b)
        .and_then(|id| events::key_of_action(id, code, negative))
        .or_else(|| events::key_for_pad_source(code, negative));
    match vk.map(|vk| movement_key_for_left_stick(code, negative, vk)) {
        // A left-stick prompt with no direction: the movement keys' art (WASD).
        Some(None) => Some(17),
        Some(Some(vk)) if !numpad_on_right_stick(code, vk) => key_cap_for_vk(vk),
        // The mouse is the right stick: a right-stick prompt no key drives shows the mouse.
        _ => mouse_cap_for(code),
    }
}

/// A numpad key found for a right-stick prompt: the numpad is only the right stick's spare (its
/// native lines end on the scripts' right axes), the mouse is the stick. A lock-picking ring
/// showed "Num 5" (INPUT_SCRIPT_RIGHT_AXIS_Y's key) where the mouse turns it.
fn numpad_on_right_stick(code: u32, vk: u32) -> bool {
    matches!(code, 0x3012 | 0x3013) && (0x60..=0x69).contains(&vk)
}

/// The cap for a vehicle's left-stick prompt from the keys holding its axis (`keys`: negative,
/// positive): a direction's key, or for the whole axis both keys in one cap ("Shift/Ctrl").
fn vehicle_stick_cap(code: u32, negative: Option<bool>, keys: (Option<u32>, Option<u32>)) -> Option<i32> {
    cap(&vehicle_stick_token(code, negative, keys)?)
}

fn vehicle_stick_token(code: u32, negative: Option<bool>, keys: (Option<u32>, Option<u32>)) -> Option<String> {
    if !matches!(code, 0x3010 | 0x3011) {
        return None;
    }
    let token = |vk: u32| events::key_token(vk).map(str::to_string);
    match (negative, keys) {
        (Some(true), (Some(vk), _)) | (Some(false), (_, Some(vk))) => token(vk),
        // The generic pair lists the positive half first.
        (None, (Some(neg), Some(pos))) => Some(format!("{}/{}", token(pos)?, token(neg)?)),
        _ => None,
    }
}

/// A scroll-wheel key found for a left-stick prompt gives the movement key instead (W / S on the
/// stick's Y, A / D on its X; `None`: no direction, the WASD art). Wheel lines on a stick half
/// (document scrolling, the menus' wheel lines) came first: carrying a TV, MOVE showed the scroll
/// wheel where W moves. Other keys and other sources are kept.
fn movement_key_for_left_stick(code: u32, negative: Option<bool>, vk: u32) -> Option<u32> {
    if !matches!(code, 0x3010 | 0x3011) || !matches!(vk, 0x81 | 0x82) {
        return Some(vk);
    }
    let keys = events::move_keys();
    Some(keys[match (code, negative?) {
        (0x3011, true) => 0,
        (0x3011, false) => 1,
        (_, true) => 2,
        (_, false) => 3,
    }])
}

/// The mouse's cap for a right-stick source (0x3012, 0x3013), when it is drawn. With the radio menu
/// open (held open by a key, or opened by X) the scroll wheel is the stick's up / down (its tabs): the
/// wheel's cap (the mouse with its wheel lit; the title draws the arrows). Asked only while held, a
/// radio opened by X showed the plain mouse, as if the mouse moved the tabs.
fn mouse_cap_for(code: u32) -> Option<i32> {
    cap(match code {
        0x3013 if events::radio_wheel_open() => "<MMB>",
        0x3012 | 0x3013 => "<MOUSE>",
        _ => return None,
    })
}

/// The settings' CONTROL SCHEME page is up: its controller diagram asks the plain pad pictures
/// (L3 = 16, …) outside any prompt, and a key cap for one is a guess (the first active action of
/// that button with a key: on foot L3 read L Shift, sprint, where nitrous is G). Set by the menu's
/// page hooks.
static CONTROL_SCHEME_UP: AtomicBool = AtomicBool::new(false);

/// The settings page (opened on its CONTROL SCHEME tab, the controller diagram) attaching or
/// detaching.
pub fn set_control_scheme_page(up: bool) {
    CONTROL_SCHEME_UP.store(up, Relaxed);
}

/// On the CONTROL SCHEME page a pad picture is the controller's own: the diagram is a reference for
/// the pad, the keys are on the Key Bindings page. Key caps (100 up: the legends' keys) are kept.
pub(crate) fn control_scheme_picture(number: i32) -> Option<i32> {
    diagram_picture(number, CONTROL_SCHEME_UP.load(Relaxed))
}

fn diagram_picture(number: i32, up: bool) -> Option<i32> {
    let n = u32::try_from(number).ok().filter(|&n| up && n < KEY_CAP_BASE)?;
    Some(if art_active() && meaning(n).is_some() { controller_art(n) } else { number })
}

pub(crate) fn controller_picture(number: i32) -> Option<i32> {
    let n = u32::try_from(number).ok()?;
    (art_active() && events::pad_first() && meaning(n).is_some()).then(|| controller_art(n))
}

fn controller_art(n: u32) -> i32 {
    let (sony, switch, steam) = drawn(|d| {
        (
            d.sony.contains(&n),
            d.switch.contains(&n),
            d.steam.contains(&n),
        )
    })
    .unwrap_or_default();
    let base = if events::playstation() && sony {
        PLAYSTATION_BASE
    } else if events::nintendo() && switch {
        NINTENDO_BASE
    } else if events::steam() && steam {
        STEAM_BASE
    } else {
        CONTROLLER_BASE
    };
    (base + n) as i32
}

pub(crate) const KEY_CAPS: &[&str] = &[
    "<SPACE>",
    "<ENTER>",
    "<BKSP>",
    "Esc",
    "Tab",
    "Shift",
    "Ctrl",
    "Alt",
    "Caps",
    "<LMB>",
    "<RMB>",
    "<MMB>",
    "Mouse4",
    "Mouse5",
    "<MOUSE>",
    "WASD",
    "<UP>",
    "<DOWN>",
    "<LEFT>",
    "<RIGHT>",
    "<WHEELUP>",
    "<WHEELDOWN>",
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
    "Z",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "F1",
    "F2",
    "F3",
    "F4",
    "F5",
    "F6",
    "F7",
    "F8",
    "F9",
    "F10",
    "F11",
    "F12",
    "Home",
    "End",
    "Ins",
    "Del",
    "PgUp",
    "PgDn",
    "[",
    "]",
    ",",
    ".",
    "-",
    "=",
    ";",
    "'",
    "/",
    "\\",
    "`",
    "Num 0",
    "Num 1",
    "Num 2",
    "Num 3",
    "Num 4",
    "Num 5",
    "Num 6",
    "Num 7",
    "Num 8",
    "Num 9",
    "Num *",
    "Num +",
    "Num -",
    "Num .",
    "Num /",
    "?",
    "<WHEELUD>",
    // A vehicle's left-stick axis on two keys (the forklift's forks, a plane's pitch).
    "Shift/Ctrl",
    "<LIFT>",
    "<SCROLL>",
];

#[derive(Clone, Copy)]
enum Meaning {
    Art(&'static str),
    Key(&'static str),
}

fn movement(directions: &[usize], default: Meaning) -> Meaning {
    const ARROWS: [u32; 4] = [0x26, 0x28, 0x25, 0x27];
    let keys = events::move_keys();
    if directions.iter().all(|&d| keys[d] == events::MOVE_DEFAULTS[d]) {
        return default;
    }
    let tokens: Vec<&'static str> = directions.iter().filter_map(|&d| events::key_token(keys[d])).collect();
    let plain = |token: &str| token.chars().all(|c| c.is_ascii_alphanumeric() || c == ' ');
    let drawn = |token: &str| art::for_token(token).is_some_and(|(_, label)| label.is_none());
    if tokens.len() != directions.len() {
        return Meaning::Key("Move");
    }
    if let [token] = tokens[..] {
        return Meaning::Key(if plain(token) || drawn(token) { token } else { "Move" });
    }
    if directions.iter().all(|&d| keys[d] == ARROWS[d]) {
        return Meaning::Art(match directions {
            [0, 1] => "Arrows up/down",
            [2, 3] => "Arrows left/right",
            _ => "Arrows all",
        });
    }
    if !tokens.iter().all(|token| plain(token)) {
        return Meaning::Key("Move");
    }
    let letters = tokens.len() == 4 && tokens.iter().all(|token| token.len() == 1);
    Meaning::Key(kept_label(tokens.join(if letters { "" } else { " " })))
}

fn kept_label(text: String) -> &'static str {
    static LABELS: pengvin_probe::Mutex<Vec<&'static str>> = pengvin_probe::Mutex::new(Vec::new());
    let mut labels = LABELS.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(known) = labels.iter().find(|known| **known == text) {
        return known;
    }
    let kept: &'static str = Box::leak(text.into_boxed_str());
    labels.push(kept);
    kept
}

fn meaning(number: u32) -> Option<Meaning> {
    use Meaning::{Art, Key};
    Some(match number {
        4 => Art("Up"),
        5 => Art("Down"),
        6 => Art("Left"),
        7 => Art("Right"),
        8 => Art("Arrows none"),
        9 => Art("Arrows all"),
        10 => Art("Arrows up/down"),
        11 => Art("Arrows left/right"),
        12 => movement(&[0], Key("W")),
        13 => movement(&[1], Key("S")),
        14 => movement(&[2], Key("A")),
        15 => movement(&[3], Key("D")),
        16 => Key("Shift"),
        17 | 20 | 58 => movement(&[0, 2, 1, 3], Art("WASD")),
        18 => movement(&[0, 1], Art("W/S")),
        19 => movement(&[2, 3], Art("A/D")),
        21 => Art("Mouse up"),
        22 => Art("Mouse down"),
        23 => Art("Mouse left"),
        24 => Art("Mouse right"),
        25 => Key("C"),
        26 => Art("Mouse"),
        27 => Art("Mouse up/down"),
        28 => Art("Mouse left/right"),
        29 => Art("Mouse move"),
        30 => Key("R"),
        31 => Key("<BKSP>"),
        32 => Key("F"),
        33 => Key("E"),
        34 => Key("Tab"),
        35 => Key("<RMB>"),
        36 => Key("Q"),
        37 => Key("<LMB>"),
        38 => Key("M"),
        39 => Key("Esc"),
        59 => Art("Mouse move alt"),
        _ => return None,
    })
}

pub(crate) fn cap(token: &str) -> Option<i32> {
    let number = KEY_CAP_BASE + KEY_CAPS.iter().position(|t| *t == token)? as u32;
    drawn(|d| d.keys.contains(&number)).unwrap_or(false).then_some(number as i32)
}

/// The cap picture key `vk` is shown with, when one is drawn.
pub(crate) fn key_cap_for_vk(vk: u32) -> Option<i32> {
    cap(events::key_token(vk)?)
}

pub(crate) fn unbound_cap() -> Option<i32> {
    cap("?")
}

pub(crate) fn lock_on_cap() -> Option<i32> {
    if !crate::turn::lock_on_now() {
        return None;
    }
    key_cap_for_vk(events::aim_key()?)
}

/// direction as the title picks it (tables 0x14619d170 / 0x14619d150, Series 1.0.2.1).
pub(crate) fn icon_number_for(code: u32, a: u8, b: u8) -> i32 {
    let asked = action::asking();
    let number = icon_number_inner(code, a, b, asked.map(|(id, _)| id));
    note_asked_action(code, a, b, number, asked);
    if cfg!(feature = "diagnostics") {
        log_prompt_picture(code, a, b, number);
    }
    number
}

/// The action a picture is asked for ([`action::asking`]): logged, and kept for a key cap made
/// with the keyboard in use, so the cap shows that action's button on a controller.
fn note_asked_action(code: u32, a: u8, b: u8, number: i32, asked: Option<(u32, usize)>) {
    if cfg!(feature = "diagnostics") {
        action::log_asked(code, a, b, number, asked);
    }
    let Some((id, object)) = asked.filter(|_| !events::pad_first()) else {
        return;
    };
    if code >> 16 != 0 && code & 0xffff == 0x30ff && let Ok(cap) = u32::try_from(number) && is_key_cap(cap) {
        action::note_cap(cap, id, object);
    }
    if (0x3000..=0x3013).contains(&code) {
        action::note_source(code, a, b, id, object);
    }
}

fn log_prompt_picture(code: u32, a: u8, b: u8, number: i32) {
    static SEEN: pengvin_probe::Mutex<Vec<(u32, u8, u8, i32)>> = pengvin_probe::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|p| p.into_inner());
    if seen.len() >= 256 || seen.contains(&(code, a, b, number)) {
        return;
    }
    seen.push((code, a, b, number));
    tracing::info!(
        target: "prompts",
        code = format_args!("{code:#x}"),
        a,
        b,
        number,
        in_wheel = events::capture().wheel,
        vehicle_wheel = events::vehicle_wheel_up(),
        "prompts: a prompt asks its picture"
    );
}

// Choose while the maker still names the action. Picture 18 alone
// also appears on unrelated axes, including aircraft pitch.
fn lift_prompt(code: u32, a: u8, b: u8, action: Option<u32>) -> bool {
    code == 0x3011 && (a | b) & 1 == 0 && action == Some(0x8a81_c00c)
}

// The excavator arm and forklift forks rise on negative Y. Only draw
// these named keys when the active bindings drive the matching halves.
fn lift_keys(keys: (Option<u32>, Option<u32>)) -> bool {
    let (negative, positive) = keys;
    negative.and_then(events::key_token) == Some("Ctrl") && positive.and_then(events::key_token) == Some("Shift")
}

// The frontend uses the D-pad for categories and the right stick for the text alongside
// them. Wheel notches step the categories. Num8 and Num5 drive the two halves of right Y.
fn scroll_token(route: events::Capture, action: Option<u32>) -> Option<&'static str> {
    if route.menu && !route.map && action == Some(0xd085_019c) {
        Some("<SCROLL>")
    } else if (route.wheel && route.vehicle) || !route.minigame() {
        Some("<WHEELUD>")
    } else {
        None
    }
}

fn icon_number_inner(code: u32, a: u8, b: u8, action: Option<u32>) -> i32 {
    let picture = title_icon(code, a, b);
    if !art_active() {
        return picture.unwrap_or(-1);
    }
    if lift_prompt(code, a, b, action)
        && lift_keys(events::vehicle_stick_keys(code))
        && let Some(cap) = cap("<LIFT>")
    {
        return cap;
    }
    let route = events::capture();
    let whole = (a | b) & 1 == 0;
    if code == 0x3013 && whole
        && let Some(cap) = scroll_token(route, action).and_then(cap)
    {
        return cap;
    }
    let vk = code >> 16;
    if vk != 0 && code & 0xffff == 0x30ff {
        // On a weapon wheel a hat's WEAR STYLE shows the keys that change it (1 / 2). That cap is
        // not remembered against this stand-in: on a controller it would resolve to the menu
        // up / down's pad source (review of #1724).
        if let Some(style) = events::wheel_style_prompt_key(vk) {
            return key_cap_for_vk(style).unwrap_or(-1);
        }
        let vk = if route.map { action.and_then(events::map_option_key).unwrap_or(vk) } else { vk };
        let shown = key_cap_for_vk(events::prompt_key(vk));
        if let Some(cap) = shown {
            remember_cap_key(cap as u32, vk);
        }
        return shown.unwrap_or(-1);
    }
    if let Some(live) = picture.filter(|&p| u32::try_from(p).is_ok_and(is_live)) {
        return live;
    }
    if let Some(shown) = picture.and_then(pressed_art).or_else(|| live_key_cap(code, a, b)) {
        return shown;
    }
    if matches!(code, 0x3012 | 0x3013) && whole && let Some(cap) = lock_on_cap() {
        return cap;
    }
    if matches!(code, 0x3010..=0x3013) && whole {
        return picture.unwrap_or(-1);
    }
    match unbound_cap().filter(|_| picture.is_some()) {
        Some(cap) => {
            log_unbound("icon", cap, code, a, b);
            cap
        }
        None => picture.unwrap_or(-1),
    }
}

/// Logs a prompt that fell back to the unbound cap ("?"), once per source, picture and action,
/// while `dev.rico.listen` (or the diagnostics feature) is on. The action and the source's
/// active actions name the binding the prompt is missing.
pub(crate) fn log_unbound(at: &'static str, number: i32, code: u32, a: u8, b: u8) {
    if !crate::settings::settings().rico.listen && !cfg!(feature = "diagnostics") {
        return;
    }
    let asked = action::source_action(code, a, b).or_else(|| action::asking().map(|(id, _)| id));
    let id = asked.unwrap_or(0);
    static SEEN: pengvin_probe::Mutex<Vec<(u32, u8, u8, i32, u32)>> = pengvin_probe::Mutex::new(Vec::new());
    {
        let mut seen = SEEN.lock().unwrap_or_else(|p| p.into_inner());
        if seen.len() >= 512 || seen.contains(&(code, a, b, number, id)) {
            return;
        }
        seen.push((code, a, b, number, id));
    }
    tracing::warn!(
        target: "prompts",
        at,
        code = format_args!("{code:#x}"),
        a,
        b,
        number,
        action = ?asked.map(|id| format!("{id:08x}")),
        actions = %events::audit_text(&events::audit_source(code)).join(" "),
        pad_in_use = events::pad_first(),
        "prompts: a prompt is the unbound cap (?); its source's actions name the binding it lacks"
    );
}

fn icon_number(name: &[u8]) -> Option<u32> {
    let digits = name.get(name.iter().rposition(|&byte| byte == b'_')? + 1..)?;
    if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    std::str::from_utf8(digits).ok()?.parse().ok()
}

fn still_shapes(sprite: &Sprite) -> Option<Vec<(gfx::Depth, u16)>> {
    let mut placed: Vec<_> = sprite
        .placements
        .iter()
        .map(|placement| match placement.change {
            Change::Place(character) if placement.frame == 0 => Some((placement.depth, character)),
            _ => None,
        })
        .collect::<Option<_>>()?;
    placed.sort_unstable();
    Some(placed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    NotIconMovie,
    Unreadable,
    NothingDrawn,
}

pub(crate) fn key_caps_with_art(bytes: &[u8], text: &dyn art::TextFonts) -> Result<Vec<u8>, Refusal> {
    let movie = Movie::parse(bytes).ok_or(Refusal::NotIconMovie)?;
    let classes = movie.classes().ok_or(Refusal::NotIconMovie)?;
    let numbers: Vec<_> = classes.iter().filter_map(|&(sprite, name)| Some((sprite, icon_number(name)?))).collect();
    let mut seen = HashSet::new();
    let mut wanted = HashSet::new();
    for &(sprite, number) in &numbers {
        if matches!(number, 4..=39 | 58 | 59) && seen.insert(number) {
            wanted.insert(sprite);
        }
    }
    if seen.len() < FEWEST_ICONS || ![30, 31, 32, 33].iter().all(|n| seen.contains(n)) {
        return Err(Refusal::NotIconMovie);
    }
    if movie.defines_buttons() {
        return Err(Refusal::Unreadable);
    }
    let sprites = movie.sprites().ok_or(Refusal::Unreadable)?;
    let timeline = movie.timeline().ok_or(Refusal::Unreadable)?;
    if sprites.iter().flat_map(|sprite| &sprite.placements).chain(&timeline).any(|p| p.change == Change::Unread) {
        return Err(Refusal::Unreadable);
    }
    let mut originals = HashMap::new();
    let mut icons = 0;
    for sprite in &sprites {
        let placed = originals.entry(sprite.id).or_insert_with(|| still_shapes(sprite));
        if wanted.remove(&sprite.id) && placed.as_ref().is_some_and(|shapes| {
            shapes.len() >= 2 && shapes.windows(2).all(|pair| pair[0].0 != pair[1].0)
        }) {
            icons += 1;
        }
    }
    if icons < FEWEST_ICONS {
        return Err(Refusal::NotIconMovie);
    }
    let prefix = classes.iter().find_map(|(_, name)| {
        let name = std::str::from_utf8(name).ok()?;
        let at = name.rfind("Main_Button_")?;
        Some(name[..at + "Main_Button_".len()].to_owned())
    });
    let drawn = icon_art(&movie, &numbers, &originals, prefix, text).map_err(|why| {
        tracing::warn!(why, "prompts: key-cap art not drawn");
        Refusal::NothingDrawn
    })?;
    tracing::info!(bytes = drawn.len(), "prompts: key-cap art drawn into the icon movie");
    Ok(drawn)
}

struct Built {
    taken: HashSet<u16>,
    next: u16,
    prefix: String,
    shapes: Vec<gfx::ShapeBody>,
    add: Vec<gfx::NewIcon>,
}

impl Built {
    fn id(&mut self) -> Result<u16, &'static str> {
        while self.taken.contains(&self.next) {
            self.next = self.next.checked_add(1).ok_or("ids")?;
        }
        let id = self.next;
        self.next = self.next.checked_add(1).ok_or("ids")?;
        Ok(id)
    }

    fn draw(&mut self, layers: Vec<([u8; 4], Vec<Contour>)>) -> Option<Vec<u16>> {
        let mut drawn = Vec::new();
        for (colour, contours) in layers {
            let id = self.id().ok()?;
            drawn.push((id, gfx::shape(id, colour, &contours)?));
        }
        let (ids, shapes): (Vec<u16>, Vec<_>) = drawn.into_iter().unzip();
        self.shapes.extend(shapes);
        Some(ids)
    }

    fn icon(&mut self, number: u32, shapes: Vec<u16>, sprite: Option<u16>, live: bool) -> Result<(), &'static str> {
        let sprite = match sprite {
            Some(sprite) => sprite,
            None => self.id()?,
        };
        self.add.push(gfx::NewIcon { class: format!("{}{number}", self.prefix), sprite, shapes, live });
        Ok(())
    }
}

type Painter = fn(u32, &dyn art::TextFonts) -> Option<Vec<([u8; 4], Vec<Contour>)>>;

fn icon_art(
    movie: &Movie<'_>,
    numbers: &[(u16, u32)],
    originals: &HashMap<u16, Option<Vec<(gfx::Depth, u16)>>>,
    prefix: Option<String>,
    text: &dyn art::TextFonts,
) -> Result<Vec<u8>, &'static str> {
    let prefix = prefix.ok_or("no icon classes")?;
    let mut built = Built { taken: movie.character_ids(), next: 20_000, prefix, shapes: Vec::new(), add: Vec::new() };
    let mut drawn = Drawn::default();
    let mut replace: HashMap<u16, Vec<u16>> = HashMap::new();
    let mut wrappers: HashMap<u32, u16> = HashMap::new();
    let mut kept = Vec::new();
    for &(sprite, number) in numbers {
        let Some(meant) = meaning(number) else {
            continue;
        };
        let (art, label) = match meant {
            Meaning::Art(name) => (art::find(name).ok_or("art missing")?, None),
            Meaning::Key(token) => art::for_token(token).ok_or("no art for a key")?,
        };
        match art::render(art, label, text).and_then(|layers| built.draw(layers)) {
            Some(ids) => {
                built.icon(KEY_ART_BASE + number, ids, None, false)?;
                drawn.redrawn.push(number);
                let wrapper = built.id()?;
                wrappers.insert(number, wrapper);
                replace.insert(sprite, vec![wrapper]);
            }
            None => kept.push(number),
        }
        if let Some(Some(original)) = originals.get(&sprite) {
            built.icon(CONTROLLER_BASE + number, original.iter().map(|&(_, shape)| shape).collect(), None, false)?;
        }
    }
    if replace.is_empty() {
        return Err("no title icon drawn");
    }
    let mut missing = Vec::new();
    for (at, token) in KEY_CAPS.iter().enumerate() {
        let number = KEY_CAP_BASE + at as u32;
        let drawing = art::for_token(token).and_then(|(art, label)| art::render(art, label, text));
        let Some(ids) = drawing.and_then(|layers| built.draw(layers)) else {
            missing.push(*token);
            continue;
        };
        // Some lists place the class directly. Give it the same live child
        // as the title's button classes and keep the drawing separate.
        let wrapper = built.id()?;
        wrappers.insert(number, wrapper);
        built.icon(number, vec![wrapper], None, false)?;
        built.icon(CAP_ART_BASE + number, ids, None, false)?;
        drawn.keys.push(number);
    }
    if !missing.is_empty() || !kept.is_empty() {
        tracing::warn!(?missing, pad_pictures_kept = ?kept, "prompts: key caps not drawn (no art or no glyph)");
    }
    let pads: [(u32, &mut Vec<u32>, Painter); 3] = [
        (PLAYSTATION_BASE, &mut drawn.sony, playstation::art),
        (NINTENDO_BASE, &mut drawn.switch, playstation::nintendo_art),
        (STEAM_BASE, &mut drawn.steam, playstation::steam_art),
    ];
    for (base, pictures, paint) in pads {
        for number in playstation::PICTURES {
            let painted = paint(number, text).filter(|_| numbers.iter().any(|&(_, n)| n == number));
            let Some(ids) = painted.and_then(|layers| built.draw(layers)) else {
                continue;
            };
            built.icon(base + number, ids, None, false)?;
            pictures.push(number);
        }
    }
    let mut live: Vec<u32> = numbers
        .iter()
        .map(|&(_, n)| n)
        .filter(|&n| n < KEY_CAP_BASE && !kept.contains(&n))
        .chain(drawn.keys.iter().copied())
        .collect();
    live.sort_unstable();
    live.dedup();
    for &number in &live {
        built.icon(LIVE_BASE + number, Vec::new(), wrappers.get(&number).copied(), true)?;
    }
    let frames = replace.keys().find_map(|&id| movie.sprite_frames(id)).unwrap_or(1);
    let out = gfx::draw_icons(movie, &built.shapes, &replace, &built.add, frames)
        .ok_or("the movie could not be rewritten")?;
    tracing::info!(
        title_icons = replace.len(),
        added = built.add.len(),
        "prompts: icons by meaning, key caps from 100, controller originals from 600"
    );
    drawn.live = live;
    drawn.redrawn.sort_unstable();
    if let Ok(mut held) = DRAWN.write() {
        *held = Some(drawn);
    }
    Ok(out)
}

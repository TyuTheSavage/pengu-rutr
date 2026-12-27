//! The title subscribes its event buffer (`+0x41c94d0`) to the first pad and none to the keyboard (registry slot 0); each RAGE device keeps a null-terminated subscriber list `{object, handler, next}` at `device+8`.

pub mod controls;
mod drill;
mod exclusive;
mod listen;
mod partial;
mod screen;
mod typing;

pub use partial::{
    BINDING as PARTIAL_PRESS, Row as PartialPressRow, View as PartialPressView, scroll as partial_press_scroll,
    view as partial_press_view,
};
pub use screen::{Capture, capture};
pub use typing::{View as TypingView, view as typing_view};
pub(crate) use typing::{left as typing_left, on as typing_on, screen as typing_screen_up};

use pengvin_linux::title;
use pengvin_probe::{Mutex, MutexGuard};
use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::Ordering::{self, Relaxed};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize};
use std::time::{Duration, Instant};

const KEYBOARD_SLOT: usize = 0x9ab_14c8;
const PAD_SLOT: usize = 0x9ab_14d0;
const BUFFER_HANDLER: usize = 0x41c_94d0;
const BUFFER_COUNT: usize = 0x26b8;
const PAD_INDEX: u32 = 1;

type Handler = unsafe extern "win64" fn(*mut c_void, *const Event);
type Sources = Vec<(u32, bool, f32)>;
type WheelHold = Option<(u32, Instant, Duration)>;

macro_rules! first {
    ($n:expr) => {{
        static SAID: AtomicU64 = AtomicU64::new(0);
        SAID.fetch_add(1, Relaxed) < $n
    }};
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|p| p.into_inner())
}

fn base() -> usize {
    IMAGE.load(Relaxed)
}

fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    (START.get_or_init(Instant::now).elapsed().as_millis() as u64).max(1)
}

/// The title asked for a trigger's prompt picture: the typing test's screen is drawing it.
pub(crate) fn note_trigger_prompt() {
    typing::note_prompt(now_ms());
}

// RAGE event wire layout: `source = code << 8 | device`, `kind`: 7 pressed / 11 released / 3 axis.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Event {
    source: u32,
    kind: u32,
    extra: u32,
    value: f32,
}

impl Event {
    fn pad(source: u32, kind: u32, value: f32) -> Self {
        Self { source: source << 8 | PAD_INDEX, kind, extra: 0, value }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Relay {
    object: usize,
    handler: Handler,
}

impl Relay {
    fn forward(self, event: *const Event) {
        // SAFETY: the title's event buffer handler with its own object; it locks object+8 itself
        // before appending.
        unsafe { (self.handler)(self.object as *mut c_void, event) };
    }

    fn send(self, source: u32, kind: u32, value: f32) {
        let event = Event::pad(source, kind, value);
        controls::sent(&event);
        self.forward(&event);
    }

    fn emit(self) -> impl FnMut(u32, u32, f32) {
        move |source, kind, value| self.send(source, kind, value)
    }
}

static RELAY: Mutex<Option<Relay>> = Mutex::new(None);

fn relay_target() -> Option<Relay> {
    *lock(&RELAY)
}

/// Sent at once, on their own, any of these put up the title's "controller disconnected" screen
/// within 50 ms, and it stayed while the key was held. A key's own pad event followed by the key's
/// event never did: they wait for the next key event and go ahead of it.
static PENDING: Mutex<Vec<Event>> = Mutex::new(Vec::new());

fn queue(source: u32, kind: u32, value: f32) {
    lock(&PENDING).push(Event::pad(source, kind, value));
}

fn flush(event: &Event) {
    if event.kind == 11 {
        if event.source >> 8 == ESC {
            ESC_SPENT.store(false, Relaxed);
        }
        let _held = lock(&HELD);
        lock(&DOWN).retain(|&key| key != event.source >> 8);
    }
    let events = std::mem::take(&mut *lock(&PENDING));
    if let Some(me) = relay_target() {
        for event in &events {
            controls::sent(event);
            me.forward(event);
        }
    }
}

unsafe extern "win64" fn relay(me: *mut c_void, event: *const Event) {
    // SAFETY: `me` is our leaked `Relay`; `event` the title's, for this call.
    let (me, e) = unsafe { (*me.cast::<Relay>(), *event) };
    controls::input(e.source >> 8, e.kind);
    flush(&e);
    static MENU_WAS_OPEN: AtomicBool = AtomicBool::new(false);
    let menu_open = SETTINGS_MENU_OPEN.load(Relaxed);
    if MENU_WAS_OPEN.swap(menu_open, Relaxed) != menu_open && menu_open {
        release_all_held(true);
    }
    if menu_open {
        return;
    }
    let key = e.source >> 8;
    if e.kind == 7 {
        keys_used();
        flush_pending_reorder_if_owner();
    }
    if !(typing::on() && quits_minigame(key)) && typing::key(e.kind, key) {
        return;
    }
    translate(me, &e);
    if !cfg!(feature = "diagnostics") {
        me.forward(event);
        return;
    }
    static SEEN: AtomicU64 = AtomicU64::new(0);
    static TAKEN: AtomicU64 = AtomicU64::new(0);
    let n = SEEN.fetch_add(1, Relaxed) + 1;
    let count = (me.object + BUFFER_COUNT) as *const u16;
    // SAFETY: the buffer object's count; read without its lock, for the log only.
    let before = unsafe { count.read_volatile() };
    me.forward(event);
    // SAFETY: as above.
    let took = unsafe { count.read_volatile() } != before;
    let taken = if took { TAKEN.fetch_add(1, Relaxed) + 1 } else { TAKEN.load(Relaxed) };
    if n <= 64 || n.is_power_of_two() {
        tracing::info!(target: "keyboard_events", n, taken, took, source = format_args!("{:#x}", e.source), key = format_args!("{key:#x}"), kind = e.kind, value = e.value, "keyboard event to the title's buffer");
    }
}

pub(crate) const fn joaat(name: &str) -> u32 {
    let bytes = name.as_bytes();
    let mut h: u32 = 0;
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i].to_ascii_lowercase();
        h = h.wrapping_add(c as u32);
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
        i += 1;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

fn action_id(name: &str) -> u32 {
    match name.strip_prefix("0x") {
        Some(hex) => u32::from_str_radix(hex, 16).unwrap_or(0),
        None => joaat(name),
    }
}

const KEYS: [(u32, &str, &str); 49] = [
    (0x08, "backspace", "<BKSP>"),
    (0x09, "tab", "Tab"),
    (0x0d, "enter", "<ENTER>"),
    (0x10, "", "Shift"),
    (0x11, "", "Ctrl"),
    (0x12, "", "Alt"),
    (0x14, "capslock", "Caps"),
    (0x1b, "esc", "Esc"),
    (0x20, "space", "<SPACE>"),
    (0x21, "pageup", "PgUp"),
    (0x22, "pagedown", "PgDn"),
    (0x23, "end", "End"),
    (0x24, "home", "Home"),
    (0x25, "arrowleft", "<LEFT>"),
    (0x26, "arrowup", "<UP>"),
    (0x27, "arrowright", "<RIGHT>"),
    (0x28, "arrowdown", "<DOWN>"),
    (0x2d, "insert", "Ins"),
    (0x2e, "delete", "Del"),
    (0x6a, "", "Num *"),
    (0x6b, "", "Num +"),
    (0x6d, "", "Num -"),
    (0x6e, "", "Num ."),
    (0x6f, "", "Num /"),
    (0x7c, "leftclick", "<LMB>"),
    (0x7d, "rightclick", "<RMB>"),
    (0x7e, "middleclick", "<MMB>"),
    (0x7f, "mouse4", "Mouse4"),
    (0x80, "mouse5", "Mouse5"),
    (0x81, "wheelup", "<WHEELUP>"),
    (0x82, "wheeldown", "<WHEELDOWN>"),
    (0xa0, "shift", "Shift"),
    (0xa1, "rightshift", "Shift"),
    (0xa2, "ctrl", "Ctrl"),
    (0xa3, "rightctrl", "Ctrl"),
    (0xa4, "alt", "Alt"),
    (0xa5, "rightalt", "Alt"),
    (0xba, "semicolon", ";"),
    (0xbb, "equals", "="),
    (0xbc, "comma", ","),
    (0xbd, "minus", "-"),
    (0xbe, "period", "."),
    (0xbf, "slash", "/"),
    (0xc0, "backquote", "`"),
    (0xdb, "leftbracket", "["),
    (0xdc, "backslash", "\\"),
    (0xdd, "rightbracket", "]"),
    (0xde, "quote", "'"),
    (0xf0, "", "<MOUSE>"),
];

fn key_code(name: &str) -> Option<u32> {
    let name = name.trim();
    if let Some(&(vk, ..)) = KEYS.iter().find(|k| !k.1.is_empty() && k.1.eq_ignore_ascii_case(name)) {
        return Some(vk);
    }
    let up = name.to_ascii_uppercase();
    if let [c] = up.as_bytes()
        && c.is_ascii_alphanumeric()
    {
        return Some(u32::from(*c));
    }
    let number = |prefix: &str, range: std::ops::RangeInclusive<u32>| {
        up.strip_prefix(prefix).and_then(|n| n.parse::<u32>().ok()).filter(|n| range.contains(n))
    };
    number("F", 1..=12).map(|f| 0x6f + f).or_else(|| number("NUMPAD", 0..=9).map(|d| 0x60 + d))
}

pub(crate) fn key_token(vk: u32) -> Option<&'static str> {
    const ALNUM: &str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    const FKEYS: [&str; 12] = ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12"];
    const NUMPAD: [&str; 10] =
        ["Num 0", "Num 1", "Num 2", "Num 3", "Num 4", "Num 5", "Num 6", "Num 7", "Num 8", "Num 9"];
    let alnum = |at: u32| &ALNUM[at as usize..at as usize + 1];
    Some(match vk {
        0x30..=0x39 => alnum(vk - 0x30),
        0x41..=0x5a => alnum(vk - 0x41 + 10),
        0x60..=0x69 => NUMPAD[(vk - 0x60) as usize],
        // F13–F17 (0x7c–0x80) are the mouse buttons in the native input, not keys.
        0x70..=0x7b => FKEYS[(vk - 0x70) as usize],
        _ => KEYS.iter().find(|k| k.0 == vk)?.2,
    })
}

/// The pad source a `PAD_…` name in the binds file stands for.
fn pad_button(name: &str) -> Option<u32> {
    const NAMES: [&str; 16] = [
        "DPAD_UP", "DPAD_RIGHT", "DPAD_DOWN", "DPAD_LEFT", "TRIANGLE", "CIRCLE", "CROSS", "SQUARE",
        "L1", "L2", "L3", "R1", "R2", "R3", "VIEW", "OPTIONS",
    ];
    let name = name.strip_prefix("PAD_")?;
    NAMES.iter().position(|known| *known == name).map(|at| 0x3000 + at as u32)
}

pub const MOVEMENT: [(&str, &str); 4] =
    [("MOVE_FORWARD", "W"), ("MOVE_BACK", "S"), ("MOVE_LEFT", "A"), ("MOVE_RIGHT", "D")];

pub(crate) const MOVE_DEFAULTS: [u32; 4] = [0x57, 0x53, 0x41, 0x44];

static MOVE_KEYS: [AtomicU32; 4] =
    [AtomicU32::new(0x57), AtomicU32::new(0x53), AtomicU32::new(0x41), AtomicU32::new(0x44)];

pub(crate) fn movement(name: &str) -> Option<usize> {
    MOVEMENT.iter().position(|(known, _)| *known == name)
}

pub(crate) fn move_keys() -> [u32; 4] {
    MOVE_KEYS.each_ref().map(|key| key.load(Relaxed))
}

fn move_direction(key: u32) -> Option<usize> {
    move_keys().iter().position(|&bound| bound == key)
}

pub fn move_key(key: u8) -> bool {
    move_direction(u32::from(key)).is_some()
}

fn is_placed(action: &str) -> bool {
    movement(action).is_some() || action == PARTIAL_PRESS.0
}

fn placement<'a>(moves: &'a mut [u32; 4], partial: &'a mut u32, action: &str) -> Option<&'a mut u32> {
    match movement(action) {
        Some(direction) => Some(&mut moves[direction]),
        None => (action == PARTIAL_PRESS.0).then_some(partial),
    }
}

fn placed_keys(text: &str) -> ([u32; 4], u32) {
    let (mut moves, mut partial) = (MOVE_DEFAULTS, partial::KEY);
    for line in text.lines().map(|line| line.split('#').next().unwrap_or("")) {
        let Some((name, key)) = line.split_once('=') else { continue };
        let Some(slot) = placement(&mut moves, &mut partial, name.trim()) else { continue };
        match key_code(key) {
            Some(vk) => *slot = vk,
            None => tracing::warn!(target: "keyboard_events", key = key.trim(), name = name.trim(), "key binds: unknown key name"),
        }
    }
    (moves, partial)
}

fn swapped(vk: u32, a: u32, b: u32) -> u32 {
    if vk == a {
        b
    } else if vk == b {
        a
    } else {
        vk
    }
}

fn rekeyed(vk: u32, keys: [u32; 4]) -> u32 {
    if let Some(direction) = MOVE_DEFAULTS.iter().position(|&default| default == vk) {
        keys[direction]
    } else if let Some(direction) = keys.iter().position(|&bound| bound == vk) {
        MOVE_DEFAULTS[direction]
    } else {
        vk
    }
}

/// A native keys line written "-ACTION" drives that axis action on its negative half (W and A on the
/// movement axes, whose pad binding is the whole stick).
#[derive(Clone, Debug, PartialEq)]
struct Line {
    key: u32,
    play: Vec<u32>,
    menu: Vec<u32>,
    negated: Vec<u32>,
}

impl Line {
    fn actions(&self, in_menu: bool) -> Vec<u32> {
        if in_menu {
            self.menu.iter().chain(&self.play).copied().collect()
        } else {
            self.play.clone()
        }
    }

    fn signed(&self, id: u32, mut sources: Sources) -> Sources {
        if self.negated.contains(&id) {
            for source in sources.iter_mut().filter(|s| s.1) {
                source.2 = -source.2;
            }
        }
        sources
    }

    fn press(&self, route: Capture) -> Option<(u32, Sources)> {
        resolve_active_sources(&self.actions(route.menu))
            .map(|(id, sources)| (id, self.signed(id, sources)))
            .or_else(|| scripted_move(route, free_move_stick(self.key), active_actions))
    }
}

static KEY_MAP: Mutex<Vec<Line>> = Mutex::new(Vec::new());

fn native_line(key: u32) -> Option<Line> {
    lock(&KEY_MAP).iter().find(|line| line.key == key).cloned()
}

fn action_ids<'a>(names: impl Iterator<Item = &'a str>) -> Vec<u32> {
    names
        .map(str::trim)
        .filter(|a| !a.is_empty())
        .map(|a| action_id(a.strip_prefix('-').unwrap_or(a)))
        .filter(|&id| id != 0)
        .collect()
}

fn parse_native_keys(text: &str) -> Vec<Line> {
    text.lines()
        .filter_map(|l| {
            let (key, actions) = l.split('#').next()?.split_once('=')?;
            let (play, menu) = actions.split_once('|').unwrap_or((actions, ""));
            let negated = action_ids(actions.split([',', '|']).filter_map(|a| a.trim().strip_prefix('-')));
            let line = Line { key: key_code(key)?, play: action_ids(play.split(',')), menu: action_ids(menu.split(',')), negated };
            (!line.play.is_empty() || !line.menu.is_empty()).then_some(line)
        })
        .collect()
}

fn moved(map: Vec<Line>, keys: [u32; 4]) -> Vec<Line> {
    let (moves, rest): (Vec<Line>, Vec<Line>) =
        map.into_iter().partition(|line| MOVE_DEFAULTS.contains(&line.key));
    let mut out: Vec<Line> =
        moves.into_iter().map(|line| Line { key: rekeyed(line.key, keys), ..line }).collect();
    for line in rest {
        let key = rekeyed(line.key, keys);
        if !out.iter().any(|taken| taken.key == key) {
            out.push(Line { key, ..line });
        }
    }
    out
}

#[derive(Default)]
struct KeyProfile {
    by_key: Vec<(u32, Vec<u32>)>,
    by_action: Vec<(u32, Vec<u32>)>,
    conditions: Vec<(u32, u32, [u64; 4])>,
    homes: Vec<(u32, u32)>,
    buttons: Vec<(u32, u32)>,
    direct: Vec<(u32, u32)>,
}

impl KeyProfile {
    fn bind(&mut self, key: u32, action: u32) {
        fn add(lines: &mut Vec<(u32, Vec<u32>)>, id: u32, value: u32) {
            match lines.iter_mut().find(|(k, _)| *k == id) {
                Some((_, list)) if !list.contains(&value) => list.push(value),
                Some(_) => {}
                None => lines.push((id, vec![value])),
            }
        }
        add(&mut self.by_key, key, action);
        add(&mut self.by_action, action, key);
    }

    fn hold_wheel_open(&mut self) {
        for vk in self.keys(OPEN_WHEEL_ACTION).to_vec() {
            for id in KEEP_WHEEL_OPEN {
                self.bind(vk, id);
            }
        }
    }

    fn unbind(&mut self, key: u32, action: u32) {
        for (lines, id, value) in [(&mut self.by_key, key, action), (&mut self.by_action, action, key)] {
            if let Some((_, list)) = lines.iter_mut().find(|(k, _)| *k == id) {
                list.retain(|&held| held != value);
            }
        }
    }

    fn part_window_from_door(&mut self) {
        let shared: Vec<u32> = self.keys(SMASH_WINDOW).iter().copied().filter(|key| self.keys(ENTER).contains(key)).collect();
        if shared.is_empty() || self.keys(ENTER).contains(&DOOR_KEY) {
            return;
        }
        for key in shared {
            self.unbind(key, SMASH_WINDOW);
        }
        self.bind(DOOR_KEY, SMASH_WINDOW);
    }

    fn keys(&self, action: u32) -> &[u32] {
        self.by_action.iter().find(|(id, _)| *id == action).map_or(&[], |(_, keys)| keys)
    }

    fn actions(&self, key: u32) -> &[u32] {
        self.by_key.iter().find(|(vk, _)| *vk == key).map_or(&[], |(_, ids)| ids)
    }

    // A binding alone cannot start the weapon wheel's grace period. While casting, the title
    // disables the opener and the provisional wheel would swallow the next trigger press.
    fn wheel_action(&self, key: u32, on: impl Fn(u32) -> bool) -> Option<u32> {
        self.by_action.iter().find_map(|&(id, ref keys)| {
            (WHEEL_ACTIONS.contains(&id) && keys.contains(&key) && (id != OPEN_WHEEL_ACTION || on(id))).then_some(id)
        })
    }

    fn count(&self) -> usize {
        self.by_key.iter().map(|(_, ids)| ids.len()).sum()
    }

    fn condition(&self, stand_in: u32) -> Option<&(u32, u32, [u64; 4])> {
        self.conditions.iter().find(|c| c.1 == stand_in)
    }
}

static PROFILE: OnceLock<KeyProfile> = OnceLock::new();

fn profile() -> &'static KeyProfile {
    static EMPTY: std::sync::LazyLock<KeyProfile> = std::sync::LazyLock::new(KeyProfile::default);
    PROFILE.get().unwrap_or_else(|| &EMPTY)
}

pub(crate) type DeepKeys = (Vec<(u32, Vec<u32>)>, [u32; 4], u32);

pub(crate) fn parse_deep_binds(spec: &str) -> Result<DeepKeys, String> {
    let mut keys: Vec<(u32, Vec<u32>)> = Vec::new();
    let (mut moves, mut partial) = (MOVE_DEFAULTS, partial::KEY);
    for bind in spec.split(';').filter(|bind| !bind.trim().is_empty()) {
        let (key, actions) = bind
            .split_once('=')
            .ok_or_else(|| format!("`{bind}` is not KEY=ACTION,ACTION"))?;
        let vk = key_code(key).ok_or_else(|| format!("`{}` is not a key", key.trim()))?;
        let mut ids = Vec::new();
        let mut placed = false;
        for a in actions.split(',').map(str::trim).filter(|a| !a.is_empty()) {
            if let Some(slot) = placement(&mut moves, &mut partial, a) {
                *slot = vk;
                placed = true;
                continue;
            }
            ids.push(match a.strip_prefix("0x") {
                Some(hex) => u32::from_str_radix(hex, 16).ok().ok_or_else(|| format!("`{a}` is not an action"))?,
                None if a.starts_with("INPUT_") => joaat(a),
                None => joaat(&format!("INPUT_{a}")),
            });
        }
        if ids.is_empty() {
            if placed {
                continue;
            }
            return Err(format!("`{bind}` names no action"));
        }
        match keys.iter_mut().find(|(key, _)| *key == vk) {
            Some((_, saved)) => saved.extend(ids),
            None => keys.push((vk, ids)),
        }
    }
    Ok((keys, moves, partial))
}

/// A key's conditions: "K unless A + B" (blocked while any is active), "K if A + B" (only while all
/// are), or both, "K if A unless B". "exclusive A" is A held exclusive by a screen, not A active.
/// Up to four in all; None without one.
fn conditions(key: &str) -> Option<(&str, [u64; 4])> {
    let (rest, unless) = key.split_once(" unless ").map_or((key, None), |(k, c)| (k, Some(c)));
    let (k, when) = rest.split_once(" if ").map_or((rest, None), |(k, c)| (k, Some(c)));
    if unless.is_none() && when.is_none() {
        return None;
    }
    let id_of = |term: &str| {
        let marks = [("exclusive ", EXCLUSIVE_MARK), ("shown ", SHOWN_CONDITION_MARK), ("prompt ", PROMPT_CONDITION_MARK)];
        let (name, mark) = marks
            .into_iter()
            .find_map(|(prefix, mark)| Some((term.strip_prefix(prefix)?.trim(), mark)))
            .unwrap_or((term, 0));
        u64::from(action_id(name)) | mark
    };
    let terms = [(when, IF_MARK), (unless, 0)].into_iter().flat_map(|(text, mark)| {
        text.unwrap_or_default().split('+')
            .map(str::trim)
            .filter(|n| !n.is_empty())
            .map(move |n| id_of(n) | mark)
    });
    let mut ids = [0u64; 4];
    for (slot, id) in ids.iter_mut().zip(terms) {
        *slot = id;
    }
    Some((k.trim(), ids))
}

#[derive(Clone, Copy)]
enum Suffix {
    Plain,
    Own,
    Button,
    Direct,
    When([u64; 4]),
}

/// A key of a binds line and how it is written: "K!" (an input of its own), "K^" (the action's pad
/// button), "K@" (that button at once) or with conditions.
fn bind_key(part: &str) -> (&str, Suffix) {
    for (mark, suffix) in [('!', Suffix::Own), ('^', Suffix::Button), ('@', Suffix::Direct)] {
        if let Some(key) = part.strip_suffix(mark) {
            return (key.trim(), suffix);
        }
    }
    match conditions(part) {
        Some((key, ids)) => (key, Suffix::When(ids)),
        None => (part, Suffix::Plain),
    }
}

pub struct Binding<'a> {
    pub action: &'a str,
    pub key: &'a str,
    pub qualifier: &'a str,
    pub range: std::ops::Range<usize>,
}

pub fn bindings(text: &str) -> Result<Vec<Binding<'_>>, String> {
    let mut bindings = Vec::new();
    for (index, row) in text.lines().enumerate() {
        let line = row.split('#').next().unwrap_or_default().trim();
        if line.is_empty() { continue; }
        let invalid = || format!("Invalid key binding on line {}.", index + 1);
        let (action, keys) = line.split_once('=').ok_or_else(invalid)?;
        let action = action.trim();
        let single = pad_button(action).is_some() || is_placed(action);
        if action.is_empty() || (action.starts_with("PAD_") && !single)
            || action.strip_prefix("0x").is_some_and(|hex| u32::from_str_radix(hex, 16).unwrap_or(0) == 0)
        {
            return Err(invalid());
        }
        if keys.trim_matches(|c: char| c == ',' || c.is_whitespace()).is_empty() {
            return Err(invalid());
        }
        for part in keys.split(',').map(str::trim).filter(|part| !part.is_empty()) {
            let key = if single { keys.trim() } else { bind_key(part).0 };
            if key_code(key).is_none() {
                return Err(format!("Unknown key on line {}: {}", index + 1, key.chars().take(40).collect::<String>()));
            }
            let start = key.as_ptr() as usize - text.as_ptr() as usize;
            bindings.push(Binding { action, key, qualifier: part[key.len()..].trim(), range: start..start + key.len() });
        }
    }
    if bindings.is_empty() { return Err("No key bindings found.".into()); }
    Ok(bindings)
}

fn parse_key_binds_file(text: &str, natives: &[Line]) -> KeyProfile {
    let mut result = KeyProfile::default();
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        let Some((action, keys)) = line.split_once('=') else {
            continue;
        };
        let action = action.trim();
        if is_placed(action) {
            continue;
        }
        if let Some(source) = pad_button(action) {
            match key_code(keys) {
                Some(vk) => result.homes.push((source, vk)),
                None => tracing::warn!(target: "keyboard_events", key = keys.trim(), action, "key binds: unknown key name"),
            }
            continue;
        }
        let id = action_id(action);
        if id == 0 {
            continue;
        }
        for part in keys.split(',').map(str::trim).filter(|k| !k.is_empty()) {
            let (key, suffix) = match bind_key(part) {
                (key, Suffix::Button | Suffix::Direct) if key.ends_with('!') => (key[..key.len()-1].trim(), Suffix::Own),
                (key, suffix @ (Suffix::Button | Suffix::Direct)) => conditions(key)
                    .map_or((key, suffix), |(key, ids)| (key, Suffix::When(ids))),
                plain => plain,
            };
            let Some(real) = key_code(key) else {
                tracing::warn!(target: "keyboard_events", key, action, "key binds: unknown key name");
                continue;
            };
            let condition = match suffix {
                Suffix::Plain => None,
                Suffix::Own => Some([0u64; 4]),
                Suffix::When(ids) => Some(ids),
                Suffix::Button | Suffix::Direct => {
                    let lines = if matches!(suffix, Suffix::Button) { &mut result.buttons } else { &mut result.direct };
                    lines.push((real, id));
                    None
                }
            };
            let vk = match condition {
                None => real,
                Some(cond) => match result.conditions.iter().find(|c| c.0 == real && c.2 == cond) {
                    Some(c) => c.1,
                    None if result.conditions.len() < STAND_INS => {
                        let stand_in = stand_in_code(result.conditions.len() as u32);
                        result.conditions.push((real, stand_in, cond));
                        stand_in
                    }
                    None => {
                        tracing::warn!(target: "keyboard_events", key, action, "key binds: no stand-in key left, this binding is dropped");
                        continue;
                    }
                },
            };
            result.bind(vk, id);
        }
    }
    result.hold_wheel_open();
    result.part_window_from_door();
    result.homes.retain(|&(_, vk)| result.by_key.iter().any(|(k, _)| *k == vk) || natives.iter().any(|line| line.key == vk));
    result
}

const STAND_INS: usize = 36;

/// Key codes past the first 24 stand-ins: reserved or unassigned ones no keyboard sends, none in
/// the gamepad range 0xc3..=0xda.
const MORE_STAND_INS: [u32; 12] = [0x0a, 0x0b, 0x0e, 0x0f, 0x5e, 0xb8, 0xb9, 0xe8, 0x07, 0xc1, 0xc2, 0xe0];

/// The stand-in key code for the `n`th conditional or own-input binding: 0x88..=0x8f, then
/// 0x97..=0x9f, then 0x3a..=0x40, then [`MORE_STAND_INS`] (key codes no keyboard sends).
const fn stand_in_code(n: u32) -> u32 {
    if n < 8 {
        0x88 + n
    } else if n < 17 {
        0x97 + n - 8
    } else if n < 24 {
        0x3a + n - 17
    } else {
        MORE_STAND_INS[(n - 24) as usize]
    }
}

// Input system 0x14ab77b90 has count at +0x44 and array at +0x48; each 0x160-byte action has binding-list pointer at +0x08 and id at +0x128. Each binding-list entry +0x10 points to `{capacity, count, records}` (12 B `{source, second_or_0xf000, flags}`).
const ACTION_COUNT: usize = 0xab7_7bd4;
const ACTION_ARRAY: usize = 0xab7_7bd8;

/// The title's map of source state records (title 0x14ab77e80: `{u32 groups, u32 size, groups}`;
/// a group is 16 control bytes and 16 records of 0x78 bytes, the code first), looked up the way
/// title +0x5091ff0 does, without inserting.
const SOURCE_MAP: usize = 0xab7_7e80;

/// Chord/combo binding entry vtable (`0x1465B4E00`, e.g. `INPUT_SPECIAL_ABILITY` = `L3 + R3`,
/// `INPUT_SELECT_ITEM_WHEEL` = `RB + DDown`): ALL pad sources in `desc` must be held together.
const CHORD_ENTRY_VTABLE: usize = 0x65b_4e00;

// The title's own threads free and rebuild its arrays while ours walk them: read through the
// guard, 0 where nothing is mapped.
fn read8(at: usize) -> u8 {
    title::read(at).unwrap_or(0)
}

fn read32(at: usize) -> u32 {
    title::read(at).unwrap_or(0)
}

fn read(at: usize) -> usize {
    title::read(at).unwrap_or(0)
}

#[derive(Clone, Copy)]
struct ActionTable {
    array: usize,
    count: usize,
}

impl ActionTable {
    const STRIDE: usize = 0x160;

    fn read(base: usize) -> Self {
        let array = if base == 0 { 0 } else { read(base + ACTION_ARRAY) };
        let count = if array == 0 { 0 } else { read32(base + ACTION_COUNT) as usize };
        Self { array, count: count.min(0x4000) }
    }

    fn at(self, i: usize) -> Option<usize> {
        (i < self.count).then(|| self.array + i * Self::STRIDE)
    }

    fn index(self, object: usize) -> Option<usize> {
        let bytes = object.checked_sub(self.array)?;
        let i = bytes / Self::STRIDE;
        (bytes.is_multiple_of(Self::STRIDE) && i < self.count).then_some(i)
    }

    fn objects(self) -> impl Iterator<Item = usize> {
        (0..self.count).map(move |i| self.array + i * Self::STRIDE)
    }

    fn find(self, id: u32) -> usize {
        static INDEX: OnceLock<std::collections::HashMap<u32, usize>> = OnceLock::new();
        if self.count == 0 {
            return 0;
        }
        let slots = INDEX.get_or_init(|| {
            let mut slots = std::collections::HashMap::with_capacity(self.count);
            for (i, at) in self.objects().enumerate() {
                slots.entry(read32(at + 0x128)).or_insert(i);
            }
            slots
        });
        let matches = |&at: &usize| read32(at + 0x128) == id;
        slots.get(&id).and_then(|&i| self.at(i)).filter(matches)
            .or_else(|| self.objects().find(matches)).unwrap_or(0)
    }
}

pub(crate) fn find_action(id: u32) -> usize {
    ActionTable::read(base()).find(id)
}

pub(crate) fn action_active(action: usize) -> bool {
    action != 0 && read32(action + 0x158) & 2 != 0
}

fn active(id: u32) -> bool {
    action_active(find_action(id))
}

pub(crate) fn current_action(id: u32, object: usize) -> bool {
    ActionTable::read(base()).index(object).is_some() && read32(object + 0x128) == id
}

/// The source map slot of `code` (its 0x78 bytes start at the code), for `dev.rico.listen`.
fn source_slot(code: u32) -> Option<usize> {
    let map = base() + SOURCE_MAP;
    let groups = read32(map) as usize;
    let table = read(map + 8);
    if groups == 0 || table == 0 || !groups.is_power_of_two() {
        return None;
    }
    (0..groups)
        .flat_map(|g| (0..16).map(move |i| (table + g * 0x790, i)))
        .find(|&(group, i)| read8(group + i) & 0x80 == 0 && read32(group + 0x10 + i * 0x78) == code)
        .map(|(group, i)| group + 0x10 + i * 0x78)
}

fn source_actions(code: u32) -> Vec<(u32, usize)> {
    let Some(slot) = source_slot(code) else {
        return Vec::new();
    };
    let actions = ActionTable::read(base());
    let mut out = Vec::new();
    for list in [slot + 8, slot + 0x18] {
        let data = read(list + 8);
        for i in 0..(read32(list + 4) as usize).min(64) {
            if let Some(index) = title::read::<u16>(read(data + 8 * i) + 0x18)
                && let Some(action) = actions.at(usize::from(index))
            {
                out.push((read32(action + 0x128), action));
            }
        }
    }
    out
}

fn active_actions(code: u32) -> impl Iterator<Item = u32> {
    source_actions(code).into_iter().filter(|&(_, action)| action_active(action)).map(|(id, _)| id)
}

fn action_bindings(action: usize) -> impl Iterator<Item = (usize, usize)> {
    let list = if action != 0 { read(action + 8) } else { 0 };
    let count = if list != 0 { read32(action + 4) as usize } else { 0 };
    let valid = if count <= 64 { count } else { 0 };
    (0..valid).filter_map(move |i| {
        let entry = read(list + 8 * i);
        if entry == 0 { return None }
        let desc = read(entry + 0x10);
        (desc != 0).then_some((entry, desc))
    })
}

pub(crate) fn first_pad_source(action: usize) -> Option<u32> {
    let _held = lock(&REORDER_STATE.lock);
    action_bindings(action).find_map(|(_, desc)| {
        if read32(desc + 4) == 0 { return None }
        let code = read32(read(desc + 8));
        (0x3000..=0x3013).contains(&code).then_some(code)
    })
}

/// The action (its id and object) one of whose bindings has descriptor `desc`: what the title is
/// making a prompt for when it builds icons from `desc` ([`crate::prompts::action`]). Kept per
/// descriptor and checked again on each use, since the title rebuilds bindings.
pub(crate) fn action_of_descriptor(desc: usize) -> Option<(u32, usize)> {
    static KEPT: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
    if base() == 0 || desc == 0 {
        return None;
    }
    let actions = ActionTable::read(base());
    let _held = lock(&REORDER_STATE.lock);
    let owns = |&action: &usize| action_bindings(action).any(|(_, d)| d == desc);
    let cached = lock(&KEPT).iter().find(|k| k.0 == desc).copied();
    if let Some((_, action)) = cached && actions.index(action).is_some() && owns(&action) {
        return Some((read32(action + 0x128), action));
    }
    let action = actions.objects().find(owns)?;
    let mut kept = lock(&KEPT);
    kept.retain(|k| k.0 != desc);
    if kept.len() >= 4096 {
        kept.clear();
    }
    kept.push((desc, action));
    Some((read32(action + 0x128), action))
}

fn is_axis(source: u32) -> bool {
    matches!(source, 0x3009 | 0x300c | 0x3010..=0x3013)
}

fn is_left_stick(source: u32) -> bool {
    matches!(source, 0x3010 | 0x3011)
}

/// Of a key's active actions (their sources, in the line's order), the one it sends: the first, but
/// on a scripted screen the first on the left stick when the first is not, so W pushes the stick a
/// screen reads (the borescope's push / pull, the excavator's arm) and not the script's d-pad up
/// or a vehicle's trigger that came first on its line.
fn pick_active<T>(found: impl IntoIterator<Item = (T, u32)>, scripted: bool) -> Option<T> {
    let mut found = found.into_iter();
    let (first, source) = found.next()?;
    if scripted && !is_left_stick(source) && let Some((stick, _)) = found.find(|f| is_left_stick(f.1)) {
        return Some(stick);
    }
    Some(first)
}

fn resolve_active_sources(actions: &[u32]) -> Option<(u32, Sources)> {
    let base = base();
    let table = ActionTable::read(base);
    let active = actions.iter().filter_map(|&id| {
        let action = table.find(id);
        if !action_active(action) {
            return None;
        }
        // The first binding with a pad record, not just the first binding: a key's own binding
        // put first (`reorder`, keys in use) has none, and the arrow keys then sent nothing for
        // the menus' up / down, whose first binding is the wheel's (photo mode).
        let _held = lock(&REORDER_STATE.lock);
        action_bindings(action).take(16).find_map(|(entry, desc)| {
            let chord = read(entry) == base + CHORD_ENTRY_VTABLE;
            let records = read(desc + 8);
            let mut out: Sources = Vec::new();
            for rec in (0..read32(desc + 4) as usize).map(|r| records + r * 12) {
                let (source, flags) = (read32(rec), read32(rec + 8) & 0xff);
                if !(0x3000..=0x3013).contains(&source) || out.iter().any(|&(s, ..)| s == source) {
                    continue;
                }
                let axis = is_axis(source);
                out.push((source, axis, if axis && flags == 1 { -1.0 } else { 1.0 }));
                if !chord {
                    break;
                }
            }
            let source = out.first()?.0;
            Some(((id, out), source))
        })
    });
    pick_active(active, capture().scripted())
}

/// The title's own keyboard state: two tables of 256 bytes (one per key code, not 0 = down) at
/// title +0x9ab17e8, the current one by the index at +0x9ab1ae8; the keyboard device's update
/// (+0x5457890) sends a key's event when the two differ (Series 1.0.2.1). The mouse buttons are
/// in it as F13 to F17 (0x7c..0x80), the codes RICO gives them.
const KEY_TABLES: usize = 0x9ab_17e8;
const KEY_TABLE_INDEX: usize = 0x9ab_1ae8;

fn key_down_in_title(vk: u32) -> bool {
    if vk > 0xff {
        return true;
    }
    let base = base();
    // SAFETY: the title's keyboard tables in its image, read only.
    unsafe {
        let current = std::ptr::read_volatile((base + KEY_TABLE_INDEX) as *const u32) as usize & 1;
        std::ptr::read_volatile((base + KEY_TABLES + current * 0x100 + vk as usize) as *const u8)
            != 0
    }
}

/// A condition id with this bit: the action must be active (an `if`), not inactive. Above the
/// 32-bit name hash (inside it, a name whose hash had the top bit, `RICO_LEGEND_OPEN`, was an
/// `if` both ways, and its `unless` and `if` keys were one).
const IF_MARK: u64 = 1 << 32;
const EXCLUSIVE_MARK: u64 = 1 << 33;
const PROMPT_CONDITION_MARK: u64 = 1 << 34;
/// "shown A": a prompt on screen is for action A, whatever key it shows.
const SHOWN_CONDITION_MARK: u64 = 1 << 35;

/// On in a vehicle (RICO's own condition, "Key unless RICO_IN_VEHICLE").
const IN_VEHICLE_ID: u32 = joaat("RICO_IN_VEHICLE");
const LEGEND_OPEN_ID: u32 = joaat("RICO_LEGEND_OPEN");
/// On while a prompt on screen shows the Esc key, for any action but the pause: the pause lines
/// give way to it ("Esc ... unless RICO_ESC_PROMPT"), and Esc does that prompt's action instead
/// ([`prompt_button`]). Several of these exits are holds (a shop's "Esc (hold)", a kettlebell
/// put down), which a pause on the press never lets through, and no action of the title's tells
/// these screens from play: their back actions are on in all of play too.
const ESC_PROMPT_ID: u32 = joaat("RICO_ESC_PROMPT");
/// On foot INPUT_MOVE_LR, the `unless` of the menu up / down keys, stays active with the wheel open.
/// It is on from the press of the wheel's key, a frame or two before the wheel shows.
const WHEEL_OPEN_ID: u32 = joaat("RICO_WEAPON_WHEEL_OPEN");
/// The radio wheel held open by a key ([`radio_wheel_held`]): its tab actions are on in play too
/// (one of them is INPUT_COVER_AIM), so a key for its tab is gated on the wheel being open.
const RADIO_WHEEL_OPEN_ID: u32 = joaat("RICO_RADIO_WHEEL_OPEN");
/// On while the aim is held (RICO's own condition, "Key unless RICO_AIMING").
const AIMING_ID: u32 = joaat("RICO_AIMING");
const MENU_SCROLL_ID: u32 = joaat("RICO_MENU_SCROLL");
const PHOTO_MODE_ID: u32 = joaat("RICO_PHOTO_MODE");
const GAME_CLOCK: usize = 0xabb_ef40;
const PHOTO_MODE_SEEN: usize = 0x692_cf48;
const PHOTO_MODE_MS: u32 = 100;
/// The player's seat and vehicle ([`set_vehicle`]): "RightClick unless RICO_PASSENGER" keeps the
/// driver's aim off a passenger's right click.
const DRIVER_ID: u32 = joaat("RICO_DRIVER");
const PASSENGER_ID: u32 = joaat("RICO_PASSENGER");
const AIRCRAFT_ID: u32 = joaat("RICO_AIRCRAFT");

static SEAT: AtomicU8 = AtomicU8::new(SEAT_NONE);
const AIR: u8 = 4;
const NITROUS: u8 = 8;
const NITROUS_ID: u32 = joaat("RICO_NITROUS");
const SEAT_NONE: u8 = 0;
const SEAT_DRIVER: u8 = 1;
const SEAT_PASSENGER: u8 = 2;

pub fn set_vehicle(in_vehicle: bool, driver: bool, aircraft: bool, nitrous: bool) {
    let state = vehicle_state(in_vehicle, driver, aircraft, nitrous);
    let seat = state & !(AIR | NITROUS);
    if SEAT.swap(state, Relaxed) != state {
        tracing::info!(target: "keyboard_events", seat, aircraft = state & AIR != 0, nitrous, "player's seat");
    }
}

pub fn driving_on_ground() -> bool {
    let route = capture();
    route.vehicle && !route.wheel && SEAT.load(Relaxed) & !NITROUS == SEAT_DRIVER
}

fn vehicle_state(in_vehicle: bool, driver: bool, aircraft: bool, nitrous: bool) -> u8 {
    let seat = seat_of(in_vehicle, driver);
    if in_vehicle && aircraft {
        seat | AIR
    } else if nitrous && seat == SEAT_DRIVER {
        seat | NITROUS
    } else {
        seat
    }
}

fn seat_of(in_vehicle: bool, driver: bool) -> u8 {
    match (in_vehicle, driver) {
        (false, _) => SEAT_NONE,
        (true, true) => SEAT_DRIVER,
        (true, false) => SEAT_PASSENGER,
    }
}

/// The seat conditions ([`DRIVER_ID`], [`PASSENGER_ID`], [`AIRCRAFT_ID`]) for a seat and vehicle;
/// None for any other condition.
fn seat_condition(id: u32, state: u8, accelerating: impl FnOnce() -> bool) -> Option<bool> {
    let seat = state & !(AIR | NITROUS);
    match id {
        DRIVER_ID => Some(seat == SEAT_DRIVER),
        PASSENGER_ID => Some(seat == SEAT_PASSENGER),
        AIRCRAFT_ID => Some(state & AIR != 0),
        NITROUS_ID => Some(state & NITROUS != 0 && accelerating()),
        _ => None,
    }
}

/// Movement and lock-on stay active at an object with menu controls. Walking also
/// keeps the menu actions active, but shares their d-pad buttons with play actions.
fn menu_scroll<I: Iterator<Item = u32>>(lock_on: bool, mut bindings: impl FnMut(u32) -> I) -> bool {
    if !lock_on {
        return true;
    }
    [(0x3000, joaat("INPUT_GAME_MENU_UP")), (DPAD_DOWN, joaat("INPUT_GAME_MENU_DOWN"))]
        .into_iter()
        .all(|(button, expected)| {
            let mut actions = bindings(button);
            actions.next() == Some(expected) && actions.all(|id| id == expected)
        })
}

fn photo_mode(clock: u32, seen: u32) -> bool {
    seen != 0 && clock.checked_sub(seen).is_some_and(|ms| ms <= PHOTO_MODE_MS)
}

fn cond_active(id: u32) -> bool {
    let seat = SEAT.load(Relaxed);
    match id {
        MENU_SCROLL_ID => menu_scroll(active(joaat("INPUT_INTERACT_LOCKON")), |button| {
            source_actions(button).into_iter().map(|(id, _)| id)
        }),
        IN_VEHICLE_ID => capture().vehicle,
        LEGEND_OPEN_ID => LEGEND_OPEN.load(Relaxed),
        ESC_PROMPT_ID => esc_prompt().is_some() || panel_open(),
        PHOTO_MODE_ID => base() != 0 && photo_mode(read32(base() + GAME_CLOCK), read32(base() + PHOTO_MODE_SEEN)),
        WHEEL_OPEN_ID => weapon_wheel_open(),
        RADIO_WHEEL_OPEN_ID => radio_wheel_open(),
        AIMING_ID => crate::turn::aiming_now(),
        _ => seat_condition(id, seat, || base() != 0 && key_down_in_title(move_keys()[0]))
            .unwrap_or_else(|| active(id)),
    }
}

fn cond_blocked(key: u32, cond: &[u64; 4]) -> Vec<u64> {
    cond.iter()
        .copied()
        .filter(|&id| id != 0)
        .filter(|&id| {
            let action = id as u32;
            let on = if id & PROMPT_CONDITION_MARK != 0 {
                prompt_showing(key).is_some_and(|p| p.action == Some(action))
            } else if id & SHOWN_CONDITION_MARK != 0 {
                prompt_shown_for(action)
            } else if id & EXCLUSIVE_MARK != 0 {
                exclusive::now(find_action(action))
            } else {
                cond_active(action)
            };
            on != (id & IF_MARK != 0)
        })
        .collect()
}

/// Each action that took its button's home key, with the key.
static HOMED: Mutex<Vec<(u32, u32)>> = Mutex::new(Vec::new());

pub fn real_key(vk: u32) -> u32 {
    profile().condition(vk).map_or(vk, |c| c.0)
}

/// Whether a key (a stand-in for a conditional one) does its action now: a key with no
/// condition always does; a conditional one while its condition lets it through.
fn key_live(vk: u32) -> bool {
    profile().condition(vk).is_none_or(|c| base() != 0 && cond_blocked(c.0, &c.2).is_empty())
}

/// The key a prompt shows of an action's keys in written order: the first that does the action
/// now, else the first written. So "R unless RICO_WEAPON_WHEEL_OPEN, E if RICO_WEAPON_WHEEL_OPEN"
/// shows R on the radio's wheel and E on the weapon wheel, and swapping keys stays one line.
fn first_live(keys: &[u32], live: impl Fn(u32) -> bool) -> Option<u32> {
    keys.iter().copied().find(|&vk| live(vk)).or_else(|| keys.first().copied())
}

fn first_key_of(id: u32) -> Option<u32> {
    first_live(profile().keys(id), key_live)
}

fn own_key(id: u32) -> Option<u32> {
    first_key_of(id)
        // An action with no key of its own that took its button's home key.
        .or_else(|| lock(&HOMED).iter().find(|h| h.0 == id).map(|h| h.1))
        .map(real_key)
}

/// Of an action's keys (`keys`, conditional ones as the binds write them), whether one is key `vk`
/// and `live` (its line lets it through now).
fn drives_now(keys: &[u32], vk: u32, live: impl Fn(u32) -> bool) -> bool {
    keys.iter().any(|&k| real_key(k) == vk && live(k))
}

/// Whether the binds give key `vk` action `id` now: a conditional line only while its condition
/// lets it through. A line blocked now gives the key nothing: `0x465e9946 = V unless RICO_AIMING`
/// (inspect) did not keep V, aiming, off the INSPECT prompt's button, which swung the view onto
/// the thing nearby as the sight came on.
fn key_drives(vk: u32, id: u32) -> bool {
    drives_now(profile().keys(id), vk, key_live) || lock(&HOMED).contains(&(id, vk))
}

/// Whether key `vk` does something now, not counting the actions in `skip`: an action the binds
/// give it is active, through a line whose condition lets it through.
fn key_busy(vk: u32, skip: &[u32]) -> bool {
    base() == 0
        || profile().by_action.iter().any(|(id, keys)| {
            !skip.contains(id) && drives_now(keys, vk, key_live) && cond_active(*id)
        })
}

/// Whether the line of a native key names action `id` (W accelerates, the arrows, right click): it
/// has a key, though the binds file gives it none. Only keys the binds file does not name work by
/// their native line.
fn native_key_has(id: u32) -> bool {
    let binds = profile();
    lock(&KEY_MAP)
        .iter()
        .filter(|line| {
            !binds.by_key.iter().any(|(key, _)| match binds.condition(*key) {
                Some(c) => c.0 == line.key && !c.2.iter().any(|id| id & PROMPT_CONDITION_MARK != 0),
                None => *key == line.key,
            })
        })
        .any(|line| line.play.contains(&id) || line.menu.contains(&id))
}

/// The home key of `button` when the action has no key of its own.
fn home_key(homes: &[(u32, u32)], button: u32, keyless: bool) -> Option<u32> {
    if !keyless {
        return None;
    }
    homes.iter().find(|h| h.0 == button).map(|h| h.1)
}

/// The key a prompt shows for a key's code the title asked: the key itself while it does its
/// action now; a conditional one that is blocked shows the live key of the action it is for.
pub fn prompt_key(vk: u32) -> u32 {
    if key_live(vk) {
        return real_key(vk);
    }
    profile().by_action.iter()
        .filter(|(_, keys)| keys.contains(&vk))
        .flat_map(|(_, keys)| keys.iter().copied())
        .find(|&k| key_live(k))
        .map_or_else(|| real_key(vk), real_key)
}

/// Esc went down for a prompt and is still held: it is not the pause, and not the host's exit
/// hold either, until let go (an "Esc (hold)" exit or a put down whose prompt went away while Esc
/// was still held began the 2 s exit countdown and could end the title).
static ESC_SPENT: AtomicBool = AtomicBool::new(false);
const ESC: u32 = 0x1b;

/// The keys that open the pause menu now, for the exit hold: a conditional one (Esc, only while
/// INPUT_FRONTEND_CANCEL is on) counts only while its condition lets it through, so holding Esc
/// where it is another screen's held Exit (the wardrobe) does not end the title.
pub fn pause_keys() -> Vec<u8> {
    profile().keys(joaat("INPUT_FRONTEND_PAUSE")).iter().copied()
        .filter(|&vk| key_live(vk))
        .map(real_key)
        .filter(|&vk| !(vk == ESC && ESC_SPENT.load(Relaxed)))
        .filter_map(|vk| u8::try_from(vk).ok())
        .collect()
}

/// The pause actions: a prompt for one of them is Esc's pause, not something to give way to.
const PAUSES: [u32; 4] = [
    joaat("INPUT_FRONTEND_PAUSE"),
    joaat("INPUT_FRONTEND_PAUSE_ALTERNATE"),
    joaat("INPUT_SCRIPT_PAUSE"),
    joaat("INPUT_SCRIPT_PAUSE_ALTERNATE"),
];
/// A prompt's live icon asks for its picture every frame it is drawn ([`note_shown_picture`]); one
/// not asked for this long has gone.
const PROMPT_GONE_MS: u64 = 250;
/// Each key cap a live icon showed: (cap, the picture it was made with, when). The picture is the
/// key's own cap, or a pad button's picture shown as that key (a prompt of an action with no key,
/// showing the key of another action on its button).
static SHOWN: Mutex<Vec<(i32, u32, u64)>> = Mutex::new(Vec::new());

/// A live icon asked for `picture` and is shown as `shown` (`classes::live_answer`).
pub(crate) fn note_shown_picture(picture: u32, shown: i32) {
    if pad_first() || !u32::try_from(shown).is_ok_and(crate::prompts::is_key_cap) {
        return;
    }
    let now = now_ms();
    let mut kept = lock(&SHOWN);
    if let Some(k) = kept.iter_mut().find(|k| k.0 == shown) {
        (k.1, k.2) = (picture, now);
    } else if kept.len() < 128 {
        kept.push((shown, picture, now));
    }
}

/// A prompt on screen showing a key: the action it is for and that action's pad button, when known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct KeyPrompt {
    action: Option<u32>,
    /// Action that supplied the binding when the displayed row borrows another prompt's picture.
    borrowed: Option<u32>,
    source: Option<u32>,
    /// Drawn in full, not greyed out: the pad's button would do it now.
    usable: bool,
}

/// The title's own table of the prompts on screen (its instructional buttons): `[image +
/// PROMPT_TABLE]` is a header (+0x0 the entries, +0x8 an entry's size, 0x58, +0xc capacity, +0x10
/// entries in use, which entries past it can still be drawn). An entry's +0x0 is the number shown
/// (the key cap RICO gave), +0x8 the action, +0x10 -1 once it is gone (0 or 1 while it is up),
/// +0x38 bit 1 set while it can be used (clear: drawn greyed out, as wAInk's WAINK IT with nothing
/// to study), +0x4c 1 while it is drawn. Found by scanning the title's memory across scripted
/// prompts coming and going (wAInk with and without a target, the weapon wheel, the pause menu,
/// the interaction prompts); the header's path held across runs, the entries move.
const PROMPT_TABLE: usize = 0x7bc_5dd8;

struct DrawnPrompt {
    picture: u32,
    action: u32,
    live: bool,
    usable: bool,
}

/// A pressed row stays drawn (+0x4c) as it fades, after +0x10 has changed to -1.
/// The label still belongs to that row, but it must no longer take input.
fn drawn_prompts() -> Option<impl Iterator<Item = DrawnPrompt>> {
    if base() == 0 {
        return None;
    }
    let in_guest = |a: usize| (0x1_0000_0000..0x7_8040_0000).contains(&a);
    let header = read(base() + PROMPT_TABLE);
    if !in_guest(header) {
        return None;
    }
    let entries = read(header);
    let size = read32(header + 0x8) as usize;
    let capacity = read32(header + 0xc) as usize;
    if size != 0x58 || capacity == 0 || capacity > 64 || !in_guest(entries) {
        return None;
    }
    Some(
        (0..capacity)
            .map(move |i| entries + i * size)
            .filter(|&e| read32(e + 0x4c) == 1)
            .map(|e| DrawnPrompt {
                picture: read32(e),
                action: read32(e + 0x8),
                live: read32(e + 0x10) != u32::MAX,
                usable: read32(e + 0x38) & 0x2 != 0,
            }),
    )
}

const CONTEXT_TRIGGERS: [(u32, u32); 2] = [
    (joaat("INPUT_CONTEXT_LT"), 0x3009),
    (joaat("INPUT_CONTEXT_RT"), 0x300c),
];

fn context_triggers_active() -> bool {
    CONTEXT_TRIGGERS.into_iter().all(|(id, _)| active(id))
        && !active(joaat("INPUT_AIM")) && !active(joaat("INPUT_ATTACK"))
}

fn paired_triggers() -> Option<[(u32, u32); 2]> {
    if pad_first() {
        return None;
    }
    let mut keys = [None; 2];
    for (cap, picture) in recent_pictures() {
        let prompt = picture_prompt(picture);
        for (i, (id, source)) in CONTEXT_TRIGGERS.into_iter().enumerate() {
            let matches = match prompt {
                Some(p) => p.action == Some(id) || p.source == Some(source),
                None => home_key(&profile().homes, source, true)
                    .and_then(crate::prompts::key_cap_for_vk) == Some(cap as i32),
            };
            if matches {
                keys[i] = Some((cap, id));
            }
        }
    }
    let pair = [keys[0]?, keys[1]?];
    (pair[0].0 != pair[1].0 && context_triggers_active()).then_some(pair)
}

/// The prompts on screen now, as the title has them: (the number shown, the action, usable). None
/// when the table does not read as one (not made yet, another build).
fn screen_prompts() -> Option<Vec<(u32, u32, bool)>> {
    let rows = drawn_prompts()?;
    let mut missing = paired_triggers().map(|pair| pair.map(Some)).unwrap_or_default();
    let mut shown = Vec::new();
    for row in rows {
        for side in &mut missing {
            if let Some((cap, id)) = *side && (row.picture == cap || row.action == id) {
                if !row.live || !row.usable || row.action != id {
                    missing = [None; 2];
                    break;
                }
                *side = None;
            }
        }
        if row.live {
            shown.push((row.picture, row.action, row.usable));
        }
    }
    shown.extend(missing.into_iter().flatten().map(|(picture, action)| (picture, action, true)));
    Some(shown)
}

/// The prompt on screen that shows key `vk`, if one does: from the title's own table of the
/// prompts on screen; where that does not read, from the pictures asked lately (a prompt asks its
/// picture once when it is made, so one that stays up drops out of these after `PROMPT_GONE_MS`).
fn prompt_showing(vk: u32) -> Option<KeyPrompt> {
    let cap = crate::prompts::key_cap_for_vk(vk)?;
    if let Some(shown) = screen_prompts() {
        return prompt_for_cap(cap as u32, shown);
    }
    let (_, picture, at) = lock(&SHOWN).iter().find(|k| k.0 == cap).copied()?;
    (now_ms().saturating_sub(at) <= PROMPT_GONE_MS).then(|| picture_prompt(picture))?
}

fn prompt_for_cap(cap: u32, shown: Vec<(u32, u32, bool)>) -> Option<KeyPrompt> {
    let (_, action, usable) = shown.into_iter().filter(|p| p.0 == cap).max_by_key(|p| p.2)?;
    Some(resolve_prompt(action, usable, first_pad_source(find_action(action)), || {
        crate::prompts::action::cap_action(cap)
    }))
}

fn resolve_prompt(
    action: u32,
    usable: bool,
    direct: Option<u32>,
    picture: impl FnOnce() -> Option<(u32, Option<u32>)>,
) -> KeyPrompt {
    // With a target, the phone scanner replaces the grey Study row but keeps
    // its picture. The new row has no binding of its own. Only inherit Study's
    // shoulder button for that pair, never an unrelated action on the same key.
    let (source, borrowed) = match direct {
        Some(_) => (direct, None),
        None => match picture() {
            Some((id, source)) if id == action => (source, None),
            Some((STUDY, Some(button))) if action == SCAN_TARGET && button == STUDY_ANIMAL.button => {
                (Some(button), Some(STUDY))
            }
            _ => (None, None),
        },
    };
    KeyPrompt { action: Some(action), borrowed, source, usable }
}

pub(crate) fn cap_source(cap: u32, vk: u32) -> Option<u32> {
    if let Some(prompt) = screen_prompts().and_then(|shown| prompt_for_cap(cap, shown)) {
        return prompt.source;
    }
    match crate::prompts::action::cap_action(cap) {
        Some((_, source)) => source,
        None => unique_pad_source(vk),
    }
}

fn unique_pad_source(vk: u32) -> Option<u32> {
    if base() == 0 {
        return None;
    }
    let mut sources = profile().by_key.iter()
        .filter(|(key, _)| key & 0xff == vk & 0xff)
        .flat_map(|(_, ids)| ids)
        .filter_map(|&id| first_pad_source(find_action(id)));
    let first = sources.next()?;
    sources.all(|code| code == first).then_some(first)
}

fn picture_prompt(picture: u32) -> Option<KeyPrompt> {
    let (action, source) = if crate::prompts::is_key_cap(picture) {
        let (id, source) = crate::prompts::action::cap_action(picture)?;
        (Some(id), source)
    } else {
        let (code, a, b) = crate::prompts::pad_source_of_picture(i32::try_from(picture).ok()?)?;
        (crate::prompts::action::source_action(code, a, b), Some(code))
    };
    Some(KeyPrompt { action, borrowed: None, source, usable: true })
}

fn recent_pictures() -> Vec<(u32, u32)> {
    let now = now_ms();
    lock(&SHOWN).iter()
        .filter(|k| now.saturating_sub(k.2) <= PROMPT_GONE_MS)
        .map(|k| (k.0 as u32, k.1)).collect()
}

fn recent_actions() -> impl Iterator<Item = (u32, u32)> {
    recent_pictures().into_iter().filter_map(|(key, picture)| Some((key, picture_prompt(picture)?.action?)))
}

fn prompt_shown_for(id: u32) -> bool {
    recent_actions().any(|(_, action)| action == id)
}

/// Whether a prompt on screen is for one of `ids`, whatever key it shows.
fn prompt_for_any(ids: &[u32]) -> bool {
    match screen_prompts() {
        Some(shown) => shown.iter().any(|(_, action, _)| ids.contains(action)),
        None => recent_actions().any(|(_, id)| ids.contains(&id)),
    }
}

fn esc_prompt() -> Option<KeyPrompt> {
    prompt_showing(ESC).filter(|&p| obeys_esc_prompt(p))
}

/// A prompt showing Esc is followed unless it is the pause's own (its action a pause, or the pad's
/// Menu / View button).
fn obeys_esc_prompt(prompt: KeyPrompt) -> bool {
    !prompt.action.is_some_and(|id| PAUSES.contains(&id)) && !matches!(prompt.source, Some(0x300e | 0x300f))
}

/// The action whose activity tells play from a menu: on foot and in vehicles it is active (+0x158
/// bit 2); the pause menu and the like turn it off (seen in the title: 0x0a in play, 0x08 in a menu).
const PLAY_ACTION: u32 = 0x8fd0_15d8; // INPUT_MOVE_UP_ONLY
const MAP_MOVE_ACTION: u32 = 0x6140_af6c;
const MAP_ACCEPT_ACTION: u32 = 0x8ddd_c16e;
const MENU_ACTIONS: [u32; 12] = [
    joaat("INPUT_FRONTEND_ACCEPT"),
    joaat("INPUT_FRONTEND_CANCEL"),
    joaat("INPUT_FRONTEND_UP"),
    joaat("INPUT_FRONTEND_DOWN"),
    joaat("INPUT_GAME_MENU_ACCEPT"),
    joaat("INPUT_GAME_MENU_CANCEL"),
    joaat("INPUT_GAME_MENU_UP"),
    joaat("INPUT_GAME_MENU_DOWN"),
    joaat("INPUT_MAP_MENU_ACCEPT"),
    joaat("INPUT_MAP_MENU_CANCEL"),
    joaat("INPUT_CURSOR_ACCEPT"),
    joaat("INPUT_FRONTEND_MAP_MOVE_LR"),
];
/// The one menu action scripted trigger screens leave on; any other means a real menu is up.
const CURSOR_ACCEPT_ACTION: u32 = joaat("INPUT_CURSOR_ACCEPT");
const MINIGAME_TRIGGER_ACTIONS: [u32; 2] = [
    joaat("INPUT_MINIGAME_LEFT_ACTION"),
    joaat("INPUT_MINIGAME_RIGHT_ACTION"),
];
const TRIGGER_MINIGAME_ACTIONS: [u32; 4] = [
    joaat("INPUT_SCRIPT_LT"),
    joaat("INPUT_SCRIPT_RT"),
    MINIGAME_TRIGGER_ACTIONS[0],
    MINIGAME_TRIGGER_ACTIONS[1],
];

/// Whether both triggers hold a scripted trigger minigame's own action, with at least one explicit
/// minigame trigger action active (excluding generic `INPUT_SCRIPT_LT/RT` scenes, menus, and
/// combat).
fn trigger_minigame_actions(active: [impl Iterator<Item = (u32, bool)>; 2]) -> bool {
    let mut has_minigame = false;
    for actions in active {
        let mut trigger_match = false;
        for (id, on) in actions {
            if !on {
                continue;
            }
            if MINIGAME_TRIGGER_ACTIONS.contains(&id) {
                has_minigame = true;
                trigger_match = true;
            } else if TRIGGER_MINIGAME_ACTIONS.contains(&id) {
                trigger_match = true;
            }
        }
        if !trigger_match {
            return false;
        }
    }
    has_minigame
}

// The drill shows Exit on script B, not INPUT_MINIGAME_QUIT. The scope adds more labels.
fn drill_screen(on: impl Fn(u32) -> bool, labels: &[u32]) -> bool {
    const EXIT: u32 = 0x56e0_87b9;
    [joaat("INPUT_SCRIPT_LT"), joaat("INPUT_SCRIPT_RT"), joaat("INPUT_SCRIPT_RRIGHT")].into_iter().all(on)
        && labels.iter().copied().filter(|&label| label != 0).eq([EXIT])
}

pub fn partial_press_key() -> Option<&'static str> {
    let vk = lock(&KEY_MAP).iter().find(|line| line.play.first() == Some(&PARTIAL_TOGGLE))?.key;
    if bound_key(vk) {
        return None;
    }
    if vk == partial::KEY { Some(partial::BINDING.1) } else { key_token(vk) }
}

fn trigger_minigame_now() -> bool {
    let active = |code| active_actions(code).map(|id| (id, true));
    trigger_minigame_actions([active(0x3009), active(0x300c)])
}
const VEH_ACCEL_ACTION: u32 = 0x5b9f_d4e2;
const RADIAL_SLOT_NEXT: u32 = 0xe71f_89b8; // INPUT_RADIAL_MENU_SLOT_NAV_NEXT
const RADIAL_SLOT_PREV: u32 = 0x93d6_723f; // INPUT_RADIAL_MENU_SLOT_NAV_PREV
const SELECT_NEXT_WHEEL: u32 = 0x77e5_6fb3;
/// The weapon wheel's own Weapons / Items tab action (unnamed, the pad's RB there): on only while a weapon wheel shows,
/// the one in a vehicle too, where the radial slot actions stay off.
const WEAPON_WHEEL_TAB: u32 = 0x7bf4_4e8b;
/// INPUT_VEH_CAR_AIM (the pad's LB in a car).
const VEH_CAR_AIM: u32 = 0x6777_b840;
const ENTER: u32 = joaat("INPUT_ENTER");
const SMASH_WINDOW: u32 = 0x7b24_7722;
const DOOR_KEY: u32 = 0x45;
const OPEN_WHEEL_ACTION: u32 = 0xac4b_d4f1;
const KEEP_WHEEL_OPEN: [u32; 2] = [0xc294_bf44, 0x16b3_b441];
const OPEN_EMOTE_WHEEL: u32 = 0xe2b5_57a3;
const SELECT_ITEM_WHEEL: u32 = 0x1f6d_95e5;
const WHEEL_ACTIONS: [u32; 3] = [OPEN_WHEEL_ACTION, OPEN_EMOTE_WHEEL, SELECT_ITEM_WHEEL];
const VEH_RADIO_ACTION: u32 = 0x22e0_f7e7;
/// INPUT_VEH_RADIO_WHEEL: the radio wheel.
const VEH_RADIO_WHEEL: u32 = joaat("INPUT_VEH_RADIO_WHEEL");
/// The hotwiring minigame's left stick X action (unnamed; on only while it is on screen, run
/// 2026-12-04 `dev.rico.listen`: on in both hotwire rounds, off while driving and on foot). Its
/// left Y, right X and right Y are 0xd155cccb, 0xbd2044f6 and 0x1aaae62a.
const HOTWIRE_ACTION: u32 = 0xf742_c141;
/// What the gym screens (the leg press and its like) have on that play on foot has not: both
/// script triggers, with the minigames' quit.
const MINIGAME_QUIT: u32 = joaat("INPUT_MINIGAME_QUIT");
const SCRIPT_TRIGGERS: [u32; 3] = [joaat("INPUT_SCRIPT_LT"), joaat("INPUT_SCRIPT_RT"), MINIGAME_QUIT];
/// INPUT_CELLPHONE_ZOOM: on while the phone is up (the camera zooms on it, the d-pad's up / down).
const CELLPHONE_ZOOM: u32 = joaat("INPUT_CELLPHONE_ZOOM");
/// The on-foot move actions (the left stick): INPUT_MOVE_LR, INPUT_MOVE_UD. Active in a menu
/// only where something moves freely in it: photo mode's camera (dev.rico.listen binding audit,
/// 2026-12-05: active there, not on the map nor in the pause menu).
const MOVE_LR: u32 = joaat("INPUT_MOVE_LR");
const MOVE_UD: u32 = joaat("INPUT_MOVE_UD");
const WALK_TOGGLE: u32 = joaat("VERTEX_WALK_TOGGLE");
const WALK_HOLD: u32 = joaat("VERTEX_WALK_HOLD");
const WALK_SCALE: f32 = 0.42;
const PARTIAL_TOGGLE: u32 = joaat("VERTEX_PARTIAL_PRESS");
const ARROWS: [u32; 4] = [0x25, 0x26, 0x27, 0x28];
/// The pad's d-pad down (the vehicle's HUD view, held).
const DPAD_DOWN: u32 = 0x3002;
/// The pad's d-pad left (the title's picture table +0x619d170: 0x3003 is its left arrow).
const DPAD_LEFT: u32 = 0x3003;
/// The pad's right stick click: the sight while aiming, a menu's RS.
const PAD_R3: u32 = 0x300d;

pub static SETTINGS_MENU_OPEN: AtomicBool = AtomicBool::new(false);
static WALKING: AtomicBool = AtomicBool::new(false);

/// title's scripts poll the d-pad of the pad's reading: through the first
/// mission's binoculars the mouse's menu steps (d-pad presses in that reading)
/// zoomed, and the arrow keys sent as actions did not. `gameinput` presses
/// the d-pad while they are down; here they are not translated in play.
pub fn arrows_are_dpad() -> bool {
    crate::enabled() && crate::settings::settings().rico.arrows_dpad
}

fn dpad_arrow(key: u32) -> bool {
    ARROWS.contains(&key) && move_direction(key).is_none() && arrows_are_dpad()
}

/// The phone's home screen shows Reminders alongside Select and Exit. The
/// camera shares the phone's zoom action but has no Reminders prompt.
pub fn phone_app_grid() -> bool {
    const REMINDERS: u32 = 0x8bc2_dc0b;
    typing::read_labels(base()).is_some_and(|labels| labels.contains(&REMINDERS))
}

/// A key the binds give the minigames' quit: the typing test leaves it to the screen, so a quit
/// bound to a letter still leaves.
fn quits_minigame(key: u32) -> bool {
    profile().keys(MINIGAME_QUIT).contains(&key)
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct HeldKey {
    key: u32,
    source: u32,
    axis: bool,
    value: f32,
}

impl HeldKey {
    fn part(&self) -> usize {
        if self.key & (PARTIAL_MARK | PROMPT_MARK) != 0 { partial::part(self.source) } else { partial::MOVE }
    }
}

static HELD: Mutex<Vec<HeldKey>> = Mutex::new(Vec::new());
static DOWN: Mutex<Vec<u32>> = Mutex::new(Vec::new());

const DEEP_MARK: u32 = 0x8000_0000;
const PROMPT_MARK: u32 = 0x4000_0000;
const BUTTON_MARK: u32 = 0x2000_0000;
const DIRECT_MARK: u32 = 0x1000_0000;
const INTERACTION_MARK: u32 = 0x0800_0000;
const PARTIAL_MARK: u32 = 0x0400_0000;

fn eases_triggers(route: Capture) -> bool {
    route.drill && !partial::on()
}

fn axis_value(held: &[HeldKey], source: u32) -> f32 {
    // The trigger-circle minigame keeps the menu for the camera; its triggers still scale part way.
    let route = capture();
    let menu = route.menu && !(matches!(source, 0x3009 | 0x300c) && route.trigger_minigame);
    if eases_triggers(route) && drill::TRIGGERS.contains(&source) {
        return drill::level(source);
    }
    let sum: f32 = held
        .iter()
        .filter(|h| h.source == source)
        .map(|h| if menu { h.value } else { h.value * partial::scale(h.part()) })
        .sum();
    if matches!(source, 0x3009 | 0x300c) {
        sum.clamp(0.0, 1.0)
    } else {
        sum.clamp(-1.0, 1.0)
    }
}

fn button_down(held: &[HeldKey], source: u32) -> bool {
    held.iter().any(|h| h.source == source)
}

#[cfg(test)]
fn apply_press(
    held: &mut Vec<HeldKey>,
    key: u32,
    source: u32,
    axis: bool,
    value: f32,
    emit: impl FnMut(u32, u32, f32),
) {
    apply_press_many(held, key, &[(source, axis, value)], emit);
}

fn apply_press_many(
    held: &mut Vec<HeldKey>,
    key: u32,
    sources: &[(u32, bool, f32)],
    mut emit: impl FnMut(u32, u32, f32),
) {
    if held.iter().any(|h| h.key == key) {
        return;
    }
    for &(source, axis, value) in sources {
        let (before, was_down) = (axis_value(held, source), button_down(held, source));
        held.push(HeldKey { key, source, axis, value });
        if axis {
            let after = axis_value(held, source);
            if (after - before).abs() > 1e-4 {
                emit(source, 3, after);
            }
        } else if !was_down {
            emit(source, 7, 1.0);
        }
    }
}

fn apply_release(held: &mut Vec<HeldKey>, key: u32, mut emit: impl FnMut(u32, u32, f32)) {
    let mut touched: Vec<(u32, bool, f32)> = Vec::new();
    for h in held.iter().filter(|h| h.key == key) {
        if !touched.iter().any(|t| t.0 == h.source) {
            touched.push((h.source, h.axis, axis_value(held, h.source)));
        }
    }
    held.retain(|h| h.key != key);
    for (source, axis, before) in touched {
        if axis {
            let after = axis_value(held, source);
            if (after - before).abs() > 1e-4 {
                emit(source, 3, after);
            }
        } else if !button_down(held, source) {
            emit(source, 11, 0.0);
        }
    }
}

fn hold_button(me: Relay, mark: u32, button: u32) {
    apply_press_many(&mut lock(&HELD), mark, &[(button, false, 1.0)], me.emit());
}

fn let_go(me: Relay, mark: u32) {
    apply_release(&mut lock(&HELD), mark, me.emit());
}

/// The low bits of every key's source code: the pad's class (0x3000, which the title's buffer
/// lets through), a button number no pad has.
const DEEP_LOW: u32 = 0x30ff;

enum Press {
    Sources { own: Option<u32>, aliases: Vec<(u32, Option<u32>)> },
    Button(u32),
    Waiting { at: Instant, button: u32 },
    Radio,
    Silent,
}

struct DeepPress {
    key: u32,
    press: Press,
    missed: bool,
}

impl DeepPress {
    fn new(key: u32, press: Press) -> Self {
        Self { key, press, missed: false }
    }
}

struct Tap {
    key: u32,
    until: Instant,
    pulse: Pulse,
}

enum Pulse {
    Pad(u32),
    Key(u32),
}

#[derive(Default)]
struct Gestures {
    held: Vec<DeepPress>,
    taps: Vec<Tap>,
}

static GESTURES: Mutex<Gestures> = Mutex::new(Gestures { held: Vec::new(), taps: Vec::new() });
static ACTIVE_KEYS: [AtomicBool; 256] = [const { AtomicBool::new(false) }; 256];

fn source_code(vk: u32) -> u32 {
    vk << 16 | DEEP_LOW
}

fn deep_code(vk: u32) -> Option<u32> {
    ACTIVE_KEYS.get(vk as usize)?.load(Relaxed).then(|| source_code(vk))
}

fn is_deep_key_code(code: u32) -> bool {
    code >> 16 != 0 && code & 0xffff == DEEP_LOW
}

fn is_pad_code(code: u32) -> bool {
    code >> 16 == 0 && code & 0xf000 == 0x3000
}

static WEAPON_WHEEL: AtomicBool = AtomicBool::new(false);

/// A wheel's key opened one since its actions were last off: only then do the
/// wheel's own actions say it is open. In the first mission's boat the title
/// turned them on with no wheel open (its prompt to open one, session
/// play-1202-2047, 7 s before Tab): the mouse drove the wheel's held stick, and
/// a slight move turned the camera on and on.
static WHEEL_OPENED: AtomicBool = AtomicBool::new(false);

static WHEEL_HOLD: Mutex<WheelHold> = Mutex::new(None);

/// How long a weapon wheel key's hold counts as the wheel before the wheel's own actions say so.
/// They come on a frame or two after the key; while the phone rings they never do (no wheel), and the
/// mouse, taken for the wheel's pointer, showed the cursor and pushed a stick for as long as Tab was
/// held.
const WHEEL_SHOW_GRACE: Duration = Duration::from_millis(300);

fn open_wheel(key: u32, delay: Duration, weapon: bool) {
    *lock(&WHEEL_HOLD) = Some((key, Instant::now(), delay));
    if delay.is_zero() {
        screen::set_wheel(true);
    }
    WEAPON_WHEEL.store(weapon, Relaxed);
    WHEEL_OPENED.store(true, Relaxed);
}

fn close_wheel() {
    screen::set_wheel(false);
    // A new press cannot borrow confirmation from the previous hold.
    WEAPON_WHEEL.store(false, Relaxed);
}

fn end_wheel_hold(owned: impl Fn(u32) -> bool) {
    let mut hold = lock(&WHEEL_HOLD);
    if hold.is_some_and(|(key, ..)| owned(key)) {
        *hold = None;
        close_wheel();
    }
}

pub fn wheel_cursor_ready() -> bool {
    !WEAPON_WHEEL.load(Relaxed) || capture().tabs
}

fn wheel_key_opens() -> bool {
    !prompt_shown_for(0xb8cf_12de)
}

fn weapon_wheel_open() -> bool {
    capture().wheel && WEAPON_WHEEL.load(Relaxed)
}

// The opening key owns the hold until release. Only seed the pointer once, so the
// mouse can change slots without fighting the held key.
pub fn wheel_start_slot() -> Option<usize> {
    let (key, ..) = (*lock(&WHEEL_HOLD))?;
    if weapon_wheel_open() { bound_slot(key) } else { None }
}

fn bound_slot(key: u32) -> Option<usize> {
    if !(0x31..=0x34).contains(&key) {
        return None;
    }
    digit_slot(key, profile().actions(key))
}

fn digit_slot(key: u32, ids: &[u32]) -> Option<usize> {
    // The two LB actions keep the wheel open after the initial press. Leave
    // custom keys with unrelated actions on their normal route.
    let [first, second] = KEEP_WHEEL_OPEN;
    let wheel = [OPEN_WHEEL_ACTION, first, second];
    if ids.len() != wheel.len() || !wheel.iter().all(|id| ids.contains(id)) {
        return None;
    }
    match key {
        0x31 => Some(2),
        0x32 => Some(1),
        0x33 => Some(3),
        0x34 => Some(5),
        _ => None,
    }
}

// Another open key (normally Tab) can outlast the digit. Transfer ownership
// without starting a new wheel or moving the pointer back to its centre.
fn remaining_opener(held: &[DeepPress], binds: &[(u32, Vec<u32>)]) -> Option<u32> {
    held.iter().find_map(|press| {
        (matches!(press.press, Press::Sources { own: Some(_), .. })
            && binds.iter().any(|(k, ids)| *k == press.key && ids.contains(&OPEN_WHEEL_ACTION)))
            .then_some(press.key)
    })
}

fn wheel_hold_counts(weapon: bool, at_once: bool, radial: bool, held_for: Duration) -> bool {
    !weapon || !at_once || radial || held_for < WHEEL_SHOW_GRACE
}

fn wheel_hold_active(now: Instant, radial: bool) -> bool {
    lock(&WHEEL_HOLD).is_some_and(|(_, since, delay)| {
        let elapsed = now.saturating_duration_since(since);
        elapsed >= delay && wheel_hold_counts(WEAPON_WHEEL.load(Relaxed), delay.is_zero(), radial, elapsed)
    })
}

/// Off by default: the ramp's steps after the first reach the title only in the stand-in pad's reading ([`held_axes`]),
/// which it reads only while the pad is claimed, so steering stayed at the first steps (about a tenth of full lock).
struct SteerRamp {
    current: f32,
    target: f32,
    last: Option<Instant>,
    ramp_ms: f32,
}

impl SteerRamp {
    const INITIAL_BITE: f32 = 0.28;
    const IDLE: Self = Self { current: 0.0, target: 0.0, last: None, ramp_ms: 0.0 };

    fn active(&self) -> bool {
        self.last.is_some()
    }

    fn set_target(&mut self, target: f32, now: Instant) -> f32 {
        self.ramp_ms = crate::settings::settings().rico.steer_ramp_ms.get();
        self.target = target.clamp(-1.0, 1.0);
        self.last = None;
        if self.target.abs() < 1e-4 || self.ramp_ms <= 0.0 {
            self.current = self.target;
            return self.current;
        }
        if self.current * self.target <= 0.0 {
            self.current = Self::INITIAL_BITE * self.target.signum();
        }
        if (self.target - self.current).abs() > 1e-3 {
            self.last = Some(now);
        }
        self.current
    }

    fn tick(&mut self, now: Instant) {
        let Some(last) = self.last else { return };
        let dt_s = now.saturating_duration_since(last).as_secs_f32().clamp(0.001, 0.1);
        let step = (1.0 - Self::INITIAL_BITE) / (self.ramp_ms * 0.001) * dt_s;
        let diff = self.target - self.current;
        if diff.abs() <= step {
            self.current = self.target;
            self.last = None;
        } else {
            self.current += diff.signum() * step;
            self.last = Some(now);
        }
    }
}

static STEER_RAMP: Mutex<SteerRamp> = Mutex::new(SteerRamp::IDLE);

static HOTWIRE_KEYS: AtomicU8 = AtomicU8::new(0);

fn hotwire_direction(keys: u8) -> Option<(f32, f32)> {
    let axis = |plus: u8, minus: u8| f32::from(keys >> plus & 1) - f32::from(keys >> minus & 1);
    let (x, y) = (axis(3, 2), axis(0, 1));
    let length = x.hypot(y);
    (length > 0.0).then(|| (x / length, y / length))
}

pub fn minigame_left() -> (f32, f32) {
    hotwire_direction(HOTWIRE_KEYS.load(Relaxed)).unwrap_or_default()
}

fn free_move_stick(key: u32) -> Option<(u32, f32)> {
    Some(match move_direction(key)? {
        0 => (0x3011, -1.0),
        1 => (0x3011, 1.0),
        2 => (0x3010, -1.0),
        _ => (0x3010, 1.0),
    })
}

/// The electrical box asks for left stick X to switch shoulders. Its only left-stick
/// actions are the menu axes, though the menu is closed. Keep the key's usual action
/// wherever it has one.
fn scripted_move<I: Iterator<Item = u32>>(
    route: Capture,
    stick: Option<(u32, f32)>,
    actions: impl Fn(u32) -> I,
) -> Option<(u32, Sources)> {
    let (source, value) = stick?;
    let x = joaat("INPUT_GAME_MENU_LEFT_AXIS_X");
    let y = joaat("INPUT_GAME_MENU_LEFT_AXIS_Y");
    if !route.scripted() || !actions(0x3010).eq([x]) || !actions(0x3011).eq([y]) {
        return None;
    }
    let id = if source == 0x3010 { x } else { y };
    Some((id, vec![(source, true, value)]))
}

static NUMPAD: AtomicU8 = AtomicU8::new(0);
static MAP_WASD: AtomicU8 = AtomicU8::new(0);

fn stick_bits(bits: &AtomicU8) -> (f32, f32) {
    let b = bits.load(Relaxed);
    let on = |bit: u8| f32::from(u8::from(b & (1 << bit) != 0));
    (on(3) - on(2), on(0) - on(1))
}

fn press_stick_bit(me: Relay, bits: &AtomicU8, bit: usize, down: bool, axis: u32) {
    if down {
        bits.fetch_or(1 << bit, Relaxed);
    } else {
        bits.fetch_and(!(1 << bit), Relaxed);
    }
    let (x, y) = stick_bits(bits);
    me.send(axis, 3, x);
    me.send(axis + 1, 3, -y);
}

/// The title's last input source (title 0x14ab7b114, `code << 8 | device`: keyboard 0, first
/// pad 1), found by snapshots after keyboard and pad inputs: after number pad 0 it held 0x6000, after the right stick's click
/// 0x300d01. The input frame (0x142232ff0) keeps it until an input event replaces it, and the
/// title takes the device in its low byte for the device in use (on the map it reads the pad's
/// sticks only while that is the pad, seen in the title).
const LAST_SOURCE: usize = 0xab7_b114;

/// The first pad's "connected" byte (its RAGE device 0x149ab1ce0 + 0x45c, what the
/// controller-disconnected check 0x142234800 asks through vtable +0x38 = 0x140329950). The pad
/// update 0x1407a4150 sets it each frame from the player's paired devices; a pad is paired once
/// its reading has a button down (seen in the title with a watch on the byte).
const PAD_CONNECTED: usize = 0x9ab_213c;

static PAIR_TAP: Mutex<Option<Instant>> = Mutex::new(None);

/// The key's or mouse button's device in use a claim replaced (0: none since the last give-back).
static CLAIMED_FROM: AtomicU32 = AtomicU32::new(0);
static LAST_CLAIM: Mutex<Option<Instant>> = Mutex::new(None);

/// How long after the last claim the pad is still the screen's: claims come every poll while a
/// wheel, the map's keys, a minigame's stick or a flick holds it.
const CLAIM_GRACE: Duration = Duration::from_millis(100);

pub fn pair_tap_active() -> bool {
    lock(&PAIR_TAP).is_some_and(|t| t.elapsed() < Duration::from_millis(150))
}

/// Whether the stand-in pad is paired with the player (pad 1's connected byte).
pub fn pad_paired() -> bool {
    let base = base();
    // SAFETY: the title's own image data, a byte it reads (pad 1's connected byte).
    base != 0 && unsafe { ((base + PAD_CONNECTED) as *const u8).read_volatile() } != 0
}

/// Arms the pairing tap (a right stick click in the stand-in pad's reading), at most every 2 s.
fn arm_pairing(why: &str) {
    let mut tap = lock(&PAIR_TAP);
    if tap.is_none_or(|t| t.elapsed() > Duration::from_secs(2)) {
        *tap = Some(Instant::now());
        tracing::info!(target: "keyboard_events", why, "stand-in pad not paired with the player: one right stick click in its reading pairs it");
    }
}

/// Whether RICO may press a pad button for a key now: only once the stand-in pad is paired. A pad
/// button's event from an unpaired pad makes the pad the device in use with nothing connected, and
/// the title shows its controller-disconnected screen (a prompt's E sent its button, the next B
/// brought the screen up). Unpaired, it arms the pairing and says no.
fn pad_ready(why: &str) -> bool {
    if pad_paired() {
        return true;
    }
    arm_pairing(why);
    false
}

/// Takes the stand-in pad for the title's device in use, once it is paired. The key's or mouse
/// button's device it replaces is kept for [`give_back_pad_device`].
pub fn claim_pad_device() {
    let base = base();
    if base == 0 {
        return;
    }
    let paired = pad_paired();
    static PAIRED: AtomicU8 = AtomicU8::new(2);
    if PAIRED.load(Relaxed) != u8::from(paired) && PAIRED.swap(u8::from(paired), Relaxed) != u8::from(paired) {
        tracing::info!(target: "keyboard_events", paired, "the player's pad pairs with the title, or is let go: its own connected byte");
    }
    if !paired {
        arm_pairing("claim");
        // The pad is taken for the device in use only once it is paired: taken a frame before,
        // the title flashed its controller-disconnected screen once (seen in the title).
        return;
    }
    *lock(&LAST_CLAIM) = Some(Instant::now());
    let at = (base + LAST_SOURCE) as *mut u32;
    // SAFETY: the title's own image data, an aligned u32 it reads and writes the same way.
    let before = unsafe { at.read_volatile() };
    let pad = 0x3012 << 8 | PAD_INDEX;
    if before != pad {
        // SAFETY: as above.
        unsafe { at.write_volatile(pad) };
        if is_keys_source(before) {
            let _ = CLAIMED_FROM.compare_exchange(0, before, Relaxed, Relaxed);
        }
        static SAID: AtomicU64 = AtomicU64::new(0);
        if cfg!(feature = "diagnostics") && SAID.fetch_add(1, Relaxed).is_multiple_of(50) {
            tracing::info!(target: "keyboard_events", before = format_args!("{before:#x}"), now = format_args!("{pad:#x}"), "mouse on a wheel / the map: the pad taken for the device in use");
        }
    }
}

/// Whether a device-in-use source is a key's or a mouse button's (`vk << 8`), not a pad's.
pub fn is_keys_source(source: u32) -> bool {
    source != 0 && source >> 8 < 0x3000
}

/// In play, once nothing has claimed the pad for [`CLAIM_GRACE`] and no real controller was used
/// last: gives the title's device in use back to the key's or mouse button's device the claim
/// replaced, while the stand-in pad is still it. Left with the pad, the title reads the mouse's stick as a held right stick.
pub fn give_back_pad_device() {
    if CLAIMED_FROM.load(Relaxed) == 0 {
        return;
    }
    if pad_first() {
        // A real controller was used last: the pad is the player's, not ours to give back.
        CLAIMED_FROM.store(0, Relaxed);
        return;
    }
    if lock(&LAST_CLAIM).is_some_and(|at| at.elapsed() < CLAIM_GRACE) {
        return;
    }
    let keys = CLAIMED_FROM.swap(0, Relaxed);
    let base = base();
    if base == 0 || keys == 0 {
        return;
    }
    let at = (base + LAST_SOURCE) as *mut u32;
    // SAFETY: the title's own image data, an aligned u32 it reads and writes the same way.
    let now = unsafe { at.read_volatile() };
    if is_keys_source(now) || now & 0xff != PAD_INDEX {
        return;
    }
    // SAFETY: as above.
    unsafe { at.write_volatile(keys) };
    tracing::info!(target: "keyboard_events", before = format_args!("{now:#x}"), now = format_args!("{keys:#x}"), "the device in use given back to the keys");
}

/// The keys reach the title as events of the pad's sources while its reading stays at rest, so the
/// title took the keyboard for the device in use and showed its controller-disconnected screen;
/// with the keys in the reading too, the pad stays in use. Axes only: a value given twice is the
/// same value, a button pressed twice is two presses.
pub fn held_axes() -> [f32; 6] {
    let mut axes = keys_axes(capture());
    // The typing test's triggers go in the reading only, as the hotwiring taps' stick does: the
    // title reads the pad's reading while the pad is the device in use.
    let typed = typing::level();
    if typed > 0.0 {
        claim_pad_device();
        axes[4] = axes[4].max(typed);
        axes[5] = axes[5].max(typed);
    }
    axes
}

fn keys_axes(route: Capture) -> [f32; 6] {
    let (nx, ny) = stick_bits(&NUMPAD);
    let (mx, my) = stick_bits(&MAP_WASD);
    if (mx, my) != (0.0, 0.0) {
        // The map reads the pad's sticks only while the pad is the device in use.
        claim_pad_device();
        return [mx, my, nx, ny, 0.0, 0.0];
    }
    let held = lock(&HELD);
    let eased = eases_triggers(route);
    drill::advance(eased, drill::TRIGGERS.map(|trigger| button_down(&held, trigger)), Instant::now());
    let (lx, ly) = if route.hotwire {
        minigame_left()
    } else if held.is_empty() {
        (0.0, 0.0)
    } else {
        let walk = WALKING.load(Relaxed) && !route.vehicle && !route.menu;
        let stick = |source| axis_value(&held, source) * if walk { WALK_SCALE } else { 1.0 };
        let ramp = lock(&STEER_RAMP);
        let lx = if route.vehicle && ramp.active() { ramp.current } else { stick(0x3010) };
        (lx, -stick(0x3011))
    };
    let axes = [
        lx,
        ly,
        (axis_value(&held, 0x3012) + nx).clamp(-1.0, 1.0),
        (-axis_value(&held, 0x3013) + ny).clamp(-1.0, 1.0),
        axis_value(&held, 0x3009),
        axis_value(&held, 0x300c),
    ];
    let triggers = (axes[4] != 0.0 || axes[5] != 0.0) && (eased || held.iter().any(|h| {
        h.key & (PARTIAL_MARK | PROMPT_MARK) != 0 && matches!(h.source, 0x3009 | 0x300c)
    }));
    drop(held);
    if !pad_first() && !route.vehicle && !route.wheel && (!route.menu || route.trigger_minigame)
        && (triggers || (route.scripted() && axes[..4] != [0.0; 4]))
    {
        claim_pad_device();
    }
    axes
}

const MAP_ACTION: u32 = joaat("INPUT_MAP");
static MAP_SHORTCUT: AtomicU32 = AtomicU32::new(0);
static MAP_KEY_TAKEN: AtomicU32 = AtomicU32::new(0);

#[derive(Clone, Copy, PartialEq, Debug)]
enum MapVia {
    Idle,
    Pause { since: Instant },
    Menu { since: Instant },
    /// The pause list's accept tapped until the map comes; `back`: on the way back, Esc tapped
    /// like Enter on the way in, until the list goes.
    Taps { back: bool, shown: Instant, tap: Instant, down: bool, taps: u32 },
    /// The list took the accept; the map is coming.
    Opening { since: Instant },
    /// The map is up; when it closes back to the pause list, that list is closed too.
    Map,
    Closing { since: Instant },
}

impl MapVia {
    const HOLD: Duration = Duration::from_millis(100);
    const SETTLE: Duration = Duration::from_millis(150);
    const TAP: Duration = Duration::from_millis(150);
    const WAIT: Duration = Duration::from_secs(2);
    const TAPS: u32 = 6;

    fn taps(back: bool, now: Instant) -> Self {
        Self::Taps { back, shown: now, tap: now, down: false, taps: 0 }
    }
}

struct MapShortcut {
    step: MapVia,
    pause: u32,
    accept: u32,
    back: u32,
}

impl MapShortcut {
    fn button(&self, back: bool) -> u32 {
        if back { self.back } else { self.accept }
    }

    fn cancel(&self, me: Relay) {
        let code = match self.step {
            MapVia::Pause { .. } => self.pause,
            MapVia::Taps { back, down: true, .. } => self.button(back),
            _ => return,
        };
        me.send(code, 11, 0.0);
    }
}

static MAP_VIA: Mutex<Option<MapShortcut>> = Mutex::new(None);

fn map_via_pause(me: Relay, key: u32, kind: u32, route: Capture) -> bool {
    if key == 0 {
        return false;
    }
    if kind == 11 {
        return MAP_KEY_TAKEN.compare_exchange(key, 0, Relaxed, Relaxed).is_ok();
    }
    if kind != 7 {
        return false;
    }
    if MAP_KEY_TAKEN.load(Relaxed) == key {
        return true;
    }
    let shortcut = MAP_SHORTCUT.load(Relaxed);
    if shortcut == 0 {
        return false;
    }
    let mut via = lock(&MAP_VIA);
    if let Some(active) = via.as_ref() {
        if !matches!(active.step, MapVia::Map | MapVia::Opening { .. }) {
            active.cancel(me);
            *via = None;
        }
        return false;
    }
    if key != shortcut || route.menu || route.wheel || route.minigame() {
        return false;
    }
    let code = |name: &str| deep_code(first_key_of(joaat(name))?);
    let (Some(pause), Some(accept), Some(back)) = (
        code("INPUT_FRONTEND_PAUSE"),
        code("INPUT_GAME_MENU_ACCEPT"),
        code("INPUT_GAME_MENU_CANCEL"),
    ) else {
        return false;
    };
    me.send(pause, 7, 1.0);
    *via = Some(MapShortcut { step: MapVia::Pause { since: Instant::now() }, pause, accept, back });
    MAP_KEY_TAKEN.store(key, Relaxed);
    true
}

fn map_via_pause_poll(me: Relay) {
    let route = capture();
    let mut via = lock(&MAP_VIA);
    let Some(active) = via.as_mut() else { return };
    if SETTINGS_MENU_OPEN.load(Relaxed) || pad_first() || MAP_SHORTCUT.load(Relaxed) == 0 {
        active.cancel(me);
        *via = None;
        return;
    }
    let send = |code, kind| me.send(code, kind, if kind == 7 { 1.0 } else { 0.0 });
    let now = Instant::now();
    let (menu, map) = (route.menu, route.map);
    let after = |since: Instant, wait: Duration| now.saturating_duration_since(since) >= wait;
    active.step = match active.step {
        MapVia::Idle => MapVia::Idle,
        MapVia::Pause { since } if after(since, MapVia::HOLD) => {
            send(active.pause, 11);
            MapVia::Menu { since }
        }
        MapVia::Menu { .. } if menu => MapVia::taps(false, now),
        MapVia::Menu { since } if after(since, MapVia::WAIT) => {
            tracing::info!(target: "keyboard_events", "map shortcut: the pause menu did not open");
            MapVia::Idle
        }
        MapVia::Taps { back, shown, tap, down: true, taps } if after(tap, MapVia::HOLD) => {
            send(active.button(back), 11);
            MapVia::Taps { back, shown, tap: now, down: false, taps }
        }
        MapVia::Taps { back: false, down: false, .. } if map => MapVia::Map,
        MapVia::Taps { back: false, down: false, .. } if !menu => MapVia::Opening { since: now },
        MapVia::Taps { back: true, down: false, .. } if !menu => MapVia::Idle,
        MapVia::Taps { back, down: false, taps, .. } if taps >= MapVia::TAPS => {
            if back {
                tracing::info!(target: "keyboard_events", taps, "map shortcut: the pause menu did not close");
            } else {
                tracing::info!(target: "keyboard_events", taps, "map shortcut: the pause menu's Map row was not taken");
            }
            MapVia::Idle
        }
        MapVia::Taps { back, shown, tap, down: false, taps }
            if after(shown, MapVia::SETTLE) && (taps == 0 || after(tap, MapVia::TAP)) =>
        {
            send(active.button(back), 7);
            MapVia::Taps { back, shown, tap: now, down: true, taps: taps + 1 }
        }
        MapVia::Opening { .. } if map => MapVia::Map,
        MapVia::Opening { since } if menu || after(since, MapVia::WAIT) => {
            tracing::info!(target: "keyboard_events", menu, "map shortcut: the map did not open");
            MapVia::Idle
        }
        MapVia::Map if !map => MapVia::Closing { since: now },
        MapVia::Closing { .. } if map => MapVia::Map,
        // Closed back to the pause list M opened: close that too, back to play.
        MapVia::Closing { .. } if menu => MapVia::taps(true, now),
        MapVia::Closing { since } if after(since, MapVia::WAIT) => MapVia::Idle,
        same => same,
    };
    if active.step == MapVia::Idle {
        *via = None;
    }
}

/// A radio key (one the binds give INPUT_VEH_NEXT_RADIO or INPUT_VEH_RADIO_WHEEL: Period, or a
/// key of the player's) in a vehicle: held past [`RADIO_HOLD`], d-pad left (held: the radio menu;
/// in a car both radio actions are off and the d-pad is what opens it); tapped, the d-pad button of
/// its other action that is on (a key also on INPUT_REVEAL_HUD: d-pad down, the HUD and the objective), else
/// a double tap of d-pad left: in a car d-pad left tapped once is the left indicator, and twice the
/// radio on / off (a player's taps of X in a car, run 20261213-014720). A key press
/// comes once, with no repeats while it is held, so the hold is timed by the pad's poll and both
/// buttons go in the stand-in pad's reading ([`radio_key_buttons`]), as the arrows' d-pad does.
const RADIO_HOLD: Duration = Duration::from_millis(175);
/// How long a tap holds its button in the reading: polls come every frame or so.
const RADIO_TAP: Duration = Duration::from_millis(150);
/// A d-pad left tap's two presses: each this long, with as long between them.
const RADIO_DOUBLE: Duration = Duration::from_millis(80);

#[derive(Debug, Clone, Copy, PartialEq)]
enum RadioZ {
    Idle,
    Down { key: u32, at: Instant, tap: u32 },
    Radio { key: u32 },
    /// `again`: a d-pad left tap, pressed a second time after [`RADIO_DOUBLE`] up.
    Tap { until: Instant, source: u32, again: bool },
    /// Between a double tap's two presses.
    Gap { until: Instant, source: u32 },
}

impl RadioZ {
    /// `tap`: the d-pad source a tap of the key holds.
    fn press(&mut self, key: u32, tap: u32, now: Instant) {
        if !self.holds(key) {
            *self = Self::Down { key, at: now, tap };
        }
    }

    /// Whether the release was this key's.
    fn release(&mut self, key: u32, now: Instant) -> bool {
        match *self {
            Self::Down { key: k, at, tap } if k == key => {
                *self = if now.duration_since(at) >= RADIO_HOLD {
                    Self::Idle
                } else if tap == DPAD_LEFT {
                    Self::Tap { until: now + RADIO_DOUBLE, source: tap, again: true }
                } else {
                    Self::Tap { until: now + RADIO_TAP, source: tap, again: false }
                };
                true
            }
            Self::Radio { key: k } if k == key => {
                *self = Self::Idle;
                true
            }
            _ => false,
        }
    }

    fn holds(&self, key: u32) -> bool {
        matches!(*self, Self::Down { key: k, .. } | Self::Radio { key: k } if k == key)
    }

    /// (a tap's d-pad source, d-pad left held) in the reading now.
    fn buttons(&mut self, now: Instant) -> (Option<u32>, bool) {
        match *self {
            Self::Down { key, at, .. } if now.duration_since(at) >= RADIO_HOLD => {
                *self = Self::Radio { key };
                (None, true)
            }
            Self::Radio { .. } => (None, true),
            Self::Tap { until, source, .. } if now < until => (Some(source), false),
            Self::Tap { until, source, again: true } => {
                *self = Self::Gap { until: until + RADIO_DOUBLE, source };
                (None, false)
            }
            Self::Gap { until, .. } if now < until => (None, false),
            Self::Gap { source, .. } => {
                *self = Self::Tap { until: now + RADIO_DOUBLE, source, again: false };
                (Some(source), false)
            }
            Self::Tap { .. } => {
                *self = Self::Idle;
                (None, false)
            }
            _ => (None, false),
        }
    }
}

static RADIO_Z: Mutex<RadioZ> = Mutex::new(RadioZ::Idle);

/// The yaw actions of planes and helicopters (the rudder).
const YAW_ACTIONS: [u32; 4] = [
    joaat("INPUT_VEH_PLANE_YAW_LEFT"),
    joaat("INPUT_VEH_FLY_YAW_LEFT"),
    joaat("INPUT_VEH_PLANE_YAW_RIGHT"),
    joaat("INPUT_VEH_FLY_YAW_RIGHT"),
];

fn is_radio(id: u32) -> bool {
    id == VEH_RADIO_ACTION || id == VEH_RADIO_WHEEL
}

pub fn radio_wheel_held() -> bool {
    matches!(*lock(&RADIO_Z), RadioZ::Radio { .. })
}

/// The radio menu is open: held open by a radio key ([`radio_wheel_held`]), or any other wheel in a
/// vehicle that no weapon wheel key or the car's aim opened (X, the d-pad left's home key, opens the
/// radio too; the weapon wheel's tab action is on there, so it read as a weapon wheel and the mouse
/// scrolled the stations).
pub fn radio_wheel_open() -> bool {
    radio_wheel_held() || (vehicle_wheel_up() && !WEAPON_WHEEL.load(Relaxed))
}

/// A wheel is up in a vehicle (the radio menu, as soon as it opens: its prompts ask their pictures
/// before [`radio_wheel_open`] can tell the radio from the weapon wheel).
pub fn vehicle_wheel_up() -> bool {
    let route = capture();
    route.vehicle && route.wheel
}

/// The radio key's buttons for the stand-in pad's reading, each poll: (a tap's d-pad source
/// 0x3000..=0x3003, d-pad left held).
pub fn radio_key_buttons() -> (Option<u32>, bool) {
    let dpad = button_key_poll();
    panel_poll();
    let (tap, held) = lock(&RADIO_Z).buttons(Instant::now());
    (tap.or(dpad), held)
}

/// The d-pad source a tap of radio key `key` holds: that of its first other bound action that is
/// on, if it is on the d-pad, else d-pad left (the next station).
fn radio_tap_source(key: u32) -> u32 {
    let others: Vec<u32> = profile().by_action.iter()
        .filter(|(id, keys)| !is_radio(*id) && keys.contains(&key))
        .map(|(id, _)| *id)
        .collect();
    resolve_active_sources(&others)
        .and_then(|(_, sources)| sources.first().map(|s| s.0))
        .filter(|s| (0x3000..=0x3003).contains(s))
        .unwrap_or(DPAD_LEFT)
}

/// Whether the key's event is a radio key's in a vehicle ([`RadioZ`]), and so not its deep binds':
/// on foot, and in menus, the key does its binds. In a plane a key bound to a yaw action that is on
/// is the rudder, not the radio (the radio key's press went to [`RadioZ`] in every vehicle, and Z
/// never yawed a plane).
fn radio_key(key: u32) -> bool {
    let route = capture();
    let radio = profile().by_action.iter().any(|(id, keys)| is_radio(*id) && keys.contains(&key));
    let yaw = || profile().actions(key).iter().any(|&id| YAW_ACTIONS.contains(&id) && active(id));
    if !radio || !route.vehicle || route.menu || yaw() {
        return false;
    }
    let tap = radio_tap_source(key);
    if cfg!(feature = "diagnostics") {
        tracing::info!(target: "keyboard_events", key = format_args!("{key:#x}"), radio_on = active(VEH_RADIO_ACTION), wheel_on = active(VEH_RADIO_WHEEL), tap = format_args!("{tap:#x}"), "radio key: a press in a vehicle");
    }
    lock(&RADIO_Z).press(key, tap, Instant::now());
    true
}

const NEXT_CAMERA: u32 = joaat("INPUT_NEXT_CAMERA");
const CAMERA_ACTIONS: [u32; 2] = [NEXT_CAMERA, joaat("INPUT_SWITCH_CAMERA")];
/// The camera key let go within this long in a vehicle is a camera change; held longer it is only
/// the cinematic camera (its own lines).
const CAMERA_HOLD: Duration = Duration::from_millis(250);
/// The HUD view's CAMERA button (the pad's 0x3007 while the view is up).
const VIEW_CAMERA: u32 = 0x3007;

/// The camera key (the binds give it INPUT_NEXT_CAMERA "unless RICO_IN_VEHICLE") in a vehicle: the
/// key holds the cinematic camera through its own lines, and the camera change, which at the press
/// undid the cinematic camera, comes only from a tap. The pad's camera button is not pulsed: in a
/// vehicle it is also the door and the vehicle's other actions.
#[derive(Debug, Clone, Copy, PartialEq)]
enum CameraKey {
    Idle,
    Down { key: u32, at: Instant },
}

impl CameraKey {
    fn press(&mut self, key: u32, now: Instant) {
        if !matches!(*self, Self::Down { key: k, .. } if k == key) {
            *self = Self::Down { key, at: now };
        }
    }

    /// Whether the release is a tap: a camera change.
    fn release(&mut self, key: u32, now: Instant) -> bool {
        let Self::Down { key: k, at } = *self else {
            return false;
        };
        if k != key {
            return false;
        }
        *self = Self::Idle;
        now.duration_since(at) < CAMERA_HOLD
    }
}

static CAMERA_KEY: Mutex<CameraKey> = Mutex::new(CameraKey::Idle);

/// Pad events due later, one per poll: the HUD view's CAMERA button let go 80 ms after the camera
/// key pressed it, and a camera change out of the view (its CAMERA button down 450 ms after the
/// view's button: the view is up about 300 ms after its button, and at 250 ms the press came before
/// it and did nothing; up 80 ms later, the view's button up at 650 ms).
static PULSES: Mutex<[Vec<(Instant, u32, u32)>; 2]> = Mutex::new([Vec::new(), Vec::new()]);

fn pulse(slot: usize, steps: &[(u64, u32, u32)]) {
    let now = Instant::now();
    lock(&PULSES)[slot] = steps.iter().map(|&(ms, source, kind)| (now + Duration::from_millis(ms), source, kind)).collect();
}

/// The loader has the title's view update ask [`take_view_step`] with its View query (a vehicle's
/// camera change without the HUD view).
pub static VIEW_STEP_HOOKED: AtomicBool = AtomicBool::new(false);
/// When a camera change was asked of the view update (`now_ms`, 0: none).
static VIEW_STEP_AT: AtomicU64 = AtomicU64::new(0);
/// How long an asked camera change waits for the view update before it is dropped (the update
/// runs each frame in play; where it does not, a change asked then must not come later).
const VIEW_STEP_WAIT_MS: u64 = 250;

/// A camera change for the view update's next View query.
pub fn ask_view_step() {
    VIEW_STEP_AT.store(now_ms(), Relaxed);
}

/// A camera change asked at `at` (0: none) is still for the view update at `now`.
fn view_step_in_time(at: u64, now: u64) -> bool {
    at != 0 && now.saturating_sub(at) <= VIEW_STEP_WAIT_MS
}

/// Whether a camera change is waiting for the view update (still in time); it stays asked.
pub fn view_step_asked() -> bool {
    view_step_in_time(VIEW_STEP_AT.load(Relaxed), now_ms())
}

/// The view update's View query: whether a camera change was asked (in time), taken once.
pub fn take_view_step() -> bool {
    view_step_in_time(VIEW_STEP_AT.swap(0, Relaxed), now_ms())
}

/// Whether `key` reaches a camera line (INPUT_NEXT_CAMERA, INPUT_SWITCH_CAMERA) through a
/// stand-in (a conditional line).
fn camera_line_key(key: u32) -> bool {
    profile().by_action.iter()
        .filter(|(id, _)| CAMERA_ACTIONS.contains(id))
        .flat_map(|(_, keys)| keys)
        .any(|&k| k != key && real_key(k) == key && deep_code(k).is_some())
}

/// A key's press or release, for [`CameraKey`]: in a vehicle, out of menus.
fn camera_key(me: Relay, key: u32, kind: u32) {
    let route = capture();
    let now = Instant::now();
    if kind == 7 {
        let mut camera = lock(&CAMERA_KEY);
        if (!route.vehicle && !VIEW_STEP_HOOKED.load(Relaxed)) || route.menu || !camera_line_key(key) {
            *camera = CameraKey::Idle;
        } else {
            camera.press(key, now);
        }
        return;
    }
    if kind != 11 || !lock(&CAMERA_KEY).release(key, now) {
        return;
    }
    if !route.vehicle {
        // On foot the key's camera lines reach no camera step of the title's (V tapped four
        // times: the view stayed). A tap is View's step there, as the pad's View button: not
        // while aiming (the key is the sight), nor while a prompt shows the key (inspect, a
        // smoke: the key is that prompt's), and only where the title's View would step.
        let free = !crate::turn::aiming_now()
            && prompt_showing(key).is_none()
            && !route.wheel
            && !prompt_for_any(&MENU_BACK_ACTIONS);
        if first!(200) {
            tracing::info!(target: "keyboard_events", key = format_args!("{key:#x}"), free, "camera key: a tap on foot, the camera change");
        }
        if free {
            ask_view_step();
        }
        return;
    }
    // The HUD view open (Z held): its CAMERA line shows the key. The key's camera line is
    // blocked in a vehicle, so the prompt gives the key no button of its own: the tap presses
    // the view's CAMERA button (the prompt's), once, as the pad does there.
    let view_prompt = prompt_showing(key).filter(|p| p.action == Some(NEXT_CAMERA));
    if first!(200) {
        tracing::info!(target: "keyboard_events", key = format_args!("{key:#x}"), in_view = view_prompt.is_some(), "camera key: a tap in a vehicle, the camera change");
    }
    if let Some(prompt) = view_prompt {
        if pad_ready("camera") {
            let button = prompt.source.unwrap_or(VIEW_CAMERA);
            me.send(button, 7, 1.0);
            pulse(0, &[(80, button, 11)]);
        }
    } else if VIEW_STEP_HOOKED.load(Relaxed) {
        // The title's view update takes it as a View press of its own: the next camera at once,
        // with no HUD view opened.
        ask_view_step();
    } else if pad_ready("camera") {
        // Out of the view a vehicle's camera changes only there: the view's button (d-pad down)
        // held and its CAMERA button (the pad's 0x3007 there) tapped, as on the pad. The key's
        // own camera inputs did nothing in a vehicle.
        me.send(DPAD_DOWN, 7, 1.0);
        pulse(1, &[(450, VIEW_CAMERA, 7), (530, VIEW_CAMERA, 11), (650, DPAD_DOWN, 11)]);
    }
}

// The menu watch has no TEB. The next pad poll or key event on a title
// thread must retire lost holds before accepting a new press of the same key.
static CHECK_INTERACTION_HOLDS: AtomicBool = AtomicBool::new(false);

fn check_interaction_holds(deep: &[DeepPress], me: Relay) {
    if CHECK_INTERACTION_HOLDS.swap(false, Relaxed) {
        release_lost_interactions(deep, &mut lock(&HELD), me.emit());
    }
}

/// Each poll of the stand-in pad (the title's thread): the map shortcut's steps and the pad events
/// due ([`PULSES`]).
pub fn camera_key_poll() {
    let Some(me) = relay_target() else { return };
    if CHECK_INTERACTION_HOLDS.load(Relaxed) {
        check_interaction_holds(&lock(&GESTURES).held, me);
    }
    map_via_pause_poll(me);
    let now = Instant::now();
    for steps in lock(&PULSES).iter_mut() {
        if let Some(&(at, source, kind)) = steps.first()
            && now >= at
        {
            me.send(source, kind, if kind == 7 { 1.0 } else { 0.0 });
            steps.remove(0);
        }
    }
}

const PICKUP: u32 = joaat("INPUT_PICKUP");
const SCAN_TARGET: u32 = 0x113b_9618;
const STUDY: u32 = joaat("INPUT_INTERACT_LOCKON_STUDY_BINOCULARS");
// The two of the title's 168 weapons it flags as binoculars.
const BINOCULARS: [u32; 2] = [0x9b1c_613c, 0xa120_af7b];
static STUDY_ALLOWED: AtomicBool = AtomicBool::new(false);
static ARMED: AtomicBool = AtomicBool::new(false);

pub fn set_selected_weapon(weapon: Option<u32>) {
    let study = allows_study(weapon);
    STUDY_ALLOWED.store(study, Relaxed);
    ARMED.store(weapon.is_some() && !study, Relaxed);
}

fn allows_study(weapon: Option<u32>) -> bool {
    weapon.is_some_and(|weapon| weapon == 0 || BINOCULARS.contains(&weapon))
}

#[derive(Clone, Copy)]
struct Interaction {
    action: u32,
    button: u32,
}

const PICK_UP: Interaction = Interaction { action: PICKUP, button: 0x3008 };
const STUDY_ANIMAL: Interaction = Interaction { action: STUDY, button: 0x300b };
const INTERACTIONS: [Interaction; 2] = [PICK_UP, STUDY_ANIMAL];

impl Interaction {
    fn matches(self, picture: u32, action: u32, exclusive: impl Fn() -> bool) -> bool {
        const GENERIC_INTERACTION: u32 = 0x76a2_73f9;
        action == self.action || (action == GENERIC_INTERACTION
            && crate::prompts::pad_source_of_picture(picture as i32) == Some((self.button, 0, 0))
            && exclusive())
    }

    fn offered(self, shown: &[(u32, u32, bool)], exclusive: impl Fn() -> bool) -> bool {
        shown.iter().any(|&(n, id, usable)| usable && self.matches(n, id, &exclusive))
    }

    fn picture(self, shown: impl Iterator<Item = DrawnPrompt>, picture: u32, exclusive: impl Fn() -> bool) -> bool {
        shown.filter(|p| p.picture == picture)
            .map(|p| (p.live, p.usable, self.matches(p.picture, p.action, &exclusive)))
            .max()
            .is_some_and(|(_, _, offered)| offered)
    }
}

fn binding_front(id: u32, codes: &[u32], pad_first: bool, primary: Option<u32>) -> Option<usize> {
    if let Some(interaction) = INTERACTIONS.iter().find(|i| i.action == id)
        && codes.iter().any(|&code| is_deep_key_code(code))
        && let Some(index) = codes.iter().position(|&code| code == interaction.button)
    {
        return (index != 0).then_some(index);
    }
    preferred_front_index(codes, pad_first, primary)
}

fn interactions(study: bool) -> impl Iterator<Item = Interaction> {
    INTERACTIONS.into_iter().filter(move |i| i.action != STUDY || study)
}

fn available_interactions() -> impl Iterator<Item = Interaction> {
    let route = capture();
    interactions(STUDY_ALLOWED.load(Relaxed)).filter(move |_| !route.menu && !route.wheel && !route.vehicle)
}

// The scanner can keep the plain RB picture even when Cover Aim last asked for it.
// Only the usable target row owns that button. It is a phone menu, so the usual
// on-foot weapon check for studying an animal does not apply.
fn scan_button(row: DrawnPrompt) -> Option<u32> {
    if row.live && row.usable && row.action == SCAN_TARGET
        && crate::prompts::pad_source_of_picture(row.picture as i32) == Some((STUDY_ANIMAL.button, 0, 0))
    {
        Some(STUDY_ANIMAL.button)
    } else {
        None
    }
}

pub(crate) fn interaction_picture_key(picture: u32) -> Option<u32> {
    let (button, 0, 0) = crate::prompts::pad_source_of_picture(picture as i32)? else { return None };
    let menu = capture().menu;
    if button == STUDY_ANIMAL.button
        && drawn_prompts()?.any(|p| p.picture == picture && ((menu && p.live && p.action == STUDY) || scan_button(p).is_some()))
    {
        return own_key(STUDY);
    }
    let interaction = available_interactions().find(|i| i.button == button)?;
    let action = find_action(interaction.action);
    let offered = interaction.picture(drawn_prompts()?, picture, || action_active(action) && exclusive::now(action));
    offered.then(|| own_key(interaction.action)).flatten()
}

fn release_lost_interactions(deep: &[DeepPress], held: &mut Vec<HeldKey>, mut send: impl FnMut(u32, u32, f32)) {
    while let Some(marked) = held.iter().map(|h| h.key).find(|&marked| {
        marked & INTERACTION_MARK != 0 && !deep.iter().any(|p| p.key == (marked & !INTERACTION_MARK))
    }) {
        apply_release(held, marked, &mut send);
    }
}

fn interaction_button(key: u32) -> Option<u32> {
    if key_drives(key, STUDY)
        && let Some(button) = drawn_prompts()?.find_map(scan_button)
        && pad_ready("interaction")
    {
        return Some(button);
    }
    available_interactions()
        .filter(|i| key_drives(key, i.action))
        .chain(armed_study(key))
        .find_map(|i| {
            let action = find_action(i.action);
            (action_active(action) && i.offered(&screen_prompts()?, || exclusive::now(action))
                && first_pad_source(action) == Some(i.button) && pad_ready("interaction")).then_some(i.button)
        })
}

fn armed_study(key: u32) -> Option<Interaction> {
    let route = capture();
    (ARMED.load(Relaxed) && !route.menu && !route.wheel && !route.vehicle
        && home_key(&profile().homes, STUDY_ANIMAL.button, true) == Some(key)).then_some(STUDY_ANIMAL)
}

/// A menu's own right stick click (a wAInk card's tabs, the map's): its prompt shows the key that
/// does it (C), so R3's home key there does nothing.
const MENU_RS_ACTIONS: [u32; 3] = [joaat("INPUT_GAME_MENU_RS"), joaat("INPUT_FRONTEND_RS"), joaat("INPUT_MAP_MENU_RS")];
/// A menu's back prompt (wAInk's and the phone's BACK, the pause menu's): a menu is up, so R3's
/// home key is no camera step there. wAInk's vehicle card draws its tabs outside the title's
/// prompt table; only its BACK is in it.
const MENU_BACK_ACTIONS: [u32; 2] = [joaat("INPUT_GAME_MENU_CANCEL"), joaat("INPUT_FRONTEND_CANCEL")];

/// A press or release of the menus' RS key (C) while a menu's back prompt is on screen and none of
/// the key's own actions is on: the key holds the pad's R3, as R3's home key (V) did there before
/// it went quiet in menus. Cards whose page flip is an unnamed R3 action with no key of its own
/// (the gun shop's, gun modding's) flip on C as their prompt shows.
fn menu_rs_key(key: u32) -> Option<bool> {
    let rs_key = profile().keys(joaat("INPUT_GAME_MENU_RS")).iter().any(|&k| real_key(k) == key);
    if !rs_key || !prompt_for_any(&MENU_BACK_ACTIONS) || key_busy(key, &[]) || !pad_ready("menu rs") {
        return None;
    }
    if first!(200) {
        tracing::info!(target: "keyboard_events", key = format_args!("{key:#x}"), "menu RS key: a menu's back on screen and none of the key's own actions on, the pad's R3");
    }
    Some(true)
}

/// A press or release of R3's home key (V) on foot, taken whole:
/// - aiming, with no prompt showing the key: the key holds the pad's R3 itself and sends nothing
///   of its own. The pad's R3 there is the sight alone; the key's own input also reached the RB
///   actions bound to it (the lock-on study swung the view up as a scope came on) and the title
///   reads the sight from the button;
/// - a menu's RS or back prompt on screen (wAInk, its vehicle card's tabs shown on C, the pause
///   menu) and no usable prompt showing the key: the key does nothing (its own input reached the
///   card's R3 actions and switched the tab).
fn sight_key(key: u32) -> Option<bool> {
    if !profile().homes.contains(&(PAD_R3, key)) {
        return None;
    }
    let sight = crate::turn::aiming_now() && prompt_showing(key).is_none();
    // Map options can appear inside a marker card, outside the prompt table.
    let menu = !sight && !prompt_showing(key).is_some_and(|p| p.usable) && !drives_map_option(key)
        && prompt_for_any(&[MENU_RS_ACTIONS.as_slice(), &MENU_BACK_ACTIONS].concat());
    if (sight && !pad_ready("sight")) || (!sight && !menu) {
        return None;
    }
    if first!(200) {
        tracing::info!(target: "keyboard_events", key = format_args!("{key:#x}"), sight, menu, "R3's home key: aiming, the pad's R3 alone (the sight); a menu's RS on screen, nothing");
    }
    Some(sight)
}

/// The pad button a key holds for a prompt that shows it: the prompt's action's button, also when
/// the binds give the key that action. The title reads many of its prompts' holds and lifts from the
/// pad button itself, not from the action a key's own input holds: the kettlebell's LIFT (left and
/// right click, the pad's triggers) did nothing with both actions held at 1.0 by the keys, and lifted
/// with the triggers' buttons held. Both inputs go down and up together, so the action is pressed once.
fn prompt_source(prompt: KeyPrompt) -> Option<u32> {
    prompt.source.filter(|s| (0x3000..=0x300d).contains(s))
}

/// A key bound to the prompt can hold its button even while the key has
/// other actions. A greyed prompt never takes a button.
fn prompt_hold(
    prompt: Option<KeyPrompt>,
    drives: impl FnOnce(u32) -> bool,
    busy: impl FnOnce() -> bool,
) -> (Option<u32>, bool) {
    let Some(prompt) = prompt.filter(|p| p.usable) else { return (None, false) };
    let source = prompt_source(prompt);
    let blocked = source.is_some() && !prompt.borrowed.or(prompt.action).is_some_and(drives) && busy();
    (source.filter(|_| !blocked), blocked)
}

/// A key of the binds pressed or released while a prompt shows it: the prompt's button is held for
/// as long as the key is, so the key shown does what the prompt says, as the button would. Esc does
/// it always (its pause gives way, `RICO_ESC_PROMPT`); another key only while none of its own
/// actions is active, so it never does two things at once.
fn prompt_button(me: Relay, key: u32, prompt: Option<KeyPrompt>, gave_way: bool) {
    if key == ESC {
        ESC_SPENT.store(prompt.is_some(), Relaxed);
    } else if prompt.is_none() {
        return;
    }
    let (source, busy) = prompt_hold(prompt, |id| key_drives(key, id), || {
        key != ESC && !gave_way && key_busy(key, &[])
    });
    if let Some(prompt) = prompt {
        controls::prompted(prompt.action, prompt.source, busy);
    }
    if first!(400) {
        tracing::info!(
            target: "keyboard_events",
            key = format_args!("{key:#x}"),
            prompt = prompt.is_some(),
            action = ?prompt.and_then(|p| p.action).map(|id| format!("{id:08x}")),
            prompt_source = ?prompt.and_then(|p| p.source).map(|s| format!("{s:#x}")),
            busy,
            sent = ?source.map(|s| format!("{s:#x}")),
            "key pressed: a prompt on screen shows it (Esc then not the pause)"
        );
    }
    // Not before the stand-in pad is paired: an unpaired pad's button brings up the title's
    // controller-disconnected screen. The key then acts as the key alone.
    if let Some(source) = source.filter(|_| gave_way || pad_ready("prompt")) {
        apply_press_many(&mut lock(&HELD), PROMPT_MARK | key, &[(source, is_axis(source), 1.0)], me.emit());
    }
}

/// A `Key^` key held this long is a hold: from then it holds its action's pad button.
const BUTTON_HOLD: Duration = Duration::from_millis(250);
/// How long a `Key^` key's tap holds the key's own input down (the title reads it each frame).
const BUTTON_TAP: Duration = Duration::from_millis(60);

/// The pad button of the first of `key`'s `lines` whose action is on.
fn action_button(key: u32, lines: &[(u32, u32)]) -> Option<u32> {
    lines.iter()
        .filter(|(vk, _)| *vk == key)
        .map(|&(_, id)| find_action(id))
        .filter(|&action| action_active(action))
        .find_map(|action| first_pad_source(action).filter(|s| (0x3000..=0x300d).contains(s)))
}

/// The pad button a press of `key` waits on for its `Key^` lines: the button of the first such
/// action that is on (out of menus, and not for a key with conditional lines).
fn button_for(key: u32) -> Option<u32> {
    if base() == 0 || capture().menu || profile().conditions.iter().any(|c| c.0 == key) {
        return None;
    }
    action_button(key, &profile().buttons)
}

/// The pad button a press of `key` holds for its `Key@` lines: the button of the first such action
/// that is on, in a helicopter or a plane (out of menus): every vehicle's actions are on in every
/// vehicle, and in a car Z is the HUD view and C the look behind.
fn direct_button(key: u32) -> Option<u32> {
    if base() == 0 || capture().menu || SEAT.load(Relaxed) & AIR == 0 {
        return None;
    }
    action_button(key, &profile().direct)
}

impl Gestures {
    fn start(&mut self, me: Relay, key: u32, route: Capture) -> Press {
        if let Some(i) = self.taps.iter().position(|t| t.key == key) {
            self.taps.swap_remove(i).end(me.emit());
        }
        if let Some(button) = direct_button(key).filter(|_| pad_ready("Key@")) {
            tracing::info!(target: "keyboard_events", key = format_args!("{key:#x}"), button = format_args!("{button:#x}"), "key pressed: a Key@ key, its action's pad button");
            hold_button(me, DIRECT_MARK | key, button);
            return Press::Button(DIRECT_MARK);
        }
        if let Some(button) = interaction_button(key) {
            hold_button(me, INTERACTION_MARK | key, button);
            return Press::Button(INTERACTION_MARK);
        }
        if let Some(button) = button_for(key) {
            return Press::Waiting { at: Instant::now(), button };
        }
        if !capture().vehicle && let Some(holds) = sight_key(key).or_else(|| menu_rs_key(key)) {
            if !holds {
                return Press::Silent;
            }
            hold_button(me, DIRECT_MARK | key, PAD_R3);
            return Press::Button(DIRECT_MARK);
        }
        press_sources(me, key, route)
    }

    fn tap(&mut self, me: Relay, key: u32, button: u32) {
        let pad = tap_dpad(capture().vehicle, button);
        let (pulse, duration) = if let Some(source) = pad {
            (Pulse::Pad(source), RADIO_TAP)
        } else {
            let Some(code) = deep_code(key) else { return };
            me.send(code, 7, 1.0);
            (Pulse::Key(code), BUTTON_TAP)
        };
        self.taps.push(Tap { key, until: Instant::now() + duration, pulse });
        tracing::info!(target: "keyboard_events", key = format_args!("{key:#x}"), ?pad, "button key tapped");
    }
}

/// The d-pad button a tap of a `Key^` key pulses instead of its own input: in a vehicle, its
/// action's d-pad button. The title takes the phone in a vehicle from the pad's reading (its d-pad
/// up, as Arrow Up gives it through `gameinput`); B's own input (INPUT_PHONE's key binding) and an
/// Arrow Up key event did nothing there. On foot the key's own input keeps B's other actions (fire
/// mode, scope).
fn tap_dpad(in_vehicle: bool, button: u32) -> Option<u32> {
    (in_vehicle && (0x3000..=0x3003).contains(&button)).then_some(button)
}

impl Tap {
    fn end(&self, mut send: impl FnMut(u32, u32, f32)) {
        if let Pulse::Key(code) = self.pulse {
            send(code, 11, 0.0);
        }
    }
}

/// Each poll of the stand-in pad: a `Key^` key held past [`BUTTON_HOLD`] holds its button, a tap's
/// own input goes up when the tap is over.
fn button_key_poll() -> Option<u32> {
    // Pair the stand-in pad as soon as there is play, so the pad buttons keys press (B's hold)
    // never come from an unpaired pad.
    if base() != 0 && !capture().menu && !pad_paired() {
        arm_pairing("play");
    }
    let me = relay_target()?;
    let now = Instant::now();
    let mut gestures = lock(&GESTURES);
    for p in &mut gestures.held {
        if let Press::Waiting { at, button } = p.press
            && now.saturating_duration_since(at) >= BUTTON_HOLD && pad_ready("Key^ hold")
        {
            tracing::info!(target: "keyboard_events", key = format_args!("{:#x}", p.key), button = format_args!("{button:#x}"), "key held: a hold of a Key^ key, its action's pad button");
            hold_button(me, BUTTON_MARK | p.key, button);
            p.press = Press::Button(BUTTON_MARK);
        }
    }
    let mut dpad = None;
    gestures.taps.retain(|tap| {
        if now >= tap.until {
            tap.end(me.emit());
            return false;
        }
        if let Pulse::Pad(source) = tap.pulse {
            dpad = Some(source);
        }
        true
    });
    dpad
}

/// The character panel's key (a native key whose line opens it: Alt) let go within this long, with
/// no other key pressed meanwhile, is a tap: the panel stays open.
const PANEL_TAP: Duration = Duration::from_millis(250);
const SHOW_SWITCH_CHARACTER: u32 = joaat("INPUT_SHOW_SWITCH_CHARACTER");

/// The character panel (the pad holds d-pad right; with the partner near, his actions are on its face
/// buttons). Held, the panel's key holds the button as before. Tapped, the panel stays open, so its
/// actions are taken with their own keys alone and not with the panel's key held (Alt with Enter and
/// with Esc are the window's and the desktop's): the next key does its action, and the panel closes
/// when that key is let go. The panel's key again, a menu, or losing keyboard focus closes it.
#[derive(Debug, Clone, Copy, PartialEq)]
enum PanelLatch {
    Idle,
    Down { key: u32, at: Instant, other: bool },
    Open { key: u32 },
    /// Open, and `by` (another key) is down: the panel closes when `by` is let go.
    Closing { key: u32, by: u32 },
}

static PANEL: Mutex<PanelLatch> = Mutex::new(PanelLatch::Idle);

impl PanelLatch {
    /// The next state for a key's press (7) or release (11), whether the event is taken, and the
    /// panel key whose button to let go now. `panel_key`: `key` is the panel's key.
    fn step(self, key: u32, kind: u32, now: Instant, panel_key: bool, in_menu: bool, focused: bool) -> (Self, bool, Option<u32>) {
        match (self, kind) {
            (Self::Open { key: k } | Self::Closing { key: k, .. }, 7) if k == key => (Self::Idle, true, Some(k)),
            (Self::Open { key: k }, 7) => (Self::Closing { key: k, by: key }, false, None),
            (Self::Open { key: k } | Self::Closing { key: k, .. }, 11) if k == key => (self, true, None),
            (Self::Closing { key: k, by }, 11) if by == key => (Self::Idle, false, Some(k)),
            (Self::Down { key: k, at, other }, 7) if k != key && !other => (Self::Down { key: k, at, other: true }, false, None),
            (Self::Down { key: k, at, other }, 11) if k == key => {
                // Focus loss can synthesize a quick release; it must let the button go.
                if focused && !other && now.duration_since(at) < PANEL_TAP && !in_menu {
                    (Self::Open { key }, true, None)
                } else {
                    (Self::Idle, false, None)
                }
            }
            (Self::Idle, 7) if focused && !in_menu && panel_key => (Self::Down { key, at: now, other: false }, false, None),
            _ => (self, false, None),
        }
    }

    fn latched(self) -> Option<u32> {
        match self {
            Self::Open { key } | Self::Closing { key, .. } => Some(key),
            _ => None,
        }
    }

    /// Close active panels without focus; menus only close panels latched by a tap.
    /// The caller must have a relay target before committing this transition.
    fn poll(&mut self, in_menu: bool, focused: bool) -> Option<u32> {
        let key = match *self {
            Self::Down { key, .. } if !focused => key,
            Self::Open { key } | Self::Closing { key, .. } if !focused || in_menu => key,
            _ => return None,
        };
        *self = Self::Idle;
        Some(key)
    }
}

/// The character panel is up: its key held or tapped open. Esc there is the panel's (the pad's B:
/// the partner's hand over), never the pause, as `RICO_ESC_PROMPT`.
fn panel_open() -> bool {
    !matches!(*lock(&PANEL), PanelLatch::Idle)
}

/// Lets the panel's button go (the panel key's own held sources).
fn panel_close(me: Relay, key: u32) {
    let_go(me, key);
    tracing::info!(target: "keyboard_events", key = format_args!("{key:#x}"), "character panel: closed");
}

/// A key's event for [`PanelLatch`]. Whether it was taken.
fn panel_latch(me: Relay, key: u32, kind: u32, menu: bool) -> bool {
    let mut panel = lock(&PANEL);
    let is_panel = kind == 7 && matches!(*panel, PanelLatch::Idle)
        && native_line(key).is_some_and(|line| line.play.first() == Some(&SHOW_SWITCH_CHARACTER));
    // Only latch creation and the panel key's own release need a focus check.
    let needs_focus = is_panel || (kind == 11 && matches!(*panel, PanelLatch::Down { key: k, .. } if k == key));
    let focused = !needs_focus || pengvin_win32::window::focused();
    let (next, taken, close) = panel.step(key, kind, Instant::now(), is_panel, menu, focused);
    if matches!(next, PanelLatch::Open { .. }) && !matches!(*panel, PanelLatch::Open { .. }) {
        tracing::info!(target: "keyboard_events", key = format_args!("{key:#x}"), "character panel: its key tapped, the panel stays open");
    }
    *panel = next;
    if let Some(k) = close {
        panel_close(me, k);
    }
    taken
}

/// Each poll: menus close latched panels; loss of keyboard focus releases any active panel.
fn panel_poll() {
    let mut panel = lock(&PANEL);
    if matches!(*panel, PanelLatch::Idle) {
        return;
    }
    let Some(me) = relay_target() else {
        return;
    };
    if let Some(key) = panel.poll(capture().menu, pengvin_win32::window::focused()) {
        panel_close(me, key);
    }
}

fn is_stick(source: u32) -> bool {
    matches!(source, 0x3010..=0x3013)
}

const PITCH_UP: u32 = joaat("INPUT_VEH_FLY_PITCH_UP_ONLY");
const PITCH_DOWN: u32 = joaat("INPUT_VEH_FLY_PITCH_DOWN_ONLY");

// The remote drone exposes only whole flight axes. Its throttle already takes W/S.
fn drone_axes<I: Iterator<Item = u32>>(route: Capture, actions: impl Fn(u32) -> I) -> bool {
    route.scripted()
        && actions(0x3011).eq([joaat("INPUT_VEH_FLY_PITCH_UD")])
        && actions(0x3010).eq([joaat("INPUT_VEH_FLY_ROLL_LR")])
}

fn pitch_value(ids: &[u32]) -> Option<f32> {
    ids.iter().find_map(|&id| match id {
        PITCH_UP => Some(1.0),
        PITCH_DOWN => Some(-1.0),
        _ => None,
    })
}

fn key_stick(vk: u32) -> Option<(u32, bool, f32)> {
    if base() == 0 || matches!(real_key(vk), 0x81 | 0x82) {
        return None;
    }
    let ids = profile().actions(vk);
    ids.iter().find_map(|&id| {
        let (_, sources) = resolve_active_sources(&[id])?;
        match sources[..] {
            [stick] if is_stick(stick.0) => Some(stick),
            _ => None,
        }
    }).or_else(|| {
        let value = pitch_value(ids)?;
        drone_axes(capture(), active_actions).then_some((0x3011, true, value))
    })
}

/// In a vehicle or remote flight, the keys holding a left-stick axis (the forklift's
/// forks, a plane's pitch: Shift and Ctrl on the stick's Y), as (the key pushing it negative, the key
/// pushing it positive). Elsewhere, or for another source: none.
pub(crate) fn vehicle_stick_keys(code: u32) -> (Option<u32>, Option<u32>) {
    if base() == 0 || !is_left_stick(code) {
        return (None, None);
    }
    let route = capture();
    if !route.vehicle {
        if code == 0x3011 && drone_axes(route, active_actions) {
            let key = |id| profile().keys(id).first().copied();
            return (key(PITCH_DOWN), key(PITCH_UP));
        }
        return (None, None);
    }
    let candidates = source_actions(code);
    let (mut negative, mut positive) = (None, None);
    for (vk, ids) in &profile().by_key {
        if !candidates.iter().any(|(id, action)| ids.contains(id) && action_active(*action)) {
            continue;
        }
        match key_stick(*vk) {
            Some((source, _, value)) if source == code && value < 0.0 => {
                negative.get_or_insert(*vk);
            }
            Some((source, _, value)) if source == code && value > 0.0 => {
                positive.get_or_insert(*vk);
            }
            _ => {}
        }
        if negative.is_some() && positive.is_some() {
            break;
        }
    }
    (negative, positive)
}

fn hold_stick(me: Relay, vk: u32) {
    if let Some(stick) = key_stick(vk) {
        apply_press_many(&mut lock(&HELD), DEEP_MARK | vk, &[stick], me.emit());
        if cfg!(feature = "diagnostics") && first!(200) {
            tracing::info!(target: "keyboard_events", key = format_args!("{vk:#x}"), source = format_args!("{:#x}", stick.0), value = stick.2, "deep bind: key held as its stick action's stick");
        }
    }
}

fn bound_key(key: u32) -> bool {
    !profile().actions(key).is_empty()
        || profile().conditions.iter().any(|c| c.0 == key && cond_blocked(key, &c.2).is_empty())
}

/// Its open and closed states have the same actions on, so no action of the title's tells them apart.
static LEGEND_OPEN: AtomicBool = AtomicBool::new(false);

fn scripted_aim_trigger(key: u32, trigger: u32) -> bool {
    let (context, lt) = CONTEXT_TRIGGERS[0];
    let aim = joaat("INPUT_AIM");
    if trigger != lt || active(joaat("INPUT_ATTACK")) || !key_drives(key, aim) {
        return false;
    }
    let actions = source_actions(lt);
    let bound = |id| actions.iter().any(|&(action, at)| action == id && action_active(at));
    if !bound(aim) || !bound(context)
        || !active_actions(0x3010).eq([joaat("INPUT_SCRIPT_LEFT_AXIS_X")])
        || !active_actions(0x3011).eq([joaat("INPUT_SCRIPT_LEFT_AXIS_Y")])
    {
        return false;
    }
    let missing_prompt = IF_MARK | PROMPT_CONDITION_MARK | u64::from(context);
    key_drives(key, context) || profile().conditions.iter().any(|&(vk, alias, cond)| {
        vk == key && profile().actions(alias).contains(&context) && cond_blocked(key, &cond) == [missing_prompt]
    })
}

fn trigger_for(key: u32, route: Capture) -> Option<u32> {
    if route.vehicle || route.wheel || (route.menu && !route.trigger_minigame) {
        return None;
    }
    let &(trigger, _) = profile().homes.iter()
        .find(|&&(button, vk)| vk == key && partial::part(button) != partial::MOVE)?;
    let manual = partial::on();
    if !manual && (route.phone || route.hotwire) {
        return None;
    }
    if manual || route.trigger_minigame || route.script_stick {
        if !manual && prompt_showing(key).is_some() {
            return None;
        }
        return (active_actions(trigger).next().is_some() && pad_ready("trigger")).then_some(trigger);
    }
    let pull = MINIGAME_MOVE_AXES.into_iter().all(active) && active(MINIGAME_QUIT) && context_triggers_active();
    if !pull && !scripted_aim_trigger(key, trigger) {
        return None;
    }
    let &(id, _) = CONTEXT_TRIGGERS.iter().find(|&&(_, source)| source == trigger)?;
    let cap = crate::prompts::key_cap_for_vk(key).map(|n| n as u32);
    if drawn_prompts().is_some_and(|mut rows| rows.any(|row| row.action == id || Some(row.picture) == cap))
        || !pad_ready("trigger")
    {
        return None;
    }
    controls::prompted(Some(id), Some(trigger), false);
    Some(trigger)
}

fn translate(me: Relay, e: &Event) {
    let route = capture().for_key(base());
    let (key, kind) = (e.source >> 8, e.kind);
    // Left / right click on a weapon or item wheel: nothing (they would be its triggers and step
    // through the slot's items; the scroll wheel does that). Releases still go through.
    if panel_latch(me, key, kind, route.menu)
        || (kind == 7 && matches!(key, 0x7c | 0x7d) && route.wheel)
    {
        return;
    }
    if kind == 7 && route.map {
        match key {
            0x27 => LEGEND_OPEN.store(true, Relaxed),
            0x25 => LEGEND_OPEN.store(false, Relaxed),
            _ => {}
        }
    }
    if let Some(bit) = move_direction(key) {
        if matches!(kind, 7 | 11) && !(route.menu && route.trigger_minigame) {
            partial::select(partial::MOVE);
        }
        let held = MAP_WASD.load(Relaxed) & (1 << bit) != 0;
        if (kind == 7 && route.map) || (kind == 11 && held) {
            press_stick_bit(me, &MAP_WASD, bit, kind == 7, 0x3010);
            return;
        }
        if kind == 7 && held {
            return;
        }
    } else if let Some(bit) = match key {
        0x68 => Some(0),
        0x65 | 0x62 => Some(1),
        0x64 => Some(2),
        0x66 => Some(3),
        _ => None,
    } {
        if matches!(kind, 7 | 11) {
            press_stick_bit(me, &NUMPAD, bit, kind == 7, 0x3012);
        }
        return;
    }
    if map_via_pause(me, key, kind, route) {
        return;
    }
    if matches!(kind, 7 | 11) && lock(&GESTURES).handle(me, key, kind, route) {
        return;
    }
    native_key(me, key, kind, route);
}

impl Gestures {
    fn handle(&mut self, me: Relay, key: u32, kind: u32, route: Capture) -> bool {
        check_interaction_holds(&self.held, me);
        if let Some(i) = self.held.iter().position(|p| p.key == key) {
            if kind == 11 {
                let gesture = self.held.swap_remove(i);
                match gesture.press {
                    Press::Radio => {
                        lock(&RADIO_Z).release(key, Instant::now());
                        return false;
                    }
                    Press::Waiting { button, .. } => self.tap(me, key, button),
                    Press::Sources { .. } => {
                        gesture.release(&self.held, &mut lock(&HELD), me.emit());
                        camera_key(me, key, 11);
                    }
                    _ => gesture.release(&self.held, &mut lock(&HELD), me.emit()),
                }
            }
            return true;
        }
        if kind == 11 {
            return false;
        }
        if let Some(trigger) = trigger_for(key, route) {
            let mark = PARTIAL_MARK | key;
            apply_press_many(&mut lock(&HELD), mark, &[(trigger, true, 1.0)], me.emit());
            partial::select(partial::part(trigger));
            self.held.push(DeepPress::new(key, Press::Button(PARTIAL_MARK)));
            return true;
        }
        if !bound_key(key) {
            return false;
        }
        let menu = route.menu && !route.map && !SETTINGS_MENU_OPEN.load(Relaxed)
            && native_line(key).is_some_and(|line| !line.menu.is_empty() && !key_busy(key, &line.menu))
            && prompt_showing(key).is_none()
            && !profile().buttons.iter().any(|&(k, _)| k == key);
        if menu {
            return false;
        }
        let radio = radio_key(key);
        let press = if radio { Press::Radio } else { self.start(me, key, route) };
        self.held.push(DeepPress::new(key, press));
        !radio
    }
}

fn gives_way(prompt: Option<KeyPrompt>, own: impl Fn(u32) -> bool) -> bool {
    prompt.is_some_and(|p| p.usable && prompt_source(p).is_some() && p.action.is_some_and(|id| !own(id)))
}

fn melee_override(key: u32, route: Capture, prompt: Option<KeyPrompt>) -> Option<u32> {
    if route.menu || route.wheel || route.vehicle || key == ESC || prompt.is_none() {
        return None;
    }
    let &(_, alias, _) = profile().conditions.iter().find(|c| c.0 == key && c.2 == [0; 4])?;
    let own = profile().actions(alias);
    (own.contains(&joaat("INPUT_MELEE_ATTACK")) && gives_way(prompt, |id| own.contains(&id)) && pad_ready("prompt"))
        .then_some(alias)
}

fn press_sources(me: Relay, key: u32, route: Capture) -> Press {
    let slot_key = bound_slot(key).is_some();
    let may_open = !slot_key || (route.walking && !route.wheel && !route.vehicle && !route.minigame()
        && !route.phone && wheel_key_opens());
    let prompt = if key == ESC { esc_prompt() } else { prompt_showing(key) };
    let own = may_open.then(|| deep_code(key)).flatten();
    if let Some(code) = own {
        me.send(code, 7, 1.0);
    }
    hold_stick(me, key);
    let mut aliases = Vec::new();
    if let Some(wheel_action) = profile().wheel_action(key, active)
        && (!slot_key || own.is_some()) && !route.menu && wheel_key_opens()
    {
        if wheel_action == OPEN_WHEEL_ACTION && lock(&WHEEL_HOLD).is_some_and(|(k, ..)| bound_slot(k).is_some()) {
            return Press::Sources { own, aliases };
        }
        open_wheel(key, Duration::ZERO, wheel_action == OPEN_WHEEL_ACTION);
    }
    if slot_key && own.is_some() {
        return Press::Sources { own, aliases };
    }
    let overridden = melee_override(key, route, prompt);
    for &(_, stand_in, cond) in profile().conditions.iter().filter(|c| c.0 == key) {
        if overridden == Some(stand_in) && cond == [0; 4] {
            continue;
        }
        let blocked = cond_blocked(key, &cond);
        if cfg!(feature = "diagnostics") && first!(200) {
            tracing::info!(target: "keyboard_events", key = format_args!("{key:#x}"), stand_in = format_args!("{stand_in:#x}"), code = ?deep_code(stand_in), blocked_by = ?blocked, "conditional key");
        }
        if blocked.is_empty() {
            let alias = deep_code(stand_in);
            aliases.push((stand_in, alias));
            if let Some(code) = alias {
                me.send(code, 7, 1.0);
            }
            hold_stick(me, stand_in);
        }
    }
    prompt_button(me, key, prompt, overridden.is_some());
    camera_key(me, key, 7);
    if route.map {
        match key {
            0x09 => {
                let open = !LEGEND_OPEN.fetch_xor(true, Relaxed);
                tracing::info!(target: "keyboard_events", open, "map legend");
            }
            0x1b => LEGEND_OPEN.store(false, Relaxed),
            _ => {}
        }
    }
    if cfg!(feature = "diagnostics") && (route.menu || first!(40)) {
        tracing::info!(target: "keyboard_events", key = format_args!("{key:#x}"), codes = ?own, kind = 7, "deep bind: key sent as its own sources");
    }
    Press::Sources { own, aliases }
}

impl DeepPress {
    fn release(self, remaining: &[Self], held: &mut Vec<HeldKey>, mut send: impl FnMut(u32, u32, f32)) {
        let key = self.key;
        match self.press {
            Press::Button(mark) => {
                apply_release(held, mark | key, send);
                if mark == PARTIAL_MARK && let Some(other) = held.iter().find(|h| h.key & PARTIAL_MARK != 0) {
                    partial::select(other.part());
                }
            }
            Press::Sources { own, aliases } => {
                if let Some(code) = own {
                    send(code, 11, 0.0);
                }
                apply_release(held, DEEP_MARK | key, &mut send);
                let mut wheel = lock(&WHEEL_HOLD);
                if let Some((owner, ..)) = wheel.as_mut() && *owner == key {
                    if bound_slot(key).is_some() && let Some(next) = remaining_opener(remaining, &profile().by_key) {
                        *owner = next;
                    } else {
                        *wheel = None;
                        close_wheel();
                    }
                }
                drop(wheel);
                for (alias, code) in aliases {
                    if let Some(code) = code {
                        send(code, 11, 0.0);
                    }
                    apply_release(held, DEEP_MARK | alias, &mut send);
                }
                if key == ESC {
                    ESC_SPENT.store(false, Relaxed);
                }
                apply_release(held, PROMPT_MARK | key, send);
            }
            Press::Radio => {
                let mut radio = lock(&RADIO_Z);
                if radio.holds(key) {
                    *radio = RadioZ::Idle;
                }
                drop(radio);
                lock(&DOWN).retain(|&k| k != key);
                end_wheel_hold(|owner| owner == key);
                apply_release(held, key, send);
            }
            Press::Silent | Press::Waiting { .. } => {}
        }
    }
}

fn native_key(me: Relay, key: u32, kind: u32, route: Capture) {
    let Some(line) = native_line(key) else {
        return;
    };
    let press = kind == 7;
    if press {
        let mut down = lock(&DOWN);
        if !down.contains(&key) {
            down.push(key);
        }
    }
    let in_menu = route.menu;
    if press && !in_menu && dpad_arrow(key) {
        return;
    }
    let actions = line.actions(in_menu);
    let in_veh = !in_menu && route.vehicle;
    let on_foot = !in_menu && !in_veh;
    let send = |source: u32, kind: u32, value: f32| {
        let value = if kind != 3 {
            value
        } else if in_veh && source == 0x3010 {
            lock(&STEER_RAMP).set_target(value, Instant::now())
        } else if on_foot && !route.hotwire && WALKING.load(Relaxed) && is_left_stick(source) {
            value * WALK_SCALE
        } else {
            value
        };
        me.send(source, kind, value);
    };
    let mut held = lock(&HELD);
    let first = actions.first().copied();
    let partial_key =
        (!in_menu || route.trigger_minigame) && line.play.first().copied() == Some(PARTIAL_TOGGLE);
    if partial_key || (on_foot && matches!(first, Some(WALK_TOGGLE | WALK_HOLD))) {
        let toggle = partial_key || first != Some(WALK_HOLD);
        if press || (!toggle && kind == 11) {
            let axes: &[u32] = if partial_key {
                partial::toggle();
                &[0x3009, 0x300c, 0x3010, 0x3011, 0x3012, 0x3013]
            } else {
                WALKING.store(if toggle { !WALKING.load(Relaxed) } else { press }, Relaxed);
                &[0x3010, 0x3011]
            };
            for &source in axes {
                let value = axis_value(&held, source);
                if value.abs() > 1e-4 {
                    send(source, 3, value);
                }
            }
        }
        return;
    }
    match kind {
        7 => {
            if held.iter().any(|h| h.key == key) {
                return;
            }
            if in_menu
                && route.free_move
                && let Some((source, value)) = free_move_stick(key)
            {
                apply_press_many(&mut held, key, &[(source, true, value)], send);
                return;
            }
            if !in_menu && route.hotwire && let Some(direction) = move_direction(key) {
                HOTWIRE_KEYS.fetch_or(1 << direction, Relaxed);
                return;
            }
            if lock(&RADIO_Z).holds(key) {
                // Its buttons go in the stand-in pad's reading ([`radio_key_buttons`]).
                open_wheel(key, RADIO_HOLD + Duration::from_millis(160), false);
                return;
            }
            let Some((id, sources)) = line.press(route) else {
                return;
            };
            if WHEEL_ACTIONS.contains(&id) && wheel_key_opens() {
                open_wheel(key, Duration::ZERO, id == OPEN_WHEEL_ACTION);
            } else if id == VEH_CAR_AIM && in_veh {
                // The car's aim is the pad's LB: with no gun ready it brings up the weapon picker, a wheel
                // the mouse must point at. Its own actions say when it shows (`radial`); the hold never
                // says so itself (a long delay), so aiming with a gun ready keeps the mouse on the aim.
                open_wheel(key, Duration::from_secs(86_400), true);
            } else if is_radio(id) && in_veh {
                open_wheel(key, Duration::from_millis(160), false);
            }
            controls::resolved(id);
            apply_press_many(&mut held, key, &sources, send);
            if cfg!(feature = "diagnostics") && first!(2000) {
                let (source, value, chord) = (sources[0].0, sources[0].2, sources.len());
                tracing::info!(target: "keyboard_events", key = format_args!("{key:#x}"), action = format_args!("{id:#010x}"), source = format_args!("{source:#x}"), chord, value, "key sent as its active action's pad source");
            }
        }
        11 => {
            if let Some(direction) = move_direction(key) {
                HOTWIRE_KEYS.fetch_and(!(1 << direction), Relaxed);
            }
            end_wheel_hold(|owner| owner == key);
            apply_release(&mut held, key, send);
        }
        _ => {}
    }
}

/// A key can be waiting for a hold, supplying a reading, or have sent a press.
/// Only the last needs an up. The ordinary pad sources (including a promoted
/// button and a panel's button) share ownership in `held`.
struct KeyHolds<'a> {
    gestures: &'a mut Gestures,
    panel: &'a mut PanelLatch,
    radio: &'a mut RadioZ,
    camera: &'a mut CameraKey,
    wheel: &'a mut WheelHold,
    held: &'a mut Vec<HeldKey>,
}

impl KeyHolds<'_> {
    fn cancel(&mut self, mut emit: impl FnMut(u32, u32, f32)) {
        *self.panel = PanelLatch::Idle;
        *self.radio = RadioZ::Idle;
        *self.camera = CameraKey::Idle;
        *self.wheel = None;
        for p in &self.gestures.held {
            if let Press::Sources { own: Some(code), .. } = p.press {
                emit(code, 11, 0.0);
            }
        }
        for tap in self.gestures.taps.drain(..) {
            tap.end(&mut emit);
        }
        for p in self.gestures.held.drain(..) {
            if let Press::Sources { aliases, .. } = p.press {
                for (_, code) in aliases {
                    if let Some(code) = code {
                        emit(code, 11, 0.0);
                    }
                }
            }
        }
        while let Some(key) = self.held.last().map(|h| h.key) {
            apply_release(self.held, key, &mut emit);
        }
    }
}

/// Into a menu the buffer handler needs a thread with a TEB (see [`release_all_held_into_menu`]).
fn release_all_held(into_menu: bool) {
    HOTWIRE_KEYS.store(0, Relaxed);
    let target = relay_target();
    let send = |source, kind, value| {
        if let Some(me) = target {
            if into_menu {
                me.send(source, kind, value);
            } else {
                queue(source, kind, value);
            }
        }
    };
    // Take the same order as the press and poll paths: per-key owners before
    // HELD, then the radio and wheel that a native press can set under HELD.
    KeyHolds {
        gestures: &mut lock(&GESTURES),
        panel: &mut lock(&PANEL),
        camera: &mut lock(&CAMERA_KEY),
        held: &mut lock(&HELD),
        radio: &mut lock(&RADIO_Z),
        wheel: &mut lock(&WHEEL_HOLD),
    }
    .cancel(send);

    for (directions, axis) in [(&MAP_WASD, 0x3010), (&NUMPAD, 0x3012)] {
        if directions.swap(0, Relaxed) != 0 {
            send(axis, 3, 0.0);
            send(axis + 1, 3, 0.0);
        }
    }
}

/// Releases into a menu from the menu watch ([`watch_menus`]), which has no TEB: on
/// a thread of its own that gets one, joined, so the keys are let go before the watch goes on as
/// when it sent them itself. From the watch the handler took a SIGSEGV at title +0x4b52 (`mov
/// rax, gs:[0x58]`) on the bar's menu opened with E. If the thread does not start,
/// the release goes with the next key ([`PENDING`]).
fn release_into_menu(release: impl Fn(bool) + Clone + Send + 'static) {
    let now = release.clone();
    let started = pengvin_win32::thread::spawn_with_teb(
        pengvin_linux::thread::Class::Io,
        "menu release",
        0,
        move || now(true),
    );
    match started {
        Ok(thread) => match thread.join() {
            Ok(Ok(())) => {}
            Ok(Err(code)) => {
                tracing::warn!(target: "keyboard_events", code, "the menu's key release thread was ended by ExitThread");
            }
            Err(_) => tracing::warn!(target: "keyboard_events", "the menu's key release panicked"),
        },
        Err(e) => {
            tracing::warn!(target: "keyboard_events", "no thread for the menu's key release ({e}): sent with the next key");
            release(false);
        }
    }
}

fn release_all_held_into_menu() {
    release_into_menu(release_all_held);
}

/// A held key's moves between its line's actions this hold: `(key, from, to, when)`, the last one
/// per key, and the sources it may not move to again (`bounced`).
struct Moves {
    last: Vec<(u32, Vec<u32>, Vec<u32>, Instant)>,
    bounced: Vec<(u32, Vec<u32>)>,
}

static MOVES: Mutex<Moves> = Mutex::new(Moves { last: Vec::new(), bounced: Vec::new() });

/// Within this of a move A to B, a move back B to A says B ended because the key left A.
const BOUNCE: Duration = Duration::from_secs(3);

impl Moves {
    /// Whether the held key may move `from` -> `to` now; records the move if so. A move back
    /// within [`BOUNCE`] of the move that left `to` for `from` marks `from` bounced: the action
    /// there came on because the key held `to`, and it ended when the key left (the binoculars:
    /// raised by right click's L2, they put an L1 action on right click's line). The key does
    /// not go there again this hold.
    fn may_move(&mut self, key: u32, from: &[u32], to: &[u32], now: Instant) -> bool {
        if self.bounced.iter().any(|(k, s)| *k == key && s == to) {
            return false;
        }
        let back = self.last.iter().any(|(k, f, t, at)| {
            *k == key && f == to && t == from && now.duration_since(*at) < BOUNCE
        });
        if back {
            self.bounced.push((key, from.to_vec()));
        }
        self.last.retain(|(k, ..)| *k != key);
        self.last.push((key, from.to_vec(), to.to_vec(), now));
        true
    }

    /// Forgets the keys no longer held.
    fn keep(&mut self, held: &[u32]) {
        self.last.retain(|(k, ..)| held.contains(k));
        self.bounced.retain(|(k, _)| held.contains(k));
    }
}

/// Whether a held home key is on its own button with an action of that button still on: it
/// stays there. A home key stands for its button (`PAD_L2 = RightClick`), and another action of
/// its line coming on (the binoculars, raised by right click's INPUT_AIM on L2, put 0x6777b840 on
/// L1 ahead of it) does not take it off while its button's action holds.
fn holds_home_button(key: u32, from: &[u32], actions: &[u32]) -> bool {
    let Some(&(button, _)) = profile().homes.iter().find(|&&(_, vk)| vk == key) else {
        return false;
    };
    from == [button]
        && actions.iter().any(|&id| {
            resolve_active_sources(&[id]).is_some_and(|(_, sources)| sources.iter().any(|s| s.0 == button))
        })
}

fn retranslate_held(route: Capture) {
    if relay_target().is_none() {
        return;
    }
    let mut held = lock(&HELD);
    let mut keys: Vec<u32> = Vec::new();
    for h in held.iter() {
        if !keys.contains(&h.key) {
            keys.push(h.key);
        }
    }
    let mut moves = lock(&MOVES);
    moves.keep(&keys);
    for key in keys {
        let Some(line) = native_line(key) else {
            continue;
        };
        // As the press sent it: an axis the native keys negate for this key ("-ACTION") pushed the
        // other way. Unsigned, A held on the excavator's turn was re-sent pushing right.
        let Some((id, new_sources)) = line.press(route) else {
            continue;
        };
        let old_sources: Sources = held.iter().filter(|h| h.key == key).map(|h| (h.source, h.axis, h.value)).collect();
        let same = old_sources.len() == new_sources.len()
            && old_sources
                .iter()
                .zip(&new_sources)
                .all(|(a, b)| a.0 == b.0 && a.1 == b.1 && (a.2 - b.2).abs() <= 1e-4);
        if same {
            continue;
        }
        let from: Vec<u32> = old_sources.iter().map(|s| s.0).collect();
        let to: Vec<u32> = new_sources.iter().map(|s| s.0).collect();
        if holds_home_button(key, &from, &line.actions(route.menu)) || !moves.may_move(key, &from, &to, Instant::now()) {
            continue;
        }
        tracing::info!(target: "keyboard_events", key = format_args!("{key:#x}"), from = ?from.iter().map(|s| format!("{s:#x}")).collect::<Vec<_>>(), to = ?to.iter().map(|s| format!("{s:#x}")).collect::<Vec<_>>(), action = format_args!("{id:#010x}"), bounced = moves.bounced.iter().any(|(k, _)| *k == key), "held key re-sent: its line's active action changed");
        apply_release(&mut held, key, queue);
        apply_press_many(&mut held, key, &new_sources, queue);
    }
}

fn press_again(route: Capture) {
    if SETTINGS_MENU_OPEN.load(Relaxed) || relay_target().is_none() {
        return;
    }
    let mut held = lock(&HELD);
    let down = lock(&DOWN).clone();
    for key in down {
        if held.iter().any(|h| h.key == key) || dpad_arrow(key) {
            continue;
        }
        let Some(line) = native_line(key) else {
            continue;
        };
        if matches!(line.play.first(), Some(&WALK_TOGGLE | &WALK_HOLD)) {
            continue;
        }
        let Some((id, sources)) = line.press(route) else {
            continue;
        };
        if WHEEL_ACTIONS.contains(&id) || (is_radio(id) && route.vehicle) {
            continue;
        }
        apply_press_many(&mut held, key, &sources, queue);
        tracing::info!(target: "keyboard_events", key = format_args!("{key:#x}"), action = format_args!("{id:#010x}"), "key still down pressed again on return to play");
    }
}

fn prune_presses(held: &mut Vec<DeepPress>, down: impl Fn(u32) -> bool) -> Vec<DeepPress> {
    held.extract_if(.., |p| {
        let missed = !down(p.key);
        let lost = missed && p.missed;
        p.missed = missed;
        lost
    }).collect()
}

fn lost_natives(missed: &mut Vec<u32>, held: &[HeldKey], keys_down: &[u32], down: impl Fn(u32) -> bool) -> Vec<u32> {
    let mut up: Vec<u32> = held.iter().map(|h| h.key).chain(keys_down.iter().copied())
        .filter(|&key| key <= 0xff && !matches!(key, 0x81 | 0x82) && !down(key))
        .collect();
    up.sort_unstable();
    up.dedup();
    let lost = up.iter().copied().filter(|key| missed.contains(key)).collect();
    *missed = up;
    lost
}

fn prune_native_held() {
    static MISSED: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    if base() == 0 {
        return;
    }
    let panel = lock(&PANEL).latched();
    let lost = {
        let (held, keys_down) = (lock(&HELD), lock(&DOWN));
        lost_natives(&mut lock(&MISSED), &held, &keys_down, |key| panel == Some(key) || key_down_in_title(key))
    };
    if lost.is_empty() {
        return;
    }
    tracing::info!(target: "keyboard_events", keys = ?lost.iter().map(|k| format!("{k:#x}")).collect::<Vec<_>>(), "native keys: recovered a lost release");
    lock(&DOWN).retain(|key| !lost.contains(key));
    end_wheel_hold(|owner| lost.contains(&owner));
    let release = move |now: bool| {
        let Some(me) = relay_target() else { return };
        let mut held = lock(&HELD);
        for &key in &lost {
            if now {
                apply_release(&mut held, key, me.emit());
            } else {
                apply_release(&mut held, key, queue);
            }
        }
    };
    if capture().menu {
        release_into_menu(release);
    } else {
        release(false);
    }
}

/// Deep keys the code thinks are held but that are up in the title's own keyboard state in two
/// checks running (a release lost, e.g. in a menu's change of screen): released now. Without this the key's next
/// press was taken for a repeat and dropped, so Q / E switched the map's tabs once, then never.
fn prune_deep_held() {
    if base() == 0 {
        return;
    }
    let mut gestures = lock(&GESTURES);
    let stale = prune_presses(&mut gestures.held, |key| {
        let real = real_key(key);
        matches!(real, 0x81 | 0x82) || key_down_in_title(real)
    });
    for p in stale {
        tracing::info!(target: "keyboard_events", key = format_args!("{:#x}", p.key), "deep bind: recovered a lost release");
        if matches!(p.press, Press::Button(INTERACTION_MARK)) {
            CHECK_INTERACTION_HOLDS.store(true, Relaxed);
        } else {
            let mut camera = lock(&CAMERA_KEY);
            if matches!(*camera, CameraKey::Down { key, .. } if key == p.key) {
                *camera = CameraKey::Idle;
            }
            p.release(&gestures.held, &mut lock(&HELD), queue);
        }
    }
}

/// Right-stick actions seen in recorded listen rounds; others are logged only ([`log_unseen_right_stick`]), a screen that reads the stick for itself gets its own rule once a run names it.
const RIGHT_STICK_SEEN: [u32; 47] = [
    0x00c2_7653, 0x08f8_bc6d, 0x3909_48dc, 0x3d23_549a, 0x4685_aa33, 0x5a0d_179f, 0x6bc9_04fc,
    0x8ca2_e22a, 0x91b0_43f1, 0xa1eb_1353, 0xa987_235f, 0xb6f3_e4fe, 0xbd20_44f6, 0xc3f3_5f77,
    0xf6ff_a20a, 0x16d7_3e1d, 0x1aaa_e62a, 0x23ae_34a2, 0x2b98_1f4f, 0x4530_2126, 0x4825_60ee,
    0x4aa1_560e, 0x60c6_5eb4, 0x642d_e054, 0x7a90_93de, 0x8457_4ae8, 0x8ed9_2e16, 0xaaa3_b5de,
    0xba60_039f, 0xbba2_a415, 0xc065_1d40, 0xcf0b_92e6, 0xd085_019c, 0xd204_7988, 0xd234_fbfa,
    0xdebd_7ef6, 0xe456_28f2, 0xeb41_30df, 0xefcf_e6b7, 0xf1f9_cd26, 0xa6b7_69e9, 0x27a5_ebc0,
    0x7043_ca3e, 0x2ceb_131b, 0x69cf_4b1f, 0x7e8d_b55c, CUE_AIM,
];

/// The pool cue reads the horizontal stick while INPUT_LOOK_LR is still active.
const CUE_AIM: u32 = 0xeafa_d9ba;
const LOOK_LR: u32 = joaat("INPUT_LOOK_LR");
/// The right stick axes a script reads itself (the borescope's BEND, the lockpick): while they are
/// on the right stick alongside [`MINIGAME_MOVE_AXES`] and BEND's stick prompt has been asked,
/// the script owns the stick even when the camera's look actions stay active beside them.
const SCRIPT_RIGHT_AXES: [u32; 2] = [
    joaat("INPUT_SCRIPT_RIGHT_AXIS_X"),
    joaat("INPUT_SCRIPT_RIGHT_AXIS_Y"),
];
/// The minigame's own left-stick move axes: active on borescope BEND alongside
/// [`SCRIPT_RIGHT_AXES`], absent in generic `INPUT_SCRIPT_*` transitions.
const MINIGAME_MOVE_AXES: [u32; 2] = [
    joaat("INPUT_MINIGAME_MOVE_LR"),
    joaat("INPUT_MINIGAME_MOVE_UD"),
];

/// The title's picture of the right stick turned around: screens that read the stick's angle ask for it every frame it shows.
const ROTATE_PICTURE: u32 = 26;

static ROTATE_ASKED_MS: AtomicU64 = AtomicU64::new(0);

const ROTATE_PROMPT_HOLD_MS: u64 = 500;

/// The last time INPUT_AIM was seen held (`now_ms`, 0 = never). The title also asks for
/// picture 26 as an aim begins, 70–140 ms after the aim's press; a lockpick never has INPUT_AIM
/// held.
static AIM_SEEN_MS: AtomicU64 = AtomicU64::new(0);

/// Asks this soon after INPUT_AIM was last held still belong to the aim (the title may redraw
/// the aim's hint as it ends).
const ROTATE_AIM_GRACE_MS: u64 = 300;

/// Whether an ask for picture 26 at `now` is a screen that reads the stick's angle, not an aim.
fn rotate_ask_counts(now: u64, aim_seen: u64) -> bool {
    aim_seen == 0 || now.saturating_sub(aim_seen) > ROTATE_AIM_GRACE_MS
}

/// Whether the mouse goes on the right stick for a screen that reads its angle: a counted ask
/// within the hold, and no aim now.
fn rotate_up(now: u64, asked: u64, aiming: bool) -> bool {
    !aiming && asked != 0 && now.saturating_sub(asked) <= ROTATE_PROMPT_HOLD_MS
}

fn aiming_at(now: u64) -> bool {
    let aiming = crate::turn::aiming_now();
    if aiming {
        AIM_SEEN_MS.store(now, Relaxed);
    }
    aiming
}

/// The title's right-stick pictures a screen that reads the stick draws: the stick pushed one way
/// (21–24), the stick (25, 26), moved (29, 59). Its lock-on pictures (27, 28: the next target) are
/// the camera's. A borescope's BEND showed the stick while the mouse moved nothing.
fn stick_screen_picture(number: u32) -> bool {
    number == ROTATE_PICTURE || matches!(number, 21..=26 | 29 | 59)
}

pub(crate) fn note_prompt_picture(number: u32) {
    if !stick_screen_picture(number) {
        return;
    }
    let now = now_ms();
    let aiming = aiming_at(now);
    let aim_seen = AIM_SEEN_MS.load(Relaxed);
    let counts = rotate_ask_counts(now, aim_seen);
    if counts {
        ROTATE_ASKED_MS.store(now, Relaxed);
    }
    if pengvin_probe::ON || cfg!(feature = "diagnostics") {
        static LAST: Mutex<Option<(u64, bool)>> = Mutex::new(None);
        let previous = lock(&LAST).replace((now, counts));
        if previous.is_none_or(|(at, last)| last != counts || now.saturating_sub(at) > ROTATE_PROMPT_HOLD_MS) {
            tracing::info!(
                target: "keyboard_events",
                counts,
                aiming,
                since_aim_ms = (aim_seen != 0).then(|| now.saturating_sub(aim_seen)),
                "minigame: turned-stick prompt"
            );
        }
    }
}

/// Where a screen that reads the right stick's angle is: its prompt (picture 26) asked, and the
/// camera's look (INPUT_LOOK_LR) on the right stick or not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rotate {
    /// No such screen: the prompt not asked, or asked with the look still on the right stick (a
    /// hint that only shows the picture: up for two minutes on foot and driving, 2026-12-11 00:26).
    Idle,
    /// The prompt asked and the look off the right stick: the screen has the stick.
    LookOff,
    /// The look came back while the prompt was still asked: the screen is over and its hint is
    /// fading. Until the prompt stops being asked.
    Ended,
}

/// One step of [`Rotate`]: the next state, and whether the mouse goes on the right stick.
fn rotate_step(state: Rotate, asked: bool, look: bool, script_stick: bool) -> (Rotate, bool) {
    if script_stick {
        return (Rotate::LookOff, true);
    }
    match (state, asked, look) {
        (_, false, _) => (Rotate::Idle, false),
        (Rotate::Ended, true, _) | (Rotate::LookOff, true, true) => (Rotate::Ended, false),
        (_, true, false) => (Rotate::LookOff, true),
        (Rotate::Idle, true, true) => (Rotate::Idle, false),
    }
}

/// Whether both the minigame's left-stick move axes and the script's right-stick axes are active
/// (borescope BEND, not generic `INPUT_SCRIPT_*` transitions).
fn bend_axes(left: &[u32], right: &[u32]) -> bool {
    SCRIPT_RIGHT_AXES.iter().all(|id| right.contains(id))
        && MINIGAME_MOVE_AXES.iter().all(|id| left.contains(id))
}

/// Latches BEND once its stick prompt has been asked while its actions are active, and clears as
/// soon as those actions go off (so other screens with the same actions, like the trigger-circle
/// minigame, keep the menu and never put the mouse on the right stick).
fn bend_step(was_active: bool, candidate: bool, asked: bool) -> bool {
    candidate && (was_active || asked)
}

fn rotate_prompt_up() -> bool {
    let now = now_ms();
    rotate_up(now, ROTATE_ASKED_MS.load(Relaxed), aiming_at(now))
}

/// Whether the mouse goes on the right stick for a screen that reads its angle: its prompt asked
/// with the camera's look off the right stick, until the look comes back (a hint beside a live
/// camera, or one still up after a lock breaks, would turn the camera with the stick held at its
/// edge). While the script's own right-stick axes are active, the script owns the stick and the
/// mouse drives it regardless of the look or a fading prompt.
fn rotate_screen(asked: bool, look: bool, script_stick: bool) -> bool {
    static STATE: Mutex<Rotate> = Mutex::new(Rotate::Idle);
    let mut state = lock(&STATE);
    let (next, on) = rotate_step(*state, asked, look, script_stick);
    if next != *state && matches!(next, Rotate::LookOff | Rotate::Ended) {
        tracing::info!(target: "keyboard_events", from = ?*state, to = ?next, look, script_stick, "minigame: the turned-stick screen and the camera's look on the right stick");
    }
    *state = next;
    on
}

fn log_unseen_right_stick(bound: &[u32], look: bool) {
    static LAST: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    let mut unseen: Vec<u32> = bound.iter().copied().filter(|id| !RIGHT_STICK_SEEN.contains(id)).collect();
    unseen.sort_unstable();
    unseen.dedup();
    let mut last = lock(&LAST);
    if *last == unseen {
        return;
    }
    *last = unseen.clone();
    if unseen.is_empty() {
        tracing::info!(target: "keyboard_events", "minigame: the right stick holds only actions seen before");
        return;
    }
    let ids: Vec<String> = unseen.iter().map(|id| format!("{id:08x}")).collect();
    let sources: Vec<String> = (0x3000..=0x3013u32)
        .filter_map(|code| {
            let active: Vec<String> = active_actions(code).map(|id| format!("{id:08x}")).collect();
            (!active.is_empty()).then(|| format!("{code:#x}:{}", active.join(",")))
        })
        .collect();
    tracing::info!(
        target: "keyboard_events",
        unseen = %ids.join(" "),
        look,
        sources = %sources.join(" "),
        "minigame: actions not seen on the right stick before (logged only: the mouse stays where it was)"
    );
}

// The cue stays active for aiming too. Only placement draws the left stick to reposition the ball.
fn cue_placement_prompt(row: DrawnPrompt) -> bool {
    row.live && row.usable && row.action == 0x8758_867d && row.picture == 17
}

// The fishing axes are active even before casting. Only the live Lure Fish
// prompt asks for a circle while the grip and camera look are still active.
fn lure_stick(bound: &[u32], mut prompts: impl Iterator<Item = DrawnPrompt>) -> bool {
    const LURE_FISH: u32 = 0x2d1c_8549;
    bound.contains(&joaat("INPUT_MINIGAME_FISHING_RIGHT_AXIS_X"))
        && bound.contains(&joaat("INPUT_MINIGAME_FISHING_RIGHT_AXIS_Y"))
        && prompts.any(|p| p.live && p.usable && p.action == LURE_FISH && p.picture == 29)
}

/// Whether the typing test drives the triggers: a screen that reads both script triggers with
/// walking off and the keyboard in use.
fn typing_screen(walking: bool, script_triggers: bool, pad_in_use: bool) -> bool {
    script_triggers && !walking && !pad_in_use
}

fn report_phase(found: bool, control: bool, menu: bool) {
    static POLLS: AtomicU32 = AtomicU32::new(0);
    static IN_FRONT: AtomicBool = AtomicBool::new(true);
    if !pengvin_core::diagnostics::perf::title::on() {
        return;
    }
    if POLLS.fetch_add(1, Relaxed).is_multiple_of(4) {
        IN_FRONT.store(pengvin_win32::window::focused() && !pengvin_win32::window::hidden(), Relaxed);
    }
    pengvin_core::diagnostics::perf::title::input(found, control, menu, IN_FRONT.load(Relaxed));
}

const RESUMING: Duration = Duration::from_millis(500);

fn watch_menus() {
    let mut retranslate_tick = 0u32;
    let mut bend_latched = false;
    let mut screen_watch = screen::Watch::default();
    let (mut stick_screen, mut paused) = (false, Instant::now());
    loop {
        let ramp_running = lock(&STEER_RAMP).active();
        std::thread::sleep(Duration::from_millis(if ramp_running { 16 } else { 50 }));
        let now = Instant::now();
        if ramp_running {
            // The ramp's steps after the first reach the title in the stand-in
            // pad's reading only ([`held_axes`]), which it steers by: as
            // events of their own they put up its controller screen
            // ([`PENDING`]).
            lock(&STEER_RAMP).tick(now);
        }
        prune_deep_held();
        prune_native_held();
        let start = capture();
        let listen = crate::settings::settings().rico.listen;
        let actions = ActionTable::read(base());
        if actions.find(PLAY_ACTION) == 0 {
            report_phase(false, false, false);
            bend_latched = false;
            let _ = Capture { drill: false, cue_placement: false, lure: false, trigger_minigame: false, script_stick: false, ..start }
                .publish(start);
            continue;
        }
        let on = |id: u32| action_active(actions.find(id));
        let tabs = on(SELECT_NEXT_WHEEL) || on(WEAPON_WHEEL_TAB);
        let radial = tabs || on(RADIAL_SLOT_NEXT) || on(RADIAL_SLOT_PREV);
        // (Not while the key is still down: the actions come on a frame or two after it.)
        if !radial && lock(&WHEEL_HOLD).is_none() {
            WHEEL_OPENED.store(false, Relaxed);
        }
        let radial = radial && WHEEL_OPENED.load(Relaxed);
        let prompt_up = rotate_prompt_up();
        let mut next = Capture { script_stick: false, ..start }
            .resolve(on, wheel_hold_active(now, radial), radial);
        let no_real_menu = screen::no_real_menu(on);
        let mut bound = Vec::new();
        let mut script_stick = false;
        let mut next_bend_latched = bend_latched;
        let mut look_prompt = false;
        if !next.wheel && !crate::turn::in_alt_view() && (!next.menu || no_real_menu) {
            let right = screen::source_active([0x3012, 0x3013]);
            let candidate = if !next.walking && !on(VEH_ACCEL_ACTION) {
                let left = screen::source_active([0x3010, 0x3011]);
                look_prompt = !next.menu && prompt_up && on(MINIGAME_QUIT)
                    && screen::look_only(&left, &right);
                bend_axes(&left, &right)
            } else {
                false
            };
            next_bend_latched = bend_step(bend_latched, candidate, prompt_up);
            script_stick = next_bend_latched;
            if script_stick {
                next.script_stick = true;
                next.menu = false;
                next.free_move = false;
                next.map = false;
                next.hotwire = on(HOTWIRE_ACTION);
            }
            if !next.menu || listen {
                bound = right;
            }
        } else if listen {
            bound = screen::source_active([0x3012, 0x3013]);
        }
        let Capture { menu, wheel, walking, map, hotwire, vehicle: veh, .. } = next;
        let sticks = !menu && !wheel && !crate::turn::in_alt_view();
        if menu || wheel {
            paused = now;
        }
        stick_screen &= menu || wheel || next.scripted() && (screen::mouse_on_right_stick(&bound)
            || bound.is_empty() && now.duration_since(paused) < RESUMING);
        let prompt_up = prompt_up || stick_screen && next.scripted();
        if sticks && cfg!(feature = "diagnostics") {
            log_unseen_right_stick(&bound, bound.contains(&LOOK_LR));
        }
        let rotate = sticks && (rotate_screen(prompt_up, bound.contains(&LOOK_LR), script_stick) || look_prompt);
        stick_screen |= rotate;
        let gym = !menu && !wheel && typing_screen(walking, SCRIPT_TRIGGERS.into_iter().all(on), pad_first());
        next.tabs = tabs;
        next.cue = sticks && bound.contains(&CUE_AIM);
        next.cue_placement = next.cue && next.scripted()
            && drawn_prompts().is_some_and(|mut rows| rows.any(cue_placement_prompt));
        next.rotate = rotate;
        next.gym = gym;
        next.preview = menu && !map && !next.free_move && !wheel && screen::shop_preview();
        next.lure = sticks && lure_stick(&bound, drawn_prompts().into_iter().flatten());
        next.trigger_minigame = menu && !on(VEH_ACCEL_ACTION) && no_real_menu && trigger_minigame_now();
        let read = gym && (typing::on() || typing::prompt_up(now_ms()));
        let labels = (read || next.trigger_minigame || listen).then(|| typing::read_labels(base())).flatten();
        next.drill = next.trigger_minigame && labels.as_deref().is_some_and(|seen| drill_screen(on, seen));
        if !next.publish(start) { continue }
        bend_latched = next_bend_latched;
        report_phase(true, next.walking, menu);
        typing::set_screen(gym);
        // The trigger prompt turns the test on, and only one whose label the test knows (a
        // machine it has not met, or one with a trigger per arm, keeps the mouse); once on it
        // stays for as long as the screen's actions do. Only while the prompts' labels can be
        // read: without them a done word's wait would never end, so the mouse stays the input.
        let seen = labels.as_deref().filter(|_| read);
        let typing = typing::stays_on(typing::on(), seen);
        typing::set_on(typing, now_ms() as usize);
        if let Some(seen) = seen.filter(|_| typing) {
            typing::labels(seen);
        }
        if typing::on() && listen && let trigger = actions.find(SCRIPT_TRIGGERS[0]) && trigger != 0 {
            // The left script trigger as the title holds it (the word the listen watch reads)
            // beside the level given: whether the reading reaches the screen.
            let title = f32::from_bits(read32(trigger + 0xe4));
            let given = typing::last_level();
            static SAID: Mutex<(f32, f32)> = Mutex::new((0.0, 0.0));
            let mut said = lock(&SAID);
            if (title - said.0).abs() > 0.1 || (given - said.1).abs() > 0.1 {
                *said = (title, given);
                tracing::info!(target: "keyboard_events", title, given, "typing test: the left script trigger in the title, and the level given");
            }
        }
        let minigame = next.minigame();
        if start.minigame() != minigame {
            tracing::info!(target: "keyboard_events", minigame, hotwire, rotate, "input context changed: minigame");
            release_all_held(false);
            if !minigame && !menu {
                press_again(next);
            }
        }
        if start.map != map {
            LEGEND_OPEN.store(false, Relaxed);
        }
        if start.vehicle != veh {
            tracing::info!(target: "keyboard_events", veh, "input context changed: vehicle");
        }
        if start.menu != menu || start.map != map || start.wheel != wheel {
            tracing::info!(
                target: "keyboard_events",
                menu,
                map,
                wheel,
                veh,
                walking,
                menu_actions = ?MENU_ACTIONS.iter().filter(|&&id| on(id)).map(|id| format!("{id:#010x}")).collect::<Vec<_>>(),
                "input context changed"
            );
        }
        if start.menu != menu {
            WALKING.store(false, Relaxed);
            *lock(&STEER_RAMP) = SteerRamp::IDLE;
            if !wheel && menu {
                release_all_held_into_menu();
            } else if !wheel {
                release_all_held(false);
                press_again(next);
            }
        } else if veh != start.vehicle {
            if veh {
                WALKING.store(false, Relaxed);
            } else {
                *lock(&STEER_RAMP) = SteerRamp::IDLE;
            }
            retranslate_held(next);
        } else if !menu && !wheel && !veh && !minigame {
            // On foot a held key follows its line: an action that comes on while the key is down
            // (walking, a few seconds after a save loads) takes the key from the one it went to.
            retranslate_tick += 1;
            if retranslate_tick.is_multiple_of(5) {
                retranslate_held(next);
            }
        }
        if listen {
            screen_watch.poll(actions, next, labels, bound);
        }
    }
}

pub(crate) fn radar_held() -> bool {
    base() != 0 && radar_down(profile(), |key| {
        if profile().condition(key).is_some() {
            return GESTURES.try_lock().is_ok_and(|g| g.held.iter().any(|held| {
                matches!(&held.press, Press::Sources { aliases, .. } if aliases.iter().any(|&(vk, code)| vk == key && code.is_some()))
            }));
        }
        key <= 0xff && key_down_in_title(key) && hud_key_available(&HELD, key)
    })
}

fn radar_down(profile: &KeyProfile, down: impl Fn(u32) -> bool) -> bool {
    let z = u32::from(b'Z');
    profile.keys(joaat("INPUT_SELECT_RADAR_MODE")).iter().copied().any(&down)
        || (profile.actions(z).is_empty() && down(z))
}

fn hud_key_available(held: &Mutex<Vec<HeldKey>>, key: u32) -> bool {
    held.try_lock().is_ok_and(|held| !held.iter().any(|h| h.key == DIRECT_MARK | key))
}

pub(crate) fn unarmed_parts() -> (bool, bool) {
    (cond_active(joaat("INPUT_EMOTE_GREET")), cond_active(joaat("INPUT_OPEN_EMOTE_WHEEL")))
}

pub(crate) fn hotwire_flags() -> [u32; 6] {
    const IDS: [u32; 6] = [HOTWIRE_ACTION, 0xd155_cccb, 0xbd20_44f6, 0x1aaa_e62a, 0x7e30_d44e, 0x88a0_eb6e];
    IDS.map(|id| match find_action(id) {
        0 => 0,
        action => read32(action + 0x158),
    })
}

pub(crate) fn minigame_now() -> bool {
    let route = capture();
    route.hotwire || (!route.menu && active(HOTWIRE_ACTION))
}

pub(crate) fn key_for_pad_source(code: u32, negative: Option<bool>) -> Option<u32> {
    if base() == 0 {
        return None;
    }
    let mut actions: Vec<u32> = active_actions(code).collect();
    actions.sort_by_key(|&id| id != SHOW_SWITCH_CHARACTER);
    actions.into_iter().find_map(|id| key_for_action(id, code, negative))
}

pub(crate) fn key_of_action(id: u32, code: u32, negative: Option<bool>) -> Option<u32> {
    if base() == 0 {
        return own_key(id);
    }
    key_for_action(id, code, negative)
}

fn key_for_action(id: u32, code: u32, negative: Option<bool>) -> Option<u32> {
    own_key(id).or_else(|| native_prompt_key(&lock(&KEY_MAP), capture().menu, id, code, negative, resolve_active_sources))
}

fn native_prompt_key(
    map: &[Line],
    in_menu: bool,
    id: u32,
    code: u32,
    negative: Option<bool>,
    resolve: impl Fn(&[u32]) -> Option<(u32, Sources)>,
) -> Option<u32> {
    map.iter().find_map(|line| {
        let actions = line.actions(in_menu);
        if !actions.contains(&id) {
            return None;
        }
        let (first, sources) = resolve(&actions)?;
        // A directional picture asks for the half this key sends, including its native line's minus.
        let &(source, _, value) = line.signed(first, sources).first()?;
        (first == id && source == code && negative.is_none_or(|n| n == (value < 0.0))).then_some(line.key)
    })
}

pub(crate) fn aim_key() -> Option<u32> {
    if base() == 0 {
        return None;
    }
    key_for_action(joaat("INPUT_AIM"), 0x3009, None)
}

/// Whether INPUT_AIM's key is down in the title's own keyboard state (right click by default).
pub(crate) fn aim_key_held() -> bool {
    base() != 0 && aim_key().is_some_and(|vk| vk <= 0xff && key_down_in_title(vk))
}

pub(crate) fn audit_text(audit: &[(u32, Option<u32>, bool)]) -> Vec<String> {
    audit
        .iter()
        .map(|&(id, vk, own)| match vk {
            Some(vk) => format!("{id:08x}={vk:#x}{}", if own { "!" } else { "" }),
            None => format!("{id:08x}=-"),
        })
        .collect()
}

pub(crate) fn audit_source(code: u32) -> Vec<(u32, Option<u32>, bool)> {
    if base() == 0 {
        return Vec::new();
    }
    active_actions(code)
        .map(|id| {
            let key = key_for_action(id, code, None);
            (id, key, key.is_some() && key == own_key(id))
        })
        .collect()
}

fn borrowed_prompt_key(audit: &[(u32, Option<u32>, bool)]) -> Option<(u32, Vec<u32>)> {
    let &(_, shown, own) = audit.iter().find(|e| e.1.is_some())?;
    let shown = shown?;
    if !own {
        return None;
    }
    let ids: Vec<u32> = audit.iter().filter(|e| e.1 != Some(shown)).map(|e| e.0).collect();
    (!ids.is_empty()).then_some((shown, ids))
}

// The map reads its own option actions even when the title builds the icon
// from the corresponding game menu action (Invite Partner at an activity).
const MAP_OPTIONS: [(u32, u32); 2] = [
    (joaat("INPUT_GAME_MENU_OPTION"), joaat("INPUT_MAP_MENU_OPTION")),
    (joaat("INPUT_GAME_MENU_EXTRA_OPTION"), joaat("INPUT_MAP_MENU_EXTRA_OPTION")),
];

fn map_option_on(id: u32) -> bool {
    base() != 0 && capture().map && cond_active(id)
}

pub(crate) fn map_option_key(asked: u32) -> Option<u32> {
    let &(_, id) = MAP_OPTIONS.iter().find(|&&(menu, _)| menu == asked)?;
    if !map_option_on(id) || cond_active(asked) {
        return None;
    }
    own_key(id)
}

fn drives_map_option(key: u32) -> bool {
    MAP_OPTIONS.iter().any(|&(_, id)| key_drives(key, id) && map_option_on(id))
}

const WHEEL_STYLE_UP: u32 = 0xcb73_efb9;
const WHEEL_STYLE_DOWN: u32 = 0x5726_0f88;

/// On a weapon wheel a hat's WEAR STYLE asks for the menu up / down's WheelUp / WheelDown "unless
/// INPUT_MOVE_LR" (0x9930ff / 0x9a30ff), which on foot never fire there; the style is the wheel's
/// own d-pad up / down, whose keys are shown instead.
pub(crate) fn wheel_style_prompt_key(vk: u32) -> Option<u32> {
    if !weapon_wheel_open() {
        return None;
    }
    let &(real, _, cond) = profile().condition(vk)?;
    let action = match real {
        0x81 => WHEEL_STYLE_UP,
        0x82 => WHEEL_STYLE_DOWN,
        _ => return None,
    };
    if !cond.contains(&u64::from(MOVE_LR)) || (base() != 0 && !active(action)) {
        return None;
    }
    first_key_of(action).map(real_key)
}

/// The title's action activation (it links an action's sources to it), its first 19 bytes (all
/// position independent), and its allocator `(align, size) -> block`.
const ACTIVATE: usize = 0x1d_67c0;
const ACTIVATE_PROLOGUE: [u8; 19] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xec, 0xc8,
    0, 0, 0,
];
const ALLOCATE: usize = 0x4d9_c140;
/// The title's add-binding `(action, binding)`, which grows the action's lists and adds the
/// binding's codes; bindings come from a definition's own factory (its vtable slot 4:
/// `(definition, records, &action_ref) -> binding`, 0x60 bytes: 0x141405630 for plain presses,
/// 0x141405930 for hold / tap definitions, which make their own kind of binding).
const ADD_BINDING: usize = 0x140_5790;
static TRAMPOLINE: AtomicUsize = AtomicUsize::new(0);
static IMAGE: AtomicUsize = AtomicUsize::new(0);

/// Before the title links an action's sources: the asked keyboard records go into its bindings,
/// in a block of the title's own allocator (the title frees and rebuilds these arrays, e.g. around
/// the pause menu, then links again: this runs each time).
unsafe extern "win64" fn activate(action: usize) {
    REORDER_STATE.record_action_owner();
    flush_pending_reorder_if_owner();
    // SAFETY: the title's action object, on the title's thread, before its activation reads it.
    unsafe { add_to(action) };
    let original = TRAMPOLINE.load(Relaxed);
    // SAFETY: the trampoline runs the displaced prologue and goes on in the title's function.
    unsafe { std::mem::transmute::<usize, unsafe extern "win64" fn(usize)>(original)(action) }
}

/// # Safety
/// `action` is one of the title's input actions, being activated on this thread.
unsafe fn add_to(action: usize) {
    let id = read32(action + 0x128);
    let binds = profile();
    let mut wanted = binds.keys(id);
    let unbound = read32(action + 4) == 0 || read(action + 8) == 0;
    if id == MAP_ACTION {
        let key = wanted.first().copied().map(real_key);
        MAP_SHORTCUT.store(if unbound { key.unwrap_or(0) } else { 0 }, Relaxed);
    }
    if unbound {
        return;
    }
    let entry = read(read(action + 8));
    let desc = read(entry + 0x10);
    if entry == 0 || desc == 0 {
        return;
    }
    let old = read(desc + 8);
    if read32(desc + 4) == 0 || old == 0 {
        return;
    }
    let button = read32(old) & 0xffff;
    let home = home_key(&binds.homes, button, wanted.is_empty() && !native_key_has(id));
    if let Some(vk) = home && binds.actions(vk).is_empty() {
        // A native key (right click on L2): the action goes on the end of its line, so the key
        // sends the button for it when none of the line's own actions is active.
        let mut map = lock(&KEY_MAP);
        if let Some(line) = map.iter_mut().find(|line| line.key == vk)
            && !line.play.contains(&id)
        {
            line.play.push(id);
            lock(&HOMED).push((id, vk));
            tracing::info!(target: "keyboard_events", action = format_args!("{id:#010x}"), button = format_args!("{button:#x}"), key = format_args!("{vk:#x}"), "deep bind: an action with no key goes on its button's native home key's line");
        }
    } else if let Some(vk) = home {
        wanted = home.as_slice();
        let mut homed = lock(&HOMED);
        if !homed.iter().any(|h| h.0 == id) {
            homed.push((id, vk));
        }
        drop(homed);
        if cfg!(feature = "diagnostics") && first!(2000) {
            tracing::info!(target: "keyboard_events", action = format_args!("{id:#010x}"), button = format_args!("{button:#x}"), key = format_args!("{vk:#x}"), "deep bind: an action with no key gets its button's home key");
        }
    }
    let Some(&primary) = wanted.first() else { return };
    if button & 0xf000 != 0x3000 {
        return;
    }
    let flags = read32(old + 8);
    let _held = lock(&REORDER_STATE.lock);
    for &vk in wanted {
        let code = source_code(vk);
        if !ACTIVE_KEYS[vk as usize].swap(true, Relaxed) {
            tracing::info!(target: "keyboard_events", vk = format_args!("{vk:#x}"), action = format_args!("{id:#010x}"), code = format_args!("{code:#x}"), "deep bind: key's source for this action");
        }
        unsafe { add_own_binding(action, entry, code, flags) };
    }
    unsafe { order_action_bindings(action, REORDER_STATE.applied_pad_first(), Some(source_code(primary))) };
}

/// # Safety
/// `action` is one of the title's input actions and `like_entry` one of its bindings, on the
/// title's thread before the action's activation.
unsafe fn add_own_binding(action: usize, like_entry: usize, code: u32, flags: u32) {
    let base = base();
    // SAFETY: the action's bindings and their record lists, and the title's own
    // allocator, factory and add-binding, called as its code calls them.
    unsafe {
        let read32 = |at: usize| std::ptr::read_volatile(at as *const u32);
        let read = |at: usize| std::ptr::read_volatile(at as *const usize);
        let n = read32(action + 4) as usize;
        let list = read(action + 8);
        let mut all = Vec::new();
        for i in 0..n {
            let desc = read(read(list + 8 * i) + 0x10);
            if desc == 0 {
                continue;
            }
            let recs = read(desc + 8);
            let records = (0..read32(desc + 4) as usize).map(|r| recs + 12 * r);
            if cfg!(feature = "diagnostics") {
                all.extend(records.clone().map(|r| format!("{:x}/{:x}/{:x}", read32(r), read32(r + 4), read32(r + 8))));
            }
            if records.clone().any(|r| read32(r) == code) {
                return;
            }
        }
        if cfg!(feature = "diagnostics") {
            static SEEN: Mutex<Vec<u32>> = Mutex::new(Vec::new());
            let id = read32(action + 0x128);
            let mut seen = lock(&SEEN);
            if !seen.contains(&id) {
                seen.push(id);
                tracing::info!(target: "keyboard_events", action = format_args!("{id:#010x}"), bindings = n, records = %all.join(" "), "deep bind: action's records");
            }
        }
        let alloc = std::mem::transmute::<usize, unsafe extern "win64" fn(usize, usize) -> *mut u8>(
            base + ALLOCATE,
        );
        let records = alloc(4, 12);
        let desc = alloc(8, 16);
        if records.is_null() || desc.is_null() {
            return;
        }
        std::ptr::write_volatile(records.cast::<u32>(), code);
        // One button: a combo's second button (focus mode's L3 + R3) is not the key's.
        std::ptr::write_volatile(records.add(4).cast::<u32>(), 0xf000);
        std::ptr::write_volatile(records.add(8).cast::<u32>(), flags);
        std::ptr::write_volatile(desc.cast::<u32>(), 1);
        std::ptr::write_volatile(desc.add(4).cast::<u32>(), 1);
        std::ptr::write_volatile(desc.add(8).cast::<usize>(), records as usize);
        let reference: u32 = read32(like_entry + 0x18) & 0x00ff_ffff;
        let definition = read(like_entry + 8);
        if definition == 0 || read(definition) == 0 {
            return;
        }
        let factory = read(read(definition) + 0x20);
        let image = base..base + 0x5f4_0000;
        if !image.contains(&factory) {
            tracing::warn!(target: "keyboard_events", code = format_args!("{code:#x}"), "deep bind: no binding factory in the definition");
            return;
        }
        let made = std::mem::transmute::<
            usize,
            unsafe extern "win64" fn(usize, usize, *const u32) -> usize,
        >(factory)(definition, desc as usize, &reference);
        if made == 0 || read(made + 8) != definition || read(made + 0x10) != desc as usize {
            tracing::warn!(target: "keyboard_events", action = format_args!("{:#010x}", read32(action + 0x128)), code = format_args!("{code:#x}"), made = format_args!("{made:#x}"), def_vtable = format_args!("{:#x}", read(definition).wrapping_sub(base) + 0x1_4000_0000), "deep bind: the title made no binding");
            return;
        }
        std::mem::transmute::<usize, unsafe extern "win64" fn(usize, usize)>(base + ADD_BINDING)(
            action, made,
        );
        if cfg!(feature = "diagnostics") && first!(600) {
            tracing::info!(target: "keyboard_events", action = format_args!("{:#010x}", read32(action + 0x128)), code = format_args!("{code:#x}"), bindings = read32(action + 4), "deep bind: binding of its own added");
        }
    }
}

fn current_thread_token() -> u64 {
    static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);
    thread_local! {
        static TOKEN: u64 = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    }
    TOKEN.with(|&token| token)
}

/// An action fires only its **first** binding (seen in the title: INPUT_ATTACK
/// fires RT with the pad's binding first and left click with the key's first, never both).
/// `pad_used()` runs on the background `"pengvin-input-poll"` thread, so it only updates the
/// desired-order atomics; actual binding-list pointer swaps are deferred to the title's input-owner
/// thread (`activate`, and owner-verified `turn::after_aggregate`, `turn::base_eval`, and
/// `gameinput::current_reading`) serialized with `add_own_binding`.
struct ReorderState {
    // Even values select the keyboard, odd values select the pad. Each pair of switches
    // advances the keyboard generation even if the motor poll missed both switches.
    device_changes: AtomicU64,
    applied_pad_first: AtomicBool,
    pending: AtomicBool,
    action_owner: AtomicU64,
    lock: Mutex<()>,
}

impl ReorderState {
    const fn new() -> Self {
        Self {
            device_changes: AtomicU64::new(0),
            applied_pad_first: AtomicBool::new(false),
            pending: AtomicBool::new(false),
            action_owner: AtomicU64::new(0),
            lock: Mutex::new(()),
        }
    }

    fn record_action_owner(&self) {
        let token = current_thread_token();
        if self.action_owner.load(Ordering::Acquire) == token {
            return;
        }
        let prev = {
            let _held = lock(&self.lock);
            self.action_owner.swap(token, Ordering::AcqRel)
        };
        if prev != 0 && prev != token {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!(
                    target: "keyboard_events",
                    prev_owner = prev,
                    new_owner = token,
                    "deep binds: action activation ran on a different thread than before"
                );
            });
        }
    }

    fn is_action_owner(&self) -> bool {
        let owner = self.action_owner.load(Ordering::Acquire);
        owner != 0 && owner == current_thread_token()
    }

    fn ownership(&self) -> (bool, u64) {
        let changes = self.device_changes.load(Ordering::SeqCst);
        (changes & 1 != 0, changes >> 1)
    }

    fn applied_pad_first(&self) -> bool {
        self.applied_pad_first.load(Ordering::Acquire)
    }

    fn request(&self, pad_first: bool) {
        let changed = self.device_changes.try_update(Ordering::SeqCst, Ordering::SeqCst, |n| {
            (n & 1 != u64::from(pad_first)).then(|| n.wrapping_add(1))
        });
        if changed.is_ok() {
            self.pending.store(true, Ordering::SeqCst);
        }
    }

    fn flush_with(&self, apply: impl FnOnce(bool) -> usize) -> Option<(bool, usize)> {
        if !self.pending.load(Ordering::Acquire) {
            return None;
        }
        let _held = lock(&self.lock);
        // Activation can hand ownership to a different thread after the caller's fast check.
        // Keep ownership stable through both pointer stores, including activation's own flush.
        if !self.is_action_owner() {
            return None;
        }
        // Clear pending before reading `want_pad_first` (both SeqCst) so a concurrent request()
        // arriving after our read leaves `pending == true` for the next title-thread flush.
        self.pending.store(false, Ordering::SeqCst);
        let (want, _) = self.ownership();
        if self.applied_pad_first.swap(want, Ordering::AcqRel) == want {
            return None;
        }
        let moved = apply(want);
        Some((want, moved))
    }

    fn flush_if_owner_with(&self, apply: impl FnOnce(bool) -> usize) -> Option<(bool, usize)> {
        if !self.is_action_owner() {
            return None;
        }
        self.flush_with(apply)
    }
}

static REORDER_STATE: ReorderState = ReorderState::new();

pub fn pad_first() -> bool {
    pad_ownership().0
}

/// Whether the pad is currently in use and how many times the keyboard has taken over.
/// A single snapshot lets the motor poll detect a keyboard switch between two pad samples.
pub fn pad_ownership() -> (bool, u64) {
    let (pad, generation) = REORDER_STATE.ownership();
    (!crate::enabled() || pad, generation)
}

pub fn keys_used() {
    if crate::enabled() {
        REORDER_STATE.request(false);
    }
}

/// Which pad's labels the prompts show: its face buttons' names and places.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PadKind {
    Xbox = 0,
    PlayStation = 1,
    Nintendo = 2,
    Steam = 3,
}

static PAD_KIND: AtomicU8 = AtomicU8::new(PadKind::Xbox as u8);

static SWITCH_LABELS: AtomicBool = AtomicBool::new(false);

pub(crate) fn switch_labels() -> bool {
    SWITCH_LABELS.load(Relaxed)
}

pub fn pad_used(kind: PadKind, switch_labels: bool) {
    SWITCH_LABELS.store(switch_labels, Relaxed);
    if PAD_KIND.swap(kind as u8, Relaxed) != kind as u8 {
        tracing::info!(target: "keyboard_events", ?kind, "prompts: the controller in use changed kind");
    }
    REORDER_STATE.request(true);
    claim_pad_device();
}

/// The one the prompts show now.
pub fn pad_kind() -> PadKind {
    match PAD_KIND.load(Relaxed) {
        1 => PadKind::PlayStation,
        2 => PadKind::Nintendo,
        3 => PadKind::Steam,
        _ => PadKind::Xbox,
    }
}

pub fn playstation() -> bool {
    PAD_KIND.load(Relaxed) == PadKind::PlayStation as u8
}

pub fn nintendo() -> bool {
    PAD_KIND.load(Relaxed) == PadKind::Nintendo as u8
}

pub fn steam() -> bool {
    PAD_KIND.load(Relaxed) == PadKind::Steam as u8
}

/// Picks which binding belongs at `list[0]` for `pad_first`, or `None` if `list[0]` is already
/// right. When keys lead, an action's primary key from the binds file takes precedence over any
/// secondary or conditional key that may sit earlier in the list.
fn preferred_front_index(codes: &[u32], pad_first: bool, primary_key: Option<u32>) -> Option<usize> {
    if codes.len() < 2 {
        return None;
    }
    let first = |kind: fn(u32) -> bool, other: fn(u32) -> bool| {
        codes.iter().any(|&c| other(c)).then(|| codes.iter().position(|&c| kind(c))).flatten()
    };
    let want = if pad_first {
        first(is_pad_code, is_deep_key_code)
    } else {
        primary_key
            .and_then(|pk| codes.iter().position(|&c| c == pk))
            .or_else(|| first(is_deep_key_code, is_pad_code))
    };
    want.filter(|&k| k != 0)
}

/// # Safety
/// `action` is one of the title's input actions with a readable binding list, under `REORDER_STATE.lock`.
unsafe fn order_action_bindings(action: usize, pad_first: bool, primary_key: Option<u32>) -> bool {
    let n = read32(action + 4) as usize;
    let list = read(action + 8);
    if !(2..=64).contains(&n) || list == 0 {
        return false;
    }
    let first_code = |binding: usize| -> u32 {
        if binding == 0 {
            return 0;
        }
        let desc = read(binding + 0x10);
        if desc == 0 || read32(desc + 4) == 0 || read(desc + 8) == 0 {
            return 0;
        }
        read32(read(desc + 8))
    };
    let codes: Vec<u32> = (0..n).map(|k| first_code(read(list + 8 * k))).collect();
    let Some(k) = binding_front(read32(action + 0x128), &codes, pad_first, primary_key) else {
        return false;
    };
    let Some(a) = title::read::<usize>(list) else {
        return false;
    };
    let Some(b) = title::read::<usize>(list + 8 * k) else {
        return false;
    };
    // SAFETY: both binding pointers were just read through the guard under `REORDER_STATE.lock`.
    unsafe {
        std::ptr::write_volatile(list as *mut usize, b);
        std::ptr::write_volatile((list + 8 * k) as *mut usize, a);
    }
    true
}

pub fn flush_pending_reorder_if_owner() {
    if !REORDER_STATE.pending.load(Ordering::Acquire) {
        return;
    }
    let Some((pad_first, moved)) = REORDER_STATE.flush_if_owner_with(|pad_first| {
        let base = base();
        if base == 0 || PROFILE.get().is_none() {
            return 0;
        }
        ActionTable::read(base).objects().filter(|&action| {
            let primary = profile().keys(read32(action + 0x128)).first().copied().map(source_code);
            unsafe { order_action_bindings(action, pad_first, primary) }
        }).count()
    }) else { return };
    tracing::info!(target: "keyboard_events", pad_first, moved, "deep binds: first bindings follow the device in use");
}

#[doc(hidden)]
pub fn reorder_pending_for_test() -> bool {
    REORDER_STATE.pending.load(Ordering::Acquire)
}

#[doc(hidden)]
pub struct ActionOwnerGuardForTest {
    prev_owner: u64,
    prev_changes: u64,
    prev_applied: bool,
    prev_pending: bool,
}

impl Drop for ActionOwnerGuardForTest {
    fn drop(&mut self) {
        let _held = lock(&REORDER_STATE.lock);
        REORDER_STATE
            .action_owner
            .store(self.prev_owner, Ordering::Release);
        REORDER_STATE
            .device_changes
            .store(self.prev_changes, Ordering::SeqCst);
        REORDER_STATE
            .applied_pad_first
            .store(self.prev_applied, Ordering::SeqCst);
        REORDER_STATE
            .pending
            .store(self.prev_pending, Ordering::SeqCst);
    }
}

/// Records the current thread as the action-activation owner and arms a pending pad-first
/// reorder for cross-crate `GetCurrentReading` thread-affinity tests.
#[doc(hidden)]
pub fn arm_pending_pad_reorder_for_owner_test() -> ActionOwnerGuardForTest {
    let _held = lock(&REORDER_STATE.lock);
    let prev_owner = REORDER_STATE
        .action_owner
        .swap(current_thread_token(), Ordering::AcqRel);
    let prev_applied = REORDER_STATE.applied_pad_first.swap(false, Ordering::SeqCst);
    let prev_changes = REORDER_STATE.device_changes.fetch_or(1, Ordering::SeqCst);
    let prev_pending = REORDER_STATE.pending.swap(true, Ordering::SeqCst);
    ActionOwnerGuardForTest {
        prev_owner,
        prev_changes,
        prev_applied,
        prev_pending,
    }
}

#[must_use]
pub fn started() -> bool {
    base() != 0
}

pub const DEFAULT_KEY_BINDS: &str = include_str!("../../../config/key-binds.rdr2.txt");

pub fn start(base: usize) {
    use crate::settings::KeyBinds;
    IMAGE.store(base, Relaxed);
    const NATIVE_KEYS: &str = include_str!("../../../config/native-keys.default.txt");
    let (text, deep) = match &crate::settings::settings().key_binds {
        _ if !crate::enabled() => (None, None),
        KeyBinds::BuiltIn => (Some(DEFAULT_KEY_BINDS.to_owned()), None),
        KeyBinds::Keys(binds) => (None, Some(binds)),
        KeyBinds::File(file) => (
            std::fs::read_to_string(file)
                .inspect_err(|e| tracing::warn!(target: "keyboard_events", error = %e, file = %file, "key binds: file not read"))
                .ok(),
            None,
        ),
    };
    let (mut moves, mut partial) = deep.map_or_else(
        || text.as_deref().map_or((MOVE_DEFAULTS, partial::KEY), placed_keys),
        |binds| (binds.moves, binds.partial),
    );
    if (1..4).any(|i| moves[..i].contains(&moves[i])) {
        tracing::warn!(target: "keyboard_events", keys = ?moves, "key binds: two movement directions share a key, the defaults are kept");
        moves = MOVE_DEFAULTS;
    }
    for (slot, key) in MOVE_KEYS.iter().zip(moves) {
        slot.store(key, Relaxed);
    }
    let map = moved(parse_native_keys(NATIVE_KEYS), moves);
    let toggle = map.iter().find(|line| line.play.first() == Some(&PARTIAL_TOGGLE)).map_or(partial, |line| line.key);
    if moves.contains(&partial) {
        tracing::warn!(target: "keyboard_events", key = format_args!("{partial:#x}"), kept = format_args!("{toggle:#x}"), "key binds: the partial press key is a movement key, partial press keeps the key it had");
        partial = toggle;
    }
    *lock(&KEY_MAP) = map.into_iter().map(|line| Line { key: swapped(line.key, toggle, partial), ..line }).collect();
    let _ = pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Io, "menu watch", 0, watch_menus);
    let binds = match deep {
        Some(binds) => {
            let mut result = KeyProfile::default();
            for (vk, ids) in &binds.keys {
                for &id in ids {
                    result.bind(*vk, id);
                }
            }
            result.hold_wheel_open();
            Some(result)
        }
        None => text.as_deref().map(|text| parse_key_binds_file(text, &lock(&KEY_MAP))),
    };
    let install = binds.is_some_and(|profile| {
        for key in moves.into_iter().filter(|key| !profile.actions(*key).is_empty()) {
            tracing::warn!(target: "keyboard_events", key = format_args!("{key:#x}"), "key binds: a movement key has actions of its own and does not move");
        }
        if !profile.actions(partial).is_empty() {
            tracing::warn!(target: "keyboard_events", key = format_args!("{partial:#x}"), "key binds: the partial press key has actions of its own and does not turn partial press on or off");
        }
        let records = profile.count();
        tracing::info!(target: "keyboard_events", keys = profile.by_key.len(), records, "deep binds: keys get sources of their own");
        PROFILE.set(profile).is_ok() && records != 0
    });
    // SAFETY: called before the title runs, as the activation hook.
    unsafe { crate::turn::install(base) };
    if install {
        // SAFETY: before the title runs, per the caller.
        let placed = unsafe { crate::hooks::trampoline(base + ACTIVATE, &ACTIVATE_PROLOGUE, activate as unsafe extern "win64" fn(usize) as usize) };
        match placed {
            Some(original) => {
                TRAMPOLINE.store(original, Relaxed);
                tracing::info!(target: "keyboard_events", binds = profile().count(), "keyboard bindings go in at each action activation");
            }
            None => tracing::warn!(target: "keyboard_events", "the action activation is not the expected code (another build?); no bindings"),
        }
        // SAFETY: as above.
        unsafe { exclusive::install(base) };
    }
    listen::start(base);
    let spawned = pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Background, "keyboard events", 0, move || {
        let read = |at: usize| -> usize {
            // SAFETY: pointer-sized words of the mapped image or of title objects it points at.
            unsafe { std::ptr::read_volatile(at as *const usize) }
        };
        let (keyboard, object, handler) = loop {
            let keyboard = read(base + KEYBOARD_SLOT);
            let pad = read(base + PAD_SLOT);
            if keyboard != 0 && pad != 0 {
                let node = read(pad + 8);
                if node != 0 {
                    break (keyboard, read(node), read(node + 8));
                }
            }
            std::thread::sleep(Duration::from_millis(500));
        };
        if handler != base + BUFFER_HANDLER {
            tracing::warn!(target: "keyboard_events", handler = format_args!("+{:#x}", handler.wrapping_sub(base)), "the pad's subscriber is not the expected buffer; left alone");
            return;
        }
        if read(keyboard + 8) != 0 {
            tracing::warn!(target: "keyboard_events", "the keyboard already has a subscriber; left alone");
            return;
        }
        // SAFETY: `handler` is the title's function at `BUFFER_HANDLER` (checked above), of the
        // `Handler` signature.
        let handler: Handler = unsafe { std::mem::transmute::<usize, Handler>(handler) };
        let me = Relay { object, handler };
        *lock(&RELAY) = Some(me);
        let node: &'static mut [usize; 8] = Box::leak(Box::new([0usize; 8]));
        node[0] = std::ptr::from_mut(Box::leak(Box::new(me))) as usize;
        node[1] = relay as Handler as usize;
        // SAFETY: the keyboard device's list head, one pointer-sized store.
        unsafe { std::ptr::write_volatile((keyboard + 8) as *mut usize, node.as_ptr() as usize) };
        tracing::info!(
            target: "keyboard_events",
            keyboard = format_args!("{keyboard:#x}"),
            buffer = format_args!("{object:#x}"),
            "the keyboard's events now reach the title's input buffer"
        );
    });
    if let Err(e) = spawned {
        tracing::warn!(target: "keyboard_events", error = %e, "keyboard events did not start");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The menu watch's release reaches the title's handler on a thread the loader's start hook
    /// gave a TEB, not on the watch's own (#1823), and lets the keys go.
    #[test]
    fn a_release_into_a_menu_runs_on_a_thread_with_a_teb() {
        static STARTED: pengvin_probe::Mutex<Vec<std::thread::ThreadId>> =
            pengvin_probe::Mutex::new(Vec::new());
        static HANDLED: pengvin_probe::Mutex<Vec<(std::thread::ThreadId, u32, u32)>> =
            pengvin_probe::Mutex::new(Vec::new());
        fn on_start(_tid: u32, _low: usize, _high: usize) {
            STARTED.lock().unwrap().push(std::thread::current().id());
        }
        fn on_exit(_tid: u32, _code: u32) {}
        unsafe extern "win64" fn handler(_object: *mut c_void, event: *const Event) {
            // SAFETY: the event `release_all_held` made, for this call.
            let e = unsafe { *event };
            HANDLED
                .lock()
                .unwrap()
                .push((std::thread::current().id(), e.source, e.kind));
        }
        use pengvin_win32::thread::{ThreadHooks, register_thread_hooks};
        register_thread_hooks(Some(ThreadHooks {
            on_thread_start: on_start,
            on_thread_exit: on_exit,
        }));
        *RELAY.lock().unwrap() = Some(Relay { object: 0x1000, handler });
        apply_press(
            &mut HELD.lock().unwrap(),
            0x57,
            0x3011,
            true,
            -1.0,
            |_, _, _| {},
        );

        release_all_held_into_menu();

        *RELAY.lock().unwrap() = None;
        register_thread_hooks(None);
        let handled = HANDLED.lock().unwrap().clone();
        let started = STARTED.lock().unwrap().clone();
        assert_eq!(handled.len(), 1, "{handled:?}");
        let (on, source, kind) = handled[0];
        assert_eq!((source, kind), (0x3011 << 8 | PAD_INDEX, 3));
        assert_ne!(on, std::thread::current().id());
        assert!(started.contains(&on), "{started:?}");
        assert!(HELD.lock().unwrap().is_empty());
    }

    /// Synthetic action + binding list with the exact offsets read/swapped by `order_action_bindings`.
    #[repr(C)]
    struct TestDesc {
        cap: u32,
        count: u32,
        records: usize,
    }

    #[repr(C)]
    struct TestBinding {
        pad: [usize; 2],
        desc: usize,
    }

    #[repr(C)]
    struct TestAction {
        cap: u32,
        count: u32,
        list: usize,
        rest: [u8; 0x120],
    }

    #[test]
    fn pad_only_request_defers_pointer_swap_until_title_thread_flush() {
        let state = ReorderState::new();
        state.record_action_owner();
        let left_click = 0x7c << 16 | DEEP_LOW;
        let pad_rt = 0x300c;

        let key_rec = [left_click, 0xf000u32, 0];
        let pad_rec = [pad_rt, 0xf000u32, 0];
        let key_desc = TestDesc { cap: 1, count: 1, records: key_rec.as_ptr() as usize };
        let pad_desc = TestDesc { cap: 1, count: 1, records: pad_rec.as_ptr() as usize };
        let key_binding = TestBinding { pad: [0; 2], desc: std::ptr::from_ref(&key_desc) as usize };
        let pad_binding = TestBinding { pad: [0; 2], desc: std::ptr::from_ref(&pad_desc) as usize };
        let key_ptr = std::ptr::from_ref(&key_binding) as usize;
        let pad_ptr = std::ptr::from_ref(&pad_binding) as usize;
        let mut list = [key_ptr, pad_ptr];
        let action = TestAction { cap: 2, count: 2, list: list.as_mut_ptr() as usize, rest: [0; 0x120] };
        let action_ptr = std::ptr::from_ref(&action) as usize;

        // Background input-poll thread requests pad-first without touching the action's list.
        std::thread::scope(|s| {
            s.spawn(|| state.request(true));
        });
        assert!(state.ownership().0, "desired order updates immediately for prompt queries");
        assert!(state.pending.load(Ordering::Acquire), "reorder must be deferred");
        assert_eq!(list, [key_ptr, pad_ptr], "background thread must not mutate binding pointers");

        // Pad-only per-frame title-thread hook flushes the deferred reorder.
        let flushed = state.flush_with(|pad_first| {
            // SAFETY: synthetic action owned by this test with valid binding pointers.
            usize::from(unsafe { order_action_bindings(action_ptr, pad_first, Some(left_click)) })
        });
        assert_eq!(flushed, Some((true, 1)));
        assert!(!state.pending.load(Ordering::Acquire));
        assert_eq!(list, [pad_ptr, key_ptr], "pad binding promoted to slot 0 on title thread");

        // Repeated flush with no new device change is a no-op.
        assert_eq!(state.flush_with(|_| panic!("unexpected reorder")), None);
    }
}

use super::{ActionTable, DEFAULT_KEY_BINDS, Event, IMAGE, PAD_INDEX};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{OnceLock, mpsc};
use std::time::{Duration, Instant};

const MOST_ROWS: usize = 8192;
const MOST_ACTIONS: usize = 2048;
const MOST_PADS: usize = 4;
const EVERY: Duration = Duration::from_millis(8);
const NATIVE_KEYS: &str = include_str!("../../../../config/native-keys.default.txt");

static ON: AtomicBool = AtomicBool::new(false);
static TAPE: pengvin_probe::Mutex<Option<Tape>> = pengvin_probe::Mutex::new(None);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Button {
    DpadUp,
    DpadRight,
    DpadDown,
    DpadLeft,
    Y,
    B,
    A,
    X,
    Lb,
    Lt,
    Ls,
    Rb,
    Rt,
    Rs,
    View,
    Menu,
    LeftX,
    LeftY,
    RightX,
    RightY,
    Bound,
}

impl Button {
    const SOURCES: [Button; 20] = [
        Button::DpadUp,
        Button::DpadRight,
        Button::DpadDown,
        Button::DpadLeft,
        Button::Y,
        Button::B,
        Button::A,
        Button::X,
        Button::Lb,
        Button::Lt,
        Button::Ls,
        Button::Rb,
        Button::Rt,
        Button::Rs,
        Button::View,
        Button::Menu,
        Button::LeftX,
        Button::LeftY,
        Button::RightX,
        Button::RightY,
    ];

    const READ: [(u32, Button); 14] = [
        (0x1, Button::Menu),
        (0x2, Button::View),
        (0x4, Button::A),
        (0x8, Button::B),
        (0x10, Button::X),
        (0x20, Button::Y),
        (0x40, Button::DpadUp),
        (0x80, Button::DpadDown),
        (0x100, Button::DpadLeft),
        (0x200, Button::DpadRight),
        (0x400, Button::Lb),
        (0x800, Button::Rb),
        (0x1000, Button::Ls),
        (0x2000, Button::Rs),
    ];

    fn of_source(source: u32) -> Button {
        source
            .checked_sub(0x3000)
            .and_then(|at| Self::SOURCES.get(at as usize))
            .copied()
            .unwrap_or(Button::Bound)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Device {
    Key,
    MouseLeft,
    MouseRight,
    MouseMiddle,
    MouseBack,
    MouseForward,
    WheelUp,
    WheelDown,
}

impl Device {
    fn of_key(key: u32) -> Device {
        match key {
            0x7c => Device::MouseLeft,
            0x7d => Device::MouseRight,
            0x7e => Device::MouseMiddle,
            0x7f => Device::MouseBack,
            0x80 => Device::MouseForward,
            0x81 => Device::WheelUp,
            0x82 => Device::WheelDown,
            _ => Device::Key,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Change {
    Pressed,
    Released,
    Axis,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Context {
    pub keyboard: bool,
    pub menu: bool,
    pub map: bool,
    pub wheel: bool,
    pub vehicle: bool,
    pub minigame: bool,
}

impl Context {
    fn now() -> Self {
        let screen = super::capture();
        Self {
            keyboard: !super::pad_first(),
            menu: screen.menu,
            map: screen.map,
            wheel: screen.wheel,
            vehicle: screen.vehicle,
            minigame: screen.minigame(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Prompt {
    pub action: String,
    pub button: Option<Button>,
    pub shows_key: bool,
    pub usable: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Snapshot {
    pub context: Context,
    pub prompts: Vec<Prompt>,
    pub actions: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum What {
    Input {
        device: Device,
        pressed: bool,
    },
    Resolved {
        action: String,
    },
    Prompted {
        action: Option<String>,
        button: Option<Button>,
        busy: bool,
    },
    Sent {
        button: Button,
        change: Change,
        value: f32,
    },
    Read {
        pad: u8,
        button: Button,
        value: f32,
    },
    Action {
        action: String,
        active: bool,
    },
    Prompt {
        prompt: Prompt,
        shown: bool,
    },
    Context {
        context: Context,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub at_ms: u32,
    #[serde(flatten)]
    pub what: What,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Recording {
    pub seconds: f32,
    pub lost: u64,
    pub before: Snapshot,
    pub entries: Vec<Entry>,
}

type Shown = (u32, bool, bool, Option<u32>);

#[derive(Clone, Copy)]
enum Raw {
    Input {
        key: u32,
        pressed: bool,
    },
    Resolved(u32),
    Prompted {
        action: Option<u32>,
        source: Option<u32>,
        busy: bool,
    },
    Sent {
        source: u32,
        kind: u32,
        value: f32,
    },
    Read {
        pad: u8,
        button: Button,
        value: f32,
    },
    Action {
        id: u32,
        active: bool,
    },
    Prompt {
        prompt: Shown,
        shown: bool,
    },
    Context(Context),
}

struct Tape {
    started: Instant,
    rows: Vec<(u32, Raw)>,
    lost: u64,
    pads: Vec<(usize, u32, u8, u8)>,
    seen: Seen,
    watched: Instant,
    stop: mpsc::Sender<()>,
}

impl Tape {
    fn watch(&mut self) {
        if self.watched.elapsed() < EVERY {
            return;
        }
        self.watched = Instant::now();
        let now = Seen::read();
        if now == self.seen {
            return;
        }
        let mut rows = Vec::new();
        self.seen.changes(&now, |raw| rows.push(raw));
        rows.into_iter().for_each(|raw| self.push(raw));
        self.seen = now;
    }

    fn push(&mut self, raw: Raw) {
        if self.rows.len() < MOST_ROWS {
            let at = u32::try_from(self.started.elapsed().as_millis()).unwrap_or(u32::MAX);
            self.rows.push((at, raw));
        } else {
            self.lost += 1;
        }
    }
}

fn note(raw: Raw) {
    if let Some(tape) = TAPE.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
        tape.push(raw);
    }
}

#[inline]
pub fn recording() -> bool {
    ON.load(Ordering::Relaxed)
}

#[inline]
pub(super) fn input(key: u32, kind: u32) {
    if recording() && matches!(kind, 7 | 11) {
        note(Raw::Input {
            key,
            pressed: kind == 7,
        });
    }
}

#[inline]
pub(super) fn resolved(action: u32) {
    if recording() {
        note(Raw::Resolved(action));
    }
}

#[inline]
pub(super) fn prompted(action: Option<u32>, source: Option<u32>, busy: bool) {
    if recording() {
        note(Raw::Prompted {
            action,
            source,
            busy,
        });
    }
}

#[inline]
pub(super) fn sent(event: &Event) {
    if recording() && event.source & 0xff == PAD_INDEX {
        note(Raw::Sent {
            source: event.source >> 8,
            kind: event.kind,
            value: event.value,
        });
    }
}

pub fn watch() {
    if !recording() {
        return;
    }
    if let Some(tape) = TAPE.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
        tape.watch();
    }
}

pub fn read(pad: usize, buttons: u32, left: f32, right: f32) {
    if !recording() {
        return;
    }
    let level = |value: f32| (value.clamp(0.0, 1.0) * 4.0).round() as u8;
    let now = (buttons & 0x3fff, level(left), level(right));
    let mut tape = TAPE.lock().unwrap_or_else(|p| p.into_inner());
    let Some(tape) = tape.as_mut() else {
        return;
    };
    let at = match tape.pads.iter().position(|seen| seen.0 == pad) {
        Some(at) => at,
        None if tape.pads.len() < MOST_PADS => {
            tape.pads.push((pad, 0, 0, 0));
            tape.pads.len() - 1
        }
        None => return,
    };
    let was = tape.pads[at];
    if (was.1, was.2, was.3) == now {
        return;
    }
    tape.pads[at] = (pad, now.0, now.1, now.2);
    let pad = at as u8;
    for (bit, button) in Button::READ {
        if (was.1 ^ now.0) & bit != 0 {
            tape.push(Raw::Read {
                pad,
                button,
                value: f32::from(u8::from(now.0 & bit != 0)),
            });
        }
    }
    for (was, now, button) in [(was.2, now.1, Button::Lt), (was.3, now.2, Button::Rt)] {
        if was != now {
            tape.push(Raw::Read {
                pad,
                button,
                value: f32::from(now) / 4.0,
            });
        }
    }
}

#[derive(Clone, Default, PartialEq)]
struct Seen {
    context: Context,
    actions: Vec<u32>,
    prompts: Vec<Shown>,
}

fn shown() -> impl Iterator<Item = Shown> {
    super::screen_prompts()
        .into_iter()
        .flatten()
        .map(|(picture, action, usable)| {
            let shows_key = crate::prompts::is_key_cap(picture);
            let source = if shows_key {
                crate::prompts::action::cap_action(picture).and_then(|(_, source)| source)
            } else {
                crate::prompts::pad_source_of_picture(picture as i32).map(|(code, _, _)| code)
            };
            (action, shows_key, usable, source)
        })
}

pub fn prompts() -> Vec<Prompt> {
    shown().map(prompt).collect()
}

impl Seen {
    fn read() -> Self {
        let base = IMAGE.load(Ordering::Relaxed);
        let mut actions = Vec::new();
        let mut prompts = Vec::new();
        if base != 0 {
            actions.extend(
                ActionTable::read(base).objects().take(MOST_ACTIONS)
                    .filter(|&action| super::action_active(action))
                    .map(|action| super::read32(action + 0x128)),
            );
            actions.sort_unstable();
            actions.dedup();
            prompts.extend(shown());
            prompts.sort_unstable();
            prompts.dedup();
        }
        Self {
            context: Context::now(),
            actions,
            prompts,
        }
    }

    fn changes(&self, now: &Seen, mut push: impl FnMut(Raw)) {
        if self.context != now.context {
            push(Raw::Context(now.context));
        }
        for &prompt in self
            .prompts
            .iter()
            .filter(|prompt| now.prompts.binary_search(prompt).is_err())
        {
            push(Raw::Prompt {
                prompt,
                shown: false,
            });
        }
        for &prompt in now
            .prompts
            .iter()
            .filter(|prompt| self.prompts.binary_search(prompt).is_err())
        {
            push(Raw::Prompt {
                prompt,
                shown: true,
            });
        }
        for &id in self
            .actions
            .iter()
            .filter(|id| now.actions.binary_search(id).is_err())
        {
            push(Raw::Action { id, active: false });
        }
        for &id in now
            .actions
            .iter()
            .filter(|id| self.actions.binary_search(id).is_err())
        {
            push(Raw::Action { id, active: true });
        }
    }

    fn named(&self) -> Snapshot {
        Snapshot {
            context: self.context,
            prompts: self.prompts.iter().copied().map(prompt).collect(),
            actions: self.actions.iter().copied().map(action_name).collect(),
        }
    }
}

fn names() -> &'static [(u32, &'static str)] {
    static NAMES: OnceLock<Vec<(u32, &'static str)>> = OnceLock::new();
    NAMES.get_or_init(|| {
        let mut names: Vec<(u32, &'static str)> = [NATIVE_KEYS, DEFAULT_KEY_BINDS]
            .into_iter()
            .flat_map(|text| {
                text.split(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'))
            })
            .filter(|word| word.starts_with("INPUT_"))
            .map(|word| (super::joaat(word), word))
            .collect();
        names.sort_unstable();
        names.dedup_by_key(|name| name.0);
        names
    })
}

pub fn action_name(id: u32) -> String {
    let names = names();
    match names.binary_search_by_key(&id, |name| name.0) {
        Ok(at) => names[at].1.to_owned(),
        Err(_) => format!("{id:#010x}"),
    }
}

fn button_of_action(id: u32) -> Option<Button> {
    let action = super::find_action(id);
    super::first_pad_source(action).map(Button::of_source)
}

fn prompt((action, shows_key, usable, source): Shown) -> Prompt {
    Prompt {
        action: action_name(action),
        button: button_of_action(action).or_else(|| source.map(Button::of_source)),
        shows_key,
        usable,
    }
}

fn named(raw: Raw) -> What {
    match raw {
        Raw::Input { key, pressed } => What::Input {
            device: Device::of_key(key),
            pressed,
        },
        Raw::Resolved(id) => What::Resolved {
            action: action_name(id),
        },
        Raw::Prompted {
            action,
            source,
            busy,
        } => What::Prompted {
            action: action.map(action_name),
            button: source.map(Button::of_source),
            busy,
        },
        Raw::Sent {
            source,
            kind,
            value,
        } => What::Sent {
            button: Button::of_source(source),
            change: match kind {
                7 => Change::Pressed,
                11 => Change::Released,
                _ => Change::Axis,
            },
            value,
        },
        Raw::Read { pad, button, value } => What::Read { pad, button, value },
        Raw::Action { id, active } => What::Action {
            action: action_name(id),
            active,
        },
        Raw::Prompt {
            prompt: shown,
            shown: up,
        } => What::Prompt {
            prompt: prompt(shown),
            shown: up,
        },
        Raw::Context(context) => What::Context { context },
    }
}

pub fn snapshot() -> Snapshot {
    Seen::read().named()
}

pub fn start(most: Duration, done: impl FnOnce(Recording) + Send + 'static) -> bool {
    let before = Seen::read();
    let (stop, stopped) = mpsc::channel();
    {
        let mut tape = TAPE.lock().unwrap_or_else(|p| p.into_inner());
        if tape.is_some() {
            return false;
        }
        *tape = Some(Tape {
            started: Instant::now(),
            rows: Vec::with_capacity(1024),
            lost: 0,
            pads: Vec::new(),
            seen: before.clone(),
            watched: Instant::now(),
            stop,
        });
    }
    ON.store(true, Ordering::Release);
    let finishing = pengvin_linux::thread::spawn(
        pengvin_linux::thread::Class::Background,
        "controls recording",
        0,
        move || {
            let _ = stopped.recv_timeout(most);
            finish(before, done);
        },
    );
    if let Err(error) = finishing {
        ON.store(false, Ordering::Release);
        *TAPE.lock().unwrap_or_else(|p| p.into_inner()) = None;
        tracing::warn!(target: "keyboard_events", %error, "the controls recording did not start");
        return false;
    }
    true
}

pub fn stop() {
    ON.store(false, Ordering::Release);
    if let Some(tape) = TAPE.lock().unwrap_or_else(|p| p.into_inner()).as_ref() {
        let _ = tape.stop.send(());
    }
}

fn finish(before: Seen, done: impl FnOnce(Recording)) {
    ON.store(false, Ordering::Release);
    let Some(tape) = TAPE.lock().unwrap_or_else(|p| p.into_inner()).take() else {
        return;
    };
    done(Recording {
        seconds: tape.started.elapsed().as_secs_f32(),
        lost: tape.lost,
        before: before.named(),
        entries: tape
            .rows
            .into_iter()
            .map(|(at_ms, raw)| Entry {
                at_ms,
                what: named(raw),
            })
            .collect(),
    });
}

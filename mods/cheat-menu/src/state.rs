//! Menu UI state, keyboard/pad navigation, and shared atomic noclip state.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};

use pengvin_mod::input::{
    PAD_A, PAD_B, PAD_DPAD_DOWN, PAD_DPAD_LEFT, PAD_DPAD_RIGHT, PAD_DPAD_UP, VK_A, VK_BACK,
    VK_CONTROL, VK_D, VK_DOWN, VK_F10, VK_F11, VK_LCONTROL, VK_LEFT, VK_LSHIFT, VK_RCONTROL,
    VK_RETURN, VK_RIGHT, VK_RSHIFT, VK_S, VK_SHIFT, VK_SPACE, VK_UP, VK_W,
};

pub use crate::vehicles::{
    VEHICLE_CATEGORIES, Vehicle, VehicleCategory, vehicle_by_model, vehicles_in,
};

pub const WEATHERS: [(&str, &str); 17] = [
    ("Sunny", "am_sunny"),
    ("Clear", "am_clear"),
    ("Scattered clouds", "am_scattered_clouds"),
    ("Cloudy", "am_clouds"),
    ("Overcast", "am_overcast"),
    ("Haze", "am_haze"),
    ("Misty", "am_misty"),
    ("Fog", "am_fog"),
    ("Drizzle", "am_drizzle"),
    ("Shower", "am_shower"),
    ("Rain", "am_rain"),
    ("Heavy rain", "am_heavyrain"),
    ("Thunderstorm", "am_thunder_storm"),
    ("Tropical storm", "am_tropical_storm"),
    ("Hurricane", "am_hurricane"),
    ("Sandstorm", "sandstorm"),
    ("Hail", "hail"),
];

pub const DEFAULT_WEATHER_INTERVAL_HOURS: u32 = 3;
pub const MAX_WEATHER_INTERVAL_HOURS: u32 = 24;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WeatherMode {
    #[default]
    Default,
    Random,
    Fixed(usize),
}

impl WeatherMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Default => "Default",
            Self::Random => "Random",
            Self::Fixed(index) => WEATHERS.get(index).map_or("Default", |weather| weather.0),
        }
    }

    pub fn step(self, delta: i32) -> Self {
        let index = match self {
            Self::Default => 0,
            Self::Random => 1,
            Self::Fixed(index) => index + 2,
        };
        match cycle(index, delta, WEATHERS.len() + 2) {
            0 => Self::Default,
            1 => Self::Random,
            index => Self::Fixed(index - 2),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct WeatherSettings {
    pub available: bool,
    pub mode: WeatherMode,
    pub interval_hours: u32,
}

impl Default for WeatherSettings {
    fn default() -> Self {
        Self {
            available: false,
            mode: WeatherMode::Default,
            interval_hours: DEFAULT_WEATHER_INTERVAL_HOURS,
        }
    }
}

/// `1x`..`10x` labels with their multipliers, shared by every speed and power row.
const MULTIPLIERS: [(&str, f32); 10] = [
    ("1x", 1.0),
    ("2x", 2.0),
    ("3x", 3.0),
    ("4x", 4.0),
    ("5x", 5.0),
    ("6x", 6.0),
    ("7x", 7.0),
    ("8x", 8.0),
    ("9x", 9.0),
    ("10x", 10.0),
];

pub const PLAYER_SPEEDS: [(&str, f32); 10] = MULTIPLIERS;
pub const DEFAULT_PLAYER_SPEED_INDEX: usize = 0;
pub const JUMP_POWERS: [(&str, f32); 10] = MULTIPLIERS;
pub const VEHICLE_SPEEDS: [(&str, f32); 10] = MULTIPLIERS;
pub const NOCLIP_SPEEDS: [(&str, f32); 10] = MULTIPLIERS;
const DEFAULT_NOCLIP_SPEED_INDEX: u8 = 0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Destination {
    /// The map's waypoint, on the highest surface there.
    Waypoint,
    Airport,
    Beach,
    Downtown,
    GolfIsland,
}

const DESTINATIONS: [(Destination, &str); 5] = [
    (Destination::Waypoint, "Waypoint"),
    (Destination::Airport, "Airport"),
    (Destination::Beach, "Beach"),
    (Destination::Downtown, "Downtown"),
    (Destination::GolfIsland, "Golf Island"),
];

/// Preset amounts for the wallet and bank rows; the row's last choice is a typed amount.
pub const CASH_AMOUNTS: [(i64, &str); 9] = [
    (1_000, "$1K"),
    (5_000, "$5K"),
    (10_000, "$10K"),
    (20_000, "$20K"),
    (100_000, "$100K"),
    (1_000_000, "$1M"),
    (10_000_000, "$10M"),
    (100_000_000, "$100M"),
    (1_000_000_000, "$1B"),
];
const CUSTOM_DIGITS: usize = 10;

pub const LEADS: [&str; 2] = ["Jason", "Lucia"];
/// Criminal profiles, best first; the last is the Irredeemable condition rather than a score.
pub const PROFILES: [&str; 5] = ["Professional", "Hardened", "Violent", "Psycho", "Irredeemable"];
pub const SKILLS: [&str; 3] = ["Strength", "Cardio", "Focus"];
pub const RELATIONSHIP_STEP: i32 = 5;

/// The highest training level index of a lead's skill: Lucia's strength has a fifth, special body.
pub const fn top_level(who: usize, skill: usize) -> u8 {
    if who == 1 && skill == 0 { 4 } else { 3 }
}

/// A value the runtime keeps where it was, undoing the title's changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lock {
    Profile(usize),
    Relationship,
    Training(usize),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Locks {
    pub profile: [bool; 2],
    pub relationship: bool,
    pub training: [bool; 2],
}

impl Locks {
    pub fn get(&self, lock: Lock) -> bool {
        match lock {
            Lock::Profile(who) => self.profile[who],
            Lock::Relationship => self.relationship,
            Lock::Training(who) => self.training[who],
        }
    }
}

/// Character progress the runtime reads from the title while the Character submenu is open.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Progress {
    pub profile: [Option<usize>; 2],
    pub relationship: Option<i32>,
    /// Level indexes (the title's Fitness app shows them from 1).
    pub training: [[Option<u8>; 3]; 2],
    pub locks: Locks,
}

/// Noclip movement keys kept from the title while noclip is active:
/// W, S, A, D, Space, Ctrl (generic/left/right), Shift (generic/left/right).
pub const NOCLIP_MOVE_KEYS: [u8; 11] = [
    VK_W,
    VK_S,
    VK_A,
    VK_D,
    VK_SPACE,
    VK_CONTROL,
    VK_LCONTROL,
    VK_RCONTROL,
    VK_SHIFT,
    VK_LSHIFT,
    VK_RSHIFT,
];

/// Noclip's base metres a second, Shift/RB boost multiplier, and vehicle scale.
pub const NOCLIP_SPEED: f32 = 20.0;
pub const NOCLIP_FAST: f32 = 4.0;
pub const NOCLIP_VEHICLE: f32 = 1.5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Switch {
    Freeze,
    Empty,
    HidePlayer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Request {
    GodToggle,
    InfiniteStaminaToggle,
    NoRagdollToggle,
    PlayerSpeedStep(i32),
    JumpPowerStep(i32),
    VehicleGodToggle,
    VehicleSpeedStep(i32),
    VehicleBoost,
    VehicleGravityToggle,
    ClearWanted,
    NeverWantedToggle,
    ClockStep(i32),
    WeatherStep(i32),
    WeatherIntervalStep(i32),
    Teleport(Destination),
    Spawn(&'static Vehicle),
    AddCash(i64),
    RemoveCash(i64),
    DepositBank(i64),
    SetProfile { who: usize, profile: usize },
    SetRelationship(i32),
    SetTraining { who: usize, skill: usize, level: u8 },
    Lock(Lock),
    RefillAmmo,
    Save,
    RepairVehicle,
    Heal,
    Hold(Switch),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HoldStatus {
    pub freeze: bool,
    pub empty: bool,
    pub hidden: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NoclipHeld {
    pub forward: bool,
    pub back: bool,
    pub left: bool,
    pub right: bool,
    pub up: bool,
    pub down: bool,
    pub fast: bool,
}

/// Noclip movement axes in `-1..=1` plus the boost button, from keys and pad combined.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NoclipInput {
    pub forward: f32,
    pub right: f32,
    pub up: f32,
    pub fast: bool,
}

impl From<NoclipHeld> for NoclipInput {
    fn from(h: NoclipHeld) -> Self {
        let axis = |a: bool, b: bool| f32::from(u8::from(a)) - f32::from(u8::from(b));
        Self {
            forward: axis(h.forward, h.back),
            right: axis(h.right, h.left),
            up: axis(h.up, h.down),
            fast: h.fast,
        }
    }
}

/// Lock-free noclip state shared across input, script tick, overlay, and noclip worker threads.
pub struct NoclipShared {
    on: AtomicBool,
    held: AtomicU8,
    /// Analog pad axes (`forward`, `right`, `up`) as f32 bits, and the pad's boost button.
    pad_axes: [AtomicU32; 3],
    pad_fast: AtomicBool,
    /// Index into [`NOCLIP_SPEEDS`].
    speed_index: AtomicU8,
    /// The script tick has prepared the on-foot physics before the fly thread may move it.
    on_foot: AtomicBool,
    facing: [AtomicU32; 3],
}

impl Default for NoclipShared {
    fn default() -> Self {
        Self::new()
    }
}

impl NoclipShared {
    pub fn new() -> Self {
        Self {
            on: AtomicBool::new(false),
            held: AtomicU8::new(0),
            pad_axes: [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)],
            pad_fast: AtomicBool::new(false),
            speed_index: AtomicU8::new(DEFAULT_NOCLIP_SPEED_INDEX),
            on_foot: AtomicBool::new(false),
            facing: [
                AtomicU32::new(0),
                AtomicU32::new(1.0_f32.to_bits()),
                AtomicU32::new(0),
            ],
        }
    }

    pub fn noclip_on(&self) -> bool {
        self.on.load(Ordering::Acquire)
    }

    pub fn set_noclip(&self, on: bool) {
        self.on.store(on, Ordering::Release);
        if !on {
            self.clear_inputs();
        }
    }

    pub fn toggle(&self) -> bool {
        let now = !self.on.fetch_xor(true, Ordering::AcqRel);
        if !now {
            self.clear_inputs();
        }
        now
    }

    fn clear_inputs(&self) {
        self.on_foot.store(false, Ordering::Release);
        self.held.store(0, Ordering::Relaxed);
        for cell in &self.pad_axes {
            cell.store(0, Ordering::Relaxed);
        }
        self.pad_fast.store(false, Ordering::Relaxed);
    }

    pub fn set_held_bits(&self, bits: u8) {
        self.held.store(bits, Ordering::Relaxed);
    }

    pub fn held(&self) -> NoclipHeld {
        held_from(self.held.load(Ordering::Relaxed))
    }

    /// Stores the pad's noclip axes (each clamped to `-1..=1`) and boost button.
    pub fn set_noclip_pad(&self, forward: f32, right: f32, up: f32, fast: bool) {
        for (cell, v) in self.pad_axes.iter().zip([forward, right, up]) {
            cell.store(v.clamp(-1.0, 1.0).to_bits(), Ordering::Relaxed);
        }
        self.pad_fast.store(fast, Ordering::Relaxed);
    }

    /// Keyboard and pad movement combined, each axis clamped to `-1..=1`.
    pub fn noclip_input(&self) -> NoclipInput {
        let kb = NoclipInput::from(self.held());
        let pad = self
            .pad_axes
            .each_ref()
            .map(|c| f32::from_bits(c.load(Ordering::Relaxed)));
        NoclipInput {
            forward: (kb.forward + pad[0]).clamp(-1.0, 1.0),
            right: (kb.right + pad[1]).clamp(-1.0, 1.0),
            up: (kb.up + pad[2]).clamp(-1.0, 1.0),
            fast: kb.fast || self.pad_fast.load(Ordering::Relaxed),
        }
    }

    pub fn noclip_speed_index(&self) -> usize {
        usize::from(self.speed_index.load(Ordering::Relaxed)).min(NOCLIP_SPEEDS.len() - 1)
    }

    pub fn noclip_speed_multiplier(&self) -> f32 {
        NOCLIP_SPEEDS[self.noclip_speed_index()].1
    }

    pub fn step_noclip_speed(&self, delta: i32) {
        let next = cycle(self.noclip_speed_index(), delta, NOCLIP_SPEEDS.len());
        self.speed_index.store(next as u8, Ordering::Relaxed);
    }

    /// Noclip's 3D motion over `dt` seconds at the chosen noclip speed (see [`motion_at`]).
    pub fn noclip_motion(
        &self,
        input: impl Into<NoclipInput>,
        facing: [f32; 3],
        dt: f32,
    ) -> [f32; 3] {
        motion_at(input, facing, dt, self.noclip_speed_multiplier())
    }

    pub fn noclip_on_foot(&self) -> bool {
        self.noclip_on() && self.on_foot.load(Ordering::Acquire)
    }

    pub fn set_noclip_on_foot(&self, ready: bool) {
        self.on_foot.store(ready, Ordering::Release);
    }

    pub fn set_noclip_facing(&self, facing: [f32; 3]) {
        for (cell, v) in self.facing.iter().zip(facing) {
            cell.store(v.to_bits(), Ordering::Relaxed);
        }
    }

    pub fn noclip_facing(&self) -> [f32; 3] {
        self.facing
            .each_ref()
            .map(|cell| f32::from_bits(cell.load(Ordering::Relaxed)))
    }
}

/// Noclip's 3D motion over `dt` seconds (with `dt = 1`, its velocity) at `speed_multiplier`:
/// forward along the full camera `facing` (looking up or down flies up or down), strafe level to
/// the right, and vertical; diagonals no faster than straight lines.
pub fn motion_at(
    input: impl Into<NoclipInput>,
    facing: [f32; 3],
    dt: f32,
    speed_multiplier: f32,
) -> [f32; 3] {
    let input = input.into();
    let len3 = (facing[0] * facing[0] + facing[1] * facing[1] + facing[2] * facing[2]).sqrt();
    let fwd = if len3 > 1e-3 {
        facing.map(|c| c / len3)
    } else {
        [0.0, 1.0, 0.0]
    };
    let level = facing[0].hypot(facing[1]);
    let (rx, ry) = if level > 1e-3 {
        (facing[1] / level, -facing[0] / level)
    } else {
        (1.0, 0.0)
    };
    let mut v = [
        input.forward * fwd[0] + input.right * rx,
        input.forward * fwd[1] + input.right * ry,
        input.forward * fwd[2] + input.up,
    ];
    let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if length > 1.0 {
        v = v.map(|c| c / length);
    }
    let speed = NOCLIP_SPEED * speed_multiplier * if input.fast { NOCLIP_FAST } else { 1.0 } * dt;
    v.map(|c| c * speed)
}

/// Heading in radians (0 north, counter-clockwise) of `facing` projected onto XY.
pub fn noclip_heading(facing: [f32; 3]) -> f32 {
    (-facing[0]).atan2(facing[1])
}

pub fn held_from(bits: u8) -> NoclipHeld {
    let bit = |i: u8| bits & (1 << i) != 0;
    NoclipHeld {
        forward: bit(0),
        back: bit(1),
        left: bit(2),
        right: bit(3),
        up: bit(4),
        down: bit(5),
        fast: bit(6),
    }
}

fn noclip_bits_from_phys(phys_mask: u16) -> u8 {
    let any = |indices: &[usize]| indices.iter().any(|&i| phys_mask & (1u16 << i) != 0);
    // Indices correspond to NOCLIP_MOVE_KEYS:
    // 0=W, 1=S, 2=A, 3=D, 4=Space, 5..=7=Ctrl/LCtrl/RCtrl, 8..=10=Shift/LShift/RShift
    [
        any(&[0]),
        any(&[1]),
        any(&[2]),
        any(&[3]),
        any(&[4]),
        any(&[5, 6, 7]),
        any(&[8, 9, 10]),
    ]
    .iter()
    .enumerate()
    .fold(0u8, |bits, (i, &on)| bits | (u8::from(on) << i))
}

pub fn cycle(index: usize, delta: i32, len: usize) -> usize {
    (index as i32 + delta).rem_euclid(len as i32) as usize
}

const MAIN_TITLE: &str = "Mod Menu";
const MAIN_HINT: &str = "UP/DOWN MOVE   LEFT/RIGHT CHANGE   ENTER RUN   F10 NOCLIP   F11 CLOSE";
const MAIN_HINT_PAD: &str = "DPAD MOVE/CHANGE   A RUN   B / DOWN+Y CLOSE";
const SUBMENU_HINT: &str = "UP/DOWN MOVE   LEFT/RIGHT CHANGE   ENTER RUN   BS BACK   F11 CLOSE";
const SUBMENU_HINT_PAD: &str = "DPAD MOVE/CHANGE   A RUN   B BACK   DOWN+Y CLOSE";
const SPAWN_HINT: &str = "UP/DOWN MOVE   ENTER SPAWN   LEFT/BS BACK   F11 CLOSE";
const SPAWN_HINT_PAD: &str = "DPAD MOVE   A SPAWN   B BACK   DOWN+Y CLOSE";
const SUBMENU_WINDOW: usize = 11;
const MENU_PARENT: &str = "PENGVIN  ·  MOD MENU";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum MainRow {
    #[default]
    PlayerMenu,
    VehicleMenu,
    CharacterMenu,
    Teleport,
    Noclip,
    Time,
    Weather,
    Hold(Switch),
    PerfHud,
    Save,
}

const MAIN_ROWS: [MainRow; 11] = [
    MainRow::PlayerMenu,
    MainRow::VehicleMenu,
    MainRow::CharacterMenu,
    MainRow::Teleport,
    MainRow::Noclip,
    MainRow::Time,
    MainRow::Weather,
    MainRow::Hold(Switch::Freeze),
    MainRow::Hold(Switch::Empty),
    MainRow::PerfHud,
    MainRow::Save,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlayerRow {
    Back,
    God,
    Heal,
    InfiniteStamina,
    NoRagdoll,
    MoveSpeed,
    JumpPower,
    Noclip,
    NoclipSpeed,
    ClearWanted,
    NeverWanted,
    HidePlayer,
    RefillAmmo,
}

const PLAYER_ROWS: [PlayerRow; 13] = [
    PlayerRow::Back,
    PlayerRow::God,
    PlayerRow::Heal,
    PlayerRow::InfiniteStamina,
    PlayerRow::NoRagdoll,
    PlayerRow::MoveSpeed,
    PlayerRow::JumpPower,
    PlayerRow::Noclip,
    PlayerRow::NoclipSpeed,
    PlayerRow::ClearWanted,
    PlayerRow::NeverWanted,
    PlayerRow::HidePlayer,
    PlayerRow::RefillAmmo,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CharacterRow {
    Back,
    Amount,
    AddCash,
    RemoveCash,
    DepositBank,
    Profile(usize),
    Relationship,
    Training(usize, usize),
    Lock(Lock),
}

const CHARACTER_ROWS: [CharacterRow; 19] = [
    CharacterRow::Back,
    CharacterRow::Amount,
    CharacterRow::AddCash,
    CharacterRow::RemoveCash,
    CharacterRow::DepositBank,
    CharacterRow::Profile(0),
    CharacterRow::Lock(Lock::Profile(0)),
    CharacterRow::Profile(1),
    CharacterRow::Lock(Lock::Profile(1)),
    CharacterRow::Relationship,
    CharacterRow::Lock(Lock::Relationship),
    CharacterRow::Training(0, 0),
    CharacterRow::Training(0, 1),
    CharacterRow::Training(0, 2),
    CharacterRow::Lock(Lock::Training(0)),
    CharacterRow::Training(1, 0),
    CharacterRow::Training(1, 1),
    CharacterRow::Training(1, 2),
    CharacterRow::Lock(Lock::Training(1)),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VehicleRow {
    Back,
    Spawn,
    VehicleGod,
    RepairVehicle,
    VehicleSpeed,
    SpeedBoost,
    VehicleGravity,
    DriveInMenu,
}

const VEHICLE_ROWS: [VehicleRow; 8] = [
    VehicleRow::Back,
    VehicleRow::Spawn,
    VehicleRow::VehicleGod,
    VehicleRow::RepairVehicle,
    VehicleRow::VehicleSpeed,
    VehicleRow::SpeedBoost,
    VehicleRow::VehicleGravity,
    VehicleRow::DriveInMenu,
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ItemKind {
    /// `< value >` cycled with Left/Right; `enter_label` when Enter also runs an action.
    Choice {
        value: String,
        enter_label: Option<&'static str>,
    },
    Toggle(bool),
    Action {
        disabled_reason: Option<String>,
    },
    Submenu,
    Back,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Item {
    pub section: Option<&'static str>,
    pub label: String,
    pub key_badge: Option<&'static str>,
    pub kind: ItemKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Screen {
    Main {
        noclip: bool,
    },
    Submenu {
        parent: &'static str,
        category: &'static str,
        position: String,
        action_label: &'static str,
        /// `(start, window, total)` when the list scrolls.
        scroll: Option<(usize, usize, usize)>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shown {
    pub screen: Screen,
    pub title: String,
    pub hint: String,
    pub pad_hint: bool,
    pub selected: usize,
    pub status: String,
    pub items: Vec<Item>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActiveSubmenu {
    Player {
        selected: usize,
    },
    Vehicle {
        selected: usize,
    },
    Character {
        selected: usize,
    },
    Weather {
        selected: usize,
    },
    Spawn {
        category: VehicleCategory,
        /// 0 is "< Back"; 1..=len are vehicles in `category`.
        selected: usize,
        return_selected: usize,
    },
}

/// Host events to emit after releasing the menu lock (prevents synchronous re-entrant lock).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostSideEffects {
    pub query_hud: bool,
    pub step_hud: Option<i32>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeyOutcome {
    pub consumed: bool,
    pub effects: HostSideEffects,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PadPollOutcome {
    pub open: bool,
    /// While open, only the menu's own buttons are taken from the title.
    pub passthrough: bool,
    pub effects: HostSideEffects,
}

/// What the runtime publishes to the menu each tick.
#[derive(Clone, Debug)]
pub struct Published<'a> {
    pub god: bool,
    pub infinite_stamina: bool,
    pub no_ragdoll: bool,
    pub player_speed: usize,
    pub jump_power: usize,
    pub vehicle_god: bool,
    pub vehicle_speed: usize,
    pub vehicle_gravity: bool,
    pub in_vehicle: bool,
    pub never_wanted: bool,
    pub clock: Option<(u32, u32)>,
    pub weather: Option<usize>,
    pub weather_settings: WeatherSettings,
    pub status: &'a str,
    pub hold: HoldStatus,
    pub progress: Progress,
}

fn choice(
    section: Option<&'static str>,
    label: &str,
    key_badge: Option<&'static str>,
    value: String,
    enter_label: Option<&'static str>,
) -> Item {
    Item {
        section,
        label: String::from(label),
        key_badge,
        kind: ItemKind::Choice { value, enter_label },
    }
}

fn action(section: Option<&'static str>, label: &str, disabled_reason: Option<String>) -> Item {
    Item {
        section,
        label: String::from(label),
        key_badge: None,
        kind: ItemKind::Action { disabled_reason },
    }
}

fn toggle(
    section: Option<&'static str>,
    label: &str,
    key_badge: Option<&'static str>,
    on: bool,
) -> Item {
    Item {
        section,
        label: String::from(label),
        key_badge,
        kind: ItemKind::Toggle(on),
    }
}

fn submenu_item(section: Option<&'static str>, label: &str) -> Item {
    Item {
        section,
        label: String::from(label),
        key_badge: None,
        kind: ItemKind::Submenu,
    }
}

fn dollars(amount: u64) -> String {
    let digits = amount.to_string();
    let mut out = String::from("$");
    for (idx, c) in digits.chars().enumerate() {
        if idx > 0 && (digits.len() - idx).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// The live value, then the picked one when Left/Right moved away from it.
fn pending(current: Option<String>, pick: Option<String>) -> String {
    match (current, pick) {
        (Some(now), Some(next)) if now != next => format!("{now} -> {next}"),
        (_, Some(value)) | (Some(value), None) => value,
        (None, None) => "--".into(),
    }
}

fn level_text(level: u8) -> String {
    format!("Level {}", level + 1)
}

fn back_item() -> Item {
    Item {
        section: None,
        label: "Back".into(),
        key_badge: None,
        kind: ItemKind::Back,
    }
}

pub struct MenuState {
    noclip: Arc<NoclipShared>,
    visible: bool,
    noclip_phys_down: u16,
    pad_held: u32,
    chord_held: bool,
    pad_hint: bool,
    selected: usize,
    destination: usize,
    category: usize,
    /// Index into `CASH_AMOUNTS`; one past its end is the typed amount.
    amount: usize,
    custom: u64,
    progress: Progress,
    profile_pick: [Option<usize>; 2],
    relationship_pick: Option<i32>,
    training_pick: [[Option<u8>; 3]; 2],
    submenu: Option<ActiveSubmenu>,
    god: bool,
    infinite_stamina: bool,
    no_ragdoll: bool,
    player_speed: usize,
    jump_power: usize,
    vehicle_god: bool,
    vehicle_speed: usize,
    vehicle_gravity: bool,
    never_wanted: bool,
    drive_in_menu: bool,
    in_vehicle: bool,
    clock: Option<(u32, u32)>,
    weather: Option<usize>,
    weather_settings: WeatherSettings,
    hud_level: String,
    hold: HoldStatus,
    status: String,
    requests: Vec<Request>,
}

impl MenuState {
    pub fn new(noclip: Arc<NoclipShared>) -> Self {
        Self {
            noclip,
            visible: false,
            noclip_phys_down: 0,
            pad_held: 0,
            chord_held: false,
            pad_hint: false,
            selected: 0,
            destination: 0,
            category: 0,
            amount: 0,
            custom: 0,
            progress: Progress::default(),
            profile_pick: [None; 2],
            relationship_pick: None,
            training_pick: [[None; 3]; 2],
            submenu: None,
            god: false,
            infinite_stamina: false,
            no_ragdoll: false,
            player_speed: DEFAULT_PLAYER_SPEED_INDEX,
            jump_power: 0,
            vehicle_god: false,
            vehicle_speed: 0,
            vehicle_gravity: true,
            never_wanted: false,
            drive_in_menu: false,
            in_vehicle: false,
            clock: None,
            weather: None,
            weather_settings: WeatherSettings::default(),
            hud_level: String::from("Off"),
            hold: HoldStatus::default(),
            status: String::new(),
            requests: Vec::new(),
        }
    }

    pub fn set_hud_level(&mut self, label: &str) {
        if self.hud_level != label {
            label.clone_into(&mut self.hud_level);
        }
    }

    pub fn publish(&mut self, p: Published<'_>) {
        self.hold = p.hold;
        self.progress = p.progress;
        self.god = p.god;
        self.infinite_stamina = p.infinite_stamina;
        self.no_ragdoll = p.no_ragdoll;
        self.player_speed = p.player_speed.min(PLAYER_SPEEDS.len() - 1);
        self.jump_power = p.jump_power.min(JUMP_POWERS.len() - 1);
        self.vehicle_god = p.vehicle_god;
        self.vehicle_speed = p.vehicle_speed.min(VEHICLE_SPEEDS.len() - 1);
        self.vehicle_gravity = p.vehicle_gravity;
        self.in_vehicle = p.in_vehicle;
        self.never_wanted = p.never_wanted;
        self.clock = p.clock;
        self.weather = p.weather;
        self.weather_settings = p.weather_settings;
        if self.status != p.status {
            p.status.clone_into(&mut self.status);
        }
    }

    pub fn drive_in_menu(&self) -> bool {
        self.drive_in_menu
    }

    pub fn set_drive_in_menu(&mut self, on: bool) {
        self.drive_in_menu = on;
    }

    /// The runtime reads character progress from the title only while this is open.
    pub fn character_open(&self) -> bool {
        self.visible && matches!(self.submenu, Some(ActiveSubmenu::Character { .. }))
    }

    pub fn take_requests(&mut self) -> Vec<Request> {
        std::mem::take(&mut self.requests)
    }

    pub fn view(&self) -> Option<Shown> {
        self.visible.then(|| self.shown())
    }

    fn hint(&self, pad: &'static str, keys: &'static str) -> String {
        if self.pad_hint { pad } else { keys }.into()
    }

    pub fn shown(&self) -> Shown {
        let noclip = self.noclip.noclip_on();
        match self.submenu {
            Some(ActiveSubmenu::Spawn {
                category, selected, ..
            }) => {
                let list: Vec<&'static Vehicle> = vehicles_in(category).collect();
                let total = list.len() + 1;
                let selected = selected.min(total - 1);
                let window = total.min(SUBMENU_WINDOW);
                let start = if selected + 1 > window {
                    (selected + 1 - window).min(total - window)
                } else {
                    0
                };
                let items = (start..start + window)
                    .map(|idx| {
                        if idx == 0 {
                            back_item()
                        } else {
                            action(None, list[idx - 1].name, None)
                        }
                    })
                    .collect();
                let position = if selected == 0 {
                    format!("{} vehicles", list.len())
                } else {
                    format!("{selected} / {}", list.len())
                };
                return Shown {
                    screen: Screen::Submenu {
                        parent: "PENGVIN  ·  SPAWN VEHICLE",
                        category: category.label(),
                        position,
                        action_label: "Spawn",
                        scroll: (total > window).then_some((start, window, total)),
                    },
                    title: category.label().into(),
                    hint: self.hint(SPAWN_HINT_PAD, SPAWN_HINT),
                    pad_hint: self.pad_hint,
                    selected: selected - start,
                    status: self.status.clone(),
                    items,
                };
            }
            Some(ActiveSubmenu::Weather { selected }) => {
                let settings = self.weather_settings;
                let mut items = vec![back_item()];
                items.push(if settings.available {
                    choice(None, "Weather", None, settings.mode.label().into(), None)
                } else {
                    action(None, "Weather", Some("Weather controls unavailable".into()))
                });
                if settings.mode == WeatherMode::Random {
                    items.push(choice(
                        None,
                        "Change every",
                        None,
                        format!("{} in-game h", settings.interval_hours),
                        None,
                    ));
                }
                return Shown {
                    screen: Screen::Submenu {
                        parent: MENU_PARENT,
                        category: "Weather",
                        position: self
                            .weather
                            .map_or("Live", |index| WEATHERS[index].0)
                            .into(),
                        action_label: "Change",
                        scroll: None,
                    },
                    title: "Weather".into(),
                    hint: self.hint(SUBMENU_HINT_PAD, SUBMENU_HINT),
                    pad_hint: self.pad_hint,
                    selected: selected.min(items.len() - 1),
                    status: self.status.clone(),
                    items,
                };
            }
            Some(ActiveSubmenu::Player { selected }) => {
                let speed = PLAYER_SPEEDS[self.player_speed.min(PLAYER_SPEEDS.len() - 1)].0;
                let jump = JUMP_POWERS[self.jump_power.min(JUMP_POWERS.len() - 1)].0;
                let noclip_speed = NOCLIP_SPEEDS[self.noclip.noclip_speed_index()].0;
                let items = vec![
                    back_item(),
                    toggle(Some("SURVIVAL"), "God mode", None, self.god),
                    action(None, "Heal to full", None),
                    toggle(None, "Infinite stamina", None, self.infinite_stamina),
                    toggle(None, "No ragdoll", None, self.no_ragdoll),
                    choice(Some("MOVEMENT"), "Move speed", None, speed.into(), None),
                    choice(None, "Jump power", None, jump.into(), None),
                    toggle(None, "Noclip", Some("F10"), noclip),
                    choice(None, "Noclip speed", None, noclip_speed.into(), None),
                    action(Some("CHARACTER"), "Clear wanted", None),
                    toggle(None, "Never wanted", None, self.never_wanted),
                    toggle(None, "Hide player", None, self.hold.hidden),
                    action(Some("WEAPONS"), "Refill ammo", None),
                ];
                return Shown {
                    screen: Screen::Submenu {
                        parent: MENU_PARENT,
                        category: "Player",
                        position: if noclip { "NOCLIP" } else { "Player" }.into(),
                        action_label: match items.get(selected).map(|item| &item.kind) {
                            Some(ItemKind::Choice { enter_label: Some(label), .. }) => label,
                            _ => "Run",
                        },
                        scroll: None,
                    },
                    title: "Player".into(),
                    hint: self.hint(SUBMENU_HINT_PAD, SUBMENU_HINT),
                    pad_hint: self.pad_hint,
                    selected: selected.min(items.len() - 1),
                    status: self.status.clone(),
                    items,
                };
            }
            Some(ActiveSubmenu::Character { selected }) => {
                let items: Vec<Item> = CHARACTER_ROWS
                    .iter()
                    .map(|&row| self.character_item(row))
                    .collect();
                let total = items.len();
                let selected = selected.min(total - 1);
                let window = total.min(SUBMENU_WINDOW);
                let start = (selected + 1).saturating_sub(window).min(total - window);
                let action_label = match &items[selected].kind {
                    ItemKind::Choice { enter_label: Some(label), .. } => label,
                    _ => "Run",
                };
                return Shown {
                    screen: Screen::Submenu {
                        parent: MENU_PARENT,
                        category: "Character",
                        position: format!("{} / {}", selected + 1, total),
                        action_label,
                        scroll: (total > window).then_some((start, window, total)),
                    },
                    title: "Character".into(),
                    hint: self.hint(SUBMENU_HINT_PAD, SUBMENU_HINT),
                    pad_hint: self.pad_hint,
                    selected: selected - start,
                    status: self.status.clone(),
                    items: items.into_iter().skip(start).take(window).collect(),
                };
            }
            Some(ActiveSubmenu::Vehicle { selected }) => {
                let speed = VEHICLE_SPEEDS[self.vehicle_speed.min(VEHICLE_SPEEDS.len() - 1)].0;
                let items = vec![
                    back_item(),
                    choice(
                        Some("VEHICLE"),
                        "Spawn vehicle",
                        None,
                        VEHICLE_CATEGORIES[self.category].label().into(),
                        Some("Open"),
                    ),
                    toggle(None, "Vehicle god mode", None, self.vehicle_god),
                    action(None, "Repair vehicle", None),
                    choice(Some("TUNING"), "Vehicle speed", None, speed.into(), None),
                    action(None, "Speed boost", None),
                    toggle(None, "Vehicle gravity", None, self.vehicle_gravity),
                    toggle(None, "Drive with menu open", None, self.drive_in_menu),
                ];
                return Shown {
                    screen: Screen::Submenu {
                        parent: MENU_PARENT,
                        category: "Vehicle",
                        position: if noclip { "NOCLIP" } else { "Vehicle" }.into(),
                        action_label: "Run",
                        scroll: None,
                    },
                    title: "Vehicle".into(),
                    hint: self.hint(SUBMENU_HINT_PAD, SUBMENU_HINT),
                    pad_hint: self.pad_hint,
                    selected: selected.min(items.len() - 1),
                    status: self.status.clone(),
                    items,
                };
            }
            None => {}
        }

        let clock = self
            .clock
            .map_or_else(|| "--:--".into(), |(h, m)| format!("{h:02}:{m:02}"));
        Shown {
            screen: Screen::Main { noclip },
            title: MAIN_TITLE.into(),
            hint: self.hint(MAIN_HINT_PAD, MAIN_HINT),
            pad_hint: self.pad_hint,
            selected: self.selected,
            status: self.status.clone(),
            items: vec![
                submenu_item(Some("QUICK"), "Player"),
                submenu_item(None, "Vehicle"),
                submenu_item(None, "Character"),
                choice(
                    None,
                    "Teleport to",
                    None,
                    DESTINATIONS[self.destination].1.into(),
                    Some("Go"),
                ),
                toggle(None, "Noclip", Some("F10"), noclip),
                choice(Some("WORLD"), "Time", None, clock, None),
                submenu_item(None, "Weather"),
                toggle(None, "Freeze world", None, self.hold.freeze),
                toggle(None, "Empty streets", None, self.hold.empty),
                choice(
                    Some("SESSION"),
                    "Stats HUD",
                    Some("F3"),
                    self.hud_level.clone(),
                    None,
                ),
                action(None, "Save game", None),
            ],
        }
    }

    fn character_item(&self, row: CharacterRow) -> Item {
        let p = &self.progress;
        match row {
            CharacterRow::Back => back_item(),
            CharacterRow::Amount => choice(
                Some("MONEY"),
                "Amount",
                None,
                match CASH_AMOUNTS.get(self.amount) {
                    Some((_, label)) => (*label).into(),
                    None if self.custom == 0 => "Type an amount".into(),
                    None => dollars(self.custom),
                },
                None,
            ),
            CharacterRow::AddCash => action(None, "Add cash", None),
            CharacterRow::RemoveCash => action(None, "Remove cash", None),
            CharacterRow::DepositBank => action(None, "Deposit to bank", None),
            CharacterRow::Profile(who) => choice(
                (who == 0).then_some("CRIMINAL PROFILE"),
                LEADS[who],
                None,
                pending(
                    p.profile[who].map(|i| PROFILES[i].into()),
                    self.profile_pick[who].map(|i| PROFILES[i].into()),
                ),
                Some("Set"),
            ),
            CharacterRow::Relationship => choice(
                Some("RELATIONSHIP"),
                "Jason & Lucia",
                None,
                pending(
                    p.relationship.map(|v| v.to_string()),
                    self.relationship_pick.map(|v| v.to_string()),
                ),
                Some("Set"),
            ),
            CharacterRow::Lock(lock) => {
                let label = match lock {
                    Lock::Profile(who) => format!("Lock {}'s profile", LEADS[who]),
                    Lock::Relationship => "Lock relationship".into(),
                    Lock::Training(who) => format!("Lock {}'s training", LEADS[who]),
                };
                toggle(None, &label, None, p.locks.get(lock))
            }
            CharacterRow::Training(who, skill) => choice(
                (skill == 0).then_some(if who == 0 { "JASON TRAINING" } else { "LUCIA TRAINING" }),
                SKILLS[skill],
                None,
                pending(
                    p.training[who][skill].map(level_text),
                    self.training_pick[who][skill].map(level_text),
                ),
                Some("Set"),
            ),
        }
    }

    fn chosen_amount(&self) -> Option<i64> {
        match CASH_AMOUNTS.get(self.amount) {
            Some(&(amount, _)) => Some(amount),
            None => i64::try_from(self.custom).ok().filter(|&amount| amount > 0),
        }
    }

    /// Typing an amount: on the Amount row set to the typed one, digits add to it and Backspace
    /// takes the last off (it goes back only once the amount is empty). True when `vk` was used.
    fn type_amount(&mut self, vk: u8, down: bool) -> bool {
        let typing = self.visible
            && self.amount == CASH_AMOUNTS.len()
            && matches!(self.submenu, Some(ActiveSubmenu::Character { selected })
                if CHARACTER_ROWS.get(selected) == Some(&CharacterRow::Amount));
        let digit = match vk {
            b'0'..=b'9' => vk - b'0',
            0x60..=0x69 => vk - 0x60,
            VK_BACK if typing && down && self.custom != 0 => {
                self.custom /= 10;
                return true;
            }
            _ => return false,
        };
        if typing && down && self.custom.to_string().len() < CUSTOM_DIGITS {
            self.custom = self.custom * 10 + u64::from(digit);
        }
        typing
    }

    /// One Left/Right/Enter on a Character row; `None` when no request follows.
    fn character_key(&mut self, key: u8, row: CharacterRow, delta: i32, once: bool) -> Option<Request> {
        let enter = key == VK_RETURN && once;
        let step = matches!(key, VK_LEFT | VK_RIGHT);
        match row {
            CharacterRow::Back if (enter || key == VK_LEFT) && once => {
                self.step_back();
                None
            }
            CharacterRow::Amount if step => {
                self.amount = cycle(self.amount, delta, CASH_AMOUNTS.len() + 1);
                None
            }
            CharacterRow::AddCash if enter => self.chosen_amount().map(Request::AddCash),
            CharacterRow::RemoveCash if enter => self.chosen_amount().map(Request::RemoveCash),
            CharacterRow::DepositBank if enter => self.chosen_amount().map(Request::DepositBank),
            CharacterRow::Profile(who) if step => {
                let from = self.profile_pick[who].or(self.progress.profile[who]).unwrap_or(0);
                self.profile_pick[who] = Some(cycle(from, delta, PROFILES.len()));
                None
            }
            CharacterRow::Profile(who) if enter => {
                let profile = self.profile_pick[who].take().or(self.progress.profile[who])?;
                Some(Request::SetProfile { who, profile })
            }
            CharacterRow::Relationship if step => {
                let from = self.relationship_pick.or(self.progress.relationship).unwrap_or(50);
                self.relationship_pick = Some((from + delta * RELATIONSHIP_STEP).clamp(0, 100));
                None
            }
            CharacterRow::Relationship if enter => {
                let points = self.relationship_pick.take().or(self.progress.relationship)?;
                Some(Request::SetRelationship(points))
            }
            CharacterRow::Lock(lock) if (enter || step) && once => Some(Request::Lock(lock)),
            CharacterRow::Training(who, skill) if step => {
                let top = usize::from(top_level(who, skill)) + 1;
                let from = self.training_pick[who][skill]
                    .or(self.progress.training[who][skill])
                    .unwrap_or(0);
                self.training_pick[who][skill] = Some(cycle(usize::from(from), delta, top) as u8);
                None
            }
            CharacterRow::Training(who, skill) if enter => {
                let level = self.training_pick[who][skill]
                    .take()
                    .or(self.progress.training[who][skill])?;
                Some(Request::SetTraining { who, skill, level })
            }
            _ => None,
        }
    }

    /// Noclip keeps its movement keys whether the menu is open or not.
    fn sync_noclip_held(&self) {
        let bits = if self.noclip.noclip_on() {
            noclip_bits_from_phys(self.noclip_phys_down)
        } else {
            0
        };
        self.noclip.set_held_bits(bits);
    }

    fn toggle_noclip(&self) {
        self.noclip.toggle();
        self.sync_noclip_held();
    }

    fn push_request(&mut self, request: Request) {
        // Input can arrive while the title has no running script tick.
        if self.requests.len() < 64 {
            self.requests.push(request);
        }
    }

    /// Leaves the open submenu (Spawn returns to Vehicle); false at the top level.
    fn step_back(&mut self) -> bool {
        match self.submenu {
            Some(ActiveSubmenu::Spawn {
                return_selected, ..
            }) => {
                self.submenu = Some(ActiveSubmenu::Vehicle {
                    selected: return_selected,
                });
                true
            }
            Some(
                ActiveSubmenu::Player { .. }
                | ActiveSubmenu::Vehicle { .. }
                | ActiveSubmenu::Character { .. }
                | ActiveSubmenu::Weather { .. },
            ) => {
                self.submenu = None;
                self.profile_pick = [None; 2];
                self.relationship_pick = None;
                self.training_pick = [[None; 3]; 2];
                true
            }
            None => false,
        }
    }

    /// Processes a low-level keyboard edge/repeat from `NativeMod::on_key`.
    pub fn on_key(&mut self, vk: u8, down: bool, repeats: u16) -> KeyOutcome {
        let mut effects = HostSideEffects::default();

        if vk == VK_F11 {
            if down && repeats == 0 {
                self.visible = !self.visible;
                self.pad_hint = false;
                if self.visible {
                    effects.query_hud = true;
                }
            }
            return KeyOutcome {
                consumed: true,
                effects,
            };
        }

        if vk == VK_F10 {
            if down && repeats == 0 {
                self.toggle_noclip();
            }
            return KeyOutcome {
                consumed: true,
                effects,
            };
        }

        if let Some(idx) = NOCLIP_MOVE_KEYS.iter().position(|&k| k == vk) {
            if down {
                self.noclip_phys_down |= 1u16 << idx;
            } else {
                self.noclip_phys_down &= !(1u16 << idx);
            }
            self.sync_noclip_held();
            return KeyOutcome {
                consumed: self.noclip.noclip_on(),
                effects,
            };
        }

        if self.type_amount(vk, down) {
            return KeyOutcome {
                consumed: true,
                effects,
            };
        }

        let is_nav = matches!(
            vk,
            VK_UP | VK_DOWN | VK_LEFT | VK_RIGHT | VK_RETURN | VK_BACK
        );
        if !self.visible || !is_nav {
            return KeyOutcome {
                consumed: false,
                effects,
            };
        }

        if down {
            let is_repeat = repeats > 0;
            if !is_repeat {
                self.pad_hint = false;
            }
            effects.step_hud = self.handle_nav_key(vk, is_repeat);
        }

        KeyOutcome {
            consumed: true,
            effects,
        }
    }

    /// One navigation key. Key repeats only move the cursor or cycle a value; they never run,
    /// toggle, open or go back. Returns a Stats HUD step for the host.
    fn handle_nav_key(&mut self, key: u8, is_repeat: bool) -> Option<i32> {
        let once = !is_repeat;
        let delta = if matches!(key, VK_UP | VK_LEFT) {
            -1
        } else {
            1
        };
        match self.submenu {
            Some(ActiveSubmenu::Spawn {
                category,
                selected,
                return_selected,
            }) => {
                let total = vehicles_in(category).count() + 1;
                match key {
                    VK_UP | VK_DOWN => {
                        self.submenu = Some(ActiveSubmenu::Spawn {
                            category,
                            selected: cycle(selected, delta, total),
                            return_selected,
                        });
                    }
                    VK_LEFT | VK_BACK if once => {
                        self.step_back();
                    }
                    VK_RETURN if once => {
                        if selected == 0 {
                            self.step_back();
                        } else if let Some(vehicle) = vehicles_in(category).nth(selected - 1) {
                            self.push_request(Request::Spawn(vehicle));
                        }
                    }
                    _ => {}
                }
                return None;
            }
            Some(ActiveSubmenu::Weather { selected }) => {
                let count = if self.weather_settings.mode == WeatherMode::Random {
                    3
                } else {
                    2
                };
                // A mode changed by the title while the interval is selected cannot leave a
                // stale row.
                let selected = selected.min(count - 1);
                if key == VK_BACK || (selected == 0 && matches!(key, VK_RETURN | VK_LEFT)) {
                    if once {
                        self.step_back();
                    }
                    return None;
                }
                if matches!(key, VK_UP | VK_DOWN) {
                    self.submenu = Some(ActiveSubmenu::Weather {
                        selected: cycle(selected, delta, count),
                    });
                    return None;
                }
                if !self.weather_settings.available {
                    return None;
                }
                let request = match (key, selected) {
                    (VK_LEFT | VK_RIGHT, 1) => Request::WeatherStep(delta),
                    (VK_RETURN, 1) if once => Request::WeatherStep(1),
                    (VK_LEFT | VK_RIGHT, 2) => Request::WeatherIntervalStep(delta),
                    (VK_RETURN, 2) if once => Request::WeatherIntervalStep(1),
                    _ => return None,
                };
                self.push_request(request);
                return None;
            }
            Some(ActiveSubmenu::Player { selected }) => {
                if key == VK_BACK {
                    if once {
                        self.step_back();
                    }
                    return None;
                }
                if matches!(key, VK_UP | VK_DOWN) {
                    self.submenu = Some(ActiveSubmenu::Player {
                        selected: cycle(selected, delta, PLAYER_ROWS.len()),
                    });
                    return None;
                }
                let row = PLAYER_ROWS[selected.min(PLAYER_ROWS.len() - 1)];
                let request = match (key, row) {
                    (VK_RETURN | VK_LEFT, PlayerRow::Back) if once => {
                        self.step_back();
                        return None;
                    }
                    (VK_RETURN | VK_LEFT | VK_RIGHT, PlayerRow::God) if once => Request::GodToggle,
                    (VK_RETURN, PlayerRow::Heal) if once => Request::Heal,
                    (VK_RETURN | VK_LEFT | VK_RIGHT, PlayerRow::InfiniteStamina) if once => {
                        Request::InfiniteStaminaToggle
                    }
                    (VK_RETURN | VK_LEFT | VK_RIGHT, PlayerRow::NoRagdoll) if once => {
                        Request::NoRagdollToggle
                    }
                    (VK_LEFT | VK_RIGHT, PlayerRow::MoveSpeed) => Request::PlayerSpeedStep(delta),
                    (VK_RETURN, PlayerRow::MoveSpeed) if once => Request::PlayerSpeedStep(1),
                    (VK_LEFT | VK_RIGHT, PlayerRow::JumpPower) => Request::JumpPowerStep(delta),
                    (VK_RETURN, PlayerRow::JumpPower) if once => Request::JumpPowerStep(1),
                    (VK_RETURN | VK_LEFT | VK_RIGHT, PlayerRow::Noclip) if once => {
                        self.toggle_noclip();
                        return None;
                    }
                    (VK_LEFT | VK_RIGHT, PlayerRow::NoclipSpeed) => {
                        self.noclip.step_noclip_speed(delta);
                        return None;
                    }
                    (VK_RETURN, PlayerRow::NoclipSpeed) if once => {
                        self.noclip.step_noclip_speed(1);
                        return None;
                    }
                    (VK_RETURN, PlayerRow::ClearWanted) if once => Request::ClearWanted,
                    (VK_RETURN | VK_LEFT | VK_RIGHT, PlayerRow::NeverWanted) if once => {
                        Request::NeverWantedToggle
                    }
                    (VK_RETURN | VK_LEFT | VK_RIGHT, PlayerRow::HidePlayer) if once => {
                        Request::Hold(Switch::HidePlayer)
                    }
                    (VK_RETURN, PlayerRow::RefillAmmo) if once => Request::RefillAmmo,
                    _ => return None,
                };
                self.push_request(request);
                return None;
            }
            Some(ActiveSubmenu::Character { selected }) => {
                if key == VK_BACK {
                    if once {
                        self.step_back();
                    }
                    return None;
                }
                if matches!(key, VK_UP | VK_DOWN) {
                    self.submenu = Some(ActiveSubmenu::Character {
                        selected: cycle(selected, delta, CHARACTER_ROWS.len()),
                    });
                    return None;
                }
                let row = CHARACTER_ROWS[selected.min(CHARACTER_ROWS.len() - 1)];
                let request = self.character_key(key, row, delta, once)?;
                self.push_request(request);
                return None;
            }
            Some(ActiveSubmenu::Vehicle { selected }) => {
                if key == VK_BACK {
                    if once {
                        self.step_back();
                    }
                    return None;
                }
                if matches!(key, VK_UP | VK_DOWN) {
                    self.submenu = Some(ActiveSubmenu::Vehicle {
                        selected: cycle(selected, delta, VEHICLE_ROWS.len()),
                    });
                    return None;
                }
                let row = VEHICLE_ROWS[selected.min(VEHICLE_ROWS.len() - 1)];
                let request = match (key, row) {
                    (VK_RETURN | VK_LEFT, VehicleRow::Back) if once => {
                        self.step_back();
                        return None;
                    }
                    (VK_LEFT | VK_RIGHT, VehicleRow::Spawn) => {
                        self.category = cycle(self.category, delta, VEHICLE_CATEGORIES.len());
                        return None;
                    }
                    (VK_RETURN, VehicleRow::Spawn) if once => {
                        let category = VEHICLE_CATEGORIES[self.category];
                        self.submenu = Some(ActiveSubmenu::Spawn {
                            category,
                            selected: usize::from(vehicles_in(category).next().is_some()),
                            return_selected: selected,
                        });
                        return None;
                    }
                    (VK_RETURN | VK_LEFT | VK_RIGHT, VehicleRow::VehicleGod) if once => {
                        Request::VehicleGodToggle
                    }
                    (VK_RETURN, VehicleRow::RepairVehicle) if once => Request::RepairVehicle,
                    (VK_LEFT | VK_RIGHT, VehicleRow::VehicleSpeed) => {
                        Request::VehicleSpeedStep(delta)
                    }
                    (VK_RETURN, VehicleRow::VehicleSpeed) if once => Request::VehicleSpeedStep(1),
                    (VK_RETURN, VehicleRow::SpeedBoost) if once => Request::VehicleBoost,
                    (VK_RETURN | VK_LEFT | VK_RIGHT, VehicleRow::VehicleGravity) if once => {
                        Request::VehicleGravityToggle
                    }
                    (VK_RETURN | VK_LEFT | VK_RIGHT, VehicleRow::DriveInMenu) if once => {
                        self.drive_in_menu = !self.drive_in_menu;
                        return None;
                    }
                    _ => return None,
                };
                self.push_request(request);
                return None;
            }
            None => {}
        }

        let row = MAIN_ROWS[self.selected];
        let request = match (key, row) {
            (VK_UP | VK_DOWN, _) => {
                self.selected = cycle(self.selected, delta, MAIN_ROWS.len());
                return None;
            }
            (VK_RETURN | VK_RIGHT, MainRow::PlayerMenu) if once => {
                self.submenu = Some(ActiveSubmenu::Player { selected: 1 });
                return None;
            }
            (VK_RETURN | VK_RIGHT, MainRow::VehicleMenu) if once => {
                self.submenu = Some(ActiveSubmenu::Vehicle { selected: 1 });
                return None;
            }
            (VK_RETURN | VK_RIGHT, MainRow::CharacterMenu) if once => {
                self.submenu = Some(ActiveSubmenu::Character { selected: 1 });
                return None;
            }
            (VK_LEFT | VK_RIGHT, MainRow::Teleport) => {
                self.destination = cycle(self.destination, delta, DESTINATIONS.len());
                return None;
            }
            (VK_RETURN, MainRow::Teleport) if once => {
                Request::Teleport(DESTINATIONS[self.destination].0)
            }
            (VK_LEFT | VK_RIGHT | VK_RETURN, MainRow::Noclip) if once => {
                self.toggle_noclip();
                return None;
            }
            (VK_LEFT | VK_RIGHT, MainRow::Time) => Request::ClockStep(delta),
            (VK_RETURN | VK_RIGHT, MainRow::Weather) if once => {
                self.submenu = Some(ActiveSubmenu::Weather { selected: 1 });
                return None;
            }
            (VK_LEFT | VK_RIGHT | VK_RETURN, MainRow::Hold(switch)) if once => {
                Request::Hold(switch)
            }
            (VK_LEFT | VK_RIGHT, MainRow::PerfHud) => return Some(delta),
            (VK_RETURN, MainRow::PerfHud) if once => return Some(1),
            (VK_RETURN, MainRow::Save) if once => Request::Save,
            _ => return None,
        };
        self.push_request(request);
        None
    }

    /// Processes one gamepad poll (`buttons` in `pengvin_mod::input::PAD_*`, `chord` when a single
    /// pad holds `PAD_DPAD_DOWN | PAD_Y` together).
    pub fn poll_pad(&mut self, buttons: u32, chord: bool) -> PadPollOutcome {
        let prev_buttons = std::mem::replace(&mut self.pad_held, buttons);
        let prev_chord = std::mem::replace(&mut self.chord_held, chord);
        let mut effects = HostSideEffects::default();

        if chord && !prev_chord {
            self.visible = !self.visible;
            if self.visible {
                self.pad_hint = true;
                effects.query_hud = true;
            }
            return self.pad_outcome(effects);
        }
        if !self.visible {
            return self.pad_outcome(effects);
        }

        let pressed = buttons & !prev_buttons;
        if pressed & (PAD_DPAD_UP | PAD_DPAD_DOWN | PAD_DPAD_LEFT | PAD_DPAD_RIGHT | PAD_A | PAD_B)
            != 0
        {
            self.pad_hint = true;
        }
        if pressed & PAD_B != 0 {
            if !self.step_back() {
                self.visible = false;
            }
            return self.pad_outcome(effects);
        }

        for (bit, key) in [
            (PAD_DPAD_UP, VK_UP),
            (PAD_DPAD_DOWN, VK_DOWN),
            (PAD_DPAD_LEFT, VK_LEFT),
            (PAD_DPAD_RIGHT, VK_RIGHT),
            (PAD_A, VK_RETURN),
        ] {
            if pressed & bit != 0
                && let Some(step) = self.handle_nav_key(key, false)
            {
                effects.step_hud = Some(step);
            }
        }
        self.pad_outcome(effects)
    }

    fn pad_outcome(&self, effects: HostSideEffects) -> PadPollOutcome {
        PadPollOutcome {
            open: self.visible,
            passthrough: self.drive_in_menu && self.in_vehicle,
            effects,
        }
    }
}
